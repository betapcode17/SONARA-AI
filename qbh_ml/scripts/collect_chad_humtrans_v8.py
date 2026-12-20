#!/usr/bin/env python3
"""Collect & merge HumTrans (HuggingFace) + unused CHAD (cover <-> original) into V8 manifest.

Strictly excludes 100% of the 300 legacy CHAD songs (train/val/test of V6.1/V7/V8)
using `chad_excluded_300_groups.json`. Supports resumable downloads, pure-Python
MIDI-to-audio polyphonic reference synthesis (plus FluidSynth when installed),
and outputs V8-ready relative manifest paths under `data_expansion_v8/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import mido
import numpy as np
import requests
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPANSION_ROOT = REPO_ROOT / "data_expansion_v8"
DEFAULT_EXCLUSION_JSON = DEFAULT_EXPANSION_ROOT / "chad_excluded_300_groups.json"
SAMPLE_RATE = 16000

HUMTRANS_BASE_URL = "https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main"
CHAD_CSV_URL = "https://raw.githubusercontent.com/amanteur/CHAD/main/metadata/dataset.csv"
HEADERS = {"User-Agent": "PBL6-QBH-V8-DatasetCollector/1.0"}


def download_resumable(url: str, dest: Path, chunk_mb: int = 4) -> Path:
    """Stream-download a remote file with HTTP Range resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=30)
    expected_size = int(head.headers.get("Content-Length", 0) or 0)
    if dest.is_file() and (expected_size == 0 or dest.stat().st_size == expected_size):
        return dest

    resume_pos = part.stat().st_size if part.is_file() else 0
    if expected_size and resume_pos >= expected_size:
        part.replace(dest)
        return dest

    req_headers = dict(HEADERS)
    mode = "ab" if resume_pos > 0 else "wb"
    if resume_pos > 0:
        req_headers["Range"] = f"bytes={resume_pos}-"

    print(f"  [DL] {dest.name} (resume={resume_pos / 1024**2:.1f} MB / total={expected_size / 1024**2:.1f} MB)...", flush=True)
    with requests.get(url, headers=req_headers, stream=True, timeout=60) as resp:
        if resp.status_code == 200 and resume_pos > 0:
            mode = "wb"
            resume_pos = 0
        resp.raise_for_status()
        written = resume_pos
        last_report = written
        with part.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                if written - last_report >= 250 * 1024 * 1024:
                    pct = (100.0 * written / expected_size) if expected_size else 0.0
                    print(f"    ... {written / 1024**2:.1f} MB ({pct:.1f}%)", flush=True)
                    last_report = written

    part.replace(dest)
    return dest


def save_mp3_16k(wav: np.ndarray, out_mp3: Path, sr: int = SAMPLE_RATE, bitrate: str = "128k") -> None:
    """Encode float32 mono waveform to 16 kHz MP3 via ffmpeg."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        sf.write(str(tmp_wav), np.clip(wav, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", str(sr), "-ac", "1", "-b:a", bitrate, str(out_mp3)],
            check=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)


def transcode_wav_bytes_to_mp3(wav_bytes: bytes, out_mp3: Path, sr: int = SAMPLE_RATE, bitrate: str = "96k") -> float:
    """Convert raw WAV bytes to 16 kHz mono MP3 and return duration in seconds."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        tmp_wav.write_bytes(wav_bytes)
        info = sf.info(str(tmp_wav))
        dur = float(info.duration)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", str(sr), "-ac", "1", "-b:a", bitrate, str(out_mp3)],
            check=True,
        )
        return dur
    finally:
        tmp_wav.unlink(missing_ok=True)


def parse_midi_notes(mid_bytes: bytes) -> Tuple[List[Tuple[float, float, int, int]], float]:
    """Parse note events [(start_s, end_s, midi_note, velocity)] and total length from MIDI bytes."""
    mid = mido.MidiFile(file=io.BytesIO(mid_bytes))
    ticks_per_beat = mid.ticks_per_beat or 480
    tempo = 500000
    events: List[Tuple[float, object]] = []
    # Merge tracks while preserving absolute timing across tempo changes.
    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            events.append((abs_tick, msg))
    events.sort(key=lambda x: x[0])

    notes: List[Tuple[float, float, int, int]] = []
    active: Dict[Tuple[int, int], Tuple[float, int]] = {}
    cur_sec = 0.0
    last_tick = 0
    for tick, msg in events:
        if tick > last_tick:
            cur_sec += mido.tick2second(tick - last_tick, ticks_per_beat, tempo)
            last_tick = tick
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (getattr(msg, "channel", 0), msg.note)
            if key in active:
                st, vel = active.pop(key)
                if cur_sec > st + 0.02:
                    notes.append((st, cur_sec, msg.note, vel))
            active[key] = (cur_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (getattr(msg, "channel", 0), msg.note)
            if key in active:
                st, vel = active.pop(key)
                if cur_sec > st + 0.02:
                    notes.append((st, cur_sec, msg.note, vel))
    for (_, note), (st, vel) in active.items():
        notes.append((st, st + 0.4, note, vel))
    total_dur = max([cur_sec] + [n[1] for n in notes], default=0.0)
    return notes, total_dur


def synthesize_midi_polyphonic(mid_bytes: bytes, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Render MIDI notes into a rich piano/bass-like 16 kHz mono audio reference."""
    notes, total_dur = parse_midi_notes(mid_bytes)
    n_samples = max(sr, int(math.ceil((total_dur + 0.5) * sr)))
    audio = np.zeros(n_samples, dtype=np.float64)
    harmonics = [(1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10), (5, 0.05)]

    for st, en, pitch, vel in notes:
        i0 = max(0, int(round(st * sr)))
        i1 = min(n_samples, int(round((en + 0.08) * sr)))
        if i1 <= i0 + 16:
            continue
        t = np.arange(i1 - i0, dtype=np.float64) / sr
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        env = np.minimum(1.0, t / 0.015) * np.exp(-2.2 * t)
        rel_samples = min(len(t), max(16, int(0.06 * sr)))
        env[-rel_samples:] *= np.linspace(1.0, 0.0, rel_samples)
        amp = (vel / 127.0) * 0.65
        tone = np.zeros_like(t)
        for k, w in harmonics:
            if k * f0 < sr * 0.45:
                tone += w * np.sin(2.0 * math.pi * k * f0 * t)
        # Add subtle octave-lower bass reinforcement so Conformer sees harmonic accompaniment.
        if f0 >= 140.0:
            tone += 0.22 * np.sin(2.0 * math.pi * (0.5 * f0) * t)
        audio[i0:i1] += amp * env * tone

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak * 0.88
    return audio.astype(np.float32)


def _find_soundfont() -> Optional[Path]:
    for cand in (
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/default.sf2"),
    ):
        if cand.is_file():
            return cand
    return None


def render_midi_to_audio(mid_bytes: bytes, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Use FluidSynth if a GM SoundFont is installed; otherwise use pure-NumPy synth."""
    sf2 = _find_soundfont()
    if sf2 is not None and shutil.which("fluidsynth"):
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as mf, tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
            mpath, wpath = Path(mf.name), Path(wf.name)
        try:
            mpath.write_bytes(mid_bytes)
            subprocess.run(
                ["fluidsynth", "-ni", "-F", str(wpath), "-r", str(sr), str(sf2), str(mpath)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            y, r_sr = sf.read(str(wpath), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if len(y) > sr:
                peak = float(np.max(np.abs(y)))
                return (y / peak * 0.88).astype(np.float32) if peak > 1e-6 else y
        except Exception:
            pass
        finally:
            mpath.unlink(missing_ok=True)
            wpath.unlink(missing_ok=True)
    return synthesize_midi_polyphonic(mid_bytes, sr=sr)


def collect_humtrans(
    out_root: Path,
    expansion_root: Path,
    splits_to_include: Sequence[str] = ("TRAIN", "VALID"),
    max_songs: Optional[int] = None,
    workers: int = 6,
) -> Tuple[List[dict], List[dict]]:
    """Download HumTrans from HuggingFace, synthesize song references, convert humming WAV->16k MP3."""
    ht_dir = out_root / "humtrans"
    ht_dir.mkdir(parents=True, exist_ok=True)

    keys_path = download_resumable(f"{HUMTRANS_BASE_URL}/train_valid_test_keys.json", ht_dir / "train_valid_test_keys.json")
    midi_zip_path = download_resumable(f"{HUMTRANS_BASE_URL}/all_midi.zip", ht_dir / "all_midi.zip")
    wav_zip_path = download_resumable(f"{HUMTRANS_BASE_URL}/all_wav.zip", ht_dir / "all_wav.zip")

    splits = json.loads(keys_path.read_text(encoding="utf-8"))
    selected_keys: List[Tuple[str, str]] = []
    for sp in ("TRAIN", "VALID", "TEST"):
        for k in splits.get(sp, []):
            selected_keys.append((sp, k))

    # Group by music_id -> seg_id
    by_music: Dict[str, Dict[str, List[Tuple[str, str]]]] = {}
    for sp, key in selected_keys:
        parts = key.split("_")
        if len(parts) < 4:
            continue
        music_id, seg_id = parts[1], parts[2]
        by_music.setdefault(music_id, {}).setdefault(seg_id, []).append((sp, key))

    music_ids = sorted(by_music.keys())
    if max_songs is not None and max_songs > 0:
        music_ids = music_ids[:max_songs]

    refs_dir = ht_dir / "references"
    queries_dir = ht_dir / "queries"
    refs_dir.mkdir(parents=True, exist_ok=True)
    queries_dir.mkdir(parents=True, exist_ok=True)

    train_rows: List[dict] = []
    test_rows: List[dict] = []
    splits_set = set(splits_to_include)

    with zipfile.ZipFile(midi_zip_path, "r") as mz, zipfile.ZipFile(wav_zip_path, "r") as wz:
        midi_names = {Path(n).stem: n for n in mz.namelist() if n.endswith(".mid")}
        wav_names = {Path(n).stem: n for n in wz.namelist() if n.endswith(".wav")}

        print(f"[HUMTRANS] Processing {len(music_ids)} compositions ({len(midi_names)} MIDIs, {len(wav_names)} WAVs)...", flush=True)
        for m_idx, music_id in enumerate(music_ids, start=1):
            song_name = f"humtrans_{music_id}"
            ref_mp3 = refs_dir / f"{song_name}.mp3"
            seg_offsets: Dict[str, Tuple[float, float]] = {}

            # 1. Build 1 combined multi-segment song reference per music_id (guaranteed >=10s chunks)
            seg_ids = sorted(by_music[music_id].keys())
            if not ref_mp3.is_file() or ref_mp3.stat().st_size < 1000:
                ref_parts: List[np.ndarray] = []
                cur_sec = 0.0
                for seg_id in seg_ids:
                    cand_keys = [k for _, k in by_music[music_id][seg_id]]
                    # Prefer unshifted canonical key (4 parts without _D/_U)
                    cand_keys.sort(key=lambda x: (len(x.split("_")), x))
                    chosen_mid = next((midi_names[k] for k in cand_keys if k in midi_names), None)
                    if chosen_mid is None:
                        continue
                    seg_wav = render_midi_to_audio(mz.read(chosen_mid), sr=SAMPLE_RATE)
                    seg_dur = len(seg_wav) / SAMPLE_RATE
                    seg_offsets[seg_id] = (cur_sec, cur_sec + seg_dur)
                    ref_parts.append(seg_wav)
                    ref_parts.append(np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32))
                    cur_sec += seg_dur + 0.5
                if not ref_parts:
                    continue
                full_ref = np.concatenate(ref_parts)
                if len(full_ref) < int(11.0 * SAMPLE_RATE):
                    pad = np.zeros(int(11.0 * SAMPLE_RATE) - len(full_ref), dtype=np.float32)
                    full_ref = np.concatenate([full_ref, pad])
                save_mp3_16k(full_ref, ref_mp3, sr=SAMPLE_RATE, bitrate="128k")
            else:
                # Recompute segment offsets cheaply from MIDI lengths
                cur_sec = 0.0
                for seg_id in seg_ids:
                    cand_keys = sorted([k for _, k in by_music[music_id][seg_id]], key=lambda x: (len(x.split("_")), x))
                    chosen_mid = next((midi_names[k] for k in cand_keys if k in midi_names), None)
                    if chosen_mid is None:
                        continue
                    _, dur_s = parse_midi_notes(mz.read(chosen_mid))
                    seg_dur = max(1.0, dur_s + 0.5)
                    seg_offsets[seg_id] = (cur_sec, cur_sec + seg_dur)
                    cur_sec += seg_dur + 0.5

            # 2. Extract and convert humming WAVs -> 16 kHz mono MP3
            q_jobs = []
            for seg_id in seg_ids:
                if seg_id not in seg_offsets:
                    continue
                st_sec, en_sec = seg_offsets[seg_id]
                for sp, key in by_music[music_id][seg_id]:
                    if key not in wav_names:
                        continue
                    q_mp3 = queries_dir / song_name / f"{key}.mp3"
                    q_jobs.append((sp, key, wav_names[key], q_mp3, st_sec, en_sec))

            def _convert_one(job):
                sp, key, wname, q_mp3, st_s, en_s = job
                if not q_mp3.is_file() or q_mp3.stat().st_size < 1000:
                    wbytes = wz.read(wname)
                    transcode_wav_bytes_to_mp3(wbytes, q_mp3, sr=SAMPLE_RATE, bitrate="96k")
                return {
                    "sp": sp,
                    "song": song_name,
                    "query_path": q_mp3.relative_to(expansion_root).as_posix(),
                    "reference_path": ref_mp3.relative_to(expansion_root).as_posix(),
                    "start_second": round(float(st_s), 3),
                    "end_second": round(float(en_s), 3),
                    "source_type": "humtrans_real_humming",
                }

            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                for rec in ex.map(_convert_one, q_jobs):
                    sp = rec.pop("sp")
                    if sp in splits_set:
                        train_rows.append(rec)
                    else:
                        test_rows.append(rec)

            if m_idx % 50 == 0 or m_idx == len(music_ids):
                print(f"  [HUMTRANS] {m_idx}/{len(music_ids)} compositions -> train_rows={len(train_rows)}, test_rows={len(test_rows)}", flush=True)

    return train_rows, test_rows


def _parse_interval(raw: str) -> Tuple[float, float]:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(raw))]
    if len(nums) >= 2 and nums[1] > nums[0]:
        return nums[0], nums[1]
    return 0.0, 15.0


def _download_yt_clip(youtube_id: str, start_s: float, end_s: float, out_mp3: Path, yt_dlp_bin: str) -> bool:
    """Download public YouTube audio fragment via yt-dlp + ffmpeg without cookies or auth bypass."""
    if out_mp3.is_file() and out_mp3.stat().st_size > 4000:
        return True
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_mp3.parent / f".tmp_{out_mp3.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={youtube_id}"
    sec_spec = f"*{max(0.0, start_s):.1f}-{max(start_s + 2.0, end_s):.1f}"
    try:
        cmd = [
            yt_dlp_bin,
            "--no-playlist",
            "--quiet",
            "--no-warnings",
            "-f", "bestaudio/best",
            "--download-sections", sec_spec,
            "-x", "--audio-format", "mp3",
            "--audio-quality", "128K",
            "--postprocessor-args", f"ffmpeg:-ar {SAMPLE_RATE} -ac 1",
            "-o", str(tmp_dir / "%(id)s.%(ext)s"),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0:
            err = (res.stderr or "").lower()
            if "sign in" in err or "bot" in err or "429" in err:
                raise RuntimeError("RATE_LIMIT_OR_AUTH")
            return False
        files = [f for f in tmp_dir.iterdir() if f.is_file() and f.suffix.lower() in (".mp3", ".m4a", ".wav", ".webm", ".opus")]
        if not files:
            return False
        src = files[0]
        if src.suffix.lower() != ".mp3":
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", str(SAMPLE_RATE), "-ac", "1", "-b:a", "128k", str(out_mp3)],
                check=True,
            )
        else:
            src.replace(out_mp3)
        return out_mp3.is_file() and out_mp3.stat().st_size > 4000
    except RuntimeError:
        raise
    except Exception:
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def collect_chad_new(
    out_root: Path,
    expansion_root: Path,
    exclusion_json: Path = DEFAULT_EXCLUSION_JSON,
    max_groups: int = 400,
    max_covers_per_frag: int = 4,
    min_correlation: float = 0.70,
    workers: int = 3,
) -> List[dict]:
    """Download unused CHAD cover <-> original pairs strictly excluding the 300 legacy songs."""
    yt_dlp_bin = shutil.which("yt-dlp")
    if not yt_dlp_bin:
        print("[WARN] yt-dlp khong co trong PATH; bo qua CHAD cover<->original (hay cai `pip install yt-dlp`).", flush=True)
        return []

    if not exclusion_json.is_file():
        raise FileNotFoundError(f"Thieu file loc chong ro ri CHAD 300 bai cu: {exclusion_json}")
    excl = json.loads(exclusion_json.read_text(encoding="utf-8"))
    excluded_groups: Set[str] = set(excl.get("excluded_group_ids", []))
    excluded_yt_ids: Set[str] = set(excl.get("excluded_youtube_ids", []))
    print(f"[CHAD] Loaded exclusion guard: {len(excluded_groups)} legacy groups, {len(excluded_yt_ids)} legacy YouTube IDs", flush=True)

    chad_dir = out_root / "chad_new"
    chad_dir.mkdir(parents=True, exist_ok=True)
    csv_path = download_resumable(CHAD_CSV_URL, chad_dir / "dataset.csv")

    by_group_frag: Dict[Tuple[str, str], Dict[str, List[dict]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            gid = str(row.get("group_id", "")).strip()
            ytid = str(row.get("youtube_id", "")).strip()
            atype = str(row.get("audio_type", "")).strip().lower()
            if not gid or gid in excluded_groups or ytid in excluded_yt_ids:
                continue
            if str(row.get("is_available", "True")).strip().lower() != "true":
                continue
            try:
                corr = float(row.get("correlation", 0.0) or 0.0)
            except ValueError:
                corr = 0.0
            if atype == "cover" and corr < min_correlation:
                continue
            if atype not in ("original", "cover"):
                continue
            by_group_frag.setdefault((gid, str(row.get("fragment_id", "1")).strip()), {"original": [], "cover": []})[atype].append(row)

    # Keep groups that have at least 1 valid (original + >=1 cover) fragment
    valid_groups: Dict[str, List[Tuple[str, dict, List[dict]]]] = {}
    for (gid, fid), bucket in by_group_frag.items():
        if bucket["original"] and bucket["cover"]:
            covers = sorted(bucket["cover"], key=lambda r: float(r.get("correlation", 0) or 0), reverse=True)[:max_covers_per_frag]
            valid_groups.setdefault(gid, []).append((fid, bucket["original"][0], covers))

    chosen_gids = sorted(valid_groups.keys())
    if max_groups > 0:
        chosen_gids = chosen_gids[:max_groups]
    print(f"[CHAD] Eligible unseen groups={len(valid_groups)} | Targeting {len(chosen_gids)} new songs...", flush=True)

    rows_out: List[dict] = []
    consec_blocks = 0

    for g_idx, gid in enumerate(chosen_gids, start=1):
        song_name = f"chad_{gid}"
        if consec_blocks >= 8:
            print("[WARN] Phat hien nhieu chan rate-limit/auth lien tiep tu YouTube -> tam dung tai CHAD an toan, giu phan da xong.", flush=True)
            break

        for fid, orig_row, cover_rows in valid_groups[gid]:
            st_o, en_o = _parse_interval(orig_row.get("interval", "(0, 15)"))
            ref_mp3 = chad_dir / "refs" / song_name / f"{orig_row['id']}.mp3"
            try:
                ok_ref = _download_yt_clip(orig_row["youtube_id"], st_o, en_o, ref_mp3, yt_dlp_bin)
                consec_blocks = 0
            except RuntimeError:
                consec_blocks += 1
                ok_ref = False
            if not ok_ref:
                continue

            def _dl_cov(cov):
                st_c, en_c = _parse_interval(cov.get("interval", "(0, 15)"))
                q_mp3 = chad_dir / "queries" / song_name / f"{cov['id']}.mp3"
                ok = _download_yt_clip(cov["youtube_id"], st_c, en_c, q_mp3, yt_dlp_bin)
                return (cov, q_mp3, ok)

            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = [ex.submit(_dl_cov, cov) for cov in cover_rows]
                for fut in as_completed(futs):
                    try:
                        cov, q_mp3, ok = fut.result()
                        consec_blocks = 0
                    except RuntimeError:
                        consec_blocks += 1
                        continue
                    if ok:
                        rows_out.append({
                            "song": song_name,
                            "query_path": q_mp3.relative_to(expansion_root).as_posix(),
                            "reference_path": ref_mp3.relative_to(expansion_root).as_posix(),
                            "start_second": 0.0,
                            "end_second": round(max(1.0, en_o - st_o), 3),
                            "source_type": "chad_cover_filtered",
                        })

        if g_idx % 25 == 0 or g_idx == len(chosen_gids):
            print(f"  [CHAD] {g_idx}/{len(chosen_gids)} songs processed -> {len(rows_out)} pairs", flush=True)

    return rows_out


def write_manifest(rows: Sequence[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["song", "query_path", "reference_path", "start_second", "end_second", "source_type"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect HumTrans + unseen CHAD cover<->original for V8 fine-tuning.")
    parser.add_argument("--expansion-root", type=Path, default=DEFAULT_EXPANSION_ROOT)
    parser.add_argument("--sources", nargs="+", default=["humtrans", "chad"], choices=["humtrans", "chad"])
    parser.add_argument("--humtrans-max-songs", type=int, default=0, help="0 = all 500 compositions")
    parser.add_argument("--chad-max-groups", type=int, default=400, help="-1 = all 5,253 unseen groups")
    parser.add_argument("--chad-covers-per-frag", type=int, default=4)
    parser.add_argument("--chad-min-corr", type=float, default=0.70)
    parser.add_argument("--include-vn-manifest", action="store_true", help="Also merge vn_music rows from v8_expanded_manifest.csv")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    exp_root = args.expansion_root.resolve()
    ext_root = exp_root / "external_sources"
    out_dir = exp_root / "04_generated_v8_dataset"
    all_train_rows: List[dict] = []

    if "humtrans" in args.sources:
        ht_train, ht_test = collect_humtrans(
            ext_root,
            exp_root,
            max_songs=(args.humtrans_max_songs if args.humtrans_max_songs > 0 else None),
            workers=args.workers,
        )
        all_train_rows.extend(ht_train)
        if ht_test:
            write_manifest(ht_test, out_dir / "humtrans_external_test_manifest.csv")
            print(f"[INFO] Saved {len(ht_test)} HumTrans TEST rows -> {out_dir / 'humtrans_external_test_manifest.csv'}", flush=True)

    if "chad" in args.sources:
        chad_rows = collect_chad_new(
            ext_root,
            exp_root,
            exclusion_json=exp_root / "chad_excluded_300_groups.json",
            max_groups=args.chad_max_groups,
            max_covers_per_frag=args.chad_covers_per_frag,
            min_correlation=args.chad_min_corr,
            workers=min(4, args.workers),
        )
        all_train_rows.extend(chad_rows)

    if args.include_vn_manifest:
        vn_csv = out_dir / "v8_expanded_manifest.csv"
        if vn_csv.is_file():
            with vn_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if "vn_music" in str(row.get("reference_path", "")).replace("\\", "/"):
                        all_train_rows.append(row)

    out_manifest = out_dir / "v8_combined_external_manifest.csv"
    write_manifest(all_train_rows, out_manifest)
    print(f"\n[DONE] Wrote {len(all_train_rows)} combined rows across {len({r['song'] for r in all_train_rows})} songs -> {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
