#!/usr/bin/env python3
"""Explore & reorganize local HumTrans (`all_wav.zip` + `all_midi.zip`) for Kaggle V8 training.

Converts 14,614 44.1kHz WAV human humming recordings + 500 multi-segment MIDI
compositions into a compact, 16 kHz mono MP3 Kaggle-ready dataset under
`kaggle_humtrans_v8/` with relative paths compatible with V8's `_resolve_extra_audio`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple
import wave
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WAV_ZIP = REPO_ROOT.parent / "all_wav.zip"
DEFAULT_MIDI_ZIP = REPO_ROOT / "data_expansion_v8" / "external_sources" / "humtrans" / "all_midi.zip"
DEFAULT_KEYS_JSON = REPO_ROOT / "data_expansion_v8" / "external_sources" / "humtrans" / "train_valid_test_keys.json"
DEFAULT_OUT_DIR = REPO_ROOT / "kaggle_humtrans_v8"
SAMPLE_RATE = 16000
_TWO_PI = 2.0 * math.pi


def parse_midi_notes_pure(data: bytes) -> Tuple[List[Tuple[float, float, int, int]], float]:
    """Dependency-free SMF MIDI parser returning [(start_s, end_s, note, vel)] and duration."""
    if data[:4] != b"MThd":
        raise ValueError("Invalid MIDI header")
    hdr_len = struct.unpack(">I", data[4:8])[0]
    _, ntrks, division = struct.unpack(">HHH", data[8:14])
    pos = 8 + hdr_len
    tempo = 500000
    events: List[Tuple[int, str, int, int]] = []

    for _ in range(ntrks):
        if data[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        trk_end = pos + 8 + trk_len
        p = pos + 8
        abs_tick = 0
        running = 0
        while p < trk_end:
            delta = 0
            while True:
                b = data[p]
                p += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            abs_tick += delta
            st = data[p]
            if st < 0x80:
                st = running
            else:
                p += 1
                if st < 0xF0:
                    running = st
            if st == 0xFF:
                mtype = data[p]
                p += 1
                mlen = 0
                while True:
                    b = data[p]
                    p += 1
                    mlen = (mlen << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                if mtype == 0x51 and mlen == 3:
                    tval = int.from_bytes(data[p : p + 3], "big")
                    events.append((abs_tick, "tempo", tval, 0))
                p += mlen
            elif st in (0xF0, 0xF7):
                mlen = 0
                while True:
                    b = data[p]
                    p += 1
                    mlen = (mlen << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                p += mlen
            else:
                hi = st & 0xF0
                d1 = data[p]
                p += 1
                d2 = data[p] if hi not in (0xC0, 0xD0) else 0
                if hi not in (0xC0, 0xD0):
                    p += 1
                if hi == 0x90 and d2 > 0:
                    events.append((abs_tick, "on", d1, d2))
                elif hi == 0x80 or (hi == 0x90 and d2 == 0):
                    events.append((abs_tick, "off", d1, 0))
        pos = trk_end

    events.sort(key=lambda x: x[0])
    cur_s, last_t = 0.0, 0
    active: Dict[int, Tuple[float, int]] = {}
    notes: List[Tuple[float, float, int, int]] = []
    for tk, kind, v1, v2 in events:
        if tk > last_t:
            cur_s += ((tk - last_t) / max(1, division)) * (tempo / 1e6)
            last_t = tk
        if kind == "tempo":
            tempo = v1
        elif kind == "on":
            if v1 in active:
                st_s, vel = active.pop(v1)
                if cur_s > st_s + 0.02:
                    notes.append((st_s, cur_s, v1, vel))
            active[v1] = (cur_s, v2)
        elif kind == "off":
            if v1 in active:
                st_s, vel = active.pop(v1)
                if cur_s > st_s + 0.02:
                    notes.append((st_s, cur_s, v1, vel))
    for note, (st_s, vel) in active.items():
        notes.append((st_s, st_s + 0.4, note, vel))
    total_dur = max([cur_s] + [n[1] for n in notes], default=0.0)
    return notes, total_dur


def synthesize_midi_polyphonic(mid_bytes: bytes, sr: int = SAMPLE_RATE) -> List[float]:
    """Dependency-free synthesis of MIDI notes into 16 kHz mono piano+bass accompaniment."""
    notes, total_dur = parse_midi_notes_pure(mid_bytes)
    n_samples = max(sr, int(math.ceil((total_dur + 0.5) * sr)))
    buf = [0.0] * n_samples
    harmonics = ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10), (5, 0.05))
    inv_sr = 1.0 / sr
    nyq = sr * 0.45

    for st, en, pitch, vel in notes:
        i0 = max(0, int(round(st * sr)))
        i1 = min(n_samples, int(round((en + 0.08) * sr)))
        length = i1 - i0
        if length <= 16:
            continue
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        active_h = [(k * _TWO_PI * f0, w) for k, w in harmonics if k * f0 < nyq]
        if f0 >= 140.0:
            active_h.append((0.5 * _TWO_PI * f0, 0.22))
        amp = (vel / 127.0) * 0.65
        attack_n = max(1, int(0.015 * sr))
        rel_n = min(length, max(16, int(0.06 * sr)))
        rel_start = length - rel_n
        decay_k = -2.2 * inv_sr
        for j in range(length):
            t = j * inv_sr
            env = (j / attack_n if j < attack_n else 1.0) * math.exp(decay_k * j)
            if j >= rel_start:
                env *= (length - j) / rel_n
            val = 0.0
            for omega, w in active_h:
                val += w * math.sin(omega * t)
            buf[i0 + j] += amp * env * val

    peak = max((abs(x) for x in buf), default=0.0)
    if peak > 1e-6:
        scale = 0.88 / peak
        buf = [x * scale for x in buf]
    return buf


def write_wav_pcm16(path: Path, wav: List[float], sr: int = SAMPLE_RATE) -> None:
    pcm = struct.pack(f"<{len(wav)}h", *(max(-32767, min(32767, int(x * 32767.0))) for x in wav))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def encode_pcm_to_mp3(wav: List[float], out_mp3: Path, sr: int = SAMPLE_RATE, bitrate: str = "128k") -> None:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        write_wav_pcm16(tmp_wav, wav, sr=sr)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", str(sr), "-ac", "1", "-b:a", bitrate, str(out_mp3)],
            check=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)


def transcode_wav_bytes_to_mp3(wav_bytes: bytes, out_mp3: Path, sr: int = SAMPLE_RATE, bitrate: str = "96k") -> None:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_mp3.with_suffix(".tmp.mp3")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-ar", str(sr), "-ac", "1", "-b:a", bitrate, str(tmp_mp3)],
        input=wav_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        tmp_mp3.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed for {out_mp3.name}: {proc.stderr.decode(errors='ignore')[:200]}")
    tmp_mp3.replace(out_mp3)


def prepare_kaggle_dataset(
    wav_zip: Path,
    midi_zip: Path,
    keys_json: Path,
    out_dir: Path,
    max_songs: Optional[int] = None,
    workers: int = 8,
    create_zip: bool = False,
) -> dict:
    """Convert HumTrans archives into a Kaggle-ready 16 kHz MP3 dataset folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = out_dir / "references"
    queries_dir = out_dir / "queries"
    refs_dir.mkdir(parents=True, exist_ok=True)
    queries_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(keys_json.read_text(encoding="utf-8"))
    by_music: Dict[str, Dict[str, List[Tuple[str, str]]]] = {}
    for sp in ("TRAIN", "VALID", "TEST"):
        for key in splits.get(sp, []):
            parts = key.split("_")
            if len(parts) < 4:
                continue
            by_music.setdefault(parts[1], {}).setdefault(parts[2], []).append((sp, key))

    music_ids = sorted(by_music.keys())
    if max_songs is not None and max_songs > 0:
        music_ids = music_ids[:max_songs]

    train_rows: List[dict] = []
    test_rows: List[dict] = []

    with zipfile.ZipFile(midi_zip, "r") as mz, zipfile.ZipFile(wav_zip, "r") as wz:
        midi_names = {Path(n).stem: n for n in mz.namelist() if n.endswith(".mid")}
        wav_names = {Path(n).stem: n for n in wz.namelist() if n.lower().endswith(".wav")}

        print(f"[PREPARE] Building Kaggle HumTrans dataset: {len(music_ids)} songs -> {out_dir}", flush=True)
        for m_idx, music_id in enumerate(music_ids, start=1):
            song_name = f"humtrans_{music_id}"
            ref_mp3 = refs_dir / f"{song_name}.mp3"
            seg_ids = sorted(by_music[music_id].keys())
            seg_offsets: Dict[str, Tuple[float, float]] = {}

            if not ref_mp3.is_file() or ref_mp3.stat().st_size < 1000:
                ref_parts: List[float] = []
                cur_sec = 0.0
                for seg_id in seg_ids:
                    cand_keys = sorted([k for _, k in by_music[music_id][seg_id]], key=lambda x: (len(x.split("_")), x))
                    chosen_mid = next((midi_names[k] for k in cand_keys if k in midi_names), None)
                    if chosen_mid is None:
                        continue
                    seg_wav = synthesize_midi_polyphonic(mz.read(chosen_mid), sr=SAMPLE_RATE)
                    seg_dur = len(seg_wav) / SAMPLE_RATE
                    seg_offsets[seg_id] = (cur_sec, cur_sec + seg_dur)
                    ref_parts.extend(seg_wav)
                    ref_parts.extend([0.0] * int(0.5 * SAMPLE_RATE))
                    cur_sec += seg_dur + 0.5
                if not ref_parts:
                    continue
                if len(ref_parts) < int(11.0 * SAMPLE_RATE):
                    ref_parts.extend([0.0] * (int(11.0 * SAMPLE_RATE) - len(ref_parts)))
                encode_pcm_to_mp3(ref_parts, ref_mp3, sr=SAMPLE_RATE, bitrate="128k")
            else:
                cur_sec = 0.0
                for seg_id in seg_ids:
                    cand_keys = sorted([k for _, k in by_music[music_id][seg_id]], key=lambda x: (len(x.split("_")), x))
                    chosen_mid = next((midi_names[k] for k in cand_keys if k in midi_names), None)
                    if chosen_mid is None:
                        continue
                    _, dur_s = parse_midi_notes_pure(mz.read(chosen_mid))
                    seg_dur = max(1.0, dur_s + 0.5)
                    seg_offsets[seg_id] = (cur_sec, cur_sec + seg_dur)
                    cur_sec += seg_dur + 0.5

            # Extract WAV bytes sequentially from ZipFile (not thread-safe across shared handle), then encode MP3 in parallel.
            jobs = []
            for seg_id in seg_ids:
                if seg_id not in seg_offsets:
                    continue
                st_s, en_s = seg_offsets[seg_id]
                for sp, key in by_music[music_id][seg_id]:
                    if key not in wav_names:
                        continue
                    q_mp3 = queries_dir / song_name / f"{key}.mp3"
                    raw_bytes = None if (q_mp3.is_file() and q_mp3.stat().st_size > 1000) else wz.read(wav_names[key])
                    jobs.append((sp, key, q_mp3, raw_bytes, st_s, en_s))

            def _worker(job):
                sp, key, q_mp3, raw_bytes, st_s, en_s = job
                if raw_bytes is not None:
                    transcode_wav_bytes_to_mp3(raw_bytes, q_mp3, sr=SAMPLE_RATE, bitrate="96k")
                return sp, {
                    "song": song_name,
                    "query_path": q_mp3.relative_to(out_dir).as_posix(),
                    "reference_path": ref_mp3.relative_to(out_dir).as_posix(),
                    "start_second": round(float(st_s), 3),
                    "end_second": round(float(en_s), 3),
                    "source_type": "humtrans_real_humming",
                }

            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                for sp, rec in ex.map(_worker, jobs):
                    if sp in ("TRAIN", "VALID"):
                        train_rows.append(rec)
                    else:
                        test_rows.append(rec)

            if m_idx % 25 == 0 or m_idx == len(music_ids):
                print(f"  [PROGRESS] {m_idx}/{len(music_ids)} songs | train_valid={len(train_rows)} | test={len(test_rows)}", flush=True)

    fieldnames = ["song", "query_path", "reference_path", "start_second", "end_second", "source_type"]
    for fname, rows in (("v8_humtrans_train_manifest.csv", train_rows), ("v8_humtrans_test_manifest.csv", test_rows)):
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    summary = {
        "train_valid_rows": len(train_rows),
        "train_valid_songs": len({r["song"] for r in train_rows}),
        "test_rows": len(test_rows),
        "test_songs": len({r["song"] for r in test_rows}),
        "total_size_mb": round(total_bytes / 1024**2, 2),
        "sample_rate": SAMPLE_RATE,
        "kaggle_usage": {
            "EXTRA_TRAIN_MANIFEST_OVERRIDE": "/kaggle/input/<ten-dataset-cua-ban>/v8_humtrans_train_manifest.csv",
            "EXTRA_DATA_ROOT_OVERRIDE": "/kaggle/input/<ten-dataset-cua-ban>",
        },
    }
    (out_dir / "humtrans_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# HumTrans Kaggle V8 Dataset (16 kHz Mono MP3)\n\n"
        f"- **Train+Valid:** {summary['train_valid_rows']} queries / {summary['train_valid_songs']} songs (`v8_humtrans_train_manifest.csv`)\n"
        f"- **Held-out Test:** {summary['test_rows']} queries / {summary['test_songs']} songs (`v8_humtrans_test_manifest.csv`)\n"
        f"- **Tong dung luong:** {summary['total_size_mb']} MB\n\n"
        "## Cach dung trong `conformer_bytehum_qbh_final_v8_kaggle.ipynb` (Cell 1)\n"
        "```python\n"
        "EXTRA_TRAIN_MANIFEST_OVERRIDE = '/kaggle/input/<ten-dataset>/v8_humtrans_train_manifest.csv'\n"
        "EXTRA_DATA_ROOT_OVERRIDE = '/kaggle/input/<ten-dataset>'\n"
        "```\n",
        encoding="utf-8",
    )

    if create_zip:
        zpath = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
            for fp in sorted(out_dir.rglob("*")):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(out_dir).as_posix())
        summary["zip_path"] = str(zpath)
        summary["zip_size_mb"] = round(zpath.stat().st_size / 1024**2, 2)

    print(f"[DONE] Kaggle HumTrans summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize HumTrans zip into compact 16 kHz MP3 Kaggle V8 dataset.")
    parser.add_argument("--wav-zip", type=Path, default=DEFAULT_WAV_ZIP)
    parser.add_argument("--midi-zip", type=Path, default=DEFAULT_MIDI_ZIP)
    parser.add_argument("--keys-json", type=Path, default=DEFAULT_KEYS_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-songs", type=int, default=0, help="0 = all 500 songs")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--zip", action="store_true", help="Also build kaggle_humtrans_v8.zip for direct upload")
    args = parser.parse_args()

    prepare_kaggle_dataset(
        wav_zip=args.wav_zip,
        midi_zip=args.midi_zip,
        keys_json=args.keys_json,
        out_dir=args.out_dir,
        max_songs=(args.max_songs if args.max_songs > 0 else None),
        workers=args.workers,
        create_zip=args.zip,
    )


if __name__ == "__main__":
    main()
