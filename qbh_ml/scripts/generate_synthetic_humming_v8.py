#!/usr/bin/env python3
"""V8 Data Expansion Pipeline: DALI Note-Level & Audio-F0 Synthetic Humming Generator.

Generates realistic 16 kHz synthetic humming queries ("hmm / mmm / la") with
ground-truth timestamps (`start_second`, `end_second`) to expand QBH training
from ~244 songs to 2,000–5,000+ songs for 10k–50k gallery stability.

Supported input modes:
  1. `from-dali`:  Reads DALI note-level JSON annotations (`notes`: [{time: [s, e], freq: Hz}])
                   paired with full-song audio files.
  2. `from-audio`: Extracts F0 contours directly from vocal stems / reference audio via
                   `librosa.pyin` and synthesizes multi-timbre humming variations.

Outputs:
  - Synthesized 16 kHz mono WAV queries in `<output_dir>/queries/<song_id>/`
  - `<output_dir>/dali_synthetic_manifest.csv` with columns:
      song, query_path, reference_path, start_second, end_second, source_type
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def _biquad_bandpass(sr: int, center_hz: float, q: float) -> Tuple[np.ndarray, np.ndarray]:
    """Second-order IIR formant resonator."""
    w0 = 2.0 * math.pi * center_hz / sr
    alpha = math.sin(w0) / (2.0 * max(q, 0.5))
    b = np.array([alpha, 0.0, -alpha], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * math.cos(w0), 1.0 - alpha], dtype=np.float64)
    return b / a[0], a / a[0]


def synthesize_humming_from_f0(
    f0_hz: np.ndarray,
    voiced_mask: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = 160,
    rng: Optional[np.random.Generator] = None,
    pitch_shift_semitones: float = 0.0,
    tempo_scale: float = 1.0,
    degrade_8khz: bool = False,
) -> np.ndarray:
    """Synthesize realistic human-like humming from a frame-level F0 contour.

    Combines harmonic glottal source + nasal/vocal-tract formants (300/1100/2400 Hz)
    + vibrato (5-6 Hz) + pitch drift + breath/room noise.
    """
    rng = rng or np.random.default_rng()
    f0 = np.asarray(f0_hz, dtype=np.float64).copy()
    voiced = np.asarray(voiced_mask, dtype=bool).copy()
    if len(f0) < 4 or not np.any(voiced):
        raise ValueError("F0 contour has no voiced frames")

    # Local tempo jitter by resampling the F0 curve
    if abs(tempo_scale - 1.0) > 1e-3:
        new_len = max(4, int(round(len(f0) / tempo_scale)))
        x_old = np.linspace(0.0, 1.0, len(f0))
        x_new = np.linspace(0.0, 1.0, new_len)
        f0 = np.interp(x_new, x_old, np.nan_to_num(f0, nan=0.0))
        voiced = np.interp(x_new, x_old, voiced.astype(np.float64)) > 0.5

    n_samples = len(f0) * hop_length
    t = np.arange(n_samples, dtype=np.float64) / sr
    frame_t = np.linspace(0.0, t[-1], len(f0))

    # Interpolate F0 and voiced envelope to sample rate
    valid_f0 = np.where(voiced & (f0 > 50.0), f0, 0.0)
    f0_filled = valid_f0.copy()
    if np.any(valid_f0 > 0):
        idx = np.arange(len(valid_f0))
        nz = valid_f0 > 0
        f0_filled = np.interp(idx, idx[nz], valid_f0[nz])
    f0_s = np.interp(t, frame_t, f0_filled)
    env_s = np.interp(t, frame_t, voiced.astype(np.float64))
    # Smooth onset/offset envelope (~25 ms)
    smooth_win = max(3, int(0.025 * sr))
    env_s = np.convolve(env_s, np.ones(smooth_win) / smooth_win, mode="same")

    # Apply key transposition, slow pitch drift, and natural vibrato
    transposed_f0 = f0_s * (2.0 ** (pitch_shift_semitones / 12.0))
    drift_hz = rng.uniform(0.15, 0.45)
    drift_depth = rng.uniform(0.0, 0.018)  # up to ~0.3 semitone slow drift
    vib_hz = rng.uniform(4.8, 6.2)
    vib_depth = rng.uniform(0.004, 0.015)
    inst_f0 = transposed_f0 * (
        1.0
        + drift_depth * np.sin(2.0 * math.pi * drift_hz * t + rng.uniform(0, 2 * math.pi))
        + vib_depth * np.sin(2.0 * math.pi * vib_hz * t)
    )
    inst_f0 = np.clip(inst_f0, 65.0, 1200.0)

    # Harmonic additive synthesis (warm closed-mouth / nasal hum spectrum)
    phase = 2.0 * math.pi * np.cumsum(inst_f0) / sr
    rolloff = rng.uniform(1.35, 1.95)
    signal = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 7):
        amp = (1.0 / (k ** rolloff)) * rng.uniform(0.85, 1.15)
        signal += amp * np.sin(k * phase)
    signal *= env_s

    # Nasal / vocal-tract formant shaping ("hmm" / "la" vowel-like resonances)
    f1 = rng.uniform(260.0, 380.0)
    f2 = rng.uniform(950.0, 1450.0)
    f3 = rng.uniform(2200.0, 2750.0)
    b1, a1 = _biquad_bandpass(sr, f1, q=rng.uniform(2.5, 4.5))
    b2, a2 = _biquad_bandpass(sr, f2, q=rng.uniform(3.0, 6.0))
    b3, a3 = _biquad_bandpass(sr, f3, q=rng.uniform(4.0, 7.0))
    shaped = (
        0.65 * scipy.signal.lfilter(b1, a1, signal)
        + 0.25 * scipy.signal.lfilter(b2, a2, signal)
        + 0.10 * scipy.signal.lfilter(b3, a3, signal)
    )

    # Add realistic breath & microphone floor noise
    peak = np.max(np.abs(shaped))
    if peak <= 1e-8:
        raise ValueError("Synthesized signal is silent")
    shaped = shaped / peak
    breath = rng.normal(0.0, 1.0, size=n_samples)
    b_hp, a_hp = scipy.signal.butter(2, 1200.0 / (sr / 2), btype="high")
    breath = scipy.signal.lfilter(b_hp, a_hp, breath)
    breath /= max(1e-8, np.max(np.abs(breath)))
    snr_db = rng.uniform(18.0, 32.0)
    noise_gain = 10.0 ** (-snr_db / 20.0)
    y = shaped + noise_gain * (0.6 * breath * np.clip(env_s + 0.15, 0.0, 1.0) + 0.4 * rng.normal(0.0, 0.3, n_samples))

    # Optional 8 kHz telephone/low-end mic channel degradation
    if degrade_8khz:
        y = scipy.signal.resample_poly(y, 1, 2)
        y = scipy.signal.resample_poly(y, 2, 1)[:n_samples]

    y = y / max(1e-6, np.max(np.abs(y))) * 0.92
    return y.astype(np.float32)


def notes_to_f0_contour(
    notes: Sequence[dict],
    start_sec: float,
    end_sec: float,
    sr: int = SAMPLE_RATE,
    hop_length: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert DALI-style note list [{time: [s, e], freq: Hz}] in [start_sec, end_sec] to F0 + voiced mask."""
    dur = max(0.5, float(end_sec) - float(start_sec))
    n_frames = max(4, int(round(dur * sr / hop_length)))
    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    for note in notes:
        t_pair = note.get("time") or [note.get("start", 0.0), note.get("end", 0.0)]
        ns, ne = float(t_pair[0]), float(t_pair[1])
        freq = float(note.get("freq", 0.0))
        if freq <= 50.0 or ne <= start_sec or ns >= end_sec:
            continue
        i0 = max(0, int(math.floor((ns - start_sec) * sr / hop_length)))
        i1 = min(n_frames, int(math.ceil((ne - start_sec) * sr / hop_length)))
        if i1 > i0:
            f0[i0:i1] = freq
            voiced[i0:i1] = True
    return f0, voiced


def extract_f0_from_audio(
    audio_path: Path,
    start_sec: float,
    duration_sec: float = 10.0,
    sr: int = SAMPLE_RATE,
    hop_length: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract F0 contour from an audio clip using librosa.pyin."""
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, offset=start_sec, duration=duration_sec)
    if len(y) < sr * 2:
        raise ValueError(f"Clip too short: {audio_path}")
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
        sr=sr, hop_length=hop_length,
    )
    voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0)
    f0_clean = np.nan_to_num(f0, nan=0.0)
    return f0_clean, voiced


def generate_from_dali(
    dali_json_dir: Path,
    audio_dir: Path,
    output_dir: Path,
    variants_per_segment: int = 2,
    segment_seconds: float = 10.0,
    stride_seconds: float = 15.0,
    seed: int = 42,
) -> List[dict]:
    """Generate time-aligned synthetic humming from DALI JSON note files + audio."""
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    queries_root = output_dir / "queries"
    queries_root.mkdir(parents=True, exist_ok=True)

    for json_path in sorted(dali_json_dir.glob("*.json")):
        song_id = f"DALI-{json_path.stem}"
        ref_path = None
        for ext in AUDIO_EXTENSIONS:
            cand = audio_dir / f"{json_path.stem}{ext}"
            if cand.is_file():
                ref_path = cand.resolve()
                break
        if ref_path is None:
            continue
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        notes = payload.get("notes") or payload.get("annotations", {}).get("notes", [])
        if not notes:
            continue
        max_time = max(float((n.get("time") or [0.0, n.get("end", 0.0)])[1]) for n in notes)
        t_cur = 0.0
        seg_idx = 0
        while t_cur + segment_seconds <= max_time:
            t_end = t_cur + segment_seconds
            f0, voiced = notes_to_f0_contour(notes, t_cur, t_end)
            if float(np.mean(voiced)) >= 0.35:
                song_out = queries_root / song_id
                song_out.mkdir(parents=True, exist_ok=True)
                for v in range(variants_per_segment):
                    shift = float(rng.choice([-4, -2, -1, 0, 1, 2, 4]) + rng.uniform(-0.35, 0.35))
                    tempo = float(rng.uniform(0.85, 1.18))
                    degrade = bool(rng.random() < 0.25)
                    wav = synthesize_humming_from_f0(
                        f0, voiced, rng=rng,
                        pitch_shift_semitones=shift, tempo_scale=tempo, degrade_8khz=degrade,
                    )
                    out_wav = (song_out / f"seg{seg_idx:03d}_v{v}.wav").resolve()
                    sf.write(str(out_wav), wav, SAMPLE_RATE, subtype="PCM_16")
                    rows.append({
                        "song": song_id,
                        "query_path": str(out_wav),
                        "reference_path": str(ref_path),
                        "start_second": round(t_cur, 3),
                        "end_second": round(t_end, 3),
                        "source_type": "dali_synthetic",
                    })
                seg_idx += 1
            t_cur += stride_seconds
    return rows


def generate_from_audio_dir(
    audio_dir: Path,
    output_dir: Path,
    variants_per_segment: int = 2,
    segment_seconds: float = 10.0,
    max_segments_per_song: int = 4,
    seed: int = 42,
) -> List[dict]:
    """Generate synthetic humming directly from vocal stems or full songs."""
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    queries_root = output_dir / "queries"
    queries_root.mkdir(parents=True, exist_ok=True)

    for audio_path in sorted(p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS):
        song_id = f"SYNTH-{audio_path.stem}"
        dur = float(librosa.get_duration(path=str(audio_path)))
        if dur < segment_seconds + 2.0:
            continue
        starts = np.linspace(max(0.0, dur * 0.15), max(0.0, dur - segment_seconds - 1.0), num=max_segments_per_song)
        song_out = queries_root / song_id
        song_out.mkdir(parents=True, exist_ok=True)
        for seg_idx, start_sec in enumerate(starts):
            try:
                f0, voiced = extract_f0_from_audio(audio_path, float(start_sec), segment_seconds)
            except Exception:
                continue
            if float(np.mean(voiced)) < 0.30:
                continue
            for v in range(variants_per_segment):
                shift = float(rng.choice([-3, -1, 0, 1, 3]) + rng.uniform(-0.3, 0.3))
                tempo = float(rng.uniform(0.88, 1.15))
                degrade = bool(rng.random() < 0.25)
                wav = synthesize_humming_from_f0(
                    f0, voiced, rng=rng,
                    pitch_shift_semitones=shift, tempo_scale=tempo, degrade_8khz=degrade,
                )
                out_wav = (song_out / f"seg{seg_idx:03d}_v{v}.wav").resolve()
                sf.write(str(out_wav), wav, SAMPLE_RATE, subtype="PCM_16")
                rows.append({
                    "song": song_id,
                    "query_path": str(out_wav),
                    "reference_path": str(audio_path.resolve()),
                    "start_second": round(float(start_sec), 3),
                    "end_second": round(float(start_sec) + segment_seconds, 3),
                    "source_type": "audio_f0_synthetic",
                })
    return rows


def write_manifest(rows: Sequence[dict], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["song", "query_path", "reference_path", "start_second", "end_second", "source_type"]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="V8 DALI / Synthetic Humming Dataset Builder")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_dali = sub.add_parser("from-dali", help="Generate from DALI note-level JSON + audio")
    p_dali.add_argument("--dali-json-dir", type=Path, required=True)
    p_dali.add_argument("--audio-dir", type=Path, required=True)
    p_dali.add_argument("--output-dir", type=Path, required=True)
    p_dali.add_argument("--variants", type=int, default=2)
    p_dali.add_argument("--segment-seconds", type=float, default=10.0)
    p_dali.add_argument("--stride-seconds", type=float, default=15.0)
    p_dali.add_argument("--seed", type=int, default=42)

    p_audio = sub.add_parser("from-audio", help="Generate from vocal stems / audio files via pYIN F0")
    p_audio.add_argument("--audio-dir", type=Path, required=True)
    p_audio.add_argument("--output-dir", type=Path, required=True)
    p_audio.add_argument("--variants", type=int, default=2)
    p_audio.add_argument("--segment-seconds", type=float, default=10.0)
    p_audio.add_argument("--max-segments", type=int, default=4)
    p_audio.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.mode == "from-dali":
        rows = generate_from_dali(
            args.dali_json_dir, args.audio_dir, args.output_dir,
            variants_per_segment=args.variants,
            segment_seconds=args.segment_seconds,
            stride_seconds=args.stride_seconds,
            seed=args.seed,
        )
    else:
        rows = generate_from_audio_dir(
            args.audio_dir, args.output_dir,
            variants_per_segment=args.variants,
            segment_seconds=args.segment_seconds,
            max_segments_per_song=args.max_segments,
            seed=args.seed,
        )
    manifest_path = args.output_dir / "dali_synthetic_manifest.csv"
    write_manifest(rows, manifest_path)
    print(f"[DONE] Generated {len(rows)} synthetic humming queries -> {manifest_path}")


if __name__ == "__main__":
    main()
