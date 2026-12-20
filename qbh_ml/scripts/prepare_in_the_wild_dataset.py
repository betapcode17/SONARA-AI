#!/usr/bin/env python3
"""Scaffold, validate, and package the 3-scenario In-the-Wild mic test dataset (Table 4.12).

Scenarios per song:
  - humming   : Ngan nga (mmm / la-la)
  - acapella  : Hat chay co loi (khong nhac nen)
  - whistling : Huyt sao

Usage:
  1) Initialize manifest + audio/ folder (15 unseen test/val gallery songs x 3 scenarios = 45 rows):
       python prepare_in_the_wild_dataset.py --init
  2) After recording real 10-15s clips into in_the_wild_dataset/audio/, validate & create ZIP:
       python prepare_in_the_wild_dataset.py --package
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import wave
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
SCENARIOS = [
    ("humming", "Ngan nga (mmm / la-la, 10-15s qua mic dien thoai/laptop)"),
    ("acapella", "Hat chay co loi (khong nhac nen, 10-15s qua mic)"),
    ("whistling", "Huyt sao giai dieu (10-15s qua mic)"),
]

DEFAULT_SONGS: List[Tuple[str, str, str]] = [
    ("01_dancing_queen", "ABBA - Dancing Queen", "test"),
    ("02_faded", "Alan Walker - Faded", "test"),
    ("03_7_rings", "Ariana Grande - 7 rings", "test"),
    ("04_how_you_like_that", "BLACKPINK - How You Like That", "test"),
    ("05_jingle_bell_rock", "Bobby Helms - jingle bell rock", "test"),
    ("06_bad_romance", "Lady Gaga - Bad Romance", "test"),
    ("07_summertime_sadness", "Lana Del Rey - Summertime Sadness", "test"),
    ("08_someone_you_loved", "Lewis Capaldi - Someone You Loved", "test"),
    ("09_senorita", "Shawn Mendes, Camila Cabello - Senorita", "test"),
    ("10_see_you_again", "Wiz Khalifa - See You Again ft. Charlie Puth Furious 7 Sound", "test"),
    ("11_happy_birthday", "MIR-QBSH-00020", "test"),
    ("12_rolling_in_the_deep", "Adele - Rolling in the Deep", "val"),
    ("13_my_heart_will_go_on", "Celine Dion - My Heart Will Go On (from the 2007 DVD Live In", "val"),
    ("14_memories", "Maroon 5 - Memories", "val"),
    ("15_cheap_thrills", "Sia - Cheap Thrills (Official Lyric Video) ft. Sean Paul", "val"),
]


def load_gallery_keys(v61_path: Path) -> Optional[Set[str]]:
    if not v61_path.exists():
        return None
    if v61_path.is_file() and v61_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(v61_path, "r") as zf:
            names = set(zf.namelist())
            pref = "datasets/" if "datasets/song_name_mapping.json" in names else ""
            chad = set(json.loads(zf.read(pref + "song_name_mapping.json").decode("utf-8")).values())
            mir = {r["song_key"] for r in json.loads(zf.read(pref + "mir_qbsh_extension/manifest.json").decode("utf-8")).get("songs", [])}
            return chad | mir
    chad_f = v61_path / "song_name_mapping.json"
    mir_f = v61_path / "mir_qbsh_extension" / "manifest.json"
    if chad_f.is_file() and mir_f.is_file():
        chad = set(json.loads(chad_f.read_text(encoding="utf-8")).values())
        mir = {r["song_key"] for r in json.loads(mir_f.read_text(encoding="utf-8")).get("songs", [])}
        return chad | mir
    return None


def wav_duration_sec(path: Path) -> Optional[float]:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as w:
            fr = w.getframerate()
            nf = w.getnframes()
            return round(nf / float(fr), 2) if fr > 0 else None
    except Exception:
        return None


def init_dataset(out_dir: Path, v61_path: Path) -> None:
    gallery = load_gallery_keys(v61_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for slug, gallery_key, split_name in DEFAULT_SONGS:
        if gallery is not None and gallery_key not in gallery:
            raise ValueError(f"Song key missing from V6.1 gallery: {gallery_key}")
        for sc_name, sc_note in SCENARIOS:
            rows.append({
                "filename": f"audio/{slug}_{sc_name}.wav",
                "song_title": gallery_key,
                "scenario": sc_name,
                "split_source": split_name,
                "device": "phone_mic",
                "duration_sec": "",
                "notes": sc_note,
            })

    manifest_path = out_dir / "in_the_wild_manifest.csv"
    fieldnames = ["filename", "song_title", "scenario", "split_source", "device", "duration_sec", "notes"]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    readme_lines = [
        "# Bo thu am Micro thuc te — Bang 4.12 (3 kich ban)",
        "",
        f"Thu muc nay da chuan bi san **{len(DEFAULT_SONGS)} bai hat** (11 bai `test`, 4 bai `val` — 100% chua tung thay khi train, va co mat chinh xac trong `GALLERY_PATHS` 348 bai).",
        f"Moi bai gom **3 kich ban** (`humming`, `acapella`, `whistling`) = **{len(rows)} mau** (10-15 giay/mau).",
        "",
        "## Cach thu am & dong goi thanh file ZIP",
        "1. Dung micro dien thoai (hoac laptop) thu moi doan **10–15 giay** (khong bat nhac nen), luu vao thu muc `audio/` theo dung ten file duoi day (ho tro `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg` — chi can dung phan ten truoc dau cham).",
        "2. Sau khi thu xong (co the thu truoc 10–15 bai), chay lenh:",
        "   ```bash",
        "   py -3.11 E:\\HOCKY7\\PBL6\\qbh_ml\\scripts\\prepare_in_the_wild_dataset.py --package",
        "   ```",
        "   Script se tu kiem tra file ton tai, do thoi luong WAV, loc manifest chi giu cac file da thu va nen ra `E:\\HOCKY7\\PBL6\\qbh_ml\\in_the_wild_dataset.zip`.",
        "3. Upload `in_the_wild_dataset.zip` len Colab/Kaggle va chay `master_unified_evaluation_kaggle.ipynb` (Cell 9 tu tim `in_the_wild_manifest.csv` va cham Raw vs `With_QueryDSP` tach theo tung `scenario`).",
        "",
        "## Danh sach 15 bai & ten file quy uoc",
        "",
        "| STT | Ten bai trong Gallery (`song_title`) | Split | File `humming` | File `acapella` | File `whistling` |",
        "| :---: | :--- | :---: | :--- | :--- | :--- |",
    ]
    for idx, (slug, gallery_key, split_name) in enumerate(DEFAULT_SONGS, 1):
        disp = f"{gallery_key} *(Happy Birthday)*" if gallery_key == "MIR-QBSH-00020" else gallery_key
        readme_lines.append(
            f"| {idx:02d} | `{disp}` | {split_name} | `audio/{slug}_humming.wav` | `audio/{slug}_acapella.wav` | `audio/{slug}_whistling.wav` |"
        )
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(f"[INIT OK] Created {manifest_path} ({len(rows)} rows across {len(DEFAULT_SONGS)} unseen gallery songs)")


def _find_matching_audio(dataset_dir: Path, declared_rel: str) -> Optional[Path]:
    p = dataset_dir / declared_rel
    if p.is_file() and p.stat().st_size > 0:
        return p
    stem_target = p.with_suffix("")
    for ext in AUDIO_EXTS:
        cand = Path(str(stem_target) + ext)
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def package_dataset(dataset_dir: Path, zip_out: Path, v61_path: Path, allow_partial: bool = True) -> int:
    manifest_path = dataset_dir / "in_the_wild_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}; run --init first.")
    gallery = load_gallery_keys(v61_path)

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []

    ready_rows = []
    missing_rows = []
    by_scenario: Dict[str, int] = {}

    for rec in rows:
        title = str(rec["song_title"])
        if gallery is not None and title not in gallery:
            raise ValueError(f"song_title '{title}' does not match V6.1 GALLERY_PATHS!")
        found = _find_matching_audio(dataset_dir, rec["filename"])
        if found is None:
            missing_rows.append(rec["filename"])
            continue
        rel_actual = found.relative_to(dataset_dir).as_posix()
        rec_copy = dict(rec)
        rec_copy["filename"] = rel_actual
        dur = wav_duration_sec(found)
        if dur is not None:
            rec_copy["duration_sec"] = str(dur)
        ready_rows.append((rec_copy, found, rel_actual))
        sc = str(rec.get("scenario", "general"))
        by_scenario[sc] = by_scenario.get(sc, 0) + 1

    print(f"[SCAN] Found {len(ready_rows)}/{len(rows)} recorded audio files | Missing: {len(missing_rows)}")
    if by_scenario:
        print(f"[SCAN] Breakdown by scenario: {by_scenario}")
    if not ready_rows:
        raise FileNotFoundError(
            f"Chua co file thu am nao trong {dataset_dir / 'audio'}. "
            "Hay thu am 10-15s/mau bang micro va dat file vao audio/ theo README.md truoc khi dong goi!"
        )
    if missing_rows and not allow_partial:
        raise FileNotFoundError(f"Missing {len(missing_rows)} recordings (e.g. {missing_rows[:5]})")

    pkg_manifest = dataset_dir / "in_the_wild_manifest_packaged.csv"
    with pkg_manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec_copy, _, _ in ready_rows:
            w.writerow(rec_copy)

    tmp_zip = zip_out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pkg_manifest, arcname="in_the_wild_manifest.csv")
        if (dataset_dir / "README.md").is_file():
            zf.write(dataset_dir / "README.md", arcname="README.md")
        for _, abs_audio, rel_audio in ready_rows:
            zf.write(abs_audio, arcname=rel_audio)
    tmp_zip.replace(zip_out)
    pkg_manifest.unlink(missing_ok=True)
    print(f"[PACKAGED OK] {zip_out} ({len(ready_rows)} recordings, {zip_out.stat().st_size / 1024:.1f} KB)")
    return len(ready_rows)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Prepare & package In-the-Wild 3-scenario mic dataset (Table 4.12)")
    ap.add_argument("--dataset-dir", type=Path, default=repo_root / "in_the_wild_dataset")
    ap.add_argument("--zip-out", type=Path, default=repo_root / "in_the_wild_dataset.zip")
    ap.add_argument("--v61", type=Path, default=repo_root / "datasets_qbh_clean_mirqbsh_70_15_15_v6_1.zip")
    ap.add_argument("--init", action="store_true", help="Create manifest + audio/ + README.md")
    ap.add_argument("--package", action="store_true", help="Validate recorded files and zip into in_the_wild_dataset.zip")
    ap.add_argument("--strict-complete", action="store_true", help="Fail if any of the 45 clips are still missing")
    args = ap.parse_args()

    if not args.init and not args.package:
        args.init = True
    if args.init:
        init_dataset(args.dataset_dir, args.v61)
    if args.package:
        package_dataset(args.dataset_dir, args.zip_out, args.v61, allow_partial=(not args.strict_complete))


if __name__ == "__main__":
    main()
