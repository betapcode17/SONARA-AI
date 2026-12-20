#!/usr/bin/env python3
"""Two-stage M4 cross-dataset leakage & near-duplicate audit (§3.1.4).

Layer 1 (Text/Metadata - pure Python stdlib):
    Normalizes Unicode/punctuation and runs exact + fuzzy + token-Jaccard matching
    across MIR-QBSH (48 songs), CHAD (300 songs), HumTrans (500 songs, if metadata
    titles are supplied), and SHS100K (if metadata or checkpoint labels exist).

Layer 2 (Acoustic Near-Duplicate - PyTorch + PyCqt):
    Extracts chunk-level global embeddings using V8 (`qbh_final_v8_best.pth`) or
    Stage-1 CoverHunter (`coverhunter_shs100k_pretrained.pth`), computes max-chunk
    cosine similarity between all 48 MIR-QBSH references and (300 CHAD + 500
    HumTrans) references, and flags any pair with cosine >= threshold (default 0.85).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import os
import re
import sys
import tempfile
import types
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
NOISE_TOKENS = {
    "official", "video", "music", "lyric", "lyrics", "audio", "hd", "4k", "hq",
    "remastered", "mv", "ft", "feat", "featuring", "cover", "live", "version",
    "traditional", "explicit", "mp4", "mp3", "the", "a", "an", "of", "and",
}


def normalize_title(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "")).casefold().strip()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = s.replace("&", " and ").replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    tokens = [t for t in s.split() if t and t not in NOISE_TOKENS]
    return " ".join(tokens)


def title_similarity(a_raw: str, b_raw: str) -> Tuple[float, float, bool]:
    a = normalize_title(a_raw)
    b = normalize_title(b_raw)
    if not a or not b:
        return 0.0, 0.0, False
    exact = (a == b)
    seq_ratio = difflib.SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    jaccard = len(ta & tb) / max(1, len(ta | tb))
    return seq_ratio, jaccard, exact


def auto_discover_paths(repo_root: Path) -> Dict[str, Optional[Path]]:
    search_roots = [
        r for r in (
            Path("/kaggle/input"),
            Path("/kaggle/working"),
            repo_root,
            repo_root.parent,
        )
        if r.is_dir()
    ]

    def find_one(names: Sequence[str], kind: str = "any") -> Optional[Path]:
        for root in search_roots:
            for name in names:
                direct = root / name
                if (kind == "dir" and direct.is_dir()) or (kind == "file" and direct.is_file()) or (kind == "any" and direct.exists()):
                    return direct
            for dirpath, dirnames, filenames in os.walk(root):
                depth = len(Path(dirpath).relative_to(root).parts)
                for name in names:
                    if name in filenames and kind in ("file", "any"):
                        return Path(dirpath) / name
                    if name in dirnames and kind in ("dir", "any"):
                        return Path(dirpath) / name
                dirnames[:] = (
                    [d for d in dirnames if not d.startswith(".") and d not in {".git", "node_modules", "__pycache__", "dataset_split", "2_music_database", "queries"}]
                    if depth < 6 else []
                )
        return None

    v61_marker = find_one(["song_name_mapping.json"], kind="file")
    v61_path = v61_marker.parent if v61_marker and (v61_marker.parent / "mir_qbsh_extension").is_dir() else find_one(["datasets_qbh_clean_mirqbsh_70_15_15_v6_1.zip"], kind="file")
    ht_train = find_one(["v8_humtrans_train_manifest.csv"], kind="file")
    ht_dir = ht_train.parent if ht_train else find_one(["kaggle_humtrans_v8", "kaggle_humtrans_v8.zip"], kind="any")
    cqt_manifest = find_one(["qbh_cqt_manifest_v6_1.json"], kind="file")
    cqt_path = cqt_manifest.parent if cqt_manifest else find_one(["qbh_cqt_cache_v6_1.zip"], kind="file")
    ckpt_path = find_one(["qbh_final_v8_best.pth", "qbh_final_v8_finetune_outputs.zip", "qbh_final_v8_train_outputs.zip", "coverhunter_shs100k_pretrained.pth"], kind="file")
    shs_ckpt = find_one(["coverhunter_shs100k_pretrained.pth"], kind="file")
    return {
        "v61": v61_path,
        "humtrans": ht_dir,
        "cqt_cache": cqt_path,
        "ckpt": ckpt_path,
        "shs100k_ckpt": shs_ckpt,
    }


def load_v61_catalog(v61_path: Path) -> Tuple[List[dict], List[dict]]:
    """Returns (mir_songs, chad_songs) where each item has id, split, title, artist, relpath."""
    mir_songs: List[dict] = []
    chad_songs: List[dict] = []

    if v61_path.is_file() and v61_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(v61_path, "r") as zf:
            names = set(zf.namelist())
            prefix = "datasets/" if "datasets/song_name_mapping.json" in names else ""
            mapping = json.loads(zf.read(prefix + "song_name_mapping.json").decode("utf-8"))
            mir_man = json.loads(zf.read(prefix + "mir_qbsh_extension/manifest.json").decode("utf-8"))
            for row in mir_man.get("songs", []):
                ref_rel = f"mir_qbsh_extension/{row['reference_path']}"
                if (prefix + ref_rel) not in names:
                    alt = str(Path(ref_rel).with_suffix(".flac").as_posix())
                    if (prefix + alt) in names:
                        ref_rel = alt
                mir_songs.append({
                    "source": "MIR-QBSH",
                    "song_key": row["song_key"],
                    "split": row.get("split", ""),
                    "title": row.get("title", row["song_key"]),
                    "artist": row.get("artist", ""),
                    "relpath": ref_rel,
                    "zip_member": prefix + ref_rel,
                })
            for sid, title in sorted(mapping.items()):
                rel = f"2_music_database/{sid}.mp3"
                chad_songs.append({
                    "source": "CHAD",
                    "song_key": sid,
                    "split": "",
                    "title": title,
                    "artist": "",
                    "relpath": rel,
                    "zip_member": prefix + rel if (prefix + rel) in names else None,
                })
    else:
        mapping = json.loads((v61_path / "song_name_mapping.json").read_text(encoding="utf-8"))
        mir_man = json.loads((v61_path / "mir_qbsh_extension" / "manifest.json").read_text(encoding="utf-8"))
        for row in mir_man.get("songs", []):
            ref_path = v61_path / "mir_qbsh_extension" / row["reference_path"]
            if not ref_path.is_file():
                ref_path = ref_path.with_suffix(".flac")
            mir_songs.append({
                "source": "MIR-QBSH",
                "song_key": row["song_key"],
                "split": row.get("split", ""),
                "title": row.get("title", row["song_key"]),
                "artist": row.get("artist", ""),
                "relpath": ref_path.relative_to(v61_path).as_posix() if ref_path.is_file() else f"mir_qbsh_extension/{row['reference_path']}",
                "abs_path": str(ref_path) if ref_path.is_file() else None,
            })
        for sid, title in sorted(mapping.items()):
            mp3 = v61_path / "2_music_database" / f"{sid}.mp3"
            chad_songs.append({
                "source": "CHAD",
                "song_key": sid,
                "split": "",
                "title": title,
                "artist": "",
                "relpath": f"2_music_database/{sid}.mp3",
                "abs_path": str(mp3) if mp3.is_file() else None,
            })
    return mir_songs, chad_songs


def load_humtrans_catalog(ht_path: Optional[Path], extra_meta: Optional[Path] = None) -> Tuple[List[dict], bool]:
    if ht_path is None:
        return [], False
    meta_map: Dict[str, Tuple[str, str]] = {}
    if extra_meta and extra_meta.is_file():
        if extra_meta.suffix.lower() == ".json":
            raw = json.loads(extra_meta.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, str):
                        meta_map[str(k)] = (v, "")
                    elif isinstance(v, dict):
                        meta_map[str(k)] = (str(v.get("title", "")), str(v.get("artist", "")))
        else:
            with extra_meta.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    sid = str(row.get("song") or row.get("song_id") or row.get("id") or "").strip()
                    title = str(row.get("title") or row.get("song_title") or "").strip()
                    artist = str(row.get("artist") or "").strip()
                    if sid and title:
                        meta_map[sid] = (title, artist)

    songs_by_id: Dict[str, dict] = {}
    if ht_path.is_file() and ht_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(ht_path, "r") as zf:
            for split_name, fname in (("train", "v8_humtrans_train_manifest.csv"), ("test", "v8_humtrans_test_manifest.csv")):
                cands = [n for n in zf.namelist() if n.endswith(fname)]
                if not cands:
                    continue
                prefix = cands[0][:-len(fname)]
                for row in csv.DictReader(zf.read(cands[0]).decode("utf-8").splitlines()):
                    sid = row["song"]
                    if sid not in songs_by_id:
                        t, a = meta_map.get(sid, (str(row.get("title", "")).strip(), ""))
                        songs_by_id[sid] = {
                            "source": "HumTrans",
                            "song_key": sid,
                            "split": split_name,
                            "title": t,
                            "artist": a,
                            "relpath": row["reference_path"],
                            "zip_member": prefix + row["reference_path"],
                        }
    else:
        for split_name, fname in (("train", "v8_humtrans_train_manifest.csv"), ("test", "v8_humtrans_test_manifest.csv")):
            mp = ht_path / fname
            if not mp.is_file():
                continue
            with mp.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    sid = row["song"]
                    if sid not in songs_by_id:
                        t, a = meta_map.get(sid, (str(row.get("title", "")).strip(), ""))
                        ref_abs = ht_path / row["reference_path"]
                        songs_by_id[sid] = {
                            "source": "HumTrans",
                            "song_key": sid,
                            "split": split_name,
                            "title": t,
                            "artist": a,
                            "relpath": row["reference_path"],
                            "abs_path": str(ref_abs) if ref_abs.is_file() else None,
                        }
    has_titles = any(bool(s["title"]) for s in songs_by_id.values())
    return [songs_by_id[k] for k in sorted(songs_by_id)], has_titles


def inspect_shs100k_metadata(shs_meta_path: Optional[Path], shs_ckpt_path: Optional[Path]) -> Tuple[List[dict], str]:
    items: List[dict] = []
    if shs_meta_path and shs_meta_path.is_file():
        suf = shs_meta_path.suffix.lower()
        if suf == ".json":
            raw = json.loads(shs_meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for i, v in enumerate(raw):
                    t = v if isinstance(v, str) else v.get("title") or v.get("work") or v.get("name") or ""
                    a = "" if isinstance(v, str) else str(v.get("artist", ""))
                    if t:
                        items.append({"source": "SHS100K", "song_key": str(i), "title": str(t), "artist": a})
            elif isinstance(raw, dict):
                for k, v in raw.items():
                    t = v if isinstance(v, str) else v.get("title") or v.get("work") or ""
                    if t:
                        items.append({"source": "SHS100K", "song_key": str(k), "title": str(t), "artist": ""})
        elif suf in (".csv", ".tsv"):
            delim = "\t" if suf == ".tsv" else ","
            with shs_meta_path.open("r", encoding="utf-8", errors="ignore") as f:
                for i, row in enumerate(csv.DictReader(f, delimiter=delim)):
                    t = str(row.get("title") or row.get("work_title") or row.get("song_name") or row.get("name") or "").strip()
                    a = str(row.get("artist") or "").strip()
                    sid = str(row.get("clique") or row.get("work_id") or row.get("id") or i)
                    if t:
                        items.append({"source": "SHS100K", "song_key": sid, "title": t, "artist": a})
        else:
            for i, line in enumerate(shs_meta_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
                line = line.strip()
                if line:
                    items.append({"source": "SHS100K", "song_key": str(i), "title": line, "artist": ""})
        return items, f"Loaded {len(items)} title entries from {shs_meta_path.name}"

    ckpt_note = "SHS100K checkpoint not provided locally."
    if shs_ckpt_path and shs_ckpt_path.is_file():
        try:
            import torch
            raw = torch.load(shs_ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(raw, dict):
                str_keys = [k for k in raw.keys() if any(w in k.lower() for w in ("song", "title", "clique", "label", "meta", "id"))]
                ckpt_note = (
                    f"Inspected {shs_ckpt_path.name}: top-level keys={list(raw.keys())[:12]}; "
                    f"song-title metadata absent ({len(str_keys)} metadata keys found)."
                )
            else:
                ckpt_note = f"Inspected {shs_ckpt_path.name}: pure state_dict without song-title metadata."
        except Exception as e:
            ckpt_note = f"Could not inspect {shs_ckpt_path.name} ({type(e).__name__}: {e})."
    return [], ckpt_note


def run_layer1_text_audit(
    mir_songs: List[dict],
    chad_songs: List[dict],
    humtrans_songs: List[dict],
    humtrans_has_titles: bool,
    shs_items: List[dict],
    shs_note: str,
    fuzzy_threshold: float = 0.78,
    jaccard_threshold: float = 0.65,
) -> Tuple[dict, List[dict]]:
    candidates: List[dict] = []

    def compare_sets(src_a: List[dict], src_b: List[dict], pair_label: str) -> int:
        flagged = 0
        for a in src_a:
            for b in src_b:
                if not a.get("title") or not b.get("title"):
                    continue
                seq_r, jac, exact = title_similarity(a["title"], b["title"])
                if exact or seq_r >= fuzzy_threshold or jac >= jaccard_threshold:
                    flagged += 1
                    candidates.append({
                        "layer": "Layer1_Text",
                        "pair_group": pair_label,
                        "song_a_source": a["source"],
                        "song_a_key": a["song_key"],
                        "song_a_title": a["title"],
                        "song_b_source": b["source"],
                        "song_b_key": b["song_key"],
                        "song_b_title": b["title"],
                        "exact_match": exact,
                        "fuzzy_ratio": round(seq_r, 4),
                        "token_jaccard": round(jac, 4),
                        "acoustic_cos": "",
                        "status": "CHECK_TITLE_OVERLAP",
                    })
        return flagged

    n_mir_chad = compare_sets(mir_songs, chad_songs, "MIR-QBSH_vs_CHAD")
    n_mir_ht = compare_sets(mir_songs, humtrans_songs, "MIR-QBSH_vs_HumTrans") if humtrans_has_titles else None
    n_chad_ht = compare_sets(chad_songs, humtrans_songs, "CHAD_vs_HumTrans") if humtrans_has_titles else None
    n_mir_shs = compare_sets(mir_songs, shs_items, "MIR-QBSH_vs_SHS100K") if shs_items else None
    n_chad_shs = compare_sets(chad_songs, shs_items, "CHAD_vs_SHS100K") if shs_items else None

    summary = {
        "mir_qbsh_count": len(mir_songs),
        "chad_count": len(chad_songs),
        "humtrans_count": len(humtrans_songs),
        "humtrans_has_titles": humtrans_has_titles,
        "shs100k_title_count": len(shs_items),
        "shs100k_note": shs_note,
        "mir_vs_chad_flagged": n_mir_chad,
        "mir_vs_humtrans_flagged": n_mir_ht,
        "chad_vs_humtrans_flagged": n_chad_ht,
        "mir_vs_shs100k_flagged": n_mir_shs,
        "chad_vs_shs100k_flagged": n_chad_shs,
    }
    return summary, candidates


def _import_model_defs(repo_root: Path, nb_override: Optional[Path] = None):
    """Load exact V8 CoverHunter + ConformerByteHumModel definitions from V8 Kaggle notebook."""
    import logging
    import math
    import librosa
    import numpy as np
    import scipy.sparse
    import soundfile as sf
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    nb_candidates = [nb_override] if nb_override is not None else [
        repo_root / "notebooks" / "conformer_bytehum_qbh_final_v8_kaggle.ipynb",
        repo_root / "notebooks" / "conformer_bytehum_qbh_final_v8_finetune_kaggle.ipynb",
        Path("/kaggle/working/conformer_bytehum_qbh_final_v8_kaggle.ipynb"),
    ]
    nb_path = next((p for p in nb_candidates if p is not None and p.is_file()), None)
    if nb_path is None:
        raise FileNotFoundError("Could not locate V8 notebook for ConformerByteHumModel definitions; pass --notebook.")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {
        "os": os, "sys": sys, "logging": logging, "math": math,
        "np": np, "scipy": scipy, "sf": sf, "librosa": librosa,
        "torch": torch, "nn": nn, "F": F,
        "Dict": Dict, "List": List, "Optional": Optional, "Tuple": Tuple,
        "Union": __import__("typing").Union,
        "check_argument_types": lambda: True,
        "RUN_CONFIG": {"arcface_subcenters": 3, "arcface_scale": 32.0, "arcface_margin": 0.25},
    }
    # Cells 6 (CoverHunter), 7 (AudioPreprocessor), 8 (PyCqt/CQTExtractor), 10 (ConformerByteHumModel)
    for cell_idx in (6, 7, 8, 10):
        src = "".join(nb["cells"][cell_idx]["source"])
        if cell_idx == 8 and not torch.cuda.is_available():
            src = src.replace("if not torch.cuda.is_available():\n            raise RuntimeError('CUDA is required for GPU CQT. Enable Kaggle GPU T4 and restart the session.')", "if False:\n            pass")
            src = src.replace("torch.device('cuda', torch.cuda.current_device())", "torch.device('cpu')")
        lines = [l for l in src.splitlines() if not l.startswith("print('[CELL ")]
        exec("\n".join(lines), ns)

    mod = types.SimpleNamespace(**ns)
    return mod


def _load_ckpt_file(ckpt_arg: Path, scratch_dir: Path) -> Path:
    if ckpt_arg.suffix.lower() != ".zip":
        return ckpt_arg
    with zipfile.ZipFile(ckpt_arg, "r") as zf:
        cands = [n for n in zf.namelist() if n.endswith("_best.pth") or n.endswith(".pth")]
        best_cands = [n for n in cands if "_best.pth" in n]
        target = best_cands[0] if best_cands else cands[0]
        out_p = scratch_dir / Path(target).name
        out_p.write_bytes(zf.read(target))
        return out_p


def run_layer2_acoustic_audit(
    repo_root: Path,
    v61_path: Path,
    ht_path: Optional[Path],
    cqt_cache_path: Optional[Path],
    ckpt_path: Path,
    mir_songs: List[dict],
    chad_songs: List[dict],
    humtrans_songs: List[dict],
    threshold: float = 0.85,
    pitch_shifts: Sequence[int] = (0,),
    batch_size: int = 128,
    nb_override: Optional[Path] = None,
) -> Tuple[dict, List[dict]]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    md = _import_model_defs(repo_root, nb_override=nb_override)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        actual_ckpt = _load_ckpt_file(ckpt_path, tmp_dir)
        state = torch.load(actual_ckpt, map_location="cpu", weights_only=False)
        sd = state.get("model_state_dict", state) if isinstance(state, dict) else state
        is_raw_stage1 = any(k.startswith("_encoder.") for k in sd) and not any(k.startswith("feature_extractor.") for k in sd)

        if is_raw_stage1:
            model = md.build_coverhunter_model(ckpt_path=str(actual_ckpt), allow_random_init=False, input_layer="conv2d").to(device).eval()
            model_label = f"Stage1_SHS100K ({actual_ckpt.name})"
            def encode_fn(batch_x):
                x_prep = batch_x.squeeze(1).transpose(1, 2)
                x_cmvn = model._global_cmvn(x_prep.transpose(1, 2)).transpose(1, 2)
                xs_lens = torch.full([x_cmvn.size(0)], fill_value=x_cmvn.size(1), dtype=torch.long, device=device)
                enc, _ = model._encoder(x_cmvn, xs_lens=xs_lens, decoding_chunk_size=-1)
                emb = model._pool_layer(enc)
                return F.normalize(emb.float(), p=2, dim=-1)
        else:
            emb_dim = int(sd["local_projection.weight"].shape[0]) if "local_projection.weight" in sd else (
                int(sd["global_projection.weight"].shape[0]) if "global_projection.weight" in sd else 128
            )
            rc_cfg = (state.get("run_contract") or {}).get("config", {}) if isinstance(state, dict) else {}
            in_layer = rc_cfg.get("input_layer") or (
                "conv2d" if ("conv2d4" in actual_ckpt.name.lower() or "v7" in actual_ckpt.name.lower() or "v6" in actual_ckpt.name.lower())
                else "conv2d2"
            )
            num_cls = int(sd["sub_arcface.weight"].shape[0]) if "sub_arcface.weight" in sd else (
                int(sd["lac.prototypes"].shape[0]) if "lac.prototypes" in sd else 244
            )
            model = md.ConformerByteHumModel(
                ckpt_path=None, embedding_dim=emb_dim, num_classes=num_cls,
                allow_random_init=True, input_layer=in_layer,
            )
            own = model.state_dict()
            matched = {k: v for k, v in sd.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
            model.load_state_dict(matched, strict=False)
            model = model.to(device).eval()
            model_label = f"ConformerByteHum ({actual_ckpt.name}, dim={emb_dim}, {in_layer})"
            def encode_fn(batch_x):
                g, _, _, _ = model(batch_x, compute_lac=False, compute_domain=False)
                return F.normalize(g.float(), p=2, dim=-1)

        # Optional precomputed CQT cache loader
        cqt_zip_obj = None
        cqt_root = None
        cqt_index = {}
        if cqt_cache_path is not None and cqt_cache_path.exists():
            if cqt_cache_path.is_file() and cqt_cache_path.suffix.lower() == ".zip":
                cqt_zip_obj = zipfile.ZipFile(cqt_cache_path, "r")
                mf_cands = [n for n in cqt_zip_obj.namelist() if n.endswith("qbh_cqt_manifest_v6_1.json")]
                if mf_cands:
                    mf_prefix = mf_cands[0][:-len("qbh_cqt_manifest_v6_1.json")]
                    mf = json.loads(cqt_zip_obj.read(mf_cands[0]).decode("utf-8"))
                    for rec in mf.get("features", []):
                        if rec.get("variant", "base") == "base":
                            cqt_index[rec["relative_path"]] = mf_prefix + rec["feature_file"]
            else:
                mf_file = cqt_cache_path / "qbh_cqt_manifest_v6_1.json"
                if mf_file.is_file():
                    cqt_root = cqt_cache_path
                    mf = json.loads(mf_file.read_text(encoding="utf-8"))
                    for rec in mf.get("features", []):
                        if rec.get("variant", "base") == "base":
                            cqt_index[rec["relative_path"]] = str(cqt_root / rec["feature_file"])

        prep = md.AudioPreprocessor(sample_rate=16000, chunk_duration=10.0, hop_duration=3.0)
        cqt_ext = md.CQTExtractor(sample_rate=16000, n_bins=96, bins_per_octave=12, hop_size=0.04, mean_size=3, target_frames=83)

        v61_zip_obj = zipfile.ZipFile(v61_path, "r") if (v61_path.is_file() and v61_path.suffix.lower() == ".zip") else None
        ht_zip_obj = zipfile.ZipFile(ht_path, "r") if (ht_path is not None and ht_path.is_file() and ht_path.suffix.lower() == ".zip") else None

        def load_cqts(item: dict) -> List[torch.Tensor]:
            rp = item["relpath"]
            if rp in cqt_index:
                if cqt_zip_obj is not None:
                    raw_b = cqt_zip_obj.read(cqt_index[rp])
                    return [t.float() for t in torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=True)]
                return [t.float() for t in torch.load(cqt_index[rp], map_location="cpu", weights_only=True)]

            if item.get("abs_path") and Path(item["abs_path"]).is_file():
                y = prep.load_audio(item["abs_path"])
            elif item["source"] in ("MIR-QBSH", "CHAD") and v61_zip_obj is not None and item.get("zip_member"):
                suf = Path(item["zip_member"]).suffix
                extracted = tmp_dir / f"tmp_v61{suf}"
                extracted.write_bytes(v61_zip_obj.read(item["zip_member"]))
                y = prep.load_audio(str(extracted))
            elif item["source"] == "HumTrans" and ht_zip_obj is not None and item.get("zip_member"):
                suf = Path(item["zip_member"]).suffix
                extracted = tmp_dir / f"tmp_ht{suf}"
                extracted.write_bytes(ht_zip_obj.read(item["zip_member"]))
                y = prep.load_audio(str(extracted))
            else:
                raise FileNotFoundError(f"Audio missing for {item}")
            return [cqt_ext.extract(seg).float() for seg in prep.slice_into_chunks(y)]

        def shift_cqt(chunks: List[torch.Tensor], sh: int) -> List[torch.Tensor]:
            if sh == 0:
                return chunks
            out = []
            for c in chunks:
                fv = c.amin(dim=1, keepdim=True)
                sc = torch.roll(c, shifts=int(sh), dims=1)
                if sh > 0:
                    sc[:, :sh, :] = fv
                else:
                    sc[:, sh:, :] = fv
                out.append(sc)
            return out

        @torch.inference_mode()
        def encode_songs(items: List[dict], label: str) -> List[torch.Tensor]:
            all_embs: List[torch.Tensor] = []
            for it in tqdm(items, desc=f"Encode {label}"):
                chunks = load_cqts(it)
                gs = []
                for s in range(0, len(chunks), batch_size):
                    bx = torch.stack(chunks[s:s + batch_size]).to(device)
                    gs.append(encode_fn(bx).cpu())
                all_embs.append(torch.cat(gs, dim=0))
            return all_embs

        @torch.inference_mode()
        def encode_mir_shifted(items: List[dict]) -> Dict[int, List[torch.Tensor]]:
            out: Dict[int, List[torch.Tensor]] = {}
            raw_list = [load_cqts(it) for it in tqdm(items, desc="Load MIR-QBSH CQT")]
            for sh in pitch_shifts:
                sh_list = []
                for chunks in raw_list:
                    sc = shift_cqt(chunks, sh)
                    gs = []
                    for s in range(0, len(sc), batch_size):
                        bx = torch.stack(sc[s:s + batch_size]).to(device)
                        gs.append(encode_fn(bx).cpu())
                    sh_list.append(torch.cat(gs, dim=0))
                out[int(sh)] = sh_list
            return out

        mir_embs_by_sh = encode_mir_shifted(mir_songs)
        targets = chad_songs + humtrans_songs
        tgt_embs = encode_songs(targets, f"CHAD({len(chad_songs)})+HumTrans({len(humtrans_songs)})")

        if v61_zip_obj is not None:
            v61_zip_obj.close()
        if ht_zip_obj is not None:
            ht_zip_obj.close()
        if cqt_zip_obj is not None:
            cqt_zip_obj.close()

    # Cross similarity: max chunk cosine over requested pitch shifts
    all_pairs: List[dict] = []
    max_cos_vals: List[float] = []
    flagged_pairs: List[dict] = []

    for i, m_item in enumerate(mir_songs):
        for j, t_item in enumerate(targets):
            t_emb = tgt_embs[j].to(device)
            best_c = -1.0
            best_sh = 0
            for sh, m_list in mir_embs_by_sh.items():
                m_emb = m_list[i].to(device)
                sim = float((m_emb @ t_emb.T).max().item())
                if sim > best_c:
                    best_c = sim
                    best_sh = sh
            max_cos_vals.append(best_c)
            rec = {
                "layer": "Layer2_Acoustic",
                "pair_group": f"MIR-QBSH_vs_{t_item['source']}",
                "song_a_source": "MIR-QBSH",
                "song_a_key": m_item["song_key"],
                "song_a_title": m_item["title"],
                "song_b_source": t_item["source"],
                "song_b_key": t_item["song_key"],
                "song_b_title": t_item.get("title", ""),
                "exact_match": "",
                "fuzzy_ratio": "",
                "token_jaccard": "",
                "acoustic_cos": round(best_c, 4),
                "best_pitch_shift": best_sh,
                "status": "NEAR_DUPLICATE_REVIEW" if best_c >= threshold else "BELOW_THRESHOLD_TOP",
            }
            all_pairs.append(rec)
            if best_c >= threshold:
                flagged_pairs.append(rec)

    vals_arr = np.asarray(max_cos_vals, dtype=np.float64)
    all_pairs_sorted = sorted(all_pairs, key=lambda r: r["acoustic_cos"], reverse=True)
    top_preview = all_pairs_sorted[:20]

    summary = {
        "model": model_label,
        "threshold": threshold,
        "pitch_shifts": list(pitch_shifts),
        "total_mir_qbsh": len(mir_songs),
        "total_target_songs": len(targets),
        "total_pairs_checked": len(max_cos_vals),
        "pairs_ge_threshold": len(flagged_pairs),
        "max_cosine": round(float(vals_arr.max()), 4) if len(vals_arr) else None,
        "p95_cosine": round(float(np.percentile(vals_arr, 95)), 4) if len(vals_arr) else None,
        "mean_cosine": round(float(vals_arr.mean()), 4) if len(vals_arr) else None,
    }
    # Return all flagged pairs plus top 20 highest-cosine pairs (deduplicated)
    seen_keys = set()
    rows_out = []
    for r in flagged_pairs + top_preview:
        k = (r["song_a_key"], r["song_b_source"], r["song_b_key"])
        if k not in seen_keys:
            seen_keys.add(k)
            rows_out.append(r)
    return summary, rows_out


def write_outputs(out_dir: Path, l1_sum: dict, l1_rows: List[dict], l2_sum: Optional[dict], l2_rows: List[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"layer1_text": l1_sum, "layer2_acoustic": l2_sum}
    (out_dir / "m4_leakage_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    all_rows = l1_rows + l2_rows
    fieldnames = [
        "layer", "pair_group", "song_a_source", "song_a_key", "song_a_title",
        "song_b_source", "song_b_key", "song_b_title", "exact_match",
        "fuzzy_ratio", "token_jaccard", "acoustic_cos", "best_pitch_shift", "status",
    ]
    with (out_dir / "m4_leakage_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    md_lines = [
        "# Kết quả Kiểm tra Trùng lặp Dữ liệu Liên tập M4 (§3.1.4)",
        "",
        "## 1. Tầng 1 — Đối chiếu tên bài hát (Unicode NFC + Token Jaccard + Fuzzy)",
        "",
        "| Cặp tập dữ liệu | Số bài đối chiếu | Trùng khớp tên (fuzzy >= 0.78 / Jaccard >= 0.65) | Ghi chú |",
        "| :--- | :---: | :---: | :--- |",
        f"| MIR-QBSH vs CHAD | {l1_sum['mir_qbsh_count']} × {l1_sum['chad_count']} | {l1_sum['mir_vs_chad_flagged']} | So khớp trực tiếp tiêu đề chuẩn hóa |",
        f"| MIR-QBSH vs HumTrans | {l1_sum['mir_qbsh_count']} × {l1_sum['humtrans_count']} | {l1_sum['mir_vs_humtrans_flagged'] if l1_sum['mir_vs_humtrans_flagged'] is not None else 'N/A (ID ẩn danh)'} | {'Đã đối chiếu tiêu đề' if l1_sum['humtrans_has_titles'] else 'HumTrans chỉ cung cấp ID humtrans_0001..0500, kiểm chứng qua Tầng 2 Acoustic'} |",
        f"| MIR-QBSH vs SHS100K | {l1_sum['mir_qbsh_count']} × {l1_sum['shs100k_title_count']} | {l1_sum['mir_vs_shs100k_flagged'] if l1_sum['mir_vs_shs100k_flagged'] is not None else 'N/A (không có metadata tên bài)'} | {l1_sum['shs100k_note']} |",
        "",
    ]
    if l2_sum is not None:
        md_lines.extend([
            "## 2. Tầng 2 — Đối chiếu Tương đồng Giai điệu (Acoustic Near-Duplicate)",
            "",
            f"- **Mô hình trích xuất**: `{l2_sum['model']}`",
            f"- **Phạm vi kiểm tra**: `{l2_sum['total_mir_qbsh']}` bài MIR-QBSH × `{l2_sum['total_target_songs']}` bài (`CHAD + HumTrans`) = `{l2_sum['total_pairs_checked']}` cặp (pitch shifts: `{l2_sum['pitch_shifts']}`)",
            f"- **Phân bố Max-Chunk Cosine**: `mean = {l2_sum['mean_cosine']}`, `p95 = {l2_sum['p95_cosine']}`, **`max = {l2_sum['max_cosine']}`**",
            f"- **Số cặp vượt ngưỡng `cosine >= {l2_sum['threshold']}`**: **`{l2_sum['pairs_ge_threshold']}` cặp**",
            "",
        ])
    else:
        md_lines.extend([
            "## 2. Tầng 2 — Đối chiếu Tương đồng Giai điệu",
            "- *(Chưa chạy trong phiên này — chạy lại với `--mode both --ckpt <path_to_pth>` trên môi trường có PyTorch/GPU.)*",
            "",
        ])

    if l2_rows:
        md_lines.extend([
            "### Top cặp có độ tương đồng âm học cao nhất (để kiểm tra thủ công)",
            "",
            "| Nhóm | MIR-QBSH | Bài đối chiếu | Max Chunk Cosine | Pitch Shift | Trạng thái |",
            "| :--- | :--- | :--- | :---: | :---: | :--- |",
        ])
        for r in l2_rows[:15]:
            b_disp = f"{r['song_b_key']} ({r['song_b_title']})" if r["song_b_title"] else r["song_b_key"]
            md_lines.append(
                f"| {r['pair_group']} | {r['song_a_key']} ({r['song_a_title']}) | {b_disp} | {r['acoustic_cos']} | {r['best_pitch_shift']} | {r['status']} |"
            )
        md_lines.append("")

    (out_dir / "m4_section_3_1_4_table.md").write_text("\n".join(md_lines), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    auto = auto_discover_paths(repo_root)
    default_out = Path("/kaggle/working/audit_m4_outputs") if Path("/kaggle").is_dir() else (repo_root / "audit_m4_outputs")

    ap = argparse.ArgumentParser(description="Audit M4 cross-dataset title & acoustic overlap (§3.1.4)")
    ap.add_argument("--v61", type=Path, default=auto["v61"], help="Path to V6.1 dataset dir or .zip")
    ap.add_argument("--humtrans-dir", type=Path, default=auto["humtrans"], help="Path to HumTrans manifest dir or .zip")
    ap.add_argument("--humtrans-meta", type=Path, default=None, help="Optional HumTrans title mapping CSV/JSON")
    ap.add_argument("--shs100k-meta", type=Path, default=None, help="Optional SHS100K title/clique CSV/JSON/TXT")
    ap.add_argument("--shs100k-ckpt", type=Path, default=auto["shs100k_ckpt"], help="Optional SHS100K .pth to check embedded metadata")
    ap.add_argument("--cqt-cache", type=Path, default=auto["cqt_cache"], help="Optional qbh_cqt_cache_v6_1 dir or .zip")
    ap.add_argument("--ckpt", type=Path, default=auto["ckpt"], help="Model .pth or output .zip for Layer 2")
    ap.add_argument("--notebook", type=Path, default=None, help="Optional path to V8 .ipynb providing model architecture definitions")
    ap.add_argument("--mode", choices=("auto", "layer1", "both"), default="auto")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--pitch-shifts", type=int, nargs="+", default=[0])
    ap.add_argument("--out-dir", type=Path, default=default_out)
    args = ap.parse_args()

    if args.v61 is None or not args.v61.exists():
        raise FileNotFoundError("Could not locate V6.1 dataset. Pass --v61 explicitly.")

    mir_songs, chad_songs = load_v61_catalog(args.v61)
    ht_songs, ht_has_titles = load_humtrans_catalog(args.humtrans_dir, args.humtrans_meta)
    shs_items, shs_note = inspect_shs100k_metadata(args.shs100k_meta, args.shs100k_ckpt)

    l1_sum, l1_rows = run_layer1_text_audit(
        mir_songs, chad_songs, ht_songs, ht_has_titles, shs_items, shs_note
    )
    print("[LAYER 1 SUMMARY]", json.dumps(l1_sum, ensure_ascii=False, indent=2))

    l2_sum = None
    l2_rows: List[dict] = []
    if args.mode in ("auto", "both"):
        can_run_l2 = args.ckpt is not None and args.ckpt.exists()
        if can_run_l2:
            try:
                import torch  # noqa: F401
                import librosa  # noqa: F401
            except Exception as e:
                if args.mode == "both":
                    raise
                print(f"[INFO] Skipping Layer 2 in auto mode (runtime lacks torch/librosa: {type(e).__name__})")
                can_run_l2 = False
        if can_run_l2:
            l2_sum, l2_rows = run_layer2_acoustic_audit(
                repo_root=repo_root,
                v61_path=args.v61,
                ht_path=args.humtrans_dir,
                cqt_cache_path=args.cqt_cache,
                ckpt_path=args.ckpt,
                mir_songs=mir_songs,
                chad_songs=chad_songs,
                humtrans_songs=ht_songs,
                threshold=args.threshold,
                pitch_shifts=args.pitch_shifts,
                nb_override=args.notebook,
            )
            print("[LAYER 2 SUMMARY]", json.dumps(l2_sum, ensure_ascii=False, indent=2))
        elif args.mode == "both":
            raise FileNotFoundError("Layer 2 requested (--mode both) but --ckpt is missing.")

    write_outputs(args.out_dir, l1_sum, l1_rows, l2_sum, l2_rows)
    print(f"[DONE] Audit files written to {args.out_dir}")


if __name__ == "__main__":
    main()
