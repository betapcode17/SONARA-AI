"""Unit tests for V8 components: Conv2dSubsampling2 (41 frames), DALI/Synthetic Humming, and Two-Stage Scalable Index."""
from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

QBH_ML_ROOT = Path(__file__).resolve().parents[1]
V8_NOTEBOOK = QBH_ML_ROOT / "notebooks" / "conformer_bytehum_qbh_final_v8_colab.ipynb"
sys.path.insert(0, str(QBH_ML_ROOT / "scripts"))
sys.path.insert(0, str(QBH_ML_ROOT / "src"))


def _load_v8_notebook_namespace() -> dict:
    nb = json.loads(V8_NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            clean = "\n".join(line for line in code.splitlines() if not line.strip().startswith(("!", "%")))
            ast.parse(clean)

    ns = {
        "__name__": "__main__",
        "os": __import__("os"),
        "math": math,
        "np": np,
        "torch": torch,
        "nn": nn,
        "F": F,
        "device": torch.device("cpu"),
        "GALLERY_SONG_BLOCK": 4,
        "REFERENCE_FRAME_BLOCK": 128,
        "Optional": Optional,
        "Tuple": Tuple,
        "Union": Union,
        "List": List,
        "Dict": Dict,
        "check_argument_types": lambda: True,
        "RUN_CONFIG": {
            "arcface_subcenters": 3,
            "arcface_scale": 32.0,
            "arcface_margin": 0.25,
            "shingle_lengths": [8, 16],
        },
    }
    exec("".join(nb["cells"][6]["source"]), ns)
    exec("".join(nb["cells"][10]["source"]), ns)
    exec("".join(nb["cells"][11]["source"]), ns)
    exec("".join(nb["cells"][13]["source"]), ns)
    return ns


def test_v8_conv2d2_41_frames_and_warmstart():
    ns = _load_v8_notebook_namespace()
    ConformerByteHumModel = ns["ConformerByteHumModel"]
    score_gallery = ns["score_gallery"]
    CrossBatchMemoryBank = ns["CrossBatchMemoryBank"]
    memory_bank_supcon_loss = ns["memory_bank_supcon_loss"]

    model_v8 = ConformerByteHumModel(num_classes=12, embedding_dim=256, input_layer="conv2d2", allow_random_init=True)
    model_v8.eval()
    dummy = torch.randn(2, 96, 83)
    with torch.no_grad():
        g, l, lac, dom = model_v8(dummy)
    assert g.shape == (2, 256)
    assert l.shape == (2, 41, 256)
    assert lac.shape == (2, 12)
    assert dom.shape == (2,)

    # Full 265/265 weight transfer from 4x Stage-1 backbone into 2x V8 backbone (including _encoder.embed.*)
    model_4x = ConformerByteHumModel(num_classes=12, embedding_dim=128, input_layer="conv2d", allow_random_init=True).eval()
    s1_state = model_4x.feature_extractor.state_dict()
    own_2x = model_v8.feature_extractor.state_dict()
    filtered = {
        k: v for k, v in s1_state.items()
        if k in own_2x and tuple(own_2x[k].shape) == tuple(v.shape)
    }
    assert len(filtered) == len(own_2x) == 265
    missing, unexpected = model_v8.feature_extractor.load_state_dict(filtered, strict=False)
    assert not missing and not unexpected

    # Verify Conv2dSubsampling2 reproduces exact Conv2dSubsampling4 features at odd indices (1::2)
    with torch.no_grad():
        x_in = torch.randn(2, 83, 96)
        m_in = torch.ones(2, 1, 83, dtype=torch.bool)
        y4, _, _ = model_4x.feature_extractor._encoder.embed(x_in, m_in)
        y2, _, _ = model_v8.feature_extractor._encoder.embed(x_in, m_in)
        assert y4.shape == (2, 20, 128) and y2.shape == (2, 41, 128)
        assert (y4 - y2[:, 1::2, :]).abs().max().item() < 1e-5

    # Verify cross-domain semi-hard -> hard mining curriculum for 244-song fresh Stage-1 training
    mining_hardest_ratio = ns["mining_hardest_ratio"]
    assert mining_hardest_ratio(1) == 0.0
    assert mining_hardest_ratio(6) == 0.25
    assert mining_hardest_ratio(15) == 0.50
    assert mining_hardest_ratio(25) == 0.70

    # score_gallery with lengths=(8, 16) on 41-frame features
    gallery = {
        f"song_{i}": (F.normalize(torch.randn(3, 256), dim=-1), F.normalize(torch.randn(123, 256), dim=-1))
        for i in range(6)
    }
    scores = score_gallery(F.normalize(torch.randn(1, 256), dim=-1), F.normalize(torch.randn(41, 256), dim=-1), gallery)
    assert set(scores.keys()) == {"local", "diag_shingle", "global", "fused", "fused_diag"}
    assert all(v.shape == (6,) and torch.isfinite(v).all() for v in scores.values())

    # MemoryBank(3072) + SupCon
    bank = CrossBatchMemoryBank(capacity=3072)
    bank.enqueue(torch.randn(128, 256), torch.randint(0, 12, (128,)))
    loss_sc = memory_bank_supcon_loss(torch.randn(8, 256), torch.randn(8, 256), torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), bank, 0.07)
    assert torch.isfinite(loss_sc)


def test_v8_synthetic_humming_from_dali():
    import generate_synthetic_humming_v8 as gen_v8

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dali_dir, audio_dir, out_dir = tmp / "dali", tmp / "audio", tmp / "out"
        dali_dir.mkdir()
        audio_dir.mkdir()

        sr = 16000
        t = np.linspace(0, 15.0, sr * 15, endpoint=False)
        sf.write(str(audio_dir / "track_01.wav"), (0.2 * np.sin(2 * math.pi * 261.63 * t)).astype(np.float32), sr)
        notes = [{"time": [i * 1.0, (i + 0.85) * 1.0], "freq": 261.63 * (2 ** ((i % 7) / 12.0))} for i in range(14)]
        (dali_dir / "track_01.json").write_text(json.dumps({"notes": notes}), encoding="utf-8")

        rows = gen_v8.generate_from_dali(dali_dir, audio_dir, out_dir, variants_per_segment=2, segment_seconds=10.0, stride_seconds=10.0)
        manifest_csv = out_dir / "dali_synthetic_manifest.csv"
        gen_v8.write_manifest(rows, manifest_csv)
        assert len(rows) == 2
        assert manifest_csv.is_file()
        for r in rows:
            wav, r_sr = sf.read(r["query_path"])
            assert r_sr == 16000 and len(wav) > 100000 and np.isfinite(wav).all()
            assert r["start_second"] == 0.0 and r["end_second"] == 10.0


def test_v8_scalable_two_stage_index():
    from qbh_ml.retrieval.scalable_index_v8 import ScalableTwoStageIndex

    with tempfile.TemporaryDirectory() as tmpdir:
        rng = np.random.default_rng(42)
        index = ScalableTwoStageIndex(Path(tmpdir), dimension=256, shingle_lengths=(8, 16))
        target_g = target_l = None
        for i in range(25):
            g_vec = rng.standard_normal((4, 256)).astype(np.float32)
            l_vec = rng.standard_normal((82, 256)).astype(np.float32)
            l_vec /= np.maximum(np.linalg.norm(l_vec, axis=1, keepdims=True), 1e-8)
            index.add_song(f"song_{i:04d}", g_vec, l_vec)
            if i == 7:
                target_g, target_l = g_vec[:1], l_vec[:41]
        index.build()
        res = index.search(target_g, target_l, stage1_top_k=10, top_k=5)
        assert res[0]["song_id"] == "song_0007"
        assert res[0]["score"] > 0.95


def test_v8_config_and_package_model_conv2d2():
    from qbh_ml.config import load_config
    from qbh_ml.models.qbh_net import QBHModel

    cfg = load_config(QBH_ML_ROOT / "configs" / "v8_2x_41f_256d.yaml")
    assert cfg.model.input_layer == "conv2d2"
    assert cfg.model.local_frames == 41
    model = QBHModel(
        num_classes=8,
        input_dim=cfg.model.input_dim,
        backbone_dim=cfg.model.backbone_dim,
        embedding_dim=cfg.model.embedding_dim,
        num_blocks=cfg.model.num_blocks,
        attention_dim=cfg.model.attention_dim,
        input_layer=cfg.model.input_layer,
    ).eval()
    with torch.no_grad():
        g, l, lac, dom = model(torch.randn(2, 1, 96, 83))
    assert g.shape == (2, 256)
    assert l.shape == (2, 41, 256)
    assert lac.shape == (2, 8)
    assert dom.shape == (2,)


def test_v8_notebook_scoring_and_shift_fixes():
    ns = _load_v8_notebook_namespace()
    score_gallery = ns["score_gallery"]
    # Gallery song > 512 frames with exact match crossing the 512-frame boundary (frames 495..536)
    ref_local = F.normalize(torch.randn(700, 256), dim=-1)
    q_local = ref_local[495:536].clone()
    gallery = {
        "boundary_song": (F.normalize(torch.randn(5, 256), dim=-1), ref_local),
        "distractor": (F.normalize(torch.randn(5, 256), dim=-1), F.normalize(torch.randn(700, 256), dim=-1)),
    }
    ns["GALLERY_SONG_BLOCK"] = 2
    ns["REFERENCE_FRAME_BLOCK"] = 512
    scores = score_gallery(F.normalize(torch.randn(1, 256), dim=-1), q_local, gallery)
    assert scores["diag_shingle"][0] > 0.95
    assert scores["diag_shingle"][0] > scores["diag_shingle"][1]

    # Verify batched score_gallery_batch matches single-query score_gallery
    score_gallery_batch = ns["score_gallery_batch"]
    prepare_gpu_gallery_blocks = ns["prepare_gpu_gallery_blocks"]
    blocks = prepare_gpu_gallery_blocks(gallery)
    q_g = F.normalize(torch.randn(3, 1, 256), dim=-1)
    q_l = F.normalize(torch.randn(3, 41, 256), dim=-1)
    batched = score_gallery_batch(q_g, q_l, blocks)
    for i in range(3):
        single = score_gallery(q_g[i], q_l[i], gallery, gpu_blocks=blocks)
        for key in ("local", "diag_shingle", "global", "fused", "fused_diag"):
            assert torch.allclose(batched[key][i], single[key], atol=1e-5)

    # Verify shift_cqt_semitones pads with floor value instead of repeating edge bin
    nb = json.loads(V8_NOTEBOOK.read_text(encoding="utf-8"))
    cell14_src = "".join(nb["cells"][14]["source"])
    shift_fn_ns = {"torch": torch}
    fn_start = cell14_src.index("def shift_cqt_semitones")
    fn_end = cell14_src.index("def retrieval_metrics")
    exec(cell14_src[fn_start:fn_end], shift_fn_ns)
    cqt = torch.full((1, 96, 83), -80.0)
    cqt[:, 0, :] = -5.0  # strong energy at lowest bin
    shifted = shift_fn_ns["shift_cqt_semitones"]([cqt], 3)[0]
    assert torch.allclose(shifted[:, :3, :], torch.full((1, 3, 83), -80.0))


def test_v8_kaggle_notebook_valid_and_self_contained():
    kaggle_nb_path = QBH_ML_ROOT / "notebooks" / "conformer_bytehum_qbh_final_v8_kaggle.ipynb"
    assert kaggle_nb_path.is_file()
    nb = json.loads(kaggle_nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            clean = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith(("!", "%")))
            ast.parse(clean)
            assert "google.colab" not in code
    cell1 = "".join(nb["cells"][1]["source"])
    assert "WORKSPACE_DIR = '/kaggle/working'" in cell1
    assert "KAGGLE_INPUT_ROOT = '/kaggle/input'" in cell1
    assert "DRIVE_OUTPUT_DIR = None" in cell1

    # Simulate the exact Kaggle Input layout (Datasets + nested Kaggle Model + no qbh_dataset_audio_sha256.json)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        k_input = tmp / "kaggle_input"
        k_work = tmp / "kaggle_working"
        k_work.mkdir()
        ds_root = k_input / "datasets" / "user" / "qbh-clean-mir-qbsh-70-15-15" / "datasets"
        for sub in ("2_music_database", "dataset_split", "holdout", "mir_qbsh_extension"):
            (ds_root / sub).mkdir(parents=True)
        (ds_root / "combined_split_manifest.json").write_text("{}", encoding="utf-8")
        (ds_root / "song_name_mapping.json").write_text("{}", encoding="utf-8")
        (ds_root / "mir_qbsh_extension" / "manifest.json").write_text("{}", encoding="utf-8")

        cqt_dir = k_input / "datasets" / "user" / "qbh-cqt-cache-v6-1"
        (cqt_dir / "features").mkdir(parents=True)
        (cqt_dir / "qbh_cqt_manifest_v6_1.json").write_text("{}", encoding="utf-8")

        model_dir = k_input / "models" / "user" / "coverhunter_shs100k_pretrained.pth" / "pytorch" / "default" / "1"
        model_dir.mkdir(parents=True)
        (model_dir / "coverhunter_shs100k_pretrained.pth").write_bytes(b"stub")

        cell5_src = "".join(nb["cells"][5]["source"])
        # Execute only helper definitions up to DATASET_SOURCE check
        helper_src = cell5_src[:cell5_src.index("WARMSTART_CKPT =")] + "\n"
        split_fn_start = cell5_src.index("def is_v61_dataset_root(")
        split_fn_end = cell5_src.index("# ---------------- Dung dataset tu")
        helper_src += cell5_src[split_fn_start:split_fn_end] + "\n"
        find_split_start = cell5_src.index("def find_extracted_v61_splits():")
        find_split_end = cell5_src.index("pre_extracted_splits =")
        helper_src += cell5_src[find_split_start:find_split_end]
        kns = {
            "Path": Path, "os": __import__("os"), "collections": __import__("collections"),
            "WORKSPACE_DIR": str(k_work), "KAGGLE_INPUT_ROOT": str(k_input),
            "OUTPUT_ROOT": str(k_work / "qbh_final_v8"), "DATASET_OVERRIDE": None,
            "qbh_stage": lambda *a, **kw: None,
        }
        exec(helper_src, kns)
        splits = kns["find_extracted_v61_splits"]()
        assert splits == [(ds_root / "dataset_split").resolve()]
        assert kns["find_file_artifact"]("qbh_cqt_manifest_v6_1.json") == (cqt_dir / "qbh_cqt_manifest_v6_1.json")
        assert kns["find_file_artifact"]("coverhunter_shs100k_pretrained.pth") == (model_dir / "coverhunter_shs100k_pretrained.pth")

        # Verify legacy filename resolution in Kaggle gallery loader
        cell14_src = "".join(nb["cells"][14]["source"])
        assert "TITLE_TO_GALLERY_ID" in cell14_src
        assert "Eduard Artemyev - At Home Among Strangers" in cell14_src
        assert "kaggle_ro:" in cell14_src
        for ci, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                assert f"[CELL {ci}/18 DONE]" in "".join(cell["source"])

    # Verify Kaggle T4 x2 hardware optimization flags & mega-batch pipeline
    cell4_src = "".join(nb["cells"][4]["source"])
    assert "device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')" in cell4_src
    assert "torch.backends.cudnn.benchmark = True" in cell4_src
    assert "torch.backends.cudnn.deterministic = False" in cell4_src
    assert "EVAL_DEVICES = [torch.device(f'cuda:{i}') for i in range(NUM_GPUS)]" in cell4_src
    cell5_src_full = "".join(nb["cells"][5]["source"])
    assert "EVAL_BATCH_SIZE = 128" in cell5_src_full
    cell14_raw = "".join(nb["cells"][14]["source"])
    assert "with torch.inference_mode():" in cell14_raw
    assert "_resolve_cuda_dev(" in cell14_raw
    cell15_src = "".join(nb["cells"][15]["source"])
    assert "bump_model_sync_version()" in cell15_src

    # Execute Cell 6, 10, 11, 13 and Cell 14 inference/alignment block on synthetic CQTs
    k_infer_ns = {
        "__name__": "__main__",
        "os": __import__("os"),
        "math": math,
        "time": __import__("time"),
        "hashlib": __import__("hashlib"),
        "json": json,
        "OrderedDict": __import__("collections").OrderedDict,
        "np": np,
        "pd": __import__("pandas"),
        "torch": torch,
        "nn": nn,
        "F": F,
        "device": torch.device("cpu"),
        "AMP_ENABLED": False,
        "EMBEDDING_DIM": 256,
        "EVAL_BATCH_SIZE": 16,
        "GALLERY_SONG_BLOCK": 2,
        "REFERENCE_FRAME_BLOCK": 64,
        "PREPROCESS_CONFIG": {"hop_seconds": 3},
        "EVAL_DEVICES": [torch.device("cpu")],
        "Optional": Optional, "Tuple": Tuple, "Union": Union, "List": List, "Dict": Dict,
        "check_argument_types": lambda: True,
        "tqdm": lambda it, **kw: it,
        "RUN_CONFIG": {
            "arcface_subcenters": 3, "arcface_scale": 32.0, "arcface_margin": 0.25,
            "shingle_lengths": [8, 16], "csls_alpha": 0.45, "csls_top_k_hub": 50,
        },
    }
    for ci in (6, 10, 11, 13):
        exec("".join(nb["cells"][ci]["source"]), k_infer_ns)
    cell14_src = "".join(nb["cells"][14]["source"])
    # Inject synthetic CQT map instead of disk audio files
    rng_g = torch.Generator().manual_seed(7)
    synth_cqts = {
        f"song_{i}.wav": [torch.randn(1, 96, 83, generator=rng_g) for _ in range(5)]
        for i in range(4)
    }
    synth_cqts["q_0.wav"] = [synth_cqts["song_0.wav"][2].clone()]
    synth_cqts["q_1.wav"] = [synth_cqts["song_2.wav"][1].clone()]
    k_infer_ns["raw_cqts"] = lambda p: synth_cqts[str(p)]
    start_marker = "_GPU_REPLICA_STATE ="
    exec_block = "import copy, threading\nfrom concurrent.futures import ThreadPoolExecutor\n" + cell14_src[cell14_src.index(start_marker):]
    # Trim trailing CELL DONE print if not needed or run entire suffix; exec handles print fine
    exec(exec_block, k_infer_ns)

    m = k_infer_ns["ConformerByteHumModel"](num_classes=4, embedding_dim=256, input_layer="conv2d2", allow_random_init=True).eval()
    for p in m.parameters():
        p.requires_grad_(True)
    # Regression test: multi-thread ThreadPoolExecutor shard encoding must NOT retain autograd graphs even when requires_grad=True
    k_infer_ns["get_eval_replicas"] = lambda em, force_sync=False: [(torch.device("cpu"), em), (torch.device("cpu"), em)]
    g_mt, l_mt = k_infer_ns["encode_cqts"](m, [torch.randn(1, 96, 83) for _ in range(70)])
    assert g_mt.shape == (70, 256) and l_mt.shape == (70 * 41, 256)
    assert not g_mt.requires_grad and g_mt.grad_fn is None
    assert not l_mt.requires_grad and l_mt.grad_fn is None

    gallery = k_infer_ns["gallery_features"](m, {f"s{i}": f"song_{i}.wav" for i in range(4)})
    assert len(gallery) == 4 and all(g.shape == (5, 256) and l.shape == (5 * 41, 256) for g, l in gallery.values())

    # Test mega-batch aligned_positives
    a_g = F.normalize(torch.randn(3, 256), dim=-1)
    a_l = F.normalize(torch.randn(3, 41, 256), dim=-1)
    aligned = k_infer_ns["aligned_positives"](m, ["song_0.wav", "song_1.wav", "song_0.wav"], a_g, a_l)
    assert aligned.shape == (3, 1, 96, 83)

    # Test evaluate_queries (with real tqdm class supplied for progress bar)
    class _DummyTqdm:
        def __init__(self, *a, **kw): pass
        def update(self, n=1): pass
        def close(self): pass
        def __iter__(self): return iter([])
    k_infer_ns["tqdm"] = lambda *a, **kw: _DummyTqdm() if not a else a[0]
    rows = k_infer_ns["evaluate_queries"](m, gallery, [
        {"key": "q0", "song": "s0", "path": "q_0.wav"},
        {"key": "q1", "song": "s2", "path": "q_1.wav"},
    ])
    metrics = k_infer_ns["retrieval_metrics"](rows)
    assert metrics["fused_sota"]["mrr"] >= 0.99 and metrics["fused_diag"]["mrr"] >= 0.99

    # Verify both Colab & Kaggle V8 notebooks default V8 selection to diag_shingle and imbalanced CSLS doesn't self-penalize
    for nb_file in (V8_NOTEBOOK, kaggle_nb_path):
        nb_obj = json.loads(nb_file.read_text(encoding="utf-8"))
        c1_src = "".join(nb_obj["cells"][1]["source"])
        c1_ns = {}
        exec(c1_src, c1_ns)
        assert c1_ns["EVAL_PROTOCOL_V7"] == "v8"
        assert c1_ns["SELECTION_SCORE_V7"] == "diag_shingle"
        assert "csls_alpha=0.25" in "".join(nb_obj["cells"][5]["source"])

    imbalanced_queries = [{"key": f"q0_{i}", "song": "s0", "path": "q_0.wav"} for i in range(15)] + [
        {"key": "q1_0", "song": "s2", "path": "q_1.wav"}
    ]
    imb_rows = k_infer_ns["evaluate_queries"](m, gallery, imbalanced_queries)
    imb_metrics = k_infer_ns["retrieval_metrics"](imb_rows)
    assert imb_metrics["diag_shingle"]["mrr"] >= 0.99 and imb_metrics["fused_sota"]["mrr"] >= 0.99

    if torch.cuda.is_available():
        # Verify CUDA execution with BOTH unindexed torch.device('cuda') and 2-shard EVAL_DEVICES
        cu_ns = dict(k_infer_ns)
        cu_ns["device"] = torch.device("cuda")
        cu_ns["AMP_ENABLED"] = True
        cu_ns["EVAL_DEVICES"] = [torch.device("cuda:0"), torch.device("cuda:0")]
        for ci in (6, 10, 11, 13):
            exec("".join(nb["cells"][ci]["source"]), cu_ns)
        cu_ns["raw_cqts"] = lambda p: synth_cqts[str(p)]
        exec(exec_block, cu_ns)
        cu_ns["tqdm"] = lambda *a, **kw: _DummyTqdm() if not a else a[0]
        cm = cu_ns["ConformerByteHumModel"](num_classes=4, embedding_dim=256, input_layer="conv2d2", allow_random_init=True).to("cuda:0").eval()
        for p in cm.parameters():
            p.requires_grad_(True)
        al = cu_ns["aligned_positives"](cm, ["song_0.wav", "song_1.wav"], F.normalize(torch.randn(2, 256, device="cuda:0"), dim=-1), F.normalize(torch.randn(2, 41, 256, device="cuda:0"), dim=-1))
        assert al.shape == (2, 1, 96, 83)
        c_gal = cu_ns["gallery_features"](cm, {f"s{i}": f"song_{i}.wav" for i in range(4)})
        c_rows = cu_ns["evaluate_queries"](cm, c_gal, [
            {"key": "q0", "song": "s0", "path": "q_0.wav"},
            {"key": "q1", "song": "s2", "path": "q_1.wav"},
        ], pitch_shifts=(-1, 0, 1))
        c_met = cu_ns["retrieval_metrics"](c_rows)
        assert c_met["fused_sota"]["mrr"] >= 0.99
