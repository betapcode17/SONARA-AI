# SONARA AI — Hệ thống Truy hồi Bài hát bằng Tiếng Ngân nga (Query-by-Humming)

Module AI lõi của nền tảng nghe nhạc **Sonara (PBL6)**, cho phép người dùng ngân nga hoặc hát một đoạn giai điệu ngắn (`3–15s`) để tìm đúng bài hát và **đoạn khớp chính xác theo giây** trong kho nhạc thực tế.

| Chỉ số Production (`997` bài · `62` truy vấn thực tế · RTX 3050) | Giá trị | Chỉ số Học thuật (`MIR-QBSH 48g` · 3-Seed Mean±Std) | Giá trị |
| :--- | :---: | :--- | :---: |
| **Recall@1** (Đúng ngay Top-1) | **79.03%** (`49/62`) | **Recall@1** | **91.08% ± 0.35%** |
| **Recall@5 / Recall@20** | **87.10% / 93.55%** | **Recall@5 / Recall@10** | **97.84% / 99.25%** |
| **MRR@20** | **0.8228** | **Micro MRR** | **0.9412 ± 0.0007** |
| **Độ trễ E2E (Wall p50)** | **1.86 s** (`warm 1.84 s`) | **VRAM sử dụng** | **2,359 / 4,096 MiB** |

---

## 1. Kiến trúc Tổng thể Hệ thống (Offline Indexing & Online Retrieval)

Hệ thống vận hành theo hai luồng tách biệt: **Luồng Offline** chuẩn bị chỉ mục song song **Full Mix + Vocal Stem** (`htdemucs`) dưới dạng vector FAISS + bản đồ khung `float16` + cache cao độ `F0`; **Luồng Online** thực thi **Truy hồi Lai 3 Tầng (Hybrid Coarse-to-Fine Retrieval)** kết hợp lọc âm thanh thích ứng và dịch tông đa khóa.

![Kiến trúc Hệ thống Truy hồi Giai điệu Sonara QBH v4](docs/figures/sonara_v4_architecture.png)

---

## 2. Dữ liệu & Tiền xử lý Âm thanh

### 2.1. Tập dữ liệu Huấn luyện, Đánh giá & Production

| Giai đoạn / Mục đích | Nguồn dữ liệu | Quy mô | Vai trò |
| :--- | :--- | :---: | :--- |
| **Stage 1 Pretrain** | **SHS100K** (Cover Song) | `265/265` tensors | Khởi tạo backbone bất biến hòa âm & nhịp điệu cho Conformer |
| **Benchmark khóa (`v6_1`)** | **CHAD + MIR-QBSH** (tách theo bài) | `348` bài (`244` train / `52` val / `52` test — **`1,467` queries**) | Tập Test chuẩn hóa cố định để so sánh công bằng mọi phiên bản |
| **Fine-tune mở rộng** | **V6.1 Train + HumTrans V8** | `719` bài train (`244` + `475` bài / `13,845` queries) | Mở rộng đa dạng giọng người thật; lọc chống rò rỉ với Val/Test |
| **Kho Production Web** | **Nhạc Việt & Quốc tế** (`library_1000`) | **`997` bài** (`997` Full Mix + `997` Vocal `htdemucs`) | Kiểm thử mở rộng `100 → 997` bài trên **`62` bản thu `Final_test`** |

### 2.2. Kiểm toán Chống Rò rỉ Dữ liệu Liên tập (M4 Leakage Audit)
Thực hiện kiểm tra 2 tầng trên toàn bộ cặp bài giữa tập kiểm thử **MIR-QBSH (`48` bài)** và hai nguồn mở rộng **CHAD (`300` bài)**, **HumTrans (`500` bài)** ([m4_section_3_1_4_table.md](qbh_ml/audit_m4_outputs/m4_section_3_1_4_table.md)):
- **Tầng 1 (So khớp tiêu đề Unicode NFC + Token Jaccard + Fuzzy):** `0` bài trùng giữa MIR-QBSH × CHAD (`HumTrans` dùng ID ẩn danh `humtrans_0001..0500` nên chuyển qua Tầng 2).
- **Tầng 2 (Đối chiếu Cosine Âm học bằng V8 `256-D` trên GPU):** Quét toàn bộ `48 × 800 = 38,400` cặp (`mean = 0.3613`, `p95 = 0.5717`, `max = 0.9478`), phát hiện đúng **`8` cặp** dân ca/thiếu nhi truyền thống vượt ngưỡng `0.85` (như *Jasmine Flower*, *Happy Birthday*, *Descendants of the Dragon*) để loại khỏi tập fine-tune.

### 2.3. Biểu diễn Đặc trưng CQT & Tiền xử lý Query DSP
1. **Log-CQT (`96 × 83`):** Chuẩn hóa audio về `16 kHz` mono, cắt cửa sổ trượt `10s` (bước nhảy `3s`), trích xuất phổ `CoverHunterCQT` gồm **`96` bins** (`12 bins/quãng tám`, `32–8000 Hz`, hop `0.04s`, nén thời gian `mean_size = 3` → `83` khung/chunk). So với STFT tuyến tính, thang logarit CQT giữ khoảng cách giữa các bán cung đồng đều theo trục tần số, giúp mô hình học bất biến dịch tông dễ dàng.
2. **Query DSP thích ứng ([query_processing.py](qbh_engine/query_processing.py)):**
   - Giải mã FFmpeg → Lọc thông dải Butterworth bậc 4 **`65–3500 Hz`** loại ù nền và gió micro.
   - **Adaptive Spectral Subtraction:** Đo tỷ lệ `SNR` từng bản thu; nếu bản thu sạch (`SNR >= 28 dB`) hệ thống **tự động bỏ qua** trừ phổ để tránh làm mảnh họa âm giọng hát.
   - **Edge Silence Trim + Click Guard:** Chỉ cắt khoảng lặng hai đầu (`top_db = 35`) kèm bộ lọc chống tiếng click chuột ở mép (`>= 0.4s`), giữ nguyên nhịp ngắt thở bên trong câu hát.

<p align="center">
  <img src="docs/figures/hinh_2_1_stft_vs_cqt.png" width="49%" alt="So sánh STFT và Log-CQT" />
  <img src="docs/figures/hinh_2_2_spectral_filtering.png" width="49%" alt="Hiệu quả Query DSP Bandpass và Adaptive Denoise" />
</p>

---

## 3. Mô hình Học sâu (`Conformer-ByteHum V8`)

Từ V6/V7 sang **V8** ([conformer.py](qbh_ml/src/qbh_ml/models/conformer.py), [qbh_net.py](qbh_ml/src/qbh_ml/models/qbh_net.py), [v8_2x_41f_256d.yaml](qbh_ml/configs/v8_2x_41f_256d.yaml)), kiến trúc được tối ưu cho chuỗi humming ngắn và biến thiên nhịp độ:

- **Backbone `Conv2dSubsampling2` (`conv2d2`) + 6 khối Conformer:** Giảm 4× chiều tần số nhưng **chỉ giảm 2× chiều thời gian**, nâng độ phân giải chuỗi cục bộ từ `20` lên **`41 frames/chunk`** (~`0.24s/frame`), đồng thời vẫn kế thừa trọn vẹn **`265/265` tensor pretrained SHS100K**.
- **Đầu ra song song `256-D`:**
  - `local_seq [B, 41, 256]`: Chuỗi đặc trưng cục bộ theo khung thời gian dùng cho căn chỉnh đường chéo.
  - `global_emb [B, 256]`: Vector toàn cục qua lớp **Attentive Statistics Pooling (ASP)** (trung bình + độ lệch chuẩn có trọng số attention).
- **Hàm mất mát đa mục tiêu (7 thành phần) & Lịch trình đào tạo:**
  - Kết hợp `Global Triplet` (`margin=0.20`) + `Cross-Batch Memory Bank` (`capacity=3072/8192`) với `Multi-Positive SupCon` (`τ=0.07`, `w=0.35`) + `SubCenterArcFaceHead` (`K=3` tâm con để tách tự nhiên giọng nam/nữ/điệp khúc) + nhánh miền cục bộ của ByteHum (`LAT`, `LAC` 4 prototypes, `GRL` `λ=0.2`, `Proto Diversity`).
  - Huấn luyện ổn định theo 3 pha: **Head-Warmup (2 epoch)** → **Gradual Unfreezing** (mở dần từ block trên xuống toàn mạng) + **Model EMA (`decay=0.995`)**.

![Kiến trúc Backbone Conformer-ByteHum V8](docs/figures/hinh_2_3_conformer_architecture.png)

### Nghiên cứu Cắt bỏ Thành phần (Ablation Study trên Locked Test 1,467 queries)
Số liệu trích từ `QBH_V8_ABLATION_EVAL_OUTPUTS/unified_test_ci95.csv`:

| Cấu hình mô hình | Macro MRR (95% CI) | Micro MRR | Recall@1 | Recall@5 | Recall@20 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v8_full` (Đầy đủ)** | **0.5694** `[0.4869, 0.6521]` | **0.6808** | 60.87% | **76.82%** | **87.12%** |
| Bỏ `SupCon + Memory Bank` (`v8_no_supcon`) | 0.5367 | 0.6738 | 60.94% | 75.05% | 86.37% |
| Bỏ `Sub-Center ArcFace` (`v8_no_subarc`) | 0.5117 | 0.6397 | 56.24% | 72.39% | 85.62% |
| Bỏ `LAT + LAC` cục bộ (`v8_no_local_lat_lac`) | **0.4813** (`-0.0881`) | **0.6130** | **54.53%** | **68.10%** | **80.98%** |

---

## 4. Quy trình Truy hồi Lai 3 Tầng (Online Retrieval Engine)

Thay vì chỉ so cosine vector toàn cục, `engine.py` và `scalable_index_v8.py` thu hẹp không gian tìm kiếm qua 3 tầng:

```text
Audio Humming ─▶ Query DSP (Bandpass + Adaptive Denoise + Trim) ─▶ CQT + Multi-Key TTA (-1,0,+1 / -2..+2 nếu <8.5s)
   │
   ├─▶ [Stage 1: Coarse Recall] FAISS song song (Full Mix & Vocal Stem) + Khử Hubness CSLS (α=0.30) ──▶ Shortlist K=120
   │
   ├─▶ [Stage 2: Fine Alignment] GPU Batched FP16: Multi-Tempo Diagonal Shingle L=(8,16) (0.8x, 1.0x, 1.25x)
   │                             + Q85 + Thích ứng độ dài + Asymmetric Guard trộn Mix/Vocal ─────────▶ Top-10
   │
   └─▶ [Stage 3: Pitch Contour] GPU YIN F0 + Numba Subsequence DTW (±12 bán cung) cho Top-10 ──────────▶ Xếp hạng & Mốc giây khớp
```

1. **Multi-Key TTA & Thích ứng độ dài:** Sinh sẵn đặc trưng dịch tông `(-1, 0, +1)` bán cung (`(-2..+2)` cho câu ngắn `< 8.5s`); ở Stage 2, câu `< 9.5s` tự cắt bỏ phần đệm lặng cuối (dùng shingle `(4, 8)` nếu `< 28` khung hợp lệ), còn câu `> 18s` chọn cửa sổ 4 chunk liên tiếp có số phiếu Stage 1 cao nhất.
2. **Stage 1 — FAISS + Static CSLS:** Dùng `IndexFlatIP` (`< 1,000` bài) hoặc `IndexHNSWFlat (M=32, efSearch=96)` (`>= 1,000` bài) chạy song song trên hai nhánh **Mix** và **Vocal**, cộng hiệu chỉnh **CSLS Hubness** (`s_adj = cos(q, r) - 0.30 · (hub(r) - μ)`) để loại bỏ bài hát nền dễ bắt nhầm, hợp nhất thành Shortlist `AutoK = 120`.
3. **Stage 2 — Batched FP16 Diagonal Shingle + Asymmetric Guard:** Đọc ma trận khung `float16` từ memmap lên GPU, quét tích chập đường chéo theo 3 tốc độ `(0.8x, 1.0x, 1.25x)` trên độ dài `(8, 16)` (~`2–4s` tiết tấu) gộp cùng `Q85` và `Global Max`: `V8 = 0.70·Diag + 0.30·(0.50·Q85 + 0.30·Diag + 0.20·G_max)`. Khi trộn điểm Mix và Vocal, cơ chế **Asymmetric Guard** giữ trọng số nhánh yếu `0.35` lúc đồng thuận và hạ xuống `0.20` khi Z-score cho thấy một nhánh vượt trội rõ rệt (`z_max >= 2.0` và `z_min <= 0.0`).
4. **Stage 3 — GPU YIN F0 Subsequence DTW:** Với query có tỷ lệ hữu thanh `voiced >= 25%`, trích đường cao độ MIDI và đối chiếu **Top-10** qua `±12` bán cung (`score += 0.12 · max(0, F0_sDTW - 0.55)`), cứu trực tiếp các ca hát lệch tông sâu vượt quá biên TTA.

---

## 5. Kết quả Thực nghiệm & Khả năng Mở rộng

### 5.1. Đối chiếu các Kiến trúc trên Locked Test (`1,467` queries / `348` gallery)
Số liệu tổng hợp từ `unified_test_ci95_complete.csv` và `v8_3seeds_summary.csv`:

| Phương pháp / Phiên bản | Dim | Macro MRR | Micro MRR | Recall@1 | Recall@5 | Recall@20 | E2E p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **pYIN + Chroma + DTW** | 12 | 0.2379 | 0.3597 | 30.40% | 40.53% | 52.02% | 5,393.9 ms (Search) |
| **CNN baselines** (`ResNet-18` / `VGG11-BN`) | 256 | 0.0343 / 0.1340 | 0.0631 / 0.1855 | 1.70% / 8.04% | 7.02% / 28.49% | 26.18% / 58.01% | 20.0 / 14.8 ms |
| **Conformer Scratch** (không pretrain) | 256 | 0.0800 | 0.0959 | 2.86% | 13.63% | 35.58% | 857.6 ms |
| **Stage 1 SHS100K Zero-Shot** | 128 | 0.2530 | 0.3597 | 27.74% | 43.76% | 60.46% | 148.5 ms |
| **V6.1 Baseline** | 128 | 0.4500 | 0.5397 | 44.85% | 64.21% | 77.37% | 149.8 ms |
| **V6.2 Fine-Tuned** | 128 | 0.4836 | 0.5788 | 49.22% | 67.48% | 80.10% | 153.5 ms |
| **V7 Final** | 128 | 0.4826 | 0.5655 | 47.65% | 66.12% | 78.66% | 153.0 ms |
| **V8 Base (3-Seed Mean ± Std, CSLS α=0.25)** | **256** | **0.6234 ± 0.0044** | **0.7412 ± 0.0064** | **68.23% ± 0.80%** | **80.30% ± 0.54%** | **90.23% ± 0.41%** | **363.8 ± 8.2 ms** |

> Chi tiết theo từng miền trên **V8 Base (3-Seed Mean ± Std)** (`v8_3seeds_per_domain.csv`):
> - **`MIR-QBSH Standard (48g)`**: Micro MRR **`0.9412 ± 0.0007`**, R@1 **`91.08% ± 0.35%`**, R@5 **`97.84% ± 0.32%`**
> - **`MIR-QBSH Unseen (348g)`**: Micro MRR **`0.9350 ± 0.0049`**, R@1 **`90.38% ± 0.76%`**, R@5 **`97.09% ± 0.09%`**
> - **`CHAD Unseen (348g)`**: Micro MRR **`0.5806 ± 0.0079`**, R@1 **`49.87% ± 0.87%`**, R@5 **`66.38% ± 0.97%`**
>
> Ngoài ra, bản **V8 + HumTrans Fine-Tune** (`719` bài train, ghi nhận tại [docs/ARCHITECTURE_EVOLUTION.md](docs/ARCHITECTURE_EVOLUTION.md)) nâng tiếp kết quả `1,467` queries lên `fused_sota` MRR **`0.7576`**, R@1 **`70.14%`**.

### 5.2. Kiểm thử Kho Thực tế `997` Bài (`62` Truy vấn `Final_test`) & Scaling `100 → 997`
Đánh giá trực tiếp kho nhạc thật Web (`eval_scale_100_to_1000.csv` trên Colab T4 cho Mix-only và benchmark nội bộ trên RTX 3050 cho cấu hình Production v4):

| Cấu hình Hệ thống | Quy mô Kho | Recall@1 | Recall@5 | Recall@20 | MRR / MRR@20 | E2E Latency (p50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V8 Mix-Only (`AutoK=100`, T4) | 100 bài | 74.19% | 91.94% | 98.39% | 0.8235 | 527.7 ms |
| V8 Mix-Only (`AutoK=120`, T4) | 500 bài | 64.52% | 79.03% | 93.55% | 0.7126 | 654.0 ms |
| **Stage 1 Only** (Vector thô, T4) | 997 bài | 37.10% | 53.23% | 70.97% | 0.4476 | 237.8 ms |
| **V8 Mix-Only** (`AutoK=100`, T4) | 997 bài | 54.84% | 72.58% | 85.48% | 0.6324 | 715.7 ms |
| **QBH v4 (`Mix + Vocal`, 2-Stage cố định 0.35, RTX 3050)** | 997 bài | 77.42% | — | — | 0.8103 (MRR@20) | — |
| **QBH v4 (`Mix + Vocal + Asymmetric Guard`, RTX 3050)** | 997 bài | 77.42% | — | — | 0.8147 (MRR@20) | — |
| **QBH v4 Final (`+ Stage 3 YIN F0 Top-10`, RTX 3050)** | **997 bài** | **79.03%** (`49/62`) | **87.10%** (`54/62`) | **93.55%** (`58/62`) | **0.8228** (MRR@20) | **1,858.9 ms** |

![Báo cáo Scaling 100 đến 997 bài hát](docs/figures/sonara_v8_scale_1000_report.png)

---

## 6. Cấu trúc Thư mục & Cài đặt

```text
SONARA-AI/
├── README.md                          # Tổng quan Data, Model, Retrieval & Results
├── qbh_engine/                        # Inference & Production Retrieval Server (V8/v4 3-Stage)
│   ├── engine.py                      # Luồng truy hồi Hybrid 3 tầng + Dual-Branch Mix/Vocal
│   ├── scalable_index_v8.py           # FAISS IndexFlatIP/HNSW + memmap FP16 + Batched Diagonal Shingle
│   ├── melody.py                      # GPU YIN F0 + Numba Subsequence DTW (Stage 3)
│   ├── query_processing.py            # Query DSP (Bandpass 65–3500 Hz, Adaptive Denoise, Click Guard)
│   ├── model_definitions.py           # Kiến trúc ConformerEncoder + CoverHunterCQT cho suy luận
│   ├── run_demo.py & static/          # HTTP Server (:7860) + Web Demo độc lập
│   ├── library_1000/                  # Metadata manifest_1000 & ground truth Final_test (không chứa MP3)
│   ├── notebooks/                     # Notebooks Colab Index / Scale Eval / Tách Vocal Stem
│   └── checkpoints/.gitkeep           # Đặt file .pth tại đây (không commit weights lên Git)
├── qbh_ml/                            # Training, Data Prep, Leakage Audit & Ablation (PyTorch)
│   ├── configs/                       # Cấu hình YAML (v7_256d.yaml, v8_2x_41f_256d.yaml)
│   ├── src/qbh_ml/                    # audio/, data/, engine/, losses/, models/, retrieval/
│   ├── scripts/                       # train.py, evaluate.py, search.py, check_m4_leakage_audit.py
│   ├── tests/                         # Unit tests (pytest)
│   ├── notebooks/                     # Notebooks Train / Ablation / Master Unified Eval
│   └── audit_m4_outputs/              # Bảng kiểm toán chống rò rỉ dữ liệu M4
├── stage1_csi/                        # Stage 1 Cover Song Identification (CoverHunter + ResNet-IBN)
└── docs/
    ├── ARCHITECTURE_EVOLUTION.md      # Chi tiết tiến hóa từ V0 -> V8 + HumTrans
    └── figures/                       # Hình minh họa báo cáo & README
```

### Chạy Production Server (`qbh_engine`)
```powershell
cd qbh_engine
# 1. Cài môi trường (.venv) lần đầu trên Windows:
.\Install_Dependencies.bat
# 2. Đặt checkpoint (qbh_final_v8_finetune_best.pth) vào qbh_engine/checkpoints/
#    và nhạc vào qbh_engine/catalog_library/ (hoặc library/)
# 3. Khởi động AI Engine + Demo UI tại http://127.0.0.1:7860:
.\Start_Demo.bat
# Hoặc chạy chế độ catalog CUDA & mở Cloudflare Tunnel cho Web/Mobile Backend:
.\Start_QBH_Tunnel.bat
```

### Chạy Huấn luyện & Kiểm thử Unit Test (`qbh_ml`)
```powershell
cd qbh_ml
pip install -r requirements.txt
pytest tests/
python scripts/train.py --config configs/v8_2x_41f_256d.yaml --manifest path/to/manifest.json --dry-run
```
