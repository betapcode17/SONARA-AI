# Lịch sử Tiến hóa & Chi tiết Kiến trúc Các Phiên bản QBH (Từ cũ nhất đến mới nhất)

Tài liệu này tổng hợp đầy đủ các kiến trúc, kỹ thuật huấn luyện, cơ chế truy hồi và kết quả thực nghiệm qua từng giai đoạn phát triển của hệ thống **Query-by-Humming (QBH)** trong dự án **PBL6 (Sonara)** — từ baseline truyền thống đến phiên bản mới nhất **Conformer-ByteHum V8** và bộ **Benchmark đối chứng CNN thuần**.

---

## 1. Bảng tóm tắt tiến hóa kiến trúc

| Phiên bản / Giai đoạn | Backbone & Pooling | Đặc trưng đầu vào | Chiến lược Loss & Đào tạo | Cơ chế Truy hồi (Retrieval) | Kết quả tiêu biểu (MRR / Recall@1) |
|---|---|---|---|---|---|
| **Giai đoạn 0 (Baseline cũ)** | `Shallow CNN` (`QBH.pdf`) / `ResNet-IBN-18 + GeM` (Stage 1 CSI) / `pYIN + DTW` | Log-CQT (`84` bins @ 22.05 kHz cho CSI) hoặc Chroma 12 nốt | Triplet Loss cơ bản / Đối sánh chuỗi DTW | Global Cosine / Subsequence DTW | Shallow CNN: MRR `0.3767`, R@1 `16.67%` (`chuong_5.md`) |
| **V3 – V5 (Chuyển giao)** | `Conformer 6 blocks` (`conv2d` 4x, `20` frames) + `ASP` (`128-D`) | `Log-CQT 96 × 83` @ 16 kHz | Bắt đầu ghép `ByteHum`: `LAC`, `LAT`, `GRL` | Global + Local MaxMean | V5: MRR `~0.35` (`PBL6_QBH_FINAL_REPORT.md`) |
| **V6.1 Baseline** | `Conformer 6 blocks` (`conv2d` 4x) + `ASP` (`128-D`), Pretrained `SHS100K` | `Log-CQT 96 × 83` (`12 bins/oct`, `32–8000 Hz`) | `Global Triplet` + `LAT` + `LAC` + `Domain GRL` + `Proto Div` | `Fused`: `0.75 Local + 0.25 Global` | Test (`1,467` q / `348` bài): MRR `0.4412`, R@1 `34.80%` |
| **V6.2 Fine-Tuned** | Giữ `Conformer 4x` (`128-D`) + thử nghiệm Stage-2 `SimilarityCNN` / `ResidualSimilarityCNN` | `Log-CQT 96 × 83` + `Reverb/Echo` & `Harmonic Noise` Aug | Mature Hard Mining + CQT Augmentations + Stage-2 Reranker | `Top-K Quantile Q85` + `ByteCover3 Diagonal Shingles` | Fused Q85: MRR `0.5086`, R@1 `42.23%`; +Diag Shingle: MRR `0.5489`, R@1 `45.60%` |
| **V7 Final** | `Conformer 4x` (`20` frames) + `ASP` + Orthogonal Projection (`128→256D` trong `v7_256d.yaml`) | `Log-CQT 96 × 83` + `Low-band degradation` (`8kHz, 8-bit TPDF`) | Thêm `Sub-Center ArcFace (K=3)`, `Memory Bank`, `SupCon`, `Aligned Positives`, `Head-Warmup`, `EMA` | `Multi-Tempo Diagonal Shingle` + `Song-Balanced CSLS` | Test (`683` q / `35` bài, `shift=0`): `fused` MRR `0.4910`, `diag_shingle` MRR `0.5114` |
| **V8 Final (Gốc)** | **`Conformer 2x` (`conv2d2`, `41` frames) + `ASP` + `256-D`** | `Log-CQT 96 × 83` + `V6.1 + MIR-QBSH` (`348` bài) | Full V7 + `SupCon (0.35)` + `Memory Bank (3072)` + `Label Smoothing (0.1)` + `40 epochs` | `Diag Shingle L=(8,16)` + `Fused Diag` + `CSLS (α=0.45)` + **Multi-Key TTA (`-1, 0, +1`)** | Test (`1,467` q / `52` bài): `diag_shingle` MRR **`0.7363`** (R@1 **`67.48%`**), `fused_sota` MRR `0.6370` |
| **V8 + HumTrans Fine-Tune (Mới nhất)** | Giữ **`Conformer 2x (41f, 256-D)`** (Warm-start từ `qbh_final_v8_best.pth`) | `V6.1` (`244` bài) + **`HumTrans V8`** (`475` bài / `13,845` queries) = `719` bài train | `Memory Bank (8192)` + LR nhẹ (`5e-5` / `3e-4`) + `25 epochs` (`passes=2`) + lọc chống rò rỉ | `Diag Shingle L=(8,16)` + `CSLS (α=0.25)` + **Multi-Key TTA (`-1, 0, +1`)** | Test (`1,467` q / `52` bài): `fused_sota` MRR **`0.7576`** (R@1 **`70.14%`**), `diag_shingle` MRR **`0.7470`** |
| **Đối chứng CNN thuần** | Thay `Conformer+ASP` bằng `AlexNet`, `VGG11/16_BN`, `MobileNetV2`, `ResNet18/34` (`AdaptiveAvgPool2d`) | `Log-CQT 96 × 83` (`PyCqt` chuẩn V8) hoặc `Log-Mel` | Giữ nguyên 100% 7 thành phần Loss, `EMA`, `Aligned Positives` của V8 | Giữ nguyên bộ chấm điểm V8 (`diag_shingle`, `fused_diag`, `fused_sota`) | Chạy thực nghiệm trên Kaggle / Colab để đối chứng 1-1 |

---

## 2. Chi tiết kiến trúc từng phiên bản (từ cũ nhất đến mới nhất)

### 2.1. Giai đoạn 0: Các hướng tiếp cận nền tảng (DSP/DTW & CNN 2D sơ khai)
1. **Nhánh trích xuất giai điệu & đối chiếu chuỗi (`pYIN + Chroma + Subsequence DTW`)** — [melody_dtw.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/retrieval/melody_dtw.py), [melody.py](file:///e:/HOCKY7/PBL6/qbh_ml/web_demo/melody.py):
   - Trích đường cao độ cơ bản $F_0$ bằng `pYIN` kết hợp phổ `Chroma 12 lớp cao độ` (bất biến quãng tám).
   - Quét `Subsequence DTW` qua 12 phép dịch bán cung (`-6` đến `+5`) để tìm đoạn khớp nhất.
   - **Hạn chế:** Độ trễ cao khi kho nhạc lớn (`p50 = 12.33s` trên 300 bài nếu chạy toàn bộ gallery), nhạy cảm với nhiễu nhạc nền. Hiện được giữ làm **tùy chọn Reranker Chặng 2** (`hybrid` / `cascade` trên Web Demo).
2. **Baseline CNN 2D (`Shallow CNN` & `ResNet-IBN-18`)** — lưu trong lịch sử git `01_stage1_cover_song_csi/src/resnet_ibn.py`:
   - `ResNetIBN` (gồm khối `BasicBlockIBN` kết hợp InstanceNorm + BatchNorm, `GeMPooling(p=3.0)`, và lớp `fc` khởi tạo trực giao `512-D`) dùng cho Stage 1 Cover Song Identification (CSI) trên CQT `84` bins @ `22,050 Hz`.
   - `Shallow CNN` (theo mô hình tham chiếu `QBH.pdf`) đóng vai trò baseline QBH ban đầu, đạt MRR `0.3767`, Recall@1 `16.67%` (`chuong_5.md`).
   - **Hạn chế:** CNN 2D giảm mẫu mạnh theo cả hai chiều, mất chi tiết biến thiên giai điệu theo thời gian và không học được phụ thuộc xa giữa các nốt nhạc.

---

### 2.2. Giai đoạn 1: V3 – V5 (Chuyển sang Conformer + Khung ByteHum ban đầu)
- Thay backbone CNN bằng **Conformer Encoder** pretrained trên tập Cover Song **SHS100K** (`coverhunter_shs100k_pretrained.pth`):
  - Chuẩn hóa đầu vào về `16,000 Hz`, cắt cửa sổ trượt `10s` (bước nhảy `3s`), trích xuất **Log-CQT (`96 × 83`)** (`12 bins/quãng tám`, `fmin = 32 Hz`, `fmax = 8000 Hz`, nén thời gian `shorter(mean_size=3)`).
  - Backbone gồm `Conv2dSubsampling4` (giảm 4× thời gian & tần số: `[B, 83, 96] → [B, 20, 256]`) + **6 khối `ConformerBlock`** (Macaron FFN → Multi-Head Self-Attention 4 heads → Depthwise Conv1d `kernel=15` → FFN) → `local_seq [B, 20, 128]`.
  - Lớp **`AttentiveStatisticsPooling` (ASP)** tính trung bình và độ lệch chuẩn có trọng số attention theo thời gian → `global_emb [B, 128]`.
- Bước đầu đưa vào các nhánh thích ứng miền của **ByteHum (ICASSP 2024)**:
  - **LAC (`LocalAlignmentClassifier`)**: 4 prototype/bài hát trên chuỗi `local_feat`.
  - **LAT (`LocalAlignmentTriplet`)**: Triplet loss dựa trên độ tương đồng MaxMean giữa chuỗi khung cục bộ.
  - **GRL + `LocalDomainClassifier`**: Mạng đối nghịch (`Conv1d k=3 → k=1`) xóa khoảng cách miền giữa giọng humming thô và vocal/nhạc gốc.

---

### 2.3. Phiên bản V6.1 Baseline (`conformer_bytehum_qbh_final_v6_1_colab.ipynb`)
- Hoàn thiện bộ dữ liệu chuẩn **`v6_1`** (`300` bài gốc + `48` bài `MIR-QBSH` = `348` bài) với cấu trúc tách bạch `train / val / test` theo bài hát (song-disjoint).
- Cố định kiến trúc `Conformer-ByteHum 128-D` với chiến lược đóng băng sâu 3 block đầu (`freeze_blocks = 3`), giữ nguyên thống kê `_global_cmvn` từ `SHS100K`.
- Chấm điểm bằng tổ hợp `0.75 * local_mean + 0.25 * global_max`.
- **Kết quả (`chuong_5.md`, `1,467` queries / `348` bài):** MRR `0.4412`, Recall@1 `34.80%`, Recall@5 `52.10%`, Recall@20 `78.90%`.

---

### 2.4. Phiên bản V6.2 Fine-Tuned & Reranker Chặng 2 (`conformer_bytehum_qbh_final_v6_2_colab.ipynb`)
- **Nâng cấp Augmentation trên miền CQT** ([augment.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/audio/augment.py)):
  - `UnifiedQBHAugmenter`: Tempo Warp (`0.75x–1.30x`), Pitch Shift (`85%` xác suất, `80%` trong `[-4, +4]` bán cung & `20%` nhảy quãng tám `±12`), `Reverb & Echo` (`prob=0.40`, `decay=0.25–0.45`), và `Background Harmonic Noise` (`prob=0.35`).
- **Nâng cấp bộ chấm điểm Chặng 1:**
  - Thay trung bình toàn bộ khung ở nhánh Local bằng **Top-K Quantile Pooling (`Q85`)** — chỉ lấy trung bình của `85%` khung khớp nhất để chống nhiễu từ các đoạn hụt hơi/ngân sai.
  - Thử nghiệm **`Multi-Tempo Diagonal Shingles`** (tích chập đường chéo theo 3 tỷ lệ nhịp `0.8x, 1.0x, 1.25x`), đẩy MRR từ `0.5086` lên `0.5489` (`chuong_5.md`).
- **Thử nghiệm Reranker Chặng 2** ([similarity_cnn.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/models/similarity_cnn.py)):
  - Phát triển `SimilarityCNN`, `ResidualSimilarityCNN`, và `TwoChannelResidual` đọc trực tiếp bản đồ tương đồng cosine `(T_query × T_ref)` của Top-K ứng viên từ Chặng 1.

---

### 2.5. Phiên bản V7 Final (`conformer_bytehum_qbh_final_v7_colab.ipynb`, [v7_256d.yaml](file:///e:/HOCKY7/PBL6/qbh_ml/configs/v7_256d.yaml))
- **Mục tiêu:** Nâng cấp từ Metric Learning cục bộ sang **SOTA Large-Margin & Contrastive Learning**, đồng thời chống hubness khi kho nhạc phình to.
- **Các nâng cấp kiến trúc & huấn luyện chính** ([qbh_net.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/models/qbh_net.py), [trainer.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/engine/trainer.py)):
  1. **Orthogonal Projection (`128-D → 256-D`)**: Thêm `local_projection` và `global_projection` khởi tạo trực giao (`nn.init.orthogonal_`) trong thiết kế V7 256-D (bản chạy `qbh_final_v7_train_outputs-4.zip` giữ `128-D` warm-start từ `V6.2`).
  2. **`SubCenterArcFaceHead` (`K=3` sub-centers, `scale=32.0`, `margin=0.25`)**: Cho phép mỗi bài hát có 3 tâm con trên siêu cầu đơn vị (phân tách tự nhiên giọng nam, giọng nữ, hoặc đoạn điệp khúc/phiên khúc).
  3. **`CrossBatchMemoryBank` + `memory_bank_supcon_loss`**: Lưu hàng nghìn embedding qua các batch trước (`2048`–`4096`) để khai thác hard-negatives và tính Multi-Positive Supervised Contrastive Loss (`τ=0.07`).
  4. **`_select_aligned_positives` (Aligned Positive Selection)**: Dùng anchor sạch (chưa augment) chọn ra chunk 10s khớp nhất trong bag tham chiếu cùng fragment trước khi tính loss.
  5. **Chiến lược đào tạo ổn định**: `Head-Warmup` (chỉ mở khóa các head mới ở 2–3 epoch đầu) → `Gradual Unfreezing` → **`ModelEMA (decay=0.995)`** + `Low-band degradation` (`8 kHz, 8-bit TPDF`, xác suất `0.30`).
  6. **Cơ chế Retrieval V7** ([scoring.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/retrieval/scoring.py)): Kết hợp `Local Q85` + `Multi-Tempo Diagonal Shingles (0.8x, 1.0x, 1.25x)` + **Song-Balanced Impostor CSLS Hubness Reduction** (`alpha=0.45`, `top_k_hub=50`).

---

### 2.6. Phiên bản V8 Final — Mới nhất & Mạnh nhất (`conformer_bytehum_qbh_final_v8_colab.ipynb` / `kaggle.ipynb`, [v8_2x_41f_256d.yaml](file:///e:/HOCKY7/PBL6/qbh_ml/configs/v8_2x_41f_256d.yaml))
- **Đột phá cốt lõi ở phần thân (`Conv2dSubsampling2`)**:
  - Thay `Conv2dSubsampling4` (giảm 4× thời gian → `20 frames/chunk`) bằng **`Conv2dSubsampling2` (`input_layer = conv2d2`)** trong [conformer.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/models/conformer.py#L8-L30): giảm 4× tần số nhưng **chỉ giảm 2× thời gian**, tăng gấp đôi độ phân giải chuỗi đặc trưng cục bộ lên **`41 frames/chunk`** (~`0.24s/frame`).
  - Nhờ `41 frames`, bộ lọc đường chéo mở rộng thành **`shingle_lengths = [8, 16]`** (khớp chính xác cấu trúc giai điệu dài ~2–4 giây).
- **Hoàn thiện cấu hình 256-D + SupCon + MIR-QBSH**:
  - `embedding_dim = 256`, `memory_capacity = 3072`, `supcon_weight = 0.35`, `label_smoothing = 0.10`, `epochs = 40`, `patience = 8`, transfer learning trực tiếp toàn bộ trọng số từ `coverhunter_shs100k_pretrained.pth`.
  - Đánh giá trên toàn bộ **tập Test V6.1 + MIR-QBSH (`1,467` queries / `52` bài trên gallery `348` bài)** với **Multi-Key TTA (`test_pitch_shifts = [-1, 0, 1]`)**.
- **Kết quả đo thực tế ([test_metrics_v8.json](file:///e:/HOCKY7/PBL6/qbh_ml/qbh_final_v8_train_outputs/train/test_metrics_v8.json)):**
  - **`diag_shingle`**: Micro MRR **`0.7363`**, Macro Song MRR `0.6291`, Recall@1 **`67.48%`**, Recall@5 **`80.64%`**, Recall@10 `85.55%`, Recall@20 **`90.73%`**, Recall@50 `95.16%`.
  - **`fused_diag`**: Micro MRR **`0.7201`**, Macro Song MRR `0.6135`, Recall@1 **`65.37%`**, Recall@5 **`79.75%`**, Recall@20 `89.50%`.
  - **`fused_sota` (CSLS)**: Micro MRR `0.6370`, Macro Song MRR `0.5899`, Recall@1 `56.65%`, Recall@5 `70.69%`, Recall@20 `84.80%`.

---

### 2.7. Phiên bản Conformer-ByteHum V8 Fine-Tune thêm HumTrans (`V8 + HumTrans`) — Bản mạnh nhất đã có kết quả
- **Trạng thái:** **Đã có đầy đủ notebook huấn luyện, dữ liệu mở rộng và kết quả test đóng gói** tại [conformer_bytehum_qbh_final_v8_finetune_kaggle.ipynb](file:///e:/HOCKY7/PBL6/qbh_ml/notebooks/conformer_bytehum_qbh_final_v8_finetune_kaggle.ipynb) và [qbh_final_v8_finetune_outputs.zip](file:///e:/HOCKY7/PBL6/qbh_final_v8_finetune_outputs.zip).
- **Khởi tạo & Kiến trúc:**
  - Giữ nguyên hoàn toàn kiến trúc **`Conformer 2x` (`input_layer = conv2d2`, `41 frames/chunk`, `256-D`) + `ASP`** từ checkpoint `qbh_final_v8_best.pth` của V8 gốc (không thay đổi thân mạng).
  - Làm mới và mở rộng 2 head phân loại (`SubCenterArcFaceHead` và `LocalAlignmentClassifier`) theo tổng số lớp mới sau khi gộp dữ liệu, kèm bước **`Head-Warmup` 2 epoch đầu** (đóng băng backbone, chỉ train head) trước khi mở khóa tinh chỉnh toàn mạng.
- **Dữ liệu mở rộng `HumTrans QBH V8`** ([humtrans_summary.json](file:///e:/HOCKY7/PBL6/qbh_ml/kaggle_humtrans_v8/humtrans_summary.json)):
  - Bổ sung **`13,845` queries / `475` bài hát** (`v8_humtrans_train_manifest.csv`, chuẩn `16 kHz Mono MP3`, tổng `2,567.1 MB`) vào `244` bài train V6.1 gốc → **`719` bài train** (tự động lọc chống rò rỉ với tập `val`/`test` của V6.1).
  - Tập Test khóa cố định vẫn giữ nguyên **`1,467` queries / `52` bài** trên gallery `348` bài để so sánh trực tiếp công bằng với V8 gốc.
- **Điều chỉnh siêu tham số tối ưu cho tập >700 bài (`run_contract.json`):**
  - `memory_capacity`: tăng từ `3072` → **`8192`** để cung cấp đủ negative đa dạng cho `SupCon` và `Cosine Triplet`.
  - Learning rate hạ nhẹ để bảo toàn biểu diễn của V8: `lr_backbone = 5e-5`, `lr_embed = 5e-5`, `lr_heads = 3e-4`, `lr_unfreeze_lower = 1e-5`, `lr_unfreeze_upper = 3e-5`.
  - Lịch trình: `epochs = 25`, `patience = 6`, `epoch_song_passes = 2` (`~2,876` queries/epoch).
  - Retrieval: chọn best checkpoint theo `diag_shingle_macro_song_mrr`, tinh chỉnh **`csls_alpha = 0.25`** (thay vì `0.45` ở V8 gốc) kết hợp `Multi-Key TTA (-1, 0, +1)`.
- **Kết quả đo thực tế trên Locked Test (`1,467` queries / `52` bài — `test_metrics_v8.json` trong `qbh_final_v8_finetune_outputs.zip`):**
  - **`fused_sota` (CSLS + Diag Shingle + Multi-Key TTA)**: Micro MRR **`0.7576`** (+`0.1206` so với `0.6370` của V8 gốc), Macro Song MRR **`0.6602`** (+`0.0703`), Recall@1 **`70.14%`** (+`13.49%`), Recall@5 **`82.00%`**, Recall@10 **`86.64%`**, Recall@20 **`90.93%`**, Recall@50 **`95.91%`**.
  - **`diag_shingle`**: Micro MRR **`0.7470`**, Macro Song MRR **`0.6585`**, Recall@1 **`68.92%`**, Recall@5 **`81.53%`**, Recall@50 **`95.43%`**.
  - **`fused_diag`**: Micro MRR **`0.7352`**, Macro Song MRR **`0.6445`**, Recall@1 **`67.69%`**, Recall@5 **`79.96%`**.

---

### 2.8. Nhánh Benchmark Đối chứng Công bằng CNN Thuần (`benchmark_vision_cnn_vs_conformer_kaggle.ipynb` / `colab.ipynb`)
- Phục vụ đánh giá khoa học 1-1 giữa **CNN thị giác thuần** (`alexnet`, `vgg11_bn`, `vgg16_bn`, `mobilenet_v2`, `resnet18`, `resnet34`) và **Conformer** ([benchmark_vision_cnn_vs_conformer_kaggle.ipynb](file:///e:/HOCKY7/PBL6/qbh_ml/notebooks/benchmark_vision_cnn_vs_conformer_kaggle.ipynb)):
  - **Giữ nguyên 100%**: Dữ liệu `v6_1` (`seed = 42`), đầu vào `PyCqt (96 × 83)`, `UnifiedQBHAugmenter`, `select_aligned_positives`, toàn bộ 7 thành phần loss V8, `ModelEMA`, và giao thức chấm điểm V8 (`diag_shingle`, `fused_diag`, `fused_sota`).
  - **Chỉ thay phần thân (`ConformerEncoder + ASP`)**: dùng backbone CNN trích feature map `[B, C_out, F', T']`, gộp `AdaptiveAvgPool2d(1,1)` cho nhánh Global và `fmap.mean(dim=2)` cho nhánh Local, đồng thời cung cấp thêm **`conformer_scratch`** (Conformer + ASP train từ đầu không dùng SHS100K) để đối chứng thuần túy về mặt kiến trúc.

---

## 3. Tài liệu & File liên quan trong thư mục
- Bảng số liệu Excel tổng hợp toàn bộ phiên bản: [Tong_hop_ket_qua_cac_phien_ban.xlsx](file:///e:/HOCKY7/PBL6/qbh_ml/Tong_hop_ket_qua_cac_phien_ban.xlsx)
- Mã nguồn kiến trúc lõi: [conformer.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/models/conformer.py), [qbh_net.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/models/qbh_net.py), [similarity_cnn.py](file:///e:/HOCKY7/PBL6/qbh_ml/src/qbh_ml/models/similarity_cnn.py)
- Cấu hình V7 & V8: [v7_256d.yaml](file:///e:/HOCKY7/PBL6/qbh_ml/configs/v7_256d.yaml), [v8_2x_41f_256d.yaml](file:///e:/HOCKY7/PBL6/qbh_ml/configs/v8_2x_41f_256d.yaml)
- Kết quả & Hợp đồng chạy V8: [run_contract.json](file:///e:/HOCKY7/PBL6/qbh_ml/qbh_final_v8_train_outputs/train/run_contract.json), [test_metrics_v8.json](file:///e:/HOCKY7/PBL6/qbh_ml/qbh_final_v8_train_outputs/train/test_metrics_v8.json)
