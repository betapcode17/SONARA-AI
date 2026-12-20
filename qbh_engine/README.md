# Sonara QBH Engine (`qbh_engine/`)

Dịch vụ AI suy luận và truy hồi giai điệu thời gian thực (**QBH v4 / V8 Hybrid Coarse-to-Fine**), phục vụ cả giao diện Demo độc lập (`http://127.0.0.1:7860`) và API kết nối với Backend Web/Mobile (`/api/search`).

## Chức năng chính
- **Tiền xử lý Query (`query_processing.py`)**: Giải mã FFmpeg `16 kHz` mono, lọc thông dải Butterworth bậc 4 (`65–3500 Hz`), giảm nhiễu phổ thích ứng (`SNR >= 28 dB` tự bỏ qua để giữ nguyên họa âm), cắt khoảng lặng hai đầu kèm Click Guard.
- **Lập chỉ mục Dual-Branch (`scalable_index_v8.py`, `engine.py`)**: Nạp song song nhánh **Full Mix** và **Vocal Stem** (`htdemucs`) qua `ConformerEncoder (conv2d2, 41 frames, 256-D)` + `FAISS` (`IndexFlatIP` < 1,000 bài / `IndexHNSWFlat` >= 1,000 bài) + `float16` memmap SSD + `F0ContourCache`.
- **Truy hồi Lai 3 Tầng (`search_mode = v8_sota`)**:
  1. **Stage 1 (Coarse)**: Multi-Key TTA (`-1, 0, +1`, mở rộng `-2..+2` khi `< 8.5s`) + FAISS song song Mix/Vocal + khử Hubness CSLS tĩnh (`alpha=0.30`) → shortlist `AutoK` (`K=120` CUDA có Vocal).
  2. **Stage 2 (Fine)**: GPU Batched FP16 tính `Multi-Tempo Diagonal Shingle (8, 16)` (`0.8x, 1.0x, 1.25x`) + `Q85` + gộp nhánh Mix/Vocal theo **Asymmetric Guard** (`w_min = 0.35`, hạ `0.20` khi 1 nhánh vượt trội).
  3. **Stage 3 (Pitch Contour)**: `YIN F0 Subsequence DTW` (`±12` bán cung) tinh chỉnh lại **Top 10** ứng viên (`score += 0.12 * max(0, F0_sDTW - 0.55)`).

## Chạy cục bộ trên Windows
1. Đặt trọng số `qbh_final_v8_finetune_best.pth` (hoặc `qbh_final_v8_base_best.pth`) vào `checkpoints/`.
2. Chuẩn bị thư viện MP3 (`library/` hoặc `catalog_library/`) và Vocal Stems (`stems/<sha256>/vocals.wav`, tùy chọn).
3. Chạy `Install_Dependencies.bat` (lần đầu) → `Start_Demo.bat` (hoặc `Start_QBH_Tunnel.bat` để mở Cloudflare Quick Tunnel cho Backend cloud).

```powershell
.venv\Scripts\python.exe -u run_demo.py --no-browser --corpus catalog --device cuda --search-mode v8_sota --checkpoint checkpoints/qbh_final_v8_finetune_best.pth
```
