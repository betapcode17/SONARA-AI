# Kết quả Kiểm tra Trùng lặp Dữ liệu Liên tập M4 (§3.1.4)

## 1. Tầng 1 — Đối chiếu tên bài hát (Unicode NFC + Token Jaccard + Fuzzy)

| Cặp tập dữ liệu | Số bài đối chiếu | Trùng khớp tên (fuzzy >= 0.78 / Jaccard >= 0.65) | Ghi chú |
| :--- | :---: | :---: | :--- |
| MIR-QBSH vs CHAD | 48 × 300 | 0 | So khớp trực tiếp tiêu đề chuẩn hóa |
| MIR-QBSH vs HumTrans | 48 × 500 | N/A (ID ẩn danh) | HumTrans chỉ cung cấp ID humtrans_0001..0500, kiểm chứng qua Tầng 2 Acoustic |
| MIR-QBSH vs SHS100K | 48 × 0 | N/A (không có metadata tên bài) | Inspected coverhunter_shs100k_pretrained.pth: top-level keys=['generator']; song-title metadata absent (0 metadata keys found). |

## 2. Tầng 2 — Đối chiếu Tương đồng Giai điệu (Acoustic Near-Duplicate)

- **Mô hình trích xuất**: `ConformerByteHum (qbh_final_v8_best.pth, dim=256, conv2d2)`
- **Phạm vi kiểm tra**: `48` bài MIR-QBSH × `800` bài (`CHAD + HumTrans`) = `38400` cặp (pitch shifts: `[0]`)
- **Phân bố Max-Chunk Cosine**: `mean = 0.3613`, `p95 = 0.5717`, **`max = 0.9478`**
- **Số cặp vượt ngưỡng `cosine >= 0.85`**: **`8` cặp**

### Top cặp có độ tương đồng âm học cao nhất (để kiểm tra thủ công)

| Nhóm | MIR-QBSH | Bài đối chiếu | Max Chunk Cosine | Pitch Shift | Trạng thái |
| :--- | :--- | :--- | :---: | :---: | :--- |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00018 (Only Mom Is Good in the World (Shi Shang Zhi You Ma Ma Hao)) | humtrans_0084 | 0.8609 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00020 (Happy Birthday) | humtrans_0004 | 0.8503 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00024 (Clay Doll (Niwawa)) | humtrans_0244 | 0.8829 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00026 (Great Wall Ballad (Chang Cheng Yao)) | humtrans_0333 | 0.8834 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00029 (Jasmine Flower (Mo Li Hua)) | humtrans_0081 | 0.865 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00030 (London Bridge Is Falling Down) | humtrans_0010 | 0.8612 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00038 (Gathering (Ping Ju)) | humtrans_0178 | 0.893 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00046 (Descendants of the Dragon (Long De Chuan Ren)) | humtrans_0100 | 0.9478 | 0 | NEAR_DUPLICATE_REVIEW |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00013 (Little Donkey (Xiao Mao Lu)) | humtrans_0036 | 0.8379 | 0 | BELOW_THRESHOLD_TOP |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00011 (Ten Little Indians) | humtrans_0030 | 0.8342 | 0 | BELOW_THRESHOLD_TOP |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00014 (Twinkle Twinkle Little Star) | humtrans_0009 | 0.8312 | 0 | BELOW_THRESHOLD_TOP |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00013 (Little Donkey (Xiao Mao Lu)) | humtrans_0025 | 0.815 | 0 | BELOW_THRESHOLD_TOP |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00027 (Youth Dance (Qing Chun Wu Qu)) | humtrans_0140 | 0.8101 | 0 | BELOW_THRESHOLD_TOP |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00034 (Home Sweet Home) | humtrans_0077 | 0.7952 | 0 | BELOW_THRESHOLD_TOP |
| MIR-QBSH_vs_HumTrans | MIR-QBSH-00034 (Home Sweet Home) | humtrans_0053 | 0.7936 | 0 | BELOW_THRESHOLD_TOP |
