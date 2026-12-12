# Thẩm định Bài báo #08: `SeuTao` (RSNA 2019 #1) & `Shang et al.` (Baidu, 2022)

## 1. Hồ sơ nguồn & Cổng kiểm chứng
1. **Công trình A (`SeuTao`, Quán quân RSNA 2019):**
   - **Tên bài:** *A deep learning algorithm for automatic detection and classification of acute intracranial hemorrhages in head CT scans*
   - **Tác giả:** Xiyue Wang, Tao Shen, Sen Yang et al. (*NeuroImage: Clinical*, Vol. 32, 102785, 2021; `PMC8377493`).
   - **Tài liệu PDF cục bộ:** [RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf](../papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf) (`9` trang).
2. **Công trình B (`Shang et al.`, Baidu, 2022):**
   - **Tên bài:** *An Effective Transformer-based Solution for RSNA Intracranial Hemorrhage Detection Competition* (`arXiv:2205.07556v3`, 06/2022).
   - **Tài liệu PDF cục bộ:** [Shang_Baidu_RSNA_Transformer_arXiv2205.07556.pdf](../papers/Shang_Baidu_RSNA_Transformer_arXiv2205.07556.pdf) (`8` trang).
- **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED]`**

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **`SeuTao` (`2D-CNN + 2 tầng Sequence Bi-GRU` tách giai đoạn):**
  - **Tiền xử lý 3 cửa sổ CT (`RGB 8-bit`):** Brain `(WL 40, WW 80)`, Subdural `(WL 80, WW 200)`, Bone `(WL 600, WW 2800)` (trang 4).
  - **Stage 1 (tách rời):** 3 backbone CNN (`SE-ResNeXt101`, `DenseNet169`, `DenseNet121`) train 5-fold (`= 15` model 2D) dự đoán xác suất 6 nhãn (`ICH + 5 thể`, multi-label BCE trọng số `2:1:1:1:1:1`) và xuất vector đặc trưng.
  - **Stage 2 (`Seq_model 1`, Bi-GRU):** đọc chuỗi đặc trưng toàn bộ lát cắt 3D.
  - **Stage 3 (`Seq_model 2`, Stacked Bi-GRU + slice thickness):** hòa trộn xác suất Stage 1 + Seq 1 kèm độ dày lát cắt. (Lưu ý: đây là mô hình nền tảng trực tiếp của **Phần 1 Block 3** hiện tại.)
- **`Shang et al.` (End-to-end `Swin-B + 2-layer Sequence Transformer` + `FixMatch`):**
  - **Tiền xử lý:** cũng 3 cửa sổ `(40/80, 80/200, 40/380)`, **loại viền đen ngoài sọ bằng morphological opening**, resize xuống `224x224`, ghép cả chuỗi lát thành batch đầu vào.
  - **Kiến trúc đầu-cuối (Fig. 1 trang 3):**
    - `Swin-B` (đổi sang **Post-Norm** giống Swin-v2 để ổn định) trích đặc trưng từng lát -> gắn nhánh phụ `Classification Head 1` (`L1`, kiểu Deep Supervision của InceptionNet) để hội tụ nhanh hơn.
    - `2-layer Sequence Transformer` (2 heads/layer, có positional embedding) học quan hệ giữa các lát -> `Classification Head 2` (`L2`), **cho phép gradient truyền ngược (backprop) từ chuỗi lát thẳng về tới backbone 2D** (khắc phục lỗi đứt đoạn gradient ở giải pháp 2-stage của `SeuTao`).
  - **Mối quan hệ `Cls <-> Seg`:** cả hai bài đều **chỉ làm bài toán Classification** (không sinh voxel mask; `SeuTao` dùng Grad-CAM chỉ để minh họa định vị thô).
  - **Chi tiết đặc biệt về `Logical Any_ICH` (`Shang` trang 7):** Tác giả đã thử tính `P_any = max(P_EDH, P_IPH, P_IVH, P_SAH, P_SDH)` trên 5 đầu ra thay vì 6 đầu ra, và báo cáo gần như không có khác biệt lớn so với đầu ra 6 logits trực tiếp trên tập RSNA khổng lồ (nhưng trên tập nhỏ BHSD của Block 3 thì hiện tượng lệch nội bộ lại có xảy ra ở các ca ranh giới như `ID_db89259c`).

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **Dữ liệu `RSNA 2019` (Wang Table 2 & Shang Table 2):**
  - Train (`Batch-1`): `19,530` ca (`674,258` lát, riêng `EDH` chỉ có **`313` ca / `2,761` lát = `1.6%` số ca**) -> Shang tách `19,569` train / `2,175` val (`304` lát `EDH` trong val).
  - `Batch-1 Test`: `2,214` ca (`78,545` lát); `Batch-2 Private Test`: `3,528` ca (`121,232` lát, chỉ chấm điểm ẩn).
  - **Ngoại kiểm của `SeuTao`:** `CQ500` (`491` ca) và `PhysioNet-ICH` (`75` ca / `2,814` lát).
- **Thông số huấn luyện:**
  - `SeuTao`: Stage 1 `Adam`, `lr=5e-4`, CosineAnnealing, `bs=32`, `wd=2e-5`; Stage 2/3 `10-fold`, `bs=128 scans`, `lr=4e-4` giảm `0.1x` ở epoch `20, 30` (40 epochs), random sequence subsample `24` lát. Chạy trên `4x P40 24GB`, inference ~`90 ms/slice`.
  - `Shang`: `PaddlePaddle 2.2.0`, `NVIDIA P40`, `SGD`, `lr=0.001` (300 warmup + cosine decay), `80,000` iterations, weight loss `2, 1, 1, 1, 1, 1` (+ dynamic/static class weights).

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **`SeuTao` (RSNA Batch-1 `n=78,545` lát & External, Table 3 & 4):**
  - Ablation trên RSNA Batch-1 (Table 3): `2D-CNN (0.064 log-loss / 0.961 AUC)` -> `+ Seq 1 (0.060 / 0.967)` -> `+ Seq 2 (0.058 / 0.975)` -> `3-backbone ensemble (0.054 / 0.988, Spec 0.944, Sens 0.950)`.
  - Private Test (`Batch-2`): **`log-loss = 0.04383`** (Hạng 1 / 1,345 đội).
  - Từng thể trên Batch-1: `ICH 0.988`, `EDH 0.984`, `IPH 0.992`, `IVH 0.996`, `SAH 0.985`, `SDH 0.983`.
  - Ngoại kiểm (mức lát cắt, Table 4): **`PhysioNet-ICH` `0.964`** (`EDH 0.953`, `SDH 0.987`, `SAH 0.962`); **`CQ500` `0.949`** (`EDH 0.980`, `SDH 0.945`, `SAH 0.906`; nếu tính theo max mức ca trên CQ500 đạt `0.985`).
- **`Shang et al.` (RSNA Private LB Table 1 & Table 3):**
  - Baseline `Swin-B` đơn lẻ không có chuỗi: `0.09495` -> `+ Inter-slice Seq Transformer`: nhảy vọt xuống **`0.06582`** (`-0.02913`, bước nhảy lớn nhất!) -> `+ Remove Black Edges (0.06490)` -> `+ Deep Supervision (0.06117)` -> `+ Post-Norm (0.05808)` -> `+ Dynamic Weight (0.05409)` -> `+ Static Weight (0.05117)` -> **`+ FixMatch SSL (0.04368)`** (1 model đơn `86M params / 15G FLOPs` so với `330M / 180G` của top-1), ensemble 3 model đạt **`0.04345`** (Table 1 ghi `0.04355`, Abstract/Text ghi `0.04345`).

---

## 5. Ưu điểm đã được chứng minh
1. **Lợi ích to lớn của tầng Sequence liên lát trên 2D:** cả 2 bài đều chứng minh mô hình chuỗi trục Z hạ mạnh log-loss và nâng AUC (`SeuTao`: `0.961 -> 0.975`; `Shang`: `0.09495 -> 0.06582`).
2. **Kiến trúc End-to-end `Intra-slice + Sequence Transformer` của `Shang` gọn nhẹ hơn nhiều** so với tách 2 giai đoạn `CNN + Bi-GRU` và ensemble 15-20 model, đồng thời bỏ được bước lưu feature ra ổ cứng rồi mới train Stage 2.
3. **Pretraining trên `RSNA` tạo khả năng tổng quát hóa rất mạnh cho `EDH` (`0.953` trên PhysioNet, `0.980` trên CQ500)**, giải quyết đúng điểm yếu chí tử `EDH Case AUROC = 0.3269` của Phần 1 Block 3 khi train từ đầu chỉ với 16 ca BHSD.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. **Không tạo mask 3D cho Block 4 (`Volume mL`):** chỉ giải bài toán Classification.
2. **Chiến lược `FixMatch` và nén ảnh `224x224` của `Shang` khó áp dụng nguyên xi:** `224x224` làm mất ổ máu nhỏ; còn `FixMatch` của `Shang` lấy ảnh test làm tập không nhãn (không phù hợp quy trình đánh giá chuẩn).
3. Nếu vẫn giữ kiến trúc `SeuTao` hoặc `Shang` làm Phần 1 tách rời với Phần 2 Segmentation, **xung đột `Cls <-> Seg` vẫn tồn tại**.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
1. **Trong `SeuTao` (`PMC8377493`):**
   - **Lỗi khoảng tin cậy 95% CI ở Table 3 (trang 5) và văn bản:**
     - `2D-CNN Sensitivity = 0.889 (0.8775-0.8775)` (cận dưới và cận trên giống hệt nhau).
     - `2D-CNN + Seq 1 + Seq 2 Sensitivity = 0.919 (0.9301-0.9308)` (**giá trị trung bình `0.919` nằm lọt ngoài khoảng tin cậy `[0.9301, 0.9308]`!** Có khả năng bị lỗi copy từ cột Specificity `[0.9140-0.9301]`).
     - Trang 5 dòng 314: `SDH specificity 0.932 (95% CI 0.9266-0.9266)` (lặp cận CI).
   - **Khác biệt đếm số model:** bản thân bài báo dùng 3 backbone x 5-fold = 15 CNN + `10-fold` cho 2 tầng sequence; `Shang` Table 1 ghi top-1 là `15 + 5 = 20` model (trước đây báo cáo cũ Block 3 từng nhớ nhầm sang `31` model, vốn là số của đội hạng 5 trong Table 1 của Shang!).
   - **Link code không đồng bộ:** trang 8 ghi `github.com/Scu-sen/1st-RSNA-Intracranial-Hemorrhage-Detection` còn `docs/papers/README.md` ghi `github.com/SeuTao/RSNA2019_Intracranial-Hemorrhage-Detection`.
2. **Trong `Shang et al.` (`arXiv:2205.07556v3`) - PHÁT HIỆN LỖI PHƯƠNG PHÁP NGHIÊM TRỌNG:**
   - **Rò rỉ dạng Transductive trên tập Test (`Mục 2.2` dòng 199 & Fig. 2):** tác giả lấy thẳng **ảnh tập Test (`RSNA test set`)** đưa vào vòng lặp `FixMatch` để gán pseudo-label và fine-tune model!
   - **Tune trực tiếp trên Private Leaderboard (`Mục 3.1` dòng 317-329 & `Table 3` dòng 343):** cột `log loss` trong Table 3 là điểm trên **Private LB**, và công thức trọng số ensemble Eq. (3) dùng chính thứ hạng (`rank 1, rank 2, rank 33`) trên **Private LB** để tính trọng số! Đây là vi phạm quy tắc không được tối ưu siêu tham số/trọng số theo tập Test.
   - **Mâu thuẫn nội bộ con số ensemble & link code:** Abstract và Section 1 ghi ensemble 3 model đạt `0.04345`, nhưng Table 1 lại in `0.04355`; dòng 27 viết `"The code is available at link"` (thiếu hẳn đường dẫn URL thật!).

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay]`:**
  - **Giữ nguyên tiền xử lý 3 cửa sổ CT ở `512x512`**, nhưng loại bỏ bước nén `224x224` của `Shang` để bảo toàn ổ siêu nhỏ `< 5 mL`.
  - **Áp dụng ràng buộc logic `P_any >= max(P_subtypes)`** (hoặc `Consistency loss` / `Noisy-OR`) nếu vẫn dùng nhánh Classification 6 nhãn để xóa triệt để `internal_mismatch`.
- **`[Thử nghiệm trên 28 ca Val / 5-fold CV]`:**
  - Nếu Phần 2 (`nnU-Net v2` / `SegResNetDS` Hướng A) chưa giữ được độ nhạy Classification ngang Phần 1, thử **Pretrain Phần 1 trên dữ liệu phân loại có nhãn (`RSNA` tập con giàu `EDH` hoặc `MBH_Train_2025_case-label` `577` bệnh + `1,403` lành)** bằng thiết kế **End-to-end `ConvNeXt/ResNet + 2-layer Sequence Transformer`** (chỉnh sửa bỏ bước tune trên test và bỏ FixMatch trên tập test của `Shang`).
- **`[Loại bỏ]`:**
  - Tuyệt đối **không dùng ảnh tập Test (`test.csv`)** để chạy `FixMatch` / tạo pseudo-label hay tính trọng số ensemble như `Shang et al.`.
  - Không dùng ensemble 20-31 model cho pipeline vận hành thực tế.
