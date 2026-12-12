# Thẩm định Bài báo #07: `NVIDIA NVAUTO` & Tổng kết `MICCAI INSTANCE 2022`

## 1. Hồ sơ nguồn & Cổng kiểm chứng
1. **Công trình A (`NVAUTO`, Hạng 1 Dice INSTANCE 2022):**
   - **Tên bài:** *Automated segmentation of intracranial hemorrhages from 3D CT: INSTANCE 2022 challenge report*
   - **Tác giả:** Md Mahfuzur Rahman Siddiquee, Dong Yang, Yufan He, Daguang Xu, Andriy Myronenko (NVIDIA).
   - **Tài liệu PDF cục bộ:** [NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf](../papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf) (`5` trang, `arXiv:2209.10648v1`).
2. **Công trình B (Báo cáo tổng kết 13 đội INSTANCE 2022):**
   - **Tên bài:** *The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge*
   - **Tác giả:** Xiangyu Li et al. (*Medical Image Analysis*, Vol. 90, 102967, 2023).
   - **Tài liệu PDF cục bộ:** [INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf](../papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf) (`14` trang, `arXiv:2301.03281v2`).
- **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED]`**

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **Kiến trúc `NVAUTO` (`SegResNet 2D`, arXiv:2209.10648 trang 2-3):**
  - Lý do chọn `2D / 2.5D` thay vì `3D`: ảnh CT INSTANCE 2022 cực kỳ dị hướng (`~0.46 x 0.46 x 5.0 mm`), độ phân giải mặt cắt ngang gấp 10 lần trục Z và nhiều ca chỉ có 2-3 lát có máu.
  - Cấu hình mạng: Encoder bất đối xứng dùng ResNet blocks với **Instance Normalization**, 5 tầng (`[2, 4, 4, 4, 4]` khối, `init_filters = 32`), Decoder 1 khối/tầng kèm **3 tầng Deep Supervision** (`loss_i` nhân trọng số $1/2^i$).
  - **3 biến thể đầu vào kết hợp (ensemble 18 model tổng cộng):**
    1. 3 lát liên tiếp trên 1 cửa sổ (`3 kênh`)
    2. 1 lát trên 3 cửa sổ CT (`3 kênh`)
    3. Kết hợp cả 2: **3 lát x 3 cửa sổ (`9 kênh`)** -> chính là cấu hình Block 3 đang dùng cho `SegResNetDS 2.5D`!
- **Kiến trúc `Team Vegetable` (`T1`, Vô địch tổng hợp 4 metric, MedIA 2023 Appendix trang 10-11):**
  - Kết hợp **`nnU-Net 2D` + `nnU-Net 3D`** (vì 2D bắt ổ nhỏ/viền mờ tốt hơn, 3D giữ ngữ cảnh trục Z tốt hơn), thay Cross-Entropy chuẩn bằng **Weighted Cross-Entropy**, và dùng chiến lược **ensemble ước lượng độ bất định (uncertainty voting)** khi các fold dự đoán trái ngược nhau.
- **Mối quan hệ `Cls <-> Seg`:** Cả 2 báo cáo chỉ xử lý bài toán **Segmentation nhị phân 1 lớp (`Whole-ICH`)**, chưa phân tách 5 thể và chưa có nhánh Classification (chính ban tổ chức INSTANCE ở Mục V-D2 trang 9 xác nhận sẽ mở rộng sang bài toán đa nhiệm Seg + Cls + Thể tích trong tương lai).

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **Dữ liệu `INSTANCE 2022` (MedIA 2023 trang 3):** `200` ca CT không cản quang từ 1 bệnh viện (ĐH Bắc Kinh Shougang), kích thước `512x512x(20..70)`, spacing `0.42 x 0.42 x 5.0 mm`. Chia `100` Train (có nhãn nhị phân vẽ bởi nhóm 10 bác sĩ dùng `Seg3D`), `30` Val (không công khai nhãn), `70` Hidden Test (chấm Docker).
- **Thông số huấn luyện `NVAUTO` (arXiv:2209.10648 trang 3-4):**
  - Crop patch `384x384`, `batch_size = 32` mỗi GPU x `8 GPU V100` (= effective batch `256`), **`1,600 epochs`**, `AdamW` (`lr = 2e-4`, `CosineAnnealing` về `0`, `weight_decay = 1e-5`), loss `Dice + CrossEntropy`.
  - Augmentation: flip mọi trục, random rotation/scaling, noise, intensity scale/shift, **patch shuffle**.
  - **Ensemble cuối:** **18 model** (3 lần chạy x 5-fold best checkpoints + vài checkpoint phụ).

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **Kết quả `NVAUTO` trên CV vs Hidden Test (arXiv:2209.10648 Table 1-2 & MedIA Table IV):**
  - **5-fold CV (100 ca Train):** `Fold 1..5 = [0.7303, 0.8513, 0.8205, 0.7619, 0.8155]`, trung bình **`0.7959`**.
  - **Hidden Test (`70` ca):**
    - **`T2 (NVAUTO)`:** **DSC = `0.7206 ± 0.2107`** (Hạng 1 Dice), `NSD = 0.5343 ± 0.1645` (MedIA Table IV), `RVD = 0.261` (arXiv Table 2; MedIA Table IV làm tròn `0.26 ± 0.25`), **`HD = inf`** -> Hạng 2 chung cuộc.
    - **`T1 (Vegetable, nnU-Net 2D+3D)`:** DSC = `0.6925 ± 0.1914`, **NSD = `0.5359 ± 0.1565`** (Hạng 1 NSD), **RVD = `0.212`** (arXiv Table 2; MedIA Table IV làm tròn `0.21 ± 0.20`, Hạng 1 RVD), **HD = `35.27 ± 28.47 mm`** (không bỏ sót ca nào!) -> **Hạng 1 chung cuộc**.
    - **`T3 (MEC-LAB, nnU-Net 3D + Contour/HD loss)`:** DSC = `0.6900`, `HD = inf`.
    - **`Baseline (SLEX-Net)`:** DSC = `0.5283 ± 0.2892`, `RVD = 0.725`, `HD = 309.06 mm`.
- **Phân tích nguyên nhân tụt điểm trên Hidden Test (MedIA 2023 Mục IV-C & V-B, trang 6-9):**
  1. **Ổ máu nhỏ (`< 15,000 mm^3 = 15 mL`):** phần lớn các ca có `DSC < 0.3` đều rơi vào nhóm thể tích `< 15 mL` (nhóm `[0, 4.21 mL]` đạt Dice rất thấp ở mọi đội).
  2. **Thể `SAH` khó nhất toàn giải:** trong phân tích theo thể (Fig. 5 & trang 9), **`SAH` đạt Dice thấp nhất (~`0.41`)** trong cả 5 thể!
  3. **Bẫy thước đo `HD`:** `8 / 13` đội (kể cả `NVAUTO`!) bị **`HD = inf`** vì bỏ sót hoàn toàn (ra mask rỗng) ở ít nhất 1 ca ổ máu siêu nhỏ, khiến ban tổ chức đề xuất **bỏ `HD` và dùng chuẩn `DSC + NSD + RVD`** (Mục V-C trang 9).

---

## 5. Ưu điểm đã được chứng minh
1. **Khẳng định hướng `2.5D` (9 kênh) và `2D + 3D` cho CT dày `5 mm`:** `NVAUTO` (`SegResNet 2.5D`) đạt Dice cao nhất giải (`0.7206`), vượt cả các đội dùng `3D` đơn thuần; còn `Vegetable` (`nnU-Net 2D+3D`) giữ được độ nhạy tuyệt đối trên ca siêu nhỏ (không bị `HD = inf`) và sai số thể tích `RVD` thấp nhất (`0.212`).
2. **Giải thích trúng 2 nút thắt của Block 3 (`< 15 mL` và `SAH`):** hiện tượng 2 ca `< 5 mL` rớt về `0.000` và `SAH = 0.3965` ở Block 3 khớp hoàn toàn với kết quả thực nghiệm trên 13 đội quốc tế tại INSTANCE 2022.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. **Con số `0.7206` không thể đạt bằng 1 model đơn `80 epochs`:** `NVAUTO` chạy **`1,600 epochs`** trên **`8 GPU V100` (batch `256`)** và phải **ensemble `18` model**; ngoài ra INSTANCE chỉ có **1 lớp nhị phân** (dễ hơn bài toán **6 lớp `0..5`** của BHSD).
2. **`NVAUTO` vẫn bị `HD = inf` trên ca ổ siêu nhỏ** (chính là điều xảy ra với `SegResNetDS` ở Block 3 khi ca `0.052 mL` rớt `Dice = 0.000`), chứng minh chỉ dựa vào `SegResNet 2D/2.5D` rất dễ hụt ca siêu nhỏ nếu không có tầng `3D`/`nnU-Net 2D+3D` hoặc hậu xử lý thích ứng.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
1. **Lệch nhỏ giữa báo cáo `NVAUTO` và tổng kết `MedIA 2023`:**
   - Trong `NVAUTO` Fig. 2 caption (trang 2) ghi *"ResNet blocks with batch normalization"*, nhưng ngay dưới trong văn bản Mục 2 (trang 2 dòng 75) lại viết *"ResNet blocks with instance normalization"* (MONAI `SegResNet` dùng `GroupNorm/InstanceNorm`, tức ảnh Fig. 2 và text không đồng bộ chi tiết norm layer).
   - Trong `MedIA 2023` Table II (trang 5), `NVAUTO (T2)` bị liệt kê là `Patch-based: %` (không) và `Postprocess: %`, trong khi báo cáo `NVAUTO` thực tế cắt **patch `384x384`** từ ảnh `512x512` (Mục 2, trang 3).
   - Trong `MedIA 2023` trang 3 dòng 145 & Fig. 1 caption dòng 203 bị lỗi đánh máy viết lặp `intraventricular hemorrhage (IPH)` thay vì `(IVH)`.
   - Chênh lệch `CV 0.7959` vs `Hidden Test 0.7206` (`-7.5%`) phản ánh độ khó và phương sai của test ẩn có các ca ổ nhỏ.
2. **Đánh đổi chi phí/lợi ích:** 18-model ensemble quá nặng so với giới hạn `< 60 giây / ca` ở Block 3.

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay]`:**
  - Chuyển đổi bộ chỉ số đánh giá `Whole-ICH` trong [EVALUATION_CONTRACT.md](../EVALUATION_CONTRACT.md) sang bộ chuẩn **`DSC + NSD + RVD + Volume MAE`** (thay vì phụ thuộc duy nhất `HD95`) theo đúng kết luận Mục V-C của INSTANCE 2022.
  - Chuẩn hóa lại kỳ vọng khi so sánh trên `Report.md`: tách rõ mốc `NVAUTO (0.7206, Binary, 18-model ensemble)` khỏi bài toán `5 thể 0..5` trên BHSD.
- **`[Thử nghiệm trên 28 ca Val / 5-fold CV]`:**
  - Thử **tổ hợp `nnU-Net 2D + 3D` (tối đa 5-fold, hoặc 2D + 3D 1-fold cặp đôi)** theo chiến lược của **Team Vegetable (`T1`)** để vừa giữ độ sắc nét ở ổ siêu nhỏ (`< 5 mL`) và `SAH` (thế mạnh của 2D) vừa giữ ngữ cảnh khối lớn (`3D`), kết hợp **Weighted Cross-Entropy** tăng trọng số cho `EDH` và `SAH`.
  - Thử **5-fold CV** cho chính `SegResNetDS 2.5D` đang có sẵn pipeline (hiện mới train 1 fold, `80 epochs`) để xem mức tăng thực tế của 5-fold ensemble trước khi quyết giữ hay thay bằng `nnU-Net v2`.
- **`[Loại bỏ]`:**
  - Không dùng `18-model ensemble` hay `1,600 epochs` trên `8x V100` (không khả thi hạ tầng và quá chậm lúc suy luận).
