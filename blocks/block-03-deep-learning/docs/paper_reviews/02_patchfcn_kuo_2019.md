# Thẩm định Bài báo #02: `PatchFCN` (Kuo, Yuh et al., *arXiv:1806.03265v2* / *PNAS* 2019)

## 1. Hồ sơ nguồn & Cổng kiểm chứng
- **Tên bài:** *PatchFCN for Intracranial Hemorrhage Detection* (`arXiv:1806.03265v2`, 2019), bản tạp chí mở rộng là *Expert-level detection of acute intracranial hemorrhage on head computed tomography using deep learning* (*PNAS* 116(45):22737-22745, 2019).
- **Tác giả:** Weicheng Kuo, Christian Häne, Esther Yuh, Pratik Mukherjee, Jitendra Malik (UC Berkeley & UCSF).
- **Tài liệu PDF cục bộ:** [PatchFCN_Kuo_PNAS2019_arXiv1806.03265.pdf](../papers/PatchFCN_Kuo_PNAS2019_arXiv1806.03265.pdf) (`9` trang).
- **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED]`** cho bản `arXiv:1806.03265v2` (đã đọc toàn văn 409 dòng). Riêng bản *PNAS* 2019 mở rộng (`4,396` ca train, `AUC 0.991 ± 0.006`) chỉ được xác thực ở mức tóm tắt trên trang *PNAS*.

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **Mô hình thuộc Hướng A (1 mô hình Segmentation suy ra trực tiếp Classification):**
  - **Backbone:** `Dilated Residual Network (DRN-38)` (không pretrained ImageNet vì tác giả ghi chú ImageNet pretraining không giúp tăng điểm, trang 4).
  - **Đầu vào:** Ảnh gốc `512x512`, **1 cửa sổ HU duy nhất `[-40, 90]`** quy đổi về `[0, 255]`, ghép **3 lát liên tiếp (`z-1, z, z+1`) thành 3 kênh** (2.5D) nhưng chỉ cắt **patch `240x240`** tập trung vào vùng foreground khi train và chạy **cửa sổ trượt (sliding window, `beta = 3`)** lúc suy luận để tránh lệch phân bố giữa patch lúc train và toàn ảnh lúc test (trang 3-4).
  - **Cơ chế suy ra Classification từ Segmentation (trang 3-4):**
    - Mô hình **không có nhánh phân loại tách rời** (trong bài báo `arXiv` này). Xác suất từng pixel được trung bình qua các cửa sổ trượt chồng lấp.
    - Điểm mức lát cắt (frame score) lấy trung bình điểm pixel trong lát; điểm mức ca (stack score) tính bằng **$L_p$-norm (`p = 256`)** trên điểm khung hình, sau đó lấy **max** qua các lát trong ca CT.
- **Xử lý xung đột Cls-Seg:**
  - **Triệt tiêu 100% xung đột ở bài toán nhị phân (`Any_ICH`)** vì nhãn phân loại là hàm tổng hợp toán học trực tiếp từ bản đồ xác suất Segmentation.
  - **Chưa giải bài toán 5 thể (`EDH/IPH/IVH/SAH/SDH`):** đầu ra của `PatchFCN` chỉ có **1 lớp foreground nhị phân** (gộp chung tất cả xuất huyết).

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **Dữ liệu (`arXiv:1806.03265v2`, trang 3-5):**
  - **Tập phát triển hồi cứu:** `591` ca CT sọ não từ 4 máy CT 64 dãy (GE, Siemens) tại hệ thống bệnh viện UCSF (đã bỏ sọ/mặt bằng thuật toán ẩn danh), chia ngẫu nhiên `443` trainval / `148` test.
  - **Tập ngoại kiểm tiến cứu (Prospective):** `200` ca thu thập sau khi đóng băng model (`12.5%` dương tính, sát tỷ lệ cấp cứu thực tế).
  - *(Ghi chú tách bạch: bản PNAS 10/2019 mở rộng dữ liệu train lên `4,396` ca, không phải `591` ca như bản arXiv v2.)*
- **Thông số huấn luyện (trang 4 & Table 1-4):**
  - **Patch size `C = 240`**, `batch size = 16`, `epochs = 400` (giữ tổng số pixel/batch và tổng bước gradient cố định khi so các cỡ patch).
  - **Optimizer:** `SGD with momentum`, `lr = 0.005` (giảm `0.1x` tại mốc `40%` và `80%` số iterations).
  - **Loss:** Weighted Binary Cross-Entropy với trọng số lớp dương $\alpha = 3$.
  - **Test-time sliding window:** hệ số chồng lấp `beta = 3`, $N = \lceil \beta H / C \rceil^2 \approx 49$ patch mỗi lát.

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **Phân loại mức ca (`Any_ICH` nhị phân, trang 4-5, Fig. 3):**
  - Retrospective test (`148` ca, 1 model đơn): **`Exam AUC = 0.976`** (tại `TPR = 0.90`, `FPR = 0.03`, kém nhẹ chuyên gia X-quang thần kinh 15 năm kinh nghiệm: `TPR = 0.94, FPR = 0.01`); **4-fold CV `AUC = 0.971 ± 0.006`**.
  - Prospective test (`200` ca, ensemble 3 model): **`Exam AUC = 0.966`** (điểm cắt tốt nhất `TPR = 0.92, FPR = 0.06`).
  - *(Bản PNAS 2019 trên `4,396` ca train: `Exam AUC = 0.991 ± 0.006`.)*
- **Phân đoạn mức pixel (`Any_ICH` nhị phân, trang 5-7, Table 1-4):**
  - Retrospective test (`148` ca): **`Dice = 0.766`**, `Jaccard (IoU) = 0.620`, `Pixel AP = 0.785`, `Frame AP = 0.899`.
  - **4-fold CV `Dice = 0.722 ± 0.027`** (lưu ý `4-fold CV` thấp hơn `4.4%` so với bản test `0.766`).
- **Ablation chính (Table 1-4):**
  - Cắt patch `240x240` thắng toàn ảnh `480x480` (`Dice 76.6 vs 74.2`, `Pixel AP 78.5 vs 75.9`) nhờ cân bằng giữa đa dạng batch (`N = 16` ảnh khác nhau trong 1 batch, vì BatchNorm sụp đổ từ `74.7 -> 57.5` khi `N = 2` ở Table 2) và giới hạn ngữ cảnh chống overfitting trên tập nhỏ (Table 3).
  - **Sliding window inference** lúc test luôn thắng full-image FCN (Table 4: tăng `+6.1` Dice ở `C=80` và `+0.7` Dice, `+2.1` Pixel AP ở `C=240`).

---

## 5. Ưu điểm đã được chứng minh
1. **Chứng minh thực nghiệm rõ ràng triết lý "1 mô hình Seg suy ra Cls" cho bài toán `Any_ICH`:** đạt ngang ngửa chuyên gia y khoa mà không cần tách 2 mạng riêng.
2. **Giải thích thuyết phục lý do Patch-based Training (`240x240` hoặc `256x256`) + Sliding Window thắng toàn ảnh trên dữ liệu CT nhỏ:** vừa giữ kích thước batch lớn giúp `BatchNorm` ổn định, vừa ép mạng học hình thái cục bộ của ổ máu thay vì học tủ cấu trúc não tổng thể (Fig. 4 trực quan hóa gradient).
3. **Khắc phục lệch phân bố train/test:** dùng sliding window lúc test khớp với cỡ patch lúc train (`Table 4`), nhất quán với cách làm của `nnU-Net`.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. **Không giải quyết phân loại và phân đoạn 5 thể (`EDH/IPH/IVH/SAH/SDH`):** tổng hợp xác suất pixel bằng $L_p$-norm (`p=256`) rất tự nhiên cho nhị phân (`Any_ICH`), nhưng nếu áp cho 5 thể sẽ cực kỳ nhạy với nhiễu 1-2 voxel nhầm màu giữa `EDH` và `SDH`.
2. **Số lượng ca train lớn hơn BHSD rất nhiều (`443-591` ca và bản PNAS `4,396` ca, có sẵn ca lành), và đã skull-strip/bỏ xương mặt** (`skull, scalp, face removed`, trang 3) nên không trực tiếp đối mặt với nhiễu hộp sọ và động mạch như CT nguyên bản của BHSD.
3. **Chậm khi suy luận nếu không tối ưu:** `beta = 3` tạo ~49 lượt forward mỗi lát (`~1,500` lượt/ca 30 lát).
4. **Dùng 1 cửa sổ `[-40, 90]` HU** bỏ sót thông tin xương ở `Bone window` giúp phân biệt `EDH` với `SDH`.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
1. **Chạy Ablation trực tiếp trên tập Test (`148` ca):** Ở Mục 3.4 (trang 6, dòng 276), tác giả viết thẳng *"We perform these analyses on the test split because it is larger and yields more stable performance"*. Các con số trong Table 2, Table 3 và việc chọn/giải thích `C=240` từ thực nghiệm trên tập `test` vi phạm nguyên tắc khóa sạch tập Test.
2. **Chênh lệch giữa 4-fold CV và Test:** Trên 148 ca Test cố định báo `Dice = 0.766` (cũng chính là con số xuất hiện trong Table 1-3 và Abstract), trong khi 4-fold CV trên toàn bộ tập chỉ đạt **`0.722 ± 0.027`** (chênh `-4.4%`). Không có sự thiếu nhất quán về cộng bảng, nhưng chọn mốc `0.766` làm số tiêu biểu hơi lạc quan hơn mức CV thực tế.
3. **Chưa có công thức rõ ràng việc loại xương sọ:** ghi chú đã xóa hộp sọ/da đầu/mặt để ẩn danh nhưng không cung cấp mã nguồn chuẩn hóa hay xử lý ảnh kèm theo.
4. **Dễ bị trích nhầm giữa `arXiv:1806.03265v2` (`591` ca, `0.976`) và `PNAS 2019` (`4,396` ca, `0.991 ± 0.006`):** cần tách rạch ròi 2 mốc dữ liệu khi đối chiếu.

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay]`:**
  - Quy tắc **luôn đánh giá cơ chế Hướng A (`Seg -> Cls`) bằng thực nghiệm trên tập Validation/CV** như một trong các ứng viên chính ở Bước 3: thử trích xác suất cấp lát và cấp ca (`top-k` hoặc $L_p$-norm có lọc nhiễu) trực tiếp từ mô hình Segmentation mạnh nhất (`nnU-Net v2` / `SegResNetDS`) và đo xem có giữ được `Any_ICH Sensitivity = 100%` và `4-Sub Case AUROC >= 0.87` hay không.
  - Bài học về **Patch-based training + Sliding-window inference cùng kích cỡ patch** và giữ **Batch Diversity** (số volume/ảnh khác nhau trong mỗi batch đủ lớn khi dùng BatchNorm; hoặc ưu tiên InstanceNorm như `nnU-Net` khi batch nhỏ).
- **`[Thử nghiệm trên 28 ca Val / 5-fold CV]`:**
  - Thử thay hàm tổng hợp mức lát/ca cho `Seg -> Cls` đa lớp (`EDH..SDH`) bằng `percentile` / `L_p` có điều chỉnh trọng số theo vùng liên thông (tránh nhạy với 1 pixel nhiễu như $L_{256}$).
- **`[Loại bỏ]`:**
  - Không dùng `DRN-38` hay cắt bỏ cửa sổ `Subdural/Bone`; giữ nguyên 3 cửa sổ CT và cơ chế không xóa xương sọ của BHSD.
