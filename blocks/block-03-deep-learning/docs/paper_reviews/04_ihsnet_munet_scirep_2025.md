# Thẩm định Bài báo #04: `IHSNet / MUNet` (*Scientific Reports*, 2025) [CẢNH BÁO ĐỎ]

## 1. Hồ sơ nguồn & Cổng kiểm chứng
- **Tên bài:** *Intracranial hemorrhage segmentation and classification framework in computer tomography images using deep learning techniques*
- **Tác giả:** S. Nafees Ahmed, P. Prakasam (Vellore Institute of Technology, India).
- **Công bố:** *Scientific Reports* (2025) 15:17151. DOI: `10.1038/s41598-025-01317-3`.
- **Tài liệu PDF cục bộ:** [41598_2025_Article_1317.pdf](../papers/41598_2025_Article_1317.pdf) (`30` trang; đã đọc toàn văn 1,503 dòng và soi trực quan ảnh các trang `6, 7, 11, 12, 15, 17, 24`).
- **Mã nguồn:** Không công khai (Data availability chỉ ghi cung cấp theo yêu cầu hợp lý).
- **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED - REJECTED AS BASELINE]`**

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **Kiến trúc (`MUNet`, Fig. 6 trang 12):**
  - Đầu vào 2D đơn lát `256x256` sau bước nén từ `650x650`, tăng cường tương phản `CLAHE` và cân bằng lớp bằng `SMOTE` (Fig. 2 trang 6).
  - Encoder 5 khối `Conv1..Conv5` dùng `Conv(3x3, stride=2) + BN + LeakyReLU` (`CBL`), tại bottleneck `C5` tách 2 nhánh:
    - Nhánh `X1`: `FC (Dense) + Softmax` phân loại **5 thể đơn nhãn** (`IVH, IPH, SAH, SDH, EDH`, không có lớp lành).
    - Nhánh `X2..X5`: Decoder kiểu Feature Pyramid (`Upsampling + Concatenate + CBL + Softmax`) dự đoán mask phân đoạn.
  - Hàm loss đa nhiệm (Eq. 4 trang 13): $L = L_{fl} + \lambda L_{ms}$ (`Focal loss` cho Cls + `1 - Dice` cho Seg).
- **Xử lý xung đột Cls-Seg:**
  - Gộp chung encoder 2D nhưng **không có bất kỳ `Consistency Loss` hay ràng buộc đầu ra nào** giữa nhánh `FC` và nhánh mask.
  - Ép giả định **đơn nhãn (`Softmax`)** cho ảnh cắt (trang 10 khẳng định mỗi ảnh chỉ có 1 thể), không tương thích với ca đa thể trên BHSD.

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **Dữ liệu:** Tập **PhysioNet CT-ICH** (`82` bệnh nhân gốc, chỉ `36` bệnh nhân có xuất huyết), **loại bỏ hoàn toàn toàn bộ lát CT lành không có máu** (trang 7).
- **Chia tập (Table 3 trang 7 & Table 4 trang 12):** tổng `344` lát ghi trong Table 4 (`273` lát train -> sau `SMOTE` tăng thành **`1,960` mẫu**; `71` lát test thuộc **`9` bệnh nhân** thực tế chỉ có tối đa `IVH=6`, `SAH=4`, `SDH=11`, `IPH=15`, `EDH=35` lát).
- **Thông số (Table 5 trang 14 & trang 16):** ảnh `256x256`, `lr = 0.0001`, `ReduceLR factor = 0.5`, `epochs = 60`, `batch_size = 32`, `Adam`, `Dice loss` (Seg) + `Focal loss` (Cls).

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **Số liệu công bố (Table 7, Table 9, Table 10, Table 11, Abstract):**
  - Segmentation (`71` lát dương tính test): `Mean Dice = 0.79`, `Mean IoU = 0.68`, `ICC = 0.87`; từng lớp (Table 7): `IVH 0.77`, `IPH 0.80`, `SAH 0.92`, `SDH 0.64`, `EDH 0.84`.
  - Ablation (Table 8 trang 24): `MUNet + FPN` (không SMOTE) rớt còn `SAH 0.52, IVH 0.45, SDH 0.49`; thêm `SMOTE` nâng vọt lên `0.92 / 0.77 / 0.64`.
  - Classification (`71` lát test): công bố `Test Accuracy = 98.71%` (`EDH/IPH/IVH = 1.00`, `SAH Prec = 0.67 / Rec = 1.00 / F1 = 0.80`, `SDH Acc = 0.81 / Prec = 1.00 / Rec = 0.82 / F1 = 0.90`), `AUC = 0.99 - 1.00`.
- **Giải phẫu thước đo:**
  - Chỉ tính trên **2D lát cắt có máu**, bỏ hoàn toàn lát lành nên **không đo được độ nhạy/đặc hiệu phát hiện `Any_ICH`** hay False Positive trên lát lành/vôi hóa.
  - Phân bố lớp bị đảo ngược so với lâm sàng và BHSD (`EDH` chiếm **50%** tập dữ liệu do PhysioNet giàu EDH, còn `SAH` Test chỉ có **4 lát của 1 người**).

---

## 5. Ưu điểm đã được chứng minh
- Rất ít giá trị thực nghiệm đáng tin cậy do các lỗi thiết kế nghiêm trọng ở Mục 7; điểm tham khảo duy nhất về mặt ý tưởng là thiết kế khung decoder kết hợp nhiều tầng đặc trưng FPN trên 1 encoder chung cho bài toán đa nhiệm.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. Tập Test quá nhỏ (`71` lát / `9` ca, lớp `SAH` chỉ `4` lát của `1` bệnh nhân `ID 70`, `IVH` chỉ `6` lát của `1` bệnh nhân `ID 80`), **phân chia đơn nhãn (`Softmax`)** không chạy được cho BHSD đa nhãn.
2. Nén ảnh xuống `256x256` dạng `1 kênh grayscale + CLAHE` mất thông tin 3 cửa sổ HU (`Brain/Subdural/Bone`) và làm mờ ổ xuất huyết siêu nhỏ `< 5 mL`.
3. Không hỗ trợ suy luận 3D theo trục Z và không xử lý lát âm tính.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước - PHÁT HIỆN 6 LỖI NGHIÊM TRỌNG)
1. **Rò rỉ dữ liệu bệnh nhân ngay trong Table 3 (trang 7):**
   - Tác giả khẳng định chia theo bệnh nhân chống leakage, nhưng **Table 3 hàng `IPH` ghi `Patient ID 51` nằm trong tập Training (`51, 58, 69, 72`)**, còn **hàng `SDH` lại dùng chính `Patient ID 51` làm toàn bộ tập Testing (`51`)**!
   - Ở **Fig. 12 (trang 19, 21)** minh họa kết quả test phân đoạn `SAH`, tác giả hiển thị **Patient ID `76`**, vốn là bệnh nhân nằm trong tập **Training** (`76, 82, 84`) chứ không phải tập Test (`70`).
2. **Mâu thuẫn số học giữa các bảng và văn bản:**
   - **Trang 6 & 26** ghi toàn tập chỉ có **`318` lát ICH**, nhưng cộng cột thực tế ở **Table 4 (trang 12)** lại ra `24 + 73 + 18 + 56 + 173 = 344` lát (`273` train + `71` test).
   - **Abstract (trang 1)** ghi Dice của `IPH = 0.64, SDH = 0.80`, nhưng **Table 7 & văn bản trang 19, 27** lại đảo ngược thành **`IPH = 0.80, SDH = 0.64`**. (Cả `Mean Dice` của `[0.77, 0.80, 0.92, 0.64, 0.84]` tính đúng là `(0.77+0.80+0.92+0.64+0.84)/5 = 0.794 -> 0.79`).
   - **Confusion Matrix (Fig. 15, trang 24):** trên `71` lát test, có `35 + 15 + 6 + 4 + 9 = 69` lát đoán đúng và `2` lát `SDH` đoán nhầm `SAH`. Độ chính xác thực tế là **`69 / 71 = 97.18%`**, không phải **`98.71%`** như ghi ở Abstract, trang 23, 27 và Table 11! Trong Table 9, hàng `SDH` ghi `Recall = 0.82` (`9/11 = 0.818`) nhưng lại ghi `Accuracy = 0.81`, còn mọi lớp khác đều ghi `Accuracy = 1.00` (không đồng bộ công thức accuracy).
3. **Biểu đồ học tập chứng minh Overfitting nặng (Fig. 7, trang 17):**
   - `Training Loss` giảm sát `~0.005`, trong khi **`Validation Loss` tăng liên tục từ ~`0.04` (epoch 20) lên ~`0.10` (epoch 60)**; `Validation Accuracy` có các cú sập sâu bất thường xuống `0.93` rồi bật lại `0.985`, đặc trưng của tập validation siêu nhỏ và overfit nặng.
4. **SMOTE trên ảnh & mask giải phẫu không hợp lệ:**
   - Nội suy tuyến tính 2 ảnh CT khác sọ nhau tạo mẫu tổng hợp không giữ đúng giải phẫu và làm biến dạng mask. Trong **Fig. 5 (trang 11)**, ảnh gắn nhãn `"SMOTE Image"` thực chất trông gần như ảnh gốc xoay/dịch nhẹ.
5. **Đối chuẩn không công bằng (Apples-to-Oranges):**
   - Trong Table 10-11, so sánh kết quả chỉ trên `71` lát dương tính (có bệnh nhân trùng Train/Test) với các nghiên cứu dùng toàn bộ lát (gồm ~2,496 lát lành) để tuyên bố vượt SOTA.
6. **Thiếu nhất quán kỹ thuật cài đặt:**
   - **Table 5 (trang 14)** ghi môi trường `MultiGPU`, **trang 16** ghi `single NVIDIA P100` và `TensorFlow`, trong khi **Algorithm 1 (trang 15)** lưu checkpoint `.pth` (định dạng PyTorch) và trang 16 nhắc `NVIDIA Apex` (PyTorch). Không có mã nguồn công khai để đối chứng.

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay]`:**
  - Dùng chính bài báo này làm **case-study phản biện chuẩn** trong báo cáo Block 3 để giải thích vì sao **không bao giờ lấy các bài có kết quả cao bất thường (`98.7%`, `AUC 1.0`) trên PhysioNet bỏ lát lành làm đối chuẩn cho BHSD**.
- **`[Loại bỏ hoàn toàn]`:**
  - Không dùng `IHSNet / MUNet` làm baseline so sánh.
  - Không áp dụng `SMOTE` nội suy ảnh cho Segmentation, không dùng `CLAHE + grayscale 1 kênh + 256x256`, không dùng `Softmax` đơn nhãn cho phân loại thể xuất huyết.
