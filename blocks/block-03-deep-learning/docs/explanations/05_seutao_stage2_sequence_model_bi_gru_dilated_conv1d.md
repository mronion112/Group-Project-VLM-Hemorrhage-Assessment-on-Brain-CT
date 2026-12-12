# Giải thích chi tiết: Giai đoạn 2 (`SeuTaoSequenceModel`) - `Conv1D`, `Bi-GRU 2 lớp`, `Residual` & `Deep Supervision`

> **Quay lại tài liệu gốc:** [Report Block 3 - Mục 3.2](../../Report.md#32-phân-loại-xuất-huyết-não-classification) | [Notebook 02_Block3_Classification.ipynb](../../notebooks/02_Block3_Classification.ipynb) | [Bài báo gốc SeuTao (PDF)](../papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf)

---

### 1. Gốc rễ bài toán: Tại sao xong Giai đoạn 1 rồi vẫn cần Giai đoạn 2?

Ở **Giai đoạn 1 (`ResNet-34 2.5D`)**, mạng mới chỉ nhìn từng cụm nhỏ **3 lát kề nhau** `(z-1, z, z+1)` rồi trả ra 2 thứ cho mỗi lát cắt $z$ của bệnh nhân:
1. **`feats` (512 số):** vector đặc trưng tóm tắt hình ảnh của lát $z$.
2. **`s1_probs` (6 con số xác suất):** xác suất từ `0.0` đến `1.0` xem lát $z$ có `[Any_ICH, EDH, SDH, SAH, IPH, IVH]` hay không.

**Điểm yếu nếu dừng ở Giai đoạn 1:** Một lát cắt đơn lẻ có vết nhiễu hoặc vôi hóa dễ làm Giai đoạn 1 chấm xác suất vọt lên (ví dụ `0.82`) ở đúng 1 lát, trong khi các lát ngay trên và ngay dưới đều `0.04`. Bác sĩ thật không đọc như vậy: bác sĩ **cuộn toàn bộ $Z$ lát cắt từ đáy sọ lên đỉnh đầu** để kiểm tra xem ổ máu có liên tục theo chiều dọc hay không. **Giai đoạn 2 (`SeuTaoSequenceModel`)** làm đúng công việc cuộn phim theo trục $Z$ đó.

---

### 2. Giải nghĩa từng thuật ngữ (bám đúng code `SeuTaoSequenceModel`)

#### A. `Conv1D` & `Dilated Conv1D` (giãn nở 1, 2, 4) là gì?
- **`Conv2D`** (ở Giai đoạn 1) trượt cửa sổ trên **bề mặt ảnh 2D** (cao x rộng `512 x 512`).
- **`Conv1D`** (ở Giai đoạn 2) không còn nhìn pixel nữa, mà trượt cửa sổ **1 chiều dọc theo thứ tự các lát cắt** $z = 1, 2, \dots, Z$ trong một ca bệnh:
  - `kernel_size=5`: tại lát $z$, nhìn cùng lúc `5` lát sát nhau $(z-2 \dots z+2)$ để xem xác suất có ổn định qua cụm lát kề không.
  - **`Dilated` (tích chập giãn nở, `dilation=2`, `4`):** thay vì lấy các lát sát rạt nhau, `dilation=2` nhảy cách `1` lát, `dilation=4` nhảy cách `3` lát. Nhờ đó, chỉ với bộ lọc nhỏ `kernel_size=3`, mạng vẫn bao quát được một đoạn dài **10 đến 15 lát cắt** mà không tăng nặng tham số.

#### B. `Bi-GRU 2 lớp` là gì?
- **`GRU`** (*Gated Recurrent Unit*): là mạng hồi quy (RNN) đọc chuỗi các lát cắt lần lượt từng lát một và giữ một "trí nhớ" về các lát đã đi qua (ví dụ nhớ được là 4 lát trước vừa xuất hiện máu `IPH`).
- **`Bi-` (Bidirectional / 2 chiều):** chạy 2 luồng ngược chiều nhau:
  - Luồng xuôi: đọc từ đáy sọ lên đỉnh đầu ($1 \rightarrow Z$).
  - Luồng ngược: đọc từ đỉnh đầu xuống đáy sọ ($Z \rightarrow 1$).
  - Mỗi luồng tạo vector nhớ `128` chiều -> ghép lại thành `256` chiều. Nhờ vậy tại bất kỳ lát $z$ nào, mô hình biết **cả phía dưới lẫn phía trên nó đang có gì**.
- **`2 lớp` (`num_layers=2`):** xếp **2 tầng `Bi-GRU` chồng lên nhau**. Tầng 1 đọc chuỗi đầu vào để rút ra ngữ cảnh cục bộ, rồi đưa toàn bộ chuỗi ngữ cảnh đó lên Tầng 2 đọc lại lần nữa để nắm bắt mối liên hệ dài xuyên suốt cả hộp sọ.

---

### 3. Luồng dữ liệu thực tế: "2 nhánh", "Cộng dồn phần dư" & "Giám sát sâu" hoạt động thế nào?

Bên trong hàm `forward()` của `SeuTaoSequenceModel` (`02_Block3_Classification.ipynb`, cell 10), dữ liệu một ca bệnh có $Z$ lát đi qua **2 khối nối tiếp**:

```text
[1] feats (Z, 512) ──> nén xuống 128 chiều (f_ch)
                          ├──> Conv1D 1x1 ──────┐
                          └──> Bi-GRU 2 lớp ────┴─(+)─> out0 (Z, 6)  <-- [Chấm lỗi phụ: x 0.5]
                                                          │ sigmoid
                                                          ▼
[2] Ghép 13 số/lát: [s1_probs (6) + sigmoid(out0) (6) + rel_z (1)] = seq_in (Z, 13)
       │
       ▼
    c1 = conv_first(seq_in)
    c2 = c1 + conv_res(c1)         <-- CỘNG DỒN PHẦN DƯ (Residual)
       │
       ├──> Conv1D (conv_head) ──> x_cnn ──┐
       └──> Bi-GRU 2 lớp + Linear -> x_gru ─┴─(+)─> out (Z, 6)  <-- [Chấm lỗi chính: x 1.0]
```

Giải thích 3 cụm từ trong sơ đồ trên:

1. **"Ghép `[xác suất Stage 1 (6), sigmoid(out0) (6), vị trí tương đối rel_z (1)]`" (`13` số mỗi lát):**
   - `s1_probs` (`6` số): dự đoán nháp từ ảnh 2.5D ở Giai đoạn 1.
   - `sigmoid(out0)` (`6` số): xác suất trung gian do Khối `[1]` đọc từ vector `512` chiều `feats` (hàm `sigmoid` ép giá trị thô về khoảng xác suất `[0, 1]`).
   - `rel_z` (`1` số): vị trí tương đối của lát cắt chạy đều từ `0.0` (lát đáy sọ) đến `1.0` (lát đỉnh sọ), giúp mạng biết lát đang xét nằm ở đáy hay đỉnh đầu (ví dụ máu dưới nhện vùng nền hay tụ máu vùng đỉnh).

2. **"Cộng dồn phần dư (`Residual`)" ở `c2 = c1 + conv_res(c1)` và `out = x_cnn + x_gru`:**
   - Thay vì bắt khối `conv_res` phải học lại toàn bộ tín hiệu từ con số 0, ta lấy thẳng đầu vào **`c1` cộng trực tiếp với đầu ra `conv_res(c1)`**. Khối `conv_res` chỉ cần học **phần sai số cần sửa thêm** (phần dư), giúp gradient truyền ngược dễ dàng và không làm hỏng thông tin ban đầu.
   - Tương tự ở cuối: nhánh **`x_cnn`** (soi cụm lát kề bằng `Dilated Conv1D`) và nhánh **`x_gru`** (soi toàn chuỗi bằng `Bi-GRU 2 lớp`) chạy **song song** trên cùng `c2` rồi **cộng lại** ra kết quả cuối `out`.

3. **"Giám sát sâu (`Deep Supervision`)" là gì?**
   - Thông thường, một mạng chỉ chấm điểm lỗi ở đầu ra cuối `out`.
   - Trong `SeuTaoSequenceModel`, hàm mất mát chấm lỗi **đồng thời ở cả đầu ra cuối `out` và đầu ra trung gian `out0`**:

$$\mathcal{L}_{\text{Stage2}} = \mathcal{L}_{\text{RSNA-BCE}}(\text{out},\; y) + 0.5 \cdot \mathcal{L}_{\text{RSNA-BCE}}(\text{out0},\; y)$$

   - Làm vậy để ép khối `[1]` (`out0`) **phải tự dự đoán đúng ngay từ giữa đường**, không được ỷ lại hoàn toàn vào khối `[2]`, giúp mô hình hội tụ chắc chắn hơn trên `134` ca Train.

4. **Pha trộn cuối cùng (`blend`):**
   - Sau khi Giai đoạn 2 ra xác suất `s2_probs = sigmoid(out)`, hệ thống thử 3 phương án trên `28` ca Validation: chỉ `stage1`, chỉ `stage2`, và `blend = 0.5 * s1_probs + 0.5 * s2_probs`. Kết quả Validation chọn **`blend`** (lấy trung bình giữa Giai đoạn 1 và Giai đoạn 2) làm phương án tốt nhất.
