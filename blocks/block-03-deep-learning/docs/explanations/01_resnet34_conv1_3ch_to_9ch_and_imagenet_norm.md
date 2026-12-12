# Giải thích chi tiết: Mở rộng `ResNet-34 conv1` từ 3 kênh lên 9 kênh & Chuẩn hóa ImageNet

> **Quay lại tài liệu gốc:** [Report Block 3 - Mục 3.2](../../Report.md#32-phân-loại-xuất-huyết-não-classification) | [README.md](../../tools/README.md)

---

### 1. "3 kênh" là gì và "9 kênh" là gì?

Trong máy tính, một bức ảnh không phải 1 bảng số duy nhất, mà là một **khối nhiều ma trận 2D xếp chồng lên nhau** gọi là tensor kích thước $(C, H, W)$:
- $H, W$: chiều cao và chiều rộng ảnh (ở Block 3 là `512 x 512` điểm ảnh).
- $C$ (**Channel / Kênh**): số lượng ma trận 2D được xếp chồng tại cùng một vị trí ảnh.

1. **Ảnh 3 kênh (chuẩn gốc của ImageNet và `ResNet-34`):**
   - Một bức ảnh màu thông thường gồm 3 ma trận xếp chồng: **Đỏ (R), Xanh lá (G), Xanh dương (B)** -> tensor $(3, 512, 512)$.
   - Với **1 lát cắt CT** ở Block 3, sau khi áp [3 cửa sổ CT](02_ct_multi_windowing_hu_and_seutao.md) (`Brain`, `Subdural`, `Bone`), 1 lát cắt cũng có đúng 3 ma trận -> $(3, 512, 512)$.
2. **Ảnh 9 kênh (đầu vào 2.5D của Block 3):**
   - Để mạng 2D nhìn được ngữ cảnh chiều sâu theo trục $Z$, tại lát cắt thứ $z$, ta ghép **3 lát CT liên tiếp** $(z-1,\; z,\; z+1)$, mỗi lát có 3 cửa sổ CT:
     - Kênh `0, 1, 2`: 3 cửa sổ của lát dưới $z-1$
     - Kênh `3, 4, 5`: 3 cửa sổ của lát giữa $z$
     - Kênh `6, 7, 8`: 3 cửa sổ của lát trên $z+1$
   - Tổng cộng có $3 \times 3 = 9$ ma trận xếp chồng -> tensor đầu vào $(9, 512, 512)$.

---

### 2. Vấn đề đặt ra ở lớp đầu tiên (`conv1`) của `ResNet-34`

Mạng `ResNet-34` được huấn luyện sẵn (**pretrained**) trên bộ ảnh màu ImageNet (`1.28 triệu` ảnh 3 kênh). Lớp tích chập đầu tiên `conv1` của nó gồm **64 bộ lọc (filters)** kích thước không gian $7 \times 7$, mỗi bộ lọc có đúng **3 lớp trọng số** ứng với 3 kênh đầu vào:

$$W_{\text{orig}} \in \mathbb{R}^{64 \times 3 \times 7 \times 7}$$

- **Mâu thuẫn kích thước:** `conv1` gốc chỉ nhận tensor **3 kênh**, nên đưa thẳng tensor **9 kênh** của ta vào sẽ báo lỗi ngay lập tức.
- **Lựa chọn sai (khởi tạo ngẫu nhiên):** Nếu xóa `conv1` và tạo lớp mới $W_{\text{new}} \in \mathbb{R}^{64 \times 9 \times 7 \times 7}$ bằng số ngẫu nhiên, ta vứt bỏ toàn bộ bộ lọc dò biên/góc/độ tương phản mà `ResNet-34` đã học từ 1.28 triệu ảnh ImageNet, khiến mạng khó học trên tập CT nhỏ (`134` ca Train).
- **Giải pháp (lặp và chia đều cho 3):** Giữ nguyên bộ trọng số ImageNet $W_{\text{orig}}$, nhân bản ra cho đủ 3 lát (9 kênh) rồi **chia cho 3**:

$$W_{\text{new}}[:, 0:3, :, :] = \frac{1}{3}W_{\text{orig}}, \quad W_{\text{new}}[:, 3:6, :, :] = \frac{1}{3}W_{\text{orig}}, \quad W_{\text{new}}[:, 6:9, :, :] = \frac{1}{3}W_{\text{orig}}$$

---

### 3. Bản chất phép tính của tích chập nhiều kênh & Ví dụ tính tay chứng minh tại sao phải chia 3

Tại một vị trí pixel $(i, j)$, bộ lọc thứ $k$ của lớp tích chập 2D tính đầu ra bằng cách **nhân từng kênh đầu vào $x_c$ với đúng lát trọng số $W_{k,c}$ tương ứng, rồi CỘNG DỒN tất cả $C_{\text{in}}$ kênh lại thành 1 con số duy nhất**:

$$y_k(i,j) = \sum_{c=0}^{C_{\text{in}}-1} \sum_{u=-3}^{3} \sum_{v=-3}^{3} W_{k,c}(u,v)\cdot x_c(i+u, j+v)$$

#### Ví dụ số tính tay (rút gọn bộ lọc về $1 \times 1$ để thấy rõ bản chất phép cộng theo kênh)
Giả sử tại một điểm ảnh não ít thay đổi giữa 3 lát liên tiếp $z-1,\; z,\; z+1$, giá trị 3 cửa sổ `(Brain, Subdural, Bone)` đều bằng nhau:

$$x^{(z-1)} = x^{(z)} = x^{(z+1)} = [0.6,\; 0.4,\; 0.2]$$

và 1 bộ lọc gốc từ ImageNet có 3 trọng số:

$$W_{\text{orig}} = [1.0,\; 2.0,\; 0.5]$$

1. **Khi chạy trên `ResNet-34` gốc (3 kênh):**

$$y_{\text{orig}} = 1.0 \times 0.6 + 2.0 \times 0.4 + 0.5 \times 0.2 = 0.6 + 0.8 + 0.1 = 1.5$$

   *(Toàn bộ 33 lớp phía sau của `ResNet-34` như `BatchNorm1`, `ReLU`, các block `ResNet` đang được cân chỉnh để nhận tín hiệu đầu ra có độ lớn quanh mức `1.5`.)*

2. **Nếu chỉ lặp $W_{\text{orig}}$ 3 lần thành 9 kênh mà KHÔNG chia 3:**

$$W_{\text{sai}} = [1.0, 2.0, 0.5,\; 1.0, 2.0, 0.5,\; 1.0, 2.0, 0.5]$$

$$y_{\text{sai}} = 1.5 + 1.5 + 1.5 = 4.5 \quad (\text{bị phóng đại gấp 3 lần})$$

   Tín hiệu vọt từ `1.5` lên `4.5` sẽ làm sai lệch hoàn toàn phân phối đi vào các lớp tiền huấn luyện phía sau.

3. **Khi lặp $W_{\text{orig}}$ 3 lần VÀ CHIA ĐỀU CHO 3:**

$$W_{\text{new}} = \frac{1}{3}[1.0, 2.0, 0.5,\; 1.0, 2.0, 0.5,\; 1.0, 2.0, 0.5]$$

$$y_{\text{new}} = \frac{1}{3}(1.5) + \frac{1}{3}(1.5) + \frac{1}{3}(1.5) = 0.5 + 0.5 + 0.5 = 1.5 = y_{\text{orig}}$$

**Ý nghĩa thực tế:**
- Ở thời điểm bắt đầu train (epoch `0`), lớp `conv1` 9 kênh cho ra **đúng thang đo giá trị giống hệt `ResNet-34` gốc**, nên toàn bộ tri thức tiền huấn luyện ở 33 lớp sau được bảo toàn nguyên vẹn.
- Sang epoch `1, 2, ..., 15`, thuật toán lan truyền ngược sẽ **cập nhật riêng rẽ** 3 nhóm trọng số `0..2`, `3..5`, `6..8` để mạng tự học sự khác biệt giữa lát trên, lát giữa và lát dưới (ví dụ: máu thật kéo dài qua cả 3 lát, còn nhiễu cục bộ chỉ xuất hiện ở 1 lát).

---

### 4. "Chuẩn hóa đúng theo trung bình và độ lệch chuẩn của ImageNet" là tính thế nào?

Khi `ResNet-34` được huấn luyện trên ImageNet, mọi ảnh đầu vào (đã đưa về dải $[0, 1]$) đều được chuyển tâm về gần `0` bằng công thức Z-score theo 3 cặp hằng số cố định của ImageNet:

$$\mu = [0.485,\; 0.456,\; 0.406], \qquad \sigma = [0.229,\; 0.224,\; 0.225]$$

$$x'_c = \frac{x_c - \mu_c}{\sigma_c}$$

- Vì ảnh 2.5D của ta có 9 kênh (3 lát x 3 cửa sổ), ta lặp lại đúng bộ $(\mu, \sigma)$ đó 3 lần cho đủ 9 kênh.
- **Ví dụ số:** ở kênh `0` (`Brain Window` của lát $z-1$), nếu 1 pixel có giá trị $x_0 = 0.60 \in [0, 1]$:

$$x'_0 = \frac{0.60 - 0.485}{0.229} = \frac{0.115}{0.229} \approx +0.502$$

- **Tại sao phải làm bước này?** Bộ trọng số $W_{\text{orig}}$ và các lớp `BatchNorm` tiền huấn luyện của `ResNet-34` được tối ưu cho dữ liệu có tâm quanh `0` (dải khoảng $[-2.1, +2.6]$). Nếu nạp thẳng ảnh CT nằm trong $[0, 1]$ (toàn số dương, tâm lệch về `+0.5`), đầu vào bị lệch phân phối so với lúc tiền huấn luyện nên mạng học chậm và kém chính xác hơn.
