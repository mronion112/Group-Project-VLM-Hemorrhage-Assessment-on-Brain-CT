# Giải thích logic công thức: Quy đổi tuyến tính dải `[-1024, +3071]` sang `[0, 255]` (`Min-Max Scaling`)

> **Quay lại bài trước:** [02_ct_multi_windowing_hu_and_seutao.md (Mục 2)](02_ct_multi_windowing_hu_and_seutao.md#2-nút-thắt-ở-màn-hình-0255-tại-sao-không-hiển-thị-thẳng-toàn-bộ--10243071-hu) | [Report Block 3](../../Report.md#31-tiền-xử-lý-3-cửa-sổ-ct-và-biểu-diễn-25d-9-kênh-ở-độ-phân-giải-gốc-512x512)

---

### 1. Bài toán cần giải quyết

Ta có một thước đo cũ là giá trị `HU` chạy từ giá trị nhỏ nhất $\min = -1024$ đến giá trị lớn nhất $\max = +3071$.
Ta muốn ánh xạ (quy đổi) mọi con số $x$ trên thước cũ sang thước đo mới của ảnh 8-bit (`uint8`) chạy từ `0` đến `255` sao cho **giữ nguyên tỷ lệ vị trí**: điểm đầu mút dưới biến thành `0`, điểm đầu mút trên biến thành `255`, điểm ở giữa biến thành điểm ở giữa.

Công thức tổng quát trong toán học và xử lý ảnh gọi là **Min-Max Scaling**:

$$I_{\text{full}} = \text{round}\!\left(\frac{\text{HU} - \min}{\max - \min} \times 255\right) = \text{round}\!\left(\frac{\text{HU} - (-1024)}{3071 - (-1024)} \times 255\right) = \text{round}\!\left(\frac{\text{HU} + 1024}{4095} \times 255\right)$$

---

### 2. Giải thích từng bước của công thức (4 bước tuần tự)

#### Bước 1: Dời điểm bắt đầu về `0` (`HU - (-1024) = HU + 1024`)
- Thước cũ bắt đầu từ số âm `-1024`, trong khi thước mới bắt đầu từ `0`.
- Lấy $\text{HU} - (-1024)$ chính là **dịch chuyển toàn bộ trục số sang phải `1024` đơn vị** để đầu mút trái chạm đúng mốc `0`.
  - Nếu $\text{HU} = -1024 \implies -1024 + 1024 = 0$.
  - Nếu $\text{HU} = +3071 \implies 3071 + 1024 = 4095$.
- Lúc này, dải giá trị mới tạm thời chạy từ `0` đến `4095` (tổng bề rộng đúng bằng $\max - \min = 3071 - (-1024) = 4095$).

#### Bước 2: Chia cho tổng bề rộng `4095` để tính "tỷ lệ phần trăm vị trí" (nằm trong `[0, 1]`)
- Chia giá trị vừa dịch cho `4095` cho biết điểm $\text{HU}$ đó đang đứng ở **bao nhiêu phần trăm** tính từ đầu đến cuối dải:
  - Ở đầu mút dưới ($\text{HU} = -1024$): $\frac{0}{4095} = 0.0$ (`0%` quãng đường).
  - Ở đầu mút trên ($\text{HU} = +3071$): $\frac{4095}{4095} = 1.0$ (`100%` quãng đường).
  - Ở điểm nước ($\text{HU} = 0$): $\frac{1024}{4095} \approx 0.25006$ (`~25%` quãng đường).

#### Bước 3: Nhân với `255` để giãn lên thang `[0, 255]`
- Vì thước mới có tổng chiều dài là `255` (từ `0` đến `255`), ta lấy tỷ lệ vị trí ở Bước 2 nhân với `255`:
  - `0%` $\times 255 = 0$ (đen tuyệt đối).
  - `100%` $\times 255 = 255$ (trắng tuyệt đối).
  - Nước (`0 HU`): $0.25006 \times 255 \approx 63.77$.

#### Bước 4: Làm tròn số nguyên `round(...)`
- Định dạng ảnh `uint8` chỉ lưu được **số nguyên** trong tập $\{0, 1, 2, \dots, 255\}$, không lưu được số thập phân `63.77`.
- Hàm `round(63.77)` làm tròn về số nguyên gần nhất là **`64`**.

---

### 3. Bản chất tại sao công thức này có thể áp dụng chung cho MỌI cửa sổ CT

Để ý rằng công thức **Cửa sổ CT** (`Brain`, `Subdural`, `Bone`) ở mục 3 thực chất **cũng dùng chính xác 4 bước này**, chỉ khác ở 2 chỗ:
1. Thay $\min = -1024,\; \max = +3071$ bằng $\min = \text{low},\; \max = \text{high}$ (khi đó mẫu số $\max - \min = \text{high} - \text{low} = W$).
2. Thêm hàm `clip(..., 0, 1)` ở Bước 2 để mọi giá trị nằm ngoài đoạn $[\text{low}, \text{high}]$ bị chặn lại ở `0` hoặc `1` thay vì vượt ra ngoài `[0, 255]`.
