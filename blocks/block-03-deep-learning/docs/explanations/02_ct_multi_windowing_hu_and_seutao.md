# Giải thích từ gốc đến ngọn: Vật lý Máy CT, Thang Hounsfield (`HU`), Bản chất Cửa sổ CT & Đối chiếu `SeuTao`

> **Quay lại tài liệu gốc:** [Report Block 3 - Mục 3.1](../../Report.md#31-tiền-xử-lý-3-cửa-sổ-ct-và-biểu-diễn-25d-9-kênh-ở-độ-phân-giải-gốc-512x512) | [Bài báo gốc SeuTao (Wang, Shen et al. 2021, PDF)](../papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf) | [Giải thích 01: Mở rộng 3 kênh -> 9 kênh](01_resnet34_conv1_3ch_to_9ch_and_imagenet_norm.md)

---

### 1. Từ máy chụp CT đến con số Hounsfield Unit (`HU`)

Khi bác sĩ cho bệnh nhân vào **máy chụp cắt lớp vi tính (CT)**:
1. Đèn phát tia X quay xung quanh đầu bệnh nhân (`360 độ`), phát chùm tia X xuyên qua các lớp cắt ngang của hộp sọ và bộ não.
2. Ở phía đối diện, đầu thu đo xem tia X bị suy giảm (hấp thụ / cản lại) bao nhiêu. **Vật chất càng đặc, mật độ càng cao thì cản tia X càng mạnh** -> hệ số suy giảm tuyến tính $\mu$ càng lớn:
   - Không khí gần như không cản tia X ($\mu_{\text{khí}} \approx 0$).
   - Nước và nhu mô não cản vừa.
   - Xương sọ giàu canxi cản tia X rất mạnh.
3. Thuật toán tái tạo ảnh (Filtered Back-Projection / Iterative Reconstruction) dựng lại lưới `512 x 512` pixel cho mỗi lát cắt. Để **mọi máy CT trên thế giới** (Siemens, GE, Philips, Canon...) đều ra cùng một thang đo vật lý chuẩn, Sir Godfrey Hounsfield quy chuẩn $\mu$ về đơn vị **Hounsfield Unit (`HU`)**, lấy **không khí = `-1000`** và **nước = `0`** làm hai điểm neo cố định:

$$\text{HU} = 1000 \times \frac{\mu - \mu_{\text{nước}}}{\mu_{\text{nước}} - \mu_{\text{khí}}}$$

Trong chuẩn DICOM 12-bit / 16-bit thực tế của file CT sọ não, giá trị HU đo được thường trải từ khoảng **`-1024 HU`** (không khí) lên tới **`+3071 HU`** (xương đặc hoặc dị vật kim loại). Vì công thức dựa trên **mật độ vật lý thật của mô sinh học**, mỗi cấu trúc trong đầu người luôn nằm ở một **khoảng HU cố định**, không phụ thuộc vào máy chụp hay bệnh nhân:

| Cấu trúc trong hộp sọ | Mức cản tia X | Dải `HU` vật lý chuẩn | Độ sáng tự nhiên nếu quy đổi |
| :--- | :--- | :---: | :--- |
| Không khí (xoang mũi, bên ngoài đầu) | Gần như không cản | `-1000 HU` | Đen tuyệt đối |
| Mô mỡ | Rất thấp | `-100` đến `-50 HU` | Xám rất sẫm |
| Dịch não tủy (CSF trong não thất) | Tương đương nước | `0` đến `15 HU` | Xám sẫm |
| **Chất trắng (White matter)** | Trung bình | **`20` đến `30 HU`** | Xám trung bình |
| **Chất xám (Gray matter)** | Hơi cao hơn chất trắng | **`35` đến `45 HU`** | Xám hơi sáng hơn |
| **Máu tụ cấp tính (`ICH`)** | Chứa nhiều hemoglobin/protein nên **đặc hơn não** | **`50` đến `95 HU`** | Sáng hơn nhu mô não |
| Vôi hóa sinh lý | Khá cao | `100` đến `400 HU` | Trắng mờ đến sáng |
| **Xương sọ đặc (Cortical bone)** | Cực cao (cản mạnh nhất trong cơ thể) | **`700` đến `2000+ HU`** | Trắng rực |

**Đây chính là câu trả lời cho thắc mắc "Tại sao bác sĩ biết vùng nào là não, máu, hay xương":** máy CT đo **độ cản tia X (`HU`) thật của vật chất**. Máu đông tụ tập nhiều tế bào hồng cầu và sắt/protein nên nặng và cản tia X mạnh hơn mô não (`50-95 HU` vs `20-45 HU`), còn xương sọ chứa canxi nên cản tia X gấp hàng chục lần (`700-2000+ HU`).

---

### 2. Nút thắt ở màn hình `0..255`: Tại sao không hiển thị thẳng toàn bộ `-1024..+3071 HU`?

Dữ liệu CT thô giữ đủ **`4,096` mức (`-1024` đến `+3071` HU)**, nhưng **màn hình máy tính và ảnh đầu vào chuẩn 8-bit (`uint8`) của CNN chỉ biểu diễn được `256` mức xám từ `0` (đen) đến `255` (trắng)**, đồng thời mắt người chỉ phân biệt tốt khoảng 30 đến 50 sắc độ xám khác nhau.

Nếu ta nén đều toàn bộ dải `[-1024, +3071]` xuống `[0, 255]` theo tỷ lệ thẳng:

$$I_{\text{full}} = \text{round}\!\left(\frac{\text{HU} - (-1024)}{3071 - (-1024)} \times 255\right) = \text{round}\!\left(\frac{\text{HU} + 1024}{4095} \times 255\right)$$

*(Chưa hiểu logic từng thành phần của công thức này? Xem bài giải thích riêng: [03_min_max_scaling_formula_logic.md](03_min_max_scaling_formula_logic.md).)*

Hãy tính thử 3 điểm ảnh quan trọng nhất trong đầu bệnh nhân:
- **Chất trắng (`25 HU`):** $\text{round}((25 + 1024)/4095 \times 255) = \mathbf{65}$
- **Chất xám (`40 HU`):** $\text{round}((40 + 1024)/4095 \times 255) = \mathbf{66}$
- **Ổ máu tụ cấp (`60 HU`):** $\text{round}((60 + 1024)/4095 \times 255) = \mathbf{68}$

Cả chất trắng (`65`), chất xám (`66`) và ổ máu tụ nguy hiểm tính mạng (`68`) bị ép dính vào nhau **chỉ cách nhau `1` đến `2` mức xám trên thang `255`**. Toàn bộ bộ não trông như một khối xám xịt đồng màu, mắt bác sĩ lẫn mạng học sâu đều mù mờ trước biên giới ổ máu!

---

### 3. Bản chất hoạt động của Cửa sổ CT (`Window Level` & `Window Width`)

Để giải quyết bài toán trên, kỹ thuật **Windowing (Chỉnh cửa sổ CT)** làm đúng **2 thao tác cơ bản** giống như dùng một cái **kính lúp trượt trên thước đo `HU`**:

1. **Thao tác 1 - Trượt tâm đến mô cần soi (`Window Level`, ký hiệu $L$):**
   Đặt tâm của dải `256` mức xám vào đúng vùng `HU` của mô muốn khám (ví dụ: muốn soi não & máu nhu mô thì đặt tâm $L = 40\text{ HU}$; muốn soi xương sọ thì kéo trượt tâm lên cao $L = 600\text{ HU}$).
2. **Thao tác 2 - Co độ rộng dải chiếu (`Window Width`, ký hiệu $W$):**
   Chỉ lấy một đoạn hẹp $[\text{low}, \text{high}] = [L - W/2,\; L + W/2]$ xung quanh tâm $L$ rồi **trải toàn bộ 256 mức đen-trắng (`0..255`) vào riêng đoạn hẹp đó**:
   - Mọi điểm ảnh có $\text{HU} \le \text{low}$ bị ép về **đen kịt (`0`)** -> bỏ qua không cần phân biệt chi tiết (ví dụ khí `-1000` và mỡ `-80` đều thành `0`).
   - Mọi điểm ảnh có $\text{HU} \ge \text{high}$ bị ép kịch trần về **trắng tinh (`255`)** -> bỏ qua không phân biệt chi tiết thêm (ví dụ xương `+1000` và kim loại `+3000` đều thành `255`).
   - **Chỉ những điểm ảnh nằm BÊN TRONG khe $[\text{low}, \text{high}]$ mới được trải dài toàn bộ thang `0..255`!**

```text
Mức sáng uint8 (0..255)
  255 |                         +------------------- (Mọi mô >= high bị bão hòa thành Trắng 255)
      |                        /|
      |                       / |  <-- ĐỘ DỐC PHÓNG ĐẠI TƯƠNG PHẢN = 255 / W
      |                      /  |
      |                     /   |
    0 +--------------------+----+-------------------> Giá trị HU gốc
                         low  L  high
  (Mọi mô <= low thành Đen 0)   |<--- W --->|
```

#### Công thức toán học chính xác (trong `01_Block3_Data_Preprocessing.ipynb`)

$$\text{low} = L - \frac{W}{2}, \qquad \text{high} = L + \frac{W}{2}$$

$$x_{\text{win}} = \text{clip}\!\left(\frac{\text{HU} - \text{low}}{W},\; 0,\; 1\right), \qquad I_{\text{uint8}} = \text{round}(255 \times x_{\text{win}})$$

Hãy xem điều kỳ diệu xảy ra khi đặt **Cửa sổ Não (`Brain Window`: $L = 40, W = 80 \implies [0, 80]\text{ HU}$)**:
- **Chất trắng (`25 HU`):** $(25 - 0)/80 \times 255 = \mathbf{80}$
- **Chất xám (`40 HU`):** $(40 - 0)/80 \times 255 = \mathbf{128}$
- **Ổ máu tụ (`60 HU`):** $(60 - 0)/80 \times 255 = \mathbf{191}$

Từ chỗ dính sát nhau (`65 - 66 - 68`), ba cấu trúc bật tách rõ rệt thành **`80 - 128 - 191`** -> độ tương phản được **phóng đại gấp $4095 / 80 \approx \mathbf{51.2\text{ lần}}$!** Đây chính là lý do tại sao **phải trượt đúng cửa sổ vào vùng `HU` cần thiết thì bác sĩ mới "nhìn thấy" được não và ổ máu**.

---

### 4. Tại sao 1 cửa sổ vẫn chưa đủ mà `SeuTao` và Block 3 phải cắt thành 3 dải (`3 kênh RGB`)?

Bất kỳ một cửa sổ đơn lẻ nào cũng có **một đánh đổi bắt buộc (Trade-off)**: độ rộng $W$ càng hẹp thì mô bên trong càng nét, **nhưng mọi thứ cao hơn $\text{high}$ đều cháy trắng thành `255` giống hệt nhau**.

Hãy kiểm chứng bằng ví dụ số với 4 điểm ảnh trên cùng 1 lát cắt CT:
1. Nhu mô não lành: `35 HU`
2. Máu tụ trong nhu mô (`IPH`): `65 HU`
3. Lớp máu tụ đặc bám sát bản trong hộp sọ (`SDH`): `95 HU`
4. Xương sọ: `1000 HU`

| Mô trên lát CT | Dải 1: **Brain** (`L=40, W=80` -> `[0, 80]`) | Dải 2: **Subdural** (`L=80, W=200` -> `[-20, 180]`) | Dải 3: **Bone** (`L=600, W=2800` -> `[-800, 2000]`) |
| :--- | :---: | :---: | :---: |
| **Nhu mô não (`35 HU`)** | **`112`** | `70` | `76` |
| **Máu `IPH` (`65 HU`)** | **`207`** *(tách rất rõ so với 112)* | `108` | `79` |
| **Máu `SDH` (`95 HU`)** | **`255`** *(bị cháy trắng!)* | **`147`** *(tách rõ khỏi xương!)* | `82` |
| **Xương sọ (`1000 HU`)** | **`255`** *(bị cháy trắng!)* | **`255`** *(bị cháy trắng!)* | **`164`** *(nhận diện đúng xương)* |

Nhìn trực diện vào bảng trên, ta thấy ngay lý do sống còn của từng dải cắt:
- **Chỉ soi `Brain Window`:** Bác sĩ và AI thấy rõ chất trắng/xám và máu `IPH` (`112` vs `207`), **NHƯNG** lớp máu `SDH 95 HU` và `Xương sọ 1000 HU` **đều bị bão hòa thành `255` trắng tinh**. Lớp máu dưới màng cứng sát hộp sọ gần như tàng hình vì dính liền vào thành sọ trắng!
- **Bật thêm `Subdural Window` (`[-20, 180]`):** Trượt trần lên `180 HU`. Nhờ vậy máu `SDH (95 HU)` tụt xuống mức xám trung bình **`147`**, tách bạch hoàn toàn khỏi bản xương sọ **`255`**.
- **Bật thêm `Bone Window` (`[-800, 2000]`):** Toàn bộ mô mềm và máu bị nén xuống dải xám tương đương nhau (`76 - 82`), nhường toàn bộ phần tương phản còn lại để soi đường nứt hộp sọ (`164`) và phân biệt ổ vôi hóa sinh lý khỏi máu thật.

Khi bác sĩ đọc phim lâm sàng, họ bấm nút chuyển qua lại 3 preset `Brain` -> `Subdural` -> `Bone` trên cùng 1 lát cắt. Còn khi đưa vào mạng học sâu, **nhóm `SeuTao` ghép luôn 3 ảnh xám đó làm 3 kênh Đỏ (`R`), Xanh lá (`G`), Xanh dương (`B`) của một bức ảnh duy nhất**, để mạng CNN **nhìn đồng thời cả 3 góc nhìn vật lý trong một lần quét**.

---

### 5. Đối chiếu trực tiếp với bài báo gốc của đội vô địch RSNA 2019 (`SeuTao`)

Trong bài báo tạp chí chính thức **Wang, Shen (`SeuTao`) et al., *NeuroImage: Clinical* 32 (2021) 102785** (mục *Window settings as data preprocessing*, trang 4 trong [PDF cục bộ](../papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf)), nhóm vô địch khẳng định:
- Họ sử dụng **đúng 3 cửa sổ chuẩn này** (`brain window: level 40/width 80`, `subdural window: level 80/width 200`, `bone window: level 600/width 2800`), trích dẫn thực hành X-quang chuẩn (Jacobson 2012, Lee et al. 2019).
- Chuyển mỗi cửa sổ thành 1 ảnh grayscale 8-bit (`0..255`) rồi ghép làm 3 kênh RGB cho Stage 1 CNN (`01_Block3_Data_Preprocessing.ipynb` trong Block 3 cài đặt chính xác 100% 3 cặp thông số này).
- Sau này, đội **NVIDIA NVAUTO** vô địch Dice ở giải **MICCAI INSTANCE 2022** ([arXiv:2209.10648](../papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf), trang 3) cũng xác nhận sử dụng chiến lược kết hợp **3 lát liên tiếp x 3 cửa sổ CT = 9 kênh 2D**, chính là chuẩn đầu vào 2.5D của cả Phần 1 và Phần 2 trong Block 3.
