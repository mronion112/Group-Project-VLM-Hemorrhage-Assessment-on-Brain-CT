# Block 2 — Khử artefact chuyển động trên CT sọ não 3D (HM-EDM)

## 1. Giới thiệu & Vai trò trong Toàn Hệ thống

**Block 2** phụ trách tiền xử lý và phục hồi chất lượng ảnh CT sọ não 3D trong hệ thống *A VLM-Based System for Intracranial Hemorrhage Assessment on Brain CT*. Phần này tập trung khử xảo ảnh (*motion artifact*) phát sinh do đầu bệnh nhân chuyển động trong lúc chụp—tình huống rất phổ biến ở bệnh nhân xuất huyết não cấp tính tại khoa hồi sức hoặc trên máy CT di động (*Portable Head CT*).

* **Nhiệm vụ đầu vào / đầu ra:** Mô hình nhận thể tích CT 3D bị nhiễu (`.nii.gz`) và trả về thể tích CT 3D đã hiệu chỉnh theo đúng đơn vị vật lý **Hounsfield Unit (HU)** (`float32`), giữ nguyên kích thước không gian gốc (`512 × 512 × Z`) kèm thông số `affine` và `voxel spacing`. Mô hình không trực tiếp phân loại xuất huyết và không tạo mặt nạ phân đoạn (nhiệm vụ của Block 3).
* **Tối ưu phần cứng:** Toàn bộ pipeline huấn luyện và suy luận sử dụng độ chính xác hỗn hợp (**Mixed Precision AMP FP16**) kết hợp `GradScaler` và thuật toán trượt cửa sổ 3D chồng lấn, cho phép vận hành ổn định trên **GPU NVIDIA T4 (16 GB VRAM)** trên Kaggle thay vì yêu cầu GPU A100 40 GB như bài báo gốc.
* **Cơ sở tham khảo:** Phương pháp tham khảo bài [*Portable head CT motion artifact correction via diffusion-based generative model* — Chen et al. (2025)](<Portable head CT motion artifact correction.pdf>) và khung mô hình khuếch tán **EDM** của Karras et al. (2022). Notebook của dự án điều chỉnh một số bước tiền xử lý, kiến trúc và bộ lấy mẫu để phù hợp với dữ liệu lâm sàng và tài nguyên tính toán thực tế.

> **Ghi chú mã nguồn phụ trợ:** Trong thư mục dự án còn có tệp `ct_motion_artifact_simulator.py`, là một demo CPU riêng lẻ dùng mô hình CT 2D *parallel-beam* để minh họa nguyên lý. Demo này không dùng để tạo 1.500 thể tích huấn luyện. Toàn bộ dữ liệu mô phỏng 3D và quá trình khử nhiễu được thực hiện qua `modal_ct_motion_sim_2.py`, `brain-noise-gen.ipynb`, `training-diffusion-brainct.ipynb` và `benchmark-diffusion-model.ipynb`.

---

## 2. Dataset và Dữ liệu Mô phỏng

### 2.1. Thông số Tập dữ liệu gốc INSTANCE 2022 & Phân chia Tập dữ liệu

Do thực tế lâm sàng không thể chụp đồng thời hai lần CT tĩnh và động trên cùng một bệnh nhân tại cùng thời điểm, dự án sử dụng **100 volume CT sọ não không tiêm thuốc cản quang (NCCT)** sạch từ bộ dữ liệu chuẩn quốc tế **INSTANCE 2022** (*Intracranial Hemorrhage Segmentation Challenge*, thu thập từ năm 2020 tại Bệnh viện Shougang – Đại học Bắc Kinh và công bố tại MICCAI 2022), lưu dạng NIfTI (`.nii.gz`).

* **Đặc điểm kỹ thuật của INSTANCE 2022:**
  * **Kích thước mặt phẳng axial ($X \times Y$):** Cố định $512 \times 512\text{ pixels}$, độ phân giải trong mặt phẳng (*in-plane spacing*) $dx, dy \approx 0.42 – 0.50\text{ mm}$ (trung bình $\sim 0.45\text{ mm}$).
  * **Chiều dọc trục $Z$:** Dao động từ $20$ đến $70\text{ slices/ca}$ (phổ biến $26 – 40\text{ slices}$), với độ dày lát cắt (*slice thickness*) $4.5 – 5.0\text{ mm}$ (bất đẳng hướng mạnh).
  * **Giá trị lâm sàng:** Chứa sẵn các ca xuất huyết nội sọ thực tế (IPH, IVH, SAH, EDH, SDH) với đậm độ máu tụ chuẩn $50 – 90\text{ HU}$, giúp mô hình học cách xóa vệt sọc chuyển động mà không vô tình xóa nhầm khối máu tụ của bệnh nhân. Nhãn mask segmentation đi kèm dataset không được dùng làm target của Block 2.

Mỗi volume gốc được dùng làm ảnh tham chiếu tĩnh (*Static Ground Truth*) và tạo **15 biến thể chuyển động**, tổng cộng **1.500 volume motion**. Dữ liệu được chia ở cấp độ bệnh nhân/volume gốc (*Patient-level split*) để đảm bảo cả 15 biến thể của một bệnh nhân kế thừa cùng split, không gây rò rỉ dữ liệu giải phẫu:

| Tập dữ liệu (Split) | Tỷ lệ | Số volume gốc | Số biến thể / volume | Tổng số cặp 3D (Motion – Static) |
| :--- | :---: | :---: | :---: | :---: |
| **Training Set** | 80% | 80 | 15 | **1.200 cặp** |
| **Validation Set** | 10% | 10 | 15 | **150 cặp** |
| **Test Set** | 10% | 10 | 15 | **150 cặp** |
| **Tổng cộng** | **100%** | **100** | **15** | **1.500 cặp** |

* **Quản lý hạt giống ngẫu nhiên (Reproducibility):** Generator xáo trộn danh sách nguồn bằng `split_seed = 2026`; seed mô phỏng được dẫn xuất từ `base_seed = 20261129`, mã volume và `sim_id`. Split manifest được lưu trên Google Drive và không nằm trong thư mục local này; các số lượng và seed ở đây trích xuất trực tiếp từ cấu hình generator.
* **So sánh thiết lập với bài báo gốc:** Paper gốc dùng 100 ca CT tĩnh lát cắt mỏng ($0.5–1.25\text{ mm}$) thu tại Bệnh viện Đa khoa Massachusetts (MGH), gộp train/validation thành 80 ca và giữ 20 ca test; còn project dùng INSTANCE 2022 và chia 80/10/10. Do khác biệt về cohort, độ dày lát cắt gốc và tỷ lệ chia tập, không nên so sánh trực tiếp các con số tuyệt đối giữa hai bên như cùng một benchmark.

### 2.2. Hạ tầng tính toán sinh dữ liệu

Pipeline sinh dữ liệu sử dụng `modal_ct_motion_sim_2.py` cho worker L4 và `brain-noise-gen.ipynb` để hoàn tất các volume còn lại trên Kaggle:

| Giai đoạn sinh dữ liệu | Quy mô | Phần cứng | Wall-clock ghi nhận |
| :--- | :---: | :--- | :---: |
| Sinh 90 volume đầu | 1.350 case motion | 5 GPU NVIDIA L4 | **14 giờ** |
| Sinh 10 volume còn lại | 150 case motion | 2 GPU NVIDIA T4 trên Kaggle | **12 giờ** |
| **Tổng** | **100 volume sạch + 1.500 volume motion** | **2 giai đoạn** | **26 giờ** |

*(Ghi chú: Trong nhật ký vận hành có ghi nhận mốc trung bình khoảng 40 phút/case nhưng chưa xác định rõ đơn vị "case" ở đây là một volume gốc 15 biến thể hay một biến thể motion đơn lẻ, do đó báo cáo giữ nguyên số liệu wall-clock thực tế đã ghi nhận là 14 giờ và 12 giờ).*

---

## 3. Cơ sở Vật lý CT và Bản chất của Motion Artifact

Ống tia X và dò đầu quay quanh bệnh nhân. Tia X suy giảm khi đi qua các mô cơ thể có hệ số suy giảm tuyến tính $\mu(s)$; sau biến đổi logarit, phép đo tại một góc chiếu là tích phân đường của hệ số suy giảm, từ đó quy đổi sang thang **Hounsfield Unit (HU)**:

$$I = I_0 \exp\left(-\int \mu(s)\,ds\right)$$

$$p = -\ln(I/I_0) = \int \mu(s)\,ds$$

$$\text{HU} = 1000 \cdot \frac{\mu_{\text{mô}} - \mu_{\text{nước}}}{\mu_{\text{nước}}}$$

Tập hợp các phép chiếu ở nhiều góc tạo thành **sinogram**. Máy CT thường dùng thuật toán **Filtered Back-Projection (FBP)** để tái tạo ảnh: lọc *ramp* trong miền tần số bằng biến đổi Fourier rồi chiếu ngược phép đo (theo Định lý lát cắt Fourier).

Khi đầu bệnh nhân chuyển động trong lúc quét, mỗi góc chiếu ghi lại một vị trí giải phẫu khác nhau, trong khi thuật toán tái tạo FBP giả định vật thể đứng yên. Sinogram bị mất nhất quán, tạo ra các xảo ảnh đặc trưng gồm **nhòe biên (blur)**, **vệt sọc (streaking)**, **bóng đôi hộp sọ (double skull)** và **hiệu ứng bóng tối (shading)**. Chuyển động 3D bao gồm tịnh tiến $(T_x, T_y, T_z)$ và xoay $(R_x, R_y, R_z)$, khiến artefact biến thiên phức tạp theo từng vùng không gian và lát cắt. Lưu ý rằng biến đổi Fourier thuộc bước tái tạo vật lý CT; còn mô hình EDM trong project thực hiện khử nhiễu trực tiếp trên miền ảnh 3D (*image-domain*).

---

## 4. Quy trình Giả lập Vật lý Nhiễu Chuyển động 3D

Notebook [brain-noise-gen.ipynb](<brain-noise-gen.ipynb>) mô phỏng đầy đủ quá trình chiếu thuận tia X và tái tạo FBP theo vật lý CT, tuyệt đối không cộng nhiễu Gaussian đơn thuần lên ảnh sạch:

1. **Chuẩn hóa lưới mô phỏng & Chia Slab $10\text{ mm}$:** Đọc volume sạch, nội suy về spacing đẳng hướng $1 \times 1 \times 1\text{ mm}$, đưa mặt phẳng axial về kích thước $256 \times 256$, đệm nền không khí $-1000\text{ HU}$ theo trục $Z$ và chia thành các nhóm lát (*slab*) dày $10\text{ mm}$ (mô phỏng độ phủ đầu dò hẹp của máy CT di động).
2. **Tạo ảnh tham chiếu tĩnh (*Static Reference*):** Đưa volume qua nhánh chiếu thuận – tái tạo FBP ở trạng thái đứng yên để đảm bảo ảnh sạch và ảnh nhiễu có cùng đặc tính phổ tái tạo FBP.
3. **Lập lịch chuyển động từng vòng quay Gantry:** Với mỗi trong 15 biến thể, sinh quỹ đạo riêng cho từng vòng quay gantry và từng slab. Vòng quay đầu và cuối được giữ tĩnh; các vòng quay ở giữa có xác suất xảy ra chuyển động `motion_freq = 0.5` (code tự động lấy mẫu lại nếu chưa có vòng quay nào chuyển động).
4. **Nội suy quỹ đạo 6 bậc tự do (6-DoF):** Mỗi trajectory gồm 5 điểm điều khiển (*control points*) cho 6 bậc tự do, được nội suy mượt bằng đường cong **cubic Hermite spline** với seed `base_seed + sim_id` để có thể tái lập chính xác cùng quỹ đạo.
5. **Chiếu Fan-beam & Tái tạo FBP theo Block:** Áp dụng phép biến đổi hình học 3D theo thời gian, chiếu *fan-beam* bằng *distance-driven projector*, tái tạo từng slab bằng FBP rồi ghép dọc trục $Z$. Với vòng quay có chuyển động, một phép biến đổi được áp cho từng khối $28\text{ views}$ tại thời điểm cuối block (xấp xỉ theo block, không tính lại transform ở từng view đơn lẻ). Các slab tĩnh tái sử dụng trực tiếp phần ảnh từ nhánh static. Mỗi case lưu volume motion kèm metadata và quỹ đạo chuyển động.

| Tham số | Giá trị cấu hình |
| :--- | :---: |
| Geometry / coverage | Fan-beam / slab $10\text{ mm}$ |
| Views | $1.400$ mỗi vòng |
| Gantry rotation / xử lý | $500\text{ ms}$ / block $28\text{ views}$ |
| Control point / nội suy | $5$ / cubic Hermite spline |
| Grid sinh dữ liệu | $1 \times 1 \times 1\text{ mm}$; XY $256 \times 256$; z pad theo slab |
| Cường độ / nền | HU clip cấu hình $-800\dots 1500$; nền pad $-1000\text{ HU}$ |
| Motion ở rotation giữa | `motion_freq = 0.5` |
| Severe trong rotation có motion | `severe_freq = 0.5` |
| Double-skull branch | `double_skull_freq = 0.25` |
| Giới hạn đổi hướng | `change_direction_limit = 2` |

* **Biên độ chuyển động cấu hình:** Mức tịnh tiến XY *mild/severe* lần lượt đặt biên độ/độ dịch chuyển tối đa $5/3\text{ mm}$ và $10/6\text{ mm}$. Tịnh tiến Z *mild* là $2/1\text{ mm}$, *severe* là $3/1.5\text{ mm}$. Xoay thông thường dùng giới hạn $5/3^\circ$. Nhánh *double-skull* có thể đẩy dịch chuyển lên tới $T_y = 12/8\text{ mm}$, $T_x = 5/3\text{ mm}$, $T_z = 1/0.5\text{ mm}$ và góc xoay $3/1^\circ$.
* **Điều chỉnh so với paper:** Paper gốc mô tả nội suy B-spline và $1.440\text{ views}$; code hiện tại dùng cubic Hermite interpolation và $1.400\text{ views}$—bám sát nguyên lý vật lý của paper có tinh chỉnh để tối ưu tốc độ mô phỏng.

### Ví dụ artefact trong Image Report

Các ảnh bên dưới là toàn bộ hình minh họa **Blur**, **Streaking**, **Double Skull** và **Shading** trong thư mục tài liệu (một số hình mang tên “Brain” nhưng thực tế là CT vùng mặt hoặc thân mình, dùng để minh họa đặc tính vật lý của từng dạng artefact):

**Blur**

<table><tr>
<td><img src="Image%20Report/Blur_Brain_Image_1.png" width="300" alt="Blur — ví dụ 1"></td>
<td><img src="Image%20Report/Blur_Brain_Image_2.png" width="300" alt="Blur — ví dụ 2"></td>
<td><img src="Image%20Report/Blur_Brain_Image_3.png" width="300" alt="Blur — ví dụ 3"></td>
</tr></table>

**Streaking**

<table><tr>
<td><img src="Image%20Report/Streaking_Brain_Image_1.png" width="300" alt="Streaking — ví dụ 1"></td>
<td><img src="Image%20Report/Streaking_Brain_Image_2.png" width="300" alt="Streaking — ví dụ 2"></td>
<td><img src="Image%20Report/Streaking_Brain_Image_3.png" width="300" alt="Streaking — ví dụ 3"></td>
</tr></table>

**Double skull**

![Double skull](<Image Report/Double_Skull_Image_1.png>)

**Shading**

<table><tr>
<td><img src="Image%20Report/Shading_Image_1.1.png" width="240" alt="Shading — ví dụ 1.1"></td>
<td><img src="Image%20Report/Shading_Image_1.2.png" width="240" alt="Shading — ví dụ 1.2"></td>
<td><img src="Image%20Report/Shading_Image_2.1.png" width="240" alt="Shading — ví dụ 2.1"></td>
<td><img src="Image%20Report/Shading_Image_2.2.png" width="240" alt="Shading — ví dụ 2.2"></td>
</tr></table>

---

## 5. Chuẩn hóa Không gian, Tiền xử lý & Đặc tả Input / Output

### 5.1. Cơ chế Resampling `512 × 512` $\leftrightarrow$ `256 × 256` và Độ dày lát cắt `5.0 mm` $\rightarrow$ `2.5 mm`

Để giải quyết sự khác biệt giữa độ phân giải ảnh gốc của **INSTANCE 2022** (`512 × 512 × Z`, spacing `[0.45, 0.45, 5.0] mm`) và lưới không gian vật lý chuẩn của mô hình HM-EDM (`[1.0, 1.0, 2.5] mm`), pipeline thực hiện chuẩn hóa không gian 3D hoàn toàn có thể đảo ngược (*reversible*):

1. **Ý nghĩa thông số `2.5 mm` & Nội suy trục $Z$ (Không cắt mất lát cắt):**
   * Con số `2.5 mm` là **độ dày lát cắt chuẩn hóa dọc trục $Z$ (*z-spacing*)** theo chuẩn của bài báo gốc Chen et al. (2025).
   * Với một ca chụp điển hình kích thước **`512 × 512 × 32` voxels** (spacing `[0.45, 0.45, 5.0] mm`), hệ thống tính tỷ lệ vật lý $\text{scale}_{\text{fwd}} = [0.45/1.0,\; 0.45/1.0,\; 5.0/2.5] = [0.45,\; 0.45,\; 2.0]$ và dùng **nội suy tuyến tính 3 chiều (*Trilinear Interpolation*)**:
     * Mặt phẳng ngang co về `230 × 230` (tương đương $1\text{ mm/pixel}$) để vừa bộ nhớ VRAM của mô hình 3D.
     * Trục $Z$ (từ $5.0\text{ mm}$ về $2.5\text{ mm}$) được **nội suy nhân đôi số lát cắt từ `32` lên `64` slices** (chèn thêm 1 lát trung gian vào giữa mỗi cặp lát gốc). Nếu ca chụp có chiều cao đầu ngắn dưới `48` lát sau nội suy, hệ thống đệm thêm nền không khí (`-1000 HU`) đều hai đầu trên/dưới cho đủ kích thước khối tối thiểu.
2. **Trượt cửa sổ Gaussian 3D chồng lấn (Không cắt đôi rời rạc):**
   * Khác với bài báo gốc chia đôi thể tích thành 2 nửa rời rạc dễ tạo vết khớp nối ở lát cắt giữa, quá trình suy luận của dự án sử dụng **cửa sổ trượt 3D chồng lấn 50%** (`patch_size = 96 × 96 × 48`, `stride = 48 × 48 × 24`) kết hợp mặt nạ trọng số hình chuông Gaussian 3D (`_gaussian_weight_3d`). Phần rìa của mỗi patch được gán trọng số nhỏ và hòa trộn mượt với phần tâm của patch kế tiếp, loại bỏ hoàn toàn đường biên ghép nối.
3. **Nội suy ngược (*Inverse Resampling*) về `512 × 512 × Z_gốc`:**
   * Sau khi khử nhiễu xong trên lưới tính toán, thể tích đầu ra được nội suy ngược theo tỷ lệ chính xác $\text{shape}_{\text{gốc}} / \text{shape}_{\text{xử lý}}$ trở lại đúng ma trận ban đầu **`512 × 512 × 32`**, đồng thời sao chép nguyên vẹn ma trận định vị `affine` và `header` của tệp `.nii.gz` đầu vào.

### 5.2. Cân bằng lược đồ xám (Histogram Equalization) & Bảng đặc tả I/O

Vì xương sọ trải dài trên dải HU rất rộng ($200 \rightarrow >2000\text{ HU}$) trong khi nhu mô não và máu tụ chỉ nằm trong dải hẹp ($0 – 100\text{ HU}$), mô hình sử dụng bảng tra phân phối tích lũy toàn cục (**Global HU CDF LUT**) để cân bằng tương phản nhu mô trước khi đưa vào mạng, sau đó biến đổi ngược về HU ở đầu ra:

| Thành phần | Đặc tả chi tiết |
| :--- | :--- |
| **Input lúc chạy** | Volume CT sọ não 3D `.nii.gz` có motion artifact, cường độ vật lý HU (`float32`). |
| **Cặp train** | Volume motion làm condition; volume static cùng bệnh nhân làm ground truth. |
| **Spacing train/test** | `[1.0, 1.0, 2.5] mm` sau resample vật lý. |
| **Histogram equalization** | Global HU CDF LUT trên range $-1000\dots 2000\text{ HU}$, $6.000\text{ bins}$; nếu chưa có LUT thì tính từ tối đa $40$ volume static train, bỏ voxel nền $\le -990\text{ HU}$, map CDF về $[-1, 1]$. |
| **Patch train** | `96 × 96 × 48` voxel; crop quanh voxel foreground ngẫu nhiên ($> -500\text{ HU}$), flip X xác suất $0.5$, xoay ngẫu nhiên bội số $90^\circ$ trên mặt phẳng axial. |
| **Output** | Volume CT 3D đã hiệu chỉnh, inverse LUT về HU, nội suy ngược về `512 × 512 × Z` và lưu NIfTI giữ nguyên `affine`/`header`. |

*(Lưu ý quy ước dữ liệu: Datapipeline đọc trực tiếp giá trị từ NIfTI và giả định voxel đã ở thang HU chuẩn; notebook không tự động nhân hệ số DICOM Rescale Slope/Intercept nên cần đảm bảo tệp đầu vào đã chuyển đổi sang HU chuẩn).*

![Histogram gốc, histogram equalized và hàm ánh xạ](<Image Report/Histogram_Equalize_Graph.png>)

---

## 6. Kiến trúc Mô hình & Chiến lược Huấn luyện (HM-EDM)

Mô hình là **conditional EDM 3D U-Net** tích hợp các khối dư (*residual blocks*), chuẩn hóa nhóm (`GroupNorm`), hàm kích hoạt `SiLU`, nhúng mức nhiễu hình sin (*sinusoidal noise embedding*) và cơ chế tự chú ý (*self-attention*) tại tầng nút thắt cổ chai (*bottleneck*).

* **Cơ chế huấn luyện khuếch tán:** Trong mỗi batch, mức nhiễu $\sigma$ được lấy mẫu theo phân phối log-chuẩn $\ln \sigma \sim \mathcal{N}(-1.2,\; 1.2^2)$, tức $\sigma = \exp(1.2z - 1.2)$ với $z \sim \mathcal{N}(0, 1)$, để tạo ảnh nhiễu $y = x_0 + \sigma\epsilon$. Mạng nhận cặp ghép kênh `(y, motion_condition)` để dự đoán ảnh sạch $\hat{x}_0$ thông qua hàm mất mát Weighted MSE với trọng số:
  $$w(\sigma) = \frac{\sigma^2 + \sigma_{\text{data}}^2}{(\sigma \cdot \sigma_{\text{data}})^2}, \qquad \sigma_{\text{data}} = 0.5$$
* **Tối ưu hóa bộ nhớ trên GPU T4:** Paper gốc huấn luyện FP32 trên một GPU NVIDIA A100 40 GB với batch 1 patch (`128 × 128 × 50`) và tiêu tốn khoảng 32 GB VRAM. Dự án huấn luyện trên **2× NVIDIA T4 (16 GB/GPU)** bằng **AMP FP16** (*autocast* các phép nhân chập/attention sang FP16, giữ master weights và trạng thái AdamW ở FP32) kết hợp `GradScaler` và `gradient clipping = 1.0`. Mỗi GPU T4 xử lý 2 patch riêng biệt qua Distributed Data Parallel (DDP), nâng batch tổng thể lên 4 patch/bước cập nhật mà không tràn VRAM. Trọng số mô hình được làm mượt bằng **EMA (Exponential Moving Average)** với hệ số `decay = 0.9995`.

| Thông số kỹ thuật | Cấu hình Project | So sánh với Paper gốc (Chen et al., 2025) |
| :--- | :--- | :--- |
| **Kiến trúc mạng** | Conditional EDM 3D U-Net (channels: `32, 64, 128, 128`; 2 res-blocks/stage) | DDPM++ 3D U-Net |
| **Kênh vào / ra & Tham số** | `2` kênh vào / `1` kênh ra — **16.387.073 tham số ($\approx 16.39\text{M}$)** | `2` kênh vào / `1` kênh ra |
| **Kích thước Patch & Batch** | Patch `96 × 96 × 48`; Batch $2/\text{GPU} \times 2\text{ GPU DDP} = 4$ | Patch `128 × 128 × 50`; Batch $1$ |
| **Optimizer & Precision** | AdamW (`lr = 1e-4`, `weight_decay = 1e-4`); AMP FP16 + GradScaler | Adam; FP32 trên A100 40 GB |
| **Thông số EDM** | $\sigma_{\text{data}} = 0.5$; $\ln\sigma \sim \mathcal{N}(-1.2, 1.2^2)$ | $\sigma_{\text{data}} = 0.5$ |
| **Bộ lấy mẫu (Sampler)** | **Heun 2nd-order ODE** ($18$ bước; $\sigma_{\min}=0.002, \sigma_{\max}=80, \rho=7$) | Heun / Stochastic sampler ($50$ bước) |
| **EMA** | `decay = 0.9995` | Có sử dụng EMA |

### Pipeline huấn luyện — Diffusion Forward

![Pipeline huấn luyện Diffusion Forward](<Image Report/Diffusion_Forward_process_Pipeline_Images.png>)

### Pipeline chạy thực tế — Diffusion Reverse

Ở giai đoạn suy luận, mô hình khởi tạo nhiễu Gaussian thuần túy ở mức $\sigma_{\max}=80$ và giải ngược phương trình vi phân xác suất bằng bộ lấy mẫu **Heun bậc 2 trong 18 bước** (gọi mạng tối đa 35 lần cho mỗi patch nhờ bước hiệu chỉnh dự đoán – sửa sai của Heun), kết hợp cửa sổ trượt `96 × 96 × 48` (`stride 48 × 48 × 24`) để phục hồi toàn bộ thể tích 3D.

![Pipeline chạy thực tế Diffusion Reverse](<Image Report/Diffusion_Reverse_process_Pipeline_Images.png>)

---

## 7. Kết quả Thực nghiệm và Benchmark

### 7.1. Quá trình Huấn luyện (Training & Validation)

Quá trình huấn luyện chạy trong **hai phiên Kaggle (mỗi phiên ~12 giờ)** trên 2 GPU NVIDIA T4, tổng thời gian thực tế ghi nhận trong `metrics.csv` là **23 giờ 49 phút**, đạt **153 epochs** (mỗi epoch tương ứng ~300 bước cập nhật với 1.200 cặp train và batch toàn cục 4).

* Điểm hội tụ tốt nhất đạt được tại **Epoch 140** với **Validation Brain MAE = 4.6310 HU** (so với `4.9253 HU` tại epoch 153), do đó checkpoint `best_ema.pt` tại epoch 140 được chọn để đánh giá trên tập test. *(Lưu ý: Val Brain MAE được tính trên tối đa 8 patch validation đầu tiên crop ở vùng trung tâm volume để theo dõi nhanh độ hội tụ giữa các epoch).*

| Epoch | Train Loss (Weighted MSE) | Val Brain MAE (HU) | Ghi chú |
| :---: | :---: | :---: | :--- |
| 7 | 0,1148 | 15,8957 | Giai đoạn đầu hội tụ |
| 34 | 0,0653 | 6,7846 | Giảm hơn 57% sai số vùng não |
| 100 | 0,0447 | 4,9200 | Vượt ngưỡng sai số $5\text{ HU}$ |
| **140** | **0,0404** | **4,6310** | **Checkpoint tốt nhất (`best_ema.pt`)** |
| 153 | 0,0523 | 4,9253 | Kết thúc phiên chạy 24 giờ |

### 7.2. Kết quả Định lượng trên Tập Kiểm thử (Test Set)

Tệp [Result_Test_Set.csv](<Benchmark/Result_Test_Set.csv>) hiện ghi nhận **75 ca kiểm thử độc lập** (các chỉ số lẻ từ `1` đến `149`, tương ứng shard `rank 1` trong quá trình đánh giá song song 2 GPU; shard `rank 0` gồm 75 chỉ số chẵn sẽ được ghép bổ sung để hoàn thiện đủ 150 ca). Các chỉ số được đo trên lưới chuẩn hóa `[1.0, 1.0, 2.5] mm` trong hai vùng giải phẫu: **Brain mask** (vùng nhu mô não $0–100\text{ HU}$ trên ground truth) và **Whole-head foreground** (toàn bộ vùng đầu $> -100\text{ HU}$):

| Chỉ số đánh giá (Mean ± SD) | Trước khử nhiễu (Motion Input) | Sau khử nhiễu (HM-EDM) | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Brain MAE (HU) ↓** | $29.38 \pm 10.88$ | **$7.25 \pm 3.81$** | **Giảm 75,3%** |
| **Brain RMSE (HU) ↓** | $119.17 \pm 29.87$ | **$30.36 \pm 16.85$** | **Giảm 74,5%** |
| **Brain SSIM ↑** | $0.692 \pm 0.085$ | **$0.797 \pm 0.081$** | **Tăng +0,105** |
| **Whole-head MAE (HU) ↓** | $77.11 \pm 27.04$ | **$34.51 \pm 16.68$** | **Giảm 55,2%** |
| **Whole-head RMSE (HU) ↓** | $214.59 \pm 48.95$ | **$100.13 \pm 39.84$** | **Giảm 53,3%** |
| **Whole-head SSIM ↑** | $0.822 \pm 0.055$ | **$0.925 \pm 0.041$** | **Tăng +0,103** |

* **Tính ổn định & Thời gian xử lý:** Tất cả **75/75 ca** kiểm thử đều cải thiện đồng thời cả 6 chỉ số MAE, RMSE và SSIM sau khi qua mô hình. Thời gian xử lý trọn gói trung bình là **211 giây/volume** (~3 phút 31 giây; dao động `210,22 – 212,16 giây`), bao gồm toàn bộ quy trình đọc file NIfTI, resample, chạy suy luận 3D sliding window, biến đổi ngược LUT về HU và tính toán metric.

### 7.3. Trực quan hóa Kết quả Khử nhiễu trên Tập Test

Mỗi hình dưới đây đối chiếu 4 góc nhìn trên cùng lát cắt kiểm thử: **Motion Input** (ảnh nhiễu đầu vào), **HM-EDM** (ảnh phục hồi), **Static Ground Truth** (ảnh chuẩn tĩnh) và **Error Map** (bản đồ sai số tuyệt đối). Các vệt sọc cường độ cao xuyên qua nhu mô não và hiện tượng bóng đôi viền xương sọ được triệt tiêu rõ rệt:

![Output test 000 — case 1_1](<Image Report/Output_Result_Image/test_000_1_1.png>)

![Output test 001 — case 1_2](<Image Report/Output_Result_Image/test_001_1_2.png>)

![Output test 002 — case 1_3](<Image Report/Output_Result_Image/test_002_1_3.png>)

![Output test 003 — case 1_4](<Image Report/Output_Result_Image/test_003_1_4.png>)

![Output test 004 — case 1_5](<Image Report/Output_Result_Image/test_004_1_5.png>)

![Output test 005 — case 1_6](<Image Report/Output_Result_Image/test_005_1_6.png>)

![Output test 006 — case 1_7](<Image Report/Output_Result_Image/test_006_1_7.png>)

![Output test 007 — case 1_8](<Image Report/Output_Result_Image/test_007_1_8.png>)

![Output test 008 — case 1_9](<Image Report/Output_Result_Image/test_008_1_9.png>)

![Output test 009 — case 1_10](<Image Report/Output_Result_Image/test_009_1_10.png>)

![Output test 010 — case 1_11](<Image Report/Output_Result_Image/test_010_1_11.png>)

![Output test 011 — case 1_12](<Image Report/Output_Result_Image/test_011_1_12.png>)

---

## 8. Đánh giá Tương thích & Giải pháp Tối ưu Tích hợp với Block 3 và Block 4

Trong kiến trúc tổng thể của đồ án, đầu ra của **Block 2** được truyền trực tiếp sang **Block 3** (phân loại 5 thể xuất huyết bằng `ResNet-34 + Bi-GRU` và phân đoạn mặt nạ 3D bằng `scSE Attention U-Net` trên ảnh 3 cửa sổ CT độ phân giải gốc `512 × 512`) và **Block 4** (gom cụm liên thông 3D 26 hướng, lọc ngưỡng cứng `40–80 HU` để tính thể tích `mL`, và đăng ký không gian sang chuẩn `MNI152` đối chiếu *Harvard-Oxford Brain Atlas*).

### 8.1. Giá trị hỗ trợ của Block 2 cho các phân hệ phía sau

1. **Chặn báo động giả (*False Positives*) cho Block 3 & Block 4:** Block 3 sử dụng `Focal Tversky Loss` ($\alpha = 0.7$) rất nhạy với các vùng tăng đậm độ, còn Block 4 lọc cứng dải `40–80 HU` để tách ổ máu tụ. Vệt nhiễu chuyển động từ xương sọ thường tạo ra các dải sọc trong nhu mô não có đậm độ đúng `40–80 HU`. Việc Block 2 kéo sai số vùng não từ `29.38 HU` xuống `7.25 HU` giúp ngăn chặn tình trạng khoanh nhầm vệt nhiễu thành xuất huyết dưới nhện (SAH) hoặc tính sai thể tích máu tụ.
2. **Bảo toàn tính liên tục trục $Z$ và đường viền sọ:** Nhờ cơ chế hòa trộn khối 3D chồng lấn thay vì xử lý rời rạc từng lát 2D, các lát cắt đầu ra giữ được tính nhất quán không gian dọc trục $Z$ cho mạng chuỗi `Bi-GRU` (Block 3) và thuật toán liên thông 3D (Block 4), đồng thời khôi phục viền xương sọ sắc nét giúp bước đăng ký không gian `MNI152` (`3.47 giây/ca` ở Block 4) hội tụ chính xác.

### 8.2. Phương án tối ưu đầu ra để không làm suy giảm độ phân giải `512 × 512` của Block 3 & Block 4

Một thách thức kỹ thuật quan trọng là Block 3 yêu cầu giữ nguyên độ phân giải gốc **`512 × 512`** vì các dải xuất huyết dưới nhện (*sulcal SAH*) chỉ dày **1–2 pixels**; nếu xuất trực tiếp ảnh đã qua chu trình nén `512 → ~256` rồi phóng to ngược `~256 → 512` bằng nội suy tuyến tính, đường biên tổn thương siêu mảnh có thể bị làm mềm nhẹ và đỉnh cường độ HU bị kéo giảm xuống dưới ngưỡng lọc `40 HU` của Block 4.

Để khắc phục triệt để hiện tượng làm mượt này khi bàn giao dữ liệu sang Block 3 và Block 4, pipeline tích hợp áp dụng **3 giải pháp tối ưu**:

1. **Trừ phần dư xảo ảnh (*Residual Artifact Subtraction*) tại độ phân giải gốc `512 × 512`:**
   * Thay vì nội suy ngược trực tiếp ảnh sạch dự đoán $\hat{I}_{\text{clean}}^{(256)}$ lên `512`, hệ thống trích xuất **riêng bản đồ vệt nhiễu chuyển động** trên lưới tính toán:
     $$\Delta_{\text{artifact}}^{(256)} = I_{\text{motion}}^{(256)} - \hat{I}_{\text{clean}}^{(256)}$$
   * Chỉ phóng to riêng bản đồ nhiễu tần số thấp/trung bình $\Delta_{\text{artifact}}^{(256)}$ lên kích thước gốc `512 × 512 × Z` rồi trừ trực tiếp khỏi ảnh đầu vào nguyên bản:
     $$\hat{I}_{\text{clean}}^{(512)} = I_{\text{motion}}^{(512)} - \text{Zoom}_{256 \to 512}\!\left(\Delta_{\text{artifact}}^{(256)}\right)$$
   * Kỹ thuật này vừa xóa sạch vệt sọc chuyển động, vừa **giữ nguyên 100% chi tiết tần số cao gốc `512 × 512`** (ranh giới dải máu SAH 1–2 pixel, đường nứt bản sọ và đậm độ máu tụ chuẩn `~54.7 HU`).
2. **Tuân thủ nghiêm ngặt Hợp đồng Dữ liệu NIfTI (Data Contract):**
   * Xuất tệp `denoised_ct.nii.gz` ở kiểu `float32` theo đúng thang **Hounsfield Unit (HU) gốc** (tuyệt đối không xuất ảnh đã chuẩn hóa $[-1, 1]$), giúp Block 3 cắt chính xác 3 cửa sổ (`Brain [0, 80]`, `Subdural [-20, 180]`, `Bone [-800, 2000] HU`) và Block 4 lọc chuẩn dải `40–80 HU`.
   * Sao chép nguyên vẹn `affine` và `header` (`pixdim = [dx, dy, dz]`) từ tệp nguồn sang tệp đầu ra để Block 4 tính thể tích `mL` và khớp atlas MNI152 không bị lệch tọa độ.
3. **Cơ chế kích hoạt có điều kiện (*Motion-Gated Routing*) khi vận hành toàn tuyến:**
   * Vì Block 3 và Block 4 chỉ mất tổng cộng `~7 – 12 giây/ca` trong khi Block 2 mất `~3.5 phút/ca`, hệ thống tích hợp cho phép bật/tắt Block 2 theo chế độ cấp cứu hoặc kích hoạt tự động khi phát hiện dấu hiệu mất nhất quán/nhiễu chuyển động trên phim CT đầu vào, tránh làm biến đổi không cần thiết đối với các ca chụp tĩnh hoàn toàn sạch.

---

## 9. Giới hạn Hiện tại & Hướng Phát triển

* **Hoàn thiện dữ liệu đánh giá:** Benchmark định lượng hiện tổng hợp từ 75/150 ca test (`rank 1` shard); cần ghép đủ 75 ca còn lại của `rank 0` để chốt bảng số liệu toàn tập test.
* **Khoảng cách miền dữ liệu thực tế (*Sim-to-Real Gap*):** Dữ liệu kiểm thử hiện dựa trên mô phỏng vật lý từ bộ INSTANCE 2022; giai đoạn tiếp theo cần đánh giá bổ sung trên các ca CT di động thực tế và kiểm chứng trực tiếp sự cải thiện chỉ số **Dice Score / AUROC** của Block 3 & sai số thể tích của Block 4 trước và sau khi đi qua Block 2.
* **Tốc độ suy luận & Ràng buộc miền chiếu:** Thời gian xử lý hiện tại khoảng 3,5 phút/volume trên GPU T4 với spacing $z = 2.5\text{ mm}$; có thể rút ngắn xuống dưới 30 giây bằng cách giảm số bước lấy mẫu xuống 8–10 bước hoặc dùng kỹ thuật chưng cất nhất quán (*Consistency Distillation*), đồng thời nghiên cứu bổ sung tầng bảo toàn dữ liệu chiếu (*Data Consistency*) nếu tiếp cận được sinogram gốc.

---

## 10. Tài liệu Tham khảo & Mã nguồn Dự án

1. Chen, Z. et al. (2025). *Portable head CT motion artifact correction via diffusion-based generative model*. **Computerized Medical Imaging and Graphics**, 119, 102478. [PDF baseline](<Portable head CT motion artifact correction.pdf>).
2. Karras, T., Aittala, A., Aila, T., & Laine, S. (2022). *Elucidating the design space of diffusion-based generative models*. **NeurIPS 2022**.
3. Li, X. et al. (2023). *The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge*. **Medical Image Analysis**, Elsevier.

**Tệp mã nguồn & Dữ liệu thực nghiệm liên quan:** [modal_ct_motion_sim_2.py](<modal_ct_motion_sim_2.py>), [brain-noise-gen.ipynb](<brain-noise-gen.ipynb>), [training-diffusion-brainct.ipynb](<training-diffusion-brainct.ipynb>), [benchmark-diffusion-model.ipynb](<benchmark-diffusion-model.ipynb>), [metrics.csv](<Benchmark/metrics.csv>), [Result_Test_Set.csv](<Benchmark/Result_Test_Set.csv>), [ct_motion_artifact_simulator.py](<ct_motion_artifact_simulator.py>).