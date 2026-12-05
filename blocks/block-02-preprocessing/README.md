# BÁO CÁO KỸ THUẬT — BLOCK 2

## Khử artefact chuyển động trên CT sọ não 3D bằng Conditional Elucidated Diffusion Model (HM-EDM)

**Đồ án:** *A VLM-Based System for Intracranial Hemorrhage Assessment on Brain CT*  
**Phân hệ:** Block 2 — CT Motion Artifact Correction / Image Restoration  
**Ngày cập nhật:** 07/12/2026  
**Phương pháp nền tảng:** Chen et al., *Portable head CT motion artifact correction via diffusion-based generative model*, 2025.

> **Tóm tắt vai trò:** Block 2 nhận volume CT sọ não 3D có artefact chuyển động và tạo volume CT đã hiệu chỉnh. Block 2 không phát hiện, phân loại hoặc phân đoạn xuất huyết. Đầu ra phải được trả về đúng lưới NIfTI của ca đầu vào để Block 3 có thể tiếp tục xử lý ảnh 512 × 512 và Block 4 có thể đối chiếu CT với mask theo từng voxel.
>
> **Nguyên tắc tích hợp:** Khôi phục `shape`, `spacing`, `orientation` và `affine` của volume là yêu cầu bắt buộc, nhưng không đồng nghĩa với khôi phục hoàn toàn chi tiết ảnh đã mất khi downsample. Mọi đánh đổi do resampling và histogram equalization phải được đánh giá bằng benchmark, không được xem là đã bảo toàn 100% thông tin ảnh.

---

## 1. Tổng quan hệ thống và phạm vi Block 2

### 1.1. Mục tiêu

Block 2 là phân hệ tiền xử lý và phục hồi ảnh trong pipeline phân tích xuất huyết não. Nhiệm vụ chính là giảm các artefact sinh ra khi bệnh nhân cử động đầu trong quá trình thu nhận CT, ví dụ:

- **Blur:** biên hộp sọ và cấu trúc nhu mô bị nhòe.
- **Streaking:** các vệt sáng/tối kéo dài qua ảnh, có thể chồng lấp lên vùng có đậm độ tương tự máu tụ.
- **Double skull:** xuất hiện bóng đôi hoặc nhiều đường viền hộp sọ do vị trí đầu thay đổi giữa các lần chiếu.
- **Shading:** biến thiên cường độ nền không đồng nhất trên một vùng ảnh.

Block 2 thực hiện hiệu chỉnh trong **image domain** bằng mô hình diffusion có điều kiện. Vì vậy, hệ thống làm việc trên volume CT đã tái tạo, không yêu cầu truy cập raw projection data hoặc sinogram ở thời điểm inference.

### 1.2. Ranh giới trách nhiệm

| Phân hệ | Trách nhiệm | Đầu vào | Đầu ra chính |
|---|---|---|---|
| **Block 2 — Image Restoration** | Khử artefact chuyển động, chuẩn hóa dữ liệu phục vụ mô hình và hoàn trả CT về lưới gốc | CT 3D `.nii.gz` có thể bị motion artifact | CT 3D đã hiệu chỉnh, cường độ HU và hình học không gian được đồng bộ với input |
| **Block 3 — Deep Learning** | Phát hiện ICH, phân loại 5 thể xuất huyết và phân đoạn vùng tổn thương | CT sau Block 2 | `findings.json`, xác suất các thể xuất huyết và mask NIfTI |
| **Block 4 — Quantification & Localization** | Định lượng thể tích, phân tách ổ tổn thương, thống kê HU và định vị giải phẫu bằng atlas | CT sau Block 2 + mask từ Block 3 | Thể tích (mL), số ổ, HU, tỷ lệ vùng giải phẫu |

Block 2 **không** tạo `mask_ich.nii.gz`, không gán nhãn IPH/IVH/SAH/EDH/SDH và không đăng ký ảnh sang MNI152. Những tác vụ đó thuộc các block sau.

### 1.3. Luồng dữ liệu tổng thể

```mermaid
flowchart TD
    A[NCCT 3D gốc .nii.gz] --> B[Block 2: Kiểm tra HU và NIfTI geometry]
    B --> C[Resample sang lưới tính toán]
    C --> D[Conditional 3D EDM: Motion CT làm điều kiện]
    D --> E[Sliding-window inference + overlap blending]
    E --> F[Inverse resampling về lưới native]
    F --> G[CT đã hiệu chỉnh .nii.gz]
    G --> H[Block 3: Classification + Segmentation]
    H --> I[findings.json + mask NIfTI]
    G --> J[Block 4: CT + mask đồng không gian]
    I --> J
    J --> K[Thể tích + HU + phân cụm + atlas localization]
```

---

## 2. Dataset và cách xây dựng dữ liệu huấn luyện

### 2.1. Dataset nguồn: INSTANCE 2022

Project sử dụng **100 volume CT sọ não sạch thuộc tập public training của INSTANCE** làm ảnh tham chiếu cho mô phỏng chuyển động. Dữ liệu được lưu ở định dạng NIfTI nén (`.nii.gz`). Các mask/nhãn xuất huyết đi kèm dataset không được dùng làm target của mô hình khử motion trong Block 2.

Các đặc điểm cần lưu ý khi đọc dataset:

| Thuộc tính | Đặc điểm dữ liệu nguồn / ghi nhận trong trao đổi dự án | Ý nghĩa đối với Block 2 |
|---|---|---|
| Số volume nguồn | 100 ca public training | Mỗi ca là một bệnh nhân/nguồn độc lập để chia train, validation và test |
| Kích thước mặt phẳng axial | Thường là 512 × 512 pixels | Đây là ma trận ảnh gốc; không phải kích thước patch đưa vào diffusion |
| Số lát cắt Z | Thay đổi theo bệnh nhân; thường khoảng vài chục lát | Không được giả định mọi ca có cùng số lát cắt |
| In-plane spacing | Xấp xỉ 0.42–0.50 mm theo mô tả dataset | Phải đọc spacing thực tế của từng file từ NIfTI header |
| Slice spacing / thickness | Thường khoảng 4.5–5.0 mm theo mô tả dataset được dùng trong project | Khác đáng kể so với dữ liệu lát mỏng trong paper; nội suy về 2.5 mm không tạo thêm thông tin giải phẫu mới |
| Cường độ | CT theo thang Hounsfield Unit (HU), với điều kiện dữ liệu đã được giải mã đúng | Cần kiểm tra slope/intercept và convention của nguồn trước khi xử lý |
| Nhãn xuất huyết | Có nhãn/mask của dataset | Không phải target phục hồi ảnh; chỉ có thể được dùng ở khâu đánh giá downstream nếu cùng không gian |

**Lưu ý về NIfTI:** `shape` chỉ cho biết số voxel theo các trục mảng. `spacing` cho biết khoảng cách vật lý giữa các voxel (mm), còn `affine` ánh xạ tọa độ voxel sang tọa độ thế giới. Không được suy luận orientation chỉ từ `shape = 512 × 512 × Z`.

### 2.2. Tạo cặp ảnh clean–motion

Conditional diffusion cần cặp ảnh cùng bệnh nhân:

- `x_clean`: volume CT tham chiếu không có artefact mô phỏng, đóng vai trò ground truth.
- `m_motion`: volume CT được tái tạo sau khi mô phỏng chuyển động, dùng làm điều kiện (condition) cho mô hình.

Với mỗi volume sạch, project tạo **15 biến thể motion**:

\[
100\ \text{volumes sạch} \times 15\ \text{biến thể/volume}
= 1.500\ \text{volume motion}
\]

Tổng số cặp học là 1.500 cặp `(m_motion, x_clean)`.

### 2.3. Chia tập dữ liệu

Việc chia tập được thực hiện ở cấp **volume nguồn/bệnh nhân**, trước khi sử dụng 15 biến thể. Điều này ngăn các biến thể motion của cùng một CT xuất hiện ở cả train và test.

| Split | Volume sạch nguồn | Biến thể motion mỗi nguồn | Số cặp |
|---|---:|---:|---:|
| Train | 80 | 15 | 1.200 |
| Validation | 10 | 15 | 150 |
| Test | 10 | 15 | 150 |
| **Tổng** | **100** | **15** | **1.500** |

Cấu hình generator ghi nhận `split_seed = 2026`; seed mô phỏng được dẫn xuất từ `base_seed = 20261129`, mã volume và `sim_id`. Split manifest được lưu trên Google Drive theo mô tả dự án; khi tái lập thí nghiệm cần lưu cùng mã nguồn để xác nhận chính xác mapping của từng ca.

### 2.4. Thời gian sinh dữ liệu

| Giai đoạn | Quy mô | Phần cứng | Thời gian wall-clock ghi nhận |
|---|---:|---|---:|
| Sinh 90 volume nguồn đầu | 1.350 biến thể motion | 5 GPU NVIDIA L4 | 14 giờ |
| Sinh 10 volume nguồn còn lại | 150 biến thể motion | 2 GPU NVIDIA T4 trên Kaggle | 12 giờ |
| **Tổng** | **100 volume sạch + 1.500 volume motion** | Hai giai đoạn | **26 giờ** |

Không sử dụng con số “40 phút/case” để suy ra thời gian trung bình vì log hiện có chưa xác định rõ `case` là một volume nguồn hay một biến thể motion.

---

## 3. Cơ sở phương pháp: CT motion artifact và HM-EDM

### 3.1. Vì sao chuyển động tạo artefact?

Trong CT, máy ghi nhận nhiều phép chiếu X-ray ở các góc khác nhau rồi tái tạo thành ảnh. Sau biến đổi log, phép đo lý tưởng trên một tia có dạng:

\[
p = -\ln(I/I_0) = \int_{\text{ray}} \mu(s)\,ds
\]

Trong đó:

- `I₀`: cường độ tia X trước khi đi qua cơ thể.
- `I`: cường độ tia sau suy giảm.
- `μ(s)`: hệ số suy giảm tuyến tính tại vị trí `s` trên đường tia.
- `p`: phép đo chiếu sau biến đổi log.

Đơn vị Hounsfield được định nghĩa theo hệ số suy giảm tương đối với nước:

\[
HU = 1000\,\frac{\mu_{tissue}-\mu_{water}}{\mu_{water}}
\]

Các góc chiếu tạo thành dữ liệu chiếu (sinogram). Thuật toán Filtered Back-Projection (FBP) lọc dữ liệu chiếu rồi chiếu ngược để tạo ảnh CT.

Khi bệnh nhân chuyển động trong lúc thu nhận, các góc chiếu không còn mô tả cùng một vị trí giải phẫu. Giả định vật thể đứng yên của thuật toán tái tạo bị vi phạm, làm xuất hiện blur, streaking, double skull hoặc shading.

### 3.2. Paper nền tảng

Project kế thừa hướng tiếp cận từ bài báo:

**Chen, Z. et al. (2025). “Portable head CT motion artifact correction via diffusion-based generative model.” _Computerized Medical Imaging and Graphics_, 119, 102478. DOI: [10.1016/j.compmedimag.2024.102478](https://doi.org/10.1016/j.compmedimag.2024.102478).**

Bài báo đề xuất **HeadMotion-Elucidated Diffusion Model (HM-EDM)**: xem khử motion là bài toán sinh ảnh có điều kiện, trong đó ảnh motion-corrupted là condition và ảnh motion-free là đích khôi phục. Các thành phần quan trọng gồm histogram equalization, EDM và huấn luyện theo patch 3D để giảm áp lực VRAM.

### 3.3. Paper baseline và cấu hình project

| Thành phần | Paper HM-EDM | Project Block 2 | Ghi chú |
|---|---|---|---|
| Dataset clean | 100 CT cố định thu tại MGH | 100 CT INSTANCE public training | Khác cohort, thiết bị và đặc điểm spacing; không xem là cùng benchmark |
| Chia dữ liệu theo nguồn | 80 train/validation, 20 test | 80 train, 10 validation, 10 test | Project tách validation riêng |
| Số biến thể motion/volume | 15 | 15 | Cùng số lượng biến thể |
| Projection views | 1.440 views/vòng | 1.400 views/vòng | Project điều chỉnh cấu hình mô phỏng |
| Coverage mô phỏng | Gantry z-coverage xấp xỉ 1 cm | Slab 10 mm | Cùng ý tưởng coverage giới hạn theo trục Z |
| Motion trajectory | B-spline, 5 control points | 5 control points, cubic Hermite interpolation | Khác hàm nội suy |
| Training patch | 128 × 128 × 50 | 96 × 96 × 48 | Patch project nhỏ hơn để phù hợp GPU khả dụng |
| Sampling | 50 bước | Heun, 18 bước | Cấu hình sampler đã thay đổi |
| Phần cứng tham chiếu | 1 NVIDIA A100 40 GB | 2 NVIDIA T4 trong các phiên Kaggle | DDP không cộng gộp VRAM thành một GPU duy nhất |
| Precision | Theo thiết lập paper | AMP FP16, trọng số FP32 | Mixed precision để giảm bộ nhớ |
| Mô phỏng | Multi-slice fan-beam, distance-driven projector, FBP | Fan-beam, distance-driven projector, FBP | Project giữ hướng mô phỏng projection-domain |

Do khác dataset, spacing, mô phỏng và cấu hình huấn luyện, kết quả của project không nên được so sánh trực tiếp với paper như thể chúng được chạy trên cùng một benchmark.

---

## 4. Pipeline mô phỏng chuyển động 3D

Notebook [brain-noise-gen.ipynb](<brain-noise-gen.ipynb>) tạo ảnh motion qua mô phỏng phép chiếu và tái tạo CT; đây không phải thao tác cộng Gaussian noise trực tiếp lên ảnh clean.

### 4.1. Các bước mô phỏng

1. Đọc volume CT clean từ INSTANCE và kiểm tra dữ liệu NIfTI.
2. Resample/chuẩn hóa volume cho geometry của bộ mô phỏng; đưa mặt phẳng axial về grid 256 × 256 và chuẩn bị slab theo trục Z.
3. Tạo nhánh tham chiếu tĩnh bằng phép chiếu và FBP.
4. Với mỗi biến thể motion, tạo trajectory theo từng gantry rotation và slab.
5. Trajectory có 5 control points cho 6 bậc tự do: tịnh tiến `Tx, Ty, Tz` và xoay `Rx, Ry, Rz`.
6. Nội suy trajectory bằng cubic Hermite spline.
7. Áp transform, forward-project bằng fan-beam distance-driven projector, tái tạo slab bằng FBP rồi ghép các slab theo trục Z.
8. Lưu volume motion cùng metadata/trajectory để có thể truy vết và tái tạo lại thí nghiệm.

Rotation đầu và cuối được giữ tĩnh; các rotation ở giữa có xác suất chuyển động. Với rotation được chọn để mô phỏng motion, transform được áp theo block 28 views tại thời điểm cuối block. Đây là xấp xỉ theo block, không phải một transform mới độc lập tại từng projection view.

### 4.2. Thông số mô phỏng

| Tham số | Giá trị project | Giải thích |
|---|---:|---|
| Geometry | Fan-beam | Hình học chùm tia quạt, mô phỏng hệ thống CT dạng fan-beam |
| Slab coverage | 10 mm | Độ phủ theo trục Z của một lần gantry rotation/slab |
| Views | 1.400 mỗi vòng | Số góc chiếu dùng để tái tạo một vòng quay mô phỏng |
| Rotation duration | 500 ms | Thời gian một gantry rotation trong cấu hình mô phỏng |
| Views/block | 28 | Số projection view trong một block xử lý motion |
| Control points | 5 | Số điểm điều khiển trajectory theo thời gian |
| Interpolation | Cubic Hermite spline | Nội suy đường chuyển động liên tục giữa các control points |
| Simulation grid | 1 × 1 × 1 mm; XY = 256 × 256 | Lưới của nhánh tạo dữ liệu motion; không phải kích thước CT gốc bàn giao downstream |
| Padding nền | −1000 HU | Giá trị không khí dùng cho vùng được pad ngoài cơ thể |
| HU clipping trong mô phỏng | −800 đến 1500 HU | Khoảng clipping tại bước mô phỏng theo cấu hình generator |
| `motion_freq` | 0,5 | Xác suất rotation giữa được chọn để có chuyển động |
| `severe_freq` | 0,5 | Xác suất chọn mức severe trong các rotation có motion |
| `double_skull_freq` | 0,25 | Xác suất kích hoạt nhánh mô phỏng double-skull |
| `change_direction_limit` | 2 | Giới hạn số lần đổi hướng theo cấu hình generator |

### 4.3. Biên độ chuyển động

| Nhóm chuyển động | Mức | Cấu hình amplitude/displacement tối đa được ghi nhận |
|---|---|---|
| Tịnh tiến XY | Mild | 5 mm / 3 mm |
| Tịnh tiến XY | Severe | 10 mm / 6 mm |
| Tịnh tiến Z | Mild | 2 mm / 1 mm |
| Tịnh tiến Z | Severe | 3 mm / 1,5 mm |
| Xoay thông thường | Mild/Severe theo cấu hình | Giới hạn góc 5° / 3° |
| Double-skull | Nhánh đặc biệt | `Ty` 12/8 mm, `Tx` 5/3 mm, `Tz` 1/0,5 mm và xoay 3°/1° |

Các cặp giá trị trên được giữ theo cách ghi cấu hình của generator (amplitude/displacement). Khi công bố lại kết quả hoặc thay đổi generator, nên đối chiếu trực tiếp tên biến trong code để tránh diễn giải nhầm hai đại lượng này.

### 4.4. Hình minh họa các dạng artefact

Các hình dưới đây được giữ theo đúng đường dẫn ảnh trong report gốc. Một số ảnh có tên “Brain” nhưng là ảnh minh họa dạng artefact ở vùng mặt hoặc thân mình; chúng chỉ minh họa hình thái artefact, không phải kết quả test CT sọ não.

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

## 5. Không gian ảnh, resampling và cách bàn giao cho Block 3/4

Đây là phần quan trọng nhất đối với tính tương thích của toàn bộ hệ thống. Cần phân biệt **lưới ảnh gốc**, **lưới mô phỏng motion** và **lưới tính toán của mô hình diffusion**. Các kích thước 256 × 256 và 512 × 512 không mô tả cùng một bước xử lý.

### 5.1. Ba lưới không gian khác nhau

| Lưới | Kích thước/spacing | Vai trò | Có phải output cuối cho Block 3/4? |
|---|---|---|---|
| **Native CT grid** | Thường X × Y = 512 × 512, Z thay đổi; spacing lấy từ NIfTI header | Hình học thật của ca CT ban đầu | **Có. Đây là lưới cần hoàn trả** |
| **Motion simulation grid** | XY = 256 × 256, grid 1 × 1 × 1 mm theo cấu hình generator; Z được pad/chia slab | Grid trung gian để tạo phép chiếu và artefact | Không |
| **EDM model grid** | Spacing mục tiêu 1 × 1 × 2,5 mm; inference theo patch 96 × 96 × 48 | Grid chuẩn hóa để train/inference diffusion | Không |

`256 × 256` trong bước mô phỏng không có nghĩa Block 2 xuất CT 256 × 256 cho Block 3. Block 3 hiện xử lý ảnh mặt phẳng 512 × 512; do đó Block 2 phải hoàn trả volume về native grid trước khi bàn giao.

### 5.2. Ý nghĩa spacing [1.0, 1.0, 2.5] mm

Voxel spacing là khoảng cách vật lý giữa hai voxel liền kề theo từng trục, tính bằng millimet. Với quy ước `(dx, dy, dz)`:

- `dx = 1.0 mm`: khoảng cách theo trục X.
- `dy = 1.0 mm`: khoảng cách theo trục Y.
- `dz = 2.5 mm`: khoảng cách giữa các sample theo trục Z sau resampling.

Đây là **voxel spacing của lưới xử lý**, không nên diễn giải đơn giản là độ dày lát cắt vật lý ban đầu của máy chụp. Slice thickness và khoảng cách tâm lát (slice spacing) cũng có thể khác nhau trong dữ liệu nguồn; khi tính hình học phải dùng affine/header và kiểm tra metadata thực tế.

### 5.3. Ví dụ resampling với INSTANCE

Giả sử một ca có:

- Shape gốc: `512 × 512 × 32` voxels.
- Spacing gốc: `[0.45, 0.45, 5.0] mm`.
- Spacing mục tiêu: `[1.0, 1.0, 2.5] mm`.

Số voxel mới có thể ước lượng theo:

\[
N_{new,i} \approx N_{old,i}\frac{s_{old,i}}{s_{target,i}}
\]

Do đó:

\[
N_{x,new} \approx 512\times\frac{0.45}{1.0}\approx 230
\]

\[
N_{y,new} \approx 512\times\frac{0.45}{1.0}\approx 230
\]

\[
N_{z,new} \approx 32\times\frac{5.0}{2.5}=64
\]

Grid xử lý xấp xỉ `230 × 230 × 64`, tùy cách làm tròn, field-of-view, orientation và implementation resampler.

**Điều xảy ra ở trục Z:** từ spacing 5.0 mm sang 2.5 mm làm số sample tăng xấp xỉ gấp đôi. Đây là nội suy để có lưới đồng nhất hơn cho mô hình, không phải thu nhận thêm lát cắt thật. Các lát trung gian được ước lượng từ dữ liệu lân cận; partial-volume effect và giới hạn độ phân giải Z của scan gốc vẫn tồn tại.

**Điều xảy ra ở X/Y:** từ khoảng 0.45 mm sang 1.0 mm làm giảm mật độ sample theo mặt phẳng ngang. Khi resample ngược, số pixel có thể trở lại 512 × 512 nhưng chi tiết tần số cao đã mất do downsampling không thể được khôi phục chỉ bằng nội suy phóng to.

### 5.4. Patch 3D và sliding-window inference

Project dùng patch:

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| Patch size | 96 × 96 × 48 voxels | Kích thước khối 3D mỗi lần đưa vào mạng |
| Spacing | 1 × 1 × 2,5 mm | Lưới vật lý của patch |
| Field of view một patch | 96 × 96 × 120 mm | Kích thước vật lý tương ứng của patch |
| Stride | 48 × 48 × 24 voxels | Bước dịch cửa sổ giữa hai patch kế tiếp |
| Overlap | 50% mỗi chiều | Hai patch liền nhau chồng lấn để hạn chế đường biên ghép |

**Khi training:** lấy crop 3D quanh voxel foreground (theo cấu hình `static_vol > -500 HU`), thay vì ép toàn bộ volume vào một tensor duy nhất. Augmentation trong report hiện tại gồm flip X xác suất 0,5 và xoay bội số 90° trên mặt phẳng axial.

**Khi inference:** dùng sliding window để phủ toàn bộ volume. Các dự đoán ở vùng overlap được hòa trộn theo trọng số không gian (Gaussian weighting theo mô tả pipeline inference), nhằm giảm đường ghép tại biên patch. Cách này khác với việc chia volume thành hai nửa không overlap như một lựa chọn sampling trong paper.

### 5.5. Inverse resampling và giới hạn bảo toàn dữ liệu

Sau inference, volume dự đoán được nội suy trở lại grid gốc của bệnh nhân để phục vụ downstream. Với ảnh CT liên tục, dùng nội suy liên tục (ví dụ linear/trilinear, `order=1` nếu triển khai bằng SciPy); với mask segmentation ở các block sau, phải dùng nearest-neighbor để không tạo ra nhãn trung gian.

Ở bước xuất NIfTI, cần bảo đảm:

1. `output.shape == input.shape`.
2. `output.affine` tương ứng chính xác với grid native của input.
3. `voxel spacing`, orientation, origin và đơn vị không gian được giữ đúng.
4. Cường độ output được đưa về HU và không phải ảnh đã window thành RGB.

**Không được viết rằng nội suy ngược khôi phục 100% chi tiết ảnh gốc.** Nó chỉ đưa kết quả về cùng lưới tọa độ và kích thước. Việc downsample X/Y, nội suy Z và quá trình sinh ảnh của diffusion có thể làm thay đổi biên tổn thương hoặc phân bố HU. Đây là rủi ro phải được đo bằng phantom/paired test và đánh giá downstream.

> **Về Residual Artifact Subtraction:** Ý tưởng giữ ảnh native-resolution rồi chỉ trừ residual artefact nội suy từ lưới model là một hướng thử nghiệm có thể nghiên cứu. Tuy nhiên, đây không được xem là tính năng đã hoàn thành hoặc đã chứng minh trong kết quả hiện tại. Không đưa claim “giữ nguyên 100% chi tiết tần số cao” vào kết luận cho đến khi có implementation, kiểm thử và benchmark riêng.

---

## 6. Tiền xử lý cường độ và quản lý đơn vị HU

### 6.1. Kiểm tra HU đầu vào

Pipeline hiện đọc NIfTI và giả định cường độ voxel đã ở thang HU. Notebook hiện tại không thực hiện DICOM `Rescale Slope`/`Rescale Intercept` ở bước đọc NIfTI.

Vì vậy, trước khi chạy Block 2 cần xác minh:

- Dữ liệu `.nii.gz` đã được chuyển đổi về HU hay chưa.
- `scl_slope` và `scl_inter` trong NIfTI header có ý nghĩa gì đối với file cụ thể.
- Thư viện đọc NIfTI đang trả về voxel value đã scale hay chưa.
- Không áp dụng slope/intercept hai lần.

Nếu đầu vào chưa phải HU, phải chuyển về HU một lần ở bước chuẩn hóa nguồn; không được diễn giải MAE theo HU khi intensity convention chưa được xác nhận.

### 6.2. Global histogram equalization bằng CDF LUT

Project dùng global HU cumulative distribution function lookup table (CDF LUT) để giảm chênh lệch dải cường độ giữa nhu mô não và xương sọ.

| Tham số | Giá trị | Giải thích |
|---|---:|---|
| HU range | −1000 đến 2000 HU | Khoảng cường độ được dùng để lập LUT |
| Number of bins | 6.000 | Số bin lượng tử hóa trong bảng ánh xạ |
| LUT source | Tối đa 40 volume static train | Chỉ dùng dữ liệu train để tránh leakage từ validation/test |
| Background exclusion | Voxel ≤ −990 HU | Loại phần lớn vùng không khí nền ra khỏi ước lượng CDF |
| Model intensity range | [−1, 1] | Khoảng số sau ánh xạ để đưa vào mạng |
| Inverse LUT | Có | Ánh xạ kết quả dự đoán ngược về thang HU xấp xỉ |

`6000 bins` trên khoảng 3000 HU tương ứng độ rộng bin trung bình khoảng 0,5 HU. Do đó inverse LUT là ánh xạ số có độ phân giải hữu hạn; không nên khẳng định mọi giá trị HU được khôi phục tuyệt đối chính xác. Sai khác được theo dõi thông qua các metric HU trên validation/test.

### 6.3. Phân biệt HU clipping và histogram equalization

Hai thao tác này diễn ra ở những ngữ cảnh khác nhau:

- **HU clipping −800…1500 HU:** giới hạn cường độ trong nhánh mô phỏng dữ liệu theo cấu hình generator.
- **CDF LUT −1000…2000 HU:** ánh xạ intensity cho dữ liệu đầu vào mô hình.

Không được đồng nhất hai khoảng này. Output cuối phải được inverse-map về HU, không bàn giao ảnh đã normalize về `[-1,1]` cho Block 3 hoặc Block 4.

### 6.4. Không thực hiện CT windowing tại Block 2

Block 3 tạo pseudo-RGB từ HU với ba cửa sổ CT theo report của nhóm:

- Brain Window: Level 40, Width 80.
- Subdural Window: Level 80, Width 200.
- Bone Window: Level 600, Width 2800.

Vì vậy Block 2 phải bàn giao **volume CT một kênh ở HU**, không xuất pseudo-RGB hoặc ảnh đã window. Cách này giúp Block 3 chủ động tạo ba kênh theo đúng cấu hình huấn luyện và giữ Block 4 có thể đọc HU để thống kê.

![Histogram gốc, histogram equalized và hàm ánh xạ](<Image Report/Histogram_Equalize_Graph.png>)

---

## 7. Kiến trúc Conditional EDM 3D

### 7.1. Bài toán học có điều kiện

Mô hình học phân phối ảnh clean khi biết ảnh motion-corrupted:

\[
p(x_{clean}\mid m_{motion})
\]

Trong đó:

- `x_clean`: patch CT tham chiếu sạch.
- `m_motion`: patch CT bị artefact, đóng vai trò điều kiện.
- `x_σ`: patch clean được thêm Gaussian noise ở mức `σ` trong quá trình training.

Mạng denoiser nhận `x_σ` cùng motion condition và dự đoán ảnh sạch. Đây là conditional image restoration, không phải classifier hoặc segmentation network.

### 7.2. Thành phần kiến trúc

Mô hình project là **conditional EDM 3D U-Net**, gồm:

- Residual blocks để học ánh xạ sâu và truyền đặc trưng qua các tầng.
- Group Normalization để chuẩn hóa feature map theo nhóm kênh.
- SiLU activation.
- Sinusoidal noise-level embedding để đưa mức nhiễu `σ` vào mạng.
- Self-attention ở bottleneck để mô hình hóa quan hệ xa trong feature 3D.
- Hai kênh đầu vào theo cấu hình hiện tại: noisy diffusion sample và motion condition; một kênh đầu ra là CT clean dự đoán.

### 7.3. Cấu hình model

| Tham số | Giá trị project | Ý nghĩa |
|---|---|---|
| Channels theo stage | 32, 64, 128, 128 | Số feature channel ở từng mức phân giải |
| Residual blocks/stage | 2 | Số residual block mỗi stage |
| Input channels | 2 | Diffusion state và motion condition |
| Output channels | 1 | Một volume CT dự đoán |
| Tổng parameters | 16.387.073 (~16,39 triệu) | Số tham số của cấu hình hiện tại |
| Optimizer | AdamW | Tối ưu trọng số có weight decay tách biệt |
| Learning rate | 1e−4 | Bước học ban đầu |
| Weight decay | 1e−4 | Regularization cho trọng số |
| Gradient clipping | 1.0 | Giới hạn norm gradient để ổn định training |
| EMA decay | 0,9995 | Hệ số cập nhật Exponential Moving Average |

### 7.4. Mixed precision trên GPU T4

Project dùng **PyTorch AMP autocast FP16** kết hợp `GradScaler` trong training. Đây là mixed precision, không phải chuyển toàn bộ mô hình sang FP16:

- Trọng số và trạng thái optimizer vẫn ở FP32.
- Các phép toán phù hợp được autocast sang FP16 để giảm bộ nhớ activation và tăng thông lượng.
- `GradScaler` giảm nguy cơ gradient bị underflow trong backward pass.
- DDP chia batch giữa các GPU; mỗi T4 vẫn có VRAM độc lập, không cộng gộp thành một không gian bộ nhớ GPU duy nhất.

| Tham số | Giá trị |
|---|---:|
| GPU | 2 × NVIDIA T4 |
| Batch/GPU | 2 patches |
| Số GPU | 2 |
| Global batch | 4 patches/update |
| Precision | AMP FP16; weights FP32 |
| Gradient scaler | Bật trong training |

### 7.5. Noise schedule và weighted loss

Theo cấu hình hiện tại:

\[
\ln\sigma \sim \mathcal{N}(-1.2, 1.2^2)
\]

Tương đương lấy `z ~ N(0,1)` rồi:

\[
\sigma = \exp(1.2z - 1.2)
\]

Noisy training sample được tạo bởi:

\[
y = x_0 + \sigma\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I)
\]

Trong đó `x₀` là patch clean và `ε` là Gaussian noise. Noise level `σ` thay đổi giữa các iteration để mạng học khôi phục ảnh ở nhiều mức nhiễu.

Weighted MSE sử dụng:

\[
w(\sigma)=\frac{\sigma^2+\sigma_{data}^2}{(\sigma\,\sigma_{data})^2}
\]

với `sigma_data = 0.5`. Trọng số này điều chỉnh đóng góp của các mức noise khác nhau vào loss.

### 7.6. Sampling bằng Heun solver

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| Sampler | Heun | Bộ giải số bậc hai cho reverse diffusion trajectory |
| Sampling steps | 18 | Số bước lịch noise |
| `sigma_min` | 0,002 | Mức noise cuối |
| `sigma_max` | 80 | Mức noise khởi đầu tối đa |
| `rho` | 7 | Tham số điều khiển phân bố noise schedule |
| EMA checkpoint | decay 0,9995 | Trọng số trung bình được dùng để ổn định inference |

Một bước Heun có thể cần đánh giá mô hình hai lần; do đó 18 bước sampling có thể dẫn tới tối đa khoảng 35 lần gọi denoiser cho một patch (tùy xử lý bước cuối). Vì vậy inference cả volume gồm nhiều patch sẽ tốn thời gian đáng kể hơn một lần forward U-Net.

### 7.7. Pipeline huấn luyện — Diffusion Forward

Hình **Diffusion Forward** mô tả nhánh training: patch clean được thêm Gaussian noise theo mức `σ`; patch motion đóng vai trò điều kiện; mạng học dự đoán ảnh clean bằng weighted loss. Kích thước patch trong project là 96 × 96 × 48, khác patch 128 × 128 × 50 của paper.

![Pipeline huấn luyện Diffusion Forward](<Image Report/Diffusion_Forward_process_Pipeline_Images.png>)

### 7.8. Pipeline inference — Diffusion Reverse

Hình **Diffusion Reverse** mô tả nhánh inference: bắt đầu từ noise, dùng ảnh motion làm condition, lần lượt khử noise qua Heun sampler, xử lý các patch chồng lấn rồi ghép kết quả thành volume. Cấu hình project: patch 96 × 96 × 48, stride 48 × 48 × 24, batch 4 patches và Heun 18 bước.

![Pipeline chạy thực tế Diffusion Reverse](<Image Report/Diffusion_Reverse_process_Pipeline_Images.png>)

---

## 8. Hợp đồng dữ liệu đầu vào/đầu ra và tích hợp downstream

### 8.1. Input contract của Block 2

| Field | Yêu cầu |
|---|---|
| File | NIfTI `.nii.gz` |
| Nội dung | NCCT sọ não 3D có thể chứa motion artefact |
| Shape | Đọc từ file; thường là 512 × 512 × Z nhưng không hardcode Z |
| Intensity | HU đã được xác nhận convention |
| Geometry | NIfTI affine, spacing, orientation và units hợp lệ |
| Pairing khi train | Motion volume và static target của cùng volume nguồn |

### 8.2. Output contract của Block 2

**Đầu ra chính:** một volume CT 3D đã hiệu chỉnh, được lưu ở định dạng `.nii.gz` và trả về native grid của ca input.

| Field | Yêu cầu bàn giao |
|---|---|
| File đề xuất | `ct_corrected.nii.gz` |
| Shape | Bằng shape của CT input |
| Affine | Đồng nhất với affine native của CT input (sai số số học trong tolerance đã quy định) |
| Spacing | Giữ spacing gốc theo NIfTI header |
| Orientation / origin | Không thay đổi hệ tọa độ bệnh nhân |
| Intensity | HU sau inverse LUT; không phải `[-1,1]` |
| Data type | Kiểu số thực hoặc kiểu phù hợp để giữ giá trị HU; tránh ép kiểu làm mất độ chính xác không cần thiết |
| Segmentation mask | **Không có** — Block 2 không tạo mask |
| Classification findings | **Không có** — Block 2 không phân loại xuất huyết |

Có thể lưu thêm metadata cho kiểm thử và truy vết:

```json
{
  "schema_version": "1.0",
  "case_id": "<case_id>",
  "input_file": "ct_input.nii.gz",
  "output_file": "ct_corrected.nii.gz",
  "intensity_unit": "HU",
  "output_space": "native_input_grid",
  "shape_xyz": [512, 512, "Z_original"],
  "spacing_mm_xyz": ["dx", "dy", "dz"],
  "affine_matches_input": true,
  "model": "conditional_edm_3d",
  "model_resampling_spacing_mm": [1.0, 1.0, 2.5],
  "patch_size": [96, 96, 48],
  "sampling": "Heun",
  "sampling_steps": 18
}
```

Đây là **schema đề xuất cho giao tiếp giữa các block**, không khẳng định JSON này đã được code hiện tại xuất tự động.

### 8.3. Yêu cầu đối với Block 3

Theo report Block 3, hệ thống downstream:

- Đọc ảnh CT theo lát cắt 512 × 512.
- Tạo pseudo-RGB từ ba CT windows: Brain, Subdural và Bone.
- Dùng ResNet-34 + Bi-GRU cho classification đa nhãn.
- Dùng scSE Attention U-Net cho segmentation.
- Xuất `findings.json` và `mask_ich.nii.gz`.

Do đó Block 2 phải bàn giao CT sau hiệu chỉnh với `X × Y = 512 × 512` và số lát `Z` như ảnh native, cùng geometry/header tương ứng. Không bàn giao trực tiếp tensor 256 × 256 của nhánh mô phỏng hoặc patch 96 × 96 × 48 của diffusion.

**Cảnh báo domain shift:** Block 3 đang được huấn luyện trên ảnh 512 × 512 và đặc trưng CT gốc. Ảnh sau Block 2 có thể đã chịu downsampling/interpolation và sinh ảnh từ diffusion; vì vậy nên đánh giá Block 3 trên cả CT gốc và CT đã hiệu chỉnh, hoặc bổ sung ảnh đã hiệu chỉnh vào tập train/fine-tune. Không mặc định rằng chỉ khôi phục kích thước 512 × 512 là mô hình Block 3 sẽ thấy dữ liệu giống hệt ảnh gốc.

### 8.4. Yêu cầu đối với Block 4

Block 4 cần tối thiểu:

1. CT đã hiệu chỉnh từ Block 2, ở native patient space và có HU.
2. Mask segmentation từ Block 3, cùng `shape`, `affine`, orientation và spacing với CT.
3. Nhãn loại xuất huyết nếu cần thống kê theo IPH/IVH/SAH/EDH/SDH.

Thể tích vật lý phải tính trên **native patient grid**:

\[
V_{mL}=N_{mask}\times\frac{dx\,dy\,dz}{1000}
\]

Trong đó:

- `N_mask`: số voxel dương tính của mask/ổ xuất huyết.
- `dx, dy, dz`: kích thước voxel theo mm trong native space.
- Chia 1000 để đổi mm³ sang mL.

**Không nên tính thể tích trực tiếp trên mask đã resample vào MNI152 bằng nonlinear registration** nếu chưa hiệu chỉnh biến dạng/Jacobian. Việc định lượng thể tích nên thực hiện trên native grid; việc định vị giải phẫu có thể dùng bản mask/coordinate được biến đổi sang không gian atlas bằng transform phù hợp.

### 8.5. Các điểm giao tiếp cần thống nhất giữa Block 3 và Block 4

| Vấn đề | Trạng thái từ tài liệu hiện có | Yêu cầu thống nhất |
|---|---|---|
| Mask của Block 3 | Report Block 3 mô tả `mask_ich.nii.gz` là mask nhị phân 0/1 | Đủ để tính tổng thể tích ICH; chưa đủ để tính thể tích riêng từng subtype theo voxel |
| Phân loại subtype | `findings.json` chứa xác suất/nhãn 5 thể | Classification toàn ca không tự động gán subtype cho từng voxel |
| Mask đa nhãn | Block 4 mô tả dataset MBHSEG25/BHSD có nhãn 0–5 | Cần xác nhận mapping chính thức của từng integer label; không tự suy đoán thứ tự class |
| Số ca / số mask dataset | Các tài liệu hiện có ghi số lượng khác nhau (192 ca, 471/473 masks và số mask theo subtype) | Phải thống nhất theo manifest dataset trước khi đưa thống kê vào báo cáo cuối |
| Connectivity | Mô tả cũ ghi “8–26 hướng” | Trong 3D, các chuẩn connectivity thường dùng là 6, 18 hoặc 26; 8-neighbor là khái niệm 2D |
| Atlas | Mô tả cũ ghi MNI125 | Nhiều khả năng cần xác nhận lại là MNI152; chỉ dùng tên atlas sau khi chốt phiên bản/template cụ thể |

**Điểm cần giải quyết trước khi Block 4 báo cáo thể tích theo subtype:** nếu Block 3 chỉ xuất mask nhị phân `mask_ich.nii.gz`, Block 4 chỉ có thể tính tổng thể tích vùng ICH. Muốn tính riêng IPH/IVH/SAH/EDH/SDH theo từng voxel cần một mask đa lớp có class ID theo từng voxel, hoặc một cơ chế mapping subtype-to-region đã được thiết kế và đánh giá riêng. Không thể lấy xác suất classification toàn ca rồi coi đó là nhãn voxel.

---

## 9. Kết quả thực nghiệm

### 9.1. Huấn luyện

Training được thực hiện qua hai phiên Kaggle trên 2 GPU NVIDIA T4. Timestamp trong `metrics.csv` trải khoảng 23 giờ 49 phút; run hiện có dữ liệu đến khoảng 153 epoch.

| Epoch (đếm từ 1) | Train loss | Validation Brain MAE (HU) |
|---:|---:|---:|
| 7 | 0,1148 | 15,8957 |
| 34 | 0,0653 | 6,7846 |
| 100 | 0,0447 | 4,9200 |
| **140** | **0,0404** | **4,6310 — tốt nhất** |
| 153 | 0,0523 | 4,9253 |

Best Validation Brain MAE là **4,631 HU tại epoch 140**. Checkpoint EMA tốt nhất được ưu tiên thay vì mặc định dùng checkpoint cuối.

**Giới hạn cách đo validation:** MAE trên được tính trên tối đa 8 patch validation đầu tiên, với crop lấy ở giữa volume theo mô tả notebook. Vì vậy, con số 4,631 HU không đại diện cho trung bình của toàn bộ 150 cặp validation.

Với 1.200 cặp train và global batch 4, một epoch tương ứng xấp xỉ 300 batch update. Metrics hiện có dừng ở epoch 153, dù notebook đặt trần tương đương khoảng 250 epoch.

### 9.2. Test benchmark

File `Benchmark/Result_Test_Set.csv` hiện có **75/150 dòng** dự kiến. Các dòng hiện có mang `test_idx` lẻ từ 1 đến 149, tương ứng một shard rank trong đánh giá 2 GPU; shard còn lại với index chẵn chưa có trong file được cung cấp. Do đó, bảng dưới đây chỉ mô tả 75 ca hiện có, chưa phải kết quả hoàn chỉnh của toàn bộ test set.

| Metric | Trước correction | Sau correction | Hướng tốt hơn |
|---|---:|---:|---|
| Brain MAE (HU) | 29,38 ± 10,88 | **7,25 ± 3,81** | Thấp hơn |
| Brain RMSE (HU) | 119,17 ± 29,87 | **30,36 ± 16,85** | Thấp hơn |
| Brain SSIM | 0,692 ± 0,085 | **0,797 ± 0,081** | Cao hơn |
| Whole-head MAE (HU) | 77,11 ± 27,04 | **34,51 ± 16,68** | Thấp hơn |
| Whole-head RMSE (HU) | 214,59 ± 48,95 | **100,13 ± 39,84** | Thấp hơn |
| Whole-head SSIM | 0,822 ± 0,055 | **0,925 ± 0,041** | Cao hơn |

Các metric đều cải thiện sau correction trên **75/75 dòng đang có**. Đây là đánh giá khôi phục ảnh trên dữ liệu motion mô phỏng, không phải độ chính xác phát hiện xuất huyết hoặc hiệu quả chẩn đoán lâm sàng.

**Định nghĩa vùng đo theo benchmark hiện tại:**

- Brain mask: ground truth trong khoảng 0–100 HU.
- Whole-head foreground: ground truth lớn hơn −100 HU.
- MAE/RMSE: tính theo voxel.
- SSIM: tính trên từng lát axial trong mask, sau đó lấy trung bình các lát có hơn 50 voxel mask.

### 9.3. Thời gian xử lý

| Chỉ số | Giá trị ghi nhận | Diễn giải |
|---|---:|---|
| Mean elapsed time | 211 giây/volume | Khoảng 3 phút 31 giây |
| Min | 210,22 giây | Trong CSV hiện có |
| Max | 212,16 giây | Trong CSV hiện có |

Bộ đếm thời gian trong benchmark bao gồm đọc volume, resample, chạy mô hình, inverse LUT và tính metric. Vì vậy, **211 giây là thời gian của pipeline benchmark được ghi trong CSV**, không nên gọi đây là thời gian forward thuần của U-Net. Paper báo cáo thời gian trên cấu hình A100 khác với project, do đó không so sánh trực tiếp mà không chuẩn hóa phần cứng và quy trình đo.

### 9.4. Ví dụ output test

Mỗi hình so sánh Motion Input, HM-EDM output, Static Ground Truth và Error Map. Các đường dẫn ảnh dưới đây được giữ nguyên như report gốc.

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

## 10. Kiểm thử bắt buộc trước khi tích hợp chính thức

Để Block 3 và Block 4 sử dụng cùng hệ tọa độ, mỗi output Block 2 nên vượt qua các kiểm tra tự động sau.

### 10.1. Kiểm tra file và hình học NIfTI

- [ ] Input và output đều đọc được bằng NIfTI reader.
- [ ] `shape` output bằng `shape` input.
- [ ] `spacing` output bằng spacing native của input trong tolerance quy định.
- [ ] `affine` output khớp affine native của input.
- [ ] Orientation, origin và spatial units không bị thay đổi ngoài dự kiến.
- [ ] Không có voxel `NaN` hoặc `Inf`.
- [ ] CT và mask của Block 3 có cùng shape/affine trước khi Block 4 đo thể tích.

### 10.2. Kiểm tra intensity/HU

- [ ] Xác nhận input đã ở HU và không áp dụng slope/intercept hai lần.
- [ ] Output đã inverse LUT về HU.
- [ ] Kiểm tra histogram HU trước/sau correction.
- [ ] Tính MAE/RMSE trong brain mask và whole-head mask trên cặp ground truth.
- [ ] Kiểm tra outlier, clipping và các vùng có intensity phi thực tế.

### 10.3. Kiểm tra an toàn tổn thương và downstream

- [ ] Overlay ảnh CT sau Block 2 với mask gốc trong 3D Slicer.
- [ ] Đo Dice/HD95 hoặc metric phù hợp trên vùng tổn thương, không chỉ toàn bộ đầu.
- [ ] Đặc biệt kiểm tra tổn thương rất nhỏ/SAH dạng dải vì dễ bị làm mượt khi resample.
- [ ] Chạy Block 3 trên một nhóm ca đối chứng trước/sau Block 2 và so sánh classification/segmentation.
- [ ] Chạy Block 4 trên mask cùng grid để kiểm tra thể tích voxel có khớp phép tính tay.

---

## 11. Hạn chế và rủi ro hiện tại

1. **Benchmark test chưa đủ:** `Result_Test_Set.csv` mới có 75/150 dòng. Cần ghép đủ hai shard trước khi chốt kết quả toàn test set.
2. **Chưa có đánh giá lâm sàng độc lập:** hiện tại kết quả chính dựa trên artefact mô phỏng. Chưa thể kết luận mô hình đã được xác nhận trên portable CT thực tế hoặc thay thế đánh giá bác sĩ.
3. **Khác biệt domain so với paper:** INSTANCE có lát Z dày hơn cohort lát mỏng MGH trong paper. Resample về 2.5 mm chỉ làm dày lưới sample, không tái tạo thông tin giải phẫu bị thiếu giữa các lát gốc.
4. **Suy giảm chi tiết do resampling X/Y:** đưa spacing khoảng 0.45 mm về 1.0 mm có thể làm mờ cấu trúc nhỏ. Inverse resampling khôi phục kích thước pixel nhưng không khôi phục tần số không gian đã loại bỏ.
5. **Domain shift tới Block 3:** model phân loại/segment của Block 3 được huấn luyện với CT 512 × 512; ảnh đã qua diffusion có thể khác phân bố cường độ và texture. Cần đánh giá hoặc fine-tune downstream.
6. **HU calibration:** pipeline đọc NIfTI giả định voxel đã là HU; cần xác minh từng nguồn dữ liệu và quy ước slope/intercept.
7. **Histogram equalization:** inverse LUT có độ phân giải hữu hạn và có thể gây sai số intensity. Phải kiểm tra sai số HU trước khi dùng Block 4 để thống kê.
8. **Generative restoration risk:** mô hình image-domain có thể làm mượt hoặc tái tạo chi tiết không hoàn toàn đúng, đặc biệt với artefact nặng. Không có raw sinogram constraint ở inference.
9. **Chưa đồng nhất hoàn toàn mask contract:** Block 3 hiện mô tả mask nhị phân, trong khi một số tác vụ Block 4 cần mask đa lớp để thống kê theo subtype. Hai nhóm cần thống nhất định dạng và label mapping.
10. **Atlas localization là downstream:** Block 2 chỉ bàn giao native CT. Đăng ký MNI152 và thống kê theo Harvard–Oxford atlas thuộc Block 4; không được thay affine native của CT bằng affine atlas trong file bàn giao.

---

## 12. Kết luận và roadmap

Block 2 đã xây dựng được pipeline mô phỏng chuyển động 3D và phục hồi ảnh CT theo hướng conditional EDM, dựa trên phương pháp HM-EDM của Chen et al. Pipeline dùng dữ liệu INSTANCE, 15 biến thể motion trên mỗi volume nguồn, mô phỏng fan-beam/FBP và mô hình 3D U-Net có điều kiện. Kết quả benchmark hiện có cho thấy Brain MAE giảm từ 29,38 xuống 7,25 HU và Brain SSIM tăng từ 0,692 lên 0,797 trên 75 ca test đã ghi nhận.

Vai trò quan trọng nhất của Block 2 trong kiến trúc tổng thể không chỉ là giảm artefact, mà còn là **bàn giao một volume CT có HU và geometry nhất quán** để các block sau có thể tiếp tục xử lý mà không bị lệch không gian.

### Roadmap ưu tiên

1. Ghép đủ 150 dòng test và tính lại metric tổng thể.
2. Viết automated NIfTI geometry validation cho shape, spacing, affine, orientation và units.
3. Xác minh HU conversion và đánh giá sai số sau inverse LUT.
4. Kiểm tra lesion preservation trên mask INSTANCE/BHSD, ưu tiên các ổ nhỏ và vùng SAH.
5. Chạy benchmark downstream: Block 3 trước/sau correction và Block 4 đo thể tích trước/sau correction.
6. Thống nhất output contract giữa Block 3/4: binary hay multi-class mask, class ID, atlas/template và transform chain.
7. Bổ sung dữ liệu portable CT thực tế và reader/expert evaluation trước khi đưa ra tuyên bố về hiệu quả lâm sàng.

---

## 13. Tài liệu tham khảo

1. Chen, Z., Yoon, S., Strotzer, Q., Khalid, R. N., Tivnan, M., Li, Q., Gupta, R., & Wu, D. (2025). **Portable head CT motion artifact correction via diffusion-based generative model.** _Computerized Medical Imaging and Graphics_, 119, 102478. [DOI: 10.1016/j.compmedimag.2024.102478](https://doi.org/10.1016/j.compmedimag.2024.102478) | [PubMed](https://pubmed.ncbi.nlm.nih.gov/39705889/) | [Full text (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11710989/).
2. Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). **Elucidating the design space of diffusion-based generative models.** _NeurIPS 2022_.
3. Li, X. et al. (2023). **The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge.** _Medical Image Analysis_. [arXiv:2301.03281](https://arxiv.org/abs/2301.03281).
4. Wu, B. et al. (2023). **BHSD: A 3D Multi-class Brain Hemorrhage Segmentation Dataset.** _MICCAI MLMI 2023_. [DOI: 10.1007/978-3-031-45673-2_15](https://doi.org/10.1007/978-3-031-45673-2_15) | [Hugging Face BHSD](https://huggingface.co/datasets/WuBiao/BHSD).

### Mã nguồn và artifacts liên quan

- [modal_ct_motion_sim_2.py](<modal_ct_motion_sim_2.py>)
- [brain-noise-gen.ipynb](<brain-noise-gen.ipynb>)
- [training-diffusion-brainct.ipynb](<training-diffusion-brainct.ipynb>)
- [benchmark-diffusion-model.ipynb](<benchmark-diffusion-model.ipynb>)
- [metrics.csv](<Benchmark/metrics.csv>)
- [Result_Test_Set.csv](<Benchmark/Result_Test_Set.csv>)
- Demo CPU 2D riêng, không dùng để tạo 1.500 volume train: [ct_motion_artifact_simulator.py](<ct_motion_artifact_simulator.py>).

---

## Phụ lục A — Ghi chú để giữ tính nhất quán khi đóng gói report

Các ảnh minh họa sử dụng đường dẫn tương đối. Khi đưa file Markdown vào repository, cần giữ nguyên cấu trúc thư mục tương ứng:

```text
project-root/
├── Block2_Report_Final.md
├── Image Report/
│   ├── Blur_Brain_Image_1.png
│   ├── Blur_Brain_Image_2.png
│   ├── Blur_Brain_Image_3.png
│   ├── Streaking_Brain_Image_1.png
│   ├── Streaking_Brain_Image_2.png
│   ├── Streaking_Brain_Image_3.png
│   ├── Double_Skull_Image_1.png
│   ├── Shading_Image_1.1.png
│   ├── Shading_Image_1.2.png
│   ├── Shading_Image_2.1.png
│   ├── Shading_Image_2.2.png
│   ├── Histogram_Equalize_Graph.png
│   ├── Diffusion_Forward_process_Pipeline_Images.png
│   ├── Diffusion_Reverse_process_Pipeline_Images.png
│   └── Output_Result_Image/
│       ├── test_000_1_1.png
│       ├── ...
│       └── test_011_1_12.png
└── Benchmark/
    ├── metrics.csv
    └── Result_Test_Set.csv
```

Các đường dẫn hình minh họa trong nội dung report được giữ nguyên từ `Report.md` ban đầu; file Markdown này không nhúng lại binary ảnh.
