# BLOCK 2 — KHỬ ARTIFACT CHUYỂN ĐỘNG TRÊN CT SỌ NÃO 3D

**Phương pháp nền tảng:** HeadMotion-Elucidated Diffusion Model (HM-EDM)  
**Paper:** Chen et al., *Portable head CT motion artifact correction via diffusion-based generative model*, 2025  
**Phạm vi:** Mô phỏng motion 3D, huấn luyện Conditional EDM và benchmark khôi phục CT  
**Ngày cập nhật:** 07/12/2026

> **Vai trò:** Block 2 nhận CT 3D có motion artifact và dự đoán CT đã hiệu chỉnh. Block 2 không phát hiện, phân loại hoặc phân đoạn xuất huyết.
>
> **Trạng thái tích hợp:** Code hiện tại mô phỏng và đánh giá trên lưới 256 × 256, spacing 1 × 1 × 2,5 mm. Notebook benchmark chưa hoàn trả ảnh về lưới native 512 × 512 của INSTANCE. Đây là việc phải hoàn thiện trước khi bàn giao trực tiếp cho Block 3.

## 1. Dataset và dữ liệu mô phỏng

### 1.1. Dữ liệu nguồn

| Thông số | Giá trị |
|---|---:|
| Dataset | INSTANCE 2022 — public training set |
| CT sạch nguồn | 100 volumes |
| Biến thể motion / volume | 15 |
| Tổng cặp clean–motion | **1.500 cặp** |
| Train | 80 volumes nguồn → 1.200 cặp |
| Validation | 10 volumes nguồn → 150 cặp |
| Test | 10 volumes nguồn → 150 cặp |

Mỗi cặp gồm `static.nii.gz` (ground truth mô phỏng tĩnh) và một volume motion. Việc chia tập theo volume nguồn giúp 15 biến thể của cùng một CT không bị phân tán giữa các split.

**Lưu ý tái lập:** `brain-noise-gen.ipynb` đọc `split_manifest.csv` có sẵn trên Google Drive; notebook này không tự tạo manifest. Vì vậy cần lưu manifest cùng dataset để xác nhận lại danh sách bệnh nhân và split.

### 1.2. Pipeline sinh dữ liệu

1. Đọc CT INSTANCE, chuẩn hóa hướng sang **RAS**.
2. Nội suy về spacing **1 × 1 × 1 mm** bằng cubic interpolation (`order=3`).
3. Center crop hoặc pad mặt phẳng X/Y về **256 × 256**; vùng pad dùng −1000 HU. Pad trục Z đến bội số 10 mm để chia slab.
4. Dùng fan-beam projector để tạo projection; tái tạo bằng Filtered Back-Projection (FBP).
5. Tạo nhánh static và 15 nhánh motion trên cùng volume nguồn.
6. Sau tái tạo, nội suy trục Z đến 1,25 mm bằng cubic interpolation rồi lấy trung bình từng cặp lát để đạt spacing **1 × 1 × 2,5 mm**.

INSTANCE có spacing gốc bất đẳng hướng (in-plane khoảng 0,42–0,50 mm; trục Z thường khoảng 4,5–5,0 mm theo dữ liệu được mô tả trong dự án). Nội suy về 1 mm rồi 2,5 mm chỉ thay đổi lưới lấy mẫu; **không tạo thêm thông tin giải phẫu thật** giữa các lát CT gốc.

### 1.3. Cấu hình mô phỏng motion

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| Geometry | Fan-beam | Hình học chùm tia quạt |
| Views / rotation | 1.400 | Số góc chiếu mỗi vòng |
| Gantry rotation time | 500 ms | Thời gian một vòng quay theo cấu hình |
| Views / motion block | 28 | Số views dùng chung transform tại mỗi block |
| Control points | 5 | Điểm điều khiển chuyển động trong một rotation |
| Nội suy trajectory | Cubic Hermite spline | Làm mượt chuyển động giữa control points |
| Slab coverage | 10 mm | Độ phủ xử lý theo trục Z |
| `motion_freq` | 0,5 | Xác suất rotation giữa có motion |
| `severe_freq` | 0,5 | Xác suất chọn mức severe khi rotation có motion |
| `double_skull_freq` | 0,25 | Xác suất kích hoạt nhánh double-skull |
| `change_direction_limit` | 2 | Giới hạn đổi hướng theo generator |

**Giới hạn chuyển động trong code upstream được notebook gọi:**

| Thành phần | Mild: amplitude / displacement | Severe: amplitude / displacement |
|---|---:|---:|
| Tịnh tiến X/Y | 5 / 3 mm | 10 / 6 mm |
| Tịnh tiến Z | 2 / 1 mm | 3 / 1,5 mm |
| Xoay thông thường | 5° / 3° | 5° / 3° |

`Amplitude` là giới hạn biên độ so với vị trí tham chiếu; `displacement` là giới hạn dịch chuyển giữa các control points. Ở nhánh motion thông thường, mức severe làm tăng giới hạn tịnh tiến; giới hạn xoay vẫn lấy theo cấu hình mild.

Nhánh **double-skull** thay cấu hình thành: `Ty = 12/8 mm`, `Tx = 5/3 mm`, `Tz = 1/0,5 mm`, xoay `3°/1°` (amplitude/displacement).

### Hình minh họa artifact

Các ảnh dưới đây giữ nguyên đường dẫn trong report gốc. Chúng minh họa hình thái artifact, không phải toàn bộ ảnh benchmark CT sọ.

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

## 2. Tiền xử lý dữ liệu huấn luyện

| Tham số | Cấu hình | Giải thích |
|---|---:|---|
| Model spacing | 1 × 1 × 2,5 mm | Lưới CT dùng để train/inference |
| Patch | 96 × 96 × 48 voxels | Tương đương 96 × 96 × 120 mm |
| Crop train | Ngẫu nhiên | Chọn tâm trong vùng `static > −500 HU` |
| Crop validation | Trung tâm volume | Không augmentation |
| Padding | −1000 HU | Dùng khi volume nhỏ hơn patch |
| Flip X | Xác suất 0,5 | Áp dụng đồng bộ cho motion và clean |
| Axial rotation | 0°, 90°, 180°, 270° | Áp dụng đồng bộ cho hai ảnh |

### Chuẩn hóa cường độ HU

Project dùng global CDF lookup table (LUT) để ánh xạ HU sang khoảng `[-1, 1]`:

| Tham số | Giá trị |
|---|---:|
| HU range | −1000 đến 2000 HU |
| Số bins | 6.000 |
| Nguồn tạo LUT | Tối đa 40 volume `static` trong train |
| Loại voxel nền | Bỏ voxel ≤ −990 HU khi tính histogram |
| Output của normalization | `[-1, 1]` |
| Hậu xử lý | Inverse LUT về HU |

LUT được dùng chung cho motion và clean. Inverse LUT là phép ánh xạ nội suy; HU sau khôi phục là giá trị ước lượng, không mặc định bằng tuyệt đối HU ban đầu.

![Histogram gốc, histogram equalized và hàm ánh xạ](<Image Report/Histogram_Equalize_Graph.png>)

## 3. Mô hình và cấu hình huấn luyện

### 3.1. Kiến trúc

Project triển khai **Conditional EDM 3D U-Net** riêng, kế thừa cơ chế conditional diffusion và EDM từ HM-EDM.

| Thành phần | Cấu hình |
|---|---|
| Input | 2 channels: noisy diffusion sample + motion condition |
| Output | 1 channel: CT clean dự đoán |
| Base channels | 32 |
| Channels theo stage | 32, 64, 128, 128 |
| Residual blocks | 2 blocks / stage |
| Attention | Multi-head self-attention, 4 heads tại bottleneck |
| Thành phần khác | GroupNorm, SiLU, sinusoidal noise embedding |
| Tổng số tham số | **16.387.073 (~16,39 triệu)** |

### 3.2. Hyperparameters

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| Optimizer | AdamW | Tối ưu trọng số |
| Learning rate | 1 × 10⁻⁴ | Tốc độ học |
| Weight decay | 1 × 10⁻⁴ | Regularization |
| Batch / GPU | 2 patches | Batch trên mỗi GPU |
| GPU | 2 × NVIDIA T4 | Distributed Data Parallel |
| Global batch | 4 patches | Tổng batch hai GPU |
| Precision | AMP FP16 | Autocast; weights giữ FP32 |
| Gradient scaler | Bật | Hạn chế underflow khi FP16 |
| Gradient clipping | 1,0 | Giới hạn norm gradient |
| EMA decay | 0,9995 | Làm mượt trọng số checkpoint |
| `sigma_data` | 0,5 | Độ lệch chuẩn dữ liệu tham chiếu của EDM |
| Noise distribution | `ln σ ~ N(−1,2; 1,2²)` | Phân phối mức noise khi train |
| `max_steps` | 75.000 | Trần số lần cập nhật optimizer |

Một epoch có khoảng 300 bước cập nhật với 1.200 cặp train và global batch 4. Vì vậy `max_steps = 75.000` tương đương khoảng 250 epochs nếu chạy hết.

Loss là weighted MSE giữa ảnh clean dự đoán và ground truth:

\[
L = \mathbb{E}\left[w(\sigma)\left\|\hat{x}_{clean}-x_{clean}\right\|_2^2\right],
\qquad
w(\sigma)=\frac{\sigma^2+\sigma_{data}^2}{(\sigma\sigma_{data})^2}
\]

### 3.3. Validation

Validation chạy mỗi 2.000 steps, dùng tối đa **8 patch đầu tiên** trong validation set, crop ở giữa volume. Brain MAE được tính trên voxel ground truth thuộc khoảng **0–100 HU**. Vì vậy đây là chỉ số trên các patch validation được chọn, không phải trung bình toàn bộ 150 cặp validation.

### Đối chiếu paper/upstream và implementation project

| Thành phần | Paper / GitHub upstream | Block 2 hiện tại |
|---|---|---|
| Dataset | 100 CT sạch MGH | 100 CT INSTANCE public training |
| Mô hình | Conditional DDPM++ U-Net 3D | Conditional EDM 3D U-Net tự triển khai |
| Patch train | 128 × 128 × 50 | 96 × 96 × 48 |
| Sampling | 50 bước | Heun 18 bước |
| Inference | Chia volume theo stack Z | Sliding window 3D overlap 50% |
| Phần cứng/config | Baseline paper dùng A100 40 GB | 2 × T4, DDP, AMP FP16 |

Project kế thừa bài toán conditional diffusion, EDM, histogram equalization và hướng mô phỏng projection/FBP. Các dòng về kiến trúc, patch, số bước sampling và inference đã được điều chỉnh so với upstream; không xem cấu hình project là cấu hình gốc của paper.

## 4. Inference và benchmark

### 4.1. Cấu hình inference

| Tham số | Giá trị |
|---|---:|
| Patch size | 96 × 96 × 48 |
| Stride | 48 × 48 × 24 |
| Overlap | 50% theo mỗi chiều |
| Patch batch | 4 |
| Blending | Gaussian weighting (`sigma_scale=0,125`) |
| Sampler | Heun |
| Sampling steps | 18 |
| `sigma_min` / `sigma_max` | 0,002 / 80 |
| `rho` | 7 |
| Precision | AMP FP16 |

Sliding window phủ toàn bộ volume. Các patch chồng lấn được cộng có trọng số Gaussian để giảm đường ghép tại biên. Heun dùng tối đa khoảng 35 lần gọi denoiser cho mỗi patch với cấu hình 18 bước.

### Sơ đồ diffusion

**Diffusion Forward — huấn luyện**

![Pipeline huấn luyện Diffusion Forward](<Image Report/Diffusion_Forward_process_Pipeline_Images.png>)

**Diffusion Reverse — inference**

![Pipeline chạy thực tế Diffusion Reverse](<Image Report/Diffusion_Reverse_process_Pipeline_Images.png>)

### 4.2. Kết quả huấn luyện hiện có

Các số liệu dưới đây được giữ từ bảng tổng hợp trong report/benchmark trước đó. Ba notebook đính kèm không chứa execution output hoặc `metrics.csv`, nên chưa thể tính lại độc lập từ các file hiện tại.

| Epoch | Train loss | Validation Brain MAE |
|---:|---:|---:|
| 7 | 0,1148 | 15,8957 HU |
| 34 | 0,0653 | 6,7846 HU |
| 100 | 0,0447 | 4,9200 HU |
| **140** | **0,0404** | **4,6310 HU — tốt nhất** |
| 153 | 0,0523 | 4,9253 HU |

Best reported validation Brain MAE: **4,631 HU tại epoch 140**. Kết quả validation có giới hạn vì chỉ dùng tối đa 8 patch.

### 4.3. Kết quả test hiện có

Bảng hiện có từ report trước gồm **75/150 ca test**; chưa đủ hai shard để kết luận cho toàn bộ test set.

| Metric | Trước correction | Sau correction |
|---|---:|---:|
| Brain MAE (HU) ↓ | 29,38 ± 10,88 | **7,25 ± 3,81** |
| Brain RMSE (HU) ↓ | 119,17 ± 29,87 | **30,36 ± 16,85** |
| Brain SSIM ↑ | 0,692 ± 0,085 | **0,797 ± 0,081** |
| Whole-head MAE (HU) ↓ | 77,11 ± 27,04 | **34,51 ± 16,68** |
| Whole-head RMSE (HU) ↓ | 214,59 ± 48,95 | **100,13 ± 39,84** |
| Whole-head SSIM ↑ | 0,822 ± 0,055 | **0,925 ± 0,041** |

**Định nghĩa metric trong code:**
- Brain mask: ground truth từ 0 đến 100 HU.
- Whole-head foreground: ground truth lớn hơn −100 HU.
- MAE/RMSE: tính trên voxel trong mask.
- SSIM: tính theo lát axial trong mask, chỉ lấy lát có hơn 50 voxel mask.

Đây là benchmark phục hồi ảnh trên artifact mô phỏng, **không phải accuracy phát hiện xuất huyết** và chưa phải đánh giá lâm sàng.

### 4.4. Thời gian xử lý

Mean elapsed time được ghi trong benchmark trước đó là **211 giây/volume (~3 phút 31 giây; min 210,22 s; max 212,16 s)**. Bộ đếm bao gồm đọc file, resample, inference và tính metric; không phải thời gian forward thuần của U-Net. Con số này cũng chưa được tính lại từ CSV trong lần đối chiếu source hiện tại.

### Ví dụ output test

Mỗi hình so sánh Motion Input, HM-EDM output, Static Ground Truth và Error Map.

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

## 5. Giao tiếp với Block 3 và Block 4

### 5.1. Phân biệt lưới ảnh

| Lưới | Kích thước | Spacing | Vai trò |
|---|---|---|---|
| CT INSTANCE gốc | Thường 512 × 512 × Z | Theo NIfTI gốc | Không gian bệnh nhân |
| Dữ liệu mô phỏng | 256 × 256 × Z | 1 × 1 × 2,5 mm sau tái tạo | Train/test của Block 2 |
| Patch EDM | 96 × 96 × 48 | 1 × 1 × 2,5 mm | Tensor đưa vào model |

### 5.2. Kết luận kiểm tra output hiện tại

**Notebook benchmark chưa khôi phục về native grid 512 × 512.**

Trong `eval_ddp.py`:
- `orig_shape` được lấy từ `m_img.shape` — tức file motion mô phỏng, không phải NIfTI INSTANCE gốc.
- Inverse zoom (khi cần) chỉ quay về shape của file motion đó.
- Output NIfTI được lưu với `m_img.affine` và `m_img.header`.
- Notebook chỉ lưu **10 NIfTI mẫu** để kiểm tra trực quan; chưa phải module export production cho mọi bệnh nhân.

Do file motion đã được crop/pad về 256 × 256, output benchmark hiện vẫn ở lưới mô phỏng 256 × 256 × Z. Không được mô tả bước này là đã khôi phục native 512 × 512 hoặc bảo toàn 100% chi tiết gốc.

### 5.3. Việc cần hoàn thiện trước khi tích hợp

| Block | Yêu cầu bàn giao |
|---|---|
| **Block 3** | CT 3D đã hiệu chỉnh ở 512 × 512 × Z native; HU; affine, spacing và orientation khớp CT đầu vào. |
| **Block 4** | CT và mask Block 3 phải cùng shape/affine/spacing. Tính thể tích trên patient/native space; đăng ký atlas là bước riêng. |

Cần giữ lại NIfTI gốc và metadata hình học ngay từ đầu. Sau inference, phải đảo đúng chuỗi transform: model grid → lưới trước mô phỏng → orientation/geometry của CT gốc. Chỉ resize 256 → 512 không đủ để khôi phục tọa độ hay chi tiết đã mất.

Thể tích trên một mask đồng lưới được tính bằng:

\[
V_{mL}=N_{mask}\times\frac{d_xd_yd_z}{1000}
\]

Trong đó `N_mask` là số voxel dương tính, `dx, dy, dz` tính bằng mm. Muốn đo thể tích chính xác, CT và mask phải dùng cùng grid và spacing.

**Lưu ý subtype:** mask nhị phân `mask_ich` chỉ cho phép đo tổng thể tích ICH. Muốn đo riêng IPH/IVH/SAH/EDH/SDH theo voxel, Block 3 phải cung cấp mask đa lớp hoặc các mask riêng theo subtype; xác suất classification toàn ca không thay thế được nhãn subtype tại từng voxel.

## 6. Hạn chế hiện tại

1. **Chưa có kiểm chứng lâm sàng:** kết quả chính được đo trên motion artifact mô phỏng.
2. **Test chưa đầy đủ:** số liệu đang có là 75/150 ca; cần ghép đủ hai shard.
3. **Giảm độ phân giải mặt phẳng:** resample từ khoảng 0,45 mm về 1 mm có thể làm mờ tổn thương nhỏ. Nội suy phóng to không phục hồi thông tin đã mất.
4. **Giới hạn trục Z:** resample từ lát dày sang spacing 2,5 mm không tạo ra thông tin giải phẫu mới.
5. **HU cần xác minh:** notebook đọc NIfTI và giả định voxel đã là HU; không thực hiện DICOM Rescale Slope/Intercept ở bước dataset loader. Cần xác nhận convention dữ liệu đầu vào trước khi kết luận metric theo HU.
6. **Generative restoration:** mô hình image-domain không dùng raw sinogram làm ràng buộc ở inference; artifact nặng có thể khiến model làm mượt hoặc thay đổi chi tiết tổn thương.
7. **Chưa tương thích native-grid:** output hiện tại là lưới mô phỏng 256 × 256, chưa đáp ứng trực tiếp yêu cầu 512 × 512 của Block 3.

## 7. Kết luận

Block 2 đã triển khai được pipeline mô phỏng motion 3D bằng fan-beam/FBP và huấn luyện Conditional EDM 3D U-Net dựa trên hướng tiếp cận HM-EDM. Cấu hình project dùng 1.500 cặp clean–motion, patch 96 × 96 × 48, AMP FP16 và Heun 18 bước.

Benchmark hiện có ghi nhận Brain MAE giảm từ **29,38 xuống 7,25 HU** và Brain SSIM tăng từ **0,692 lên 0,797** trên 75 ca test được báo cáo. Đây là kết quả khôi phục ảnh mô phỏng, chưa phải đánh giá lâm sàng.

**Ưu tiên kỹ thuật tiếp theo:** hoàn thiện inverse spatial mapping để xuất CT đã hiệu chỉnh về đúng native grid 512 × 512 × Z, sau đó đánh giá bảo toàn tổn thương và chạy kiểm thử downstream với Block 3/4.

## 8. Tài liệu tham khảo và mã nguồn

1. Chen, Z. et al. (2025). *Portable head CT motion artifact correction via diffusion-based generative model*. **Computerized Medical Imaging and Graphics**, 119, 102478. [DOI: 10.1016/j.compmedimag.2024.102478](https://doi.org/10.1016/j.compmedimag.2024.102478).
2. [zhennongchen/Diffusion_for_CT_motion](https://github.com/zhennongchen/Diffusion_for_CT_motion) — upstream repository. Đối chiếu trên `main`, commit `090fd2ac870f9331e75fc71b210fab0277bb33b2` (07/07/2025).
3. [wudufan/CTProjector](https://github.com/wudufan/CTProjector) — projector được dùng trong nhánh mô phỏng.
4. Karras, T. et al. (2022). *Elucidating the Design Space of Diffusion-Based Generative Models*. NeurIPS 2022.
5. [INSTANCE Grand Challenge](https://instance.grand-challenge.org/) — dataset nguồn.

**Notebook project:** `brain-noise-gen.ipynb`, `training-diffusion-brainct.ipynb`, `benchmark-diffusion-model.ipynb`.

**Cấu trúc thư mục ảnh cần giữ khi đặt report trong repository:**

```text
project-root/
├── Block2_Report_SourceVerified.md
└── Image Report/
    ├── Blur_Brain_Image_1.png
    ├── Blur_Brain_Image_2.png
    ├── Blur_Brain_Image_3.png
    ├── Streaking_Brain_Image_1.png
    ├── Streaking_Brain_Image_2.png
    ├── Streaking_Brain_Image_3.png
    ├── Double_Skull_Image_1.png
    ├── Shading_Image_1.1.png
    ├── Shading_Image_1.2.png
    ├── Shading_Image_2.1.png
    ├── Shading_Image_2.2.png
    ├── Histogram_Equalize_Graph.png
    ├── Diffusion_Forward_process_Pipeline_Images.png
    ├── Diffusion_Reverse_process_Pipeline_Images.png
    └── Output_Result_Image/
        ├── test_000_1_1.png
        ├── ...
        └── test_011_1_12.png
```
