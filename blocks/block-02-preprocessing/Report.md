# Block 2 — Khử artefact chuyển động trên CT sọ não 3D

## Giới thiệu

Block 2 phụ trách tiền xử lý và phục hồi chất lượng CT. Phần này tập trung khử artefact do đầu bệnh nhân chuyển động trong lúc chụp. Mô hình nhận volume CT bị nhiễu và trả về volume CT 3D đã hiệu chỉnh theo đơn vị HU; mô hình không phân loại xuất huyết và không tạo mask segmentation. Project dùng mixed precision FP16 để phù hợp với GPU T4 trên Kaggle.

Phương pháp tham khảo bài [*Portable head CT motion artifact correction via diffusion-based generative model* — Chen et al. (2025)](<Portable head CT motion artifact correction.pdf>). Notebook của project điều chỉnh một số bước và tham số so với paper.

Trong thư mục còn có `ct_motion_artifact_simulator.py`, một demo CPU riêng dùng mô hình CT 2D parallel-beam. Demo đó không tạo 1.500 volume train. Báo cáo này mô tả nhánh mô phỏng 3D và khử motion bằng diffusion trong các notebook.

## Dataset và dữ liệu mô phỏng

Dữ liệu gốc là **100 volume CT sạch INSTANCE 2022**, lưu dạng NIfTI .nii.gz. Mỗi volume được dùng làm ảnh tham chiếu và tạo 15 biến thể chuyển động, tổng cộng **1.500 volume motion**. Split theo volume/người bệnh gốc: 80 train (1.200 cặp), 10 validation (150 cặp), 10 test (150 cặp). Cả 15 biến thể của một volume kế thừa cùng split. Generator xáo trộn danh sách nguồn bằng split seed 2026; seed mô phỏng được dẫn xuất từ base seed 20261129, mã volume và sim_id. Nhãn xuất huyết đi kèm dataset không được dùng làm target của mô hình khử motion.

Split manifest được lưu trên Google Drive và không có trong thư mục local này; các số lượng và seed ở đây lấy từ cấu hình generator.

Paper gốc dùng 100 ca CT tĩnh thu tại MGH, còn project dùng INSTANCE 2022. Paper gộp train/validation thành 80 ca và giữ 20 ca test; project chia 80/10/10. Do cohort và cách chia khác nhau, không nên so sánh trực tiếp các con số hai bên như cùng một benchmark.

Pipeline sinh dữ liệu dùng `modal_ct_motion_sim_2.py` cho worker L4 và `brain-noise-gen.ipynb` để hoàn tất các volume còn lại trên Kaggle.

| Giai đoạn sinh dữ liệu | Quy mô | Phần cứng | Wall-clock ghi nhận |
|---|---:|---|---:|
| Sinh 90 volume đầu | 1.350 case motion | 5 GPU NVIDIA L4 | 14 giờ |
| Sinh 10 volume còn lại | 150 case motion | 2 GPU NVIDIA T4 trên Kaggle | 12 giờ |
| **Tổng** | **100 volume sạch + 1.500 volume motion** | 2 giai đoạn | **26 giờ** |

Thời gian trung bình cũng được ghi là khoảng 40 phút/case. Chưa rõ “case” ở đây là một volume hay một biến thể motion, nên không dùng mốc này để suy ra wall-clock. Báo cáo giữ thời gian chạy đã ghi nhận là 14 giờ và 12 giờ.

## CT và bản chất của motion artifact

Ống tia X và đầu dò quay quanh bệnh nhân. Tia X suy giảm khi đi qua cơ thể; sau biến đổi log, phép đo tại một góc là tích phân hệ số suy giảm trên đường tia:

$$I = I_0 \exp\left(-\int \mu(s)\,ds\right)$$

$$p = -\ln(I/I_0) = \int \mu(s)\,ds$$

$$HU = 1000\,\frac{\mu_{mô}-\mu_{nước}}{\mu_{nước}}$$

Các phép chiếu ở nhiều góc tạo thành **sinogram**. CT thường dùng Filtered Back-Projection (FBP) để tái tạo ảnh: lọc ramp trong miền tần số bằng Fourier transform rồi chiếu ngược phép đo. Định lý lát cắt Fourier mô tả liên hệ giữa Fourier transform của phép chiếu và phổ Fourier của ảnh.

Khi đầu chuyển động, mỗi góc chiếu ghi lại vị trí giải phẫu khác nhau, trong khi thuật toán tái tạo giả định vật thể đứng yên. Sinogram mất nhất quán và FBP có thể tạo nhòe, vệt sọc, bóng đôi hộp sọ hoặc shading. Chuyển động 3D có thể gồm tịnh tiến Tx, Ty, Tz và xoay Rx, Ry, Rz, nên artefact thay đổi theo vị trí và lát cắt. Fourier transform thuộc bước tái tạo CT; EDM trong project xử lý ảnh 3D.

## Cách tạo case giả lập motion

Notebook [brain-noise-gen.ipynb](<brain-noise-gen.ipynb>) mô phỏng phép chiếu và tái tạo CT, không cộng Gaussian noise trực tiếp lên ảnh clean:

1. Đọc volume sạch, resample về spacing 1 mm, đưa mặt phẳng axial về 256 × 256, rồi pad theo z để chia thành slab dày 10 mm. Nền ngoài cơ thể dùng −1000 HU.
2. Tạo ảnh tham chiếu tĩnh bằng nhánh static và tái tạo FBP.
3. Với mỗi trong 15 case, sinh trajectory cho từng gantry rotation và slab. Rotation đầu/cuối được giữ tĩnh; rotation ở giữa có xác suất motion 0,5. Code lấy mẫu lại nếu chưa có rotation nào chuyển động.
4. Mỗi trajectory có 5 control point cho 6 bậc tự do. Code nội suy các điểm bằng cubic Hermite spline. Seed là base_seed + sim_id để có thể tạo lại cùng trajectory.
5. Áp transform theo thời gian, chiếu fan-beam bằng distance-driven projector, tái tạo slab bằng FBP rồi ghép theo z. Với rotation có motion, một transform được áp cho từng block 28 views tại thời điểm cuối block; đây là xấp xỉ theo block, không phải transform mới ở từng view. Slab tĩnh tái sử dụng phần ảnh static tương ứng. Mỗi case lưu volume motion cùng metadata và trajectory.

| Tham số | Giá trị cấu hình |
|---|---:|
| Geometry / coverage | Fan-beam / slab 10 mm |
| Views | 1.400 mỗi vòng |
| Gantry rotation / xử lý | 500 ms / block 28 views |
| Control point / nội suy | 5 / cubic Hermite spline |
| Grid sinh dữ liệu | 1 × 1 × 1 mm; XY 256 × 256; z pad theo slab |
| Cường độ / nền | HU clip cấu hình −800…1500; nền pad −1000 HU |
| Motion ở rotation giữa | motion_freq = 0,5 |
| Severe trong rotation có motion | severe_freq = 0,5 |
| Double-skull branch | double_skull_freq = 0,25 |
| Giới hạn đổi hướng | change_direction_limit = 2 |

Mức tịnh tiến XY mild/severe lần lượt đặt amplitude/displacement tối đa 5/3 mm và 10/6 mm. Tịnh tiến Z mild là 2/1 mm, severe 3/1,5 mm. Xoay thông thường dùng giới hạn 5/3°. Nhánh double-skull có thể tăng dịch chuyển tới Ty 12/8 mm, Tx 5/3 mm, Tz 1/0,5 mm và xoay 3/1°.

Paper mô tả B-spline motion và 1.440 views; code hiện tại dùng cubic Hermite interpolation và 1.400 views. Đây là mô phỏng theo phương pháp paper có điều chỉnh.

### Ví dụ artefact trong Image Report

Các ảnh bên dưới là toàn bộ hình Blur, Streaking, Double Skull và Shading trong thư mục. Một số hình mang tên “Brain” nhưng thực tế là CT vùng mặt hoặc thân mình; chúng minh họa dạng artefact, không phải output test CT sọ.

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

## Input, output và tiền xử lý

| | Đặc tả |
|---|---|
| Input lúc chạy | Volume CT sọ não 3D .nii.gz có motion artifact, cường độ HU |
| Cặp train | Volume motion làm condition; volume static cùng bệnh nhân làm ground truth |
| Spacing train/test | 1 × 1 × 2,5 mm sau resample |
| Histogram equalization | Global HU CDF LUT trên range −1000…2000 HU, 6.000 bins; nếu chưa có LUT thì tính từ tối đa 40 volume static train, bỏ voxel nền ≤−990 HU, map CDF về [−1,1] |
| Patch train | 96 × 96 × 48 voxel; crop quanh voxel foreground ngẫu nhiên (>−500 HU), flip X xác suất 0,5, xoay ngẫu nhiên bội số 90° trên mặt phẳng axial |
| Output | Volume CT 3D đã hiệu chỉnh, inverse LUT về HU và lưu NIfTI |

Mô hình dùng LUT để cân bằng dải intensity giữa nhu mô và xương, sau đó ánh xạ ngược để trả output về HU.

Datapipeline đọc NIfTI và giả định giá trị voxel đã là HU; notebook không áp dụng DICOM Rescale Slope/Intercept. Cần xác nhận convention này ở file nguồn trước khi diễn giải metric theo HU.

![Histogram gốc, histogram equalized và hàm ánh xạ](<Image Report/Histogram_Equalize_Graph.png>)

## Method và cấu hình model

Mô hình là **conditional EDM 3D U-Net** với residual blocks, GroupNorm, SiLU, sinusoidal noise embedding và self-attention ở bottleneck. Khi train, Gaussian noise được thêm vào patch sạch theo mức σ; patch motion cung cấp điều kiện. Mạng dự đoán ảnh sạch bằng weighted MSE. Optimizer cập nhật trọng số; EMA giữ checkpoint ổn định hơn.

Theo cấu hình baseline bạn cung cấp, paper train FP32 trên một NVIDIA A100 40 GB, batch 1 patch và cần khoảng 32 GB bộ nhớ. Project chạy hai phiên Kaggle, mỗi phiên khoảng 12 giờ, trên 2× NVIDIA T4. Để giảm bộ nhớ activation cho patch 3D, notebook dùng **AMP FP16 khi train và inference**. Đây là mixed precision: phép tính được autocast sang FP16 khi phù hợp, còn trọng số mô hình và trạng thái optimizer vẫn ở FP32. GradScaler được dùng khi train để hạn chế underflow. Mỗi T4 xử lý batch riêng; DDP tăng batch tổng thể lên 4 nhưng không gộp VRAM hai GPU thành một khối. Sai khác số học so với FP32 được theo dõi bằng Validation MAE.

| Thông số | Cấu hình project |
|---|---|
| Channels | 32, 64, 128, 128; 2 residual blocks mỗi stage |
| Input / output channels | 2 / 1 |
| Số tham số | **16.387.073 (≈16,39 triệu)** |
| Batch | 2 patch/GPU × 2 GPU DDP = 4 patch mỗi lần cập nhật |
| Optimizer | AdamW; learning rate 1e−4; weight decay 1e−4 |
| Training precision | AMP autocast FP16 + GradScaler; weights FP32; gradient clipping 1.0 |
| EDM | sigma_data = 0,5; ln σ ~ N(−1,2, 1,2²) |
| Heun sampling | 18 bước; σmin = 0,002; σmax = 80; ρ = 7 |
| EMA | decay 0,9995 |

Paper dùng DDPM++ U-Net 3D với patch 128 × 128 × 50, batch 1 và 50 bước sampling. Project dùng U-Net điều kiện tự triển khai với patch 96 × 96 × 48, batch tổng 4 và Heun 18 bước. Paper báo cáo một A100 40 GB; project dùng AMP FP16 để chạy patch 3D trên T4.

Trong mỗi batch, code lấy σ = exp(1,2z − 1,2), z ~ N(0,1), rồi tạo y = x₀ + σε. Weighted MSE dùng trọng số w(σ) = (σ² + σdata²)/(σ·σdata)², với σdata = 0,5.

### Pipeline huấn luyện — Diffusion Forward

Hình **Diffusion Forward** mô tả nhánh train: lấy patch sạch, thêm noise rồi học mạng khôi phục ảnh sạch với motion làm điều kiện. Hình baseline dùng patch khác; notebook project dùng 96 × 96 × 48.

![Pipeline huấn luyện Diffusion Forward](<Image Report/Diffusion_Forward_process_Pipeline_Images.png>)

### Pipeline chạy thực tế — Diffusion Reverse

Hình **Diffusion Reverse** mô tả nhánh inference: bắt đầu từ noise, dùng ảnh motion làm điều kiện, khử noise qua sampler rồi ghép lại volume. Notebook project chạy sliding window 96 × 96 × 48, stride 48 × 48 × 24, batch 4 patch và Heun 18 bước. Heun gọi mạng tối đa 35 lần cho mỗi patch, cộng với các patch chồng lấn nên thời gian xử lý volume dài hơn một lần forward U-Net.

![Pipeline chạy thực tế Diffusion Reverse](<Image Report/Diffusion_Reverse_process_Pipeline_Images.png>)

## Kết quả và benchmark

### Huấn luyện

Training chạy trong **hai phiên Kaggle, mỗi phiên khoảng 12 giờ**, trên 2 GPU NVIDIA T4; tổng thời gian khoảng 24 giờ. Timestamp trong metrics.csv trải 23 giờ 49 phút. Run đạt khoảng **153 epoch**. Epoch trong CSV bắt đầu từ 0; bảng dưới đây đã đổi sang cách đếm từ 1. Best Validation Brain MAE là **4,631 HU ở epoch 140**. Validation ở epoch 153 là 4,925 HU, nên dùng best EMA checkpoint thay cho checkpoint cuối.

Validation MAE được tính trên tối đa 8 patch validation đầu tiên; tập validation chọn crop ở giữa volume. Vì vậy 4,631 HU là kết quả trên các patch validation này, không phải trung bình toàn bộ 150 volume validation.

| Epoch | Train loss | Val Brain MAE (HU) |
|---:|---:|---:|
| 7 | 0,1148 | 15,8957 |
| 34 | 0,0653 | 6,7846 |
| 100 | 0,0447 | 4,9200 |
| **140** | **0,0404** | **4,6310 — tốt nhất** |
| 153 | 0,0523 | 4,9253 |

Với 1.200 cặp train và batch toàn cục 4, một epoch tương ứng khoảng 300 lần cập nhật. Notebook đặt trần huấn luyện tương đương khoảng 250 epoch; metrics.csv hiện lưu đến epoch 153 của run đã báo cáo.

### Test

[Result_Test_Set.csv](<Benchmark/Result_Test_Set.csv>) hiện có 75 dòng với test_idx lẻ từ 1 đến 149; đây là shard rank 1 trong đánh giá 2 GPU, còn thiếu 75 index chẵn của rank 0. Notebook dự kiến 150 ca. Bảng dưới đây tính từ 75 dòng đang có, chưa đại diện đủ toàn bộ test set. Brain mask dùng ground truth 0–100 HU; whole-head foreground dùng ground truth >−100 HU. Giá trị là mean ± độ lệch chuẩn.

| Metric | Trước correction | Sau correction |
|---|---:|---:|
| Brain MAE (HU) ↓ | 29,38 ± 10,88 | **7,25 ± 3,81** |
| Brain RMSE (HU) ↓ | 119,17 ± 29,87 | **30,36 ± 16,85** |
| Brain SSIM ↑ | 0,692 ± 0,085 | **0,797 ± 0,081** |
| Whole-head MAE (HU) ↓ | 77,11 ± 27,04 | **34,51 ± 16,68** |
| Whole-head RMSE (HU) ↓ | 214,59 ± 48,95 | **100,13 ± 39,84** |
| Whole-head SSIM ↑ | 0,822 ± 0,055 | **0,925 ± 0,041** |

MAE, RMSE và SSIM đều tốt hơn sau correction ở 75/75 dòng hiện có. MAE/RMSE tính theo voxel; SSIM được tính trên từng lát axial trong mask rồi lấy trung bình các lát có hơn 50 voxel mask. Đây là benchmark khôi phục ảnh mô phỏng, không phải độ chính xác phát hiện xuất huyết.

Thời gian trung bình trong CSV là **211 giây/volume** (3 phút 31 giây; min 210,22, max 212,16 giây). Bộ đếm này gồm đọc volume, resample, chạy mô hình, đổi LUT ngược và tính metric; không chỉ riêng thời gian forward của mạng. Metric được tính trên lưới 1 × 1 × 2,5 mm. Mười NIfTI mẫu được nội suy về shape đầu vào và lưu kèm affine/header ban đầu.

### Output test

Mỗi ảnh là so sánh Motion Input, HM-EDM, Static Ground Truth và Error Map. Mỗi output được đặt riêng và giữ kích thước gốc để đọc rõ.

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

## Giới hạn

- Benchmark hiện có 75/150 ca test; cần ghép đủ hai shard để chốt số cuối.
- Dữ liệu test đang dựa trên artefact mô phỏng; project chưa có reader study hay đánh giá trên portable CT thực tế.
- Inference mất khoảng 3,5 phút mỗi volume; spacing z là 2,5 mm.
- Mô hình image-domain không dùng raw sinogram làm ràng buộc. Với artefact nặng, mô hình có thể làm mượt hoặc tái tạo chi tiết nhỏ; cần đánh giá khả năng giữ tổn thương trước khi đo hiệu quả downstream.

## Tài liệu tham khảo

1. Chen, Z. et al. (2025). *Portable head CT motion artifact correction via diffusion-based generative model*. **Computerized Medical Imaging and Graphics**, 119, 102478. [PDF baseline](<Portable head CT motion artifact correction.pdf>).
2. Karras, T., Aittala, A., Aila, T., & Laine, S. (2022). *Elucidating the design space of diffusion-based generative models*. NeurIPS 2022.

Notebook và benchmark: [modal_ct_motion_sim_2.py](<modal_ct_motion_sim_2.py>), [brain-noise-gen.ipynb](<brain-noise-gen.ipynb>), [training-diffusion-brainct.ipynb](<training-diffusion-brainct.ipynb>), [benchmark-diffusion-model.ipynb](<benchmark-diffusion-model.ipynb>), [metrics.csv](<Benchmark/metrics.csv>), [Result_Test_Set.csv](<Benchmark/Result_Test_Set.csv>). Demo 2D riêng: [ct_motion_artifact_simulator.py](<ct_motion_artifact_simulator.py>).

