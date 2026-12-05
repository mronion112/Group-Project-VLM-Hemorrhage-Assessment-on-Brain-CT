# Báo cáo hướng dẫn đọc và sử dụng CT Motion Artifact Simulator V1

**Vị trí:** Block 2 — Preprocessing  
**Mã chạy chính:** [`ct_motion_artifact_simulator.py`](ct_motion_artifact_simulator.py)  
**Mục đích tài liệu:** giải thích chương trình đang làm gì, cách cấu hình/chạy, cách đọc các kết quả, và những giới hạn cần nhớ khi dùng.

---

## 1. Tóm tắt nhanh

Simulator nhận **một volume CT 3D NIfTI**, chọn một hay nhiều lát axial, mô phỏng máy CT thu dữ liệu ở nhiều góc trong khi đầu bệnh nhân chuyển động theo một trajectory đã cấu hình. Với mỗi lát, chương trình tạo sinogram khi đứng yên và sinogram khi đang chuyển động, tái tạo hai sinogram thành ảnh bằng ASTRA FBP, sau đó lưu ảnh so sánh và một số metric.

Luồng chính:

```mermaid
flowchart LR
    A[Volume NIfTI 3D] --> B[SimpleITK: đọc HU và geometry]
    B --> C[HU sang attenuation μ]
    C --> D[Lấy axial layer được chọn]
    D --> E[ASTRA forward projection mọi góc: clean]
    C --> F[Trajectory rigid motion theo góc]
    F --> G[Resample mặt phẳng từ volume 3D]
    G --> H[ASTRA forward projection từng góc: motion]
    E --> I[Sinogram clean]
    H --> J[Sinogram motion]
    I --> K[ASTRA CPU FBP, Ram-Lak]
    J --> L[ASTRA CPU FBP, Ram-Lak]
    K --> M[Ảnh và metrics so sánh]
    L --> M
```

**Hai ảnh FBP là hai lần tái tạo từ dữ liệu mô phỏng.** `Clean FBP reconstruction` được dựng từ sinogram sạch; `Motion FBP reconstruction` được dựng từ sinogram có chuyển động. Ảnh gốc được đưa vào panel riêng để tham khảo, không phải ảnh đầu vào của metric.

Đây là mô hình nghiên cứu **2D parallel-beam đơn giản hóa**. Nó không mô phỏng đầy đủ máy CT lâm sàng, không phát hiện xuất huyết, không làm diffusion denoising, và không kết luận lâm sàng.

## 2. Cài đặt và chạy

### 2.1 Chạy bằng pip

Mở terminal tại thư mục Block 2:

```bash
cd blocks/block-02-preprocessing
python -m pip install -r requirements.txt
python ct_motion_artifact_simulator.py --input "data/train_2/data/001.nii.gz"
```

Có thể truyền đường dẫn tuyệt đối cho `--input`. Nếu bỏ tùy chọn này, chương trình yêu cầu chọn NIfTI thủ công và liệt kê một số file tìm được trong `data/train_2/data`. Nó không tự chọn bệnh nhân.

Đầu ra được lưu mặc định dưới `blocks/block-02-preprocessing/CT_Motion_Experiment/`. Có thể đổi thư mục gốc bằng:

```bash
python ct_motion_artifact_simulator.py \
  --input "data/train_2/data/001.nii.gz" \
  --output-dir "./my_ct_motion_results"
```

Mỗi lần chạy tạo một thư mục con có case ID và timestamp. Kết quả trước đó không bị ghi đè.

### 2.2 Chạy thuần CPU

Code đã khóa `EXECUTION_DEVICE = "cpu"`. ASTRA dùng projector `linear` và thuật toán `FBP`; code không gọi `FP_CUDA`, `FBP_CUDA`, hay CUDA projector. **Không cần GPU.**

Lệnh pip ở trên chạy được trên máy không có GPU. Gói ASTRA pip có thể tải kèm CUDA runtime libraries, dù chương trình không dùng chúng. Nếu muốn bản ASTRA không kèm CUDA dependencies, có thể tạo môi trường Conda CPU-only:

```bash
conda create -n ct-motion-cpu -c conda-forge python=3.12 "astra-toolbox=*=py*" numpy matplotlib simpleitk scikit-image
conda activate ct-motion-cpu
```

Lệnh Conda này cài ASTRA CPU-only cùng các thư viện cần thiết, nên không cần cài thêm bằng `requirements.txt` trong môi trường đó. Xem thêm [`Motion_Simulator_README.md`](Motion_Simulator_README.md).

### 2.3 Chọn input và slice

Input mặc định được để trống có chủ ý:

```python
INPUT_NIFTI = None
```

Chọn ca qua `--input`, hoặc sửa cấu hình ở đầu script:

```python
INPUT_NIFTI = DATA_DIR / "001.nii.gz"
SELECTED_LAYERS = [14, 15]
```

`SELECTED_LAYERS` là index **0-based** theo trục z của SimpleITK. NumPy nhận volume theo thứ tự `[z, y, x]`, vì vậy layer 14 tương ứng `array[14, :, :]`. Mỗi ca có thể có độ sâu khác nhau; chương trình kiểm tra index trước khi tính. Ví dụ volume `001.nii.gz` có shape NumPy `(29, 512, 512)`, nên index hợp lệ là 0–28.

## 3. Cấu hình chính

Cấu hình dễ sửa nằm gần đầu file, sau phần import. Sau khi sửa một giá trị, chạy lại script để sinh một experiment mới.

| Nhóm | Biến | Tác dụng / giá trị mặc định |
|---|---|---|
| Input | `DATA_DIR` | Mặc định là `block-02-preprocessing/data/train_2/data`. |
| Input | `INPUT_NIFTI` | Để `None` để chọn bằng `--input`; không tự chọn case. |
| Output | `OUTPUT_DIR` | Gốc lưu kết quả, mặc định `CT_Motion_Experiment/`. |
| Slice | `SELECTED_LAYERS` | Các index z 0-based, mặc định `[14]`. Có thể chọn nhiều lớp. |
| Motion component | `MOTION_MODE` | Một trong `translation_xy`, `rotation_z`, `translation_z`; chọn trục/thành phần chuyển động. |
| Motion path | `MOTION_PATTERN` | `one_way` hoặc `round_trip`; chọn đường đi liên tục. Mặc định `round_trip`. |
| Translation XY | `TRANSLATION_X_MM`, `TRANSLATION_Y_MM` | Dịch trong mặt phẳng axial, đơn vị mm. Mặc định +2, +2. |
| Rotation | `ROTATION_ANGLE_DEG` | Quay quanh trục vật lý Z, đơn vị độ. Mặc định 5°. |
| Translation Z | `TRANSLATION_Z_MM` | Dịch theo trục superior/inferior vật lý, đơn vị mm. Mặc định +3. |
| Center | `ROTATION_CENTER_MM` | `None` dùng tâm volume; hoặc nhập tọa độ vật lý `(x, y, z)` mm. |
| Timing | `MOTION_START_ANGLE_DEG` | Góc bắt đầu đi ra từ vị trí gốc; mặc định 30°. |
| Timing | `MOTION_END_ANGLE_DEG` | Góc đạt displacement tối đa; trong round-trip đây là góc quay đầu; mặc định 90°. |
| Timing | `MOTION_RETURN_END_ANGLE_DEG` | Chỉ dùng cho round-trip; tại góc này displacement trở về 0; mặc định 120°. |
| Scan | `SCAN_DURATION_SECONDS` | Thời gian scan quy ước cho phép ánh xạ góc sang thời gian. Mặc định 1 giây. |
| Geometry | `NUM_ANGLES` | Số góc chiếu; mặc định 180 góc trên `[0°, 180°)`. |
| Geometry | `NUM_DETECTORS`, `DETECTOR_SPACING_MM` | Số detector và khoảng cách detector; mặc định 512 và 1 mm. |
| Reconstruction | `RECONSTRUCTION_SIZE` | Cạnh ảnh FBP đầu ra; mặc định 512. |
| Reconstruction | `FBP_FILTER` | V1 yêu cầu `ram-lak`. |
| Device | `EXECUTION_DEVICE` | V1 yêu cầu `cpu`; không có GPU path. |
| Attenuation | `MU_WATER_CM_INV` | Hệ số minh họa 0.02 cm⁻¹ cho nước. Đây không phải hiệu chuẩn scanner. |
| Display | `WINDOW_LEVEL_HU`, `WINDOW_WIDTH_HU` | Cửa sổ ảnh, mặc định level 40 HU, width 80 HU. |

Các tham số của mode không được chọn sẽ không tác động đến ca chạy. Ví dụ `MOTION_MODE = "translation_xy"` chỉ dùng X/Y; các giá trị `TRANSLATION_Z_MM` và `ROTATION_ANGLE_DEG` trong config không được áp dụng.

Để đổi mode, sửa đúng mode và tham số tương ứng. Ví dụ quay đầu 5°:

```python
MOTION_MODE = "rotation_z"
ROTATION_ANGLE_DEG = 5.0
```

Ví dụ dịch theo Z:

```python
MOTION_MODE = "translation_z"
TRANSLATION_Z_MM = 3.0
```

Hai loại đường đi được cấu hình riêng với thành phần chuyển động:

```python
# Một chiều: đi đều từ 0 đến đích trong 30°–90°, sau đó giữ ở đích.
MOTION_PATTERN = "one_way"
MOTION_START_ANGLE_DEG = 30.0
MOTION_END_ANGLE_DEG = 90.0

# Khứ hồi: đi ra từ 30° đến 90°, rồi đi đều về 0 trong 90°–120°.
MOTION_PATTERN = "round_trip"
MOTION_START_ANGLE_DEG = 30.0
MOTION_END_ANGLE_DEG = 90.0
MOTION_RETURN_END_ANGLE_DEG = 120.0
```

Với XY đích `(2, 2)` mm, chương trình dùng cùng một hệ số tiến độ cho cả hai thành phần: tại 30° là `(0,0)`, tại 60° là `(1,1)`, và tại 90° là `(2,2)`. Vì vậy vật thể đi trên một đường thẳng chéo; không nhảy tức thời từ gốc đến đích. Round-trip tiếp tục từ `(2,2)` tại 90° về `(0,0)` tại 120°. Mỗi nhánh là tuyến tính theo góc; nếu thời lượng hai nhánh khác nhau thì tốc độ theo độ ở nhánh về cũng khác. Với mode quay hoặc dịch Z, cùng hệ số tiến độ được áp vào góc quay hoặc độ dịch đó.

Ví dụ giá trị tại một số projection angle cho XY `(2,2)` mm:

| Góc | One-way | Round-trip |
|---:|---:|---:|
| 0°–trước 30° | `(0, 0)` | `(0, 0)` |
| 30° | `(0, 0)` | `(0, 0)` |
| 45° | `(0.5, 0.5)` | `(0.5, 0.5)` |
| 60° | `(1, 1)` | `(1, 1)` |
| 75° | `(1.5, 1.5)` | `(1.5, 1.5)` |
| 90° | `(2, 2)` | `(2, 2)` — điểm quay đầu |
| 105° | `(2, 2)` | `(1, 1)` |
| 120° trở đi | `(2, 2)` | `(0, 0)` |

Giữa hai góc được ghi trong bảng, displacement cũng được nội suy tuyến tính. Với round-trip, đoạn đi ra dài 60° nhưng đoạn về dài 30° theo cấu hình ví dụ; do vậy đường về đi nhanh gấp đôi theo đơn vị mm/độ. Muốn tốc độ theo góc hai chiều bằng nhau, đặt độ dài hai khoảng bằng nhau.

## 4. Chương trình xử lý dữ liệu như thế nào?

### 4.1 Đọc volume và metadata

`load_nifti_volume()` dùng SimpleITK để đọc ảnh 3D và tạo bản sao array HU kiểu float32. `inspect_volume()` ghi lại size, spacing, origin, direction matrix, kiểu pixel và thống kê HU. Ảnh gốc không bị ghi đè.

Layer index là index 0-based theo trục thứ ba của SimpleITK. Chương trình kiểm tra trục đó gần song song với trục superior/inferior vật lý trong giới hạn `AXIAL_ALIGNMENT_TOLERANCE_DEG` (mặc định 15°); volume vượt giới hạn bị từ chối để tránh chiếu nhầm mặt phẳng.

**HU vẫn là một giả định cần xác minh.** Cấu hình hiện ghi “dataset convention, verify source metadata”; đây là nhãn mô tả trong config, không phải một phép tự động chứng minh đơn vị. Với dataset mới, cần kiểm tra metadata nguồn trước khi coi pixel values là HU. Nếu nguồn đã được window/scale mà không giữ HU, không nên dùng phép đổi attenuation này.

### 4.2 HU sang attenuation

`convert_hu_to_mu()` áp dụng mô hình đơn năng lượng minh họa:

```text
HU < -1000 được clamp về -1000
μ = 0.02 × (1 + HU / 1000), đơn vị cm⁻¹
μ được bảo đảm không âm
```

Sinogram mô phỏng đường tích phân attenuation chứ không chiếu trực tiếp giá trị HU. Vì ASTRA geometry được quy đổi sang cm, hệ số attenuation vẫn nhất quán với cm⁻¹. `MU_WATER_CM_INV = 0.02` là giả định nghiên cứu, không phải calibration dữ liệu scanner.

### 4.3 Motion trajectory và rigid transform

`build_motion_trajectory()` ánh xạ góc chiếu sang thời gian tuyến tính:

```text
t(θ) = scan_duration × (θ − angle_start) / (angle_end − angle_start)
```

Sau đó tại mỗi góc, chương trình tạo một `MotionState` dùng cho toàn bệnh nhân. Chuyển động là xác định, không ngẫu nhiên. Vị trí được nội suy **tuyến tính từng đoạn**, liên tục tại điểm bắt đầu, điểm đạt đích và điểm quay đầu.

- `one_way`: trước góc bắt đầu displacement bằng 0; từ `MOTION_START_ANGLE_DEG` đến `MOTION_END_ANGLE_DEG`, displacement tăng đều từ 0 đến giá trị đích; sau đó giữ ở giá trị đích.
- `round_trip`: đi ra tuyến tính từ 0 đến đích trong khoảng start→end; đi về tuyến tính từ đích về 0 trong khoảng end→return-end; sau đó giữ ở 0.
- Tỉ lệ tiến độ được dùng giống nhau cho X và Y, nên vector `(dx, dy)` đi trên đường chéo thẳng. Ví dụ `(2,2)` mm có vector displacement `(0,0)` tại start, `(1,1)` tại nửa đoạn đi ra, và `(2,2)` tại end.
- Không còn `TRANSITION_MODE`, `TRANSITION_ANGLE_DEG`, `RETURN_TO_ORIGINAL` hay smoothstep; hai profile trên luôn tạo chuyển động liên tục, không giật đến đích.

Các hệ số nội suy cho góc `θ` là:

```text
f_out(θ) = (θ - start) / (end - start)                 khi start <= θ <= end
f_return(θ) = (return_end - θ) / (return_end - end)   khi end < θ < return_end
```

Mỗi hệ số được giới hạn trong `[0, 1]`. `one_way` dùng `f_out` rồi giữ `f=1`; `round_trip` dùng `f_out`, sau đó `f_return`, rồi giữ `f=0`. Với XY, `dx = TRANSLATION_X_MM × f` và `dy = TRANSLATION_Y_MM × f`.
- Translation và rotation được đặt trong physical coordinates LPS của SimpleITK, không đổi mm thành số pixel bằng phép chia đơn giản.
- Quay quanh tâm vật lý volume mặc định, hoặc `ROTATION_CENTER_MM` do người dùng nhập.
- Z translation là phép dịch 3D thật. Nó làm thay đổi phần giải phẫu được lấy mẫu tại mặt phẳng axial; không cộng/trừ HU và không dịch slice độc lập.

`apply_3d_transform_to_axial_plane()` dùng inverse transform vì SimpleITK resampler yêu cầu ánh xạ từ tọa độ output về input. Nó lấy mẫu một grid 3D có bề dày đúng một voxel tại layer cần đánh giá. Cách này cho cùng mặt phẳng kết quả như resample toàn bộ volume rồi lấy layer, nhưng không cấp phát lại toàn bộ volume ở mỗi projection angle.

### 4.4 Sinogram sạch và sinogram motion

Sinogram là ma trận có hàng tương ứng projection angle và cột tương ứng detector. Với cấu hình mặc định, shape là `(180, 512)`.

Ở mức khái niệm, phép chiếu song song tại góc `θ` cộng attenuation dọc mỗi đường tia: `P(t, θ) = ∫ μ(x, y) δ(t − x cos θ − y sin θ) dx dy`. Kết quả của nhiều đường detector tại nhiều góc được xếp thành sinogram. FBP lọc các projection (Ram-Lak) rồi back-project chúng để ước lượng lại ảnh `μ(x, y)`.

- `generate_clean_sinogram()`: lấy layer gốc, đổi sang attenuation, rồi forward-project một lần qua toàn bộ các góc bằng ASTRA.
- `generate_motion_sinogram()`: lặp từng góc. Tại góc đó, nó lấy trạng thái motion, resample mặt phẳng từ volume 3D, rồi forward-project đúng một góc và đặt vector detector vào hàng tương ứng.
- Các trạng thái transform lặp lại được cache để tránh resample cùng một mặt phẳng nhiều lần.

Vì vậy motion sinogram xuất phát từ object state thay đổi theo góc. Nó **không** được tạo bằng cách thêm Gaussian noise vào sinogram sạch hoặc biến đổi một sinogram sau cùng.

### 4.5 FBP và ảnh so sánh

`reconstruct_fbp()` chạy ASTRA FBP trên CPU, dùng cùng geometry, angles và Ram-Lak cho cả clean/motion sinogram. Không lọc ramp thủ công thêm lần nữa. Kết quả attenuation được đổi ngược sang HU-equivalent để hiển thị.

`plot_image_comparison()` tạo bốn panel:

1. Original CT: lát HU từ volume nguồn.
2. Clean FBP reconstruction: FBP của sinogram sạch.
3. Motion FBP reconstruction: FBP của sinogram chuyển động.
4. Difference: clean reconstruction trừ motion reconstruction.

Ba ảnh đầu dùng chung cửa sổ WL/WW. Clean FBP có thể không giống y hệt Original CT do ảnh FBP được tạo từ mô hình 2D song song, số góc hữu hạn, detector sampling, attenuation approximation và interpolation.

## 5. Ý nghĩa các outputs

Mỗi experiment nằm trong thư mục riêng:

```text
CT_Motion_Experiment/<case_id>_<timestamp>/
├── Configuration/experiment_config.json
├── Motion/motion_trajectory.png
├── Layer_<index>/
│   ├── Original_CT.png
│   ├── Clean_Sinogram.png
│   ├── Motion_Sinogram.png
│   ├── Sinogram_Comparison.png
│   ├── Clean_Reconstruction.png
│   ├── Motion_Reconstruction.png
│   ├── Image_Comparison.png
│   ├── Difference.png
│   ├── Clean_Sinogram.npy
│   └── Motion_Sinogram.npy
└── Evaluation/
    ├── Metrics.csv
    └── Experiment_Summary.txt
```

| File | Cách đọc |
|---|---|
| `experiment_config.json` | Input path/hash, volume geometry, layer indices, motion, projection/reconstruction settings, software versions, metrics và artifact hashes. Lưu cùng kết quả để biết chính xác thí nghiệm đã chạy thế nào. |
| `motion_trajectory.png` | Displacement hoặc rotation theo projection angle; chỉ vẽ đường liên quan đến mode đang chạy. |
| `Original_CT.png` | Slice nguồn trong HU với WL/WW đã cấu hình. |
| `Clean_Sinogram.png` | Sinogram sạch. Trục ngang detector position (mm), trục dọc projection angle. |
| `Motion_Sinogram.png` | Sinogram tổng hợp khi head motion thay đổi trong lúc scan. Màu scale dùng chung với clean. |
| `Sinogram_Comparison.png` | Hai sinogram cạnh nhau, chung color scale để đối chiếu. |
| `Clean_Reconstruction.png` | Ảnh HU-equivalent tái tạo từ clean sinogram. |
| `Motion_Reconstruction.png` | Ảnh HU-equivalent tái tạo từ motion sinogram. |
| `Difference.png` | Pixel clean reconstruction trừ motion reconstruction; thang màu đối xứng quanh 0. |
| `Image_Comparison.png` | Bốn ảnh ở trên trong cùng figure. Đây thường là ảnh mở đầu tiên để xem nhanh. |
| `*_Sinogram.npy` | Mảng số sinogram có thể nạp bằng `numpy.load()` để phân tích tiếp. |
| `Metrics.csv` | Một hàng mỗi layer, gồm MAE, RMSE, PSNR, SSIM. |
| `Experiment_Summary.txt` | Bản tóm tắt dễ đọc cho người dùng. |

## 6. Metrics và cách diễn giải

Metrics so sánh **clean FBP reconstruction với motion FBP reconstruction**, không so sánh với mask tổn thương và không so sánh trực tiếp với Original CT. Trước khi tính, hai ảnh FBP được đổi sang HU-equivalent rồi clip theo cửa sổ ảnh. Mặc định level 40 HU, width 80 HU, do đó dải metric là `[0, 80]` HU (`WL ± WW/2`).

- **MAE (HU):** sai khác tuyệt đối trung bình; thấp hơn nghĩa là hai reconstruction gần nhau hơn theo metric đã chọn.
- **RMSE (HU):** căn trung bình bình phương sai khác; nhấn mạnh sai số lớn hơn MAE.
- **PSNR (dB):** chuyển RMSE và fixed `METRIC_DATA_RANGE_HU` thành thang dB; giá trị cao hơn nghĩa là sai khác thấp hơn theo thiết lập đó.
- **SSIM:** tương đồng cấu trúc, thường nằm gần 0–1; gần 1 nghĩa là cấu trúc hai ảnh tương đồng hơn. SSIM không chứng minh chi tiết giải phẫu đúng.

Các metric này **không phải độ chính xác lâm sàng**, không đo khả năng phát hiện xuất huyết và không đo độ trung thực với CT gốc. Nếu thay WL/WW hoặc metric range, so sánh qua các lần chạy có thể không còn tương đương.

### Kết quả ví dụ cũ trong workspace

Thư mục `001_20261119_231750` được tạo **trước khi trajectory được đổi sang nội suy tuyến tính liên tục**. Giữ nó làm lịch sử, không ghi đè. Có thể mở [summary cũ](CT_Motion_Experiment/001_20261119_231750/Evaluation/Experiment_Summary.txt), [metrics CSV cũ](CT_Motion_Experiment/001_20261119_231750/Evaluation/Metrics.csv), và [ảnh bốn panel cũ](CT_Motion_Experiment/001_20261119_231750/Layer_14/Image_Comparison.png). Các metric dưới đây thuộc phiên bản chuyển động trước, **không phải kết quả của one-way/round-trip mới**.

| Metric — layer 14 | Giá trị trong lần chạy |
|---|---:|
| MAE | 1.7779 HU |
| RMSE | 7.5520 HU |
| PSNR | 20.5006 dB |
| SSIM | 0.9603 |

Lần chạy cũ dùng `dx=+2 mm`, `dy=+2 mm`, tối đa 2.828 mm displacement trong mặt phẳng, từ 30° đến 90° với trajectory cũ. Chạy lại script sau cập nhật sẽ sinh thư mục timestamp mới với profile hiện tại `round_trip` (30°→90°→120°). Metric mới chỉ được tạo khi chạy lại chương trình; đây vẫn là nghiên cứu mô phỏng, không phải benchmark tổng quát cho 100 ca hay bằng chứng về chất lượng chẩn đoán.

## 7. Cấu trúc code

| Nhóm hàm | Tên hàm | Vai trò |
|---|---|---|
| Config/input | `get_config`, `resolve_input_path`, `validate_config` | Tạo config chạy, chọn input và kiểm tra tham số. |
| NIfTI/metadata | `load_nifti_volume`, `inspect_volume`, `extract_axial_slice` | Đọc 3D, giữ HU, lấy metadata và kiểm tra layer/orientation. |
| Intensity | `convert_hu_to_mu`, `attenuation_to_hu` | Đổi HU↔attenuation cho mô phỏng/hiển thị. |
| Motion | `build_motion_trajectory`, `build_*_transform`, `build_motion_transform` | Tạo trạng thái theo góc và rigid transform LPS. |
| Resampling | `make_axial_reference`, `apply_3d_transform_to_axial_plane` | Lấy mẫu đúng axial plane từ volume 3D đã biến đổi. |
| ASTRA | `_astra_volume_geometry`, `_forward_project`, `generate_*_sinogram`, `reconstruct_fbp` | Tạo geometry, projection và FBP CPU. |
| Evaluation | `calculate_metrics`, `_metric_window` | So sánh clean/motion reconstruction trong dải HU cố định. |
| Visualization | `plot_motion_trajectory`, `plot_sinogram_comparison`, `plot_image_comparison` | Vẽ trajectory, sinogram và ảnh. |
| Saving/orchestration | `create_unique_experiment_dir`, `sha256_file`, `run_experiment`, `main` | Không ghi đè thí nghiệm cũ, lưu artifact/hash và điều phối toàn pipeline. |

Nếu muốn đọc source theo thứ tự, bắt đầu từ cấu hình đầu file, sau đó đọc `run_experiment()`. Hàm này gọi lần lượt load/validate → attenuation → trajectory → projection → reconstruction → visualization/metrics → save. Các hàm tính toán chuyên biệt nằm phía trên `run_experiment()`.

## 8. Những gì chương trình chưa làm

- Không mô phỏng fan-beam hoặc cone-beam scanner, detector physics, spectrum/polyenergetic effects, scatter, noise, gantry geometry hay reconstruction pipeline lâm sàng.
- Không forward-project full 3D acquisition. Mỗi axial layer được mô phỏng bằng mô hình 2D parallel-beam; chỉ motion sampling dùng geometry volume 3D để lấy layer sau rigid transform.
- Không huấn luyện hoặc chạy diffusion model; không sửa motion artifact trở lại ảnh sạch.
- Không dùng label mask có trong dataset, không tạo lesion metrics và không đánh giá model phát hiện ICH.
- Không tự xác minh intensity là HU từ manifest/DICOM. `INPUT_INTENSITY_STATUS` hiện là metadata mô tả, người dùng phải kiểm tra nguồn.
- Không bảo đảm kết quả của approximation `MU_WATER_CM_INV` tương ứng calibration scanner thật.
- Chỉ đánh giá các layer người dùng chỉ định; metric layer không đại diện toàn volume.

## 9. Lỗi thường gặp

| Thông báo / triệu chứng | Nguyên nhân thường gặp và cách xử lý |
|---|---|
| `Missing required package(s)` | Cài `requirements.txt` trong đúng Python environment, hoặc tạo môi trường Conda CPU như mục 2.2. |
| `Select an input NIfTI manually` | Thêm `--input path/to/case.nii.gz` hoặc điền `INPUT_NIFTI`. |
| Input không tồn tại / không phải `.nii.gz` | Kiểm tra đường dẫn tương đối theo working directory hoặc dùng đường dẫn tuyệt đối. |
| Layer ngoài depth | Xem chiều sâu volume trong summary; layer dùng index 0-based. |
| `Unsupported volume orientation` | Trục index 2 lệch hơn tolerance 15° so với superior/inferior; dùng dữ liệu axial phù hợp hoặc phát triển nhánh reorientation riêng. |
| Detector span nhỏ hơn image diagonal | Tăng `NUM_DETECTORS` hoặc `DETECTOR_SPACING_MM`; không để field of view bị cắt. |
| ASTRA projection/FBP error | Kiểm tra môi trường cài ASTRA, geometry và dependency compatibility; lỗi ASTRA được bọc thành message ở terminal. |
| Chạy lâu trên CPU | Mỗi layer có 180 projection motion mặc định cùng hai FBP. Có thể giảm `NUM_ANGLES` để thử nhanh, nhưng thay đổi này làm thay đổi sampling và kết quả. |

## 10. Quy trình sử dụng đề xuất

1. Xác nhận NIfTI cần chạy và intensity có phải HU không.
2. Chọn `INPUT_NIFTI`/`--input` và các layer hợp lệ.
3. Chọn đúng một motion mode, cấu hình magnitude, angular interval, transition và return behavior.
4. Giữ geometry mặc định cho lần chạy đầu; sau đó mới thay số góc/detector/reconstruction size.
5. Chạy CPU và mở `Layer_<index>/Image_Comparison.png` trước để xem trực quan.
6. Đối chiếu `Sinogram_Comparison.png`, trajectory, `Metrics.csv` và config JSON.
7. Ghi rõ mọi thay đổi config khi báo cáo kết quả; chỉ so metrics giữa các runs có cùng window/range/geometry.
8. Không diễn giải metric như hiệu quả phát hiện xuất huyết hoặc bằng chứng lâm sàng.

## 11. Tài liệu liên quan

- [README chạy nhanh](Motion_Simulator_README.md)
- [Guide Block 2](Guide.md)
- [Report tổng thể Block 2](Report.md)
- [Script simulator](ct_motion_artifact_simulator.py)
