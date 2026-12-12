# Report Block 3: Deep Learning (Phát hiện, Phân loại và Phân đoạn Xuất huyết não 3D)

**Tài liệu đi kèm:** [Bản Word đầy đủ (kèm hình &amp; bảng)](docs/Report_Block3_Full.docx) | [Kho PDF bài báo gốc](docs/papers/README.md) | [Bảng so sánh đa thuật toán](results/BENCHMARK_REPORT.md)

---

## 1. Tổng quan và Trạng thái thực nghiệm

Block 3 nhận ảnh chụp CT sọ não không cản quang (NCCT, từ Block 2) và thực hiện **2 nhiệm vụ học sâu** trên cùng một ca bệnh 3D:

| Nhiệm vụ                                                                                               | Input                         | Output giao Block 4 & 5 + File kết quả                                                                                                                                                                                                                                                                                                                                                                      | Kết quả chính thức trên 30 ca Test độc lập                                                                                                                                    |
| :----------------------------------------------------------------------------------------------------- | :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Phần 1: Phân loại (`Classification`)** ([Notebook 02](notebooks/02_Block3_Classification.ipynb))     | Chuỗi lát CT 3D (`512x512xZ`) | [`findings.json` (Schema)](tools/configs/findings.schema.json) \| [Guide.md](Guide.md)**Kết quả:** [Biểu đồ ROC](docs/figures/test_roc_curves.png) \| [CSV Phần 1](results/benchmark_summary_cls.csv) \| [JSON tổng hợp](results/benchmark_summary.json) \| [Kho `.zip`](results/experiments/README.md)                                                                                                     | Độ nhạy phát hiện ca bệnh`Any_ICH`: **100.0% (30/30)**; Slice Mean AUROC 6 nhãn: **0.8840**; Case 4 thể phổ biến: AUROC **0.8702**, Macro-F1 **0.7236**                       |
| **Phần 2: Phân đoạn 3D (`Segmentation 0..5`)** ([Notebook 03](notebooks/03_Block3_Segmentation.ipynb)) | Chuỗi lát CT 3D (`512x512xZ`) | `mask_ich.nii.gz` (`0/1`) + `mask_subtype.nii.gz` (`0..5`) ([Interface Contract](../../docs/INTERFACE_CONTRACT.md))**Kết quả:** [Biểu đồ Dice/mL](docs/figures/test_dice_distribution.png) \| [Ảnh 5 màu](docs/figures/test_seg_visualizations.png) \| [CSV Phần 2](results/benchmark_summary_seg.csv) \| [BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) \| [Kho `.zip`](results/experiments/README.md) | Whole-ICH**Median Dice = 0.6984** (**Mean = 0.6202**, ổ lớn `>25 mL` đạt **0.7791**); Thể tích **Pearson `r = 0.9795`**, **MAE = 6.36 mL**; 5-Subtype Macro Global **0.4870** |

> **Chi tiết:** [Giải thích AUROC &amp; nơi xem từng số trong kết quả train](docs/explanations/04_auroc_roc_va_noi_xem_ket_qua_phan_loai.md)

---

## 2. Dữ liệu

- **Nguồn dữ liệu:** Bộ **BHSD (Brain Hemorrhage Segmentation Dataset)** gồm **`192` ca CT 3D của `191` bệnh nhân** ([Bài báo gốc BHSD 2023 (PDF)](docs/papers/BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf) | [Chi tiết từng cột CSV](manifests/README.md)).
- **Cấu trúc mỗi ca:** Mỗi file NIfTI (`.nii.gz`) là ảnh CT 3D của 1 bệnh nhân gồm khoảng 30 lát cắt xếp từ đáy sọ lên đỉnh đầu, kèm bản đáp án tô màu từng điểm ảnh 3D (voxel) do bác sĩ vẽ sẵn (`0=Nền, 1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH`).
- **Cách chia tập theo bệnh nhân (`0%` trùng người):** Toàn bộ lát cắt của 1 người được giữ nguyên trong cùng 1 tập, không cắt lẻ lát của cùng 1 bệnh nhân đưa sang vừa học vừa thi (tránh mô hình nhìn quen hộp sọ của người đó dẫn đến điểm thi cao giả tạo):
  - **Train (`134` ca):** Dữ liệu để mô hình học.
  - **Validation (`28` ca):** Dữ liệu chấm thử để chọn mô hình tốt nhất và chốt ngưỡng cắt.
  - **Test (`30` ca):** Dữ liệu giấu kín hoàn toàn, chỉ mở chấm 1 lần cuối cùng.

| Tập dữ liệu    |  Số ca (bệnh nhân)  | Any ICH |  EDH   |  SDH   |   SAH   |   IPH   |   IVH   |
| :------------- | :-----------------: | :-----: | :----: | :----: | :-----: | :-----: | :-----: |
| **Train**      | **134** (133 người) |   134   |   16   |   48   |   75    |   89    |   74    |
| **Validation** |  **28** (28 người)  |   28    |   3    |   10   |   20    |   20    |   16    |
| **Test**       |  **30** (30 người)  |   30    |   4    |   12   |   14    |   18    |   14    |
| **Tổng cộng**  | **192** (191 người) | **192** | **23** | **70** | **109** | **127** | **104** |

> **Đặc thù dữ liệu BHSD:** Cả 192/192 bệnh nhân đều có xuất huyết ở mức cả ca (`Any_ICH = 1`). Ở **mức từng lát cắt**, dữ liệu vẫn có đủ cả lát chứa máu (`364/1,015` lát Test) và lát sạch (`651/1,015` lát Test) để đo độ chính xác phân biệt lát lành với lát máu.

---

## 3. Phương pháp tổng quan và Lý do chọn

```mermaid
flowchart LR
    IN["CT 3D 512x512<br/>3 cửa sổ x 3 lát (9 kênh 2.5D)"] --> P1["Phần 1: ResNet-34 2.5D<br/>+ Bi-GRU đọc chuỗi trục Z"]
    IN --> P2["Phần 2: SegResNetDS 2.5D<br/>6 lớp 0..5 + lọc nhiễu 3D"]
    P1 --> OUT1["findings.json<br/>(Có/Không + 5 thể)"]
    P2 --> OUT2["mask_ich + mask_subtype<br/>(Block 4 tính mL, Block 5 VLM)"]
```

### 3.1. Tiền xử lý 3 Cửa sổ CT và Biểu diễn 2.5D (9 kênh ở độ phân giải gốc 512x512)

1. **Cắt 3 cửa sổ CT (`Brain`, `Subdural`, `Bone`):** Chiếu dải giá trị tia X gốc (`-1024..+3071 HU`) qua 3 khe hẹp (`[0, 80]`, `[-20, 180]`, `[-800, 2000] HU`) rồi quy đổi về `0..255` thành 3 kênh ảnh R-G-B, để phóng đại độ tương phản giúp nhìn rõ đồng thời nhu mô não, máu sát hộp sọ và bản xương trên cùng một lát cắt.
2. **Ghép 3 lát liên tiếp (`2.5D = 9 kênh`):** Với lát giữa `z`, ghép `(z-1, z, z+1)` x 3 cửa sổ để mạng 2D quan sát được tính liên tục theo chiều sâu trục Z.

> **Chi tiết:** [Cửa sổ CT, vật lý Hounsfield Unit &amp; đối chiếu bài báo SeuTao](docs/explanations/02_ct_multi_windowing_hu_and_seutao.md) | [Logic công thức Min-Max Scaling](docs/explanations/03_min_max_scaling_formula_logic.md)

![Minh họa trực quan 3 cửa sổ CT và ghép 3 lát 2.5D](docs/figures/fig1_preprocessing_3windows_25d.png)
_Hình 1: Luồng tiền xử lý trên ca thật `ID_c9d6fdc6` (lát `z = 24`): từ ảnh CT thô -> tách 3 cửa sổ (`Brain`, `Subdural`, `Bone`) -> ghép 3 lát liên tiếp thành đầu vào 9 kênh 2.5D._

### 3.2. Phân loại xuất huyết não (Classification)

1. **Giai đoạn 1 (`ResNet-34 2.5D`):** Đọc từng cụm 3 lát cắt (`9 kênh`) để dự đoán xác suất nháp 6 nhãn và trích xuất vector đặc trưng cho từng lát.
2. **Giai đoạn 2 (`SeuTaoSequenceModel`):** Đọc toàn bộ chuỗi lát cắt của ca bệnh từ đáy sọ lên đỉnh đầu (`Dilated Conv1D` + `Bi-GRU 2 lớp`), hòa trộn `blend` (`50%` Giai đoạn 1 + `50%` Giai đoạn 2) và lấy trung bình 2 lát cao nhất (`top2_mean`) để kết luận mức bệnh nhân.
3. **Dẫn chứng gốc:** Trong bài báo đội vô địch RSNA 2019 ([Wang, Shen et al., 2021](docs/papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf)), việc ghép tầng chuỗi `GRU` giúp nâng `AUC` trên `RSNA Batch-1` từ `0.961` (`2D-CNN`) lên `0.975` (`+ 2 Seq Models`) và đạt `0.988` khi ensemble (`Batch-2 log-loss = 0.04383`).

> **Chi tiết:** [Tại sao cần 2 giai đoạn &amp; Cơ chế `Conv1D`, `Bi-GRU 2 lớp`, `Residual`, `Deep Supervision`](docs/explanations/05_seutao_stage2_sequence_model_bi_gru_dilated_conv1d.md) | [Mở rộng `ResNet-34 conv1` từ 3 kênh lên 9 kênh &amp; Chuẩn hóa ImageNet](docs/explanations/01_resnet34_conv1_3ch_to_9ch_and_imagenet_norm.md)

![Sơ đồ luồng xử lý Phần 1: ResNet-34 2.5D + Bi-GRU trên ca thật](docs/figures/fig2_part1_classification_workflow.png)
_Hình 2: Sơ đồ hoạt động đầy đủ của Phần 1 (`ResNet-34 2.5D` + `SeuTaoSequenceModel`) theo dấu ca Test `ID_c9d6fdc6` qua từng tầng đến file `findings.json`._

### 3.3. Phân đoạn vùng máu 5 màu (Segmentation 0..5)

1. **Kiến trúc chính (`MONAI SegResNetDS 2.5D`):** Nhận ảnh `9 kênh` đầu vào, phân đoạn trực tiếp 6 lớp (`0=Nền, 1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH`) theo cấu trúc encoder-decoder kèm giám sát sâu 3 tầng.
2. **Huấn luyện & Hậu xử lý 3D:** Huấn luyện `80 epochs` trên Modal A100 có nhân bản thêm lát lớp hiếm `EDH`, khóa ngưỡng hậu xử lý 3D trên `28` ca Validation (`th = 0.40`, `min_cc = 20` voxels), và khôi phục về lưới NIfTI gốc để xuất `mask_ich.nii.gz` (`0/1`) + `mask_subtype.nii.gz` (`0..5`).
3. **Dẫn chứng gốc:** Trong giải MICCAI INSTANCE 2022 ([NVIDIA NVAUTO, `arXiv:2209.10648`](docs/papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf); [Tổng kết MedIA 2023](docs/papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf)), `MONAI SegResNet` 2D (3 tầng Deep Supervision, đầu vào 3 lát x 3 cửa sổ) đạt **5-fold CV `0.7959`** và **Hạng 1 chỉ số Dice trên Hidden Test (`72.06%`)**, vượt cả 7 đội dùng mạng `3D` trên dữ liệu CT lát dày `5.0 mm`.

![Sơ đồ luồng xử lý Phần 2: SegResNetDS 2.5D phân đoạn 5 màu trên ca thật](docs/figures/fig3_part2_segresnetds_workflow.png)
_Hình 3: Kiến trúc chữ U `MONAI SegResNetDS 2.5D`, hậu xử lý 3D (`th = 0.40, min_cc = 20`) và ảnh đầu ra thực tế (`mask_subtype` 5 màu + `mask_ich` nhị phân cho Block 4) trên ca `ID_c9d6fdc6`._

---

## 4. Kết quả

### 4.1.`Classification` `30` ca / `1,015` lát cắt

| Nhãn phân loại              |      Slice AUROC      | Slice Sens / Spec |         Case AUROC         | Case Sens / Spec |      Case F1      | Ghi chú hỗ trợ (Slice / Case)            |
| :-------------------------- | :-------------------: | :---------------: | :------------------------: | :--------------: | :---------------: | :--------------------------------------- |
| **`Any_ICH` (Có/Không)**    |      **0.9381**       |   87.1% / 84.6%   |       N/A*(1 nhãn)*        | **100.0%** / N/A |     **1.000**     | 364/1,015 lát\| **30/30 ca**             |
| **`IPH` (Trong nhu mô)**    |      **0.9720**       |   81.7% / 96.7%   |         **0.9028**         |  77.8% / 91.7%   |     **0.848**     | 131/1,015 lát\| 18/30 ca                 |
| **`IVH` (Trong não thất)**  |      **0.9605**       |   82.2% / 95.1%   |         **0.9152**         |  100.0% / 50.0%  |     **0.778**     | 101/1,015 lát\| 14/30 ca                 |
| **`SAH` (Dưới nhện)**       |      **0.9433**       |   83.0% / 88.8%   |         **0.8527**         |  100.0% / 31.3%  |     **0.718**     | 147/1,015 lát\| 14/30 ca                 |
| **`SDH` (Dưới màng cứng)**  |      **0.8538**       |   65.5% / 87.4%   |         **0.8102**         |   91.7% / 5.6%   |       0.550       | 148/1,015 lát\| 12/30 ca                 |
| **`EDH` (Ngoài màng cứng)** |        0.6364         |   20.7% / 88.9%   |           0.3269           |  25.0% / 73.1%   |       0.167       | 29/1,015 lát\| **4/30 ca**               |
| **Tổng hợp**                | **TB 6 nhãn: 0.8840** |         -         | **4 thể phổ biến: 0.8702** |        -         | **4 thể: 0.7236** | 5 thể cả EDH: AUROC`0.7615`, F1 `0.6122` |

![Đường cong ROC thực nghiệm Phần 1 trên 30 ca Test](docs/figures/test_roc_curves.png)
_Hình 4: Đường cong ROC thực nghiệm Phần 1 trên tập Test độc lập (trái: mức lát cắt 6 nhãn, `n = 1,015`; phải: mức ca bệnh 5 thể, `n = 30`)._

### 4.2. Segmentation 3D Đa lớp `0..5` (`Segmentation`, `30` ca Test)

| Phân tầng toàn khối (`Whole-ICH`)                          |    Số ca    |         Mean 3D Dice         |      Median 3D Dice (IQR)      |  Median HD95   |  Volume MAE   |  Pearson`r`  |
| :--------------------------------------------------------- | :---------: | :--------------------------: | :----------------------------: | :------------: | :-----------: | :----------: |
| **Validation**                                             |    `28`     |            0.5759            |    0.5758 (`0.393 - 0.798`)    |    17.27 mm    |    6.76 mL    |    0.9276    |
| **Test**                                                   |  **`30`**   |         **`0.6202`**         | **`0.6984`** (`0.522 - 0.789`) | **`11.36 mm`** | **`6.36 mL`** | **`0.9795`** |
| Test: Ổ lớn (`> 25 mL`) / Vừa (`5-25 mL`) / Nhỏ (`< 5 mL`) | 12 / 8 / 10 | **0.7791** / 0.6560 / 0.4009 |  **0.7648** / 0.7017 / 0.5085  |       -        |       -       |      -       |

> **Chú thích chỉ số:**
>
> - **`Whole-ICH`:** gộp cả 5 thể xuất huyết (`1..5`) thành một khối máu chung để đánh giá AI khoanh đúng vùng chảy máu so với bác sĩ.
> - **`Mean 3D Dice` & `Median 3D Dice (IQR)`:** độ trùng khớp 3D giữa khối AI tô và khối bác sĩ tô (thang `0..1`, càng gần `1` càng tốt). `Median` (`0.6984`) là mức trung vị 30 ca, `IQR` (`0.522 - 0.789`) là khoảng của 50% ca ở giữa; `Median` cao hơn `Mean` (`0.6202`) vì có 2 ca ổ rất nhỏ bị trượt về `0` kéo trung bình cộng xuống.
> - **`Median HD95` (`11.36 mm`):** sai số đường viền giữa mép khối AI và bác sĩ sau khi bỏ 5% điểm nhiễu xa nhất (càng gần `0 mm` càng tốt; lát CT dày `5 mm` nên lệch 1 đến 2 lát theo chiều dọc đã tăng `5 - 10 mm`).
> - **`Volume MAE` (`6.36 mL`):** sai số tuyệt đối trung bình về thể tích máu AI đo so với bác sĩ (càng gần `0 mL` càng tốt).
> - **`Pearson r` (`0.9795`):** hệ số tương quan tuyến tính giữa thể tích AI đo và thể tích thật trên 30 ca (thang `-1..1`, càng gần `1` càng bám sát xu hướng).

- **Phân đoạn từng màu (`5-Subtype Macro Global 3D Dice = 0.4870`):** `2: IPH` (**0.7636**, 18 ca), `5: SDH` (**0.6594**, 12 ca), `3: IVH` (**0.5531**, 14 ca), `4: SAH` (**0.3965**, 14 ca), `1: EDH` (**0.0624**, 4 ca).

![Phân bố Dice và Tương quan thể tích Phần 2](docs/figures/test_dice_distribution.png)
_Hình 5: (Trái) Quá trình hội tụ 3D Dice trên Validation qua 80 epochs (`Whole-ICH` ổn định quanh `0.55 - 0.57`, `5-Subtype Macro` quanh `0.44 - 0.46`). (Giữa) Biểu đồ cột phân bố `Whole-ICH 3D Dice` của 30 ca Test tập trung dày ở `0.6 - 0.9`, có 2 ca ổ nhỏ ở `0.0 - 0.1` kéo `Mean = 0.620` lệch trái so với `Median = 0.698`. (Phải) Biểu đồ chấm thể tích `GT vs Pred`: 29/30 ca bám sát đường chéo lý tưởng (`r = 0.9795`, `MAE = 6.36 mL`), chỉ 1 ca lớn (`~162 mL`) bị đo thiếu còn `~101 mL`._

![Đối chiếu phóng to 3 ca Test thực tế (CT gốc vs Bác sĩ vs AI 5 màu)](docs/figures/fig4_test_cases_zoomed_comparison.png)
_Hình 6: Đối chiếu phóng to 3 ca Test thực tế (`ID_b1d5d5e8`: Dice `0.9303`, `ID_c9d6fdc6`: Dice `0.9128`, `ID_6c70bf18`: Dice `0.6919`) đặt cạnh đáp án bác sĩ và dự đoán 5 màu của AI._

![Đối chiếu trực quan phân đoạn 5 màu trên các ca Test](docs/figures/test_seg_visualizations.png)
_Hình 7: Bảng tổng quan 6 ca Test đầy đủ (gồm cả 2 ca thấp nhất có ổ siêu nhỏ hoặc `EDH`) theo 5 màu: `1=EDH` (Vàng), `2=IPH` (Đỏ), `3=IVH` (Xanh ngọc), `4=SAH` (Xanh lá), `5=SDH` (Tím hồng)._

---

## 5. So sánh các phương pháp

### 5.1. Bảng tổng hợp Benchmark Tự động (Đa thuật toán trên cùng tập `134/28/30`)

<!-- AUTO-BENCHMARK-START -->

_[results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md)._

#### So sánh Các thuật toán Phân loại (`Classification`, 30 ca Test)

| Thử nghiệm                  | Nguồn            | Backbone & Stage 2    | Slice Mean AUROC (6) | Case`Any_ICH` Sens | Case 4-Sub AUROC | Case 5-Sub AUROC |
| :-------------------------- | :--------------- | :-------------------- | :------------------: | :----------------: | :--------------: | :--------------: |
| `cls_resnet34_seq_official` | Modal / Official | `resnet34` (+ Bi-GRU) |      **0.8840**      |       100.0%       |    **0.8702**    |      0.7615      |

#### So sánh Các thuật toán Phân đoạn (`Segmentation 2D / 2.5D / 3D`, 30 ca Test)

| Thử nghiệm                          | Nguồn                 | Kiến trúc / Chiều          | Whole Median Dice | Whole Mean Dice | Volume MAE (mL) | Pearson`r` | 5-Sub Macro Global |
| :---------------------------------- | :-------------------- | :------------------------- | :---------------: | :-------------: | :-------------: | :--------: | :----------------: |
| `seg_segresnetds_25d_80ep_official` | Modal A100 / Official | `segresnetds` / 2.5d (9ch) |    **0.6984**     |   **0.6202**    |    **6.36**     | **0.9795** |     **0.4870**     |

<!-- AUTO-BENCHMARK-END -->

### 5.2. Đối chiếu tiến bộ nội bộ và Mốc công bố quốc tế

| Công trình / Phương pháp                                                                                            | Bài toán & Dữ liệu                 |            Chiều mạng            |             Chỉ số chính              | Ghi chú đối chiếu                                        |
| :------------------------------------------------------------------------------------------------------------------ | :--------------------------------- | :------------------------------: | :-----------------------------------: | :------------------------------------------------------- |
| **U-Net 2D PoC cũ (Dự án, 15 epochs)**                                                                              | 1 ca mẫu BHSD (Binary)             |            2D (1 lát)            |         **3D Dice = 0.1995**          | Thử nghiệm sơ khai ban đầu                               |
| **`SegResNetDS` 2.5D (Dự án, 80 epochs)**                                                                           | **30 ca Test BHSD (6 lớp `0..5`)** |        **2.5D (9 kênh)**         | **Whole Median 0.6984 (Mean 0.6202)** | **Gấp 3.1 lần PoC; ổ lớn `0.7791`; Volume `r = 0.9795`** |
| **NVIDIA NVAUTO ([`SegResNet2D`](docs/papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf))**        | MICCAI INSTANCE 2022 (Binary)      |           2D (9 kênh)            |  **CV 0.7959** (Test ẩn **0.7206**)   |                                                          |
| **Team Vegetable ([Vô địch tổng hợp](docs/papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf))** | MICCAI INSTANCE 2022 (Binary)      |          2D/3D`nnU-Net`          |          **Test ẩn 0.6925**           |                                                          |
| **`BHSD 2023` Benchmark 3D ([Wu et al., 2023](docs/papers/BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf))**    | BHSD 6 lớp (Table 1)               | 3D (`nnU-Net 3D` / `Swin UNETR`) |    **5-Sub Mean: 0.2944 / 0.1689**    | Riêng`EDH`: `0.0481 / 0.0253`                            |
| **Độ đồng thuận giữa bác sĩ (Inter-observer)**                                                                      | Đa bác sĩ gán nhãn độc lập         |            Con người             |        **Dice ~0.65 đến 0.75**        | Trần tham chiếu sinh học do viền máu mờ                  |

_Danh mục trích dẫn BibTeX đầy đủ xem tại [docs/CITATIONS.md](docs/CITATIONS.md) và toàn văn 7 PDF tại [docs/papers/README.md](docs/papers/README.md)._

---

## 6. Hạn chế hiện tại và Hướng cải thiện

- **3 giới hạn đã đo được trên 30 ca Test:**
  1. **Lớp cực hiếm `EDH` thấp ở cả 2 phần** (`Case AUROC = 0.3269`, `Global Dice = 0.0624`): chỉ có `16` ca Train / `4` ca Test nên mô hình hay nhầm `EDH` sang `SDH` vì cùng nằm sát xương sọ (nhiều ca bắt trúng vị trí máu `Whole-ICH ~0.51` nhưng tô sai màu sang `SDH`). Đây là lý do bắt buộc giữ cả Phần 1 và Phần 2 hỗ trợ nhau.
  2. **Ổ máu siêu nhỏ (`< 5 mL`, `Mean Dice = 0.4009`):** `Mean` bị kéo xuống bởi 2 ca trượt về `0.000` (ca `ID_6caf8d60_ID_3634a47122` chỉ `0.052 mL` và ca `ID_6a6976ae_ID_97ae10a424` `EDH` `3.19 mL`), vốn rất nhạy với ngưỡng lọc nhiễu `min_cc = 20`.
  3. **Lệch ngưỡng `SDH` mức ca ở Phần 1** (`AUROC = 0.8102` nhưng `Specificity = 5.6%`): ngưỡng khóa `0.56` trên 28 ca Validation thấp hơn nền xác suất `SDH` của tập Test (`0.58 - 0.77`).
- **Kế hoạch cải thiện tiếp theo:**
  1. Bổ sung dữ liệu có nhãn `EDH` và ca lành từ `MBH-Seg 2025` / `RSNA` (giữ nguyên nguyên tắc chia theo bệnh nhân).
  2. Chạy đầy đủ bộ thí nghiệm đối chứng Kaggle qua [run_kaggle_experiments.py](tools/scripts/run_kaggle_experiments.py) để điền trọn bảng so sánh ở Mục 5.1.
  3. Hiệu chuẩn xác suất (`Temperature Scaling`) cho `SDH` và tối ưu lọc nhiễu cho nhánh ổ nhỏ `< 5 mL`.
