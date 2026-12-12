# Báo cáo Tổng hợp Hiệu năng Đa thuật toán Block 3 (`BENCHMARK_REPORT.md`)

> **Cập nhật tự động lúc:** `2026-12-05 14:24 UTC` từ `1` gói Phân loại và `1` gói Phân đoạn trong `results/experiments/`.  
> **Backlink dự án:** [Report.md (Báo cáo chính thức Block 3)](../Report.md) | [docs/CITATIONS.md](../docs/CITATIONS.md) | [Thư viện PDF Bài báo Gốc](../docs/papers/README.md) | [INTEGRATION_STATUS.md](../../../docs/INTEGRATION_STATUS.md)

---

## Phần A: So sánh Hiệu năng Phân loại (`Classification`, 30 ca Test / 1,015 lát cắt)

| Thử nghiệm (`EXPERIMENT_NAME`) | Nguồn | Backbone & Stage 2 | Mode / Agg | Slice Mean AUROC (6) | Slice `Any_ICH` AUROC | Case `Any_ICH` Sens | Case 4-Sub AUROC | Case 4-Sub Macro-F1 | Case 5-Sub AUROC | Archive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `cls_resnet34_seq_official` | Modal / Official | `resnet34` (+ Bi-GRU Seq) | `blend` / `top2_mean` | **0.8840** | 0.9381 | 100.0% | **0.8702** | 0.7236 | 0.7615 | `Block3_Part1_Classification_Results.zip` |

#### Chi tiết AUROC từng thể xuất huyết (Slice / Case) trên 30 ca Test

| Thử nghiệm | `IPH` (Slice / Case) | `IVH` (Slice / Case) | `SAH` (Slice / Case) | `SDH` (Slice / Case) | `EDH` (Slice / Case) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cls_resnet34_seq_official` | 0.9720 / 0.9028 | 0.9605 / 0.9152 | 0.9433 / 0.8527 | 0.8538 / 0.8102 | 0.6364 / 0.3269 |

---

## Phần B: So sánh Hiệu năng Phân đoạn 3D Đa lớp `0..5` (`Segmentation`, 30 ca Test)

| Thử nghiệm (`EXPERIMENT_NAME`) | Nguồn | Kiến trúc / Chiều | Loss | Hậu xử lý (`th / min_cc`) | Whole Median Dice (IQR) | Whole Mean Dice | Large >25mL / Small <5mL | Median HD95 (mm) | Volume MAE (mL) | Pearson `r` | 5-Sub Macro Global | Archive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `seg_segresnetds_25d_80ep_official` | Modal A100 / Official | `segresnetds` / 2.5d (9ch) | `dice_ce` | `0.40` / `20` | **0.6984** (0.522-0.789) | **0.6202** | 0.7791 / 0.4009 | 11.36 | **6.36** | **0.9795** | **0.4870** | `Block3_Part2_Segmentation_Results.zip` |

#### Chi tiết Global 3D Dice từng màu (`0..5`) trên 30 ca Test

| Thử nghiệm | `2: IPH` | `5: SDH` | `3: IVH` | `4: SAH` | `1: EDH` | 5-Sub Macro Global |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `seg_segresnetds_25d_80ep_official` | 0.7636 | 0.6594 | 0.5531 | 0.3965 | 0.0624 | **0.4870** |

---

## Phần C: Đối chiếu Dẫn chứng Khoa học từ Hai Đội Vô địch & Benchmark Quốc tế

Các con số dưới đây được trích xuất trực tiếp từ toàn văn các bài báo khoa học đã tải sẵn trong [docs/papers/](../docs/papers/README.md):

| Công trình / Đội vô địch | Bài toán & Dữ liệu gốc | Chỉ số xác thực từ bài báo gốc | Tài liệu PDF cục bộ |
| :--- | :--- | :--- | :--- |
| **RSNA 2019 #1 (`SeuTao` / Wang, Shen et al., 2021)** | Phân loại `ICH` + 5 thể (RSNA 19,530 train scans / `Batch-1` 2,214 test scans) | Private `Batch-2` `log-loss = 0.04383`; `Batch-1`: `2D-CNN AUC 0.961` -> `+ 2 Seq Models (GRU) 0.975` -> `Ensemble 0.988`; Ngoại kiểm `CQ500 AUC 0.949`, `PhysioNet-ICH 0.964` | [RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf](../docs/papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf) |
| **RADNet (Grewal et al., IEEE ISBI 2018)** | Tiền đề CNN 2D + RNN đọc chuỗi lát CT | Giảm báo động giả lát đơn nhờ ngữ cảnh 3D theo trục Z | [RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf](../docs/papers/RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf) |
| **Qure.ai / CQ500 (Chilamkurthy et al., The Lancet 2018)** | Phát hiện đa nhãn 5 thể + CQ500 | Định hình chuẩn 5 thể (`EDH, SDH, SAH, IPH, IVH`) và bộ ngoại kiểm `CQ500` | [QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf](../docs/papers/QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf) |
| **MICCAI INSTANCE 2022 #1 Dice (`NVIDIA NVAUTO` / Siddiquee, Myronenko et al., 2022)** | Phân đoạn ICH trên CT dị hướng 5mm (`INSTANCE 2022`) | `MONAI SegResNet 2D` (`init_filters=32`, 3 tầng Deep Supervision, đầu vào 3 lát / 3 cửa sổ / 9 kênh): 5-fold CV `Dice = 0.7959`; **Hidden Test Hạng 1 Dice = `0.721`** | [NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf](../docs/papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf) |
| **Tổng kết INSTANCE 2022 (Li et al., *MedIA* 2023)** | 13 đội chung kết trên 200 ca CT NCCT | Best Test `DSC = 72.06%` (`T2`), Team T1 (`Vegetable`) = `0.693`; chứng minh ổ máu nhỏ kéo giảm mạnh Dice | [INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf](../docs/papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf) |
| **Kiến trúc gốc `SegResNet` (Myronenko, BraTS 2018 #1)** | Phân đoạn u não 3D | Nền tảng encoder-decoder dư bất đối xứng dùng trong `MONAI SegResNet` và `SegResNetDS` | [SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf](../docs/papers/SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf) |
| **Bộ dữ liệu chuẩn `BHSD 2023` (Wu et al., MICCAI MLMI 2023)** | Phân đoạn đa lớp 6 nhãn `0..5` trên BHSD | Table 1 3D Mean 5-class Dice (%): `UNETR 11.99` (`EDH 1.64`), `Swin UNETR 16.89` (`EDH 2.53`), `CoTr 27.43`, `nnFormer 29.19` (`EDH 0.00`), `nnU-Net 3D 29.44` (`EDH 4.81`) | [BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf](../docs/papers/BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf) |
