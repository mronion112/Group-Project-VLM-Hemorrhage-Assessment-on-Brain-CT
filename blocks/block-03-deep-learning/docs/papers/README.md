# Thư viện Bài báo Khoa học Block 3 (`docs/papers/`)

Thư mục này lưu trữ toàn văn PDF các công trình khoa học nền tảng và báo cáo kỹ thuật của **hai đội vô địch quốc tế** (`RSNA 2019 #1` cho Phân loại và `MICCAI INSTANCE 2022 #1 Dice` cho Phân đoạn), kèm các bài báo gốc về bộ dữ liệu BHSD và các kiến trúc đối chứng được dùng trực tiếp trong Block 3.

> **Liên kết nhanh trong dự án:** [CITATIONS.md (Trích dẫn & BibTeX)](CITATIONS.md) | [Report.md (Báo cáo Block 3)](../../Report.md) | [BENCHMARK_REPORT.md (Bảng tổng hợp Thực nghiệm)](../../results/BENCHMARK_REPORT.md) | [INTEGRATION_STATUS.md](../../../../docs/INTEGRATION_STATUS.md)

---

## 1. Hai công trình Vô địch Quốc tế (Core Winning Solutions)

| Vai trò trong Block 3 | Công trình & Tác giả | Dẫn chứng thực nghiệm xác thực từ bài báo gốc | Tài liệu PDF cục bộ | Liên kết nguồn |
| :--- | :--- | :--- | :--- | :--- |
| **Quán quân Phân loại (RSNA 2019 #1 / 1,345 đội)** | Wang, Shen (`SeuTao`), Yang et al., *NeuroImage: Clinical* 32 (2021) 102785 | Private Test `log-loss = 0.04383`; Batch-1 Test: `2D-CNN AUC = 0.961` tăng lên `0.975` khi thêm `2 Sequence Models (GRU)` và `0.988` khi ensemble (`Sens = 0.950`, `Spec = 0.944`); Ngoại kiểm trên `CQ500`: `AUC = 0.949`, `PhysioNet-ICH`: `AUC = 0.964` | [RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf](RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf) | [DOI](https://doi.org/10.1016/j.nicl.2021.102785) / [PMC8377493](https://pmc.ncbi.nlm.nih.gov/articles/PMC8377493/) / [GitHub SeuTao](https://github.com/SeuTao/RSNA2019_Intracranial-Hemorrhage-Detection) |
| **Quán quân Dice Phân đoạn (MICCAI INSTANCE 2022 #1 Dice)** | Siddiquee, Yang, He, Xu, Myronenko (**NVIDIA NVAUTO / Auto3DSeg**), *arXiv:2209.10648* (2022) | Dùng `MONAI SegResNet 2D` (`init_filters=32`, 3 tầng Deep Supervision, đầu vào 3 lát kề / 3 cửa sổ / ghép 9 kênh): 5-fold CV `Dice = 0.7959`; Hidden Test đứng **Hạng 1 chỉ số Dice (`0.721`)**, vượt đội hạng nhất tổng hợp Vegetable (`0.693`) | [NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf](NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf) | [arXiv:2209.10648](https://arxiv.org/abs/2209.10648) |

---

## 2. Báo cáo Tổng kết Challenge, Dataset Chuẩn & Kiến trúc Nền tảng

| Vai trò trong Block 3 | Công trình & Tác giả | Dẫn chứng thực nghiệm xác thực từ bài báo gốc | Tài liệu PDF cục bộ | Liên kết nguồn |
| :--- | :--- | :--- | :--- | :--- |
| **Báo cáo tổng kết MICCAI INSTANCE 2022** | Li et al., *Medical Image Analysis* Vol. 90 (2023) | Tổng kết 13 đội trên CT dị hướng (200 ca): Testing DSC toàn giải trong `[40.22%, 72.06%]`, Best DSC = `72.06%` (T2 / NVIDIA NVAUTO), đội T1 Vegetable = `0.693` (Test RVD `0.212`, NSD `0.536`); khẳng định ổ máu thể tích nhỏ là nguyên nhân chính kéo tụt Dice và gây HD `inf` | [INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf](INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf) | [arXiv:2301.03281](https://arxiv.org/abs/2301.03281) / [DOI](https://doi.org/10.1016/j.media.2023.102967) |
| **Kiến trúc gốc `SegResNet` (BraTS 2018 #1)** | Andriy Myronenko, *MICCAI BrainLes 2018* | Mạng encoder-decoder dư bất đối xứng (`ResNet` blocks) là nền tảng của `MONAI SegResNet` và `SegResNetDS` trong Block 3 | [SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf](SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf) | [arXiv:1810.11654](https://arxiv.org/abs/1810.11654) |
| **Tập dữ liệu chuẩn `BHSD 2023` (192 ca 6 lớp `0..5`)** | Wu, Shen, Ding et al., *MICCAI MLMI 2023* | Benchmark 3D supervised Table 1 (Mean 5-class Dice %): `UNETR 11.99` (`EDH 1.64`), `Swin UNETR 16.89` (`EDH 2.53`), `CoTr 27.43` (`EDH 1.63`), `nnFormer 29.19` (`EDH 0.00`), `nnU-Net 3D 29.44` (`EDH 4.81`) | [BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf](BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf) | [arXiv:2308.11298](https://arxiv.org/abs/2308.11298) / [DOI](https://doi.org/10.1007/978-3-031-45673-2_15) |
| **Bài báo nền tảng Phân loại Chuỗi CT (`RADNet`)** | Grewal, Srivastava, Kumar, Varadarajan, *IEEE ISBI 2018* | Đưa RNN liên kết chuỗi lát cắt CT cạnh CNN 2D để giảm báo động giả cục bộ, tiền đề cho hướng Stage 2 sequence trong Phần 1 | [RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf](RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf) | [arXiv:1710.04934](https://arxiv.org/abs/1710.04934) |
| **Tiên phong Đa nhãn 5 thể & Bộ kiểm định `CQ500`** | Chilamkurthy, Ghosh, Rao et al. (*Qure.ai*), *The Lancet* 2018 | Định hình chuẩn phân loại đa nhãn `ICH` + 5 thể (`EDH, SDH, SAH, IPH, IVH`) cùng tập kiểm định độc lập `CQ500` | [QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf](QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf) | [arXiv:1803.05854](https://arxiv.org/abs/1803.05854) |

---

## 3. Tài liệu tham chiếu ngoài (Open-Access Link)

- **RSNA 2019 Dataset Challenge Paper:** Flanders AE, Prevedello LM, Choy G, et al., *Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge*, Radiology: Artificial Intelligence, 2020;2(3):e190211. ([DOI: 10.1148/ryai.2020190211](https://doi.org/10.1148/ryai.2020190211) | [PMID: 33937827](https://pubmed.ncbi.nlm.nih.gov/33937827/)).
- **Ghi chú kỹ thuật về file `RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf`:** Bản PDF được kết xuất sạch từ dữ liệu Open Access JATS XML chính thức của **Europe PMC (`PMC8377493`)** nhằm phục vụ tra cứu offline trực tiếp trong repo mà không vướng tường Cloudflare chống bot của ScienceDirect/PMC.

---

## 4. Bài báo Thẩm định Bổ sung & Kho Kiểm toán 8 mục (`docs/paper_reviews/`)

Các PDF open-access tải bổ sung phục vụ kiểm chứng giải pháp gộp `Cls <-> Seg`, bán giám sát, `nnU-Net v2` và đối chứng chất lượng:

| Vai trò trong Kiểm toán Block 3 | Công trình & Nguồn | Tài liệu PDF cục bộ | Hồ sơ Thẩm định 8 mục |
| :--- | :--- | :--- | :--- |
| **Chuẩn hóa 5 thể + ca lành + CPS** | Wu et al. (*MICCAI MLMI* 2023, `arXiv:2308.11298v2`) | [BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf](BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf) | [05_bhsd_2023_wu.md](../paper_reviews/05_bhsd_2023_wu.md) |
| **NVAUTO & Tổng kết INSTANCE 2022 (`2D+3D`, `NSD+RVD`)** | Siddiquee et al. (`arXiv:2209.10648v1`) & Li et al. (*MedIA* 2023) | [NVAUTO](NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf) / [INSTANCE 2022](INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf) | [07_nvauto_and_instance_2022.md](../paper_reviews/07_nvauto_and_instance_2022.md) |
| **Gộp `Seg -> Cls` 1 mô hình (`PatchFCN`)** | Kuo, Häne, Yuh, Mukherjee, Malik (*arXiv:1806.03265v2* / *PNAS* 2019) | [PatchFCN_Kuo_PNAS2019_arXiv1806.03265.pdf](PatchFCN_Kuo_PNAS2019_arXiv1806.03265.pdf) | [02_patchfcn_kuo_2019.md](../paper_reviews/02_patchfcn_kuo_2019.md) |
| **Bán giám sát Teacher-Student + Ranker trên RSNA & CQ500** | Lin & Yuh (*Radiology: AI* 2024, `PMC11140498`) | [Lin_Yuh_RadiologyAI2024_arXiv2105.00582.pdf](Lin_Yuh_RadiologyAI2024_arXiv2105.00582.pdf) | [03_lin_yuh_radiology_ai_2024.md](../paper_reviews/03_lin_yuh_radiology_ai_2024.md) |
| **Đối chuẩn `nnU-Net ResEnc` vs Transformer/Mamba/Auto3DSeg** | Isensee et al. (*MICCAI* 2024, `arXiv:2404.09556v2`) | [nnUNet_Revisited_Isensee_MICCAI2024_arXiv2404.09556.pdf](nnUNet_Revisited_Isensee_MICCAI2024_arXiv2404.09556.pdf) | [06_claim_mbhseg2024_and_nnunet_revisited_2024.md](../paper_reviews/06_claim_mbhseg2024_and_nnunet_revisited_2024.md) |
| **Phân loại End-to-end `Swin + Seq Transformer + FixMatch`** | Shang et al. (Baidu, 2022, `arXiv:2205.07556v3`) | [Shang_Baidu_RSNA_Transformer_arXiv2205.07556.pdf](Shang_Baidu_RSNA_Transformer_arXiv2205.07556.pdf) | [08_seutao_rsna2019_and_shang_2022.md](../paper_reviews/08_seutao_rsna2019_and_shang_2022.md) |
| **Mẫu cảnh báo đỏ (`IHSNet / MUNet`, lỗi leakage & số học)** | Ahmed & Prakasam (*Scientific Reports* 2025, DOI `10.1038/s41598-025-01317-3`) | [41598_2025_Article_1317.pdf](41598_2025_Article_1317.pdf) | [04_ihsnet_munet_scirep_2025.md](../paper_reviews/04_ihsnet_munet_scirep_2025.md) |
| **Thẩm định loại Foundation Model thuần text (`MedSAM-3`)** | Liu et al. (`arXiv:2511.19046v2`) | [2511.19046v2.pdf](2511.19046v2.pdf) | [09_medsam3_and_portafaix_check.md](../paper_reviews/09_medsam3_and_portafaix_check.md) |

- **Báo cáo tổng hợp Baseline & Danh sách Ứng viên Bước 3:** [VERIFIED_LITERATURE_BASELINES.md](../VERIFIED_LITERATURE_BASELINES.md) | **Hợp đồng & Checklist:** [EVALUATION_CONTRACT.md](../EVALUATION_CONTRACT.md) | **Thuật ngữ & Công thức chuẩn:** [REFERENCE_GLOSSARY_AND_FORMULAS.md](../REFERENCE_GLOSSARY_AND_FORMULAS.md)
- **Các bài kiểm chứng qua mã nguồn / tóm tắt hoặc có công trình kèm theo bị paywall:** [01_smart_net_kyung_2022.md](../paper_reviews/01_smart_net_kyung_2022.md) (`[CODE + ABSTRACT VERIFIED - PAPER PAYWALLED]`), [06_claim_mbhseg2024_and_nnunet_revisited_2024.md](../paper_reviews/06_claim_mbhseg2024_and_nnunet_revisited_2024.md) (mã nguồn `CLAIM` `[CODE VERIFIED]` + PDF `nnU-Net Revisited` `[FULL PDF VERIFIED]`), [09_medsam3_and_portafaix_check.md](../paper_reviews/09_medsam3_and_portafaix_check.md) (PDF `MedSAM-3` `[FULL PDF VERIFIED]` + `Portafaix et al.` `[UNVERIFIED - PAYWALLED]`).
