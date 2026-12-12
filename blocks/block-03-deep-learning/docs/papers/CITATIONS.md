# Citations & References

### Dự án: A VLM-Based System for Intracranial Hemorrhage Assessment on Brain CT

### Phân hệ: Block 3: Deep Learning (Phân loại Đa nhãn & Phân đoạn Tổn thương 3D)

Tài liệu này tổng hợp toàn bộ các công trình nghiên cứu khoa học gốc (peer-reviewed papers), mã nguồn từ các đội vô địch quốc tế (RSNA, MICCAI), và định dạng trích dẫn chuẩn (BibTeX & APA) phục vụ viết báo cáo khoa học, slide thuyết trình, và phản biện trước hội đồng.

> **Thư viện PDF tải sẵn cục bộ:** [docs/papers/README.md](papers/README.md) | **Báo cáo Block 3:** [Report.md](../Report.md) | **Tổng hợp đa thuật toán:** [BENCHMARK_REPORT.md](../results/BENCHMARK_REPORT.md)

---

## 📑 Mục lục

1. [Bộ dữ liệu chuẩn Y khoa (Datasets)](#1-bộ-dữ-liệu-chuẩn-y-khoa-datasets)
2. [Kiến trúc Phân loại Chuỗi 3D: Quán quân RSNA 2019](#2-kiến-trúc-phân-loại-chuỗi-3d-quán-quân-rsna-2019)
3. [Kiến trúc Phân đoạn Chính (NVIDIA NVAUTO SegResNetDS 2.5D) &amp; Thách thức MICCAI INSTANCE](#3-kiến-trúc-phân-đoạn-chính-nvidia-nvauto-segresnetds-25d--thách-thức-miccai-instance)
4. [Các Hướng Đối chứng (Ablation Baselines): SwinUNETR, Attention U-Net, Focal Tversky &amp; scSE](#4-các-hướng-đối-chứng-ablation-baselines-swinunetr-attention-u-net-focal-tversky--scse)
5. [Công trình Nghiên cứu Phân đoạn Xuất huyết Não Mới nhất (Nature Sci Rep 2025)](#5-công-trình-nghiên-cứu-phân-đoạn-xuất-huyết-não-mới-nhất-nature-sci-rep-2025)
6. [Vật lý Chẩn đoán Hình ảnh, Cửa sổ CT &amp; Hậu xử lý 3D](#6-vật-lý-chẩn-đoán-hình-ảnh-cửa-sổ-ct--hậu-xử-lý-3d)
7. [Mã Trích Dẫn BibTeX Đầy Đủ (BibTeX Entries)](#7-mã-trích-dẫn-bibtex-đầy-đủ-bibtex-entries)

---

## 1. Bộ dữ liệu chuẩn Y khoa (Datasets)

### 1.1. Tập dữ liệu BHSD (Brain Hemorrhage Segmentation Dataset)

- **Tên bài báo:** _BHSD: A 3D Multi-class Brain Hemorrhage Segmentation Dataset_
- **Tác giả:** Biao Wu, X. Shen, C. Ding, et al.
- **Xuất bản tại:** MICCAI MLMI 2023 (_Machine Learning in Medical Imaging_), Lecture Notes in Computer Science (LNCS), vol 14348, pp. 147–156, Springer.
- **PDF cục bộ:** [BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf](papers/BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf)
- **DOI:** [10.1007/978-3-031-45673-2_15](https://doi.org/10.1007/978-3-031-45673-2_15) | [arXiv:2308.11298](https://arxiv.org/abs/2308.11298)
- **Dữ liệu:** [Hugging Face WuBiao/BHSD](https://huggingface.co/datasets/WuBiao/BHSD)
- **Ứng dụng trong Block 3:** Bộ dữ liệu huấn luyện và kiểm thử chính thống gồm 192 ca chụp CT 3D NIfTI có mặt nạ phân đoạn voxel đa lớp (0: Nền, 1: EDH, 2: IPH, 3: IVH, 4: SAH, 5: SDH). Dữ liệu được chia theo bệnh nhân (Patient-level splits) 134 ca Train, 28 ca Val, 30 ca Test nhằm chống rò rỉ dữ liệu (zero leakage).

### 1.2. Tập dữ liệu RSNA Brain CT Hemorrhage Challenge

- **Tên bài báo:** _Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge_
- **Tác giả:** Adam E. Flanders, Luciano M. Prevedello, Garry Choy, et al.
- **Tạp chí:** _Radiology: Artificial Intelligence_, 2020; 2(3):e190211.
- **DOI:** [10.1148/ryai.2020190211](https://doi.org/10.1148/ryai.2020190211)
- **PubMed:** [PMID: 33937827](https://pubmed.ncbi.nlm.nih.gov/33937827/)
- **Ứng dụng trong Block 3:** Bộ dữ liệu gốc hình ảnh CT của RSNA là nguồn dữ liệu nền tảng tạo nên BHSD. Cung cấp quy chuẩn phân loại 6 nhãn: `Any_ICH`, `EDH`, `SDH`, `SAH`, `IPH`, `IVH` được thẩm định độc lập bởi hàng chục bác sĩ X-quang thần kinh.

---

## 2. Kiến trúc Phân loại Chuỗi 3D: Quán quân RSNA 2019

### 2.1. Giải pháp Quán quân RSNA 2019 (Top 1 / 1,345 đội thi quốc tế)

- **Bài báo tạp chí chính thức (Peer-reviewed):** Xiyue Wang, Tao Shen (`SeuTao`), Sen Yang, Jun Lan, Yanming Xu, Minghui Wang, Jing Zhang, Xiao Han, _A deep learning algorithm for automatic detection and classification of acute intracranial hemorrhages in head CT scans_, _NeuroImage: Clinical_, Vol. 32, 2021, 102785.
- **PDF cục bộ (Open Access Full Text từ PMC8377493):** [RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf](papers/RSNA2019_1stPlace_Wang_Shen_NeuroImageClinical2021_PMC8377493.pdf)
- **DOI / PMCID / Mã nguồn:** [10.1016/j.nicl.2021.102785](https://doi.org/10.1016/j.nicl.2021.102785) | [PMC8377493](https://pmc.ncbi.nlm.nih.gov/articles/PMC8377493/) | [GitHub SeuTao/RSNA2019_Intracranial-Hemorrhage-Detection](https://github.com/SeuTao/RSNA2019_Intracranial-Hemorrhage-Detection)
- **Số liệu xác thực từ bài báo gốc:**
  - Trên RSNA 2019: Private Leaderboard `Batch-2` đạt **`log-loss = 0.04383`** (Hạng 1); trên `Batch-1` test (`2,214` ca / `78,545` lát): `2D-CNN` đơn lẻ đạt `AUC 0.961` (`log-loss 0.064`, `Sens 0.889`, `Spec 0.903`) -> thêm `Seq_model 1 (GRU)` đạt `AUC 0.967` (`log-loss 0.060`) -> thêm `Seq_model 2` đạt `AUC 0.975` (`log-loss 0.058`) -> `3-backbone Ensemble` đạt `AUC 0.988` (`log-loss 0.054`, `Sens 0.950`, `Spec 0.944`).
  - Ngoại kiểm không tinh chỉnh trên hai tập độc lập: `PhysioNet-ICH` (`75` ca) đạt `ICH AUC 0.964` (`EDH 0.953`, `IPH 0.964`, `IVH 0.985`, `SAH 0.962`, `SDH 0.987`) và `CQ500` (`491` ca) đạt `ICH AUC 0.949` (`EDH 0.980`, `IPH 0.981`, `IVH 0.992`, `SAH 0.906`, `SDH 0.945`).
- **Nguyên lý kiến trúc:**
  1. Sử dụng CNN 2D (`ResNet/ResNeXt`) để trích xuất vector biểu diễn cô đọng ($512$ hoặc $2048$ chiều) từ từng lát cắt CT.
  2. Nạp toàn bộ chuỗi vector lát cắt của một ca chụp qua mạng hồi quy 2 chiều (`Bidirectional GRU / LSTM`) theo trục $Z$ (chiều cao đầu bệnh nhân).
  3. Mô hình hóa mối tương quan giải phẫu liên tục giữa các lát cắt lân cận, mô phỏng đúng thao tác cuộn phim CT của bác sĩ lâm sàng.
- **Ứng dụng trong Block 3:** Triển khai trực tiếp quy trình 2 giai đoạn của `SeuTao` trong Phần 1 ([02_Block3_Classification.ipynb](../notebooks/02_Block3_Classification.ipynb)):
  - **Stage 1 (`ResNet-34 2.5D`, 9 kênh):** Trích xuất embedding $512$-chiều và dự đoán xác suất 6 nhãn theo từng lát cắt `(z-1, z, z+1)` x 3 cửa sổ CT (`21.32M` tham số).
  - **Stage 2 (`SeuTaoSequenceModel`):** Ghép các embedding chuỗi lát cắt qua nhánh `Dilated Conv1D` song song kết hợp `2-layer Bidirectional GRU` (`1.22M` tham số) theo trục $Z$ để tổng hợp ngữ cảnh toàn ca, hòa trộn điểm với Stage 1 (`blend`).

### 2.2. Bài báo nền tảng về Phân loại Chuỗi CT Lát cắt (RADNet)

- **Tên bài báo:** _RADNet: Radiologist Level Accuracy using Deep Learning for Hemorrhage Detection in CT Scans_
- **Tác giả:** M. Grewal, M. M. Srivastava, P. Kumar, S. Varadarajan
- **Hội nghị:** IEEE 15th International Symposium on Biomedical Imaging (ISBI 2018), Washington, DC, USA.
- **DOI / arXiv / PDF cục bộ:** [10.1109/ISBI.2018.8363574](https://doi.org/10.1109/ISBI.2018.8363574) | [arXiv:1710.04934](https://arxiv.org/abs/1710.04934) | [PDF cục bộ](papers/RADNet_ISBI2018_Grewal_et_al_arXiv1710.04934.pdf)

### 2.3. Công trình Tiên phong về Phát hiện và Phân loại Đa nhãn CT Sọ não (Qure.ai / The Lancet 2018)

- **Tên bài báo:** _Development and Validation of Deep Learning Algorithms for Detection of Critical Findings in Head CT Scans_
- **Tác giả:** Sasank Chilamkurthy, Rohit Ghosh, Swetha Tanamala, Mustafa Biviji, Norbert G. Campeau, Vasantha Kumar Venugopal, Vidur Mahajan, Pooja Rao, Prashant Warier
- **Tạp chí / arXiv:** _The Lancet_ / arXiv:1803.05854 (2018).
- **arXiv / PDF cục bộ:** [arXiv:1803.05854](https://arxiv.org/abs/1803.05854) | [PDF cục bộ](papers/QureAI_CQ500_Lancet2018_Chilamkurthy_et_al_arXiv1803.05854.pdf)
- **Đóng góp quan trọng:**
  - Bộ dữ liệu kiểm định nổi tiếng **CQ500** (500 ca CT độc lập từ nhiều trung tâm y tế).
  - Chứng minh mô hình học sâu có khả năng nhận diện đồng thời cả xuất huyết (`ICH`) và 5 phân loại con (`EDH`, `SDH`, `SAH`, `IPH`, `IVH`), gãy xương sọ (fracture) và hiệu ứng chèn ép đường giữa não (midline shift).
  - Cung cấp cơ sở học thuật vững chắc cho việc học đa nhiệm (Multi-task Learning): Dự đoán đồng thời giúp mạng chia sẻ đặc trưng biểu diễn giữa các subtype và `Any_ICH`, tránh hiện tượng sai số dây chuyền (error propagation) của các kiến trúc phân tầng rời rạc.

---

## 3. Kiến trúc Phân đoạn Chính (NVIDIA NVAUTO SegResNetDS 2.5D) & Thách thức MICCAI INSTANCE

### 3.1. Báo cáo Tổng kết Thách thức MICCAI INSTANCE 2022 & Giải pháp NVIDIA NVAUTO

- **Bài báo Giải pháp Đội NVIDIA NVAUTO (Hạng 1 Dice INSTANCE 2022):** Md Mahfuzur Rahman Siddiquee, Dong Yang, Yufan He, Daguang Xu, Andriy Myronenko, _Automated segmentation of intracranial hemorrhages from 3D CT_ (2022).
- **PDF cục bộ NVIDIA NVAUTO:** [NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf](papers/NVAUTO_INSTANCE2022_Siddiquee_Myronenko_arXiv2209.10648.pdf) | [arXiv:2209.10648](https://arxiv.org/abs/2209.10648)
  - Dùng `MONAI Auto3DSeg` (`SegResNet 2D`, `init_filters=32`, 3 tầng Deep Supervision) kết hợp 3 chiến lược chuẩn hóa (3 lát kề, 3 cửa sổ CT, và ghép 9 kênh).
  - Đạt **5-fold CV Dice = `0.7959`** (Bảng 1: Fold 1-5 lần lượt `0.7303 / 0.8513 / 0.8205 / 0.7619 / 0.8155`) và đứng **Hạng 1 chỉ số Dice trên Hidden Test (`0.721`)**, vượt đội T1 xếp hạng nhất chung cuộc (`Vegetable`: Test Dice `0.693`).
- **Bài báo Tổng kết Challenge INSTANCE 2022:** Xiangyu Li et al., _The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge_, _Medical Image Analysis_ (MedIA), Vol. 90, 2023.
- **PDF cục bộ INSTANCE 2022 (MedIA):** [INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf](papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf) | [arXiv:2301.03281](https://arxiv.org/abs/2301.03281) | [INSTANCE Grand Challenge](https://instance.grand-challenge.org/)
- **Bài báo gốc kiến trúc SegResNet:** Andriy Myronenko, _3D MRI Brain Tumor Segmentation Using Autoencoder Regularization_ (MICCAI BraTS 2018 1st Place) - [PDF cục bộ](papers/SegResNet_BraTS2018_Myronenko_arXiv1810.11654.pdf) | [arXiv:1810.11654](https://arxiv.org/abs/1810.11654), được mở rộng thành `MONAI SegResNetDS` (Deep Supervision) trong `MONAI Auto3DSeg`.
- **Kết quả & Đóng góp quan trọng:**
  - Tổng kết các giải pháp phân đoạn xuất huyết não hàng đầu thế giới trên 200 ca CT không cản quang (NCCT).
  - Benchmark trực tiếp từ **NVIDIA NVAUTO (Auto3DSeg trên INSTANCE 2022)** cho thấy trên CT sọ não dị hướng (độ dày lát trục $Z \approx 5\text{ mm}$ thô hơn rất nhiều so với mặt phẳng $X, Y \approx 0.45\text{ mm}$), mạng lát cắt 2D/2.5D sâu vượt trội hoàn toàn mạng 3D khối đặc:
    - **`SegResNet2D` (2D/2.5D + Deep Supervision):** `0.7265` (cao nhất giải pháp NVIDIA)
    - **`DiNTS 3D` (Neural Architecture Search):** `0.6936`
    - **`SwinUNETR 3D`:** `0.5891`
    - **`SegResNet 3D`:** `0.5351` (có fold sập xuống `0.0088`)
  - Đồng thời trên chính tập đa lớp 6 nhãn **BHSD 2023** (_arXiv:2308.11298_, Table 1, split 96/96), các mô hình 3D chuẩn gặp khó khăn rất lớn ở biên mảnh và lớp hiếm (`UNETR 3D: 11.99%`, `Swin-UNETR 3D: 16.89%`, `CoTr: 27.43%`, `nnFormer: 29.19%`, `nnU-Net 3D: 29.44%`, riêng `EDH: 4.81%`).
- **Ứng dụng trong Block 3 (Phần 2 chính thức):**
  - Áp dụng trực tiếp **`MONAI SegResNetDS` (`spatial_dims=2`, 9 kênh 2.5D, `dsdepth=3`, `29.08M` tham số)** kết hợp **`DeepSupervisionLoss(DiceCELoss)`** trên 6 lớp (`0: Nền, 1: EDH, 2: IPH, 3: IVH, 4: SAH, 5: SDH`).
  - Các kịch bản thử nghiệm thêm (`SegResNetDS 2D` vs `2.5D` trong [03_Block3_Segmentation.ipynb](../notebooks/03_Block3_Segmentation.ipynb) và nhánh 3D `SegResNet 3D` / `SegResNetDS 3D` / `SwinUNETR 3D` trong [03b_Block3_Segmentation_3D.ipynb](../notebooks/03b_Block3_Segmentation_3D.ipynb)) được tách riêng để chạy ablation đối chứng trên cùng bộ `.npy` từ Notebook 01.

---

## 4. Các Hướng Đối chứng (Ablation Baselines): SwinUNETR, Attention U-Net, Focal Tversky & scSE

> **Lưu ý phân biệt vai trò:** Các thành phần dưới đây được dùng làm **mô hình đối chứng (Ablation Baselines)** trong Notebook `03`/`03b` hoặc nằm ở thử nghiệm PoC sơ khai trước đây, **không phải** mô hình hạng 1 INSTANCE 2022.

### 4.1. SwinUNETR (2D/2.5D & 3D Vision Transformer Baseline)

- **Tên bài báo:** _Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images_
- **Tác giả:** Ali Hatamizadeh, Vishwesh Nath, Yucheng Tang, Dong Yang, Holger R. Roth, Daguang Xu (NVIDIA, 2022).
- **arXiv:** [arXiv:2201.01266](https://arxiv.org/abs/2201.01266)
- **Ứng dụng trong Block 3:** Có mặt dưới dạng baseline 2D/2.5D (`ARCH="swinunetr"`) trong Notebook 03 và baseline 3D (`ARCH_3D="swinunetr3d"`) trong Notebook 03b.

### 4.2. Attention U-Net (Attention Gates lọc nền/vỏ sọ ở Skip Connection)

- **Tên bài báo:** _Attention U-Net: Learning Where to Look for the Pancreas_
- **Tác giả:** Ozan Oktay, Jo Schlemper, Loic Le Folgoc, Matthew Lee, Mattias Heinrich, Kazunari Misawa, Kensaku Mori, Steven McDonagh, Nils Y. Hammerla, Bernhard Kainz, Ben Glocker, Daniel Rueckert.
- **Hội nghị / arXiv:** MIDL 2018 | [arXiv:1804.03999](https://arxiv.org/abs/1804.03999)
- **Nguyên lý:** Dùng Attention Gate sinh hệ số mềm $\alpha \in [0, 1]$ tại các kết nối tắt (skip connections) để dập tắt tín hiệu nền và vùng xương sọ không liên quan trước khi ghép vào nhánh giải mã.
- **Ứng dụng trong Block 3:** Cung cấp tùy chọn `ARCH="attention_unet"` trong Notebook 03 làm mô hình đối chứng với `SegResNetDS 2.5D`.

### 4.3. Hàm mất mát Đặc trị Tổn thương Nhỏ (Focal Tversky Loss - tùy chọn & PoC cũ)

- **Tên bài báo:** _A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion Segmentation_
- **Tác giả:** Nabila Abraham, Naimul Mefraz Khan
- **Hội nghị:** IEEE 16th International Symposium on Biomedical Imaging (ISBI 2019), Venice, Italy, pp. 683-687.
- **DOI:** [10.1109/ISBI.2019.8759465](https://doi.org/10.1109/ISBI.2019.8759465) | [arXiv:1810.07842](https://arxiv.org/abs/1810.07842)
- **Toán học cốt lõi:**
  $$
  TL(\alpha, \beta) = \frac{TP + \epsilon}{TP + \alpha FN + \beta FP + \epsilon}, \quad FTL = (1 - TL)^\gamma
  $$
- **Ghi chú:** Dùng trong phiên bản PoC ban đầu (`Focal Tversky` + `scSE`); phiên bản Part 2 chính thức và Notebook 03/03b dùng `DiceCELoss` (kèm `DeepSupervisionLoss` cho `SegResNetDS`) hoặc `DiceFocalLoss` (`LOSS_TYPE="dice_focal"`) để hỗ trợ cân bằng 6 lớp.

### 4.4. Cơ chế Chú ý Không gian & Kênh (scSE - tham chiếu bản PoC cũ)

- **Tên bài báo:** _Recalibrating Fully Convolutional Networks with Spatial and Channel "Squeeze & Excitation" Blocks_
- **Tác giả:** Abhijit Guha Roy, Nassir Navab, Christian Wachinger
- **Tạp chí:** _IEEE Transactions on Medical Imaging_ (TMI), 2019; 38(2):540-549.
- **DOI:** [10.1109/TMI.2019.2892900](https://doi.org/10.1109/TMI.2019.2892900) | [arXiv:1808.08127](https://arxiv.org/abs/1808.08127)
- **Ghi chú:** Dùng trong thử nghiệm PoC ban đầu (`smp.Unet(..., decoder_attention_type="scse")` + `Focal Tversky`); phần chính thức sử dụng `MONAI SegResNetDS 2.5D` với `DeepSupervisionLoss(DiceCELoss)`.

---

## 5. Công trình Nghiên cứu Phân đoạn Xuất huyết Não Mới nhất (Nature Sci Rep 2025)

### 5.1. Bài báo Nature Scientific Reports (Tháng 5/2025)

- **Tên bài báo:** _A novel deep convolutional neural network model for intracranial hemorrhage segmentation using IHSNet_
- **Tác giả:** S. Nafees Ahmed, P. Prakasam
- **Tạp chí:** _Scientific Reports_ (Nature Portfolio), 2025; 15:1317.
- **DOI:** [10.1038/s41598-025-01317-3](https://doi.org/10.1038/s41598-025-01317-3)
- **PubMed:** [PMID: 40382387](https://pubmed.ncbi.nlm.nih.gov/40382387/)
- **Đóng góp chính:**
  - Thiết kế kiến trúc mạng IHSNet chuyên biệt cho bài toán phân đoạn ICH trên ảnh CT sọ não.
  - Khẳng định tầm quan trọng của việc bảo toàn ranh giới đa tỷ lệ và kỹ thuật tiền xử lý cửa sổ chuyên dụng trước khi nạp vào mạng nơ-ron sâu.

---

## 6. Vật lý Chẩn đoán Hình ảnh, Cửa sổ CT & Hậu xử lý 3D

### 6.1. Tiêu chuẩn Cửa sổ CT Sọ Não trong Cấp Cứu Thần Kinh

- **Tài liệu tham khảo Y khoa:** American College of Radiology (ACR) Practice Parameter for the Performance of Head Computed Tomography (CT).
- **Quy chuẩn 3 Cửa sổ Ánh xạ vào RGB:**
  1. **Cửa sổ Não (Brain Window - Kênh R):** $L = 40\text{ HU}, W = 80\text{ HU} \rightarrow [0, 80]\text{ HU}$. Phân biệt chất xám, chất trắng và dịch não tủy (CSF).
  2. **Cửa sổ Dưới Màng Cứng (Subdural Window - Kênh G):** $L = 80\text{ HU}, W = 200\text{ HU} \rightarrow [-20, 180]\text{ HU}$. Tối ưu hóa độ tương phản giữa máu tụ dạng dải mỏng và bản trong xương sọ.
  3. **Cửa sổ Xương (Bone Window - Kênh B):** $L = 600\text{ HU}, W = 2800\text{ HU} \rightarrow [-800, 2000]\text{ HU}$. Định vị ranh giới xương sọ, nứt sọ và vôi hóa sinh lý.
- **Hậu xử lý Chuẩn hóa trên Validation (Phần 2 chính thức):**
  - Toàn bộ hậu xử lý được khóa hoàn toàn trên 28 ca Validation trước khi mở 30 ca Test: **2x Flip Test-Time Augmentation (TTA)** + ngưỡng xác suất foreground **`th = 0.40`** + lọc thành phần liên thông 3D loại bỏ cụm nhiễu nhỏ **`min_cc_voxels = 20`** (`scipy.ndimage.label`, kết nối 26 hướng) mà không cần hardcode lọc HU dễ cắt nhầm máu tụ sát vôi hóa.

---

## 7. Mã Trích Dẫn BibTeX Đầy Đủ (BibTeX Entries)

Bạn có thể copy trực tiếp đoạn mã dưới đây vào file `.bib` trên Overleaf hoặc trình quản lý Zotero/Mendeley:

```bibtex
@article{wang2021deep,
  title={A deep learning algorithm for automatic detection and classification of acute intracranial hemorrhages in head CT scans},
  author={Wang, Xiyue and Shen, Tao and Yang, Sen and Lan, Jun and Xu, Yanming and Wang, Minghui and Zhang, Jing and Han, Xiao},
  journal={NeuroImage: Clinical},
  volume={32},
  pages={102785},
  year={2021},
  publisher={Elsevier},
  doi={10.1016/j.nicl.2021.102785}
}

@article{siddiquee2022nvauto,
  title={Automated segmentation of intracranial hemorrhages from 3D CT},
  author={Siddiquee, Md Mahfuzur Rahman and Yang, Dong and He, Yufan and Xu, Daguang and Myronenko, Andriy},
  journal={arXiv preprint arXiv:2209.10648},
  year={2022}
}

@inproceedings{wu2023bhsd,
  title={BHSD: A 3D Multi-class Brain Hemorrhage Segmentation Dataset},
  author={Wu, Biao and Shen, Xinyu and Ding, Chuan and others},
  booktitle={International Workshop on Machine Learning in Medical Imaging (MLMI @ MICCAI)},
  pages={147--156},
  year={2023},
  publisher={Springer},
  doi={10.1007/978-3-031-45673-2_15}
}

@article{flanders2020rsna,
  title={Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge},
  author={Flanders, Adam E and Prevedello, Luciano M and Choy, Garry and others},
  journal={Radiology: Artificial Intelligence},
  volume={2},
  number={3},
  pages={e190211},
  year={2020},
  publisher={Radiological Society of North America},
  doi={10.1148/ryai.2020190211}
}

@article{li2023instance,
  title={The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge},
  author={Li, Xiangyu and others},
  journal={Medical Image Analysis},
  volume={90},
  pages={102967},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.media.2023.102967}
}

@inproceedings{abraham2019focal,
  title={A novel focal tversky loss function with improved attention U-Net for lesion segmentation},
  author={Abraham, Nabila and Khan, Naimul Mefraz},
  booktitle={2019 IEEE 16th International Symposium on Biomedical Imaging (ISBI 2019)},
  pages={683--687},
  year={2019},
  organization={IEEE},
  doi={10.1109/ISBI.2019.8759465}
}

@inproceedings{myronenko2019segresnet,
  title={3D MRI brain tumor segmentation using autoencoder regularization},
  author={Myronenko, Andriy},
  booktitle={Brainlesion: Glioma, Multiple Sclerosis, Stroke and Traumatic Brain Injuries (BrainLes @ MICCAI 2018)},
  pages={311--320},
  year={2019},
  publisher={Springer},
  doi={10.1007/978-3-030-11726-9_28}
}

@inproceedings{oktay2018attention,
  title={Attention U-Net: Learning where to look for the pancreas},
  author={Oktay, Ozan and Schlemper, Jo and Folgoc, Loic Le and Lee, Matthew and Heinrich, Mattias and Misawa, Kazunari and Mori, Kensaku and McDonagh, Steven and Hammerla, Nils Y and Kainz, Bernhard and Glocker, Ben and Rueckert, Daniel},
  booktitle={Medical Imaging with Deep Learning (MIDL)},
  year={2018},
  eprint={1804.03999},
  archivePrefix={arXiv}
}

@inproceedings{hatamizadeh2022swinunetr,
  title={Swin UNETR: Swin transformers for semantic segmentation of brain tumors in MRI images},
  author={Hatamizadeh, Ali and Nath, Vishwesh and Tang, Yucheng and Yang, Dong and Roth, Holger R and Xu, Daguang},
  booktitle={Brainlesion: Glioma, Multiple Sclerosis, Stroke and Traumatic Brain Injuries (BrainLes @ MICCAI 2021)},
  pages={272--284},
  year={2022},
  publisher={Springer},
  doi={10.1007/978-3-031-08999-2_22}
}

@article{roy2019scse,
  title={Recalibrating fully convolutional networks with spatial and channel 'squeeze \& excitation' blocks},
  author={Roy, Abhijit Guha and Navab, Nassir and Wachinger, Christian},
  journal={IEEE Transactions on Medical Imaging},
  volume={38},
  number={2},
  pages={540--549},
  year={2019},
  publisher={IEEE},
  doi={10.1109/TMI.2019.2892900}
}

@article{ahmed2025ihsnet,
  title={A novel deep convolutional neural network model for intracranial hemorrhage segmentation using IHSNet},
  author={Ahmed, S Nafees and Prakasam, P},
  journal={Scientific Reports},
  volume={15},
  number={1},
  pages={1317},
  year={2025},
  publisher={Nature Publishing Group},
  doi={10.1038/s41598-025-01317-3}
}

@inproceedings{grewal2018radnet,
  title={RADNet: Radiologist level accuracy using deep learning for hemorrhage detection in CT scans},
  author={Grewal, M and Srivastava, MM and Kumar, P and Varadarajan, S},
  booktitle={2018 IEEE 15th International Symposium on Biomedical Imaging (ISBI 2018)},
  pages={281--284},
  year={2018},
  organization={IEEE},
  doi={10.1109/ISBI.2018.8363574}
}

@article{chilamkurthy2018deep,
  title={Development and validation of deep learning algorithms for detection of critical findings in head CT scans},
  author={Chilamkurthy, Sasank and Ghosh, Rohit and Tanamala, Swetha and Biviji, Mustafa and Campeau, Norbert G and Venugopal, Vasantha Kumar and Mahajan, Vidur and Rao, Pooja and Warier, Prashant},
  journal={The Lancet},
  volume={392},
  number={10162},
  pages={2388--2396},
  year={2018},
  doi={10.1016/S0140-6736(18)31645-3}
}
```
