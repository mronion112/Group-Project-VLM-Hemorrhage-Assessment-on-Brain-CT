# Sổ tay Tra cứu Thuật ngữ & Công thức Chuẩn Block 3 (`REFERENCE_GLOSSARY_AND_FORMULAS.md`)

> **Liên kết nhanh:** [Hợp đồng & Checklist (`EVALUATION_CONTRACT.md`)](EVALUATION_CONTRACT.md) | [Tổng hợp Baseline (`VERIFIED_LITERATURE_BASELINES.md`)](VERIFIED_LITERATURE_BASELINES.md) | [Thư viện Bài báo (`papers/README.md`)](papers/README.md)

Tài liệu tra cứu gọn 2 phần: giải thích thuật ngữ dễ hiểu (Phần I) và toàn bộ công thức toán học **theo đúng ký hiệu gốc trong bài báo/giáo trình khoa học kèm chú thích biến và trích dẫn** (Phần II & III).

---

## Phần I. Bảng Tra cứu Thuật ngữ Dễ hiểu

### 1. Y khoa, Ảnh CT & Vật lý Thể tích
- **`ICH` & `Any_ICH`:** Xuất huyết nội sọ nói chung; `Any_ICH` là nhãn Có/Không có máu ở lát cắt hoặc ca chụp.
- **`Whole-ICH`:** Gộp tất cả 5 thể thành **1 khối vùng máu chung duy nhất** (`0/1`) để chấm vị trí tổng và tổng thể tích máu (`mL`).
- **`5 Subtypes` (`EDH, SDH, SAH, IPH, IVH`):** `EDH` (ngoài màng cứng, hiếm nhất -> hay nhầm `SDH`); `SDH` (dưới màng cứng, lưỡi liềm sát sọ); `SAH` (dưới nhện, dải mảnh len khe não); `IPH` (trong nhu mô não, phổ biến nhất); `IVH` (trong não thất).
- **`CT`, `HU`, `3 cửa sổ`:** `HU` đo độ cản tia X (`0` nước, `50-95` máu tươi, `700+` xương). Block 3 tách mỗi lát thành 3 dải `Brain (40/80)`, `Subdural (80/200)`, `Bone (600/2800)` ([chi tiết vật lý](explanations/02_ct_multi_windowing_hu_and_seutao.md)).
- **`Voxel <-> mL` trên BHSD (`192` ca):** `Voxel` là điểm ảnh 3D, trung vị `1.2239 mm^3` (`1.25 mm^3` lý thuyết `0.5x0.5x5.0 mm`). Vì vậy **`25 voxels` chỉ bằng trung vị `0.0306 mL`** (`0.03125 mL` lý thuyết), còn **`5 mL` bằng `4,085 voxels`** (**gấp `163.4x` / `160x` lý thuyết**).
- **`Non-Bleed (NB)` & `96B+200NB`:** Ca não lành (`GT = 0`); `96B+200NB` nghĩa là `96` ca bệnh + `200` ca lành.
- **`Mask`, `GT`, `Multi-annotator`:** `Mask` là ảnh tô nhãn từng voxel (`0..5`); `GT` là đáp án bác sĩ; `label_annot_1..5` là nhiều bác sĩ cùng vẽ độc lập.

### 2. Thước đo Hiệu năng & Thống kê
- **`Baseline` vs `SOTA`:** `Baseline` là mốc chuẩn ban đầu để đối chiếu; `SOTA` là phương pháp mạnh nhất hiện tại cho đúng bài toán.
- **`AUROC` vs `AUPRC`:** `AUROC` (`0.5..1.0`) đo xếp hạng dương vs âm, dễ cao ảo khi lớp hiếm có nhiều âm tính. `AUPRC` chỉ đo độ chuẩn vs độ nhạy trên lớp dương, bắt buộc cho `EDH` (*Metrics Reloaded*, trả `null` nếu đơn lớp).
- **`Sens`, `Spec`, `F1`, `Normal-Scan FP`:** Độ nhạy (bắt trúng máu), Độ đặc hiệu (báo đúng không bệnh), trung bình điều hòa Precision-Recall, và thể tích vẽ nhầm trên ca lành (`mL`, lý tưởng `0`).
- **`Weighted Log-loss`:** Hàm phạt RSNA 2019 (nhân đôi trọng số cho `Any_ICH`).
- **`Case-wise Mean Present Dice` vs `Global 3D Dice`:**
  - *Ví dụ 2 bệnh nhân `IPH`:* Ca A (`10,000` vox, trúng `9,000`, `Dice = 0.90`) và Ca B (`100` vox, sót `Dice = 0.00`).
  - **`Case-wise Mean Present Dice`** (`BHSD/MBH-Seg`): chia trung bình theo số ca -> `(0.90 + 0.00)/2 = 0.4500` (mỗi ca 1 phiếu, lộ rõ lỗi sót ổ nhỏ).
  - **`Global 3D Dice`:** gộp tổng voxel rồi tính 1 lần -> `2*9,000/(10,000+10,100) = 0.8955` (khối lớn át ổ nhỏ).
- **`Median` & `IQR`:** Trung vị (`Q50`, ít bị ca `0.000` kéo méo) và khoảng tứ phân vị (`[Q25, Q75]`, chứa `50%` ca giữa).
- **`HD95` vs `NSD` (`tau = 2.0 mm`):** `HD` là khoảng cách biên lớn nhất (`mm`, thành `inf` nếu mask rỗng); `NSD` là `%` bề mặt nằm trong dung sai `tau` mm, không bị `inf`.
- **`Volume MAE`, `RVD`, `Pearson r`:** Sai số thể tích tuyệt đối (`mL`), sai số thể tích tương đối (`|V_pred-V_gt|/V_gt`, báo `Median (IQR)` + `Signed RVD`, bỏ `V_gt=0`), và tương quan tuyến tính.
- **`5-fold CV` & `Overlap=0`:** Chia `5` phần theo `patient_group_id` quay vòng để giảm phương sai; `Overlap=0` đảm bảo không rò rỉ bệnh nhân giữa Train và Val/Test.

### 3. Kiến trúc, Bán giám sát & Hợp đồng `findings.json`
- **`Cls` vs `Seg` & Đa nhãn 1 lát:** `Cls` xuất `6` đầu ra `Sigmoid` độc lập nên 1 lát có thể cùng báo nhiều thể (`IPH + IVH + SAH`); `Seg` dùng `Softmax` gán 1 lớp duy nhất `0..5` cho mỗi voxel.
- **`2.5D` (`3` lát -> `9` kênh):** Xếp cố định `0..2` ($z-1$), `3..5` ($z$), `6..8` ($z+1$) nhưng chấm loss chỉ theo **đúng lát giữa `z`**, giúp kênh giữa quyết định nhãn lát `z` và 2 lát rìa kiểm tra độ liên tục ([chi tiết `conv1`](explanations/01_resnet34_conv1_3ch_to_9ch_and_imagenet_norm.md)).
- **`SSL` (`Noisy Student + Ranker + Ignore [0.3,0.7] + Pixel-Oracle`, `CPS`):** Khai thác ca chưa mask bằng pseudo-label có màng lọc vùng mờ hoặc 2 mạng dạy chéo nhau (`CPS`).
- **`Hướng A / B / C` & `consistency_check.py`:** `A` (1 model Seg suy Cls), `B` (1 Encoder chung 2 Head), `C` (2 model + kiểm tra chéo 6 trạng thái: `consistent`, `uncertain_presence`, `internal_mismatch`, `cls_only`, `seg_only`, `subtype_mismatch`; ghi `warnings[]`, hạ `status="partial"` theo `findings.schema.json` v1.0).

**Checklist Phần I:**
- [x] Đọc nhanh bảng thuật ngữ trước khi đối chiếu bảng số ở `EVALUATION_CONTRACT.md` và `VERIFIED_LITERATURE_BASELINES.md`.
- [ ] Mở `docs/explanations/01..05` chỉ khi cần xem ví dụ số chi tiết từng bước cài đặt.

---

## Phần II. Toàn bộ Công thức Toán học Chuẩn Khoa học (Trích dẫn Nguyên bản)

> Chỉ giữ các công thức chuẩn có nguồn bài báo/giáo trình chính thống kèm chú thích từng biến và trích dẫn [1-24].

### 1. Vật lý CT & Biểu diễn Không gian
**1.1. Thang Hounsfield (`HU`):**
$$\text{HU} = 1000 \times \frac{\mu - \mu_{\text{water}}}{\mu_{\text{water}} - \mu_{\text{air}}}$$
- *Ký hiệu:* $\mu$ hệ số suy giảm tia X của mô; $\mu_{\text{water}}, \mu_{\text{air}}$ hệ số suy giảm chuẩn của nước và không khí.
- *Nguồn:* Hounsfield (1973); Bushberg et al. (2020) [1, 2].

**1.2. Biến đổi Cửa sổ CT (`CT Windowing`):**
$$x_{\text{win}} = \operatorname{clip}\!\left(\frac{\text{HU} - (L - W/2)}{W},\; 0,\; 1\right)$$
- *Ký hiệu:* $\text{HU}$ giá trị Hounsfield; $L$ tâm cửa sổ (*Window Level*); $W$ bề rộng cửa sổ (*Window Width*); $\operatorname{clip}(u,0,1) = \min(\max(u,0),1)$.
- *Nguồn:* Bushberg et al. (2020) [2]; Wang et al., *NeuroImage: Clinical* (2021, Sec. 2.2) [3]; Siddiquee et al., `arXiv:2209.10648` (2022, Sec. 2) [4].

**1.3. Thể tích Vật lý từ Lưới Voxel:**
$$V = N_{\text{voxel}} \cdot \Delta x \cdot \Delta y \cdot \Delta z$$
- *Ký hiệu:* $N_{\text{voxel}}$ số voxel dương tính; $\Delta x, \Delta y, \Delta z$ kích thước vật lý 3 cạnh của 1 voxel ($\text{mm}$; chia $1000$ để đổi $\text{mm}^3 \to \text{mL}$).
- *Nguồn:* Bushberg et al. (2020) [2]; Li et al., *MedIA* (2023) [18].

### 2. Hàm Kích hoạt & Hàm Mất mát (`Losses`)
**2.1. Hàm Sigmoid & Hàm Softmax:**
$$\sigma(z_c) = \frac{1}{1 + e^{-z_c}}, \qquad \operatorname{softmax}(\mathbf{z})_c = \frac{e^{z_c}}{\sum_{j=1}^{K} e^{z_j}}$$
- *Ký hiệu:* $\mathbf{z} = (z_1,\dots,z_K)$ vector logit cho $K$ lớp; $z_c$ logit lớp $c$; $e$ cơ số tự nhiên.
- *Nguồn:* Goodfellow, Bengio & Courville (*Deep Learning*, MIT Press 2016, Ch. 6.2.2) [5].

**2.2. Weighted Multi-label Log-loss (RSNA 2019):**
$$\mathcal{L}_{\text{w}} = -\frac{\sum_{k=1}^{6} w_k \big[y_k \log(\hat{p}_k) + (1 - y_k)\log(1 - \hat{p}_k)\big]}{\sum_{k=1}^{6} w_k}$$
- *Ký hiệu:* $k \in \{1..6\}$ (`Any_ICH` và 5 thể); $y_k \in \{0,1\}$ nhãn thật; $\hat{p}_k \in [10^{-15}, 1-10^{-15}]$ xác suất dự đoán; trọng số $w_1=2$, $w_{2..6}=1$.
- *Nguồn:* Flanders et al., *Radiology: AI* (2020, `10.1148/ryai.2020190211`) [6]; Wang et al. (2021) [3].

**2.3. Soft Dice Loss (`V-Net` / `SegResNet`):**
$$L_{\text{dice}} = 1 - \frac{2 \sum p_{\text{true}} p_{\text{pred}}}{\sum p_{\text{true}}^2 + \sum p_{\text{pred}}^2 + \epsilon}$$
- *Ký hiệu:* $p_{\text{true}} \in \{0,1\}$ nhãn GT voxel; $p_{\text{pred}} \in [0,1]$ xác suất dự đoán; $\sum$ lấy trên toàn bộ voxel; $\epsilon > 0$ hằng số chống chia $0$.
- *Nguồn:* Milletari et al. (*3DV* 2016, Eq. 1) [7]; Myronenko (`arXiv:1810.11654`, *MICCAI BrainLes* 2018, Eq. 2, p. 5) [8].

**2.4. Deep Supervision Loss (`NVAUTO`):**
$$\text{Loss} = \sum_{i=0}^{4} \frac{1}{2^i}\,\text{Loss}(\text{pred},\; \text{target}\downarrow)$$
- *Ký hiệu:* $i$ tầng độ phân giải Decoder; $\text{Loss}(\cdot,\cdot)$ là tổ hợp `Dice + CrossEntropy`; $\text{target}\downarrow$ là nhãn GT nội suy láng giềng gần khớp kích thước tầng $i$.
- *Nguồn:* Siddiquee et al., `arXiv:2209.10648` (2022, Eq. 1, p. 3) [4].

**2.5. Generalized Mean Pooling (`GeM`):**
$$\mathbf{f}^{(g)} = \left[f_1^{(g)} \cdots f_k^{(g)} \cdots f_K^{(g)}\right]^{\top}, \qquad f_k^{(g)} = \left(\frac{1}{|\mathcal{X}_k|}\sum_{x \in \mathcal{X}_k} x^{p_k}\right)^{1/p_k}$$
- *Ký hiệu:* $\mathcal{X}_k$ tập điểm không gian trên bản đồ đáp ứng kênh $k$; $|\mathcal{X}_k|=H \times W$; $p_k \ge 1$ bậc lũy thừa tổng quát.
- *Nguồn:* Radenović, Tolias & Chum (*IEEE TPAMI* 2019, Eq. 4) [9].

**2.6. Chuẩn hóa Không gian $L_p$-norm (`PatchFCN`):**
$$s_{\text{frame}}(z) = \left(\sum_{u,v} P_{z}(u,v)^{p}\right)^{1/p}, \qquad s_{\text{stack}} = \max_{z} s_{\text{frame}}(z)$$
- *Ký hiệu:* $P_z(u,v) \in [0,1]$ xác suất pixel $(u,v)$ trên lát $z$; $p$ bậc chuẩn (`p = 256` trong PatchFCN); $s_{\text{frame}}$ điểm lát; $s_{\text{stack}}$ điểm cả ca.
- *Nguồn:* Kuo et al., *PNAS* 2019 / `arXiv:1806.03265v2` (Sec. 3, p. 3) [10].

**2.7. Cross Pseudo Supervision (`CPS`):**
$$\mathcal{L}_{\text{cps}} = \frac{1}{|\mathcal{D}^u|}\sum_{X \in \mathcal{D}^u}\frac{1}{|\Omega|}\sum_{i \in \Omega}\Big(\ell_{\text{ce}}(\mathbf{p}_{1,i}, \mathbf{y}_{2,i}) + \ell_{\text{ce}}(\mathbf{p}_{2,i}, \mathbf{y}_{1,i})\Big)$$
- *Ký hiệu:* $\mathcal{D}^u$ tập không nhãn; $\Omega$ tập vị trí pixel trong ảnh $X$; $\mathbf{p}_{1,i}, \mathbf{p}_{2,i}$ xác suất softmax tại $i$ của 2 mạng; $\mathbf{y}_{1,i}, \mathbf{y}_{2,i}$ nhãn giả one-hot từ mạng đối ứng; $\ell_{\text{ce}}$ Cross-Entropy.
- *Nguồn:* Chen et al. (*CVPR* 2021, Eq. 3) [11]; Wu et al. (*MICCAI MLMI* 2023, Table 4) [12].

### 3. Thước đo Đánh giá Phân đoạn (`Segmentation Metrics`)
**3.1. Dice Similarity Coefficient (`DSC`):**
$$\text{DSC}(A, B) = \frac{2\,|A \cap B|}{|A| + |B|}$$
- *Ký hiệu:* $A$ tập voxel dự đoán; $B$ tập voxel GT; $|\cdot|$ tổng số voxel (*Case-wise Mean*: tính riêng từng ca rồi trung bình; *Micro/Global*: cộng dồn voxel cả tập rồi chia 1 lần).
- *Nguồn:* Dice (1945) [13]; Sørensen (1948) [14]; Wu et al. (2023) [12]; Maier-Hein et al. (*Nature Methods* 2024) [15].

**3.2. Normalized Surface Dice (`NSD`):**
$$\text{NSD}(\partial A, \partial B; \tau) = \frac{\left|\partial A \cap B_\partial^{(\tau)}\right| + \left|\partial B \cap A_\partial^{(\tau)}\right|}{|\partial A| + |\partial B|}$$
- *Ký hiệu:* $\partial A, \partial B$ tập điểm bề mặt của mask dự đoán và GT; $\tau > 0$ bán kính dung sai biên ($\text{mm}$); $B_\partial^{(\tau)} = \{x \in \mathbb{R}^3 : \exists\, b \in \partial B,\; \|x - b\|_2 \le \tau\}$.
- *Nguồn:* Nikolov et al. (*JMIR* 2021, `arXiv:1809.04430`) [16]; Isensee et al. (*MICCAI* 2024) [17]; Li et al. (*MedIA* 2023, Sec. V-C) [18].

**3.3. Khoảng cách Hausdorff (`HD` & `HD95`):**
$$\text{HD}(\partial A, \partial B) = \max\!\big(h(\partial A, \partial B),\; h(\partial B, \partial A)\big), \qquad h(\partial A, \partial B) = \sup_{a \in \partial A}\inf_{b \in \partial B}\|a - b\|_2$$
- *Ký hiệu:* $h(\partial A, \partial B)$ khoảng cách có hướng từ $\partial A$ tới $\partial B$; $\|a-b\|_2$ khoảng cách Euclid ($\text{mm}$); `HD95` lấy phân vị $95\%$.
- *Nguồn:* Huttenlocher et al. (*IEEE TPAMI* 1993) [19]; Maier-Hein et al. (*Nature Methods* 2024) [15].

**3.4. `RVD`, `Volume MAE`, & `Pearson r`:**
$$\text{RVD}_{\text{signed}} = \frac{V_{\text{pred}} - V_{\text{gt}}}{V_{\text{gt}}}, \qquad \text{RVD}_{\text{unsigned}} = \frac{|V_{\text{pred}} - V_{\text{gt}}|}{V_{\text{gt}}}, \qquad \text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|V_{\text{pred},i} - V_{\text{gt},i}|$$
$$r = \frac{\sum_{i=1}^{N}(V_{\text{pred},i} - \bar{V}_{\text{pred}})(V_{\text{gt},i} - \bar{V}_{\text{gt}})}{\sqrt{\sum_{i=1}^{N}(V_{\text{pred},i} - \bar{V}_{\text{pred}})^2 \sum_{i=1}^{N}(V_{\text{gt},i} - \bar{V}_{\text{gt}})^2}}$$
- *Ký hiệu:* $V_{\text{pred},i}, V_{\text{gt},i}$ thể tích dự đoán và GT của ca $i$ ($V_{\text{gt}} > 0$ với RVD); $N$ số ca; $\bar{V}$ giá trị trung bình mẫu.
- *Nguồn:* Heimann et al. (*IEEE TMI* 2009) [20]; Li et al. (*MedIA* 2023, Sec. III-B & V-C) [18]; Pearson (1895) [21].

### 4. Thước đo Phân loại (`Classification Metrics`)
**4.1. `Sensitivity, Specificity, Precision, F1`:**
$$\text{Sensitivity} = \frac{\text{TP}}{\text{TP}+\text{FN}}, \quad \text{Specificity} = \frac{\text{TN}}{\text{TN}+\text{FP}}, \quad \text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Sensitivity}}{\text{Precision} + \text{Sensitivity}}$$
- *Ký hiệu:* $\text{TP}, \text{TN}, \text{FP}, \text{FN}$ số mẫu dương thật, âm thật, dương giả, âm giả tại một ngưỡng cắt cố định.
- *Nguồn:* van Rijsbergen (*Information Retrieval*, 1979) [22].

**4.2. `AUROC` (Mann-Whitney U) & `AUPRC` (`Average Precision`):**
$$\text{AUROC} = \frac{1}{N_+ N_-}\sum_{i \in \text{Pos}}\sum_{j \in \text{Neg}}\left[\mathbf{1}(s_i > s_j) + \frac{1}{2}\mathbf{1}(s_i = s_j)\right], \qquad \text{AP} = \sum_{n}\big(\text{Recall}_n - \text{Recall}_{n-1}\big)\,\text{Precision}_n$$
- *Ký hiệu:* $\text{Pos}, \text{Neg}$ tập dương ($N_+$ mẫu) và âm ($N_-$ mẫu); $s_i, s_j$ điểm dự đoán; $\mathbf{1}(\cdot)$ hàm chỉ thị; $\text{Recall}_n, \text{Precision}_n$ tại bậc ngưỡng $n$ giảm dần.
- *Nguồn:* Hanley & McNeil (*Radiology* 1982) [23]; Boyd et al. (*ECML PKDD* 2013) [24]; Maier-Hein et al. (*Nature Methods* 2024) [15].

**Checklist Phần II:**
- [x] Đảm bảo 100% công thức dùng đúng ký hiệu gốc, đủ chú thích biến và trích dẫn [1-24].
- [ ] Mọi công thức mới phát sinh khi triển khai Bước 3 phải trích nguồn tương đương trước khi thêm vào đây.

---

## Phần III. Tài liệu Tham khảo (`References`)

1. Hounsfield GN. *Computerized transverse axial scanning (tomography): Part 1. Description of system*. Br J Radiol. 1973;46(552):1016-1022.
2. Bushberg JT, Seibert JA, Leidholdt EM, Boone JM. *The Essential Physics of Medical Imaging* (4th ed.). Wolters Kluwer; 2020.
3. Wang X, Shen T, Yang S, et al. *A deep learning algorithm for automatic detection and classification of acute intracranial hemorrhages in head CT scans*. NeuroImage: Clinical. 2021;32:102785 (`PMC8377493`).
4. Siddiquee MMR, Yang D, He Y, Xu D, Myronenko A. *Automated segmentation of intracranial hemorrhages from 3D CT: INSTANCE 2022 challenge report*. `arXiv:2209.10648` (2022).
5. Goodfellow I, Bengio Y, Courville A. *Deep Learning*. MIT Press; 2016.
6. Flanders AE, Prevedello LM, Choy G, et al. *Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge*. Radiology: AI. 2020;2(3):e190211.
7. Milletari F, Navab N, Ahmadi SA. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*. 3DV 2016.
8. Myronenko A. *3D MRI brain tumor segmentation using autoencoder regularization*. MICCAI BrainLes 2018 (`arXiv:1810.11654`).
9. Radenović F, Tolias G, Chum O. *Fine-tuning CNN Image Retrieval with No Human Annotation*. IEEE TPAMI. 2019;41(7):1655-1668.
10. Kuo W, Häne C, Mukherjee P, Malik J, Yuh EL. *Expert-level detection of acute intracranial hemorrhage on head computed tomography using deep learning*. PNAS. 2019;116(45):22737-22745 (`arXiv:1806.03265v2`).
11. Chen X, Yuan Y, Zeng G, Wang J. *Semi-Supervised Semantic Segmentation with Cross Pseudo Supervision*. CVPR 2021.
12. Wu B, Xie Y, Zhang Z, et al. *BHSD: A 3D Multi-Class Brain Hemorrhage Segmentation Dataset*. MICCAI MLMI 2023 (`arXiv:2308.11298v2`).
13. Dice LR. *Measures of the amount of ecologic association between species*. Ecology. 1945;26(3):297-302.
14. Sørensen T. *A method of establishing groups of equal amplitude in plant sociology based on similarity of species content*. K Dan Vidensk Selsk Biol Skr. 1948;5(4):1-34.
15. Maier-Hein L, Reinke A, Godau P, et al. *Metrics reloaded: recommendations for image analysis validation*. Nature Methods. 2024;21:195-212.
16. Nikolov S, Blackwell S, Zverovitch A, et al. *Clinically applicable segmentation of head and neck anatomy for radiotherapy: deep learning algorithm development and validation study*. J Med Internet Res. 2021;23(7):e26151 (`arXiv:1809.04430`).
17. Isensee F, Wald T, Ulrich C, et al. *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation*. MICCAI 2024 (`arXiv:2404.09556v2`).
18. Li X, Luo G, Wang W, et al. *The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge*. Medical Image Analysis. 2023;90:102967 (`arXiv:2301.03281v2`).
19. Huttenlocher DP, Klanderman GA, Rucklidge WJ. *Comparing images using the Hausdorff distance*. IEEE TPAMI. 1993;15(9):850-863.
20. Heimann T, van Ginneken B, Styner MA, et al. *Comparison and evaluation of methods for liver segmentation from CT datasets*. IEEE TMI. 2009;28(8):1251-1265.
21. Pearson K. *Note on regression and inheritance in the case of two parents*. Proc R Soc Lond. 1895;58:240-242.
22. van Rijsbergen CJ. *Information Retrieval* (2nd ed.). Butterworth-Heinemann; 1979.
23. Hanley JA, McNeil BJ. *The meaning and use of the area under a receiver operating characteristic (ROC) curve*. Radiology. 1982;143(1):29-36.
24. Boyd K, Eng KH, Page CD. *Area under the precision-recall curve: point estimates and confidence intervals*. ECML PKDD 2013.
