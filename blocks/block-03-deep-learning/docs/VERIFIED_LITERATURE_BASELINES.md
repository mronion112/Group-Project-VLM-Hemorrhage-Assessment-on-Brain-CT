# Tổng hợp Baseline Đã kiểm chứng & Lộ trình Block 3 (`VERIFIED_LITERATURE_BASELINES.md`)

> **Liên kết nhanh:** [Hợp đồng & Checklist (`EVALUATION_CONTRACT.md`)](EVALUATION_CONTRACT.md) | [Thuật ngữ & Công thức (`REFERENCE_GLOSSARY_AND_FORMULAS.md`)](REFERENCE_GLOSSARY_AND_FORMULAS.md) | [Thư viện Bài báo (`papers/README.md`)](papers/README.md)

Mọi số liệu và kiến trúc dưới đây được kiểm tra trực tiếp trên PDF gốc, XML mở (`Europe PMC`), mã nguồn GitHub chính thức và tệp kết quả Block 3. Bằng chứng chi tiết từng bài nằm ở tầng 2 trong `docs/paper_reviews/`.

---

## 1. Mốc Hiện tại & Xung đột `Cls <-> Seg` (trên `30` ca `test.csv`)

- **Part 1 (`ResNet-34 2.5D + Conv1D + Bi-GRU`):** Slice `Any_ICH` AUROC `0.9381` / AUPRC `0.9116`; Case 4 thể phổ biến Mean AUROC `0.8702` (`IPH 0.9028`, `IVH 0.9152`, `SAH 0.8527`, `SDH 0.8102`, `SDH Spec 5.6%`). Nút thắt chính là **`EDH` Case AUROC `0.3269` / AUPRC `0.1393`** (`4` ca Test vs `3` ca Val `0.8667`, phương sai cực lớn vì thiếu mẫu).
- **Part 2 (`SegResNetDS 2.5D`, `80 ep`, `th=0.40, min_cc=20`):** Whole-ICH Mean `0.6202` / Median `0.6984` (`IQR 0.522-0.789`), MAE `6.36 mL`, `r=0.9795`. 5 thể: **`Macro Global = 0.4870`** (`EDH 0.0624`, `SAH 0.3965`), **`Case-wise Mean Present = 0.4009`** (`EDH 0.0608`). `2/30` ca `<5 mL` trượt về `0.000` (`ID_6a6976ae` `EDH 3.19 mL`, `ID_6caf8d60` `IPH 0.052 mL`).
- **Xung đột đã audit ([baseline_conflict_audit.json](../results/baseline_conflict_audit.json) & [step3a_diagnostics.json](../results/step3a_diagnostics.json)):** `internal_mismatch = 0`, `cls_only = 0`, `seg_only = 0`; nhưng khi chạy đủ `.pth` ở Bước 3A, tỷ lệ **`subtype_mismatch` thực tế là `20/28 (71.43%)` trên Val và `22/30 (73.33%)` trên Test** (vượt xa mức cận dưới `7/30` từ CSV). Nguyên nhân chính trên Test là Part 1 thừa `SDH` (`11` ca `cls_only`) và Part 2 thừa `IPH` (`10` ca `seg_only`), cộng thêm lệch `EDH` (`7` ca), `IVH` (`4`), `SAH` (`3`).
- **Guardrail đầu ra:** [consistency_check.py](../tools/src/consistency_check.py) kiểm tra 6 trạng thái (`uncertain_presence`, `internal_mismatch`, `cls_only`, `seg_only`, `subtype_mismatch`, `consistent`), gắn cảnh báo có `message` vào `warnings[]`, tuân thủ `findings.schema.json` v1.0 (**`19/19` guardrail/schema + `6/6` metric/postproc test pass**).

**Checklist Mục 1:**
- [x] Khóa mốc Val/Test và audit `7/30` cận dưới.
- [x] Chạy `.pth` cũ ở Bước 3A (`pass`): đo trọn vẹn xung đột `20/28` Val (`71.43%`) và `22/30` Test (`73.33%`).

---

## 2. Thẩm định 9 Nhóm Tài liệu & Bảng Baseline Theo Trục

| Bài báo / Nguồn | Trạng thái | Phát hiện Chính & Lỗi Đã bắt từ PDF / Code | Kết luận cho Block 3 | Chi tiết Tầng 2 |
| :--- | :--- | :--- | :--- | :--- |
| **CLAIM (MBH-Seg 2024 #1) + `nnU-Net Revisited` (MICCAI 2024) + MBH-Seg 2025** | `Code Verified` + `Full PDF` (`MBH25: Metadata`) | `CLAIM` `submission.py` dùng `nnU-Net v2 ResEncL` + `DA5` + prior + CC voting `EDH/SDH`; lọc `<25 vox` toàn lớp chỉ là **`0.0306 mL`** trung vị (so với **`5 mL = 4,085 vox`**, gấp `163.4x`), nên chỉ dọa ổ `<0.03 mL` chứ không xóa ổ `3 mL`. `nnU-Net Revisited` chứng minh `ResEnc M/L` thắng `SwinUNETR`, `nnFormer`, `U-Mamba` (`No-Mamba` bằng điểm) và `Auto3DSeg`. `MBH-Seg 2025` giữ `DKFZ`/`CLAIM` ở nhóm Finalists. | **Ứng viên số 1:** `nnU-Net v2 ResEnc M/L` + CC voting `EDH/SDH` + thử ngưỡng nhỏ trên Val (bỏ `UNETR`, `SwinUNETR`, `nnFormer`, `U-Mamba`). | [06_claim...md](paper_reviews/06_claim_mbhseg2024_and_nnunet_revisited_2024.md) |
| **`Lin & Yuh` (*Radiology: AI* 2024, `PMC11140498`)** | `Full PDF Verified` | `DRN-38` 2 nhánh + `Noisy Student + Ranker + Ignore Zone [0.3, 0.7] + Pixel Oracle` trên `25k RSNA` nâng CQ500 `AUC 0.907->0.939` (`EDH 0.922->0.976`), `DSC 0.809->0.829`. Bắt lỗi typo `p` (`0.009/0.012` vs `<0.001` cùng PDF) & CI `Oracle`. | Dùng **`Ranker + Ignore [0.3, 0.7] + Pixel-Oracle`** cho `MBH_case-label` (nhưng phải khóa chất lượng Teacher cho `EDH` để tránh tự khuếch đại lỗi). | [03_lin_yuh...md](paper_reviews/03_lin_yuh_radiology_ai_2024.md) |
| **`BHSD 2023` (*MICCAI MLMI* 2023)** | `Full PDF Verified` | Chia `96/96`, crop `[32,128,128]`, 1 HU `[-40,120]`. Table 2: `+200NB` nâng `nnU-Net 3D` `29.44%->35.38%`, **gấp đôi `EDH` (`4.81%->9.77%`)**, giảm FP `1.41->0.84` (`400-800NB` tụt mạnh). Table 4: `CPS 49.50%` > `SupOnly 45.10%`. Bắt 2 lỗi cộng bảng (`nnFormer 26.36%` in `29.19%`; `5class-Merge 2.37%` in `19.68%`). | Bổ sung ca lành tỷ lệ **`1.5-2 : 1`** (~`200-250 NB`); train **1 mạng 6 lớp**; thử `CPS`. | [05_bhsd_2023_wu.md](paper_reviews/05_bhsd_2023_wu.md) |
| **`NVAUTO` + `INSTANCE 2022` (*MedIA* 2023)** | `Full PDF Verified` | Binary `Whole-ICH` (`100` Train / `70` Hidden Test). `NVAUTO` (`SegResNet` 9ch, **18 model x 1,600 ep, 8x V100**) đạt `#1 Dice 0.7206`, **nhưng dính `HD=inf`**, chỉ **`#2` chung cuộc** sau **`Team Vegetable` (`nnU-Net 2D+3D`, `DSC 0.6925`, `#1 NSD 0.5359`, `#1 RVD 0.212`, `0` ca bỏ sót)**. | Chuẩn hóa `DSC + NSD (tau=2mm) + RVD`; thử `nnU-Net 2D+3D` cứu ca `<5 mL` & `SAH`; chạy 5-fold `SegResNetDS` để đối chứng. | [07_nvauto...md](paper_reviews/07_nvauto_and_instance_2022.md) |
| **`PatchFCN` (`arXiv:1806.03265v2` / *PNAS* 2019)** | `Full PDF Verified` | `DRN-38` `240x240` (`443/148` UCSF, **Binary**): Test `AUC 0.976`, `Dice 0.766` (CV `0.722`), suy Cls bằng `L_p (p=256) + max`. Ablation chạy trên Test. | Cơ sở cho **Hướng A (`Seg -> Cls`)** triệt tiêu xung đột nếu giữ được độ nhạy ổ nhỏ. | [02_patchfcn...md](paper_reviews/02_patchfcn_kuo_2019.md) |
| **`SeuTao` (*NeuroImage: Clinical* 2021) & `Shang et al.` (Baidu 2022)** | `Full PDF Verified` | `SeuTao` (`19,530` RSNA, 2D CNN + Bi-GRU, 3 backbone): LB `0.04383`, PhysioNet `EDH 0.953`, CQ500 `EDH 0.980` (typo CI Table 3). **`Shang et al.` có rò rỉ nặng:** dùng ảnh **RSNA Test** cho `FixMatch` và tune ensemble theo **Private LB**. | Giữ `SeuTao` + pretrain RSNA cứu `EDH`; tham khảo `ConvNeXt/Swin + Seq Transformer` end-to-end nhưng **cấm** dùng Test vào SSL. | [08_seutao...md](paper_reviews/08_seutao_rsna2019_and_shang_2022.md) |
| **`SMART-Net` (*MedIA* 2022)** | `Code + Abstract` *(Paper Paywalled)* | Code `losses.py` lỗi **so `sigmoid` Cls với raw logits Seg**; `train.py` lỗi 1 GPU; xuống 3D vẫn tách 2 model. | Lấy ý tưởng **Hướng B** (`GeM Consistency Loss`) nhưng sửa về `[0,1]` và tránh `GeM(p=3)` làm rớt ổ nhỏ trên `512x512`. | [01_smart_net...md](paper_reviews/01_smart_net_kyung_2022.md) |
| **`MedSAM-3` (`2511.19046`) & `Portafaix` (*SWITCH* 2025)** | `Full PDF` (`MedSAM-3`) / `Paywalled` (`Portafaix`) | Trên 14 tập: `MedSAM-3 T` thuần text 2D chỉ đạt `0.08-0.57`; 3D Table 5 (`SAM 3 T` zero-shot) đạt **`0.14-0.61`** (`LiTS 0.137`, `ISLES 0.303`, thua xa `nnU-Net 0.77-0.90`); điểm cao `T+I` cần GT box + `1-2x A100 80GB`. | **Loại hoàn toàn `MedSAM-3`**; chưa xếp hạng `Portafaix` do khóa bản quyền. | [09_medsam3...md](paper_reviews/09_medsam3_and_portafaix_check.md) |
| **`IHSNet / MUNet` (*Sci. Rep.* 2025)** | `Full PDF - REJECTED` | Rò rỉ Patient `51` giữa Train/Test ngay Table 3, Fig. 12 dùng Train Patient `76`, đảo `IPH/SDH`, tính sai `69/71=97.18%` thành `98.71%`, Val Loss overfit. | **Loại bỏ hoàn toàn** (không dùng làm baseline, không dùng `SMOTE`). | [04_ihsnet...md](paper_reviews/04_ihsnet_munet_scirep_2025.md) |

*(Lưu ý: không bài báo ngoài nào chạy trên `30` ca `test.csv` của Block 3; các số trên dùng để chọn ứng viên trước khi thi đấu cùng 1 script trên cùng dữ liệu.)*

**Checklist Mục 2:**
- [x] Hoàn tất thẩm định 9 nhóm tài liệu và gắn trạng thái kiểm chứng trung thực.
- [x] Loại bỏ `MedSAM-3`, `IHSNet`, `UNETR/SwinUNETR/U-Mamba`, và phần `FixMatch` test-set của `Shang`.

---

## 3. Dữ liệu & Giải pháp Thiếu Mask 5 thể

| Nguồn & Đường dẫn / Repo | Quy mô & Nhãn | Trùng lặp với BHSD (`134/28/30`) | Vai trò trong Block 3 |
| :--- | :--- | :--- | :--- |
| **`BHSD` (`manifests/splits/*.csv`)** | `192` ca 3D mask `0..5` (`16 EDH` Train, `0` lành); `.npz` chưa giải nén sẵn trên đĩa | `134` Train / `28` Val / `30` Test (`0` trùng bệnh nhân) | Dữ liệu xương sống; khóa sạch `test.csv`. |
| **`data_raw/MBH_Train_2025_voxel-label`** | `192` ca, 4 nhãn bác sĩ `annot_1..4` (`120/115/192/44`) | **Trùng `190/192`** (`134` Train, `27/28` Val, `29/30` Test) + **`2` ca mới sạch** (`ID_ed6be50a`, `ID_f551e132`) | **Không gộp toàn bộ**; chỉ lấy nhãn đa bác sĩ cho phần Train (kèm `2` ca sạch). |
| **`MBH_Val_2025_voxel-label`** (`mbhseg/mbhseg25` nhánh `valset`) | **`48` ca 3D mới**, mask 5 thể từ 3 bác sĩ (`annot_1,3,5`), `367.8 MB` công khai | **`0` trùng lặp** với Train, Val và Test | **Nguồn mask 5 thể sạch số 1** tăng Train lên **`182-184` ca (`+36%`)**; khi 5-fold CV chỉ đưa vào tập Train. |
| **`MBH_Train_2025_case-label`** (`mbhseg/mbhseg25` nhánh `main`) | **Trước lọc:** `1,980` ca chỉ nhãn cấp ca (`577` bệnh có `38 EDH` + `1,403` lành), `15.59 GB` | **Trùng `2` file Test `ID_3be7cc35`** (mang `EDH,SDH,SAH`); **Train/Val chưa lọc hết** | **Bắt buộc lọc trùng cả `train/val/test.csv`** trước Bước 3B -> lấy **`50-100 NB Val`** + **`~250 NB Train`** + phần bệnh cho `Pixel-Oracle`/`CPS`. |
| **`PhysioNet CT-ICH v1.3.1`** | `75` ca (`36` bệnh có `21 EDH` + `39` lành), mask `0/1` + CSV lát | `0` trùng (`raw_external/` chưa có trên đĩa; **Restricted DUA 1.5.0 cấm chia sẻ**) | Ngoại kiểm `Whole-ICH` & `Cls` Bước 4 (nếu tải hợp lệ theo DUA riêng). |
| **`Seg-CQ500`** (Zenodo `8063220`) | `51` ca 3D mask (2 bác sĩ Karolinska) | `0` trùng BHSD/RSNA | Ngoại kiểm (External Test) Bước 4. |
| **`HemSeg-200` / `500`** (`3DCT-SD-IVH-ICH`) | `200` benchmark (`222` JSONL) / `525`, **chỉ `IPH + IVH`** | `HemSeg-200`: `0` Test; `HemSeg-500`: `5` trùng Test | Ít ưu tiên vì thiếu `EDH/SAH/SDH`; nếu dùng phải lọc full Train/Val/Test. |
| **`RSNA 2019`** (`194.7 GB` nén) | `21,744` ca (`313 EDH`), chỉ nhãn lát | BHSD trích từ RSNA -> bắt buộc lọc `patient_group_id` | Chỉ stream tập con `<30 GB` cho `U3` nếu `U1` hụt nhạy `EDH`. |

**Chiến lược dữ liệu 4 bước:** (1) Mở rộng Train mask sạch từ `134 -> 182-184` (`+48 MBH_Val + 2 sạch`); (2) Thêm `~200-250 NB` Train (tỷ lệ `~1.5-2:1`, giữ `50-100 NB` làm Val độc lập); (3) Ở Tầng 2 mới dùng `CPS` / `Pixel-Oracle + Ranker` trên `MBH_case-label` sạch (chỉ bật cho `EDH` khi Teacher đạt `EDH Dice >= 0.35-0.40`); (4) Ngoại kiểm `Seg-CQ500` / `PhysioNet`.

**Checklist Mục 3:**
- [x] Kiểm trùng xong `MBH_Train_voxel`, `MBH_Val_2025`, `ID_3be7cc35` trong `MBH_case-label` và `HemSeg`.
- [ ] Lọc trùng nốt `MBH_case-label` với `train/validation/test.csv`, chốt `50-100 NB Val` + `~250 NB Train`, tải & hợp nhất `48 MBH_Val`.

---

## 4. Top 4 Ứng viên Bước 3 & Lộ trình Thực nghiệm

Thử nghiệm theo **2 Tầng công bằng** (`Tầng 1`: cùng tập `134+48+2+~250 NB`; `Tầng 2`: thêm `SSL/RSNA`):

| Ứng viên | Hướng `Cls <-> Seg` | Cấu hình Chính | Cơ sở Bài báo | Điểm mạnh & Điều kiện Bắt buộc khi Chạy |
| :--- | :--- | :--- | :--- | :--- |
| **`U1` (Chủ lực): `nnU-Net v2 Unified (Seg -> Cls)`** | **Hướng A** (1 model duy nhất) | `nnU-Net v2 ResEnc M` (`~9.1 GB, ~12h/fold`) hoặc `ResEnc L` (`~22.7 GB, ~35h/fold`) + `DA5` -> CC Voting `EDH/SDH` -> suy Cls từ mask/softmax Seg | `CLAIM`, `nnU-Net Revisited`, `BHSD`, `PatchFCN` | Hết 100% xung đột nếu suy nhãn Cls từ đúng mask cuối. **Bắt buộc kiểm tra:** latency `<=60s/ca`, `1-ch HU` vs `3-window`, và chạy `Hướng A probe` trên Val. |
| **`U2`: `Multi-task Encoder + Fixed Consistency`** | **Hướng B** (1 Encoder, 2 Head) | `SegResNetDS 2.5D` (`9` ch) hoặc `ConvNeXt-UNet` thêm 6-label Cls Head + consistency trên xác suất `[0,1]` + cân bằng phân cấp | `SMART-Net` (sửa lỗi `sigmoid vs logits`), `Lin & Yuh` | **Bắt buộc sửa bẫy `GeM(p=3)`** trên `512x512` (10 px `p=0.99` chỉ ra `0.033`, phải dùng `p` cao / `top-k` / `LogSumExp`), thêm gradient checkpointing nếu ghép Z-seq và kiểm tra tránh tụt `Dice`. |
| **`U3` (Dự phòng): `2-Branch SOTA + Khớp chéo`** | **Hướng C** (2 model + [consistency_check.py](../tools/src/consistency_check.py)) | Seg thắng Tầng 1 + Cls end-to-end `ConvNeXt/ResNet + Seq Transformer` (stream RSNA chọn lọc + `MBH_case-label`, bỏ `FixMatch` test của Shang) + calibration `SDH` | `CLAIM`, `SeuTao`, `Shang` (end-to-end), `Lin & Yuh` | Giảm lệch nhờ cả 2 nhánh giàu `EDH`, vẫn còn rủi ro `subtype_mismatch` nhẹ. **Chỉ làm nếu `U1` trượt ngưỡng `Any_ICH` / `EDH`**. |
| **`U4` (Đối chứng): `5-fold SegResNetDS 2.5D + CC Voting`** | **Hướng A hoặc C** | Pipeline `SegResNetDS` sẵn có, nâng `5-fold` trên đúng dữ liệu Tầng 1 + CC Voting `EDH/SDH` | `NVAUTO`, `CLAIM` | Đánh dấu mức thắng thực của `U1`/`U2` so với kiến trúc cũ. Nếu test `Adaptive Post-Processing` trên `28` Val phải khóa FPR trên `NB Val`. |

**Phát hiện Thực nghiệm Bước 3A trên `28` ca Validation ([step3a_diagnostics.json](../results/step3a_diagnostics.json)):**
- **`CLAIM CC Voting EDH/SDH`:** Nâng `5-Sub Macro Global` (`0.4593 -> 0.4626`) và `SDH` (`Global 0.2721 -> 0.2875`, cứu `ID_69e721e0` `EDH 0.7599->0.8008` và `ID_a40e10b0` `SDH 0.3704->0.5487`), nhưng hạ `EDH Present` (`0.3451 -> 0.2669`) do `ID_90b88b8b` có cả `EDH+SDH` dính nhau bị gộp sang `SDH`; lọc `<25 vox` không cải thiện (`0.4626`); `min_cc=20` giữ ổn ổ `<5 mL` hơn `0/5/10`; `Adaptive Fallback` chưa kích hoạt (`0/28` mask rỗng trên Val, cần khóa trên `NB Val` ở Bước 3B). Vì vậy Bước 3B bắt buộc ablate cả có và không có `CC Voting` khi Teacher mạnh hơn.
- **`Hướng A Probe (Seg -> Cls)` thắng áp đảo Part 1 Cls:** Không cần train thêm mạng phân loại, điểm không gian `Seg A_lp256` từ `SegResNetDS` đạt Slice 5-Sub **`AUROC 0.9225 / AUPRC 0.6566`** (hơn Part 1 `0.8910 / 0.5150`, riêng `EDH AUPRC 0.2637` vs `0.1050` và `SDH AUPRC 0.5114` vs `0.2573`). Ở mức ca, `Seg A_lp256_top2` đạt **`AUROC 0.9160 / AUPRC 0.8267 / F1 0.8218`** (`SDH 0.8667` vs `0.5833` của Part 1 `0.7952 / 0.7355`), còn `Seg A_mask_prob_voting_gt0` đạt **`0/28 (0.0%)` xung đột** mà vẫn thắng Part 1 (`0.8742 / 0.7943`). Kết quả này xác nhận ưu tiên số 1 cho **`U1`** và **`U2`** ở Bước 3B.

**Checklist Mục 4 (Thứ tự Bước 3 -> 5):**
- [x] **3A (`0 GPU`):** Tái lập chuẩn mô hình gốc; đo đủ xung đột `20/28` Val & `22/30` Test; kiểm chứng `CC Voting`, ngưỡng nhỏ và khẳng định **`Hướng A (Seg -> Cls)` thắng Part 1 `+0.12` Case AUROC** trên `28` Val.
- [ ] **3B:** Khóa dữ liệu Tầng 1 + `NB Val`, viết 1 eval script chung, chạy Smoke Test 1 fold cho `U1, U2, U4`.
- [ ] **3C:** Chạy `5-fold CV` Tầng 1 cho Top 2 + Tầng 2 (`SSL` / `U3` nếu cần).
- [ ] **4 & 5:** Mở `30` Test **1 lần**, ngoại kiểm `Seg-CQ500`/`PhysioNet`, cập nhật `Report.md`, `Report_Block3_Full.docx`, `Guide.md`.

---

## 5. Tổng quan Kiến trúc Đội Top & Vì sao `NVAUTO + RSNA 2019` bị vượt mặt

- **`SeuTao` (`RSNA 2019 #1`):** Chạy 2 chặng tách rời (`2D CNN` 3 cửa sổ chấm từng lát -> ghép chuỗi qua `Bi-GRU`). Cực mạnh trên `19,530` ca RSNA (`313 EDH`), nhưng không vẽ mask và đứt gradient giữa 2 chặng.
- **`NVAUTO` (`INSTANCE 2022 #1 Dice / #2 Chung cuộc`):** `SegResNet` nhận `2.5D` `9` kênh + 3 tầng Deep Supervision. Đạt `0.7206` ở bài toán **nhị phân** nhờ train **`18` model x `1,600` ep trên `8x V100`**, nhưng vẫn bỏ sót ca nhỏ (`HD = inf`).
- **`Team Vegetable` (`INSTANCE 2022 #1 Chung cuộc`):** Ghép `nnU-Net 2D + 3D` + Weighted CE + ensemble theo độ bất định -> **`0` ca bỏ sót (`HD 35.27 mm`, `#1 NSD 0.5359`, `#1 RVD 0.212`)**.
- **`CLAIM` (`MBH-Seg 2024 #1`) & `nnU-Net Revisited` (`2024`):** Dùng `nnU-Net v2 ResEncL` + `DA5` + prior + CC voting `EDH/SDH`; chứng minh `nnU-Net ResEnc M/L` thắng Transformer/Mamba/Auto3DSeg ở mức GPU đơn.
- **`PatchFCN` / `Lin & Yuh` (`DRN-38`):** Suy Cls từ mask (`Hướng A`) hoặc gắn 2 đầu `Cls+Seg` + `Noisy Student Ranker + Pixel-Oracle`.
- **`SMART-Net` / `Shang et al.`:** `SMART-Net` nối 1 Encoder 2 đầu qua `GeM` (`Hướng B`, code gốc lỗi `sigmoid vs logits`); `Shang` nối end-to-end `Swin + Seq Transformer` (nhưng phần SSL lấy test set nên bỏ).

**4 lý do `NVAUTO + RSNA 2019` bị vượt mặt bởi 3 hướng mới (`U1, U2, U3`):**
1. **Dừng ở 2019-2022:** bỏ sót `MBH-Seg 2024/2025` (đúng 5 thể trên BHSD) và chọn nhầm đội `#2` (`NVAUTO`) thay vì `#1` (`Team Vegetable` `nnU-Net`).
2. **Lệch bài toán:** `NVAUTO` chỉ làm nhị phân, `SeuTao` chỉ phân loại -> ghép 2 nhánh rời tự sinh xung đột `>= 23.33%`.
3. **Lệch quy mô:** `18` model `8x V100` / `19,530` ca RSNA khi co thành `1` model trên `134` ca BHSD không có ca lành bị gãy `EDH` (`0.33`) và trượt `SDH`.
4. **Ảo giác số liệu & quên dữ liệu:** `Report.md` so lệch `Global/Median` với `Case-wise Mean` của `nnU-Net` (vốn bị bóp yếu trong BHSD 2023), đồng thời bỏ quên `BHSD Table 2` (`+200NB` gấp đôi `EDH`) và `48` ca sạch `MBH_Val_2025`.

**Checklist Mục 5:**
- [x] Rà xong nguyên nhân lệch kiến trúc/dữ liệu và chốt xong cơ sở chọn `U1`-`U4`.
- [ ] Cập nhật bảng đối chuẩn chuẩn hóa lại vào `Report.md` khi đến Bước 5.
