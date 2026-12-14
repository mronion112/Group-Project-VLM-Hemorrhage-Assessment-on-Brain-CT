# Hợp đồng Đo lường & Tiến độ Block 3 (`EVALUATION_CONTRACT.md`)

> **Liên kết nhanh:** [Thuật ngữ & Công thức (`REFERENCE_GLOSSARY_AND_FORMULAS.md`)](REFERENCE_GLOSSARY_AND_FORMULAS.md) | [Tổng hợp Baseline (`VERIFIED_LITERATURE_BASELINES.md`)](VERIFIED_LITERATURE_BASELINES.md) | [Chi tiết bài báo (`papers/README.md`)](papers/README.md)

Chuẩn đánh giá thống nhất cho Bước 3 và Bước 4, dựa trên *Metrics Reloaded* (2024), `INSTANCE 2022` ([Li et al., *MedIA* 2023](papers/INSTANCE_2022_Challenge_MedIA2023_Li_et_al_arXiv2301.03281.pdf)), `BHSD 2023` ([Wu et al., 2023](papers/BHSD_2023_MICCAI_MLMI_Wu_et_al_arXiv2308.11298.pdf)), `MBH-Seg 2024/2025` và `RSNA 2019`.

---

## 1. Chia tập, Chống rò rỉ & 2 Tầng Thí nghiệm

- **Đóng băng tập Test:** `manifests/splits/test.csv` (`30` ca / `1,015` lát) chỉ mở **đúng 1 lần cuối** ở Bước 4; mọi tuning chỉ chạy trên `manifests/splits/validation.csv` (`28` ca) hoặc **5-fold CV** trên `162` ca (`train + validation`).
- **Quy ước ngang hàng (`CV vs Val`):** không so thẳng điểm `5-fold CV (162 ca)` với mốc `28` ca Val; mọi dữ liệu mở rộng chỉ được đưa vào phần **Train** của từng fold.
- **Tránh trùng `data_raw/MBH_Train_2025_voxel-label`:** bộ này trùng ID với BHSD (dính cả Val và Test, chỉ khác `ID_1879071b` và thêm 2 ca mới `ID_ed6be50a`, `ID_f551e132`) -> **không gộp toàn bộ vào Train**; chỉ lấy nhãn phụ nhiều bác sĩ (`label_annot_1..4`) cho đúng các ca nằm trong Train.
- **Lọc trùng nguồn ngoài:** mọi dữ liệu thêm (`MBH_Val_2025_voxel-label`, `MBH_Train_2025_case-label`, `HemSeg-200`, `RSNA`) bắt buộc lọc trùng `patient_group_id` (`overlap = 0`) với **cả `train.csv`, `validation.csv`, `test.csv`** trước khi dùng.
- **Tập lành & Ngoại kiểm:** trích cố định `50 - 100` ca lành (`NB`) không trùng bệnh nhân để đo `Specificity`; giữ `PhysioNet CT-ICH v1.3.1` (tuân thủ Restricted DUA) và `Seg-CQ500` cho Ngoại kiểm Bước 4.
- **Phân tầng Ablation công bằng:**
  - **Tầng 1 (Kiến trúc thuần):** mọi ứng viên chạy trên **cùng 1 tập Train cố định** (`134 BHSD + 48 MBH_Val + ~250 NB`).
  - **Tầng 2 (Mở rộng SSL/RSNA):** sau khi chốt khung Tầng 1 mới bật `Pixel-Oracle` / `CPS` / pretrain `RSNA`.

**Checklist Mục 1:**
- [x] Khóa `manifests/splits/test.csv`; kiểm tra BHSD `134/28/30` có `overlap = 0`.
- [x] Đánh dấu trùng `data_raw/MBH_Train_2025_voxel-label` (`190/192`) và `ID_3be7cc35` trong `MBH_case-label`.
- [x] Lọc trùng full `MBH_Train_2025_case-label` trên `train/val/test.csv + clean2 + MBH_Val48` (`overlap = 0`); khóa `80 NB Val` + `250 NB Train` ([mbh_case_dedup_audit.json](../manifests/splits/mbh_case_dedup_audit.json)).
- [x] Hợp nhất 3 bác sĩ (`annot_1,3,5`, hòa về `annot_3`) cho `+48 MBH_Val_2025` + `2 clean2` -> `100% LAS`, nhãn `0..5` ([tier1_qc_summary.json](../manifests/splits/tier1_qc_summary.json)).

---

## 2. Bộ Chỉ số Bắt buộc (1 Script Duy nhất)

Mọi thí nghiệm ở Bước 3-4 phải xuất đủ **4 nhóm chỉ số** sau (công thức chuẩn có trích dẫn nằm trong [REFERENCE_GLOSSARY_AND_FORMULAS.md](REFERENCE_GLOSSARY_AND_FORMULAS.md)):

| Nhóm | Chỉ số Bắt buộc | Quy tắc Tính & Ý nghĩa Thực tế |
| :--- | :--- | :--- |
| **A. Phân đoạn `Whole-ICH`** (`0/1`) | `Case-wise Mean Dice`, `Median Dice (IQR)`, `NSD`, `Median HD95`, `Volume MAE`, `RVD`, `Pearson r`, đếm ca `Dice=0` | `NSD` dùng chính `tau = 2.0 mm` (báo phụ `3/5 mm`, không bị `inf` khi mask rỗng). `RVD` tính không dấu `\|V_pred-V_gt\|/V_gt` báo `Median (IQR)` + `Signed RVD` (bỏ `V_gt=0`). Phân tầng `<5 mL`, `5-25 mL`, `>25 mL`. |
| **B. Phân đoạn `5 Subtypes`** (`EDH..SDH`) | **`Case-wise Mean Present Dice`** AND **`Global 3D Dice`** | Bắt buộc báo cả 2 (tránh nhầm công thức); tách riêng `EDH` và `SAH`. |
| **C. Phân loại `Any_ICH + 5 thể`** | `Weighted Log-loss`, `Slice/Case AUROC`, `Slice/Case AUPRC`, `Sens/Spec/F1`, `Normal-Scan FP (mL)` | `AUPRC` bắt buộc cho lớp hiếm `EDH` (trả `null` nếu đơn lớp). `Specificity` và `FP (mL)` đo trên tập lành `50-100 NB`. Khóa ngưỡng trên Val/CV. |
| **D. Nhất quán `Cls <-> Seg` & Hệ thống** | `% xung đột` (6 trạng thái), `validate_output.py`, latency, VRAM | Qua [consistency_check.py](../tools/src/consistency_check.py) và `findings.schema.json` v1.0: gắn cảnh báo vào `warnings[]` (`CLS_SEG_CONSISTENCY`, có `message`), hạ `status="partial"`, **không sửa đè nhãn gốc**. Chạy `<= 60 s/ca`. |

**Checklist Mục 2:**
- [x] Khóa danh sách chỉ số và trạng thái kiểm tra nhất quán vào hợp đồng.
- [x] Cài đặt & pass [consistency_check.py](../tools/src/consistency_check.py) (`8/8` test + `11/11` schema test).
- [x] Viết **1 script đánh giá chung duy nhất** ([evaluate_block3.py](../tools/src/evaluate_block3.py)) xuất đủ 4 nhóm A-D + cổng Go/No-Go (**`31/31` test pass**).

---

## 3. Mốc Baseline Hiện tại (Đã tái lập Đủ ở Bước 3A)

Nguồn số liệu gốc: `val_metrics_summary.json`, `test_metrics_summary.json`, `val_seg_summary.json`, `test_seg_summary.json`, [baseline_conflict_audit.json](../results/baseline_conflict_audit.json) và [step3a_diagnostics.json](../results/step3a_diagnostics.json) (đã tái lập trên RTX 4050 với sai số `Cls <= 0.0003`, `Seg Mean Dice <= 0.00002`, latency `4.36 s/ca`).

| Hạng mục | `Validation (28 ca)` | `Test (30 ca)` | Nút thắt Ghi nhận |
| :--- | :--- | :--- | :--- |
| **Whole-ICH Seg** | Mean `0.5760`, Median `0.5758`, `NSD(2mm) 0.6609`, `RVD 0.3569`, MAE `6.76 mL`, `r=0.9276` | Mean `0.6202`, Median `0.6984`, `NSD(2mm) 0.6943`, `RVD 0.2960`, MAE `6.36 mL`, `r=0.9795` | `2/30` ca Test `<5 mL` trượt về `0.000` (`ID_6a6976ae`, `ID_6caf8d60`); `0/28` Val trượt về `0.000`. |
| **5-Subtype Seg** | Macro Global `0.4593` \| **Present `0.4135`** (`EDH 0.2198/0.3451`, `SDH 0.2721/0.3206`) | Macro Global `0.4870` \| **Present `0.4009`** (`EDH 0.0624/0.0608`, `SDH 0.6594/0.3846`) | Seg tách riêng rải nhiều đảo dương giả (`seg_only` trên `IPH`, `IVH`, `SAH`, `EDH`). |
| **Cls `Any_ICH`** | Slice AUROC `0.9283` / AUPRC `0.8903`; Log-loss `0.2996`; Case Sens `100%` | Slice AUROC `0.9381` / AUPRC `0.9116`; Log-loss `0.3131`; Case Sens `100%` | BHSD `0` ca lành -> `Any_ICH Case AUROC/AUPRC = null`. |
| **Cls `5 Subtypes`** | Case Mean `0.7952` / AUPRC `0.7355` (`EDH 0.8667/0.4111`, `SDH 0.5833/0.5165`) | Case `EDH` **`0.3269`** / **`0.1393`** (`4` ca); `SDH 0.8102` (`Spec 5.6%`) | Điểm âm tính `SDH` trên Val có trung vị `0.7697` -> khóa `th=0.56` gây dương giả hàng loạt. |
| **Xung đột `Cls <-> Seg`** | **`20/28 (71.43%)`** `subtype_mismatch` (`8/28` khớp; `internal/cls_only/seg_only = 0`) | **`22/30 (73.33%)`** `subtype_mismatch` (`8/30` khớp; vượt xa mức cận dưới `7/30` cũ) | Trên Test, lệch nhiều nhất do Cls thừa `SDH` (`11` ca `cls_only`) và Seg thừa `IPH` (`10` ca `seg_only`). |
| **Kiểm chuẩn `NB Val (80 ca)` + `Val28 (108 ca)`** ([step3b1_baseline...json](../results/step3b1_baseline_val_plus_nb80.json)) | `Cls Case Any_ICH`: `AUROC 0.9067 / AUPRC 0.8436`, **`Spec = 12.5%`**. `Seg`: **`Spec = 7.5%`**, **`FP Mean = 1.4606 mL`** (Max `56.97 mL`). | *(Test giữ đóng băng)* | **Trượt cổng `NB Spec >= 90%`**: `76/80 (95.0%)` xung đột trên ca lành (`96/108 = 88.89%`). Hướng A `Mask GT0` giảm xung đột về `0/108`, `Spec@96.4% Sens = 80.0%` (`Seg Spec` vẫn `7.5%` vì chưa train `NB`). |

**Checklist Mục 3:**
- [x] Khóa xong số liệu gốc Val/Test và audit cận dưới `7/30`.
- [x] Chạy tái lập `.pth` cũ ở Bước 3A (`pass`) và đo đầy đủ trên `28 Val + 80 NB Val = 108` ca ở Bước 3B-1 (xác nhận cả 2 nhánh trượt cổng `NB Spec` khi thiếu dữ liệu lành).

---

## 4. Cổng Duyệt Sớm (`Go / No-Go`) & Checklist Tiến độ (`Step 1 -> 5`)

- **Cổng kỹ thuật:** chạy sạch không OOM trên T4/P100 16GB hoặc A100; latency suy luận **<= 60 giây/ca**.
- **Cổng hiệu năng Tầng 1 (`Smoke Test 1 fold / 28 Val`):** cùng dữ liệu Tầng 1, không tụt quá `0.02` dưới `0.5760` ở thử ngắn và đạt `Case Any_ICH Specificity >= 90%` trên `NB Val`.
- **Cổng Tầng 2 (`5-fold CV`):** thắng mốc đối chứng trên đúng 5 fold, giảm xung đột so với cặp tách rời, không làm tụt `Any_ICH Sens` hoặc `Volume MAE`.

| Bước | Nội dung & Tiêu chí Đạt | Trạng thái | Checklist |
| :--- | :--- | :---: | :--- |
| **Bước 1** | Xong guardrail `consistency_check.py` (6 trạng thái) + audit `7/30` & `AUPRC` | **`DONE`** | [x] `8/8` unit + `11/11` schema test pass |
| **Bước 2** | Xong 9 paper reviews, kiểm trùng BHSD/MBH, `U1`-`U4`, tài liệu gọn `3` file + skill | **`DONE`** | [x] `0` link hỏng (`docs/*.md` + `paper_reviews`), `0` em-dash, `skill` GREEN |
| **Bước 3A** | `0 GPU`: chạy lại `.pth` cũ đo full `28 Val + 30 Test`; test `CC Voting` + `Hướng A probe` trên Val | **`DONE`** | [x] Xung đột thật `20/28` Val & `22/30` Test; `Seg -> Cls` thắng `Part 1` (`+0.12` Case AUROC) |
| **Bước 3B-1** | `0 GPU` cloud: lọc trùng `MBH_case-label`, tải `+48 MBH_Val` (`LAS`), khóa `80 NB Val`, viết `evaluate_block3.py`, đo baseline trên `108` ca | **`DONE`** | [x] `overlap=0`, `100% LAS`, `31/31` test pass, lộ nút thắt `NB Spec 12.5% / 7.5%` |
| **Bước 3B-2** | GPU Smoke Test 1 fold Tầng 1 (`U1, U2, U4` trên `434` ca `tier1_train_manifest.csv`) | **`PENDING`** | [ ] Vượt cổng `<=60s/ca`, `Dice >=0.5560` & `NB Val Spec >=90%` |
| **Bước 3C** | `5-fold CV` Tầng 1 cho Top 2 + Tầng 2 (`Pixel-Oracle`/`CPS` & `RSNA` cho `U3` nếu cần) | **`PENDING`** | [ ] Chọn 1 quy trình vô địch + 1 đối chứng mạnh nhất |
| **Bước 4** | Mở `30` ca `test.csv` **1 lần duy nhất** + Ngoại kiểm (`Seg-CQ500` / `PhysioNet`) | **`PENDING`** | [ ] Báo đủ 4 nhóm chỉ số + `validate_output.py` pass |
| **Bước 5** | Cập nhật `Report.md`, `Report_Block3_Full.docx`, đồng bộ `Guide.md`, nối `consistency_check.py` vào code xuất thật | **`PENDING`** | [ ] Đồng bộ hoàn chỉnh cho Block 4 & 5 |

---

## 5. Tóm tắt Nhật ký Tự kiểm toán bằng Sub-model

| STT | Sai sót được Phát hiện | Khắc phục Đã kiểm chứng |
| :-: | :--- | :--- |
| **1** | Nhầm `<25 vox` với `<5 mL`, `0.025 mL`, tỷ lệ `~133x` & chế lỗi README CLAIM | Sửa đúng `192` ca BHSD: `25 vox = 0.0306 mL` (`0.03125 mL` lý thuyết) vs `5 mL = 4,085 vox` (`163.4x / 160x`); bỏ nhận định sai về README CLAIM. |
| **2** | Proxy `dice > 0.0` sai toán học & sót `3/3` file NIfTI `sample_test_masks/` | Đọc 3 NIfTI trong ZIP -> bắt **`ID_b1d5d5e8` có `124` voxel `SDH`** dù `dice_SDH=0`; nâng chứng minh từ `4/30` lên **`5/30` + `2/30` = `7/30`**. |
| **3** | `Any_ICH AUPRC = 1.0` khi đơn lớp & test smoke gắn file ngoài | Trả `None` khi `n_neg = 0`; thêm `"uncertain_presence"`, `message` trong `warnings[]`, inline regression fixture (`8/8` pass). |
| **4** | Cắt xén `MedSAM-3` (`0.14-0.30` vs `0.14-0.61` cho `SAM 3 T`), đếm `15` vs `14` tập | Sửa đúng `14` tập, `0.14 - 0.61` cho `SAM 3 T`, ghi nhận `MBH-Seg 2025` & sửa phân loại `papers/README.md`. |
| **5** | Thiếu Tier 1/2, `NB Val`, `NSD tau`, `RVD`, bẫy `GeM(p=3)`, công thức `[Code]` & phình `docs/` | Khóa đủ cổng kiểm định, cấm công thức không trích dẫn trong skill + rule `.agents/rules/research-and-docs.md`, gộp `docs/` còn `3` file lõi. |
