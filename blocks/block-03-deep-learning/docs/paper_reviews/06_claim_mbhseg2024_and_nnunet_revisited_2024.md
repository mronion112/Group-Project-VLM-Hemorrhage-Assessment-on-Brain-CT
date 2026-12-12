# Thẩm định Bài báo #06: `CLAIM` (Quán quân MBH-Seg 2024) & `nnU-Net Revisited` (Isensee et al., *MICCAI* 2024)

## 1. Hồ sơ nguồn & Cổng kiểm chứng
1. **Công trình A (`CLAIM`, Hạng 1 MICCAI MBH-Seg 2024):**
   - **Tác giả / Nhóm:** Orhun Utku Aydin và nhóm Charité Lab for AI in Medicine (CLAIM), Berlin.
   - **Mã nguồn chính thức:** [github.com/claim-berlin/MBH-SEG-2024-winning-solution](https://github.com/claim-berlin/MBH-SEG-2024-winning-solution) (`LICENSE-CC-BY-NC-4.0.md`, đã clone và kiểm tra trực tiếp `README.md`, `submission.py`, `nnUNetTrainerDA5.py`).
   - **Trạng thái kiểm chứng:** **`[CODE VERIFIED - NO PAPER PDF PUBLISHED IN REPO]`** (toàn bộ quy trình, kiến trúc và hậu xử lý xác minh 100% từ code `submission.py`; bảng điểm ẩn đầy đủ nằm trên Google Sheet leaderboard của ban tổ chức MBH-Seg nên không tự trích con số chưa mở trực tiếp).
2. **Công trình B (`nnU-Net Revisited`, MICCAI 2024):**
   - **Tên bài:** *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation*
   - **Tác giả:** Fabian Isensee, Tassilo Wald, Constantin Ulrich, Michael Baumgartner, Saikat Roy, Klaus Maier-Hein, Paul Jäger (DKFZ Heidelberg).
   - **Tài liệu PDF cục bộ:** [nnUNet_Revisited_Isensee_MICCAI2024_arXiv2404.09556.pdf](../papers/nnUNet_Revisited_Isensee_MICCAI2024_arXiv2404.09556.pdf) (`14` trang, `arXiv:2404.09556v2`).
   - **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED]`**
3. **Cập nhật nối tiếp (`MICCAI MBH-Seg 2025` - tổ chức ngày 27/09/2025):**
   - **Bối cảnh:** Kỳ thi thứ 2 bổ sung đường đua đa bác sĩ (`multi-rater`) và học bán giám sát nhãn cấp ca (`MBH_Train_2025_case-label`). Danh sách các đội thuyết trình vòng chung kết (`Winner Finalists`) tiếp tục ghi nhận sự thống trị của nhánh `nnU-Net v2`: **DKFZ** (Constantin Ulrich, Tassilo Wald, Fabian Isensee, Klaus H. Maier-Hein), **CLAIM** (Charité Berlin), cùng Vall d'Hebron, TU Eindhoven (`MRNN`), Asan Medical Center (`AMC-Lab`), UCL (`Dolphins`), ĐH Alberta.
   - **Trạng thái kiểm chứng:** **`[EVENT METADATA VERIFIED - FULL 2025 CODE/PROCEEDINGS NOT YET ARCHIVED ON GITHUB]`** (khẳng định `nnU-Net v2` vẫn giữ vị thế nền tảng số 1 bước sang 2025).

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **Kiến trúc `CLAIM` (`submission.py`, dòng 179-329) - Cascade 2 giai đoạn + Hậu xử lý hình học:**
  1. **Giai đoạn 1 (`presegmentation`, sinh kênh prior giải phẫu `_0001.nii.gz`):**
     - Chạy 2 model nội bộ `CHARITE` (`nnUNet 2D` + `nnUNet 3D_fullres`, ensembled) dự đoán 6 cấu trúc não/máu, lọc giữ các lớp chảy máu `{1:SAH, 2:IVH, 4:ICH, 5:aneurysm, 6:SDH}` và loại bỏ lớp `3 (ventricle)` thành mask nhị phân.
     - Chạy thêm `TotalSegmentator -ta cerebral_bleed`, rồi lấy hợp `np.maximum(total_seg, charite_bin)` tạo thành **kênh đầu vào thứ 2** gắn cạnh ảnh CT gốc (`_0000.nii.gz`).
  2. **Giai đoạn 2 (`run_inference`, phân đoạn đa lớp 0..5):**
     - Dùng **`nnUNetTrainerDA5__nnUNetResEncUNetLPlans__3d_fullres`** (**`nnU-Net v2 ResEncL`**, **5-fold ensemble**, chọn `checkpoint_best.pth`, `tile_step_size=0.5`, Gaussian weighting + mirroring TTA).
     - `nnUNetTrainerDA5.py` bổ sung chuỗi tăng cường dữ liệu mạnh (`DA5`): xoay toàn phần hoặc theo trục, scale `(0.7, 1.43)`, `MedianFilter` / `GaussianBlur`, `SimulateLowResolution` `(0.25, 1)`, `BlankRectangle` (cutout), `BrightnessGradientAdditive`, `LocalGamma`, `Sharpening`.
  3. **Hậu xử lý sửa xung đột `EDH / SDH` (`preprocess_SHD_EDH_in_nifti`, dòng 268-329):**
     - Kiểm tra nếu dự đoán chứa cả lớp `1 (EDH)` và lớp `5 (SDH)`: tạo mask hợp `(seg == 1) | (seg == 5)` -> tách các thành phần liên thông 3D (`scipy.ndimage.label`, liên thông 6 hướng mặc định).
     - Với **mỗi khối liên thông 3D chứa lẫn cả `EDH` và `SDH`**, đếm số voxel từng lớp và **gán toàn bộ khối về lớp chiếm đa số (`majority_class`)** (xóa bỏ tình trạng nửa ổ máu bị tô vàng `EDH`, nửa kia tô tím `SDH` trên cùng 1 tụ máu).
     - Sau đó xóa các dự đoán cực nhỏ ở **mức tổng số voxel toàn ca `< 25`** cho riêng 3 lớp `1 (EDH)`, `4 (SAH)` và `5 (SDH)`.
- **Mối quan hệ `Cls <-> Seg`:**
  - Đây là quy trình **thuần Segmentation 5 thể** (không có mạng Classification độc lập). Nếu áp Hướng A (suy nhãn phân loại trực tiếp từ mask đa lớp `nnU-Net v2` sau hậu xử lý) thì hết xung đột; còn nếu vẫn giữ Phần 1 Classification riêng thì phải ghép thêm bước kiểm tra chéo.

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **`CLAIM`:** phát triển cho giải **MICCAI MBH-Seg 2024** (bộ tiền thân từ BHSD 192 ca 5 thể `0..5` trên không gian CT 3D nguyên bản NIfTI). Chia **5-fold CV**, giữ loss mặc định `nnU-Net v2` (`Dice + CrossEntropy`) và bộ kế hoạch `ResEncL` (`VRAM ~22.7 GB` trên A100 theo `nnU-Net Revisited`).
- **`nnU-Net Revisited`:**
  - Chạy **5-fold CV chuẩn hóa** với cùng phân chia và ngân sách phần cứng tối đa **1 GPU A100 40GB** trên **6 bộ dữ liệu** (`BTCV n=30`, `ACDC n=200`, `LiTS n=131`, `BraTS21 n=1251`, `KiTS23 n=489`, `AMOS22 n=360`).
  - Cấu hình `nnU-Net ResEnc` mới chia theo 3 mức VRAM (`M ~9.1 GB`, `L ~22.7 GB`, `XL ~36.6 GB`).
  - Thước đo đánh giá chuẩn: **`DSC` (%)** và **`NSD` (%) ở ngưỡng dung sai 2 mm** (dùng `google-deepmind/surface-distance`).

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **Từ `nnU-Net Revisited` (Table 1 DSC % & Table 4 NSD % trên 6 bộ dữ liệu, nhấn mạnh 3 bộ có tỷ lệ Inter/Intra SD cao nhất là `KiTS=435%`, `AMOS=474%`, `ACDC=357%`):**
  - `nnU-Net (org.)` (`7.7 GB, 9h`): `KiTS 86.04`, `AMOS 88.64`, `LiTS 80.09`, `ACDC 91.54`.
  - **`nnU-Net ResEnc M` (`9.1 GB, 12h`, vừa khít GPU 16GB Kaggle/Colab):** `KiTS 86.79`, `AMOS 88.77`, `LiTS 80.75`, `ACDC 91.99`.
  - **`nnU-Net ResEnc L` (`22.7 GB, 35h`):** `KiTS 88.17` (`NSD 85.93`), `AMOS 89.41` (`NSD 92.35`), `LiTS 81.60` (`NSD 80.39`).
  - `nnU-Net ResEnc XL` (`36.6 GB, 66h`): `KiTS 88.67`, `AMOS 89.68`.
  - `MedNeXt L k3` (`17.3 GB, 68h`) / `k5` (`18.0 GB, 233h`): nhỉnh nhẹ `nnU-Net ResEnc L` (`89.62/89.73` trên AMOS, `82.14/82.34` trên LiTS), nhưng **Table 5 (trang 13)** chứng minh phần lớn mức tăng đó đến từ việc MedNeXt chọn spacing đẳng hướng `1x1x1` chứ không hẳn do kiến trúc (khi đặt `ResEnc L` cùng spacing `1x1x1`, `ACDC` nhảy từ `91.69 -> 92.64`, ngang `92.65` của MedNeXt!).
  - **Các Transformer 3D thua rõ CNN:** `SwinUNETR` (`KiTS 81.27`, `LiTS 76.50`, `AMOS 83.81`), `SwinUNETRV2` (`84.14 / 77.85 / 86.24`), `nnFormer` (`75.85 / 77.40 / 81.55`), `CoTr` (`84.59 / 79.10 / 88.02`).
  - **`U-Mamba`:** khi chạy kiểm chứng `No-Mamba Base` (tắt hoàn toàn lớp Mamba), **`No-Mamba Base` (`85.98 / 89.04 / 80.57`) ngang bằng hoặc thắng `U-Mamba Bot` (`86.22 / 89.13 / 80.40`) và `U-Mamba Enc` (`86.34 / 88.38 / 80.27`)**! Thành tích thực chất đến từ xương sống Residual U-Net của nnU-Net chứ không phải Mamba.
  - **So sánh framework `nnU-Net` vs `MONAI Auto3DSeg` (Table 1 & Table 2, trang 12):**
    - `Auto3DSeg SegResNet` mặc định (`20.0 GB, 22h`): `KiTS 81.11` (thua `nnU-Net ResEnc L` tới `-7.06%`), `AMOS 87.27`, `LiTS 79.28`.
    - Chỉ khi đẩy `A3DS SegResNet` lên `8 GPU x 40 GB = 320 GB VRAM`, `900 epochs`, `247 GPU hours` mới đạt `87.77%` trên KiTS Fold 0, vẫn thua `nnU-Net ResEnc M` (`11.4h, 8.8 GB`: `87.91%`) và `ResEnc L` (`35.3h, 24.2 GB`: `88.60%`)!

---

## 5. Ưu điểm đã được chứng minh
1. **`nnU-Net v2 (ResEnc M / L)` là baseline mạnh và đáng tin cậy nhất hiện nay cho CT 3D**, vượt xa SwinUNETR, nnFormer, U-Mamba và Auto3DSeg out-of-the-box với chi phí VRAM/giờ chạy thấp hơn hẳn.
2. **Hậu xử lý Connected-Component majority voting cho xung đột `EDH/SDH` của `CLAIM`** cực kỳ gọn nhẹ (30 dòng SciPy, 0 GPU), đánh đúng vào lỗi phổ biến của BHSD (tụ máu cùng vị trí nhưng bị tô nửa vàng `EDH`, nửa tím `SDH`).
3. **`DA5 Trainer`** cung cấp bộ augmentation mạnh mẽ đã qua kiểm chứng thực tế trên CT sọ não.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. **Phần Giai đoạn 1 (`presegmentation`) của `CLAIM` rất nặng để suy luận thực tế:** phải chạy 2 model prelabeling Charité + `TotalSegmentator` + 5-fold `ResEncL` (tốn vài phút/ca và phụ thuộc checkpoint ngoài cấp phép `CC-BY-NC-4.0`). Ở Block 3 nên thử trước **`nnU-Net v2` 1 giai đoạn (tự nhận ảnh CT gốc hoặc 3 cửa sổ HU)** rồi mới cân nhắc bổ sung kênh prior nếu cần.
2. **`nnU-Net ResEnc L` cần ~22.7 GB VRAM**, vượt ngưỡng 16 GB của GPU Kaggle T4/P100 miễn phí (trên Kaggle cần dùng **`ResEnc M` (~9.1 GB VRAM)** hoặc `nnU-Net (org.)` (~7.7 GB VRAM), còn `ResEnc L` chạy trên Colab A100 / Modal A100).
3. `CLAIM` chưa giải quyết bài toán **phân loại 6 nhãn mức lát/ca** độc lập nếu Block 4/5 yêu cầu AUROC tương đương Phần 1.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
1. **Cách viết trong `README.md` vs chi tiết cài đặt trong `submission.py` của `CLAIM`:**
   - `README.md` viết: *"If a segmentation contains fewer than 25 voxels of Subarachnoid (SAH), Epidural, or Subdural hemorrhage, they are excluded"* (tức chính README đã mô tả quy tắc lọc ở mức toàn lớp trên volume).
   - Trong code thực tế `submission.py` (dòng 307-323), phép kiểm tra đúng là `np.sum(segmentation == class_c) < 25` trên **toàn bộ thể tích volume** cho riêng 3 lớp `EDH, SAH, SDH`, chứ không lọc theo từng thành phần liên thông (connected component).
   - **Quy đổi đơn vị vật lý chuẩn (sửa nhầm lẫn giữa `<25 voxel` và `<5 mL`):** với spacing chuẩn `0.5 x 0.5 x 5.0 mm`, `1 voxel = 1.25 mm^3` nên **`25 voxels = 31.25 mm^3 = 0.03125 mL`** (không phải `0.025 mL`), còn `5 mL = 4,000 voxels` (gấp **`160 lần`**). Đo trực tiếp trên toàn bộ `192` ca BHSD (`manifests/inventory/bhsd_per_volume_qc.csv`): `1 voxel` có trung vị **`1.2239 mm^3`**, tức **`25 voxels` có trung vị chỉ `0.0306 mL`** (biên độ `0.0030 - 0.0586 mL`), trong khi ngưỡng **`5 mL` tương đương trung vị `4,085 voxels`** (gấp **`163.4 lần`**!). Ổ máu thật nhỏ nhất trong 192 ca BHSD là `62 voxels` (`0.0526 mL`, `IVH`), và ca Test `0.0525 mL` (`ID_6caf8d60`) có **`88 voxels` thuộc lớp `IPH`** (lớp mà CLAIM không áp quy tắc `<25`). Tuy vậy, quy tắc `<25 voxels` toàn lớp vẫn rủi ro xóa sạch ca có ổ siêu nhỏ `< 0.03 mL` (khi recall một phần trên `SAH` mảnh hoặc khi độ dày lát mỏng hơn `5 mm`), nên không copy mù ngưỡng voxel thô.
2. **`nnU-Net Revisited` kiểm chứng cực kỳ chặt chẽ:** phát hiện trực tiếp hai ngộ nhận lớn của giới nghiên cứu (lợi ích ảo của `U-Mamba` khi thiếu baseline `No-Mamba`, và lợi thế ảo của `MedNeXt` do spacing + VRAM). Lưu ý nhỏ là `Auto3DSeg SwinUNETR` là mô hình duy nhất dùng pretrained weight mặc định (được tác giả ghi chú minh bạch ở trang 5).

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay]`:**
  - Chọn **`nnU-Net v2` (`3d_fullres`, `ResEnc M` cho 16GB hoặc `ResEnc L` cho A100, kèm `2D` hoặc `DA5` nếu phù hợp)** làm **Ứng viên số 1** trong thực nghiệm Bước 3.
  - Bỏ qua `UNETR`, `SwinUNETR`, `nnFormer`, `U-Mamba` trong thử nghiệm chính (đúng khuyến nghị dựa trên bảng đối chuẩn 6 dataset của Isensee et al.).
- **`[Thử nghiệm trên 28 ca Val / 5-fold CV]`:**
  - Chạy hàm **CC Majority Voting `EDH/SDH`** trên mask hiện có của `SegResNetDS` và trên `nnU-Net v2`; tách riêng kiểm chứng ngưỡng lọc `< 25 voxels` (`~0.031 mL`) toàn lớp vs các ngưỡng nhỏ theo từng component / thể tích vật lý `mm^3` (`min_cc = 0, 5, 10, 20`) trên 28 ca Val để vừa khử đốm nhiễu siêu nhỏ trên ca lành vừa không xóa nhầm ổ `< 0.03 - 0.5 mL`.
  - Thử suy nhãn Classification trực tiếp từ xác suất softmax của `nnU-Net v2` (Hướng A) để kiểm tra xem 1 model `nnU-Net v2` duy nhất có đủ thay thế cặp model tách rời hay không.
- **`[Loại bỏ]`:**
  - Không bê nguyên toàn bộ pipeline `TotalSegmentator + Charité prelabeling` vào bước thử nghiệm đầu vì quá chậm và nặng, chỉ xét nếu `nnU-Net v2` thuần không giải quyết được `EDH`.
