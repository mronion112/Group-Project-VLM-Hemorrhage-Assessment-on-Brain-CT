# Thẩm định Bài báo #01: `SMART-Net` (Kyung et al., *Medical Image Analysis*, 2022)

## 1. Hồ sơ nguồn & Cổng kiểm chứng
- **Tên bài:** *Improved performance and robustness of multi-task representation learning with consistency loss between pretexts for intracranial hemorrhage identification in head CT*
- **Tác giả:** Sunggu Kyung, Keewon Shin, Hyunsu Jeong, Ki Duk Kim, Jooyoung Park, Kyungjin Cho, Jeong Hyun Lee, Gil-Sun Hong, Namkug Kim (Asan Medical Center / MI2RL Lab).
- **Công bố:** *Medical Image Analysis*, Vol. 81, 102489 (2022). DOI: `10.1016/j.media.2022.102489`, PMID: `35939912`.
- **Mã nguồn chính thức:** [github.com/babbu3682/SMART-Net](https://github.com/babbu3682/SMART-Net) (MIT License, đã clone và kiểm tra trực tiếp từng file mã nguồn).
- **Trạng thái kiểm chứng:** **`[CODE + ABSTRACT VERIFIED - PAPER PAYWALLED]`**
  - Toàn văn PDF trên ScienceDirect nằm sau tường trả phí (`OpenAccess: N`, không có PMCID trên Europe PMC). Không vượt tường trả phí; toàn bộ phân tích kiến trúc, hàm loss, tham số và lỗi cài đặt dưới đây được xác thực trực tiếp từ mã nguồn PyTorch chính thức của tác giả (`arch/our_network.py`, `losses.py`, `engine.py`, `dataset.py`, `train.py`, `metrics.py`) và tóm tắt chính thức trên Europe PMC. Mọi con số chi tiết trong các bảng của bài báo PDF gốc đều chưa thể kiểm chứng trực tiếp và được ghi là chưa xác minh.

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **Giai đoạn 1 (`SMART_Net_2D` trong `arch/our_network.py`, dòng 269-393): Multi-task Encoder chung cho 3 tác vụ 2D**
  - **Đầu vào:** Ảnh CT 2D **1 kênh duy nhất** (`in_channels=1`, trong `dataset.py` dòng 62-66 dùng cửa sổ đơn `center=40, width=80`, rồi qua `CLAHE`, `minmax_normalize` và `Resize` về `256x256` hoặc `512x512`).
  - **Encoder dùng chung:** hỗ trợ `ResNet-50`, `EfficientNet-B7`, `MaxViT-Small`, `MaxViT-XLarge`.
  - **3 nhánh giải mã đồng thời:**
    1. **Classification branch:** `AdaptiveAvgPool2d(1) -> Linear -> ReLU/Tanh -> Dropout(0.3) -> Linear(..., out_features=1)` (dự đoán nhị phân `Any_ICH`).
    2. **Segmentation branch:** Decoder kiểu U-Net 5 tầng kèm chú ý kênh/không gian `scse` (`SEG_DecoderBlock`) và skip connection từ encoder, đầu ra `Conv2d(16, 1, 3x3)` (nhị phân).
    3. **Reconstruction branch:** Decoder 5 tầng dùng `PixelShuffle` (`UpsampleBlock`), tái tạo lại ảnh CT gốc (`L1 loss`) để ép encoder giữ cấu trúc giải phẫu.
  - **Cơ chế Consistency Loss (`losses.py` dòng 49-74 & `arch/our_network.py` dòng 225-248, 331-334):**
    - Tác giả gộp không gian đầu ra của nhánh Segmentation bằng `GeneralizedMeanPooling` (GeM, `p=3`) hoặc `MaxAvgPooling` (16x16 maxpool rồi 16x16 avgpool) thành `pooled_seg` có kích thước `(B, 1)`.
    - Tổng hàm mất mát (`MTL_Loss`): $L = \text{BCE}(p_{\text{cls}}, y) + \text{DiceLoss}(p_{\text{seg}}, m) + \text{L1}(\hat{x}_{\text{rec}}, x) + \text{MSE}(p_{\text{cls}}, \text{pooled\_seg})$.
- **Giai đoạn 2 (`SMART_Net_3D_CLS` & `SMART_Net_3D_SEG`, dòng 400-655):**
  - Sau khi học xong Giai đoạn 1, mã nguồn trích encoder (và tùy chọn decoder Segmentation) sang **2 mô hình 3D tách rời**:
    - `SMART_Net_3D_CLS`: chạy `SliceInferer` lấy đặc trưng từng lát -> ghép `3-layer Bi-LSTM` (hoặc `12-layer BERT`) -> dự đoán phân loại cấp ca.
    - `SMART_Net_3D_SEG`: trích đặc trưng giải mã 2D từng lát -> chồng thành tensor 3D `(B, 16, D, H, W)` -> qua `3D CNN` (`Conv3d 3x3` 2 tầng) hoặc `3D ViT` -> ra mask 3D nhị phân.
- **Kết luận về xử lý xung đột `Cls <-> Seg`:**
  - Ở Giai đoạn 1 (`2D`), mô hình giải quyết xung đột theo hướng **Multi-task 1 Encoder + Consistency Loss**.
  - Nhưng ở Giai đoạn 2 (`3D`), mã nguồn lại **tách thành 2 model riêng (`SMART_Net_3D_CLS` và `SMART_Net_3D_SEG`)** nên không còn ràng buộc nhất quán ở cấp độ volume 3D cuối cùng.

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **Dữ liệu (`dataset.py` dòng 564-574 & EPMC Abstract):** Dữ liệu huấn luyện nội bộ Hàn Quốc (Asan Medical Center & Coreline) **không được công khai** do quy định bảo mật y tế (trong README chỉ kèm vài file mẫu PhysioNet để minh họa định dạng). Bài báo thử nghiệm trên 4 tập test (1 nội bộ, 2 ngoại kiểm tỷ lệ tự nhiên, 1 tập công khai nhỏ).
- **Thông số huấn luyện trong code (`train.py`, `optimizers.py`, `schedulers.py`, `default_config.yaml`):**
  - `epochs`: `1000` (upstream 2D), `optimizer`: `AdamW` (`lr=5e-4`, `weight_decay=5e-4`), `scheduler`: `poly_lr` với `warmup_epochs=10`, `min_lr=1e-6`.
  - `batch_size`: `72` (trên 4 GPU DDP qua `accelerate`).
  - Augmentation (`dataset.py` dòng 436-457): `RandomRotate90`, `HorizontalFlip`, `VerticalFlip`, `ShiftScaleRotate`, blur/noise nhẹ, `ColorJitter` (trên ảnh CT sau windowing + CLAHE), `Normalize(0.5, 0.5)`.
  - Transfer learning (`engine.py` dòng 67-116): có cơ chế đóng băng encoder (`epoch <= 100`) rồi mở băng từng tầng từ sâu ra nông (`gradual_unfreezing`).

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **Các con số cụ thể từng bảng trong bài báo *MedIA* 2022:** **`[CHƯA XÁC MINH ĐƯỢC - PAYWALLED]`** (không được phép trích lại số không có trong tài liệu trực tiếp kiểm chứng).
- **Kiểm toán công thức metric ngay trong mã nguồn `metrics.py` & `engine.py`:**
  - **Classification:** dùng `ROC-AUC`, `F1`, `Accuracy`, `Sensitivity`, `Specificity` tại ngưỡng `0.5` (`round()`). Tất cả các hàm trong `engine.py` đều là **nhị phân 1 nhãn (`Any_ICH`)**, không có cấu trúc 5 thể (`EDH..SDH`).
  - **Segmentation (`metrics.py` dòng 20-29 & `engine.py` dòng 215-221, 319-327):**
    - `binary_dice_score` tính theo `dim=(0, 2)` trên **chỉ các lát có ground-truth khác rỗng** (`indices_non_zero`, bỏ qua toàn bộ lát lành bằng cờ `-1.0`), tức là **Batch-global 2D positive-slice Dice**, không phải Case-wise 3D Dice toàn volume!
    - Các lát không có máu được đánh giá riêng bằng `fp_rate_score` theo công thức `1 - log(1 + FP) / log(1 + FP + TN)`.

---

## 5. Ưu điểm đã được chứng minh (từ mã nguồn và thiết kế)
1. **Ý tưởng kiến trúc đúng trọng tâm xung đột:** dùng chung 1 encoder cho cả Classification, Segmentation và Reconstruction (`L1`) ở pha học biểu diễn, kèm một nhánh pooling không gian từ mask (`GeM` hoặc `MaxAvgPool`) để kéo xác suất phân loại và bản đồ phân đoạn về gần nhau.
2. **Thiết kế truyền ngữ cảnh 2D -> 3D rõ ràng:** phần `SMART_Net_3D_SEG` (`engine.py`/`our_network.py`) ghép đặc trưng decoder 2D `(B, 16, D, H, W)` qua khối `3D CNN` (`Conv3d`) nhẹ, là cầu nối hợp lý cho CT lát dày dị hướng `5 mm`.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. **Chỉ làm bài toán nhị phân (`Any_ICH`), chưa hỗ trợ 5 thể đa nhãn:** toàn bộ head trong `SMART_Net_2D` (`out_features=1`, `out_channels=1`) dùng `BCE` nhị phân, trong khi Block 3 đòi hỏi phân loại đa nhãn `6` đầu ra (`Sigmoid`) và phân đoạn `6` lớp (`0..5`).
2. **Đầu vào 1 kênh (`Brain window` + `CLAHE`) quá hẹp:** bỏ mất 2 cửa sổ `Subdural` và `Bone` vốn rất quan trọng để tách `EDH/SDH` sát xương sọ trên BHSD.
3. **Nặng tài nguyên nếu bê nguyên cấu hình gốc:** `epochs=1000`, `batch_size=72`, backbone `MaxViT-XLarge` (tốn nhiều GPU VRAM, cần `4 GPU` DDP).

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
Kiểm tra trực tiếp mã nguồn phát hiện **4 lỗi kỹ thuật nghiêm trọng** trong repo chính thức:
1. **Lỗi toán học chí mạng ở Consistency Loss (`arch/our_network.py` dòng 386-390 vs `engine.py` dòng 141-144 vs `losses.py` dòng 69-70):**
   - Trong `SMART_Net_2D.forward()`, `seg = self.seg_head(seg)` là **raw logits** (chưa qua `sigmoid`), và `self.pool_for_consist(seg)` chạy **trên raw logits**.
   - Trong `engine.py`, `pred_cls = pred_cls.sigmoid()` (đưa về `[0, 1]`) trước khi truyền vào `criterion`, còn `pooled_seg` **không hề được đưa qua `sigmoid`**!
   - Sau đó `MTL_Loss` tính `F.mse_loss(pred_cls, pooled_seg)`: **ép xác suất sau `sigmoid` `[0, 1]` phải khớp với raw logit `(-inf, +inf)`**, đồng thời `GeneralizedMeanPooling` thực hiện `x.clamp(min=1e-6)` cắt cụt mọi logit âm trước khi lấy lũy thừa `p`! Nếu áp dụng vào Block 3 mà không sửa lỗi này, mạng sẽ tối ưu sai hoàn toàn.
2. **Lỗi runtime trong `train.py` (dòng 120-138):** biến `accelerator` chỉ được khởi tạo trong nhánh `elif args.multi_gpu == 'DDP'`, nhưng dòng 138 và 150-157 lại gọi `accelerator.is_main_process` và `accelerator.wait_for_everyone()` vô điều kiện -> chạy chế độ `Single` hoặc `DataParallel` sẽ văng `UnboundLocalError`.
3. **Code chưa hoàn chỉnh & rò rỉ đường dẫn:** dòng đầu `README.md` tự ghi `"This is not complete....!"`; trong `engine.py` dòng 582 hàm `test_smartnet_3d_2dtransfer_SEG` còn dùng biến `depth` chưa khai báo; trong `dataset.py` dòng 569 trộn đường dẫn `Train_nii` + `Test_nii/Coreline_1350` + `Test_nii/Asan_internal` vào tập `train` (cảnh báo khi dùng lại script loader).
4. **Khoảng trống đối chiếu số liệu:** vì toàn văn *MedIA* 2022 bị khóa paywall, chưa thể kiểm chứng chéo số `AUC/Dice` trong bài báo PDF với công thức `binary_dice_score` (lát dương tính) trong code.

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay - làm ý tưởng thiết kế cho Bước 3]`:**
  - Kế thừa **cơ chế Consistency Loss bằng GeM Pooling (`p=3`) / Top-k Pooling từ đầu ra Segmentation sang Classification**, nhưng **sửa lại cho đúng toán học và phù hợp đa nhãn 6 lớp của Block 3**:
    - Tính xác suất `p_seg = softmax(logits_seg)` (6 kênh `0..5`) trước khi pooling không gian thành vector xác suất lát `p_seg_slice` (`Any_ICH = 1 - p_bg`, 5 thể `1..5` bằng GeM/max pooling trên bản đồ xác suất từng kênh).
    - Tính `Consistency Loss` giữa `p_cls` (sau `sigmoid`) và `p_seg_slice` (cùng nằm trong `[0, 1]`), thay vì so `sigmoid` với `raw logits` như lỗi trong code gốc.
- **`[Thử nghiệm trên 28 ca Val / 5-fold CV]`:**
  - Thử biến thể **Multi-task `SegResNetDS 2.5D` (9 kênh `512x512`) + Cls Head + Corrected GeM Consistency Loss** (học chung encoder trên BHSD `134` ca + `200NB` ca lành, có thể pretrain encoder trên `RSNA`), đo trực tiếp xem có giảm được xung đột xuống gần `0%` mà không kéo tụt Dice và AUROC hay không.
- **`[Loại bỏ]`:**
  - Không clone chạy nguyên repo `babbu3682/SMART-Net` (vì lỗi code chưa hoàn chỉnh, chỉ hỗ trợ nhị phân, bỏ mất 3 cửa sổ CT và không có checkpoint pretrain công khai).
  - Không dùng kiến trúc `1-kênh + CLAHE + 256x256` của `SMART-Net`.
