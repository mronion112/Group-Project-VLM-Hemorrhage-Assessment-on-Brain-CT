# Thẩm định Bài báo #03: Semi-supervised Noisy Student trên RSNA & CQ500 (Lin & Yuh, *Radiology: AI* 2024)

## 1. Hồ sơ nguồn & Cổng kiểm chứng
- **Tên bài:** *Semi-supervised Learning for Generalizable Intracranial Hemorrhage Detection and Segmentation*
- **Tác giả:** Emily Lin, Esther L. Yuh (Department of Radiology & Biomedical Imaging, UCSF).
- **Công bố:** *Radiology: Artificial Intelligence*, Vol. 6, No. 3 (05/2024). DOI: `10.1148/ryai.230077`, PMCID: `PMC11140498`, Preprint: `arXiv:2105.00582`.
- **Tài liệu đã đọc:** [Lin_Yuh_RadiologyAI2024_arXiv2105.00582.pdf](../papers/Lin_Yuh_RadiologyAI2024_arXiv2105.00582.pdf) (22 trang kèm Tables 1-4 & Supplemental Table 1) và bản XML chính thức `PMC11140498` (đã xác nhận số liệu chính khớp hoàn toàn giữa arXiv và bản tạp chí 2024).
- **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED]`**

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg`
- **Kiến trúc gốc:** Dùng chính **`PatchFCN`** (`Dilated ResNet-38`), **bản mở rộng có 2 nhánh (image-level classification branch + pixel-level segmentation branch)** trên ảnh đầu vào kích thước patch `240x240` (Mục 2.2, Implementation Details):
  - **Teacher:** train hoàn toàn từ đầu trên `457` ca có nhãn pixel (`Atlantis`).
  - **Tạo Pseudo-label + `Ranker` trên `25,000` ca `RSNA` (`Kaggle-25K` coi như không nhãn):**
    1. Teacher chạy suy luận xác suất xuất huyết trên toàn bộ lát cắt RSNA.
    2. **`Ranker` (Mục 2.2, Ranker):** Xếp hạng toàn bộ lát RSNA theo xác suất giảm dần. Chỉ lấy **top `C = 10%`** lát có xác suất cao nhất làm lát dương tính giả; các pixel có độ tin cậy **`K > 0.7`** gán `1`, **`K < 0.3`** gán `0`, vùng lưỡng lự **`[0.3, 0.7]` bỏ qua không tính loss (`ignore zone`)**. Toàn bộ **`90%`** lát còn lại coi là âm tính, đặt mask toàn `0`.
  - **Student:** Khởi tạo từ trọng số Teacher, train lại bằng **Noisy Student** trên hỗn hợp mỗi minibatch tỷ lệ `0.6 : 0.4` (`Atlantis : Kaggle-25K`) với augmentation mạnh về tương phản (`power law` + `log` + nguyên bản) và biến đổi tỷ lệ khung hình đầu.
- **Mối quan hệ Cls-Seg:**
  - Mô hình dùng **chung backbone DRN-38 cho 2 nhánh Cls và Seg**, với nhãn patch của nhánh Cls được suy từ chính mask (`có bất kỳ pixel > 0`).
  - Trong bài báo không thiết kế `Consistency Loss` tường minh, nhưng **cơ chế `Pixel Oracle`** (dòng 220-224) gợi ý một quy tắc vàng khi tận dụng dữ liệu RSNA: **dùng nhãn phân loại có sẵn để triệt tiêu toàn bộ mask giả ở lát âm tính** (nếu lát âm tính, đặt pseudo-label = 0).

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện
- **Tập có nhãn pixel (`Atlantis`):** `457` ca CT (UCSF, `26.9% = 123/457` dương tính; tỷ lệ thể: `SAH 83`, `SDH 64`, `Contusion 61`, `EDH 23`, `IVH 7`).
- **Tập không nhãn (`Kaggle-25K` / RSNA 2019):** `> 25,000` ca CT (có nhãn phân loại lát cắt nhưng **che nhãn** trong mô hình `SS` chính; dùng nhãn thật trong 2 mô hình `Oracle` để đối chuẩn trần).
- **Validation nội bộ khác bệnh viện:** `93` ca (`10/93 = 10.8%` dương tính).
- **Test ngoại kiểm (OOD):** **`CQ500`** (`481` ca hợp lệ sau khi loại 10 ca lỗi trong tổng 491 ca; dùng **đa số biểu quyết 3 bác sĩ** cho Exam AUC, và tự vẽ pixel mask cho **`23` ca / `529` lát** để đo Segmentation Dice & Pixel AP; có kiểm tra Test-Retest 3 lần cách nhau >= 7 ngày bởi 1 bác sĩ).
- **Thông số huấn luyện:** `batch_size = 16`, `crop_size = 240`, `600 epochs` x `240 steps`, mixing ratio `0.6` có nhãn / `0.4` pseudo-label, 1 GPU NVIDIA Tesla V100.

---

## 4. Độ chính xác & Giải phẫu thước đo (Metric Forensics)
- **Bảng 1 (Ngoại kiểm OOD trên `CQ500`, `481` ca Exam AUC / `23` ca Seg):**
  - **Baseline (chỉ `457` ca Atlantis):** Exam AUC = **`0.907 [0.906, 0.908]`**, Sub-set DSC = **`0.809 [0.803, 0.812]`**, Pixel AP = **`0.828 [0.817, 0.828]`**; tại `Sensitivity = 0.920`, `Specificity = 0.630`.
  - **Semi-supervised `SS` (+ 25,000 ca RSNA không dùng nhãn):** Exam AUC = **`0.939 [0.938, 0.940]`** (`p < 0.001` theo bootstrap z-test; ghi chú: trong Abstract bản cuối ghi `p = 0.009` cho AUC và `p = 0.012` cho DSC), Sub-set DSC = **`0.829 [0.825, 0.833]`**, Pixel AP = **`0.848 [0.843, 0.853]`**; tại `Sensitivity = 0.920`, **`Specificity` tăng vọt từ `0.630 -> 0.804`**!
  - **Pixel Oracle (dùng nhãn lát thật của RSNA để lọc False Positive trong pseudo-label):** Exam AUC = **`0.943`**, DSC = `0.828`, Pixel AP = `0.850` (gần bằng Qure.ai `0.941`).
  - **Image Slice Oracle (chỉ dùng nhãn lát RSNA mà không tạo pixel pseudo-label trên RSNA):** **tụt xuống** AUC = `0.894`, DSC = `0.787`! -> **Chứng minh pseudo-label mức pixel giúp định vị tốt hơn hẳn chỉ dùng nhãn ảnh thô.**
- **Supplemental Table 1 (Exam AUC theo thể đơn lẻ trên CQ500):**
  - **`EDH` tăng mạnh từ `0.922 -> 0.976` (`+0.054`)**, **`SDH` tăng vọt từ `0.829 -> 0.919` (`+0.090`)**, `SAH` `0.914 -> 0.936`, `IPH` `0.872 -> 0.894`.
- **Table 3 (Ablation chứng minh vai trò sống còn của `Ranker` trên Validation `93` ca):**
  - Bỏ `Ranker` (dùng thẳng pseudo-label thô): Validation Exam AUC tụt từ **`0.948 -> 0.918`**, Pixel AP từ `0.688 -> 0.682`, vì mô hình tự khuếch đại lỗi dương tính giả của chính nó (confirmation bias).
- **Table 4 (Test-Retest 3 vòng đọc của bác sĩ trên 23 ca CQ500):** `SS` thắng `Baseline` ở cả 3 lần đọc (`DSC`: `0.829/0.842/0.842` vs `0.809/0.824/0.823`, đều `p < 0.001`).

---

## 5. Ưu điểm đã được chứng minh
1. **Bằng chứng thống kê chặt chẽ nhất về lợi ích của Semi-supervised Pseudo-labeling trên RSNA:** tăng đồng thời cả Classification, Segmentation và đặc biệt giảm mạnh False Positive (`Specificity` tăng `+17.4%` ở cùng mức nhạy `92%`) khi kiểm tra ngoại viện (`CQ500`).
2. **Thiết kế `Ranker` + `Ignore Zone [0.3, 0.7]` cực kỳ thực dụng:** giải quyết đúng điểm yếu chí tử của mọi thuật toán tự sinh nhãn giả (học theo sai lầm của Teacher).
3. **Nâng rõ rệt 2 thể khó nhất của Block 3 (`EDH +0.054`, `SDH +0.090` Exam AUC)** dù tập nhãn pixel ban đầu chỉ có 23 ca `EDH`.

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3
1. **Bài báo vẫn chỉ phân đoạn nhị phân (`Any_ICH`), không tạo mask 5 thể:** chuyển cơ chế `Ranker` sang 5 lớp `EDH/IPH/IVH/SAH/SDH` khó hơn vì xác suất giữa `EDH` và `SDH` hay chồng chéo, dễ tạo pseudo-label sai màu nếu không lọc thêm bằng nhãn RSNA thật (`Pixel Oracle` style).
2. **Tập đánh giá Dice trên CQ500 nhỏ (`23` ca / `529` lát):** không đại diện hết phương sai cho từng thể hiếm như `EDH`.
3. **Chi phí tính toán tạo pseudo-label:** chạy Teacher trên 25,000 ca rất tốn thời gian, nhưng với Block 3 chỉ cần lọc **tập con `MBH_Train_2025_case-label` (`577` ca bệnh có `38` ca `EDH` + `1,403` ca lành)** hoặc tập con RSNA giàu `EDH` là hoàn toàn vừa sức GPU.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
1. **Sai sót đánh máy nhỏ ở khoảng tin cậy (CI) trong văn bản & bảng:**
   - Bản XML `PMC11140498` / `arXiv` dòng 299 ghi `Image Section Oracle AP (0.823; 95% CI: 0.843, 0.853)`: tác giả chép nhầm khoảng tin cậy `[0.843, 0.853]` của mô hình `SS` (dòng trên) gắn vào giá trị điểm `0.823` (trong Table 1 ghi đúng là `0.823 [0.820, 0.823]`).
   - Table 4 dòng 526 ghi `[0.817, 0.82]` và `[0.803, 0.812)]` (lỗi làm tròn và thừa dấu ngoặc).
2. **Khác biệt nhẹ về p-value giữa bản Abstract và Body:** Trong Abstract/Key Points ghi `p = 0.009` (AUC) và `p = 0.012` (DSC), còn trong Body mục 3.2 ghi `p < 0.001` cho cả hai. Khi kiểm tra trực tiếp cùng tệp PDF `arXiv:2105.00582`, **cả hai cách ghi này đều cùng tồn tại ngay trong chính bản preprint arXiv** (là sự thiếu đồng bộ nội tại giữa Abstract và Body, không phải do cập nhật bản tạp chí sau này).
3. **Không có dấu hiệu rò rỉ dữ liệu hay gian lận phương pháp:** tập Test `CQ500` hoàn toàn độc lập về địa lý và thiết bị (Ấn Độ vs Mỹ), mọi hyperparameter augmentation/ranker được chốt trên tập Validation `93` ca khác viện.

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay - làm chiến lược dữ liệu cốt lõi ở Bước 3]`:**
  - Kết hợp kỹ thuật **`Pixel Oracle + Ranker` của Lin & Yuh** lên bộ dữ liệu có sẵn nhãn cấp ca **`MBH_Train_2025_case-label` (`1,980` ca, nhớ lọc bỏ 2 ca trùng bệnh nhân Test `ID_3be7cc35`!)**:
    1. Với **`1,403` ca lành (`any=0`)**: không cần đoán mò, mask chuẩn = `0` tuyệt đối (chọn đúng tỷ lệ `+200` ca lành tối ưu theo BHSD Table 2).
    2. Với nhóm ca bệnh từ `MBH_Train_2025_case-label` (**số thô trước lọc là `577` ca bệnh, gồm `38` `EDH`** trước khi loại bệnh nhân Test `ID_3be7cc35` [mang nhãn `EDH=1, SDH=1, SAH=1` trong `test.csv`] và trước khi lọc trùng đầy đủ Train/Val ở Bước 3B): dùng Teacher (`nnU-Net v2` / `SegResNetDS`) dự đoán pseudo-label, **dùng chính nhãn cấp ca có sẵn làm màng lọc Oracle** (chỉ giữ mask pseudo-label ở các thể thật sự dương tính ở ca đó; pixel có `0.3 < p < 0.7` đặt thành `ignore_label` khi train). Lưu ý thêm bài học từ chính bài báo là Teacher cần đủ mạnh trên từng thể (tránh confirmation bias với `EDH` nếu Teacher đạt Dice quá thấp).
- **`[Thử nghiệm trên 28 ca Val / 5-fold CV]`:**
  - Kiểm chứng tỷ lệ pha trộn minibatch `labeled : pseudo-labeled` (ví dụ `0.6 : 0.4` như bài báo) và kiểm chứng tăng cường tương phản nhẹ (`power law / gamma`) trên Val.
- **`[Loại bỏ]`:**
  - Không chạy toàn bộ 25,000 ca RSNA khi chưa thử xong tập con `577 + 200` ca sạch từ `MBH_Train_2025_case-label` vì quá tốn thời gian GPU.
