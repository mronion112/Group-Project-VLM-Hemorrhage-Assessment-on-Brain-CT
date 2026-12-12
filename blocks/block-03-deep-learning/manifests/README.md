# Tài Liệu Giải Thích Dữ Liệu Block 3 (`manifests/`): BHSD vs MBH, Phân Chia Tập & Từng Cột CSV

Tài liệu này ghi lại rõ ràng mọi thông tin thực tế về dữ liệu đầu vào của Block 3 để bạn có thể tự mở ra xem và kiểm chứng bất cứ lúc nào, không cần nhớ bằng trí nhớ.

---

## 1. Quan hệ thật giữa RSNA 2019, BHSD 2023 và MBH-Seg 2025

Nhiều người dễ bị rối khi thấy trong `data_raw/` có thư mục **MBH (`16.5 GB`)**, còn code Colab lại tải **BHSD (`1.45 GB`)**. Sự thật về nguồn gốc và dung lượng như sau (theo đúng thứ tự thời gian):

1. **RSNA 2019 (bộ ảnh CT não gốc):**
   - Bộ ảnh CT não lớn hơn 21.000 ca công bố năm 2019.
   - Chỉ có nhãn dạng chữ ở từng lát cắt (có/không xuất huyết, loại nào), **không có mask tô màu** vùng máu.
2. **BHSD 2023 (`label_192.zip`, khoảng `1.45 GB`):**
   - Nhóm tác giả Biao Wu (MICCAI MLMI 2023) lấy **192 ca** từ nguồn RSNA 2019 rồi thuê bác sĩ tô màu `0..5` cho từng điểm ảnh 3D.
   - Mỗi ca trong BHSD chỉ có **1 file ảnh CT** (`images/ID_...nii.gz`) và **1 file đáp án chuẩn đã chốt** (`ground truths/ID_...nii.gz`). Vì chỉ gồm 192 ca nên cả file nén chỉ nặng **`1.45 GB`**.
3. **MBH-Seg 2025 (trong thư mục `data_raw/`, tổng khoảng `16.5 GB`):**
   - Là bộ dữ liệu cuộc thi MICCAI 2025 cùng họ nguồn từ RSNA 2019, chia thành **2 thư mục tách biệt**:
     - `MBH_Train_2025_voxel-label` (**`1.5 GB`**, **192 ca có mask tô màu**): Khi đối chiếu trực tiếp tên file trên đĩa, thư mục này **trùng tới 190/192 ca với BHSD 2023**. Điểm khác duy nhất là MBH giữ nguyên 3 file tô tay riêng lẻ của 3 bác sĩ (`label_annot_1.nii.gz`, `label_annot_2.nii.gz`, `label_annot_3.nii.gz`) thay vì chốt 1 file duy nhất như BHSD. Phần có mask này **nặng ngang BHSD (`~1.5 GB`)**.
     - `MBH_Train_2025_case-label` (**`15 GB`**, **1.980 ca KHÔNG có mask tô màu**): Chỉ có file nhãn tổng hợp theo ca (`case-wise_annotation.csv`) và ảnh CT gốc. Chính **1.980 ca không có mask** này làm tổng thư mục MBH phình lên thêm `15 GB`.

### Tại sao pipeline trên Colab dùng BHSD (`label_192.zip`) thay vì MBH?
- Đáp án pixel của BHSD đã được chốt sẵn 1 file chuẩn cho mỗi ca, phù hợp để huấn luyện và chấm điểm trực tiếp không mơ hồ.
- Khớp với lựa chọn kiến trúc ban đầu của nhóm trong `README.md` gốc của dự án.
- Dung lượng gọn **`1.45 GB`**, tải thẳng 1 lệnh từ HuggingFace về Google Colab trong vài chục giây, không cần upload `16.5 GB` lên Drive.

---

## 2. Giải thích từng thư mục và file trong `manifests/`

1. **Thư mục `splits/` (`train.csv`, `validation.csv`, `test.csv`):**
   - Chứa danh sách chia 192 ca BHSD theo **từng bệnh nhân**, đảm bảo **0 bệnh nhân trùng nhau** giữa 3 tập:
     - `train.csv`: **134 ca (133 bệnh nhân)** dùng để mô hình học. (Có 1 bệnh nhân `ID_2db7ee14` chụp 2 lần, cả 2 ca được gom hết vào `train` để không rò rỉ dữ liệu).
     - `validation.csv`: **28 ca (28 bệnh nhân)** dùng để chấm thử, chọn checkpoint tốt nhất và khóa ngưỡng phân loại / hậu xử lý.
     - `test.csv`: **30 ca (30 bệnh nhân)** giữ kín, chỉ mở chấm 1 lần duy nhất sau khi đã khóa cấu hình.
2. **Thư mục `inventory/` (khảo sát nguồn dữ liệu & kiểm tra chất lượng):**
   - `datasets_inventory.csv` và `datasets_inventory.json`: bảng so sánh 6 bộ dữ liệu CT não (`RSNA`, `BHSD`, `PhysioNet`, `CQ500`, `INSTANCE`, `M3D`) để giải thích vì sao chọn BHSD làm bộ chính (RSNA không có mask, PhysioNet và INSTANCE chỉ có mask nhị phân `0/1`, chỉ BHSD có đủ mask 5 màu `0..5`).
   - `bhsd_zip_listing.csv`: danh sách toàn bộ file nằm bên trong file nén `label_192.zip`.
   - `bhsd_ground_truth_summary.json`: kết quả quét 192 file đáp án của BHSD (số lát cắt, số ca dương tính của từng loại xuất huyết).
   - `bhsd_per_volume_qc.csv` và `bhsd_volumes_qc_summary.json`: bảng kiểm tra chất lượng hình học, kích thước voxel (mm) và dải giá trị HU của từng ca trong 192 ca.
3. **File `label_map.json`:**
   - Bảng quy đổi mã nhãn của các bộ dữ liệu. Với BHSD, bảng mã voxel là:
     - `0`: Nền (không xuất huyết)
     - `1`: `EDH` (xuất huyết ngoài màng cứng)
     - `2`: `IPH` (xuất huyết trong nhu mô não)
     - `3`: `IVH` (xuất huyết não thất)
     - `4`: `SAH` (xuất huyết khoang dưới nhện)
     - `5`: `SDH` (xuất huyết dưới màng cứng)

---

## 3. Giải thích từng cột trong `splits/{train,validation,test}.csv`

Cả 3 file chia tập đều có đúng 16 cột theo chuẩn chung của nhóm:

| STT | Tên cột | Ví dụ | Ý nghĩa tiếng Việt rõ ràng |
| :---: | :--- | :--- | :--- |
| 1 | `case_id` | `bhsd_004dbc1118c4683d` | Mã ẩn danh của **1 lần chụp CT** (băm từ tên file gốc để giấu định danh). |
| 2 | `patient_group_id` | `pgrp_966553076e26bfd6` | Mã ẩn danh của **1 bệnh nhân** (cắt từ phần đầu `ID_<bệnh_nhân>`). Dùng để gom 2 lần chụp của cùng 1 người vào chung 1 tập. |
| 3 | `dataset_id` | `bhsd` | Tên viết tắt bộ dữ liệu (`bhsd`). |
| 4 | `dataset_release` | `WuBiao-BHSD-label192-2023` | Phiên bản dữ liệu. **`WuBiao`** là tên tài khoản HuggingFace của tác giả Biao Wu công bố bộ BHSD 2023. |
| 5 | `source_uri` | `hf://WuBiao/BHSD/label_192.zip#label_192/images/ID_5e405f44_ID_7a773f615f.nii.gz` | Đường dẫn nguồn đầy đủ. `hf://` là kho HuggingFace; phần sau dấu `#` là đường dẫn file ảnh bên trong zip. Tuân thủ cột chuẩn của hợp đồng nhóm; khi chạy train trên Colab, notebook tự cắt bỏ khúc đầu và chỉ lấy tên file `ID_...`. |
| 6 | `split` | `train` | Tập dữ liệu được phân vào (`train`, `validation` hoặc `test`). |
| 7 | `labels_available` | `ICH,EDH,SDH,SAH,IPH,IVH,MASK_ICH,MASK_SUBTYPE` | Các loại nhãn có sẵn ở bộ dữ liệu này. Trong đó **`MASK_ICH`** là mask nhị phân `0/1` (gộp toàn bộ máu để đo tổng thể tích mL), còn **`MASK_SUBTYPE`** là mask đa lớp `0..5` (tô 5 màu riêng từng loại xuất huyết). |
| 8 | `label_scope` | `voxel_3d_multiclass` | Mức độ chi tiết của đáp án: gán nhãn từng điểm ảnh 3D (`voxel`) và phân biệt nhiều lớp (`multiclass`). |
| 9 | `num_slices` | `34` | Số lượng lát cắt trục ngang trong file NIfTI 3D của ca chụp đó. |
| 10 | `ICH` | `1` | Nhãn cấp ca: có xuất huyết nói chung (`1` = có, `0` = không). |
| 11 | `EDH` | `0` | Nhãn cấp ca: có xuất huyết ngoài màng cứng (`1` = có, `0` = không). |
| 12 | `SDH` | `0` | Nhãn cấp ca: có xuất huyết dưới màng cứng (`1` = có, `0` = không). |
| 13 | `SAH` | `1` | Nhãn cấp ca: có xuất huyết khoang dưới nhện (`1` = có, `0` = không). |
| 14 | `IPH` | `1` | Nhãn cấp ca: có xuất huyết nhu mô não (`1` = có, `0` = không). |
| 15 | `IVH` | `1` | Nhãn cấp ca: có xuất huyết não thất (`1` = có, `0` = không). |
| 16 | `stratum` | `bhsd_IVH` | Thẻ nhóm chia tầng dùng lúc tách `70/15/15`, gắn theo loại xuất huyết hiếm nhất có trong bệnh nhân (ưu tiên `EDH -> SDH -> IVH -> SAH -> IPH`) để tránh trường hợp toàn bộ ca hiếm `EDH` bị dồn vào cùng 1 tập. |

---

## 4. Cách tự kiểm chứng thực tế trên máy bằng mắt và bằng lệnh

### Kiểm tra trực tiếp thông số 1 ca thật trong Terminal
Chạy lệnh sau tại thư mục gốc của repo để mở ca `ID_029ebbea_ID_563afa0901` (thuộc `test.csv`) và tự đếm nhãn từ file NIfTI thật:

```bash
uv run --with nibabel,numpy python3 -c '
import nibabel as nib, numpy as np
img = nib.load("blocks/block-03-deep-learning/data_raw/MBH_Train_2025_voxel-label/ID_029ebbea_ID_563afa0901/image.nii.gz")
msk = nib.load("blocks/block-03-deep-learning/data_raw/MBH_Train_2025_voxel-label/ID_029ebbea_ID_563afa0901/label_annot_1.nii.gz")
a_img, a_msk = img.get_fdata(), msk.get_fdata()
print("Anh CT shape:", a_img.shape, "| Voxel spacing:", img.header.get_zooms())
print("HU min/max:", a_img.min(), a_img.max())
print("Cac nhan co trong mask:", np.unique(a_msk))
for c in [1, 2, 3, 4, 5]:
    print(f"  Nhan {c}: {int((a_msk == c).sum())} diem anh")
'
```

### Xem trực quan 3D trên phần mềm 3D Slicer
1. Mở phần mềm **3D Slicer**.
2. Vào thư mục `blocks/block-03-deep-learning/data_raw/MBH_Train_2025_voxel-label/ID_029ebbea_ID_563afa0901/`.
3. Kéo file `image.nii.gz` thả vào 3D Slicer và chọn **Volume**.
4. Kéo file `label_annot_1.nii.gz` thả vào tiếp và chọn **Segmentation** (hoặc **LabelMap**).
5. Lăn chuột qua các lát cắt sẽ thấy trực tiếp ảnh CT não và vùng máu được tô màu tương ứng với mã nhãn `2 (IPH)` và `5 (SDH)`.
