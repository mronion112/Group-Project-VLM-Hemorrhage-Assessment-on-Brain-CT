# Thẩm định Bài báo #09: `MedSAM-3` (*arXiv:2511.19046v2*) & Kiểm tra `Portafaix et al.` (*SWITCH* 2025)

## 1. Hồ sơ nguồn & Cổng kiểm chứng
1. **Công trình A (`MedSAM-3`):**
   - **Tên bài:** *MedSAM3: Delving into Segment Anything with Medical Concepts*
   - **Tác giả:** Anglin Liu, Xu R. Cao, Yifan Shen, Yi Lu, Xiang Li, Qianqian Chen, Jintai Chen (HKUST-GZ, UIUC, SEU).
   - **Tài liệu PDF cục bộ:** [2511.19046v2.pdf](../papers/2511.19046v2.pdf) (`12` trang, `arXiv:2511.19046v2`).
   - **Trạng thái kiểm chứng:** **`[FULL PDF VERIFIED - REJECTED FOR BLOCK 3]`**
2. **Công trình B (`Portafaix et al.`):**
   - **Tên bài:** *Self-supervised Pretraining and Multi-label Decoding for Intracranial Hemorrhage Segmentation*
   - **Tác giả:** Aloys Portafaix, Laurent Létourneau-Guillon, Samuel Kadoury (Polytechnique Montréal / CHUM).
   - **Công bố:** *5th International Workshop on Stroke Imaging and Treatment (SWITCH 2025)*, MICCAI 2025 (`LNCS`, DOI `10.1007/978-3-032-07945-9_9`, bản ghi PolyPublie `https://publications.polymtl.ca/69063/`).
   - **Trạng thái kiểm chứng:** **`[UNVERIFIED - PAYWALLED]`** (đã kiểm tra trang lưu trữ PolyPublie `69063`: không có file PDF open-access đính kèm, bản toàn văn Springer bị khóa bản quyền và không có mã nguồn GitHub công khai gắn kèm; vì vậy không dùng con số trích gián tiếp từ tóm tắt để xếp hạng chính thức).

---

## 2. Kiến trúc & Cơ chế xử lý xung đột `Cls <-> Seg` (`MedSAM-3`)
- **Kiến trúc (Mục 3.1-3.3, Fig. 2-3 trang 3-5):**
  - Chuyển thể kiến trúc `SAM 3` (Promptable Concept Segmentation `PCS` + Promptable Visual Segmentation `PVS`): gồm bộ mã hóa hình ảnh và văn bản đóng băng (`Perception Encoder`), khối `Detector` (tinh chỉnh các thành phần còn lại khi fine-tune), và khối `Memory Attention + Tracker` lan truyền mask qua chuỗi lát cắt/video.
  - Có 2 chế độ vận hành: **chỉ dùng text (`T`, cụm từ <= 3 từ)** hoặc **text + bounding box từ Ground Truth (`T+I`)**. Kèm nhánh `MedSAM-3 Agent` dùng `Gemini 3 Pro` lặp 3 vòng tinh chỉnh prompt trên tập 2D `BUSI`.
- **Liên hệ `Cls <-> Seg`:** `MedSAM-3` là mô hình phân đoạn theo prompt (promptable segmentation), **không làm bài toán phân loại đa nhãn `Any_ICH + 5 thể`** và không xử lý xung đột giữa 2 nhánh dự đoán tự động.

---

## 3. Dữ liệu, Cách chia tập & Thông số huấn luyện (`MedSAM-3`)
- **Dữ liệu thử nghiệm (Mục 4.1, trang 4-5):** `14` bộ dữ liệu gồm `10` bộ 2D/video (`COVID-QU-Ex, BUSI, GOALS, RIM-ONE, ISIC 2018, MoNuSeg, DSB 2018, RAVIR, Kvasir-SEG, PolypGen`) và `4` bộ 3D chuyển thành chuỗi khung (`Parse2022` CT động mạch phổi, `LiTS` CT gan, `PROMISE12` MRI tuyến tiền liệt, `ISLES 2024` MRI đột quỵ thiếu máu). **Hoàn toàn KHÔNG có bộ CT xuất huyết não (`BHSD`, `MBH-Seg`, `INSTANCE`, `PhysioNet`).**
- **Phần cứng & chia tập:** các bộ thiếu chia tập sẵn được chia `80%-20%`; huấn luyện và suy luận trên **`1 đến 2 GPU A100 80GB`**.

---

## 4. Độ chính xác & Giải phẫu thước đo (`MedSAM-3`)
- **Table 2 (trang 6, chế độ fine-tune `MedSAM-3` trên 4 tập 2D):**
  - **Chế độ tự động thuần text (`MedSAM-3 T`, không có bounding box):** `BUSI = 0.2674`, `RIM-ONE (Cup) = 0.0826`, `ISIC 2018 = 0.5687`, `Kvasir-SEG = 0.1441`. Thua thảm hại so với `U-Net` cơ bản (`0.7618`, `0.8480`, `0.8760`, `0.8244`).
  - **Chế độ `MedSAM-3 T+I` (phải cấp bounding box lấy từ Ground Truth mask!):** `BUSI = 0.7772`, `RIM-ONE = 0.8977`, `ISIC = 0.9058`, `Kvasir-SEG = 0.8831`.
- **Table 5 (trang 7, trên 4 tập 3D, chỉ dùng text `SAM 3 T`):**
  - `LiTS` (CT gan): **`0.1374`** (`nnU-Net`: `0.7714`, `U-Mamba`: `0.7910`).
  - `ISLES 2024` (đột quỵ não): **`0.3033`** (`nnU-Net`: `0.7718`).
  - `Parse2022`: `0.5295` (`nnU-Net`: `0.8311`).
  - `PROMISE12`: `0.6110` (`nnU-Net`: `0.9011`).

---

## 5. Ưu điểm đã được chứng minh
- **`MedSAM-3`** chứng minh hiệu quả trong kịch bản **tương tác bán tự động có người dùng kéo bounding box (`T+I`)** hoặc dùng Agent tinh chỉnh prompt trên siêu âm/nội soi/da liễu 2D (Table 2-3), hoàn toàn không chứng minh được hiệu quả trong phân đoạn CT 3D hoàn toàn tự động.
- **`Portafaix et al.` (theo tóm tắt công khai):** đáng chú ý ở ý tưởng dùng **MAE self-supervised pretraining** trên >25,000 CT não không nhãn rồi dùng multi-label decoder học chung nhiều bộ ICH (cần đọc toàn văn PDF trước khi trích số cụ thể).

---

## 6. Nhược điểm & Giới hạn khi đem sang Block 3 (`MedSAM-3`)
1. **Phụ thuộc bounding box Ground Truth (`T+I`):** Block 3 chạy tự động hoàn toàn từ ca CT mới, không có bác sĩ khoanh hộp trước; nếu chạy tự động thuần text (`T`), `MedSAM-3 T` đạt `0.08 - 0.57` trên 2D (Table 2) và zero-shot `SAM 3 T` đạt `0.14 - 0.61` trên cả 4 tập 3D (`LiTS 0.1374`, `ISLES 2024 0.3033`, `Parse2022 0.5295`, `PROMISE12 0.6110`, thua xa `nnU-Net` `0.7714 - 0.9011` ở Table 5).
2. **Không thử trên CT xuất huyết não và đòi hỏi phần cứng quá nặng (`1-2x A100 80GB`)**, đồng thời ở Table 5 bài báo mới benchmark zero-shot `SAM 3 T` (chưa fine-tune `MedSAM-3 T` trên 3D CT/MRI).
3. **Không hỗ trợ đa cửa sổ HU CT hay 5 thể xuất huyết (`EDH..SDH`)**.

---

## 7. Mâu thuẫn & Sự thiếu nhất quán (Checklist 7 bước)
1. **Thông điệp Abstract vs Bảng số thực tế (`MedSAM-3`):** Abstract khẳng định *"significantly outperforms existing specialist and foundation models"* nhờ PCS khái niệm văn bản, nhưng Mục 4.3 (trang 5) và Table 2 tự thừa nhận **chế độ thuần text (`MedSAM-3 T`) không đủ tin cậy cho phân đoạn y khoa**, và chiến thắng ở Table 2 hoàn toàn dựa vào **`T+I` dùng bounding box cắt từ Ground Truth** (cung cấp sẵn đáp án vị trí cho mô hình!).
2. **Mâu thuẫn thời gian/ngày tháng preprint & trích dẫn nhỏ:** arXiv header ghi `14 Sep 2026` (lỗi metadata đồng hồ tương tự tham chiếu), Table 2 tô đậm cả `0.9058` của `MedSAM-3 T+I` trên `ISIC 2018` dù thua `MedSAM` gốc (`0.9177`), và mục Ref [15]/[16] trong phần trích dẫn ghi thiếu đồng nhất năm/hội nghị.
3. **Với `Portafaix et al.`:** chưa có PDF công khai và chưa có mã nguồn trên GitHub -> xếp hạng `[UNVERIFIED - PAYWALLED]` để giữ kỷ luật khoa học, không dùng làm mốc đối chuẩn bắt buộc.

---

## 8. Rút ra thứ áp dụng được cho Block 3
- **`[Áp dụng ngay]`:**
  - **Khẳng định dứt khoát quyết định loại `MedSAM-3` khỏi danh sách thay thế mô hình tự động của Block 3**, có đủ số liệu Table 2 & Table 5 chứng minh `nnU-Net` vượt xa Foundation Model thuần text trên ảnh 3D CT/MRI.
  - Nếu cần ghi chú về vai trò tiềm năng của `MedSAM-3`, chỉ giữ đúng phạm vi: công cụ tương tác hỗ trợ bác sĩ vẽ lại nhãn thủ công bằng hộp bounding box.
- **`[Thử nghiệm sau khi có dữ liệu/nguồn nếu cần]`:**
  - Nếu sau này cần pretrain tự giám sát (SSL) trên 25,000 CT não của RSNA bằng MAE như hướng của `Portafaix et al.` hoặc bổ sung `full PDF` của bài này vào `docs/papers/`, có thể thẩm định lại độc lập.
- **`[Loại bỏ]`:**
  - Không đầu tư thời gian cài đặt hay chạy `MedSAM-3` trong thực nghiệm Bước 3 của Block 3.
