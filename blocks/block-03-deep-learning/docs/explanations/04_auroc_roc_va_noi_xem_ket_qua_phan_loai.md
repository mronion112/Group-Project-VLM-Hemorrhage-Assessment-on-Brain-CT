# Giải thích chi tiết: Chỉ số `AUROC` là gì, cách tính bằng ví dụ số & Nơi kiểm tra từng con số Phần 1

> **Quay lại tài liệu gốc:** [Report Block 3 - Mục 1](../../Report.md#1-tổng-quan-và-trạng-thái-thực-nghiệm) | [BENCHMARK_REPORT.md](../../results/BENCHMARK_REPORT.md) | [benchmark_summary.json](../../results/benchmark_summary.json)

---

### 1. `AUROC` là gì?

- **`ROC`** (*Receiver Operating Characteristic*): là đường cong vẽ mối quan hệ đánh đổi giữa:
  - **Trục tung `TPR` (True Positive Rate = Độ nhạy / Sensitivity):** tỷ lệ ca/lát có bệnh thật mà AI bắt trúng.
  - **Trục hoành `FPR` (False Positive Rate = `1 - Specificity`):** tỷ lệ ca/lát lành bình thường mà AI báo nhầm thành có bệnh.
- **`AUROC`** (*Area Under the ROC Curve*): là **diện tích nằm dưới đường cong ROC**, có giá trị từ `0.0` đến `1.0`:
  - `AUROC = 0.50`: đoán bừa như tung đồng xu.
  - `AUROC = 1.00`: tách sạch 100% không nhầm bất kỳ ca nào.
  - **Ý nghĩa trực giác (xác suất xếp hạng):** Lấy ngẫu nhiên **1 lát có bệnh (`+`)** và **1 lát lành (`-`)**, `AUROC = 0.9381` nghĩa là có **`93.81%` khả năng** mô hình chấm điểm xác suất cho lát có bệnh **cao hơn** lát lành. Khác với `F1-Score` phụ thuộc vào 1 ngưỡng cắt cố định, `AUROC` đo **chất lượng xếp hạng tổng thể trên mọi ngưỡng cắt $t \in [0, 1]$**.

---

### 2. Công thức & Ví dụ tính tay `AUROC` từ đầu đến cuối

Với mỗi ngưỡng cắt $t \in [0, 1]$ (ai có xác suất $\hat{p} \ge t$ thì kết luận Dương tính):

$$\text{TPR}(t) = \frac{\text{TP}(t)}{\text{TP}(t) + \text{FN}(t)}, \qquad \text{FPR}(t) = \frac{\text{FP}(t)}{\text{FP}(t) + \text{TN}(t)}$$

Khi cho $t$ quét từ `1.0` xuống `0.0`, ta thu được tập hợp điểm $(\text{FPR}, \text{TPR})$. Diện tích `AUROC` được tính bằng quy tắc hình thang:

$$\text{AUROC} = \sum_{i} \frac{(\text{TPR}_i + \text{TPR}_{i-1})}{2} \cdot (\text{FPR}_i - \text{FPR}_{i-1})$$

#### Ví dụ số nhỏ (4 lát cắt: 2 lát có máu `+`, 2 lát lành `-`)
Giả sử mô hình dự đoán xác suất cho 4 lát cắt sau:
- Lát A (nhãn thật `1`): $\hat{p} = 0.90$
- Lát B (nhãn thật `0`): $\hat{p} = 0.70$
- Lát C (nhãn thật `1`): $\hat{p} = 0.60$
- Lát D (nhãn thật `0`): $\hat{p} = 0.20$

Quét ngưỡng $t$ giảm dần qua từng mốc xác suất:
1. $t = 1.00$: đoán tất cả là `0` -> $\text{FPR} = 0/2 = 0.0,\; \text{TPR} = 0/2 = 0.0$ -> điểm $(0.0, 0.0)$
2. $t = 0.90$: bắt được `A` -> $\text{FPR} = 0.0,\; \text{TPR} = 1/2 = 0.5$ -> điểm $(0.0, 0.5)$
3. $t = 0.70$: thêm `B` (báo nhầm) -> $\text{FPR} = 1/2 = 0.5,\; \text{TPR} = 0.5$ -> điểm $(0.5, 0.5)$
4. $t = 0.60$: bắt thêm `C` -> $\text{FPR} = 0.5,\; \text{TPR} = 2/2 = 1.0$ -> điểm $(0.5, 1.0)$
5. $t = 0.20$: thêm `D` -> $\text{FPR} = 1.0,\; \text{TPR} = 1.0$ -> điểm $(1.0, 1.0)$

Tính diện tích dưới đường gấp khúc theo từng đoạn `FPR`:
- Đoạn `FPR` từ `0.0` đến `0.5`: chiều cao `TPR = 0.5` -> diện tích $= 0.5 \times 0.5 = 0.25$
- Đoạn `FPR` từ `0.5` đến `1.0`: chiều cao `TPR = 1.0` -> diện tích $= 0.5 \times 1.0 = 0.50$
- **Tổng `AUROC` $= 0.25 + 0.50 = 0.75$** *(khớp đúng với 3 trên 4 cặp dương-âm mà `p(+) > p(-)` là `(A>B), (A>D), (C>D)`, chỉ sai 1 cặp `(C<B)` nên $3/4 = 0.75$!)*.

---

### 3. Nơi mở xem trực tiếp những con số trong `Report.md`

Toàn bộ các con số trong đoạn bạn trích **đều có thật 100%** từ file kết quả huấn luyện `Block3_Part1_Classification_Results.zip` (nằm ở `blocks/block-03-deep-learning/results/experiments/Block3_Part1_Classification_Results.zip`):

| Con số trong `Report.md` | Nằm ở đâu trong file kết quả gốc (`test_metrics_summary.json` trong `.zip`) | Nơi mở xem ngay dạng đọc được trong repo (không cần giải nén zip) |
| :--- | :--- | :--- |
| **`Any_ICH Sensitivity: 100.0% (30/30)`** | `case_level -> Any_ICH -> sensitivity = 1.0` (`support_pos = 30`, `support_total = 30`) | [benchmark_summary.json](../../results/benchmark_summary.json) (`case_any_ich_sens: 1.0`) và [BENCHMARK_REPORT.md](../../results/BENCHMARK_REPORT.md) |
| **`Slice AUROC từng nhãn`** (`Any_ICH: 0.9381`, `IPH: 0.9720`, `IVH: 0.9605`, `SAH: 0.9433`, `SDH: 0.8538`, `EDH: 0.6364`) | `slice_level -> <tên nhãn> -> auroc` | Bảng chi tiết trong [BENCHMARK_REPORT.md](../../results/BENCHMARK_REPORT.md) và [benchmark_summary.json](../../results/benchmark_summary.json) (`slice_sub_auroc`) |
| **`Slice Mean AUROC 6 nhãn = 0.8840`** | Trung bình cộng 6 số trên: `(0.9381 + 0.6364 + 0.8538 + 0.9433 + 0.9720 + 0.9605) / 6 = 0.8840` | [benchmark_summary.json](../../results/benchmark_summary.json) (`slice_mean_auroc_6`) và [benchmark_summary_cls.csv](../../results/benchmark_summary_cls.csv) |
| **`Case 4 thể phổ biến` (`AUROC = 0.8702`, `Macro-F1 = 0.7236`)** | Trung bình 4 nhãn `SDH, SAH, IPH, IVH` trong `case_level`: `(0.8102 + 0.8527 + 0.9028 + 0.9152) / 4 = 0.8702` | [benchmark_summary.json](../../results/benchmark_summary.json) (`case_4sub_mean_auroc`, `case_4sub_macro_f1`) và [benchmark_summary_cls.csv](../../results/benchmark_summary_cls.csv) |
| **`Case 5 thể (cả EDH)` (`Mean AUROC = 0.7615`, `Macro-F1 = 0.6122`)** | Có sẵn 2 key ở cấp cao nhất của `test_metrics_summary.json`: `case_level_5subtype_mean_auroc` và `case_level_5subtype_macro_f1` | [benchmark_summary.json](../../results/benchmark_summary.json) (`case_5sub_mean_auroc`, `case_5sub_macro_f1`) và [benchmark_summary_cls.csv](../../results/benchmark_summary_cls.csv) |

*(Ngoài ra, trong cùng file `.zip` còn có ảnh biểu đồ đường cong ROC thật `test_roc_curves.png` và bảng xác suất dự đoán từng bệnh nhân `test_case_predictions.csv`.)*
