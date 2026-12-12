# Kho lưu trữ Kết quả Thực nghiệm Block 3 (`experiments/`)

Thư mục này tập trung toàn bộ các gói `.zip` kết quả sau khi chạy xong từng mô hình/thuật toán (gồm kết quả chính thức trên Modal GPU A100 và các đợt chạy tự động qua Kaggle CLI).

## Quy tắc quản lý

1. **Giữ nguyên file `.zip`, không giải nén ảnh y khoa vào repo:** Các file `*.zip` được cấu hình bỏ qua trong `.gitignore` để không làm nặng Git. Tuyệt đối không giải nén `.nii.gz` ra các thư mục được quét trong repo (`scripts/check_structure.py` chặn mọi file ảnh y khoa).
2. **Tổng hợp tự động:** Script [aggregate_benchmark_report.py](../../tools/scripts/aggregate_benchmark_report.py) đọc trực tiếp JSON/CSV bên trong từng `.zip` bằng module `zipfile` của Python (không giải nén xuống ổ đĩa) để sinh ra [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md) và cập nhật [Report.md](../../Report.md).
3. **Danh mục file kết quả dự kiến:**
   - `Block3_Part1_Classification_Results.zip`: Kết quả chính thức Phần 1 (`ResNet-34 2.5D + SeuTaoSequenceModel`).
   - `Block3_Part2_Segmentation_Results.zip`: Kết quả chính thức Phần 2 (`MONAI SegResNetDS 2.5D`, 80 epochs trên Modal A100).
   - `results_<EXPERIMENT_NAME>.zip`: Các gói kết quả chạy đối chứng (ablation) tải tự động từ [run_kaggle_experiments.py](../../tools/scripts/run_kaggle_experiments.py).
