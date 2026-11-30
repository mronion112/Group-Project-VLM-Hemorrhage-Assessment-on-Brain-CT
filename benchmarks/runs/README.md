# Run reports

Thư mục này chứa run benchmark thật của các block. Mỗi run là một file `<run_id>.json` theo [benchmark_report.schema.json](../schema/benchmark_report.schema.json).

- Không đặt fixture, dữ liệu tổng hợp hay bản nháp. Fixture của validator nằm trong `tests/benchmarks/fixtures/`.
- File đã công bố là bất biến; CI từ chối sửa hoặc xoá trên pull request. Dùng run mới với `supersedes`.
- Run phải chỉ rõ split, số ca, threshold đã khóa, môi trường và commit sinh ra kết quả.
- Không đặt dữ liệu bệnh nhân, mask, ảnh hay đường dẫn nội bộ trong run report.

Danh sách run hiện có:

Chưa có run nào.
