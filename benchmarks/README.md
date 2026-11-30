# Benchmark

Kết quả đo của từng block được lưu thành run report JSON và kiểm tra tự động trong CI. Quy trình, metric và ngưỡng nghiệm thu ở [docs/BENCHMARK.md](../docs/BENCHMARK.md).

| Đường dẫn | Nội dung |
|---|---|
| `schema/benchmark_report.schema.json` | Cấu trúc một run report |
| `schema/external_reference.schema.json` | Cấu trúc registry đối chiếu bên ngoài |
| `runs/` | Run thật, một file cho một run |
| `baselines/external_reference.json` | Số đã công bố của công trình khác, không phải kết quả dự án |

## Nộp một run

1. Tạo file `runs/<run_id>.json` theo schema. `run_id` dạng `block<N>-<YYYYMMDD>-<slug>` và trùng tên file.
2. Ghi `model.weights_hash`, `model.config_hash`, `provenance.git_commit` của commit sinh ra kết quả.
3. Chạy `python3 scripts/check_benchmark_reports.py --run benchmarks/runs/<run_id>.json` tại local.
4. Mở pull request. CI kiểm tra schema, ràng buộc chéo, provenance và tính bất biến của run cũ.

Sửa số bằng run mới có `supersedes` trỏ tới `run_id` cũ; không sửa file đã công bố.
