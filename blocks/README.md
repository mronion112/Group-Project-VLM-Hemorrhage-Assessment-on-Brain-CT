# Tài liệu các block

| Block | Phụ trách | Guide | Report / benchmark protocol |
|---|---|---|---|
| 1 — Dataset và chia tập | Chưa chỉ định | [Guide](block-01-dataset-split/Guide.md) | [Report](block-01-dataset-split/Report.md) |
| 2 — Preprocessing + Diffusion | Nguyễn Hoàng Anh | [Guide](block-02-preprocessing/Guide.md) | [Report](block-02-preprocessing/Report.md) |
| 3 — Deep Learning | Nguyễn Đình Hữu Minh, Vũ Minh Hoàng | [Guide](block-03-deep-learning/Guide.md) | [Report](block-03-deep-learning/Report.md) |
| 4 — Tính thể tích | Nguyễn Văn Đức, Nguyễn Hoàng Anh | [Guide](block-04-volume/Guide.md) | [Report](block-04-volume/Report.md) |
| 5 — VLM | Nguyễn Hoàng Minh | [Guide](block-05-vlm/Guide.md) | [Report](block-05-vlm/Report.md) |
| 6 — Feedback ledger | Nguyễn Tùng Sơn | [Placeholder](block-06-feedback-ledger/README.md) | Chưa có benchmark; chưa triển khai |

**CI/CD xuyên suốt:** Nguyễn Quang Vũ Hoàng — phụ trách, cố vấn và giám sát tích hợp; không thay owner kỹ thuật của các block.

## Gate CI cho code của block

Workflow `blocks` chỉ chạy cho block có `blocks/<block>/requirements-ci.txt`. Block chứa bất kỳ file `.py` nào mà thiếu file này sẽ làm job `discover` fail; block chỉ có tài liệu thì không cần. File này chứa dependency tối thiểu để lint và test, gồm `pytest` và `ruff`; dependency huấn luyện hoặc dữ liệu thật không đặt ở đây. Gate gồm:

- `ruff check blocks/<block>` với cấu hình chung `ruff.toml` ở gốc repo.
- `pytest blocks/<block>`.
- `python3 blocks/<block>/scripts/build_colab_notebook.py` rồi từ chối diff trong `blocks/<block>/` nếu block có script sinh notebook.
- Để chạy inference benchmark tự động, block cung cấp `blocks/<block>/scripts/run_benchmark.py` theo hợp đồng ở [infra/modal/README.md](../infra/modal/README.md).

Quy trình benchmark và run report ở [docs/BENCHMARK.md](../docs/BENCHMARK.md).
