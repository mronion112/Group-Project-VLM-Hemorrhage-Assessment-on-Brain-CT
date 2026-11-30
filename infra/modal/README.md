# Modal inference runner

Chạy inference benchmark của một block trên Modal và trả về `benchmark_run.json` để CI kiểm định. Không dùng Modal để huấn luyện.

| Đường dẫn | Nội dung |
|---|---|
| `inference_app.py` | App Modal: image theo `requirements-ci.txt` của block, mount Volume dữ liệu và weights |
| `requirements.txt` | Pin Modal client cho workflow |

## Hợp đồng phía block

Block muốn chạy inference phải có `blocks/<block>/scripts/run_benchmark.py` với các tham số:

```text
--split {test,validation}
--data-root <thư mục dữ liệu>
--weights-dir <thư mục weights>
--output-dir <thư mục ghi report>
--commit <git sha>
```

Runner ghi đúng một file `<run_id>.json` theo [benchmark_report.schema.json](../../benchmarks/schema/benchmark_report.schema.json) vào `--output-dir`, dùng `run_id` làm tên file. Không ghi dữ liệu bệnh nhân hay mask ra ngoài Volume.

## Chuẩn bị

```bash
modal volume create ich-benchmark-data
modal volume create ich-benchmark-weights
modal volume put ich-benchmark-data /path/to/dataset /dataset
modal volume put ich-benchmark-weights /path/to/checkpoints /block3
```

Đặt `MODAL_TOKEN_ID` và `MODAL_TOKEN_SECRET` trong repository secrets. Dữ liệu và weights chỉ nằm trong Volume, không đi vào image hay artifact.

## Chạy

```bash
BENCHMARK_BLOCK=block-03-deep-learning modal run infra/modal/inference_app.py \
  --block block-03-deep-learning --split test --gpu cpu --output benchmark-run
```

Workflow `benchmark-inference` chạy cùng lệnh, sau đó validate report và upload artifact; việc commit report vào `benchmarks/runs/` do người phụ trách thực hiện.

## Giới hạn

- Modal Starter không HIPAA-compliant; chỉ dùng khi license/DUA của dataset cho phép xử lý trên cloud bên thứ ba.
- Không chạy train trên Modal; train nằm ngoài phạm vi app này.
- Kết quả chỉ có giá trị khi report qua `scripts/check_benchmark_reports.py`.
