# Quy trình benchmark

Quy trình này áp dụng cho mọi block có kết quả đo: presence/subtype, segmentation, volume, VLM và latency. Mục tiêu là mọi con số trong Report đều truy được về một run đã đo bằng code, cùng split, cùng threshold và cùng môi trường chạy.

## Nguyên tắc

- Một run là một file JSON trong `benchmarks/runs/`; tên file trùng `run_id`.
- Chỉ số phải do code sinh ra. Bảng số chép tay hoặc in cứng trong notebook không được dùng làm kết quả.
- Run đã công bố là bất biến. Sửa sai bằng run mới có `supersedes`, không sửa file cũ.
- `test` chỉ dùng cho run cuối; chọn threshold và tinh chỉnh trên `validation`.
- Số của công trình khác không được trộn vào metric của dự án. Chúng chỉ xuất hiện trong `external_comparison` và phải trỏ tới registry.

## Split và đơn vị đánh giá

- Split theo bệnh nhân: `split.patient_level` phải là `true`; seed và file cấu hình split phải được ghi trong run.
- `evaluation.unit` là đơn vị của điểm presence/subtype. Run trên `test` bắt buộc `unit=case`; đánh giá mức lát chỉ hợp lệ cho run phát triển.
- `evaluation.aggregation` ghi cách gộp lát thành ca (`max`, `mean`, `any`, `none`). Không khai báo thì không được so sánh với run khác.
- Run trên `test` bắt buộc `thresholds_locked=true` và `thresholds_selected_on=validation`.
- Run `development=true` không được dùng split `test`.

## Metric bắt buộc

| Nhiệm vụ | Metric | Điều kiện báo cáo |
|---|---|---|
| Presence | AUROC, AUPRC, sensitivity, specificity, ngưỡng, `n_pos`, `n_neg`, CI 95% | Mức ca; ghi CI 95% khi khai báo, validator kiểm tra khoảng và giá trị |
| Subtype | sensitivity, specificity, F1 từng subtype, macro-F1, confusion matrix | Đủ 5 mã EDH, SDH, SAH, IPH, IVH; nêu rõ đồng mắc |
| Segmentation | Dice, HD95 (mm), lesion-wise sensitivity, ngưỡng, hậu xử lý, số ca dương | Mask tổng và subtype nếu có mask subtype |
| Detection | lesion-wise sensitivity, precision, FROC/mAP | Chỉ khi có ground truth không gian; nếu không, ghi `applicable=false` kèm lý do |
| Calibration | ECE, Brier, số bin | Theo từng subtype và ngưỡng đã khóa |
| Latency | s/volume, s/slice, batch, phần cứng, peak VRAM | Mỗi kiến trúc và độ phân giải; GPU bắt buộc ghi VRAM |

Slice-level score không thay thế kết luận mức ca. Nếu chỉ có nhãn cấp ca, không được báo Dice hay detection AP.

## Ngưỡng nghiệm thu tạm thời

Các ngưỡng dưới đây là mục tiêu nội bộ, **chưa phải tiêu chuẩn lâm sàng** và phải được owner block ký nhận trước khi mở test set. CI không chặn theo ngưỡng chất lượng; CI chỉ kiểm tra tính hợp lệ và provenance của run.

| Nhiệm vụ | Ngưỡng tạm thời |
|---|---|
| Presence | AUROC ≥ 0.92, sensitivity ≥ 0.90, specificity ≥ 0.90 |
| Subtype | macro-F1 ≥ 0.75; EDH và SDH có F1 ≥ 0.70 |
| Segmentation | Dice ≥ 0.65, HD95 ≤ 10 mm |
| Calibration | ECE ≤ 0.10 |
| Latency | CPU ≤ 5 s/volume; GPU T4 ≤ 1.5 s/volume và peak VRAM ≤ 4.5 GB |

## Run report

Schema: [benchmark_report.schema.json](../benchmarks/schema/benchmark_report.schema.json). Validator: [check_benchmark_reports.py](../scripts/check_benchmark_reports.py).

- `run_id` theo dạng `block<N>-<YYYYMMDD>-<slug>`, ví dụ `block3-20261130-champion-test`.
- `dataset` ghi dataset, release, split, số ca, ca loại trừ, tỉ lệ dương và phạm vi nhãn.
- `model` ghi version, `weights_hash`, `config_hash` dạng `sha256:<64 hex>`.
- `provenance` ghi commit, môi trường và lệnh chạy. Validator kiểm tra commit tồn tại và là tổ tiên của `HEAD` khi chạy với `--verify-git`.
- `status=partial` phải có `warnings`; `status=failed` phải có `errors`.
- Run thay thế run cũ dùng `supersedes`; run mới phải mới hơn và run cũ phải còn trong repo.

Chi tiết cách nộp run: [benchmarks/README.md](../benchmarks/README.md).

## So sánh với công trình ngoài

Registry: [external_reference.json](../benchmarks/baselines/external_reference.json).

- Mỗi entry có `citation_key`, nguồn `https://`, giá trị đã công bố và `protocol_differences` không rỗng.
- Run chỉ tham chiếu registry qua `external_comparison`; metric được tham chiếu phải có trong entry đó.
- Số của registry là chất liệu đối chiếu, không phải kết quả của dự án và không được dùng để lấp chỗ trống trong báo cáo.

## Gate CI

| Gate | Workflow | Nội dung |
|---|---|---|
| Hợp lệ run và registry | `benchmarks` | Schema, ràng buộc chéo, provenance, tham chiếu ngoài |
| Bất biến run | `benchmarks` | Từ chối sửa hoặc xoá file trong `benchmarks/runs/` trên pull request |
| Code Python của block | `blocks` | ruff, pytest và kiểm tra notebook sinh tự động cho từng block có `requirements-ci.txt` |
| Phát hành | `release` | Chạy toàn bộ gate rồi phát hành checksum artifact và run đã kiểm tra |
| Inference qua Modal | `benchmark-inference` | Thủ công; chạy inference rồi validate report, không tự commit |

Lệnh local:

~~~bash
python3 scripts/check_benchmark_reports.py
python3 scripts/check_benchmark_reports.py --run benchmarks/runs/block3-20261130-champion-test.json
python3 scripts/check_benchmark_reports.py --verify-git
python3 scripts/discover_block_ci.py
~~~

## Inference tự động trên Modal

Benchmark accuracy chỉ chạy inference, không huấn luyện. App [inference_app.py](../infra/modal/inference_app.py) mount Volume dữ liệu và weights, gọi runner của block, rồi trả run report cho CI kiểm định.

- Block cung cấp `blocks/<block>/scripts/run_benchmark.py` theo hợp đồng ở [infra/modal/README.md](../infra/modal/README.md).
- Workflow `benchmark-inference` (`workflow_dispatch`) chạy `modal run` với `--split`, `--gpu`, `--commit`; bước cuối chạy `check_benchmark_reports.py --run <report> --verify-git` và upload artifact. Report không được commit tự động.
- Dữ liệu và weights nằm trong Volume `ich-benchmark-data` và `ich-benchmark-weights`; workflow cần secret `MODAL_TOKEN_ID` và `MODAL_TOKEN_SECRET`.
- Mặc định CPU: 30 ca test khoảng 2–4 phút, dưới 0,01 USD mỗi run. T4 khoảng 0,03–0,05 USD mỗi run.
- Không dùng Modal để train. Modal Starter không HIPAA-compliant; chỉ dùng khi license/DUA của dataset cho phép xử lý trên cloud bên thứ ba.

## Bàn giao block

Một block được coi là có benchmark khi:

1. Artifact ca thật nằm trong `contract-cases/<case_id>/` và qua `check_case_artifacts.py`.
2. Có run report trong `benchmarks/runs/` qua validator, kèm commit chứa code sinh ra số đó.
3. Report của block trích `run_id`, không chép lại số từ nguồn khác.
4. `docs/INTEGRATION_STATUS.md` cập nhật trạng thái artifact, benchmark và owner sign-off.

Hiện chưa có run nào trong `benchmarks/runs/`; quy trình và gate đã sẵn sàng cho block đầu tiên bàn giao.
