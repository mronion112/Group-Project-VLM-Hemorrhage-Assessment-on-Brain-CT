# Block 3: Deep Learning (Phát hiện, Phân loại & Phân đoạn Xuất huyết Não 3D)

> **Trạng thái:** Đã hoàn thiện và tinh gọn theo quy trình 4 notebook tách biệt (`01 -> 02 / 03 / 03b`), chạy mượt trên cả **Kaggle (`GPU T4 x2` miễn phí)** và **Google Colab**, tuân thủ [Interface Contract v1.0](../../../docs/INTERFACE_CONTRACT.md).
> Báo cáo chính thức được tổng hợp tại [Report.md](../Report.md) (bản Word đầy đủ duy nhất cho nhóm: [docs/Report_Block3_Full.docx](../docs/Report_Block3_Full.docx)), bảng so sánh đa thuật toán tại [results/BENCHMARK_REPORT.md](../results/BENCHMARK_REPORT.md), danh mục trích dẫn tại [docs/CITATIONS.md](../docs/CITATIONS.md), và kho PDF bài báo gốc tại [docs/papers/README.md](../docs/papers/README.md).

---

## Cấu trúc thư mục Block 3

```text
blocks/block-03-deep-learning/
├── README.md                                  # Trang chỉ mục chính và hướng dẫn chạy nhanh
├── Guide.md                                   # Đặc tả nhiệm vụ của Block 3 trong hệ thống
├── Report.md                                  # Báo cáo kết quả thực nghiệm chính thức (Part 1 & Part 2)
├── requirements.txt                           # Thư viện Python cho kiểm thử cục bộ
│
├── notebooks/                                 # 4 Notebook duy nhất theo đúng thứ tự chạy
│   ├── 01_Block3_Data_Preprocessing.ipynb     # Bước 1 (chạy 1 lần): Tải BHSD, chia 134/28/30, cắt 3 cửa sổ -> .tar
│   ├── 02_Block3_Classification.ipynb         # Bước 2 (Phân loại): ResNet / DenseNet / ConvNeXt + Bi-GRU Stage 2
│   ├── 03_Block3_Segmentation.ipynb           # Bước 3a (Phân đoạn 2D/2.5D): SegResNetDS / UNet / AttentionUNet / SwinUNETR
│   └── 03b_Block3_Segmentation_3D.ipynb       # Bước 3b (Phân đoạn 3D): SegResNet 3D / SegResNetDS 3D / SwinUNETR 3D
│
├── scripts/                                   # Script sinh notebook, tự động chạy Kaggle CLI và tổng hợp benchmark
│   ├── build_01_data_prep_colab.py
│   ├── build_02_classification_colab.py
│   ├── build_03_segmentation_colab.py
│   ├── build_03b_segmentation_3d_colab.py
│   ├── run_kaggle_experiments.py              # Đẩy Kaggle luân phiên qua terminal & tải .zip kết quả
│   └── aggregate_benchmark_report.py          # Đọc các .zip -> sinh BENCHMARK_REPORT.md & đồng bộ Report.md
│
├── configs/                                   # Cấu hình phần cứng, siêu tham số và schema findings.json
├── manifests/                                 # Danh sách chia tập (splits/ 134/28/30), khảo sát (inventory/), label_map
├── src/                                       # Mã nguồn tiện ích, kiểm tra chia tập và xác thực findings.json
├── tests/                                     # Kiểm thử tự động (AST notebook, Kaggle CLI, benchmark, schema, splits)
├── docs/
│   ├── Report_Block3_Full.docx                # Bản Word báo cáo tổng hợp duy nhất của Block 3 (kèm hình & bảng)
│   ├── CITATIONS.md                           # Tổng hợp bài báo gốc và BibTeX
│   ├── explanations/                          # Các bài giải thích chi tiết từng khái niệm kỹ thuật có ví dụ số
│   └── papers/                                # Thư viện PDF bài báo khoa học gốc của hai đội vô địch & baselines
├── results/
│   ├── BENCHMARK_REPORT.md                    # Báo cáo so sánh hiệu năng đa thuật toán tự động
│   ├── experiments/                           # Nơi tập trung toàn bộ .zip kết quả (git-ignored cho *.zip)
│   └── latency/                               # Kết quả benchmark độ trễ CPU tham chiếu
└── data_raw/                                  # [Git-ignored] Dữ liệu MBH-Seg 2025 cục bộ để mở xem trên 3D Slicer
```

> **Hiểu dữ liệu và từng cột CSV:** Xem giải thích tiếng Việt ngắn gọn về BHSD vs MBH và 16 cột trong `splits/*.csv` tại [manifests/README.md](../manifests/README.md).

---

## Hướng dẫn chạy nhanh trên Kaggle (`GPU T4 x2`) & Google Colab

1. **Bước 1 - Chuẩn bị dữ liệu (chạy 1 lần duy nhất, không cần GPU):**
   - Mở [notebooks/01_Block3_Data_Preprocessing.ipynb](../notebooks/01_Block3_Data_Preprocessing.ipynb).
   - **Trên Kaggle:** Bật `Settings -> Internet -> On`, bấm **Save Version -> Save & Run All** để xuất ra `/kaggle/working/bhsd_processed_512.tar`.
   - **Trên Colab:** Mount Google Drive rồi bấm **Run all** để xuất `MyDrive/Block3_BHSD_Processed/bhsd_processed_512.tar`.
2. **Bước 2 - Thử nghiệm Phân loại ([02_Block3_Classification.ipynb](../notebooks/02_Block3_Classification.ipynb)):**
   - **Trên Kaggle:** Chọn `Accelerator = GPU T4 x2` (tránh P100), bật `Internet = On`, bấm **Add Input** gắn Output của Notebook 01 ở Bước 1, chỉnh `EXPERIMENT_NAME`, `BACKBONE`, `USE_STAGE2_SEQ` rồi **Run All**.
3. **Bước 3 - Thử nghiệm Phân đoạn 2D/2.5D ([03_Block3_Segmentation.ipynb](../notebooks/03_Block3_Segmentation.ipynb)) hoặc 3D ([03b_Block3_Segmentation_3D.ipynb](../notebooks/03b_Block3_Segmentation_3D.ipynb)):**
   - Dùng chung Input từ Bước 1, chọn `SLICE_MODE` (`2.5d` / `2d`), `ARCH` (`segresnetds`, `unet`, `attention_unet`, `swinunetr`) hoặc `ARCH_3D` (`segresnet3d`, `segresnetds3d`, `swinunetr3d`), chạy xong sẽ xuất trực tiếp ảnh 5 màu, biểu đồ, bảng CSV/JSON và file `.nii.gz` cho **3D Slicer** tại mục Output.

---

## Tự động hóa chạy luân phiên trên Kaggle qua Terminal & Tổng hợp Benchmark

Sau khi đặt Kaggle API token tại `~/.kaggle/kaggle.json`, hệ thống có thể tự động đẩy từng thử nghiệm luân phiên lên Kaggle, chờ hoàn tất, tải `.zip` về [results/experiments/README.md](../results/experiments/README.md), rồi tự động tổng hợp lại vào [results/BENCHMARK_REPORT.md](../results/BENCHMARK_REPORT.md) và [Report.md](../Report.md):

```bash
# Kiểm tra kết nối API Kaggle & xem danh sách 11 thử nghiệm cấu hình sẵn
python3 blocks/block-03-deep-learning/scripts/run_kaggle_experiments.py --check-auth
python3 blocks/block-03-deep-learning/scripts/run_kaggle_experiments.py --list

# Chạy thử dry-run (không đẩy lên Kaggle) hoặc chạy luân phiên theo nhóm (cls / seg2d / seg3d / all)
python3 blocks/block-03-deep-learning/scripts/run_kaggle_experiments.py --dry-run --suite all
python3 blocks/block-03-deep-learning/scripts/run_kaggle_experiments.py --suite cls --skip-existing

# Tổng hợp lại toàn bộ .zip hiện có trong results/experiments/ vào BENCHMARK_REPORT.md và Report.md
python3 blocks/block-03-deep-learning/scripts/aggregate_benchmark_report.py --sync-report
```

---

## Kiểm thử cục bộ (không cần GPU hay dữ liệu nặng)

Chạy tại thư mục `blocks/block-03-deep-learning/`:

```bash
python src/check_splits.py
python src/smoke_test.py --synthetic
python src/validate_output.py <duong_dan_findings.json>
```
