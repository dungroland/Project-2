# HopeGait — Danh mục kiểm tra triển khai

Bằng chứng quá trình cho sản phẩm bàn giao của môn học. Các mục đã hoàn tất được tích; các mục
phụ thuộc lần chạy kèm theo lệnh tương ứng. Bám theo 3 yêu cầu của Project 2.

## Giai đoạn 1 — Phân tích bài toán
- [x] A1 — Script EDA → hình + tóm tắt (`scripts/eda.py`)
- [x] A2 — Baseline LOSO Freeze-Index + ML nông (`src/baselines/freeze_index_baseline.py`)
- [x] A1/A2 chạy trên dữ liệu mẫu → `reports/eda_summary.md`, `models/baseline_summary.json`

## Giai đoạn 2 — Thiết kế giải pháp (các sửa lỗi đúng đắn, mỗi sửa kèm một test)
- [x] B1 — tăng cường trong không gian vật lý trước khi co giãn (`FoGDataset`)
- [x] B2 — RNG tăng cường có gieo hạt + khởi tạo theo từng worker
- [x] B3 — hậu xử lý & chỉ số sự kiện theo từng bản ghi
- [x] B4 — trọng số lớp focal-loss suy từ tỷ lệ FoG của fold
- [x] B5 — trung bình ± độ lệch chuẩn theo từng đối tượng + `results_table.md`

## Giai đoạn 3 — Triển khai / thử nghiệm
- [x] C1 — Chạy được trên CPU (cấu hình giảm quy mô) và trên GPU Colab (`notebooks/colab_runner.ipynb`)
- [x] C2 — Chạy LOSO trên dữ liệu mẫu (CPU) → bảng theo từng đối tượng + hình
- [ ] (Hướng phát triển) Chạy LOSO đầy đủ với EMA 0.99 + 60 epoch trên GPU
- [ ] (Hướng phát triển) Độ chênh int8 vs fp32 (`src/edge_conversion/evaluate_tflite.py`) → `models/int8_delta.json`

## Sản phẩm bàn giao
- [x] Báo cáo kỹ thuật (`reports/bao-cao.md`)
- [x] Slide thuyết trình (`reports/slide.md`)
- [x] Nhật ký quyết định (`reports/decision_log.md`)
- [x] Bảng thuật ngữ Anh–Việt (`reports/thuat-ngu.md`)
- [ ] Mốc kiểm tra với giảng viên theo từng giai đoạn (ký duyệt)

## Lệnh chạy
```bash
pytest                                          # kiểm thử đơn vị (toàn bộ xanh)
python scripts/eda.py                           # hình giai đoạn 1
python src/baselines/freeze_index_baseline.py   # baseline giai đoạn 1
python src/training/train.py --window 128 --epochs 15 --quiet   # huấn luyện LOSO (CPU)
python src/training/evaluate.py                 # đánh giá → bảng kết quả
```
