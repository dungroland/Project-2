# HopeGait — Phát hiện Đóng băng Dáng đi (FoG) thời gian thực từ cảm biến IMU

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-TCN%20nhân%20quả-orange.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Kiểm%20thử-pytest-lightgrey.svg)](tests/)

> **Đồ án 2 (Project 2) — môn học máy / khoa học máy tính.** Phát hiện **Đóng băng dáng đi
> (Freezing of Gait — FoG)** theo thời gian thực từ một cảm biến IMU đeo ở thắt lưng, dùng
> mạng **TCN nhân quả** (Temporal Convolutional Network). Dữ liệu: Stanford NMBL.

> **Tuyên bố phạm vi:** Đây là đồ án nghiên cứu của sinh viên. **Không phải thiết bị y tế**,
> chưa được kiểm chứng lâm sàng. Không dùng cho các quyết định y tế quan trọng.

---

## 1. Bài toán

**FoG** là hiện tượng dáng đi đột ngột bị "đóng băng" — bệnh nhân không bước được dù muốn —
một triệu chứng đặc trưng của bệnh Parkinson và là nguyên nhân té ngã hàng đầu. Tín hiệu nhắc
(cueing) bên ngoài (âm thanh/rung theo nhịp) có thể giúp bệnh nhân thoát khỏi cơn. Mục tiêu:
xây một bộ phân loại **phát hiện cơn FoG ngay khi khởi phát (~1 giây)**, chạy được trên thiết
bị đeo, dưới ba ràng buộc:

- **Nhân quả (causal):** đầu ra tại thời điểm `t` chỉ phụ thuộc các mẫu tới `t` (không nhìn
  tương lai) — bắt buộc cho suy luận theo luồng (streaming).
- **Độ trễ thấp.**
- **Nhẹ:** đủ nhỏ để hướng tới triển khai trên vi điều khiển (MCU).

### Câu hỏi nghiên cứu của đồ án
> *Một mô hình học sâu (TCN nhân quả) có thực sự vượt trội so với các baseline cổ điển
> (Freeze Index, cây quyết định / hồi quy logistic) cho bài toán phát hiện FoG theo luồng,
> dưới đánh giá trung thực không rò rỉ dữ liệu (LOSO) hay không?*

Đây là trọng tâm "thiết kế giải pháp + đánh giá" của đồ án. Phần triển khai biên (lượng tử hóa
int8, xuất model cho MCU) được giữ trong mã nguồn nhưng nằm ngoài phạm vi trọng tâm — xem
[Hướng phát triển](#7-hướng-phát-triển).

---

## 2. Tổng quan giải pháp

Pipeline đầu-cuối từ mẫu IMU thô tới quyết định nhị phân cho logic tạo tín hiệu nhắc:

```
IMU thô (128 Hz, 6 kênh)
   │   ax, ay, az (gia tốc) + gx, gy, gz (con quay)
   ▼
1. Tiền xử lý DSP  (src/data_pipeline/preprocess.py, dsp.py)
   resample 128→64 Hz, lọc thông thấp 15 Hz, tách trọng lực (0.3 Hz):
   6 kênh thô  →  9 kênh mô hình (linear_acc + gravity + gyro)
   ▼
2. Chia cửa sổ + chia tập  (dataset.py)
   cửa sổ 128 mẫu = 2 s, chia LOSO, tăng cường xoay SO(3)
   ▼
3. TCN nhân quả  (src/models/tcn_model.py)
   đầu ra last-step (suy luận) + đầu ra dense (giám sát huấn luyện)
   ▼
4. Huấn luyện & chọn mô hình  (src/training/)
   focal loss, AdamW, EMA, chọn theo MCC
   ▼
5. Hậu xử lý  (src/inference/postprocess.py)
   làm mượt nhân quả + trễ hysteresis  →  quyết định FoG / không-FoG
```

Mỗi khâu đều **nhân quả**, nên đồ thị huấn luyện ngoại tuyến khớp với suy luận theo luồng.

### Vào / ra
| | |
|---|---|
| **Đầu vào thô** | 6 kênh @ 128 Hz từ IMU thắt lưng: `ax, ay, az` (m/s²) + `gx, gy, gz` (rad/s). Khớp bộ dữ liệu [Stanford NMBL](https://github.com/stanfordnmbl/imu-fog-detection). |
| **Đầu vào mô hình** | 9 kênh/bước thời gian: `linear_acc` (đã loại trọng lực) + `gravity` (gia tốc tần số thấp, mã hóa định hướng) + `gyro`. Cửa sổ 2 s = 128 mẫu @ 64 Hz. |
| **Đầu ra** | Xác suất FoG mỗi cửa sổ → quyết định nhị phân sau hậu xử lý. |

Việc mở rộng 6 → 9 kênh là một **phép tách DSP tất định**, không phải tăng cường dữ liệu:
bộ lọc Butterworth bậc 4 tại 0.3 Hz tách thành phần trọng lực gần-DC ra khỏi chuyển động.
Đưa cả hai vào mạng là một **thiên kiến quy nạp** (`gravity` mã hóa định hướng, `linear_acc`
mã hóa động lực dáng đi) — mạng không phải tự học phép tách này.

---

## 3. Vì sao chọn TCN nhân quả

| Tính chất | Chi tiết |
|---|---|
| Trường tiếp nhận | 61 mẫu ≈ 0.95 s @ 64 Hz — 4 khối, kênh `(32, 64, 96, 128)`, dilation `1/2/4/8` |
| Tính nhân quả | Đầu ra tại bước `t` không bao giờ phụ thuộc mẫu tương lai |
| Phù hợp triển khai | Khả thi cho suy luận theo luồng và xuất sang MCU |

Backbone được bổ sung ba khối thân thiện với suy luận theo luồng:
- **Layer Normalization theo từng bước thời gian** — thay BatchNorm để mạng nhân quả nghiêm
  ngặt và hoạt động giống nhau ở batch=1 (suy luận trực tiếp).
- **Squeeze-and-Excitation nhân quả** — tái cân kênh bằng trung bình *tích lũy* theo thời gian.
- **Stochastic Depth** trên nhánh residual — điều chuẩn mà không tốn thêm chi phí suy luận.

Cả hai đầu ra dùng **Focal Loss** để xử lý mất cân bằng lớp.

---

## 4. Chống rò rỉ dữ liệu (leakage)

| Kiểm soát | Cách làm |
|---|---|
| Chia LOSO | Chia nghiêm ngặt theo danh tính đối tượng thực (Leave-One-Subject-Out) |
| Val nội bộ | Đối tượng val chỉ chọn từ tập huấn luyện — không bao giờ từ fold test |
| Chọn ngưỡng | Youden-J trên tập val nội bộ, đóng băng trước khi chạm fold test |
| Scaler | `RobustScaler` chỉ fit trên dữ liệu huấn luyện; lưu kèm mô hình để dùng khi suy luận |

---

## 5. Cấu trúc mã nguồn

```
Project-2/
├── config/training_config.yaml   # ghi đè siêu tham số (tùy chọn)
├── data/processed/win_<W>/        # các cửa sổ đã tiền xử lý (đóng gói sẵn)
├── models/                        # checkpoint theo fold: models/win_<W>/
├── reports/                       # báo cáo, slide, bảng kết quả, hình EDA
├── scripts/                       # eda.py, smoke_train.py, launch_cloud.sh
├── src/
│   ├── config.py, main.py
│   ├── data_pipeline/             # preprocess.py, dsp.py, dataset.py
│   ├── models/                    # tcn_model.py, focal_loss.py
│   ├── training/                  # train.py, evaluate.py, ema.py
│   ├── inference/postprocess.py
│   ├── baselines/freeze_index_baseline.py
│   └── edge_conversion/           # (ngoài phạm vi trọng tâm — xem Hướng phát triển)
└── tests/                         # bộ kiểm thử pytest
```

---

## 6. Cài đặt & chạy nhanh

### Yêu cầu
- Python 3.11+ (đã chạy thử với Python 3.13)
- CPU là đủ cho cấu hình giảm quy mô của đồ án; GPU giúp chạy LOSO đầy đủ nhanh hơn.

```bash
# 1. Clone
git clone https://github.com/dungroland/Project-2.git
cd Project-2

# 2. Tạo môi trường ảo
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Cài PyTorch (CPU) rồi các phụ thuộc còn lại
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 4. Đặt PYTHONPATH (src/ là gốc package)
export PYTHONPATH=$(pwd)/src        # Windows: set PYTHONPATH=%cd%\src
```

### Chạy thực nghiệm (dùng dữ liệu mẫu đã đóng gói)

```bash
# Cấu hình giảm quy mô trên CPU
export HOPEGAIT_DEVICE=cpu HOPEGAIT_USE_AMP=false

# Phân tích dữ liệu (EDA) + baseline cổ điển
python scripts/eda.py
python src/baselines/freeze_index_baseline.py --window 128

# Huấn luyện LOSO (giảm số epoch cho CPU) rồi đánh giá
python src/training/train.py --window 128 --epochs 15 --quiet
python src/training/evaluate.py
```

Kết quả đánh giá ghi vào `models/evaluation_summary.json` và bảng theo từng đối tượng vào
`reports/results_table.md`.

### Kiểm tra nhanh (không cần dữ liệu thật)

```bash
python scripts/smoke_train.py      # "xanh" khi in ra "Smoke test OK."
pytest                             # chạy toàn bộ kiểm thử
```

---

## 7. Hướng phát triển

- **Triển khai biên (edge):** lượng tử hóa int8 + xuất `hopegait_int8.tflite` và header C cho
  vi điều khiển (mã đã có trong `src/edge_conversion/`, cần `requirements-edge.txt`).
- **Chạy LOSO đầy đủ trên GPU** (60 epoch, tất cả đối tượng) để có bảng kết quả hoàn chỉnh.
- Đo độ trễ, dung lượng bộ nhớ và chi phí tính toán trên MCU mục tiêu.

---

## 8. Tài liệu & nguồn dữ liệu

- **Báo cáo kỹ thuật:** [reports/bao-cao.md](reports/bao-cao.md)
- **Slide thuyết trình:** [reports/slide.md](reports/slide.md)
- **Bảng thuật ngữ Anh–Việt:** [reports/thuat-ngu.md](reports/thuat-ngu.md)

Dữ liệu: [Stanford NMBL IMU FoG Detection Repository](https://github.com/stanfordnmbl/imu-fog-detection)
(giấy phép BSD-3-Clause — xem [`DATA_LICENSE`](DATA_LICENSE)). Mọi công lao thu thập và công bố
dữ liệu thuộc về Phòng thí nghiệm Stanford Neuromuscular Biomechanics. Repo này đóng gói các
**cửa sổ đã tiền xử lý** dưới `data/processed/`; không phân phối lại dữ liệu thô.

### Tài liệu tham khảo chính
- Bai, Kolter & Koltun (2018), *TCN* — [arXiv:1803.01271](https://arxiv.org/abs/1803.01271)
- Hu, Shen & Sun (2018), *Squeeze-and-Excitation* — [arXiv:1709.01507](https://arxiv.org/abs/1709.01507)
- Lin và cộng sự (2017), *Focal Loss* — [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
- Loshchilov & Hutter (2019), *AdamW* — [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Chicco & Jurman (2020), *Ưu điểm của MCC* — [doi:10.1186/s12864-019-6413-7](https://doi.org/10.1186/s12864-019-6413-7)
- Bächlin và cộng sự (2010), *Freeze Index* cho phát hiện FoG.

---

## Giấy phép

Mã nguồn: MIT (xem `pyproject.toml`). Dữ liệu IMU thô (Stanford NMBL) tuân theo giấy phép
riêng — xem [`DATA_LICENSE`](DATA_LICENSE).
