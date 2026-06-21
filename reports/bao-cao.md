# Báo cáo kỹ thuật — Phát hiện Đóng băng Dáng đi (FoG) thời gian thực từ cảm biến IMU bằng mạng TCN nhân quả

> **Đồ án 2 (Project 2)** — môn học máy / khoa học máy tính. Dữ liệu: Stanford NMBL IMU FoG.
> *Không phải thiết bị y tế.* Số liệu trong báo cáo là kết quả tự chạy trên **cấu hình giảm
> quy mô (CPU)** dùng dữ liệu mẫu đã đóng gói trong repo — xem [Mục 5](#5-thử-nghiệm--kết-quả)
> để biết cấu hình chính xác.

---

## Mục lục
1. [Mở đầu](#1-mở-đầu)
2. [Phân tích bài toán](#2-phân-tích-bài-toán)
3. [Thiết kế giải pháp](#3-thiết-kế-giải-pháp)
4. [Triển khai](#4-triển-khai)
5. [Thử nghiệm & kết quả](#5-thử-nghiệm--kết-quả)
6. [Đánh giá & bàn luận](#6-đánh-giá--bàn-luận)
7. [Kết luận & hướng phát triển](#7-kết-luận--hướng-phát-triển)
8. [Tài liệu tham khảo](#8-tài-liệu-tham-khảo)

---

## 1. Mở đầu

### 1.1 Bối cảnh lâm sàng
**Đóng băng dáng đi (Freezing of Gait — FoG)** là hiện tượng dáng đi đột ngột bị "đóng băng":
bệnh nhân cảm thấy bàn chân như "dính chặt xuống sàn" dù vẫn muốn bước đi. Đây là một triệu
chứng đặc trưng của bệnh Parkinson và là một trong những nguyên nhân té ngã hàng đầu. Mỗi cơn
FoG kéo dài từ dưới 1 giây đến hàng chục giây, và quan trọng là **đáp ứng với tín hiệu nhắc
(cueing) bên ngoài** — âm thanh hoặc rung theo nhịp giúp bệnh nhân "phá băng" và bước tiếp.

Điều này mở ra một hướng can thiệp bằng **thiết bị đeo**: nếu phát hiện được cơn FoG ngay khi
khởi phát (trong khoảng ~1 giây) và phát tín hiệu nhắc, ta có thể giảm nguy cơ té ngã.

### 1.2 Mục tiêu & phạm vi đồ án
Xây dựng và đánh giá một bộ phân loại phát hiện FoG **theo thời gian thực** từ một cảm biến
IMU đặt ở thắt lưng, dưới ba ràng buộc của bài toán thiết bị đeo: **nhân quả**, **độ trễ thấp**,
và **nhẹ** (hướng tới vi điều khiển).

Phạm vi trọng tâm của đồ án là **lõi học máy**: phân tích bài toán → tiền xử lý tín hiệu (DSP)
→ mô hình TCN nhân quả + các baseline → đánh giá LOSO trung thực. Phần triển khai biên (lượng
tử hóa int8, xuất cho MCU) được giữ trong mã nguồn nhưng đưa vào *Hướng phát triển*.

### 1.3 Câu hỏi nghiên cứu
> *Một mô hình học sâu (TCN nhân quả) có thực sự vượt trội các baseline cổ điển (Chỉ số đóng
> băng Freeze Index, cây quyết định, hồi quy logistic) cho bài toán phát hiện FoG theo luồng,
> dưới đánh giá kiểm định chéo trung thực không rò rỉ dữ liệu (Leave-One-Subject-Out) hay không?*

Trả lời câu hỏi này — bằng một thiết kế thí nghiệm so sánh công bằng và một đánh giá trung
thực — là đóng góp chính của đồ án.

---

## 2. Phân tích bài toán

### 2.1 Phát biểu bài toán
- **Đầu vào thô:** 6 kênh @ 128 Hz từ IMU thắt lưng — gia tốc kế `ax, ay, az` (m/s²) và con
  quay hồi chuyển `gx, gy, gz` (rad/s).
- **Đầu ra:** với mỗi cửa sổ thời gian, một xác suất *cửa sổ này thuộc trạng thái FoG*, sau đó
  được hậu xử lý thành quyết định nhị phân (FoG / không-FoG) để điều khiển logic tạo tín hiệu nhắc.
- **Bản chất:** phân loại nhị phân chuỗi thời gian, **mất cân bằng** (FoG là thiểu số) và phải
  **nhân quả** (chỉ dùng quá khứ).

### 2.2 Ràng buộc
| Ràng buộc | Hệ quả thiết kế |
|---|---|
| Nhân quả | Mọi khâu (lọc, mô hình, hậu xử lý) chỉ dùng mẫu tới thời điểm `t` |
| Độ trễ thấp | Cửa sổ ngắn (2 s) + đầu ra "last-step" cho mỗi cửa sổ |
| Nhẹ (MCU) | Mô hình nhỏ (~vài trăm KB), không phụ thuộc thống kê theo batch |

### 2.3 Đặc tả dữ liệu (Stanford NMBL)
Bộ dữ liệu gốc mang nhiều IMU đeo trên cơ thể; đồ án chỉ dùng **cảm biến thắt lưng**. Các đặc
điểm then chốt ảnh hưởng tới thiết kế đánh giá:

- **Mất cân bằng lớp:** tỷ lệ cửa sổ FoG thấp (xem [Mục 5.1](#51-eda-phân-tích-dữ-liệu)) →
  cần hàm mất mát chịu được mất cân bằng và chỉ số đánh giá phù hợp (MCC), không dùng accuracy.
- **Khác biệt giữa các đối tượng:** tỷ lệ FoG dao động mạnh giữa các bệnh nhân → một mô hình
  tốt trên người này có thể kém trên người khác. Bắt buộc đánh giá **LOSO** (mỗi lần giữ lại
  một đối tượng làm test) để đo khả năng tổng quát hóa sang người *chưa từng thấy*.
- **Nguy cơ rò rỉ dữ liệu:** nếu các bản ghi của cùng một người rơi vào cả tập train lẫn test,
  kết quả sẽ bị thổi phồng. Danh tính đối tượng lấy từ cột `subject_ID`, không từ tên file.

---

## 3. Thiết kế giải pháp

### 3.1 Tiền xử lý tín hiệu (DSP): từ 6 kênh thô đến 9 kênh mô hình
1. **Lấy mẫu lại (resample) 128 → 64 Hz** trên lưới thời gian đều, kèm **lọc chống chồng phổ**
   (anti-alias) 15 Hz áp *trước* khi hạ tần số để tránh aliasing nội dung tần số cao vào dải
   tần của FoG.
2. **Tách trọng lực:** bộ lọc thông thấp Butterworth bậc 4 tại 0.3 Hz tách thành phần trọng
   lực gần-DC ra khỏi chuyển động:
   `gravity = lowpass(acc, 0.3 Hz)`, `linear_acc = acc − gravity`.
3. **Chuẩn hóa hướng gắn cảm biến:** xoay mỗi bản ghi sao cho trọng lực trung bình về một trục
   chuẩn, loại bỏ độ nghiêng do cách gắn khác nhau giữa các lần khám (nếu không sẽ rò rỉ qua
   các kênh trọng lực và phá vỡ fold LOSO).

Kết quả: **9 kênh/bước thời gian** = `linear_acc(xyz)` + `gravity(xyz)` + `gyro(xyz)`. Đây là
một **thiên kiến quy nạp** có chủ đích: `gravity` mã hóa định hướng, `linear_acc` mã hóa động
lực dáng đi — mạng không phải tự học phép tách này. Phép mở rộng 6→9 là *tất định*, không thêm
thông tin mới.

### 3.2 Kiến trúc mô hình: TCN nhân quả
Mạng tích chập thời gian (TCN) nhân quả với 4 khối, kênh `(32, 64, 96, 128)`, kernel 3 và
dilation theo cấp số nhân `1/2/4/8` → **trường tiếp nhận 61 mẫu ≈ 0.95 s** tại 64 Hz. Các thành
phần được chọn để vừa nhân quả vừa thân thiện suy luận theo luồng:

| Thành phần | Vai trò |
|---|---|
| Tích chập giãn nở nhân quả + cắt đệm (Chomp) | Trường tiếp nhận lớn, không rò rỉ tương lai |
| Layer Normalization theo từng bước thời gian | Thay BatchNorm; hoạt động giống nhau ở batch=1 |
| Squeeze-and-Excitation nhân quả (trung bình tích lũy) | Tái cân kênh mà vẫn nhân quả |
| Stochastic Depth trên nhánh residual | Điều chuẩn, không tốn chi phí suy luận |

**Hai đầu ra:** đầu ra *last-step* (dùng khi triển khai) và đầu ra *dense* theo từng bước thời
gian (chỉ dùng khi huấn luyện, cho tín hiệu giám sát dày đặc hơn). Cả hai dùng **focal loss**
để xử lý mất cân bằng; tổng mất mát = mất mát last-step + `dense_loss_weight` × mất mát dense.

### 3.3 Huấn luyện & chọn mô hình
- **Bộ tối ưu:** AdamW; **trung bình động hàm mũ (EMA)** của trọng số dùng cho kiểm định và
  lưu checkpoint (làm mượt đường cong, đóng vai trò điều chuẩn rẻ).
- **Tiêu chí chọn epoch tốt nhất:** **MCC** trên tập val nội bộ (cực tiểu focal không trùng cực
  đại MCC trên dữ liệu mất cân bằng).
- **Tăng cường dữ liệu:** xoay SO(3) ngẫu nhiên (trong không gian vật lý, *trước* khi co giãn),
  gain theo kênh, dịch thời gian, jitter.

### 3.4 Chống rò rỉ dữ liệu (điểm nhấn về tính trung thực)
| Kiểm soát | Cách làm |
|---|---|
| Chia LOSO | Theo `subject_ID` thực, không theo tên file |
| Val nội bộ | Chọn từ tập train, không bao giờ từ fold test |
| Chọn ngưỡng | Youden-J trên val nội bộ, **đóng băng** trước khi chạm test |
| Scaler | `RobustScaler` chỉ fit trên train, lưu kèm mô hình |

### 3.5 Hậu xử lý (theo luồng, nhân quả)
1. **Làm mượt:** trung bình trượt boxcar nhân quả trên xác suất gần đây.
2. **Quyết định:** mạch trễ (hysteresis) kiểu Schmitt trigger **bất đối xứng** quanh ngưỡng của
   fold — vào FoG tại `threshold`, chỉ ra khi xác suất rớt dưới `threshold − band`. Cách này khử
   rung nhiễu chập chờn quanh ngưỡng mà không làm sụp các fold tỷ lệ thấp (xem
   [Nhật ký quyết định](decision_log.md)).

### 3.6 Baseline để so sánh (trả lời câu hỏi nghiên cứu)
Trên **cùng giao thức LOSO** (scaler fit trên train, ngưỡng Youden-J trên val nội bộ):
1. **Ngưỡng Freeze Index** (Bächlin 2010): một giá trị FI vô hướng/cửa sổ.
2. **ML nông** — hồi quy logistic và cây quyết định trên đặc trưng thủ công (FI + công suất dải
   STFT + mean/std/energy theo kênh).

So sánh công bằng này cho phép định lượng *phần giá trị tăng thêm* của mô hình học sâu.

---

## 4. Triển khai

### 4.1 Cấu trúc mã nguồn
`src/data_pipeline/` (tiền xử lý, DSP, dataset/LOSO) · `src/models/` (TCN, focal loss) ·
`src/training/` (huấn luyện, đánh giá, EMA) · `src/inference/` (hậu xử lý) · `src/baselines/`
(baseline cổ điển) · `scripts/` (EDA, smoke test). Cấu hình theo thứ tự ưu tiên: biến môi
trường `HOPEGAIT_*` > `config/training_config.yaml` > mặc định trong `src/config.py`.

### 4.2 Môi trường & cách chạy
Python 3.11+ (đã chạy với 3.13), PyTorch (CPU là đủ cho cấu hình giảm quy mô). Chi tiết lệnh
xem [README](../README.md) hoặc [Mục 5.2](#52-thiết-lập-thí-nghiệm).

---

## 5. Thử nghiệm & kết quả

> *Phần này được điền bằng số liệu thật sau khi chạy thực nghiệm.*

### 5.1 EDA (phân tích dữ liệu)

Trên các cửa sổ đã tiền xử lý (`win_128`, 2 s @ 64 Hz):

| Chỉ tiêu | Giá trị |
|---|---|
| Số đối tượng | 7 |
| Số cửa sổ | 4 996 |
| Tỷ lệ FoG tổng thể | **26.08%** (mất cân bằng) |
| Số cơn (episode) FoG | 206 |
| Độ dài cơn (s) | trung vị **4.0**, trung bình 6.3, lớn nhất 128.0 |

**Mất cân bằng & khác biệt giữa các đối tượng** — hai đặc điểm chi phối thiết kế đánh giá:

| Đối tượng | Số cửa sổ | FoG % |
|---|---|---|
| 1 | 646 | 21.1% |
| 2 | 544 | 18.4% |
| 3 | 813 | 27.8% |
| 4 | 779 | **62.9%** |
| 5 | 732 | 12.2% |
| 6 | 799 | **5.8%** |
| 7 | 683 | 31.6% |

Tỷ lệ FoG dao động từ **5.8%** (đối tượng 6) đến **62.9%** (đối tượng 4) — chênh hơn 10 lần.
Đây chính là lý do bắt buộc dùng **LOSO** (đo tổng quát hóa sang người chưa thấy) và **trọng
số lớp suy theo từng fold**, đồng thời dùng **MCC** thay cho accuracy. Cơn FoG có trung vị ~4 s,
nên việc làm mượt dài hơn 4 s ở khâu hậu xử lý sẽ xóa mất các cơn ngắn (xác nhận qua đợt quét
hậu xử lý ở Mục 5.3).

Hình minh họa (sinh bởi `scripts/eda.py`, lưu ở `reports/figures/`):
`class_balance_win128.png`, `per_subject_prevalence_win128.png`, `episode_lengths_win128.png`.

### 5.2 Thiết lập thí nghiệm
- **Dữ liệu:** các cửa sổ đã tiền xử lý `data/processed/win_128/` đóng gói sẵn (cửa sổ 2 s @ 64 Hz).
- **Giao thức:** LOSO (mỗi đối tượng giữ lại làm test một lần).
- **Cấu hình giảm quy mô (CPU):** thiết bị `cpu`, tắt AMP, **15 epoch**/fold (so với 60 epoch ở
  cấu hình GPU đầy đủ), kiến trúc giữ nguyên `(32, 64, 96, 128)`. Nêu rõ để minh bạch: đây là
  cấu hình minh họa khả thi trên CPU, không phải cấu hình tối ưu.

### 5.3 Kết quả so sánh: baseline vs TCN

Tất cả đều dưới **cùng giao thức LOSO** (7 fold), chỉ số chính là **MCC trung bình ± độ lệch
chuẩn theo từng đối tượng** tại ngưỡng vận hành đã đóng băng trên val nội bộ:

| Mô hình | LOSO MCC (mean ± std) | Ghi chú |
|---|---|---|
| Freeze Index (ngưỡng đơn) | +0.022 ± 0.096 | Gần mức ngẫu nhiên |
| Cây quyết định | +0.169 ± 0.131 | |
| **Hồi quy logistic** | **+0.218 ± 0.129** | **Baseline tốt nhất** |
| TCN nhân quả (ngưỡng fold) | +0.158 ± 0.080 | 15 epoch, CPU |
| TCN nhân quả (sau hậu xử lý) | +0.113 ± 0.068 | |

Chỉ số độc lập ngưỡng của TCN: **ROC-AUC 0.654**, **PR-AUC 0.372** (so với mức ngẫu nhiên
ROC-AUC 0.5, PR-AUC ≈ 0.26 = tỷ lệ FoG).

**Nhận xét quan trọng (trung thực):** ở cấu hình **giảm quy mô 15 epoch trên CPU**, TCN vượt
xa Freeze Index và ngang ngửa cây quyết định, **nhưng chưa vượt được hồi quy logistic**. Mô
hình học sâu *đang học* (ROC-AUC 0.654 > 0.5) song chưa hội tụ đủ ở 15 epoch — bàn luận ở
[Mục 6](#6-đánh-giá--bàn-luận).

#### Quét hậu xử lý (không huấn luyện lại)
MCC pp trung bình theo đối tượng trên lưới (làm mượt × band hysteresis):

| smooth \ band | 0.00 | 0.05 | 0.10 |
|---|---|---|---|
| 1 | **+0.158** | +0.113 | +0.113 |
| 3 | +0.144 | +0.101 | +0.103 |
| 5 | +0.128 | +0.098 | +0.095 |

Làm mượt dài hơn (sw=3, 5) **làm giảm** MCC vì xóa các cơn ngắn (~4 s) — đúng như dự đoán từ
EDA. Cấu hình tốt nhất là không làm mượt (sw=1).

### 5.4 Kết quả LOSO theo từng đối tượng (TCN)

Điểm vận hành sau hậu xử lý. Tổng hợp: **MCC pp +0.113 ± 0.068**; mức gộp @0.5: độ nhạy 85.2%,
độ đặc hiệu 33.1%, F1 0.455, MCC +0.178.

| Đối tượng | MCC (fold-thr) | MCC (pp) | Độ nhạy (pp) | Độ đặc hiệu (pp) | Số cơn | Phát hiện | FA/giờ |
|---|---|---|---|---|---|---|---|
| 1 | +0.228 | +0.139 | 47.8% | 68.4% | 31 | 64.5% | 35.29 |
| 2 | +0.114 | +0.077 | 100.0% | 3.2% | 9 | 100.0% | 24.32 |
| 3 | +0.141 | +0.110 | 94.7% | 12.9% | 38 | 94.7% | 55.20 |
| 4 | +0.307 | +0.200 | 100.0% | 6.2% | 48 | 100.0% | 0.00 |
| 5 | +0.174 | +0.205 | 100.0% | 26.6% | 18 | 100.0% | 83.98 |
| 6 | +0.077 | +0.031 | 97.8% | 5.0% | 19 | 100.0% | 23.90 |
| 7 | +0.067 | +0.026 | 69.4% | 33.2% | 43 | 72.1% | 15.42 |

**Chỉ số mức sự kiện (tổng hợp):** 206 cơn, **phát hiện 87.9%**, độ trễ phát hiện trung bình
**0.17 s**, **38.0 báo động giả/giờ**. Mô hình ở cấu hình này thiên về **độ nhạy cao, độ đặc
hiệu thấp** — bắt được hầu hết cơn nhưng nhiều báo động giả, phù hợp với việc chưa hội tụ đủ.

---

## 6. Đánh giá & bàn luận

### 6.0 Trả lời câu hỏi nghiên cứu
> *TCN nhân quả có vượt baseline cổ điển không?*

Ở cấu hình thực nghiệm của đồ án (**15 epoch, CPU**), câu trả lời là **chưa**: TCN
(MCC +0.158) vượt rõ Freeze Index (+0.022) và tương đương cây quyết định (+0.169), nhưng
**thấp hơn hồi quy logistic (+0.218)**. Tuy nhiên đây là một kết luận *có điều kiện*, không
phải bằng chứng rằng TCN kém hơn về bản chất:

- ROC-AUC 0.654 cho thấy mô hình **đã học được tín hiệu** (trên mức ngẫu nhiên 0.5), chỉ là
  chưa hội tụ ở 15 epoch.
- Nhật ký quyết định ([decision_log.md](decision_log.md)) ghi nhận: ở cấu hình **đầy đủ
  (EMA 0.99, 60 epoch, GPU)** một thử nghiệm một-fold đã nâng val MCC từ 0.178 → 0.22 và còn
  tăng — tức TCN có tiềm năng vượt baseline khi được huấn luyện đủ.
- Baseline cổ điển (đặc trưng thủ công + ML nông) **hội tụ tức thì** nên đạt mức tốt ngay; còn
  mạng sâu cần ngân sách huấn luyện lớn hơn — đó chính là đánh đổi mà đồ án làm rõ.

Vì vậy, đóng góp của đồ án không nằm ở việc "thắng" baseline bằng mọi giá, mà ở việc **thiết
lập một quy trình so sánh công bằng, trung thực** và chỉ ra rõ điều kiện để mô hình sâu có lợi.

### 6.1 Vì sao dùng MCC thay vì accuracy
Trên dữ liệu mất cân bằng, một bộ phân loại "luôn đoán không-FoG" đạt accuracy rất cao nhưng vô
dụng. **Hệ số tương quan Matthews (MCC)** chỉ cao khi mô hình đúng trên *cả hai* lớp, nên là
tiêu chí chọn mô hình và so sánh chính của đồ án (cùng ROC-AUC/PR-AUC độc lập ngưỡng).

### 6.2 Tính trung thực của đánh giá
Hai bài học về tính trung thực đã được tích hợp: (1) **báo cáo trung bình MCC theo từng đối
tượng**, không phải MCC gộp theo tỷ lệ (việc gộp che giấu các fold yếu); (2) hysteresis **bất
đối xứng** để không làm sụp các fold tỷ lệ thấp. Chi tiết trong [Nhật ký quyết định](decision_log.md).

### 6.3 Hạn chế
- Cấu hình **giảm quy mô trên CPU (15 epoch)** chưa cho mô hình hội tụ đầy đủ; số liệu mang tính
  minh họa cho quy trình, không phải hiệu năng tối đa.
- Số đối tượng nhỏ → phương sai LOSO lớn; một đối tượng bất thường ảnh hưởng mạnh trung bình.
- Chỉ dùng một cảm biến thắt lưng; chưa khảo sát đa cảm biến.

---

## 7. Kết luận & hướng phát triển

**Kết luận.** Đồ án đã (1) phân tích bài toán FoG và các ràng buộc thiết bị đeo, (2) thiết kế
một pipeline đầy đủ DSP → TCN nhân quả → hậu xử lý với cơ chế chống rò rỉ LOSO chặt chẽ, và
(3) triển khai, chạy thực nghiệm so sánh TCN với các baseline cổ điển dưới đánh giá trung thực.
Kết luận về câu hỏi nghiên cứu được rút ra ở [Mục 6](#6-đánh-giá--bàn-luận) dựa trên số liệu thật.

**Hướng phát triển.**
- **Chạy LOSO đầy đủ trên GPU** (EMA 0.99, 60 epoch) để có hiệu năng và bảng kết quả hoàn chỉnh.
- **Triển khai biên:** lượng tử hóa int8 + xuất TFLite/header C cho MCU; đo độ chênh độ chính
  xác int8-vs-fp32 (mã đã có trong `src/edge_conversion/`).
- Đo độ trễ, bộ nhớ, chi phí tính toán trên vi điều khiển mục tiêu; mở rộng sang đa cảm biến.

---

## 8. Tài liệu tham khảo
- Bai, Kolter & Koltun (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* (TCN). [arXiv:1803.01271](https://arxiv.org/abs/1803.01271)
- Hu, Shen & Sun (2018). *Squeeze-and-Excitation Networks*. [arXiv:1709.01507](https://arxiv.org/abs/1709.01507)
- Ba, Kiros & Hinton (2016). *Layer Normalization*. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
- Huang và cộng sự (2016). *Deep Networks with Stochastic Depth*. [arXiv:1603.09382](https://arxiv.org/abs/1603.09382)
- Lin và cộng sự (2017). *Focal Loss for Dense Object Detection*. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
- Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization* (AdamW). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Chicco & Jurman (2020). *The advantages of the Matthews correlation coefficient (MCC)…*. [doi:10.1186/s12864-019-6413-7](https://doi.org/10.1186/s12864-019-6413-7)
- Bächlin và cộng sự (2010). *Wearable assistant for Parkinson's disease patients with the freezing of gait symptom* (Freeze Index).
- Stanford NMBL. *IMU FoG Detection Repository*. https://github.com/stanfordnmbl/imu-fog-detection
