# HopeGait — Nhật ký quyết định

Ghi chép có ngày tháng về các quyết định thiết kế và lý do của chúng. Đây là bằng chứng quá
trình cho yêu cầu của môn học (phân tích → thiết kế → đánh giá). Mới nhất ở trên.

---

## 2026-06-20 — Chốt phạm vi "Project 2": tập trung lõi ML

**Quyết định:** Định hình lại đồ án quanh câu hỏi nghiên cứu *"TCN nhân quả có vượt baseline
cổ điển cho phát hiện FoG dưới đánh giá LOSO không rò rỉ hay không?"*. Trọng tâm gồm: phân
tích bài toán/dữ liệu, thiết kế pipeline DSP + TCN, và đánh giá LOSO trung thực. Thực nghiệm
chạy **giảm quy mô trên CPU** dùng dữ liệu mẫu đã đóng gói.

**Vì sao:** Project 2 cần ba phần (phân tích & thiết kế giải pháp → triển khai/thử nghiệm →
báo cáo + thuyết trình + đánh giá) với kết quả tự tạo, trung thực và bảo vệ được. Toàn bộ
pipeline edge/MCU vượt quá tầm một đồ án ở mức này.

**Ranh giới phạm vi:** triển khai biên (lượng tử hóa int8, xuất MCU), chạy LOSO đầy đủ trên
GPU, và bộ dữ liệu thứ hai được **chủ đích đưa vào "Hướng phát triển"** — nêu rõ để ranh giới
là có chủ ý, không phải thiếu sót.

---

## 2026-06-18 — Hậu xử lý làm sụp các fold tỷ lệ thấp; chuyển hysteresis sang bất đối xứng

**Phát hiện:** Lần chạy LOSO tốt đầu tiên (EMA 0.99) cho MCC gộp sau hậu xử lý +0.337 nhưng
trung bình theo từng đối tượng chỉ +0.071 (so với +0.204 tại ngưỡng fold). Các đối tượng 2/5/6
rớt về MCC 0.000 / độ nhạy 0% sau hậu xử lý.

**Nguyên nhân:** hysteresis "kẹp đối xứng" quanh điểm vận hành (`high = threshold + band/2`),
nên ngưỡng vào *khắt khe hơn* chính ngưỡng. Các fold tỷ lệ thấp có xác suất đã làm mượt không
bao giờ đạt `threshold + 0.1` thì không bao giờ kích hoạt.

**Quyết định:** hysteresis bất đối xứng — vào tại `threshold`, ra dưới `threshold - band`. Ngưỡng
vào không bao giờ khắt khe hơn việc áp ngưỡng đơn thuần; band chỉ khử rung khâu thoát. Đồng thời
rút ra bài học rộng hơn: **báo cáo trung bình theo từng đối tượng, không phải MCC gộp theo tỷ lệ**
(việc gộp đã che giấu khoảng cách 0.27).

---

## 2026-06-17 — EMA decay 0.999 quá chậm cho bộ dữ liệu này (phát hiện khi huấn luyện)

**Phát hiện:** Lần chạy LOSO đầu (25 epoch, EMA decay 0.999) cho ROC-AUC ≈ 0.52 (mức ngẫu nhiên)
và MCC sau hậu xử lý −0.13 — tệ hơn baseline cây quyết định +0.20. Mô hình thô VẪN học (focal loss
train 0.092 → 0.064), nhưng việc kiểm định/chọn/lưu checkpoint đều dùng bản EMA shadow.

**Vì sao thất bại:** Với ~5k cửa sổ train / batch 64 ≈ 78 bước/epoch × 25 ≈ 2k bước, EMA decay
0.999 (chân trời ~1000 bước) khiến trọng số shadow đứng khoảng nửa đường về giá trị khởi tạo suốt
cả lần chạy. Ta lưu chính bộ trọng số gần-khởi-tạo đó, nên mô hình triển khai chỉ đạt mức ngẫu nhiên.

**Quyết định:** Giảm EMA decay xuống **0.99** và huấn luyện **60 epoch** (khi có GPU). Một thử nghiệm
một-fold (đối tượng 3) nâng val MCC tốt nhất từ 0.178 → 0.22 và vẫn còn tăng.

---

## 2026-06-17 — Tăng cường phải diễn ra trong không gian cảm biến vật lý (B1)

**Quyết định:** Tái cấu trúc `FoGDataset` để lưu các cửa sổ *thô* (chưa co giãn) cùng
`RobustScaler` đã fit. Áp tăng cường hình học/độ lợi (quay, gain theo kênh, dịch thời gian)
theo đơn vị vật lý, rồi mới co giãn, rồi thêm jitter trong không gian đã chuẩn hóa.

**Vì sao:** Scaler là bất đẳng hướng theo từng kênh (IQR độc lập mỗi trục). Xoay 3 trục gia tốc
*sau khi* co giãn bất đẳng hướng không còn là phép quay SO(3) cứng trong không gian cảm biến —
nó dạy mạng một tính bất biến sai. Phép quay chỉ giao hoán với co giãn đẳng hướng, nên quay phải
đứng trước scaler.

---

## 2026-06-17 — Chỉ số sự kiện không được vượt đường nối giữa các bản ghi (B3)

**Quyết định:** Hậu xử lý và đếm episode nay chạy theo từng bản ghi, không theo luồng đã ghép của
một đối tượng. Thêm `recording_lengths` (dataset) và `event_metrics_from_segments` (evaluate), tách
dự đoán của mỗi đối tượng về từng bản ghi trước khi chấm điểm.

**Vì sao:** `postprocess.py` quy định máy trạng thái hysteresis không được vượt ranh giới bản ghi,
nhưng bộ đánh giá lại nạp vào nó các bản ghi ghép nối đầu-cuối. Một cơn FoG ở cuối lần đi này và một
cơn ở đầu lần đi kế tiếp bị hợp nhất thành một, làm đếm sai số phát hiện và báo động giả.

---

## 2026-06-17 — Trọng số lớp suy ra từ dữ liệu, không cố định cứng (B4)

**Quyết định:** Alpha của focal-loss nay là `[p, 1-p]` từ tỷ lệ FoG thực của mỗi fold
(`meta['train_pos_rate']`), chỉ lùi về hằng số config với các fold suy biến.

**Vì sao:** Giá trị cố định `[0.2, 0.8]` đúng bằng nghịch tần suất chuẩn hóa khi giả định tỷ lệ FoG
20%; suy ra theo từng fold sẽ bám sát mức mất cân bằng thực của mỗi nhóm đối tượng thay vì áp một
con số cho mọi fold.

---

## 2026-06-17 — (Hướng phát triển) Hiệu chuẩn int8 từng ở sai phân phối (C3)

**Quyết định:** `quantize_model.py` nay co giãn các cửa sổ hiệu chuẩn bằng `RobustScaler` đã lưu của
fold trước khi đưa vào bộ chuyển TFLite; và `evaluate_tflite.py` đo độ chênh MCC int8-so-với-fp32 trên
đầu vào được co giãn giống hệt.

**Vì sao:** Mô hình huấn luyện và suy luận trên cửa sổ đã chuẩn hóa bằng RobustScaler, nhưng hiệu chuẩn
PTQ lại đọc cửa sổ `*_x.npy` THÔ. Dải đầu vào int8 do đó được đặt từ sai phân phối, làm phồng sai số
lượng tử hóa một cách giả tạo. Đây là phần thuộc hướng phát triển edge của đồ án.
