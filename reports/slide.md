# HopeGait — Slide thuyết trình

~12 slide. Kết xuất bằng công cụ Markdown→slide bất kỳ (Marp, reveal.js); `---` ngăn cách các
slide. Số liệu là kết quả thật từ cấu hình giảm quy mô trên CPU.

---

## 1. Tiêu đề
# Phát hiện Đóng băng Dáng đi (FoG) thời gian thực từ IMU
### bằng mạng TCN nhân quả
**Đồ án 2** · Dữ liệu: Stanford NMBL · _Không phải thiết bị y tế_

---

## 2. Bài toán
- **FoG** = dáng đi đột ngột bị "đóng băng" trong bệnh Parkinson → nguy cơ **té ngã**.
- Tín hiệu nhắc bên ngoài (âm thanh/rung) giúp "phá băng" → cần **phát hiện khi khởi phát (~1 s)**.
- Thiết bị đeo → ràng buộc: **nhân quả, độ trễ thấp, nhẹ (hướng tới MCU)**.

---

## 3. Câu hỏi nghiên cứu
> **Mô hình học sâu (TCN nhân quả) có vượt baseline cổ điển cho phát hiện FoG, dưới đánh giá
> LOSO không rò rỉ dữ liệu hay không?**

→ Trọng tâm: thiết kế so sánh **công bằng** + đánh giá **trung thực**.

---

## 4. Dữ liệu
- IMU thắt lưng, 6 kênh @128 Hz → 64 Hz, cửa sổ 2 s.
- **7 đối tượng**, 4 996 cửa sổ, FoG **26.08%** → **mất cân bằng**.
- Tỷ lệ FoG mỗi người **5.8% – 62.9%** → bắt buộc **LOSO** + trọng số theo fold.
- Cơn FoG trung vị **~4 s**.

---

## 5. Pipeline giải pháp
```
IMU thô 6ch → [DSP] → 9ch → [TCN nhân quả] → [hậu xử lý] → FoG/không-FoG
```
- DSP: resample 128→64 Hz, lọc thông thấp, **tách trọng lực** (6→9 kênh).
- Mọi khâu **nhân quả** → đồ thị huấn luyện khớp suy luận theo luồng.

---

## 6. Thiết kế: TCN nhân quả
- 4 khối, kênh (32,64,96,128), dilation 1/2/4/8 → **trường tiếp nhận ~0.95 s**.
- LayerNorm theo bước thời gian · SE nhân quả · Stochastic Depth.
- **2 đầu ra:** last-step (triển khai) + dense (giám sát huấn luyện).
- **Focal loss** cho mất cân bằng; chọn mô hình theo **MCC**.

---

## 7. Chống rò rỉ dữ liệu (tính trung thực)
- LOSO theo `subject_ID` thực (không theo tên file).
- Val nội bộ chỉ từ tập train.
- Ngưỡng Youden-J **đóng băng** trước khi chạm test.
- Scaler chỉ fit trên train.

---

## 8. Thiết lập thí nghiệm
- Dữ liệu mẫu `win_128` đóng gói sẵn; giao thức **LOSO 7 fold**.
- Cấu hình **giảm quy mô (CPU): 15 epoch**, tắt AMP, kiến trúc giữ nguyên.
- *(Minh bạch: cấu hình minh họa khả thi trên CPU, không phải tối ưu.)*

---

## 9. Kết quả: so sánh (LOSO MCC mean±std)
| Mô hình | MCC |
|---|---|
| Freeze Index | +0.022 ± 0.096 |
| Cây quyết định | +0.169 ± 0.131 |
| **Hồi quy logistic** | **+0.218 ± 0.129** |
| TCN (ngưỡng fold) | +0.158 ± 0.080 |

TCN: ROC-AUC **0.654**, phát hiện **87.9%** cơn, độ trễ **0.17 s**.

---

## 10. Đánh giá: trả lời câu hỏi
- Ở **15 epoch/CPU**: TCN **chưa** vượt hồi quy logistic, nhưng **vượt xa** Freeze Index.
- ROC-AUC 0.654 > 0.5 → mô hình **đang học**, chưa hội tụ.
- Cấu hình đầy đủ (60 epoch/GPU, EMA 0.99) → val MCC 0.178 → 0.22 và còn tăng (nhật ký quyết định).
- **Bài học:** mạng sâu cần ngân sách huấn luyện lớn hơn; baseline hội tụ tức thì.

---

## 11. Hạn chế
- Cấu hình CPU 15 epoch chưa hội tụ → số liệu minh họa quy trình.
- Ít đối tượng → phương sai LOSO lớn.
- Độ đặc hiệu thấp / nhiều báo động giả ở cấu hình này.

---

## 12. Kết luận & hướng phát triển
- Đã làm đủ 3 phần: **phân tích & thiết kế → triển khai/thử nghiệm → báo cáo & đánh giá**.
- Đóng góp: quy trình **so sánh công bằng, đánh giá trung thực** (LOSO, không rò rỉ).
- Hướng phát triển: **LOSO đầy đủ trên GPU**, **lượng tử hóa int8 + triển khai MCU**, đa cảm biến.

**Cảm ơn — Hỏi & đáp.**
