"""Hậu xử lý theo luồng cho xác suất FoG (nhân quả, khả chuyển sang MCU).

Hai giai đoạn: ``smooth_probs`` (trung bình trượt boxcar nhân quả nhằm dập nhiễu chập chờn
quanh ngưỡng) và ``apply_hysteresis`` (mạch Schmitt trigger khử rung quyết định để đai tạo
tín hiệu (cueing) không bật/tắt liên tục). Cả hai nhận một mảng 1 chiều cho một bản ghi duy
nhất theo thứ tự thời gian; hãy gọi mỗi bản ghi một lần để máy trạng thái không bao giờ vượt
qua ranh giới giữa các bản ghi.
"""

from __future__ import annotations

import numpy as np


def smooth_probs(probs: np.ndarray, window: int = 5) -> np.ndarray:
    """Trung bình trượt boxcar nhân quả. Độ dài đầu ra bằng đầu vào."""
    p = np.asarray(probs, dtype=np.float64)
    if window <= 1 or p.size == 0:
        return p.astype(np.float64)
    # Thủ thuật tổng tích lũy: smoothed[i] = mean(p[max(0, i-window+1) : i+1]).
    cs = np.concatenate(([0.0], np.cumsum(p)))
    idx = np.arange(p.size)
    lo = np.maximum(0, idx - window + 1)
    counts = (idx - lo + 1).astype(np.float64)
    return (cs[idx + 1] - cs[lo]) / counts


def apply_hysteresis(probs: np.ndarray, low: float = 0.4, high: float = 0.6,
                     initial_state: int = 0) -> np.ndarray:
    """Cổng Schmitt-trigger trên `probs` — vào trạng thái FREEZE tại `high`, ra tại `low`.

    Hoạt động trên mảng 1 chiều của các xác suất (đã được làm mượt) và trả về quyết định
    nhị phân int64 cùng độ dài. `initial_state` khởi tạo máy trạng thái trước mẫu đầu tiên
    (0 = đang đi, 1 = đóng băng) — truyền trạng thái cuối của khúc trước để có tính liên tục
    kiểu luồng qua ranh giới giữa các bản ghi.
    """
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError(f"Ngưỡng không hợp lệ low={low} high={high}.")
    p = np.asarray(probs, dtype=np.float64)
    out = np.empty_like(p, dtype=np.int64)
    state = int(initial_state)
    for i, v in enumerate(p):
        if state == 0 and v >= high:
            state = 1
        elif state == 1 and v < low:
            state = 0
        out[i] = state
    return out


def postprocess_predictions(probs: np.ndarray, threshold: float,
                            smooth_window: int = 5, hysteresis_band: float = 0.1):
    """Hàm tiện ích: làm mượt, rồi áp hysteresis bất đối xứng quanh ngưỡng.

    `threshold` là điểm vận hành theo từng fold (vd Youden-J trên tập val nội bộ).
    Hysteresis là BẤT ĐỐI XỨNG: vào FREEZE tại `threshold` và chỉ ra khi xác suất đã làm
    mượt rớt xuống dưới `threshold - hysteresis_band`.

    Vì sao không "kẹp đối xứng" (high = threshold + band/2)? Kẹp đối xứng nâng ngưỡng vào lên
    cao hơn điểm vận hành đã chọn, nên những fold tỷ lệ dương thấp mà xác suất đã làm mượt
    không bao giờ đạt threshold + band/2 sẽ sụp về toàn âm (quan sát được: các đối tượng có
    MCC cao tại fold-threshold rớt về 0 sau hậu xử lý). Vào đúng tại `threshold` không bao giờ
    khắt khe hơn việc chỉ áp ngưỡng đơn thuần; band chỉ khử rung khâu thoát, dập nhiễu chập
    chờn mà không làm mất các phát hiện.
    """
    p_smooth = smooth_probs(probs, window=smooth_window)
    high = float(np.clip(threshold, 0.0, 1.0))
    low = float(np.clip(threshold - hysteresis_band, 0.0, 1.0))
    decisions = apply_hysteresis(p_smooth, low=low, high=high)
    return decisions, p_smooth
