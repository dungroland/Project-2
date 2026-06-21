"""Tiện ích DSP: bộ lọc nhân quả và đặc trưng tần số theo từng cửa sổ."""

import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi, welch, stft
from scipy.interpolate import interp1d


def _warm_lfilter(b, a, data):
    # Khởi tạo điều kiện ban đầu bằng data[0] để bộ lọc hành xử như thể đã chạy
    # từ vô hạn — triệt tiêu hiện tượng quá độ khởi động ~20 mẫu đầu.
    if data.ndim == 1:
        zi = lfilter_zi(b, a) * data[0]
        y, _ = lfilter(b, a, data, zi=zi)
        return y
    out = np.empty_like(data)
    zi_unit = lfilter_zi(b, a)
    for c in range(data.shape[1]):
        col = data[:, c]
        y, _ = lfilter(b, a, col, zi=zi_unit * col[0])
        out[:, c] = y
    return out


def gravity_align_matrix(mean_gravity, target=(-1.0, 0.0, 0.0)):
    """Phép quay đưa hướng trọng lực trung bình về ``target``.

    Chuẩn hóa cách gắn cảm biến: khi áp (dạng ``v @ R.T``) lên acc/gravity/gyro của một
    bản ghi, nó loại bỏ độ nghiêng tuyệt đối, nhờ đó các bản ghi và các đối tượng được
    gắn ở các hướng khác nhau cùng chia sẻ một hệ quy chiếu. Không có nó, các kênh trọng
    lực sẽ rò rỉ hướng gắn riêng của từng bản ghi — thứ không tổng quát hóa qua một fold
    LOSO (vd một đối tượng gắn lại cảm biến lệch tới ~180 độ giữa các lần khám).

    Args:
        mean_gravity: Vector trọng lực trung bình ``(3,)`` của bản ghi.
        target: Hướng trọng lực chuẩn (mặc định ``-x``, khớp với các đối tượng
            được gắn cảm biến nhất quán).

    Returns:
        Phép quay float32 ``(3, 3)``; là ma trận đơn vị nếu trọng lực suy biến.
    """
    g = np.asarray(mean_gravity, dtype=np.float64)
    n = np.linalg.norm(g)
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    a = g / n
    b = np.asarray(target, dtype=np.float64)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-8:                      # đã thẳng hàng sẵn
        return np.eye(3, dtype=np.float32)
    if c < -1.0 + 1e-8:                     # ngược chiều: quay 180 độ quanh một trục vuông góc bất kỳ
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return (np.eye(3) + 2.0 * (K @ K)).astype(np.float32)
    vx = np.array([[0, -v[2], v[1]],
                   [v[2], 0, -v[0]],
                   [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
    return R.astype(np.float32)


class IMUFilter:
    # fs mặc định khớp với FREQ_DESIRED gốc (sau resample). Tại 64 Hz tần số
    # Nyquist là 32 Hz, nên bộ lọc thông thấp 15 Hz và ngưỡng cắt trọng lực 0.3 Hz
    # đều nằm thoải mái dưới mức đó.
    def __init__(self, fs=64.0, lowpass_hz=15.0, gravity_cutoff_hz=0.3, order=4,
                 raw_fs=None):
        self.fs = float(fs)
        self.raw_fs = float(raw_fs) if raw_fs else None
        self.nyq = 0.5 * self.fs
        self.b_lp, self.a_lp = butter(order, lowpass_hz / self.nyq, btype='low')
        self.b_grav, self.a_grav = butter(order, gravity_cutoff_hz / self.nyq, btype='low')
        # Bộ lọc chống chồng phổ (anti-alias) dựng ở tần số THÔ, áp TRƯỚC khi hạ tần số lấy mẫu.
        # 15 Hz nằm sâu dưới Nyquist mục tiêu 64 Hz (32 Hz), nên một bộ lọc vừa giới hạn dải
        # vừa chặn nội dung >32 Hz khỏi gập ngược về trong khi resample.
        if self.raw_fs and self.raw_fs > self.fs:
            self.b_aa, self.a_aa = butter(order, lowpass_hz / (0.5 * self.raw_fs), btype='low')
        else:
            self.b_aa = self.a_aa = None

    def resample_data(self, timestamps, data):
        # Resample về lưới đều để huấn luyện và MCU đều thấy cùng fs bất kể
        # gói tin bị rớt hay mốc thời gian cảm biến bị rung (jitter).
        dt = 1.0 / self.fs
        target = np.arange(timestamps[0], timestamps[-1], dt)
        f = interp1d(timestamps, data, axis=0, kind='linear', fill_value='extrapolate')
        return f(target), target

    def apply_lowpass(self, data):
        return _warm_lfilter(self.b_lp, self.a_lp, data)

    def apply_gravity_filter(self, data):
        return _warm_lfilter(self.b_grav, self.a_grav, data)

    def process_signal(self, acc, gyro, timestamps=None):
        """Resample (nếu có timestamps), lọc thông thấp, và tách trọng lực khỏi chuyển động.

        Returns:
            ``(linear_acc, gravity, gyro_lp, new_timestamps)``; ``new_timestamps``
            là ``None`` khi không cung cấp timestamps đầu vào.
        """
        new_ts = None
        pre_filtered = False
        if timestamps is not None:
            # Chống chồng phổ ở tần số thô TRƯỚC, rồi mới resample, để phép giảm mẫu
            # 128->64 không thể làm aliasing nội dung tần số cao vào dải đóng băng.
            if self.b_aa is not None:
                acc = _warm_lfilter(self.b_aa, self.a_aa, acc)
                gyro = _warm_lfilter(self.b_aa, self.a_aa, gyro)
                pre_filtered = True
            acc, new_ts = self.resample_data(timestamps, acc)
            gyro, _ = self.resample_data(timestamps, gyro)
        # Bỏ qua lần lọc thông thấp thứ hai dư thừa khi đã giới hạn dải trước resample;
        # nếu không, đây là lần lọc thông thấp duy nhất (nhánh không-timestamp / không-raw_fs).
        if pre_filtered:
            acc_lp, gyro_lp = acc, gyro
        else:
            acc_lp = self.apply_lowpass(acc)
            gyro_lp = self.apply_lowpass(gyro)
        gravity = self.apply_gravity_filter(acc_lp)
        linear_acc = acc_lp - gravity
        return linear_acc, gravity, gyro_lp, new_ts


def freeze_index_window(linear_acc_window, fs=64.0, nperseg=None,
                        loco_band=(0.5, 3.0), freeze_band=(3.0, 8.0)):
    """Freeze Index: công suất dải đóng băng trên công suất dải vận động (Bächlin 2010).

    PSD được tính theo từng trục rồi cộng lại. ĐỪNG lấy ``||acc||`` trước — phép lấy độ lớn
    sẽ chỉnh lưu các sóng sin và nhân đôi tần số biểu kiến của chúng, làm đảo chỉ số này.

    Args:
        linear_acc_window: Cửa sổ gia tốc đã loại trọng lực, hình dạng ``(T, k)``.
        fs: Tần số lấy mẫu (Hz).
        nperseg: Độ dài đoạn Welch; mặc định ``min(128, T)``.
        loco_band: Dải vận động ``(lo, hi)`` (Hz).
        freeze_band: Dải đóng băng ``(lo, hi)`` (Hz).

    Returns:
        Freeze index dạng số vô hướng; ``0.0`` nếu cửa sổ quá ngắn.
    """
    data = np.asarray(linear_acc_window)
    n = nperseg if nperseg is not None else min(128, len(data))
    if n < 8:
        return 0.0
    f, Pxx = welch(data, fs=fs, nperseg=n, axis=0)
    loco = float(np.sum(Pxx[(f >= loco_band[0]) & (f <= loco_band[1])]))
    freeze = float(np.sum(Pxx[(f >= freeze_band[0]) & (f <= freeze_band[1])]))
    return freeze / (loco + 1e-6)


def stft_band_power_window(linear_acc_window, fs=64.0, nperseg=64, band=(3.0, 8.0)):
    """Độ lớn STFT trung bình trong ``band`` cho một cửa sổ.

    Args:
        linear_acc_window: Cửa sổ gia tốc đã loại trọng lực, hình dạng ``(T, k)``.
        fs: Tần số lấy mẫu (Hz).
        nperseg: Độ dài đoạn STFT (giới hạn theo độ dài cửa sổ).
        band: Dải tần ``(lo, hi)`` (Hz).

    Returns:
        Độ lớn trung bình trong dải, dạng số vô hướng; ``0.0`` nếu cửa sổ quá ngắn.
    """
    data = np.asarray(linear_acc_window)
    n = min(nperseg, len(data))
    if n < 8:
        return 0.0
    f, _, Zxx = stft(data, fs=fs, nperseg=n, noverlap=n // 2, axis=0)
    mask = (f >= band[0]) & (f <= band[1])
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs(Zxx[mask])))


class RobustScaler:
    """Bộ chuẩn hóa theo trung vị/IQR, chỉ fit trên fold huấn luyện và lưu kèm mô hình."""

    def __init__(self, median=None, iqr=None):
        self.median = None if median is None else np.asarray(median, dtype=np.float32)
        self.iqr = None if iqr is None else np.asarray(iqr, dtype=np.float32)

    def fit(self, data):
        if data.ndim == 3:
            flat = data.reshape(-1, data.shape[-1])
        elif data.ndim == 2:
            flat = data
        else:
            raise ValueError(f"Cần dữ liệu 2D hoặc 3D, nhận được hình dạng {data.shape}")
        self.median = np.median(flat, axis=0).astype(np.float32)
        q75, q25 = np.percentile(flat, [75, 25], axis=0)
        iqr = q75 - q25
        self.iqr = np.where(iqr < 1e-6, 1.0, iqr).astype(np.float32)
        return self

    def transform(self, data):
        if self.median is None or self.iqr is None:
            raise RuntimeError("RobustScaler phải được fit (hoặc nạp) trước khi transform.")
        return ((data - self.median) / self.iqr).astype(np.float32)

    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)

    def save(self, path):
        np.savez(path, median=self.median, iqr=self.iqr)

    @classmethod
    def load(cls, path):
        arr = np.load(path)
        return cls(median=arr['median'], iqr=arr['iqr'])
