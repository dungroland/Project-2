"""Bộ chia LOSO và Dataset cho các cửa sổ đặc trưng IMU.

`x` có hình dạng (T, 9): linear_acc(0..2) | gravity(3..5) | gyro(6..8).
`y` có hình dạng (T,) theo từng bước thời gian — phần tử cuối là nhãn thời gian thực mà MCU
dự đoán; toàn bộ vector dùng để huấn luyện đầu ra dense phụ trợ.
"""

import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from .dsp import RobustScaler
except ImportError:
    from dsp import RobustScaler


# Bố cục kênh — giữ đồng bộ với preprocess.py.
ACC_SLICE = slice(0, 3)
GRAV_SLICE = slice(3, 6)
GYRO_SLICE = slice(6, 9)


def _random_rotation_matrix(max_angle_rad, rng):
    # Trục ngẫu nhiên đều trên mặt cầu đơn vị, góc trong khoảng [-max, +max].
    axis = rng.normal(size=3)
    n = np.linalg.norm(axis)
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    axis = axis / n
    angle = rng.uniform(-max_angle_rad, max_angle_rad)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]], dtype=np.float32)
    R = np.eye(3, dtype=np.float32) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    return R.astype(np.float32)


def _apply_rotation(window, R):
    """Áp phép quay R (3x3) đồng thời lên các lát acc, gravity, gyro.

    Cả ba vector đều nằm trong cùng hệ quy chiếu thân thể, nên dùng chung một R.
    Tác động lên mảng (T, 9) theo cách an toàn tại chỗ (trả về mảng mới).
    """
    out = window.copy()
    out[:, ACC_SLICE] = window[:, ACC_SLICE] @ R.T
    out[:, GRAV_SLICE] = window[:, GRAV_SLICE] @ R.T
    out[:, GYRO_SLICE] = window[:, GYRO_SLICE] @ R.T
    return out


class FoGDataset(Dataset):
    """Dataset cửa sổ IMU lưu các cửa sổ thô cùng một RobustScaler tùy chọn.

    Thứ tự tăng cường theo từng phần tử được sắp đặt có chủ đích để phép quay vẫn là một
    phép biến đổi cứng trong không gian vật lý: (1) tăng cường hình học/độ lợi (quay, gain,
    dịch thời gian) theo đơn vị vật lý, (2) co giãn (scale), (3) thêm nhiễu cộng trong không
    gian đã chuẩn hóa. RNG được gieo hạt để tái lập; gieo lại theo từng worker qua
    ``fog_worker_init_fn``.

    Args:
        features: Các cửa sổ thô ``(N, T, 9)``.
        labels: Nhãn dense ``(N, T)`` hoặc nhãn last-step 1D kiểu cũ ``(N,)``.
        scaler: RobustScaler đã fit, áp sau khi tăng cường hình học.
        augment: Bật tăng cường dữ liệu (chỉ với tập huấn luyện).
        augment_prob: Xác suất cho jitter/gain/dịch thời gian.
        jitter_sigma: Độ lệch chuẩn của nhiễu cộng trong không gian chuẩn hóa.
        scale_sigma: Độ lệch chuẩn của gain theo từng kênh.
        max_time_shift: Mức dịch (roll) tối đa +/- theo số mẫu.
        rotation_max_deg: Góc quay tối đa (độ).
        rotation_prob: Xác suất áp dụng phép quay.
        seed: Hạt cơ sở cho RNG tăng cường.
    """

    def __init__(self, features, labels, scaler=None, augment=False,
                 augment_prob=0.5, jitter_sigma=0.03, scale_sigma=0.05,
                 max_time_shift=5, rotation_max_deg=15.0, rotation_prob=0.5,
                 seed=None):
        self.X = np.ascontiguousarray(features, dtype=np.float32)
        # Chấp nhận nhãn dense (N, T) HOẶC nhãn last-step 1D (N,) kiểu cũ.
        labels = np.asarray(labels)
        if labels.ndim == 1:
            T = self.X.shape[1]
            labels = np.broadcast_to(labels[:, None], (labels.shape[0], T)).copy()
        self.y = labels.astype(np.int64)
        self.scaler = scaler
        self.augment = augment
        self.p = augment_prob
        self.jitter_sigma = jitter_sigma
        self.scale_sigma = scale_sigma
        self.max_time_shift = max_time_shift
        self.rotation_max_rad = np.deg2rad(rotation_max_deg)
        self.rotation_prob = rotation_prob
        self._base_seed = seed  # được áp lại theo từng worker bởi fog_worker_init_fn
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def _jitter(self, x, rng):
        return x + rng.normal(0, self.jitter_sigma, x.shape).astype(np.float32)

    def _scaling(self, x, rng):
        factor = rng.normal(1.0, self.scale_sigma, (1, x.shape[1])).astype(np.float32)
        return x * factor

    def _time_shift(self, x, y, rng):
        k = int(rng.integers(-self.max_time_shift, self.max_time_shift + 1))
        if k == 0:
            return x, y
        # Dịch nhãn cùng tín hiệu để giám sát dense vẫn căn khớp.
        return np.roll(x, shift=k, axis=0), np.roll(y, shift=k, axis=0)

    def _rotate(self, x, rng):
        R = _random_rotation_matrix(self.rotation_max_rad, rng)
        return _apply_rotation(x, R)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        rng = self.rng
        # --- 1. Tăng cường hình học/độ lợi theo đơn vị vật lý ---
        if self.augment:
            if rng.random() < self.rotation_prob:
                x = self._rotate(x, rng)
            if rng.random() < self.p:
                x = self._scaling(x, rng)
            if rng.random() < self.p:
                x, y = self._time_shift(x, y, rng)
        # --- 2. Co giãn (thô -> chuẩn hóa) ---
        if self.scaler is not None:
            x = self.scaler.transform(x)
        # --- 3. Nhiễu cộng trong không gian đã chuẩn hóa ---
        if self.augment and rng.random() < self.p:
            x = self._jitter(x, rng)
        x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        y_t = torch.from_numpy(np.ascontiguousarray(y))
        return x_t, y_t


def fog_worker_init_fn(worker_id):
    """Gieo lại RNG tăng cường cho từng worker của DataLoader.

    Không có hàm này, các worker được fork sẽ dùng chung trạng thái RNG của tiến trình cha
    và phát ra các phép tăng cường giống hệt nhau. Kết hợp hạt cơ sở của dataset với id của
    worker để mỗi worker vừa tất định *vừa* khác biệt.
    """
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    ds = info.dataset
    base = getattr(ds, '_base_seed', None)
    seed_seq = (0 if base is None else base, worker_id)
    ds.rng = np.random.default_rng(seed_seq)


def _subject_id_from_filename(path):
    # Phân tích ID đối tượng từ 'subj_<ID>_<FILEID>_x.npy'. Việc nhóm theo toàn bộ
    # tên file (hành vi cũ) khiến các bản ghi của cùng một bệnh nhân rơi vào các fold
    # khác nhau, làm rò rỉ danh tính qua train/test.
    base = os.path.basename(path).replace('_x.npy', '')
    parts = base.split('_')
    if len(parts) < 2 or parts[0] != 'subj':
        raise ValueError(f"Định dạng tên file không mong đợi: {path}")
    return parts[1]


def _group_files_by_subject(data_dir):
    x_files = sorted(glob.glob(os.path.join(data_dir, '*_x.npy')))
    groups = {}
    for xf in x_files:
        groups.setdefault(_subject_id_from_filename(xf), []).append(xf)
    return groups


def get_all_subjects(data_dir):
    return sorted(_group_files_by_subject(data_dir).keys())


def _load_files(x_files):
    xs, ys = [], []
    for xf in x_files:
        yf = xf.replace('_x.npy', '_y.npy')
        if not os.path.exists(yf):
            continue
        xs.append(np.load(xf))
        ys.append(np.load(yf))
    if not xs:
        return None, None
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _last_step(y):
    return y[:, -1] if y.ndim == 2 else y


def recording_lengths(data_dir, subject):
    """Số cửa sổ của từng file bản ghi cho `subject`.

    Cùng thứ tự và quy tắc bỏ qua như `_load_files`, để bộ đánh giá có thể tách các dự đoán
    đã ghép của một đối tượng trở lại từng bản ghi riêng lẻ và chạy hậu xử lý theo luồng mà
    không vượt qua ranh giới giữa các bản ghi.
    """
    groups = _group_files_by_subject(data_dir)
    lengths = []
    for xf in groups.get(subject, []):
        yf = xf.replace('_x.npy', '_y.npy')
        if not os.path.exists(yf):
            continue
        # Dùng mmap để chỉ đọc phần header, không đọc toàn bộ mảng.
        lengths.append(int(np.load(xf, mmap_mode='r').shape[0]))
    return lengths


def create_loso_dataloaders(data_dir, test_subject, val_subject=None, batch_size=64,
                            scaler=None, augment_train=True, num_workers=0, seed=42,
                            rotation_max_deg=15.0, rotation_prob=0.5):
    """Dựng các loader train/val/test cho một fold LOSO.

    Chọn một đối tượng val nội bộ từ tập huấn luyện (việc chọn mô hình không bao giờ "nhìn
    trộm" đối tượng test) và fit scaler chỉ trên dữ liệu huấn luyện, trừ khi đã cung cấp sẵn
    (nhánh đánh giá).

    Args:
        data_dir: Thư mục chứa các cửa sổ ``subj_<id>_<file>_{x,y}.npy``.
        test_subject: ID đối tượng được giữ lại làm test.
        val_subject: Đối tượng val nội bộ; chọn tất định nếu là ``None``.
        batch_size: Kích thước batch của loader.
        scaler: RobustScaler đã fit sẵn (đánh giá); fit trên train khi là ``None``.
        augment_train: Áp tăng cường cho tập train.
        num_workers: Số worker của DataLoader.
        seed: Hạt cho việc chọn đối tượng val, xáo trộn và tăng cường.
        rotation_max_deg: Góc tối đa của tăng cường quay (độ).
        rotation_prob: Xác suất áp phép quay cho mỗi mẫu.

    Returns:
        Bộ ``(train_loader, val_loader, test_loader, scaler, meta)``; loader
        val/test là ``None`` khi các tập đó rỗng.

    Raises:
        ValueError: Nếu đối tượng test/val không tồn tại hoặc tập huấn luyện rỗng.
    """
    groups = _group_files_by_subject(data_dir)
    if test_subject not in groups:
        raise ValueError(f"Không tìm thấy đối tượng test '{test_subject}' trong {data_dir}.")

    all_subjects = sorted(groups.keys())
    non_test = [s for s in all_subjects if s != test_subject]
    if not non_test:
        raise ValueError("Cần ít nhất 2 đối tượng cho LOSO.")

    if val_subject is None:
        rng = random.Random(f"{seed}:{test_subject}")
        val_subject = rng.choice(non_test) if len(non_test) > 1 else non_test[0]
    if val_subject == test_subject:
        raise ValueError("val_subject phải khác test_subject.")
    if val_subject not in groups:
        raise ValueError(f"Không tìm thấy đối tượng kiểm định '{val_subject}' trong {data_dir}.")

    train_subjects = [s for s in non_test if s != val_subject]

    train_files = [f for s in train_subjects for f in groups[s]]
    X_train, y_train = _load_files(train_files)
    X_val, y_val = _load_files(groups[val_subject])
    X_test, y_test = _load_files(groups[test_subject])

    if X_train is None:
        raise ValueError("Tập huấn luyện nạp được 0 cửa sổ.")

    if scaler is None:
        scaler = RobustScaler().fit(X_train)

    # Dataset lưu các cửa sổ THÔ + scaler; việc co giãn diễn ra theo từng cửa sổ trong
    # __getitem__ SAU khi tăng cường hình học, để phép quay vẫn là biến đổi cứng trong
    # không gian cảm biến vật lý (xem docstring FoGDataset / kế hoạch B1).
    train_ds = FoGDataset(X_train, y_train, scaler=scaler, augment=augment_train,
                          rotation_max_deg=rotation_max_deg, rotation_prob=rotation_prob,
                          seed=seed)
    val_ds = (FoGDataset(X_val, y_val, scaler=scaler, augment=False)
              if X_val is not None else None)
    test_ds = (FoGDataset(X_test, y_test, scaler=scaler, augment=False)
               if X_test is not None else None)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=num_workers, generator=g,
                              worker_init_fn=fog_worker_init_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers) if val_ds is not None else None
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers) if test_ds is not None else None

    meta = {
        'test_subject': test_subject,
        'val_subject': val_subject,
        'train_subjects': train_subjects,
        'train_windows': int(len(y_train)),
        'val_windows': int(len(y_val)) if y_val is not None else 0,
        'test_windows': int(len(y_test)) if y_test is not None else 0,
        'train_pos_rate': float(np.mean(_last_step(y_train))),
    }
    return train_loader, val_loader, test_loader, scaler, meta
