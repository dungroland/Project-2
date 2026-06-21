"""Cắt các bản ghi IMU thô thành các cửa sổ có nhãn.

Các bản ghi gốc Stanford NMBL mang nhiều IMU đeo trên người ở 128 Hz; pipeline này chỉ dùng
cảm biến thắt lưng (6 trong số các cột ``imu_*``) cùng ``time``, ``subject_ID`` và
``freeze_label``. Ta resample về 64 Hz và mở rộng 3 kênh gia tốc thành ``linear_acc + gravity``
qua bộ lọc thông thấp 0.3 Hz — một thiên kiến quy nạp (inductive bias) có chủ đích nhằm cho mô
hình một tín hiệu định hướng sạch. Các kênh đầu ra:

    0..2  linear_acc (xyz, m/s^2, đã loại trọng lực)
    3..5  gravity    (xyz, m/s^2, gia tốc tần số thấp)
    6..8  gyro       (xyz, rad/s)

Một cửa sổ 2 s tại 64 Hz là 128 mẫu. Nhãn được lưu theo từng bước thời gian ``(N, T)``; quá
trình huấn luyện suy ra nhãn last-step (đầu ra nhân quả) và dùng toàn bộ vector cho hàm mất mát
dense phụ trợ. ``main`` ghi một manifest ``preprocess_summary.json`` (các dòng theo file, số cửa
sổ, pos_rate, số NaN đã điền, số bị bỏ qua) để phục vụ tái lập.
"""

import os
import sys
import json
import glob
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from config import (WINDOW_SIZES, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLING_RATE,
                    WINDOW_OVERLAP, RAW_SAMPLING_RATE, CANON_ORIENT)

try:
    from .dsp import IMUFilter, gravity_align_matrix
except ImportError:
    from dsp import IMUFilter, gravity_align_matrix


NUM_FEATURE_CHANNELS = 9

LUMBAR_ACC_COLS = ['imu_lumbar_ax', 'imu_lumbar_ay', 'imu_lumbar_az']
LUMBAR_GYRO_COLS = ['imu_lumbar_gx', 'imu_lumbar_gy', 'imu_lumbar_gz']
LUMBAR_COLS = LUMBAR_ACC_COLS + LUMBAR_GYRO_COLS
REQUIRED_COLS = ['subject_ID', 'freeze_label'] + LUMBAR_COLS


def _read_recording(path):
    if path.endswith('.xlsx'):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _validate_columns(df, path):
    """Báo lỗi rõ ràng, nêu tên mọi cột bắt buộc bị thiếu."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{os.path.basename(path)}: thiếu các cột bắt buộc {missing}. "
            f"Cần các cột IMU thắt lưng cùng subject_ID/freeze_label."
        )


def _extract_lumbar(df):
    """Lấy 6 kênh thắt lưng, bắc cầu qua các chỗ NaN. Trả về (acc, gyro, n_nan).

    Cảm biến rớt tín hiệu để lại các NaN, vốn sẽ lan qua các bộ lọc và đầu độc mọi cửa sổ
    phía sau. Nội suy tuyến tính theo chỉ số bắc cầu các khoảng trống ngắn; các NaN ở đầu/
    cuối được điền lùi/điền tiến (back/forward fill).
    """
    block = df[LUMBAR_COLS]
    n_nan = int(block.isna().to_numpy().sum())
    if n_nan:
        block = block.interpolate(limit_direction='both').bfill().ffill()
    acc = block[LUMBAR_ACC_COLS].to_numpy(dtype=np.float32)
    gyro = block[LUMBAR_GYRO_COLS].to_numpy(dtype=np.float32)
    return acc, gyro, n_nan


def _stack_features(linear_acc, gravity, gyro, start, win_size):
    la = linear_acc[start:start + win_size]
    gr = gravity[start:start + win_size]
    gy = gyro[start:start + win_size]
    return np.hstack((la, gr, gy)).astype(np.float32)


def _resample_labels(timestamps, labels, fs):
    new_ts = np.arange(timestamps[0], timestamps[-1], 1.0 / fs)
    f = interp1d(timestamps, labels.astype(np.float32), kind='nearest', fill_value='extrapolate')
    return f(new_ts).astype(np.int64)


def segment_file(raw_data_path, output_base_dir, window_sizes, overlap=WINDOW_OVERLAP,
                 fs=SAMPLING_RATE, canonicalize=CANON_ORIENT):
    """Tiền xử lý một bản ghi thành các cửa sổ ``_x.npy``/``_y.npy`` theo từng kích thước.

    Args:
        raw_data_path: Bản ghi CSV/XLSX với các cột ``imu_lumbar_*`` mong đợi.
        output_base_dir: Thư mục gốc để ghi các thư mục ``win_<size>/``.
        window_sizes: Các độ dài cửa sổ (số mẫu) cần xuất.
        overlap: Tỷ lệ chồng lấn giữa các cửa sổ.
        fs: Tần số lấy mẫu mục tiêu (Hz).

    Returns:
        Dict tóm tắt cho manifest: id đối tượng, số dòng thô/sau resample, số NaN
        đã điền, số cửa sổ + pos_rate theo từng kích thước, và mọi kích thước cửa sổ bị bỏ qua.

    Raises:
        ValueError: Nếu thiếu một cột bắt buộc.
    """
    df = _read_recording(raw_data_path)
    _validate_columns(df, raw_data_path)

    subject_id = int(df['subject_ID'].iloc[0])
    file_id = os.path.basename(raw_data_path).rsplit('.', 1)[0]

    acc, gyro, n_nan = _extract_lumbar(df)
    labels = df['freeze_label'].to_numpy(dtype=np.int64)
    timestamps = df['time'].to_numpy() if 'time' in df.columns else None

    imu = IMUFilter(fs=fs, raw_fs=RAW_SAMPLING_RATE)
    linear_acc, gravity, gyro_f, _ = imu.process_signal(acc, gyro, timestamps)

    # Chuẩn hóa cách gắn: xoay acc/gravity/gyro sao cho trọng lực trung bình -> -x. Loại bỏ
    # độ nghiêng riêng của từng bản ghi vốn sẽ rò rỉ qua các kênh trọng lực.
    tilt_deg = 0.0
    if canonicalize:
        mean_g = gravity.mean(axis=0)
        R = gravity_align_matrix(mean_g)
        linear_acc = linear_acc @ R.T
        gravity = gravity @ R.T
        gyro_f = gyro_f @ R.T
        tilt_deg = float(np.degrees(np.arccos(np.clip(
            np.dot(mean_g, [-1.0, 0.0, 0.0]) / (np.linalg.norm(mean_g) + 1e-9), -1.0, 1.0))))

    if timestamps is not None and len(linear_acc) != len(labels):
        labels = _resample_labels(timestamps, labels, fs)

    n = min(len(linear_acc), len(labels))
    linear_acc, gravity, gyro_f, labels = linear_acc[:n], gravity[:n], gyro_f[:n], labels[:n]

    summary = {'file': file_id, 'subject_id': subject_id,
               'raw_rows': int(len(df)), 'resampled_rows': int(n),
               'lumbar_nans_filled': n_nan, 'mounting_tilt_deg': round(tilt_deg, 1),
               'windows': {}, 'skipped': []}

    for win_size in window_sizes:
        if n < win_size:
            summary['skipped'].append(win_size)
            print(f"  win_{win_size}: BỎ QUA ({n} mẫu < cửa sổ {win_size})")
            continue

        win_dir = os.path.join(output_base_dir, f'win_{win_size}')
        os.makedirs(win_dir, exist_ok=True)
        step = max(1, int(win_size * (1 - overlap)))

        x_windows, y_windows = [], []
        for i in range(0, n - win_size + 1, step):
            x_windows.append(_stack_features(linear_acc, gravity, gyro_f, i, win_size))
            y_windows.append(labels[i:i + win_size].astype(np.int64))

        if not x_windows:
            summary['skipped'].append(win_size)
            continue

        x_npy = np.stack(x_windows).astype(np.float32)            # (N, T, 9)
        y_npy = np.stack(y_windows).astype(np.int64)              # (N, T)
        np.save(os.path.join(win_dir, f'subj_{subject_id}_{file_id}_x.npy'), x_npy)
        np.save(os.path.join(win_dir, f'subj_{subject_id}_{file_id}_y.npy'), y_npy)
        last_pos = float(y_npy[:, -1].mean())
        summary['windows'][str(win_size)] = {'n': len(x_windows), 'pos_rate': round(last_pos, 4)}
        print(f"  win_{win_size}: đã lưu {len(x_windows)} cửa sổ (pos_rate last-step={last_pos:.3f})")

    return summary


def _write_manifest(summaries, n_files, n_ok, n_err, out_dir):
    """Gộp các tóm tắt theo từng file thành preprocess_summary.json."""
    totals = {}
    for w in WINDOW_SIZES:
        tot, pos_acc = 0, 0.0
        for s in summaries:
            wd = s.get('windows', {}).get(str(w))
            if wd:
                tot += wd['n']
                pos_acc += wd['n'] * wd['pos_rate']
        totals[f'win_{w}'] = {'windows': tot,
                              'pos_rate': round(pos_acc / tot, 4) if tot else 0.0}

    subjects = sorted({s['subject_id'] for s in summaries if 'subject_id' in s})
    manifest = {
        'n_files': n_files, 'n_ok': n_ok, 'n_errors': n_err,
        'n_subjects': len(subjects), 'subjects': subjects,
        'raw_sampling_rate': RAW_SAMPLING_RATE, 'target_sampling_rate': SAMPLING_RATE,
        'window_sizes': WINDOW_SIZES, 'overlap': WINDOW_OVERLAP,
        'totals': totals, 'files': summaries,
    }
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'preprocess_summary.json')
    with open(out, 'w') as f:
        json.dump(manifest, f, indent=2)
    return out, totals


def main():
    # Tìm kiếm đệ quy để bắt được cả bố cục phẳng (data/raw/*.xlsx) lẫn bố cục
    # lồng nhau (data/raw/<subject>/*.csv). Danh tính đối tượng đến từ cột
    # subject_ID, không phải từ đường dẫn.
    raw_files = sorted(
        glob.glob(os.path.join(RAW_DATA_DIR, "**", "*.xlsx"), recursive=True) +
        glob.glob(os.path.join(RAW_DATA_DIR, "**", "*.csv"), recursive=True))
    if not raw_files:
        print(f"Không tìm thấy file dữ liệu thô nào dưới {RAW_DATA_DIR} (đã tìm đệ quy). "
              "Hãy đặt các bản ghi CSV/XLSX của Stanford NMBL vào đó trước.")
        return

    print(f"Tìm thấy {len(raw_files)} file thô. Bắt đầu tiền xử lý...")
    summaries, n_ok, n_err = [], 0, 0
    for file_path in raw_files:
        print(f"Đang xử lý: {os.path.basename(file_path)}")
        try:
            summaries.append(segment_file(file_path, PROCESSED_DATA_DIR, WINDOW_SIZES))
            n_ok += 1
        except Exception as e:
            print(f"  LỖI: {e}")
            summaries.append({'file': os.path.basename(file_path), 'error': str(e)})
            n_err += 1

    out, totals = _write_manifest(summaries, len(raw_files), n_ok, n_err, PROCESSED_DATA_DIR)
    print(f"\nHoàn tất tiền xử lý: {n_ok} thành công, {n_err} lỗi.")
    for win, t in totals.items():
        print(f"  {win}: {t['windows']} cửa sổ, pos_rate={t['pos_rate']}")
    print(f"Manifest -> {out}")


if __name__ == "__main__":
    main()
