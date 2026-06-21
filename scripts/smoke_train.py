"""Kiểm tra nhanh (smoke test) toàn bộ pipeline trên dữ liệu tổng hợp.

Sinh một cây processed/win_<W>/ giả nhỏ với 4 đối tượng giả, rồi chạy huấn luyện 2 epoch
và đánh giá. Được CI dùng để bắt các hồi quy (regression) ở hình dạng dữ liệu, mô hình,
vòng lặp huấn luyện và hậu xử lý mà không cần bộ dữ liệu Stanford thật.

Đầu ra mong đợi: tóm tắt đánh giá in ra sẽ báo MCC gần 0 và độ nhạy sau hậu xử lý sụp về
0%. Đó *không* phải lỗi hồi quy — 2 epoch trên 4 đối tượng tổng hợp không thể tạo độ tin cậy
vượt dải cao của hysteresis, nên bộ làm mượt phát ra 0 sự kiện một cách đúng đắn. Smoke test
"xanh" nếu script chạy tới "Smoke test OK." mà không phát sinh lỗi.

Chạy:
    python scripts/smoke_train.py
"""

import os
import sys
import shutil
import tempfile
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC = os.path.join(ROOT, 'src')
sys.path.insert(0, SRC)


def synth_fold(out_dir, subject, n_files=2, n_windows=24, win_size=64, seed=0):
    rng = np.random.default_rng(seed)
    for fid in range(n_files):
        # Giống đi bộ: sóng sin tần số thấp trên linear_acc.
        t = np.arange(win_size) / 100.0
        base = np.sin(2 * np.pi * 1.5 * t)[None, :, None]
        X = rng.standard_normal((n_windows, win_size, 9)).astype(np.float32) * 0.2
        X[:, :, 0:3] += base.astype(np.float32)
        # Một nửa số cửa sổ là "đóng băng" (nội dung tần số cao hơn).
        is_freeze = rng.integers(0, 2, size=n_windows).astype(np.int64)
        for i, f in enumerate(is_freeze):
            if f:
                X[i, :, 0:3] += np.sin(2 * np.pi * 5.0 * t)[:, None].astype(np.float32) * 0.5
        y = np.broadcast_to(is_freeze[:, None], (n_windows, win_size)).copy()
        np.save(os.path.join(out_dir, f'subj_{subject}_run{fid}_x.npy'), X)
        np.save(os.path.join(out_dir, f'subj_{subject}_run{fid}_y.npy'), y)


def main():
    work = tempfile.mkdtemp(prefix='hopegait_smoke_')
    processed = os.path.join(work, 'processed')
    models = os.path.join(work, 'models')
    win = 64
    win_dir = os.path.join(processed, f'win_{win}')
    os.makedirs(win_dir)
    for i, subj in enumerate(('A', 'B', 'C', 'D')):
        synth_fold(win_dir, subj, seed=i)

    os.environ['HOPEGAIT_PROCESSED_DATA_DIR'] = processed
    os.environ['HOPEGAIT_MODELS_DIR'] = models
    os.environ['HOPEGAIT_WINDOW_SIZES'] = '[64]'
    os.environ['HOPEGAIT_EPOCHS'] = '2'
    os.environ['HOPEGAIT_BATCH_SIZE'] = '8'
    os.environ['HOPEGAIT_NUM_CHANNELS'] = '[8, 16]'
    os.environ['HOPEGAIT_USE_AMP'] = 'false'
    os.environ['HOPEGAIT_DEVICE'] = 'cpu'

    # Import sau khi đã đặt biến môi trường để config.py nhận được chúng.
    from training.train import main as train_main
    from training.evaluate import main as eval_main

    print(f"Thư mục làm việc smoke test: {work}")
    # Đặt lại argv để argparse của train.py không bắt nhầm các cờ của pytest/CI.
    sys.argv = [sys.argv[0]]
    train_main()
    eval_main()
    print("Smoke test OK.")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
