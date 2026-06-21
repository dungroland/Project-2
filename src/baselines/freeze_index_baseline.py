"""Các mô hình cơ sở (baseline) LOSO không-deep — phép đối chứng "vì sao cần học sâu".

Hai baseline cổ điển trên cùng giao thức LOSO như TCN (scaler chỉ fit trên train, ngưỡng
Youden-J trên val nội bộ), để so sánh là tương đương (apples-to-apples):

  1. Ngưỡng Freeze-Index (Bächlin 2010): một giá trị FI vô hướng mỗi cửa sổ.
  2. ML nông (LogReg / DecisionTree) trên FI + công suất dải STFT + mean/std/energy
     theo từng kênh.

Tái dùng các đặc trưng DSP, cách nhóm LOSO, và các hàm chấm điểm của bộ đánh giá TCN,
nên các con số rơi thẳng vào báo cáo. Chạy::

    python src/baselines/freeze_index_baseline.py
"""

import os
import sys
import json
import random
import argparse
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from config import SAMPLING_RATE, SEED, WINDOW_SIZES, PROCESSED_DATA_DIR, MODELS_DIR
from data_pipeline.dsp import freeze_index_window, stft_band_power_window
from data_pipeline.dataset import (_group_files_by_subject, _last_step,
                                   recording_lengths)
from training.evaluate import (_metrics_from_preds, event_metrics_from_segments,
                               _split_by_lengths, _prediction_rate_hz)

LIN_ACC = slice(0, 3)   # các kênh linear-acc trong bố cục 9 kênh
FI_INDEX = 0            # chỉ số của đặc trưng freeze-index trong vector bên dưới
REPORTS_DIR = os.path.join(os.path.dirname(SRC_DIR), 'reports')


def window_features(win):
    """Vector đặc trưng thủ công cho một cửa sổ thô (T, 9).

    [freeze_index, stft_band_power, mean(9), std(9), energy(9)] -> 29 chiều.
    FI/công suất dải được tính trên các kênh linear-acc (dải dáng đi nằm ở đó);
    còn thống kê theo từng kênh dùng cả 9 kênh.
    """
    lin = np.asarray(win[:, LIN_ACC])
    fi = freeze_index_window(lin, fs=SAMPLING_RATE)
    bp = stft_band_power_window(lin, fs=SAMPLING_RATE)
    mean = win.mean(axis=0)
    std = win.std(axis=0)
    energy = (win ** 2).mean(axis=0)
    return np.concatenate([[fi, bp], mean, std, energy]).astype(np.float64)


def _features_for(windows):
    return np.stack([window_features(w) for w in windows], axis=0)


def _load_subject_windows(groups, subj):
    """(X thô, y last-step) đã ghép của một đối tượng, cùng thứ tự file và cùng quy tắc
    bỏ qua như `recording_lengths` / các dataloader."""
    xs, ys = [], []
    for xf in groups[subj]:
        yf = xf.replace('_x.npy', '_y.npy')
        if not os.path.exists(yf):
            continue
        xs.append(np.load(xf))
        ys.append(_last_step(np.load(yf)))
    if not xs:
        return None, None
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _youden_threshold(scores, y):
    """Ngưỡng tối đa hóa tpr - fpr trên điểm số val nội bộ (không nhìn trộm test)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float(np.median(scores))
    fpr, tpr, thr = roc_curve(y, scores)
    return float(thr[int(np.argmax(tpr - fpr))])


def _score_subject(scores_test, y_test, thr, data_dir, subj, seq_length):
    """Chỉ số mức mẫu + chỉ số sự kiện an toàn đường nối cho điểm số của một đối tượng test."""
    preds = (np.asarray(scores_test) >= thr).astype(np.int64)
    sample = _metrics_from_preds(y_test, preds, thr)
    rec_lengths = recording_lengths(data_dir, subj)
    pred_segs = _split_by_lengths(preds, rec_lengths)
    tgt_segs = _split_by_lengths(y_test, rec_lengths)
    events = event_metrics_from_segments(
        list(zip(tgt_segs, pred_segs)),
        prediction_rate_hz=_prediction_rate_hz(seq_length))
    return {'sample': sample, 'events': events}


def run_baselines(data_dir, seq_length, seed=SEED):
    """Chạy tất cả baseline trên LOSO cho một kích thước cửa sổ.

    Args:
        data_dir: Thư mục các cửa sổ đã xử lý cho kích thước cửa sổ này.
        seq_length: Độ dài cửa sổ (số mẫu).
        seed: Hạt cho việc chọn đối tượng val nội bộ và cho cây quyết định.

    Returns:
        Dict tóm tắt với ``mcc_mean``/``mcc_std`` theo từng mô hình và các chỉ số
        theo từng đối tượng, hoặc ``None`` nếu có ít hơn 3 đối tượng.
    """
    groups = _group_files_by_subject(data_dir)
    subjects = sorted(groups)
    if len(subjects) < 3:
        return None

    models = ('freeze_index', 'logreg', 'tree')
    per_subject = {m: {} for m in models}

    for test_subj in subjects:
        non_test = [s for s in subjects if s != test_subj]
        rng = random.Random(f"{seed}:{test_subj}")
        val_subj = rng.choice(non_test) if len(non_test) > 1 else non_test[0]
        train_subj = [s for s in non_test if s != val_subj]

        X_tr = np.concatenate([_load_subject_windows(groups, s)[0] for s in train_subj], axis=0)
        y_tr = np.concatenate([_load_subject_windows(groups, s)[1] for s in train_subj], axis=0)
        X_va, y_va = _load_subject_windows(groups, val_subj)
        X_te, y_te = _load_subject_windows(groups, test_subj)
        if X_va is None or X_te is None:
            continue

        F_tr, F_va, F_te = _features_for(X_tr), _features_for(X_va), _features_for(X_te)

        # 1) Ngưỡng Freeze-Index — một đặc trưng duy nhất, Youden-J trên val nội bộ.
        thr_fi = _youden_threshold(F_va[:, FI_INDEX], y_va)
        per_subject['freeze_index'][test_subj] = _score_subject(
            F_te[:, FI_INDEX], y_te, thr_fi, data_dir, test_subj, seq_length)

        # 2) ML nông — chuẩn hóa chỉ trên train, Youden-J trên xác suất val nội bộ.
        scaler = StandardScaler().fit(F_tr)
        Zt, Zv, Ze = scaler.transform(F_tr), scaler.transform(F_va), scaler.transform(F_te)
        for name, clf in (('logreg', LogisticRegression(max_iter=1000,
                                                        class_weight='balanced')),
                          ('tree', DecisionTreeClassifier(max_depth=6,
                                                          class_weight='balanced',
                                                          random_state=seed))):
            clf.fit(Zt, y_tr)
            thr = _youden_threshold(clf.predict_proba(Zv)[:, 1], y_va)
            per_subject[name][test_subj] = _score_subject(
                clf.predict_proba(Ze)[:, 1], y_te, thr, data_dir, test_subj, seq_length)

    summary = {'window': seq_length, 'n_subjects': len(subjects), 'models': {}}
    for m in models:
        mccs = [v['sample']['mcc'] for v in per_subject[m].values()]
        if not mccs:
            continue
        summary['models'][m] = {
            'mcc_mean': float(np.mean(mccs)),
            'mcc_std': float(np.std(mccs)),
            'per_subject': per_subject[m],
        }
    return summary


def _print_summary(summary):
    print(f"\n=== Baseline, cửa sổ {summary['window']} "
          f"({summary['n_subjects']} đối tượng) ===")
    for name, m in summary['models'].items():
        print(f"  {name:13s} LOSO MCC mean±std = "
              f"{m['mcc_mean']:+.3f} ± {m['mcc_std']:.3f}")


def main():
    p = argparse.ArgumentParser(description="Các baseline LOSO không-deep của HopeGait.")
    p.add_argument('--window', type=int, default=None)
    args = p.parse_args()
    windows = [args.window] if args.window is not None else WINDOW_SIZES

    out = {}
    for seq in windows:
        data_dir = os.path.join(PROCESSED_DATA_DIR, f'win_{seq}')
        r = run_baselines(data_dir, seq)
        if r is None:
            print(f"Bỏ qua win_{seq}: cần >=3 đối tượng có dữ liệu đã xử lý.")
            continue
        out[f'win_{seq}'] = r
        _print_summary(r)

    if not out:
        print("Không tính được baseline nào. data/processed/win_*/ đã có dữ liệu chưa?")
        return
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, 'baseline_summary.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nĐã ghi tóm tắt baseline -> {path}")


if __name__ == "__main__":
    main()
