"""Đánh giá LOSO.

Báo cáo ba điểm vận hành theo từng fold — @0.5, @fold-Youden (ngưỡng trung thực được chọn
trên tập val nội bộ, không nhìn trộm test), và @hậu-xử-lý (làm mượt theo từng bản ghi +
hysteresis) — cùng các chỉ số mức mẫu (độ nhạy/độ đặc hiệu/F1/MCC/PR-AUC/ROC-AUC) và các
chỉ số mức sự kiện (tỷ lệ phát hiện episode, độ trễ, số báo động giả/giờ) mô tả trải nghiệm
tạo tín hiệu (cueing).
"""

import os
import sys
import json
import numpy as np
import torch

from sklearn.metrics import (confusion_matrix, f1_score, matthews_corrcoef,
                             average_precision_score, roc_auc_score)

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from config import (WINDOW_SIZES, PROCESSED_DATA_DIR, MODELS_DIR, BATCH_SIZE,
                    NUM_CHANNELS, KERNEL_SIZE, DROPOUT, NUM_INPUTS, NUM_CLASSES, SEED,
                    DROP_PATH, USE_SE, SMOOTH_WINDOW, HYSTERESIS_LOW, HYSTERESIS_HIGH,
                    SAMPLING_RATE, WINDOW_OVERLAP)
from data_pipeline.dataset import (create_loso_dataloaders, get_all_subjects,
                                   recording_lengths)
from data_pipeline.dsp import RobustScaler
from models.tcn_model import HopeGaitTCN
from inference.postprocess import postprocess_predictions


def _collect_probs(model, loader, device):
    probs, targets = [], []
    model.eval()
    with torch.no_grad():
        for x, y_dense in loader:
            x = x.to(device)
            logits = model(x)
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            # y_dense có dạng (B, T) — cột cuối là nhãn nhân quả.
            targets.append(y_dense[:, -1].numpy() if y_dense.dim() == 2 else y_dense.numpy())
    if not probs:
        return np.array([]), np.array([])
    return np.concatenate(probs), np.concatenate(targets)


def _metrics_from_preds(targets, preds, threshold):
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f1 = f1_score(targets, preds, zero_division=0)
    mcc_defined = (tp + fn) > 0 and (tn + fp) > 0 and (tp + fp) > 0 and (tn + fn) > 0
    mcc = matthews_corrcoef(targets, preds) if mcc_defined else 0.0
    return {'threshold': float(threshold),
            'sensitivity': float(sens), 'specificity': float(spec),
            'f1': float(f1), 'mcc': float(mcc),
            'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)}


def _metrics_at_threshold(targets, probs, thr):
    preds = (probs >= thr).astype(np.int64)
    return _metrics_from_preds(targets, preds, thr)


def _find_runs(arr, value):
    """Chỉ số các đoạn liên tiếp bằng `value` trong mảng 1 chiều. Trả về danh sách các
    cặp chỉ số (start, end) bao gồm cả hai đầu.
    """
    arr = np.asarray(arr).astype(np.int64)
    runs = []
    n = len(arr)
    i = 0
    while i < n:
        if arr[i] == value:
            j = i
            while j < n and arr[j] == value:
                j += 1
            runs.append((i, j - 1))
            i = j
        else:
            i += 1
    return runs


def _event_counts(targets, preds):
    """Số đếm episode thô cho MỘT bản ghi liên tục.

    Trả về (n_episodes, n_detected, latencies_samples, false_alarms,
    non_fog_samples). Gộp các số đếm này qua nhiều bản ghi là cách DUY NHẤT đúng để tính
    chỉ số mức sự kiện — nếu ghép các bản ghi trước sẽ hợp nhất episode qua các đường nối
    và đếm sai số phát hiện/báo động giả.
    """
    targets = np.asarray(targets).astype(np.int64)
    preds = np.asarray(preds).astype(np.int64)
    target_episodes = _find_runs(targets, 1)
    pred_alarms = _find_runs(preds, 1)

    detected = 0
    latencies = []
    for start, end in target_episodes:
        # Dự đoán dương đầu tiên bên trong episode được tính là một lần phát hiện.
        # Bất kỳ dự đoán dương nào *trước* khi episode bắt đầu là báo động giả, không phải
        # phát hiện — ta chỉ xét trong [start, end].
        hits = np.where(preds[start:end + 1] == 1)[0]
        if hits.size > 0:
            detected += 1
            latencies.append(int(hits[0]))

    false_alarms = 0
    for ps, pe in pred_alarms:
        # Chồng lấn = không phải (pe < target_start HOẶC ps > target_end). Một đoạn dự đoán
        # chồng lấn bất kỳ episode mục tiêu nào thì không phải báo động giả.
        overlapped = any(not (pe < ts or ps > te) for ts, te in target_episodes)
        if not overlapped:
            false_alarms += 1

    non_fog_samples = int((targets == 0).sum())
    return len(target_episodes), detected, latencies, false_alarms, non_fog_samples


def _format_event_metrics(n_episodes, detected, latencies, false_alarms,
                          non_fog_samples, prediction_rate_hz):
    detection_rate = detected / n_episodes if n_episodes > 0 else 0.0
    mean_lat_s = float(np.mean(latencies)) / prediction_rate_hz if latencies else None
    median_lat_s = float(np.median(latencies)) / prediction_rate_hz if latencies else None
    non_fog_hours = non_fog_samples / prediction_rate_hz / 3600.0
    fa_per_hour = false_alarms / non_fog_hours if non_fog_hours > 0 else None
    return {
        'n_episodes': int(n_episodes),
        'episode_detection_rate': float(detection_rate),
        'mean_detection_latency_s': mean_lat_s,
        'median_detection_latency_s': median_lat_s,
        'false_alarms': int(false_alarms),
        'false_alarms_per_hour': fa_per_hour,
    }


def event_level_metrics(targets, preds, prediction_rate_hz=1.0):
    """Chỉ số mức episode cho một luồng liên tục duy nhất.

    Mỗi đoạn liên tục gồm các số 1 trong `targets` là một episode FoG. Một episode được
    tính là đã phát hiện nếu có bất kỳ dự đoán dương nào rơi vào [start, end]; độ trễ phát
    hiện là chỉ số của dự đoán dương đầu tiên đó chia cho `prediction_rate_hz`. Một đoạn dự
    đoán không chồng lấn bất kỳ episode mục tiêu nào là một báo động giả, được chuẩn hóa
    theo số báo động/giờ không-FoG. Với nhiều bản ghi hãy dùng `event_metrics_from_segments`.
    """
    targets = np.asarray(targets)
    preds = np.asarray(preds)
    if len(targets) == 0 or len(preds) != len(targets):
        return _format_event_metrics(0, 0, [], 0, 0, prediction_rate_hz)
    n_epi, det, lat, fa, nf = _event_counts(targets, preds)
    return _format_event_metrics(n_epi, det, lat, fa, nf, prediction_rate_hz)


def event_metrics_from_segments(segments, prediction_rate_hz=1.0):
    """Gộp chỉ số sự kiện qua nhiều bản ghi mà không vượt đường nối.

    `segments` là một iterable gồm các cặp (targets, preds), mỗi bản ghi một cặp.
    Số đếm episode, số phát hiện, độ trễ và báo động giả được cộng/gộp qua các đoạn để một
    episode FoG bị ranh giới bản ghi cắt đôi không bao giờ bị hợp nhất với bản ghi kế tiếp.
    """
    tot_epi = tot_det = tot_fa = tot_nonfog = 0
    latencies = []
    for t, p in segments:
        t = np.asarray(t)
        p = np.asarray(p)
        if len(t) == 0 or len(p) != len(t):
            continue
        n_epi, det, lat, fa, nf = _event_counts(t, p)
        tot_epi += n_epi
        tot_det += det
        latencies.extend(lat)
        tot_fa += fa
        tot_nonfog += nf
    return _format_event_metrics(tot_epi, tot_det, latencies, tot_fa,
                                 tot_nonfog, prediction_rate_hz)


def _prediction_rate_hz(seq_length):
    """Dự đoán đến với tần suất fs / step, trong đó step = window * (1 - overlap)."""
    step_samples = max(1, int(seq_length * (1.0 - WINDOW_OVERLAP)))
    return float(SAMPLING_RATE) / step_samples


def _split_by_lengths(arr, lengths):
    """Tách luồng đã ghép của một đối tượng thành các đoạn theo từng bản ghi.

    Lùi về một đoạn duy nhất nếu `lengths` thiếu hoặc không nhất quán với độ dài mảng, để
    một sai khác metadata suy giảm nhẹ nhàng thay vì làm chương trình sập (chỉ quay về hành
    vi cũ là vượt đường nối).
    """
    arr = np.asarray(arr)
    if not lengths or int(sum(lengths)) != len(arr):
        return [arr]
    return np.split(arr, np.cumsum(lengths)[:-1])


def _load_fold_threshold(meta_path, fallback=0.5):
    if not os.path.exists(meta_path):
        return fallback
    with open(meta_path) as f:
        meta = json.load(f)
    return float(meta.get('val_threshold', fallback))


def evaluate_fold(test_subject, seq_length):
    """Nạp mô hình/scaler của một fold và chấm điểm tập test của nó.

    Returns:
        ``(probs, targets, meta, fold_threshold, rec_lengths)``, hoặc ``None`` nếu
        thiếu checkpoint hoặc scaler.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    target_dir = os.path.join(MODELS_DIR, f'win_{seq_length}')
    model_path = os.path.join(target_dir, f'hopegait_tcn_best_subj{test_subject}.pth')
    scaler_path = os.path.join(target_dir, f'scaler_subj{test_subject}.npz')
    meta_path = os.path.join(target_dir, f'fold_meta_subj{test_subject}.json')
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None

    data_dir = os.path.join(PROCESSED_DATA_DIR, f'win_{seq_length}')
    scaler = RobustScaler.load(scaler_path)
    _, _, test_loader, _, meta = create_loso_dataloaders(
        data_dir, test_subject=test_subject, batch_size=BATCH_SIZE,
        scaler=scaler, augment_train=False, seed=SEED)

    model = HopeGaitTCN(num_inputs=NUM_INPUTS, num_channels=NUM_CHANNELS,
                        kernel_size=KERNEL_SIZE, num_classes=NUM_CLASSES,
                        dropout=DROPOUT, drop_path=DROP_PATH, use_se=USE_SE).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    probs, targets = _collect_probs(model, test_loader, device)
    fold_threshold = _load_fold_threshold(meta_path)
    # Số cửa sổ theo từng bản ghi (cùng thứ tự với luồng test đã ghép) để hậu xử lý/
    # chỉ số sự kiện không bao giờ vượt qua đường nối giữa các bản ghi.
    rec_lengths = recording_lengths(data_dir, test_subject)
    return probs, targets, meta, fold_threshold, rec_lengths


def evaluate_window(seq_length):
    """Gộp chỉ số LOSO theo từng đối tượng cho một kích thước cửa sổ.

    Returns:
        Một dict tóm tắt (chỉ số gộp và theo từng đối tượng, chỉ số sự kiện, các AUC,
        trung bình +/- độ lệch chuẩn), hoặc ``None`` nếu không có fold nào được đánh giá.
    """
    data_dir = os.path.join(PROCESSED_DATA_DIR, f'win_{seq_length}')
    subjects = get_all_subjects(data_dir)
    if not subjects:
        return None

    per_subject = {}
    agg_targets, agg_probs = [], []
    pp_preds_all, pp_targets_all = [], []
    # (targets, preds) theo từng bản ghi trên tất cả đối tượng, để gộp chỉ số sự kiện
    # an toàn theo đường nối.
    seg_pairs_all = []

    band = max(0.0, HYSTERESIS_HIGH - HYSTERESIS_LOW)
    pred_rate_hz = _prediction_rate_hz(seq_length)

    for subj in subjects:
        r = evaluate_fold(subj, seq_length)
        if r is None:
            continue
        probs, targets, _, fold_thr, rec_lengths = r
        if len(targets) == 0:
            continue

        raw = _metrics_at_threshold(targets, probs, fold_thr)

        # Hậu xử lý theo từng bản ghi để máy trạng thái hysteresis và việc đếm episode
        # không bao giờ vượt qua ranh giới bản ghi (hợp đồng của postprocess.py). Chỉ số
        # mức mẫu vẫn được tính trên luồng đã ghép.
        prob_segs = _split_by_lengths(probs, rec_lengths)
        tgt_segs = _split_by_lengths(targets, rec_lengths)
        pp_segs = [postprocess_predictions(
            ps, threshold=fold_thr, smooth_window=SMOOTH_WINDOW,
            hysteresis_band=band)[0] for ps in prob_segs]
        pp_preds = (np.concatenate(pp_segs) if pp_segs
                    else np.array([], dtype=np.int64))
        pp = _metrics_from_preds(targets, pp_preds, fold_thr)

        subj_seg_pairs = list(zip(tgt_segs, pp_segs))
        events_pp = event_metrics_from_segments(subj_seg_pairs,
                                                prediction_rate_hz=pred_rate_hz)

        per_subject[subj] = {
            'at_fold_threshold': raw,
            'at_postprocessed': pp,
            'events_at_postprocessed': events_pp,
        }
        agg_targets.append(targets)
        agg_probs.append(probs)
        pp_preds_all.append(pp_preds)
        pp_targets_all.append(targets)
        seg_pairs_all.extend(subj_seg_pairs)

    if not per_subject:
        return None

    t = np.concatenate(agg_targets)
    p = np.concatenate(agg_probs)
    at_05 = _metrics_at_threshold(t, p, 0.5)
    pp_preds_cat = np.concatenate(pp_preds_all)
    pp_targets_cat = np.concatenate(pp_targets_all)
    at_pp = _metrics_from_preds(pp_targets_cat, pp_preds_cat, threshold=float('nan'))

    pr_auc = float(average_precision_score(t, p)) if len(np.unique(t)) > 1 else 0.0
    roc_auc = float(roc_auc_score(t, p)) if len(np.unique(t)) > 1 else 0.0

    # Gộp chỉ số mức sự kiện trên mọi bản ghi (an toàn đường nối): cộng số đếm episode
    # theo từng bản ghi thay vì quét trên một luồng đã ghép.
    events_agg = event_metrics_from_segments(seg_pairs_all,
                                             prediction_rate_hz=pred_rate_hz)

    # Phương sai LOSO: độ phân tán giữa các fold quan trọng ngang với con số gộp
    # (một đối tượng gần như bằng 0 sẽ vô hình trong MCC gộp).
    pp_mccs = [v['at_postprocessed']['mcc'] for v in per_subject.values()]
    fold_mccs = [v['at_fold_threshold']['mcc'] for v in per_subject.values()]

    return {
        'window': seq_length,
        'n_subjects': len(per_subject),
        'prediction_rate_hz': pred_rate_hz,
        'at_0.5': at_05,
        'at_postprocessed': at_pp,
        'events_at_postprocessed': events_agg,
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'mcc_mean': float(np.mean(pp_mccs)),
        'mcc_std': float(np.std(pp_mccs)),
        'fold_mcc_mean': float(np.mean(fold_mccs)),
        'fold_mcc_std': float(np.std(fold_mccs)),
        'smooth_window': SMOOTH_WINDOW,
        'hysteresis_band': band,
        'per_subject': per_subject,
    }


def _print_summary(r):
    w = r['window']
    print(f"\n=== Cửa sổ {w} ({r['n_subjects']} đối tượng, "
          f"prediction_rate={r['prediction_rate_hz']:.2f} Hz) ===")
    a = r['at_0.5']
    print(f"  @0.5      sens={a['sensitivity']*100:5.1f}%  spec={a['specificity']*100:5.1f}%  "
          f"F1={a['f1']:.3f}  MCC={a['mcc']:+.3f}")
    b = r['at_postprocessed']
    print(f"  @hau-xu-ly sens={b['sensitivity']*100:5.1f}%  spec={b['specificity']*100:5.1f}%  "
          f"F1={b['f1']:.3f}  MCC={b['mcc']:+.3f}  (smooth={r['smooth_window']}, band={r['hysteresis_band']:.2f})")
    print(f"  PR-AUC={r['pr_auc']:.3f}  ROC-AUC={r['roc_auc']:.3f}")
    print(f"  LOSO MCC (pp) mean±std = {r['mcc_mean']:+.3f} ± {r['mcc_std']:.3f}  "
          f"(fold-thr {r['fold_mcc_mean']:+.3f} ± {r['fold_mcc_std']:.3f})")
    e = r['events_at_postprocessed']
    mean_lat = f"{e['mean_detection_latency_s']:.2f} s" if e['mean_detection_latency_s'] is not None else "n/a"
    fa_hr = f"{e['false_alarms_per_hour']:.2f}" if e['false_alarms_per_hour'] is not None else "n/a"
    print(f"  su kien   n_episodes={e['n_episodes']}  detected={e['episode_detection_rate']*100:5.1f}%  "
          f"mean_latency={mean_lat}  false_alarms/h={fa_hr}")


REPORTS_DIR = os.path.join(os.path.dirname(SRC_DIR), 'reports')


def _write_results_table(summary, path):
    """Bảng kết quả LOSO theo từng đối tượng (markdown) cho báo cáo kỹ thuật."""
    lines = ["# HopeGait — Kết quả LOSO (điểm vận hành sau hậu xử lý)", ""]
    for key, r in summary.items():
        lines.append(f"## Cửa sổ {r['window']} — {r['n_subjects']} đối tượng")
        lines.append("")
        lines.append(f"MCC sau hậu xử lý trên các fold: "
                     f"**{r['mcc_mean']:+.3f} ± {r['mcc_std']:.3f}** "
                     f"(PR-AUC {r['pr_auc']:.3f}, ROC-AUC {r['roc_auc']:.3f}).")
        lines.append("")
        lines.append("| Đối tượng | MCC (fold-thr) | MCC (pp) | Độ nhạy (pp) | "
                     "Độ đặc hiệu (pp) | Episode | Phát hiện | FA/h |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for subj, v in sorted(r['per_subject'].items()):
            ft = v['at_fold_threshold']
            pp = v['at_postprocessed']
            ev = v['events_at_postprocessed']
            fa = ev['false_alarms_per_hour']
            fa_s = f"{fa:.2f}" if fa is not None else "n/a"
            lines.append(
                f"| {subj} | {ft['mcc']:+.3f} | {pp['mcc']:+.3f} | "
                f"{pp['sensitivity']*100:.1f}% | {pp['specificity']*100:.1f}% | "
                f"{ev['n_episodes']} | {ev['episode_detection_rate']*100:.1f}% | "
                f"{fa_s} |")
        lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def sweep_postproc(seq_length, smooth_windows=(1, 3, 5), bands=(0.0, 0.05, 0.10)):
    """Chấm điểm lại hậu xử lý trên lưới (smooth_window x hysteresis_band).

    Không huấn luyện lại: tái dùng xác suất đã lưu + ngưỡng đã đóng băng của mỗi fold, chỉ
    tính lại phần làm mượt + hysteresis rẻ tiền. Làm mượt dài hơn một episode FoG sẽ xóa
    mất các episode ngắn (đòn bẩy chủ đạo tại 1 Hz / episode ~4 s); band đánh đổi độ đặc hiệu
    (FoG dính) lấy việc khử rung nhiễu chập chờn.
    """
    data_dir = os.path.join(PROCESSED_DATA_DIR, f'win_{seq_length}')
    folds = []
    for subj in get_all_subjects(data_dir):
        r = evaluate_fold(subj, seq_length)
        if r is None:
            continue
        probs, targets, _, fold_thr, rec_lengths = r
        if len(targets) == 0:
            continue
        folds.append((subj, probs, targets, fold_thr, rec_lengths))
    if not folds:
        return

    print(f"\n=== Quét hậu xử lý (cửa sổ {seq_length}) — MCC pp trung bình theo đối tượng ===")
    print("  smooth\\band | " + " | ".join(f"{b:.2f}" for b in bands))
    for sw in smooth_windows:
        cells = []
        for band in bands:
            per_subj = []
            for _, probs, targets, fold_thr, rec_lengths in folds:
                prob_segs = _split_by_lengths(probs, rec_lengths)
                pp_segs = [postprocess_predictions(
                    ps, threshold=fold_thr, smooth_window=sw,
                    hysteresis_band=band)[0] for ps in prob_segs]
                pp_preds = (np.concatenate(pp_segs) if pp_segs
                            else np.array([], dtype=np.int64))
                per_subj.append(_metrics_from_preds(targets, pp_preds, fold_thr)['mcc'])
            cells.append(f"{np.mean(per_subj):+.3f}")
        print(f"  sw={sw:<8} | " + " | ".join(cells))


def main():
    summary = {}
    for seq in WINDOW_SIZES:
        r = evaluate_window(seq)
        if r is None:
            continue
        summary[f'win_{seq}'] = r
        _print_summary(r)
        sweep_postproc(seq)

    if not summary:
        print("Không có mô hình nào được đánh giá. Quá trình huấn luyện đã hoàn tất chưa?")
        return

    os.makedirs(MODELS_DIR, exist_ok=True)
    out = os.path.join(MODELS_DIR, 'evaluation_summary.json')
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nĐã ghi tóm tắt -> {out}")

    table_path = os.path.join(REPORTS_DIR, 'results_table.md')
    _write_results_table(summary, table_path)
    print(f"Đã ghi bảng kết quả theo từng đối tượng -> {table_path}")

    best = max(summary.values(), key=lambda r: r['at_postprocessed']['mcc'])
    print(f"Cửa sổ tốt nhất theo MCC sau hậu xử lý: {best['window']} "
          f"(MCC={best['at_postprocessed']['mcc']:+.3f})")


if __name__ == "__main__":
    main()
