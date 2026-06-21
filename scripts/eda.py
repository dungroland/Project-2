"""EDA bộ dữ liệu cho phần Phân tích bài toán của báo cáo (giai đoạn 1).

Đặc tả các cửa sổ Stanford NMBL đã tiền xử lý: mất cân bằng lớp, tỷ lệ FoG theo từng đối
tượng, và phân bố độ dài episode FoG. Ghi các hình vào reports/figures/ và một bản tóm tắt
markdown vào reports/eda_summary.md.

Thống kê episode được tính theo từng bản ghi (dùng ranh giới bản ghi) để một episode không
bao giờ bị đếm sai qua đường nối giữa các bản ghi — cùng quy ước với chỉ số sự kiện của bộ
đánh giá.

Chạy (sau khi tiền xử lý):
    python scripts/eda.py            # tất cả kích thước cửa sổ trong config
    python scripts/eda.py --window 128
"""

import os
import sys
import json
import argparse
import numpy as np

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from config import (WINDOW_SIZES, PROCESSED_DATA_DIR, SAMPLING_RATE,
                    WINDOW_OVERLAP)
from data_pipeline.dataset import (_group_files_by_subject, _last_step,
                                   recording_lengths)
from training.evaluate import _find_runs, _split_by_lengths

REPORTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'reports'))
FIG_DIR = os.path.join(REPORTS_DIR, 'figures')


def _step_seconds(seq_length):
    step_samples = max(1, int(seq_length * (1.0 - WINDOW_OVERLAP)))
    return step_samples / float(SAMPLING_RATE)


def collect_stats(data_dir, seq_length):
    """Thu thập thống kê theo từng đối tượng và theo episode cho một kích thước cửa sổ.

    Returns:
        Dict thống kê (số đếm, tỷ lệ, độ dài episode theo từng bản ghi, phân tích theo
        từng đối tượng), hoặc ``None`` nếu không tìm thấy đối tượng nào.
    """
    groups = _group_files_by_subject(data_dir)
    subjects = sorted(groups)
    if not subjects:
        return None

    step_s = _step_seconds(seq_length)
    per_subject = {}
    episode_lengths_s = []  # gộp trên tất cả đối tượng/bản ghi
    total_pos = total_n = 0

    for subj in subjects:
        labels = []
        for xf in groups[subj]:
            yf = xf.replace('_x.npy', '_y.npy')
            if not os.path.exists(yf):
                continue
            labels.append(_last_step(np.load(yf)))
        if not labels:
            continue
        y = np.concatenate(labels).astype(np.int64)
        rec_lengths = recording_lengths(data_dir, subj)

        # Episode theo từng bản ghi (không hợp nhất qua đường nối).
        for seg in _split_by_lengths(y, rec_lengths):
            for start, end in _find_runs(seg, 1):
                episode_lengths_s.append((end - start + 1) * step_s)

        n_pos = int(y.sum())
        per_subject[subj] = {
            'n_windows': int(len(y)),
            'pos_rate': float(np.mean(y)),
            'n_fog_windows': n_pos,
        }
        total_pos += n_pos
        total_n += len(y)

    return {
        'window': seq_length,
        'n_subjects': len(per_subject),
        'overall_pos_rate': (total_pos / total_n) if total_n else 0.0,
        'n_windows': total_n,
        'n_episodes': len(episode_lengths_s),
        'episode_lengths_s': episode_lengths_s,
        'per_subject': per_subject,
    }


def make_figures(stats):
    """Ghi các hình cân bằng lớp, tỷ lệ theo từng đối tượng, và độ dài episode."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(FIG_DIR, exist_ok=True)
    w = stats['window']

    # 1) Mất cân bằng lớp.
    pos = stats['overall_pos_rate']
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(['không-FoG', 'FoG'], [1 - pos, pos], color=['#4c72b0', '#c44e52'])
    ax.set_ylabel('tỷ lệ cửa sổ')
    ax.set_title(f'Cân bằng lớp (cửa sổ {w}) — FoG {pos*100:.1f}%')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f'class_balance_win{w}.png'), dpi=120)
    plt.close(fig)

    # 2) Tỷ lệ FoG theo từng đối tượng.
    subs = sorted(stats['per_subject'])
    rates = [stats['per_subject'][s]['pos_rate'] * 100 for s in subs]
    fig, ax = plt.subplots(figsize=(max(5, len(subs) * 0.5), 3))
    ax.bar(subs, rates, color='#c44e52')
    ax.axhline(stats['overall_pos_rate'] * 100, ls='--', c='k', lw=1,
               label='tổng thể')
    ax.set_ylabel('% cửa sổ FoG')
    ax.set_title(f'Tỷ lệ FoG theo từng đối tượng (cửa sổ {w})')
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=60, ha='right', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f'per_subject_prevalence_win{w}.png'), dpi=120)
    plt.close(fig)

    # 3) Phân bố độ dài episode.
    lengths = stats['episode_lengths_s']
    if lengths:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.hist(lengths, bins=30, color='#55a868')
        ax.set_xlabel('độ dài episode FoG (s)')
        ax.set_ylabel('số lượng')
        ax.set_title(f'Độ dài episode (cửa sổ {w}) — n={len(lengths)}')
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f'episode_lengths_win{w}.png'), dpi=120)
        plt.close(fig)


def write_summary(all_stats, path):
    """Ghi bản tóm tắt EDA dạng markdown (thống kê theo cửa sổ + bảng theo đối tượng)."""
    lines = ["# HopeGait — EDA bộ dữ liệu (Stanford NMBL)", ""]
    for stats in all_stats:
        w = stats['window']
        lengths = np.array(stats['episode_lengths_s']) if stats['episode_lengths_s'] else np.array([0.0])
        lines += [
            f"## Cửa sổ {w}",
            "",
            f"- Số đối tượng: {stats['n_subjects']}",
            f"- Số cửa sổ: {stats['n_windows']:,}",
            f"- Tỷ lệ FoG tổng thể: {stats['overall_pos_rate']*100:.2f}%",
            f"- Số episode FoG: {stats['n_episodes']}",
            f"- Độ dài episode (s): trung vị {np.median(lengths):.1f}, "
            f"trung bình {np.mean(lengths):.1f}, lớn nhất {np.max(lengths):.1f}",
            "",
            "| Đối tượng | Số cửa sổ | FoG % |",
            "|---|---|---|",
        ]
        for s in sorted(stats['per_subject']):
            v = stats['per_subject'][s]
            lines.append(f"| {s} | {v['n_windows']} | {v['pos_rate']*100:.1f}% |")
        lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description="EDA bộ dữ liệu HopeGait.")
    p.add_argument('--window', type=int, default=None)
    args = p.parse_args()
    windows = [args.window] if args.window is not None else WINDOW_SIZES

    all_stats = []
    for seq in windows:
        data_dir = os.path.join(PROCESSED_DATA_DIR, f'win_{seq}')
        stats = collect_stats(data_dir, seq)
        if stats is None:
            print(f"Không có dữ liệu đã xử lý tại {data_dir}; bỏ qua.")
            continue
        make_figures(stats)
        all_stats.append(stats)
        print(f"cửa sổ {seq}: {stats['n_subjects']} đối tượng, "
              f"FoG {stats['overall_pos_rate']*100:.2f}%, "
              f"{stats['n_episodes']} episode")

    if not all_stats:
        print("Không có gì để tóm tắt. Hãy chạy tiền xử lý trước.")
        return
    summary_path = os.path.join(REPORTS_DIR, 'eda_summary.md')
    write_summary(all_stats, summary_path)
    # Bỏ các mảng độ dài episode thô khỏi JSON để giữ file nhỏ gọn.
    compact = [{k: v for k, v in s.items() if k != 'episode_lengths_s'}
               for s in all_stats]
    with open(os.path.join(REPORTS_DIR, 'eda_summary.json'), 'w') as f:
        json.dump(compact, f, indent=2)
    print(f"Hình -> {FIG_DIR}\nTóm tắt -> {summary_path}")


if __name__ == "__main__":
    main()
