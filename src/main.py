"""Pipeline pha "Brain": tiền xử lý -> huấn luyện FP32 -> đánh giá -> (tùy chọn) lượng tử hóa."""

import os
import sys
import glob
import argparse
import subprocess

from config import WINDOW_SIZES, PROCESSED_DATA_DIR, MODELS_DIR, SRC_DIR


def is_preprocessed():
    if not os.path.exists(PROCESSED_DATA_DIR):
        return False
    for seq in WINDOW_SIZES:
        target = os.path.join(PROCESSED_DATA_DIR, f'win_{seq}')
        if not os.path.exists(target) or not glob.glob(os.path.join(target, '*.npy')):
            return False
    return True


def run_script(name, path, extra_args=None):
    print(f"\n--- Đang chạy: {name} ---")
    cmd = [sys.executable, path]
    if extra_args:
        cmd.extend(extra_args)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Lỗi: {name} thất bại. Dừng pipeline.", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Pipeline HopeGait.")
    parser.add_argument('--force-preprocess', action='store_true')
    parser.add_argument('--skip-train', action='store_true')
    parser.add_argument('--skip-eval', action='store_true')
    parser.add_argument(
        '--quantize', action='store_true',
        help='Sau khi đánh giá, chạy edge_conversion/quantize_model.py để tạo '
             'TFLite int8 + header C. Cần `pip install -r requirements-edge.txt`.',
    )
    parser.add_argument(
        '--subject', default=None,
        help='ID đối tượng cho bước lượng tử hóa (bắt buộc khi dùng --quantize).',
    )
    args = parser.parse_args()

    if args.quantize and not args.subject:
        parser.error("--quantize cần kèm --subject <id>.")

    preprocess_script = os.path.join(SRC_DIR, 'data_pipeline', 'preprocess.py')
    train_script = os.path.join(SRC_DIR, 'training', 'train.py')
    eval_script = os.path.join(SRC_DIR, 'training', 'evaluate.py')
    quantize_script = os.path.join(SRC_DIR, 'edge_conversion', 'quantize_model.py')

    if args.force_preprocess or not is_preprocessed():
        run_script("Tiền xử lý dữ liệu", preprocess_script)
    else:
        print("Đã phát hiện dữ liệu tiền xử lý. Bỏ qua bước Tiền xử lý. (dùng --force-preprocess để làm lại)")

    if not args.skip_train:
        run_script("Huấn luyện TCN (FP32)", train_script)
    if not args.skip_eval:
        run_script("Đánh giá mô hình", eval_script)

    if args.quantize:
        run_script(
            "Lượng tử hóa Edge (TFLite int8 + header C)",
            quantize_script,
            extra_args=['--subject', args.subject, '--window', str(WINDOW_SIZES[0])],
        )
        print(f"\nĐã ghi artifact edge vào {MODELS_DIR}/ "
              f"(hopegait.onnx, hopegait_int8.tflite, hopegait_model_data.h).")
    else:
        print("\nHoàn tất pha Brain của HopeGait.")
        print("Tiếp theo: chạy lại với `--quantize --subject <id>` cho pha Edge "
              "(cần requirements-edge.txt).")


if __name__ == "__main__":
    main()
