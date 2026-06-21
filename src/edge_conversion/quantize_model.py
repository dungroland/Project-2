"""PyTorch -> ONNX -> TF -> TFLite int8 -> header C (script pha edge).

Đọc thiết lập kiến trúc/cửa sổ từ ``config.py`` để đồ thị khớp với checkpoint đã huấn luyện.
Bộ thư viện edge nặng (onnx/onnx_tf/tensorflow) được import trễ (lazy), nên module này import
được bình thường chỉ với các phụ thuộc huấn luyện (unit test cho CLI).

Cách dùng::

    python src/edge_conversion/quantize_model.py --subject 3
    python src/edge_conversion/quantize_model.py --subject 3 --window 128 \\
        --checkpoint models/win_128/hopegait_tcn_best_subj3.pth
"""

import os
import sys
import glob
import argparse


SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import numpy as np
import torch

from config import (MODELS_DIR, PROCESSED_DATA_DIR, NUM_INPUTS, NUM_CHANNELS,
                    KERNEL_SIZE, DROPOUT, DROP_PATH, USE_SE, NUM_CLASSES,
                    WINDOW_SIZES)
from models.tcn_model import HopeGaitTCN
from data_pipeline.dsp import RobustScaler


_EDGE_DEPS_HINT = (
    "Chuyển đổi edge cần bộ thư viện edge tùy chọn. Cài bằng:\n"
    "    pip install -r requirements-edge.txt\n"
    "(hãy cài trong một venv tách biệt với bộ thư viện huấn luyện — các phiên bản "
    "protobuf / TF được ghim xung đột với wheel của PyTorch.)"
)


def _load_edge_deps():
    """Import onnx / onnx_tf / tensorflow một cách trễ (lazy), kèm thông báo lỗi rõ ràng."""
    try:
        import onnx  # noqa: F401
        from onnx_tf.backend import prepare  # noqa: F401
        import tensorflow as tf  # noqa: F401
    except ImportError as e:
        sys.stderr.write(f"LỖI: thiếu phụ thuộc edge ({e}).\n{_EDGE_DEPS_HINT}\n")
        sys.exit(2)
    return onnx, prepare, tf


def representative_data_gen_factory(seq_length, num_inputs, processed_dir,
                                    scaler=None):
    """Trả về một generator sinh ra ~100 mẫu hiệu chuẩn (calibration).

    Ưu tiên các cửa sổ đã tiền xử lý thật từ ``processed_dir/win_<seq_length>/*_x.npy``
    (để các thang int8 phản ánh thống kê tín hiệu thực). Chỉ lùi về nhiễu chuẩn (standard
    normal) khi không có dữ liệu thật nào.

    QUAN TRỌNG: khi truyền ``scaler``, các cửa sổ được co giãn đúng như trong huấn luyện/
    suy luận. Mô hình được huấn luyện trên đầu vào đã chuẩn hóa bằng RobustScaler, nên hiệu
    chuẩn trên cửa sổ thô sẽ đặt dải đầu vào int8 từ sai phân phối và làm phồng sai số lượng
    tử hóa. Hãy truyền scaler của fold.
    """
    win_dir = os.path.join(processed_dir, f'win_{seq_length}')
    real_files = sorted(glob.glob(os.path.join(win_dir, '*_x.npy')))

    def _prep(window):
        w = window.astype(np.float32)
        return scaler.transform(w) if scaler is not None else w

    if real_files:
        def gen():
            yielded = 0
            for path in real_files:
                arr = np.load(path)
                if arr.ndim != 3 or arr.shape[1] != seq_length or arr.shape[2] != num_inputs:
                    continue
                for i in range(arr.shape[0]):
                    if yielded >= 100:
                        return
                    yield [_prep(arr[i:i + 1])]
                    yielded += 1
        return gen

    sys.stderr.write(
        f"CẢNH BÁO: không có dữ liệu hiệu chuẩn tại {win_dir}; lùi về nhiễu ngẫu nhiên. "
        "Các thang int8 sẽ không phản ánh thống kê tín hiệu thực.\n"
    )

    def gen():
        rng = np.random.default_rng(0)
        for _ in range(100):
            yield [rng.standard_normal((1, seq_length, num_inputs)).astype(np.float32)]
    return gen


def convert_to_c_array(tflite_path, header_path):
    """Ghi các byte ``.tflite`` thành một mảng header C cho runtime trên MCU."""
    with open(tflite_path, 'rb') as f:
        tflite_content = f.read()
    hex_lines = []
    for i in range(0, len(tflite_content), 12):
        chunk = tflite_content[i:i + 12]
        hex_lines.append('    ' + ', '.join(f'0x{b:02x}' for b in chunk))
    hex_array = ',\n'.join(hex_lines)

    c_code = f"""#ifndef HOPEGAIT_MODEL_DATA_H
#define HOPEGAIT_MODEL_DATA_H
extern const unsigned char hopegait_model_tflite[];
extern const unsigned int hopegait_model_tflite_len;
const unsigned char hopegait_model_tflite[] = {{
{hex_array}
}};
const unsigned int hopegait_model_tflite_len = {len(tflite_content)};
#endif
"""
    os.makedirs(os.path.dirname(header_path) or '.', exist_ok=True)
    with open(header_path, 'w') as f:
        f.write(c_code)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--subject', required=True,
        help='ID đối tượng có checkpoint cần chuyển đổi (vd "3" hoặc "S03").',
    )
    parser.add_argument(
        '--window', type=int, default=WINDOW_SIZES[0],
        help=f'Độ dài cửa sổ (số mẫu) (mặc định: {WINDOW_SIZES[0]}).',
    )
    parser.add_argument(
        '--checkpoint', default=None,
        help='Đường dẫn tới checkpoint .pth. Mặc định là '
             '<MODELS_DIR>/win_<window>/hopegait_tcn_best_subj<subject>.pth.',
    )
    parser.add_argument(
        '--output-prefix', default=None,
        help='Tiền tố đầu ra; tạo <prefix>.onnx, <prefix>_int8.tflite, '
             '<prefix>_model_data.h. Mặc định là <MODELS_DIR>/hopegait.',
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # Quá trình huấn luyện ghi checkpoint dưới MODELS_DIR/win_<window>/ (xem train.py),
    # nên mặc định ở đó — không phải ở thư mục gốc MODELS_DIR.
    checkpoint = args.checkpoint or os.path.join(
        MODELS_DIR, f'win_{args.window}', f'hopegait_tcn_best_subj{args.subject}.pth'
    )
    if not os.path.exists(checkpoint):
        sys.stderr.write(
            f"LỖI: không tìm thấy checkpoint tại {checkpoint}. Hãy huấn luyện trước hoặc "
            f"truyền --checkpoint một cách tường minh.\n"
        )
        sys.exit(1)

    output_prefix = args.output_prefix or os.path.join(MODELS_DIR, 'hopegait')
    onnx_path = f'{output_prefix}.onnx'
    tf_dir = f'{output_prefix}_tf'
    tflite_path = f'{output_prefix}_int8.tflite'
    header_path = f'{output_prefix}_model_data.h'

    onnx_mod, prepare, tf = _load_edge_deps()

    device = torch.device('cpu')
    model = HopeGaitTCN(
        num_inputs=NUM_INPUTS,
        num_channels=tuple(NUM_CHANNELS),
        kernel_size=KERNEL_SIZE,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        drop_path=DROP_PATH,
        use_se=USE_SE,
    )
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    os.makedirs(os.path.dirname(onnx_path) or '.', exist_ok=True)
    dummy_input = torch.randn(1, args.window, NUM_INPUTS)
    torch.onnx.export(
        model, dummy_input, onnx_path,
        export_params=True, opset_version=13,
        do_constant_folding=True,
        input_names=['input'], output_names=['output'],
    )
    print(f"Đã ghi ONNX: {onnx_path}")

    onnx_model = onnx_mod.load(onnx_path)
    prepare(onnx_model).export_graph(tf_dir)
    print(f"Đã ghi TF SavedModel: {tf_dir}")

    # Hiệu chuẩn trên các cửa sổ được co giãn bằng CÙNG scaler của fold mà mô hình đã huấn
    # luyện. Không có nó, dải đầu vào int8 đến từ phân phối thô và sai số lượng tử hóa bị
    # phồng lên một cách giả tạo.
    scaler_path = os.path.join(MODELS_DIR, f'win_{args.window}',
                               f'scaler_subj{args.subject}.npz')
    calib_scaler = None
    if os.path.exists(scaler_path):
        calib_scaler = RobustScaler.load(scaler_path)
    else:
        sys.stderr.write(
            f"CẢNH BÁO: không có scaler tại {scaler_path}; hiệu chuẩn trên cửa sổ THÔ. "
            "Dải đầu vào int8 sẽ không khớp với đầu vào đã co giãn mà mô hình mong đợi — "
            "hãy huấn luyện fold trước để scaler tồn tại.\n"
        )

    converter = tf.lite.TFLiteConverter.from_saved_model(tf_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen_factory(
        args.window, NUM_INPUTS, PROCESSED_DATA_DIR, scaler=calib_scaler,
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()

    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"Đã ghi TFLite int8: {tflite_path} ({len(tflite_model)} byte)")

    convert_to_c_array(tflite_path, header_path)
    print(f"Đã ghi header C: {header_path}")


if __name__ == "__main__":
    main()
