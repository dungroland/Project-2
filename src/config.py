"""Cấu hình: biến môi trường > YAML > giá trị mặc định trong mã."""

import os
import yaml
import json

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SRC_DIR, '..'))

DATA_DIR = os.environ.get('HOPEGAIT_DATA_DIR', os.path.join(BASE_DIR, 'data'))
RAW_DATA_DIR = os.environ.get('HOPEGAIT_RAW_DATA_DIR', os.path.join(DATA_DIR, 'raw'))
PROCESSED_DATA_DIR = os.environ.get('HOPEGAIT_PROCESSED_DATA_DIR', os.path.join(DATA_DIR, 'processed'))
MODELS_DIR = os.environ.get('HOPEGAIT_MODELS_DIR', os.path.join(BASE_DIR, 'models'))

DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, 'config', 'training_config.yaml')
CONFIG_PATH = os.environ.get('HOPEGAIT_CONFIG_PATH', DEFAULT_CONFIG_PATH)

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, 'r') as f:
        _cfg = yaml.safe_load(f) or {}
else:
    _cfg = {}


def get_config(env_name, yaml_key, default, parser=None):
    """Phân giải một thiết lập theo thứ tự ưu tiên: biến môi trường > YAML > mặc định.

    Args:
        env_name: Tên biến môi trường (ưu tiên cao nhất).
        yaml_key: Khóa trong file cấu hình YAML.
        default: Giá trị dự phòng.
        parser: Hàm tùy chọn để ép kiểu chuỗi biến môi trường.

    Returns:
        Giá trị cấu hình đã phân giải.
    """
    env_val = os.environ.get(env_name)
    if env_val is not None:
        if parser:
            try:
                return parser(env_val)
            except Exception:
                pass
        return env_val
    return _cfg.get(yaml_key, default)


# --- Pipeline tín hiệu / đặc trưng ---
# Giá trị mặc định khớp với bộ dữ liệu gốc stanfordnmbl/imu-fog-detection:
#   FREQ_SAMPLED = 128 Hz, FREQ_DESIRED = 64 Hz, WINDOW_DUR = 2 s
# Sau khi resample về FREQ_DESIRED, một cửa sổ 2 giây bằng 128 mẫu.
RAW_SAMPLING_RATE = get_config('HOPEGAIT_RAW_SAMPLING_RATE', 'raw_sampling_rate', 128.0, parser=float)
SAMPLING_RATE = get_config('HOPEGAIT_SAMPLING_RATE', 'sampling_rate', 64.0, parser=float)
WINDOW_SIZES = get_config('HOPEGAIT_WINDOW_SIZES', 'window_sizes', [128], parser=json.loads)
WINDOW_OVERLAP = get_config('HOPEGAIT_WINDOW_OVERLAP', 'window_overlap', 0.5, parser=float)
# Xoay mỗi bản ghi sao cho trọng lực trung bình thẳng hàng với một trục chuẩn, loại bỏ
# độ nghiêng do cách gắn cảm biến của từng bản ghi — thứ vốn rò rỉ qua các kênh trọng lực
# và phá vỡ các fold LOSO với những đối tượng gắn cảm biến không nhất quán (vd đối tượng 6).
CANON_ORIENT = get_config('HOPEGAIT_CANON_ORIENT', 'canonicalize_orientation', True,
                          parser=lambda v: str(v).lower() in ('1', 'true', 'yes'))

# --- Kiến trúc mô hình ---
# TCN 4 khối với các dilation (1, 2, 4, 8) cho trường tiếp nhận:
#   rf = 1 + 2 * (k-1) * sum(dilations) = 1 + 4 * 15 = 61 mẫu
# Tại 64 Hz tương đương ~0.95 s — bao phủ gần nửa ngữ cảnh quá khứ của cửa sổ 2 s.
NUM_INPUTS = get_config('HOPEGAIT_NUM_INPUTS', 'num_inputs', 9, parser=int)
NUM_CLASSES = get_config('HOPEGAIT_NUM_CLASSES', 'num_classes', 2, parser=int)
NUM_CHANNELS = get_config('HOPEGAIT_NUM_CHANNELS', 'num_channels', [32, 64, 96, 128], parser=json.loads)
KERNEL_SIZE = get_config('HOPEGAIT_KERNEL_SIZE', 'kernel_size', 3, parser=int)
DROPOUT = get_config('HOPEGAIT_DROPOUT', 'dropout', 0.3, parser=float)

# --- Huấn luyện ---
SEED = get_config('HOPEGAIT_SEED', 'seed', 42, parser=int)
BATCH_SIZE = get_config('HOPEGAIT_BATCH_SIZE', 'batch_size', 64, parser=int)
EPOCHS = get_config('HOPEGAIT_EPOCHS', 'epochs', 50, parser=int)
LEARNING_RATE = get_config('HOPEGAIT_LEARNING_RATE', 'learning_rate', 1e-3, parser=float)
WEIGHT_DECAY = get_config('HOPEGAIT_WEIGHT_DECAY', 'weight_decay', 1e-4, parser=float)
CLASS_WEIGHTS = get_config('HOPEGAIT_CLASS_WEIGHTS', 'class_weights', [0.2, 0.8], parser=json.loads)
FOCAL_GAMMA = get_config('HOPEGAIT_FOCAL_GAMMA', 'focal_gamma', 2.0, parser=float)
EARLY_STOP_PATIENCE = get_config('HOPEGAIT_EARLY_STOP_PATIENCE', 'early_stop_patience', 10, parser=int)
LR_PATIENCE = get_config('HOPEGAIT_LR_PATIENCE', 'lr_patience', 5, parser=int)
NUM_WORKERS = get_config('HOPEGAIT_NUM_WORKERS', 'num_workers', 0, parser=int)

# --- Điều chuẩn / đầu ra dense ---
DROP_PATH = get_config('HOPEGAIT_DROP_PATH', 'drop_path', 0.1, parser=float)
USE_SE = get_config('HOPEGAIT_USE_SE', 'use_se', True, parser=lambda v: str(v).lower() in ('1', 'true', 'yes'))
DENSE_LOSS_WEIGHT = get_config('HOPEGAIT_DENSE_LOSS_WEIGHT', 'dense_loss_weight', 0.5, parser=float)
EMA_DECAY = get_config('HOPEGAIT_EMA_DECAY', 'ema_decay', 0.99, parser=float)  # 0.999 quá chậm cho các lần chạy ngắn -> bản EMA shadow chỉ ở mức ngẫu nhiên (decision_log 2026-06-17)

# --- Tăng cường dữ liệu ---
ROTATION_MAX_DEG = get_config('HOPEGAIT_ROTATION_MAX_DEG', 'rotation_max_deg', 15.0, parser=float)
ROTATION_PROB = get_config('HOPEGAIT_ROTATION_PROB', 'rotation_prob', 0.5, parser=float)

# --- Hậu xử lý ở khâu suy luận ---
# smooth_window tính theo số dự đoán; tại 1 Hz bất kỳ phép trung bình nào cũng xóa mất
# episode FoG có thời lượng trung vị ~4 s. 1 = đi thẳng qua (không làm mượt) — thắng trong
# đợt quét ở 64 Hz tại band 0.05 (MCC theo đối tượng +0.197 so với +0.189 khi để thô);
# giá trị lớn hơn chỉ làm giảm khả năng phát hiện.
SMOOTH_WINDOW = get_config('HOPEGAIT_SMOOTH_WINDOW', 'smooth_window', 1, parser=int)
# Band = HIGH - LOW cấp cho cơ chế thoát bất đối xứng (thoát tại threshold - band). 0.20 được
# tinh chỉnh cho mô hình 100 Hz cũ; 0.05 thắng đợt quét 64 Hz — xác nhận qua sweep_postproc.
HYSTERESIS_LOW = get_config('HOPEGAIT_HYSTERESIS_LOW', 'hysteresis_low', 0.55, parser=float)
HYSTERESIS_HIGH = get_config('HOPEGAIT_HYSTERESIS_HIGH', 'hysteresis_high', 0.6, parser=float)

# --- Cloud / runtime ---
USE_AMP = get_config('HOPEGAIT_USE_AMP', 'use_amp', True, parser=lambda v: str(v).lower() in ('1', 'true', 'yes'))
DEVICE = get_config('HOPEGAIT_DEVICE', 'device', 'auto')
