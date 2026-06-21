#!/usr/bin/env bash
# Trình khởi chạy GPU đám mây một-phát.
#
# Giả định:
#   - Bạn đã SSH vào một máy CUDA (RunPod / Lambda / Vast / GPU của riêng bạn).
#   - Repo đã được checkout tại thư mục hiện tại.
#   - Dữ liệu thô ở data/raw/  HOẶC  dữ liệu đã tiền xử lý ở data/processed/.
#
# Cách dùng:
#   bash scripts/launch_cloud.sh                # toàn bộ pipeline, tất cả cửa sổ
#   WINDOW=128 bash scripts/launch_cloud.sh     # một cửa sổ (2 s @ 64 Hz chuẩn)
#   SUBJECT=03 bash scripts/launch_cloud.sh     # một đối tượng, smoke
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "CẢNH BÁO: không tìm thấy driver NVIDIA. Lùi về CPU (rất chậm)."
fi

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
if command -v nvidia-smi >/dev/null 2>&1; then
    pip install torch --index-url https://download.pytorch.org/whl/cu121 --upgrade
fi

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

if [ -d "data/raw" ] && [ ! -d "data/processed" ]; then
    echo "Đang tiền xử lý dữ liệu thô..."
    python src/data_pipeline/preprocess.py
fi

ARGS=""
if [ -n "${WINDOW:-}" ]; then ARGS="$ARGS --window $WINDOW"; fi
if [ -n "${SUBJECT:-}" ]; then ARGS="$ARGS --subject $SUBJECT"; fi
if [ -n "${EPOCHS:-}" ]; then export HOPEGAIT_EPOCHS="$EPOCHS"; fi

echo "Huấn luyện với tham số: $ARGS"
python src/training/train.py $ARGS
python src/training/evaluate.py

echo "Xong. Mô hình ở models/, tóm tắt ở models/evaluation_summary.json."
