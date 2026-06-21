# Image GPU đám mây cho huấn luyện HopeGait.
#
# Build:
#   docker build -t hopegait:latest .
#
# Chạy trên một host CUDA (RunPod / Lambda / Vast / máy GPU của riêng bạn):
#   docker run --gpus all -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models \
#     hopegait:latest python src/main.py
#
# Smoke test chỉ-CPU trên host bất kỳ:
#   docker build -t hopegait:cpu --build-arg BASE=python:3.11-slim .
#   docker run --rm hopegait:cpu python scripts/smoke_train.py

ARG BASE=pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
FROM ${BASE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Cài các phụ thuộc hệ điều hành mà wheel scipy / pandas đôi khi cần lúc chạy.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Cài tất cả phụ thuộc huấn luyện. Trên image nền CUDA, torch đã được cài sẵn;
# pip sẽ thấy wheel torch>=2.3 hiện có và bỏ qua việc cài lại, nên ta không cần
# màn xoay xở --no-deps (vốn âm thầm bỏ qua các phụ thuộc bắc cầu và có thể khiến
# image hỏng nếu image nền nâng phiên bản).
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY . .

ENV PYTHONPATH=/app/src

CMD ["python", "src/main.py"]
