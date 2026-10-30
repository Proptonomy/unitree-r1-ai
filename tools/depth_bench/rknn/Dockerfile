FROM --platform=linux/amd64 python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "rknn-toolkit2==2.3.2" opencv-python-headless pillow
WORKDIR /work
RUN pip install --no-cache-dir "onnx==1.16.1"
