FROM python:3.10-slim

WORKDIR /workspace

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    bing-image-downloader==1.1.2 \
    opencv-python-headless==4.8.1.78 \
    numpy==1.24.3

COPY src/Phase /workspace/

ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "/workspace/2_download_rest.py"]