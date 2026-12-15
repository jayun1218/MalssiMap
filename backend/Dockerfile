# 말씨지도 백엔드 (FastAPI + Whisper, CPU)
#   docker build -t malssimap-api backend
#   docker run -p 8000:8000 malssimap-api
FROM python:3.12-slim

# whisper.load_audio 가 ffmpeg 로 오디오를 디코딩합니다
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XDG_CACHE_HOME=/app/.cache

WORKDIR /app

# CUDA 가 빠진 CPU 전용 torch 를 먼저 깔아 이미지를 수 GB 줄입니다
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX_URL} torch
COPY requirements-server.txt .
RUN pip install -r requirements-server.txt

# Whisper 가중치를 이미지에 미리 받아 둡니다 (서버가 뜰 때마다 받지 않도록).
# 학습된 방언 모델(models/dialect_whisper_head.pt)을 함께 넣는다면 그 모델이 쓴 크기(보통 base)로 바꾸세요.
ARG WHISPER_MODEL=tiny
ENV MALSSI_WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "import os, whisper; whisper.load_model(os.environ['MALSSI_WHISPER_MODEL'], device='cpu')"

COPY . .

# 루트가 아닌 사용자로 실행 (Hugging Face Spaces 는 uid 1000 을 씁니다)
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

# 대부분의 호스팅은 PORT 환경 변수로 포트를 알려 줍니다
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
