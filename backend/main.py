import asyncio
import os
import tempfile
import whisper
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List
from sqlalchemy.orm import Session
from datetime import datetime

# DB 설정 가져오기
import models
from regions import REGIONS, NUM_CLASSES
from dialect_model import DialectClassifier, load_checkpoint
from database import engine, get_db

# 테이블 자동 생성
models.Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="말씨 지도 (Malssi Map) API",
    description="음성 및 텍스트를 기반으로 지역 방언을 분석하는 API",
    version="0.1.0"
)

# 업로드 크기 상한 (MB). 공개 서버에서 너무 큰 파일로 메모리·디스크를 채우지 못하게 합니다.
MAX_UPLOAD_BYTES = int(float(os.environ.get("MALSSI_MAX_UPLOAD_MB", "20")) * 1024 * 1024)
_CHUNK = 1024 * 1024


def _too_large_detail():
    return f"파일이 너무 커요 (최대 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB)."


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    # 업로드 본문을 다 받기 전에 Content-Length 로 먼저 거릅니다 (폼 머리글 몫으로 1MB 여유)
    length = request.headers.get("content-length")
    if request.method == "POST" and length and length.isdigit() and int(length) > MAX_UPLOAD_BYTES + _CHUNK:
        return JSONResponse(status_code=413, content={"detail": _too_large_detail()})
    return await call_next(request)


# ---------------------------------------------------------------------------
# CORS
#   - MALSSI_CORS_ORIGINS: 허용할 프론트 주소를 쉼표로 (예: https://malssimap.vercel.app)
#     비워 두면 모든 주소를 허용합니다 (로컬 개발용).
#   - MALSSI_CORS_ORIGIN_REGEX: 미리보기 배포처럼 주소가 바뀌는 경우 정규식
#     (예: https://malssimap(-[a-z0-9-]+)?\.vercel\.app)
#   쿠키를 쓰지 않으므로 credentials 는 끕니다.
#   CORS 는 가장 바깥에 두어야 413 같은 오류 응답에도 헤더가 붙습니다 (나중에 더한 미들웨어가 바깥).
# ---------------------------------------------------------------------------
def _cors_origins():
    raw = os.environ.get("MALSSI_CORS_ORIGINS", "").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=os.environ.get("MALSSI_CORS_ORIGIN_REGEX") or None,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 모델 로드
#   - STT와 방언 분류가 같은 Whisper 모델을 공유합니다.
#   - 학습된 헤드(models/dialect_whisper_head.pt)가 있으면 그 체크포인트에 적힌 Whisper 크기를,
#     없으면 MALSSI_WHISPER_MODEL(기본 tiny)을 씁니다.
# ---------------------------------------------------------------------------
MODEL_PATH = os.environ.get("MALSSI_MODEL_PATH", os.path.join("models", "dialect_whisper_head.pt"))

checkpoint = None
if os.path.exists(MODEL_PATH):
    try:
        checkpoint = load_checkpoint(MODEL_PATH)
    except Exception as e:
        print(f"❌ 방언 모델 체크포인트를 읽지 못했습니다 ({MODEL_PATH}): {e}")

whisper_size = checkpoint["encoder"] if checkpoint else os.environ.get("MALSSI_WHISPER_MODEL", "tiny")
print(f"Loading Whisper model '{whisper_size}'...")
whisper_model = whisper.load_model(whisper_size)
print("Whisper model loaded!")

dialect_classifier = None
if checkpoint is not None:
    try:
        dialect_classifier = DialectClassifier.from_checkpoint(checkpoint, whisper_model)
        valid = checkpoint.get("metrics", {}).get("valid", {})
        acc = f" (검증 정확도 {valid['accuracy']*100:.1f}%)" if "accuracy" in valid else ""
        print(f"✅ 방언 분류 모델 로드: {MODEL_PATH}, Whisper '{whisper_size}' 인코더{acc}")
    except Exception as e:
        print(f"❌ 방언 분류 모델을 쓸 수 없습니다: {e}")
else:
    print(f"⚠️ 학습된 방언 모델({MODEL_PATH})이 없어 예시 결과를 돌려줍니다. "
          "ml/08 → ml/09 로 학습하세요.")

# 학습된 모델이 없을 때 돌려주는 예시 값 (model_ready=False 로 표시됨)
DEMO_RESULT = {
    "gyeongsang": 0.82,
    "jeolla": 0.06,
    "chungcheong": 0.04,
    "gangwon": 0.03,
    "jeju": 0.02,
    "standard": 0.03,
}


class AnalysisResponse(BaseModel):
    transcript: str
    # 가장 높은 지역의 확률 (모델이 없거나 소리가 없으면 0)
    confidence: float
    # 6개 지역 확률 (합 1)
    result: Dict[str, float]
    # False 면 학습된 모델이 없거나 소리를 못 찾아서 result 가 예시/균등 값
    model_ready: bool = False
    # 사용한 모델 설명 (예: "whisper-base + head")
    model: str = ""
    # model_ready 가 False 일 때 화면에 보여 줄 안내 문구
    notice: str = ""

class HistoryResponse(BaseModel):
    id: int
    transcript: str
    gyeongsang: float
    jeolla: float
    chungcheong: float
    gangwon: float
    jeju: float
    standard: float
    created_at: datetime

    class Config:
        from_attributes = True

_analysis_lock = asyncio.Lock()


def _run_analysis(audio_path):
    """STT + 방언 분류. (transcript, result, model_ready, model_desc, notice) 를 돌려줍니다."""
    # 오디오를 한 번만 디코딩해서 (ffmpeg, 16kHz 모노) STT와 방언 분류에 함께 씁니다
    audio = whisper.load_audio(audio_path)

    # 1. STT (Whisper)
    result = whisper_model.transcribe(audio, language="ko")
    transcript = result.get("text", "").strip()
    if not transcript:
        transcript = "소리 없음"

    # 2. 방언 분류 (Whisper 인코더 + 분류 헤드)
    model_ready, model_desc = False, "학습된 모델 없음"
    notice = "아직 학습된 모델이 없어 예시 결과를 보여 드려요."
    final_result = dict(DEMO_RESULT)
    if dialect_classifier is not None:
        probs, n_clips = dialect_classifier.predict(audio)
        if probs is None:
            final_result = {region: 1.0 / NUM_CLASSES for region in REGIONS}
            model_desc = f"whisper-{checkpoint['encoder']} + head"
            notice = "목소리를 찾지 못했어요. 조금 더 크게 다시 녹음해 보세요."
        else:
            final_result = probs
            model_ready, notice = True, ""
            model_desc = f"whisper-{checkpoint['encoder']} + head ({n_clips}조각)"
    return transcript, final_result, model_ready, model_desc, notice


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
        temp_file_path = temp_file.name
        size = 0
        while chunk := file.file.read(_CHUNK):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                break
            temp_file.write(chunk)
    if size > MAX_UPLOAD_BYTES:
        os.remove(temp_file_path)
        raise HTTPException(status_code=413, detail=_too_large_detail())

    try:
        # 무거운 계산은 스레드에서, 한 번에 하나씩 돌립니다.
        #   - 이벤트 루프를 막지 않아 분석 중에도 /api/history, /api/health 가 바로 응답합니다.
        #   - CPU 1개짜리 서버에서 여러 분석이 동시에 돌며 서로 느려지거나 메모리를 넘기지 않게 합니다.
        async with _analysis_lock:
            transcript, final_result, model_ready, model_desc, notice = await run_in_threadpool(
                _run_analysis, temp_file_path
            )
        confidence = max(final_result.values()) if model_ready else 0.0

        # 3. 데이터베이스에 기록 저장
        db_history = models.AnalysisHistory(
            transcript=transcript,
            **{region: final_result.get(region, 0.0) for region in REGIONS}
        )
        db.add(db_history)
        db.commit()
        db.refresh(db_history)

        return AnalysisResponse(
            transcript=transcript,
            confidence=confidence,
            result=final_result,
            model_ready=model_ready,
            model=model_desc,
            notice=notice,
        )
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.get("/api/history", response_model=List[HistoryResponse])
def get_history(db: Session = Depends(get_db)):
    # 최신 기록 10개 반환
    histories = db.query(models.AnalysisHistory).order_by(models.AnalysisHistory.created_at.desc()).limit(10).all()
    return histories


@app.get("/api/health")
def health():
    """배포 플랫폼의 상태 확인용. 모델이 다 로드된 뒤에야 서버가 뜨므로 200이면 준비된 것입니다."""
    return {"status": "ok", "model_ready": dialect_classifier is not None, "whisper": whisper_size}
