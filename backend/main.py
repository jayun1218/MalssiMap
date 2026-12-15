import os
import shutil
import tempfile
import whisper
from fastapi import FastAPI, File, UploadFile, Depends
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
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

@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_file_path = temp_file.name

    try:
        # 오디오를 한 번만 디코딩해서 (ffmpeg, 16kHz 모노) STT와 방언 분류에 함께 씁니다
        audio = whisper.load_audio(temp_file_path)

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
