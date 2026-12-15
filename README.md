# 말씨 지도 AI (Malssi Map AI) 🗺️🎙️

사용자의 목소리를 분석하여 어떤 지역 방언(사투리)의 특징이 가장 많이 담겨있는지 알려주는 AI 웹 서비스입니다. 
단순한 억양 분석을 넘어, STT(Speech-to-Text)로 추출한 텍스트 문맥과 오디오 스펙트로그램을 동시에 결합(Multimodal Fusion)하여 전국 6대 지역(경상도, 전라도, 충청도, 강원도, 제주도, 표준어)의 사투리 농도를 예측합니다. 
분석 후에는 재미있는 '사투리 칭호 뱃지'가 부여되며, 최근 분석 기록들이 실시간으로 함께 공유됩니다!

## ✨ 주요 기능
- **직접 녹음 및 파일 업로드**: 브라우저 마이크를 통한 실시간 녹음 및 오디오 파일 업로드 지원
- **멀티모달 사투리 분석 딥러닝**:
  - 오디오 파트: Librosa를 통한 Mel-Spectrogram 추출 및 PyTorch CNN 딥러닝 이미지 분류
  - 텍스트 파트: OpenAI Whisper 모델 기반 STT(음성 인식) 및 Character Embedding
  - 두 파트의 특징(Feature)을 결합(`torch.cat`)하여 최종 6개 지역(경상, 전라, 충청, 강원, 제주, 표준어) 확률 도출
- **UI 게임화 (Gamification)**: 사투리 농도(확률)에 따라 다이내믹하고 재치 있는 칭호 뱃지(예: `🔥 불타는 찐 갱상도 네이티브`, `🍊 뀰맛 나는 제주도 네이티브`) 부여 및 미려한 Glassmorphism 디자인 적용
- **히스토리 공유 API**: SQLite 기반의 가벼운 데이터베이스를 연동하여 최근 분석된 다른 유저들의 말씨 기록을 카드 형태로 실시간 조회

## 🛠 기술 스택
- **Frontend**: Next.js (App Router), React, Tailwind CSS, Recharts, Lucide-react
- **Backend**: FastAPI, Python, SQLAlchemy, SQLite
- **AI / ML**: PyTorch, OpenAI Whisper, Librosa, NumPy

## 📂 프로젝트 구조
```text
.
├── frontend/             # Next.js 프론트엔드 코드
│   ├── src/app/          # 메인 UI, 칭호 게임화 로직 및 히스토리 조회 (page.tsx)
│   └── ...
├── backend/              # FastAPI 백엔드 코드
│   ├── main.py           # API 서버, 멀티모달 모델 인퍼런스, DB 연동
│   ├── models.py         # SQLAlchemy DB 모델 정의
│   ├── database.py       # SQLite 커넥션 설정
│   ├── ml/               # 머신러닝 파이프라인 (더미생성 -> 전처리 -> 모델학습)
│   ├── data/             # 오디오 데이터 셋 저장 경로 (git-ignored)
│   └── models/           # 학습된 .pth 딥러닝 모델 저장 경로 (git-ignored)
└── README.md
```

## 🚀 실행 방법 (로컬 환경)

### 1. 백엔드 (FastAPI) 실행
```bash
cd backend
# 가상환경 활성화 (MacOS/Linux)
source .venv/bin/activate
# 필수 패키지 설치
pip install -r requirements.txt
# 서버 실행 (기본 포트: 8000)
uvicorn main:app --reload
```
서버 실행 시 초기 1회 Whisper 모델(`tiny`)이 다운로드 되며, SQLite DB(`malssi.db`)가 자동 생성됩니다.

### 2. 프론트엔드 (Next.js) 실행
새로운 터미널 창을 엽니다.
```bash
cd frontend
# 패키지 설치
npm install
# 개발 서버 실행 (기본 포트: 3000)
npm run dev
```
이후 브라우저에서 `http://localhost:3000`에 접속하여 서비스를 이용할 수 있습니다.

## 🧠 머신러닝 파이프라인 가이드 (6-Class Multimodal)
실제 사투리 데이터로 딥러닝 모델을 처음부터 다시 훈련시키고 싶다면 `backend/ml/`의 스크립트들을 사용하세요.

1. **데이터 준비**: `backend/data/raw` 폴더에 `.wav` 파일과 `metadata.csv`를 준비합니다. 실제 방언 데이터는 아래 'AI-Hub 방언 데이터로 학습 데이터 만들기' 절대로 `python ml/00_prepare_aihub.py`로 만들고, 테스트만 하려면 `python ml/01_generate_dummy.py`로 6개 지역 가짜 오디오를 만드세요. (01은 `metadata.csv`를 덮어쓰니 실제 데이터를 만든 뒤에는 돌리지 마세요.)
2. **전처리 (Preprocess)**: `python ml/06_preprocess_multimodal.py` 를 실행하여 텍스트 토큰화(Vocab) 및 오디오 텐서화를 수행합니다.
3. **학습 (Train)**: `python ml/07_train_multimodal.py` 를 실행하면 CNN + Text Embedding 퓨전 딥러닝 모델이 훈련되어 `models/dialect_multimodal_model.pth`에 저장됩니다. 
4. 백엔드(FastAPI) 서버가 재시작되면 새로 학습된 모델이 즉시 적용됩니다!

## 🎙️ AI-Hub 방언 데이터로 학습 데이터 만들기

`backend/ml/00_prepare_aihub.py`는 AI-Hub에서 받은 방언 음성 데이터를 읽어 6개 지역 라벨(`backend/regions.py`)로 바꾸고, 발화 구간만 잘라 정규화한 WAV와 `metadata.csv`(학습/검증 split 포함)를 만듭니다. 필요한 패키지는 `numpy` 하나입니다.

### 1. 받을 데이터 (우선순위 순)
AI-Hub 데이터는 로그인 후 데이터셋마다 이용 신청을 해야 받을 수 있습니다(내국인만 신청 가능).

| 순위 | 데이터셋 | 쓰임 |
|---|---|---|
| 1 | 한국어 방언 발화(경상도) · (전라도) · (충청도) · (강원도) · (제주도) | 5개 방언 지역의 기본 데이터. 지역마다 3,000시간 이상의 일상 대화 |
| 2 | 한국인 대화음성 | 표준어. 라벨의 화자 방언 코드 1(서울·경기)만 골라 씁니다 |
| 3 | 중·노년층 한국어 방언 데이터 (강원도, 경상도) · (충청도, 전라도, 제주도) | 화자를 늘리고 싶을 때. 화자별 거주 지역 코드(gw, gs, cc, jl, jj)가 있음 |
| 대안 | 한국어 음성 (KsponSpeech) | 표준어 대안. 16kHz 헤더 없는 PCM, 지역 라벨은 없음 |

처음에는 데이터셋마다 Training의 일부 zip만 받아도 충분합니다. 분할 zip은 AI-Hub 안내대로 합친 뒤 압축을 풉니다.
```bash
find "폴더경로" -name "파일명.zip.part*" -print0 | sort -zt'.' -k2V | xargs -0 cat > "파일명.zip"
unzip 파일명.zip -d ~/aihub/경상도
```

### 2. 먼저 개수만 확인 (`--dry-run`)
압축 푼 폴더를 `--input`으로 넘깁니다. 라벨 JSON과 오디오가 다른 폴더에 있어도 하위 폴더를 모두 뒤져 파일 이름으로 짝을 맞춥니다.
```bash
cd backend
python ml/00_prepare_aihub.py \
  --input ~/aihub/경상도=gyeongsang --input ~/aihub/전라도=jeolla \
  --input ~/aihub/충청도=chungcheong --input ~/aihub/강원도=gangwon --input ~/aihub/제주도=jeju \
  --input ~/aihub/중노년층 \
  --dry-run
```
- `폴더=지역키`처럼 지역을 붙이면 그 폴더의 모든 발화가 그 지역이 됩니다. 한 지역만 담긴 데이터에 쓰세요.
- 지역을 붙이지 않으면 라벨의 거주지 필드(`principal_residence`, `residenceProvince` 등), 그다음 폴더 이름(예: `[라벨]경상도_...`)에서 지역을 찾습니다.
- 로그의 "지역으로 바꾸지 못한 값"과 "건너뜀" 사유를 보고 옵션을 고치세요.

표준어처럼 라벨 안의 숫자 코드로 골라야 하는 데이터는 `--region-field`와 `--code-map`을 씁니다. 지정한 필드에 매핑에 없는 코드가 있으면 그 발화는 버려집니다.
```bash
python ml/00_prepare_aihub.py --input ~/aihub/한국인대화음성 \
  --region-field 필드.경로 --code-map "1=standard" --dry-run
```
(한국인 대화음성의 JSON 키 이름은 공개 문서에 없어서, 받은 뒤 JSON을 열어 화자 방언 코드가 든 키를 `--region-field`에 넣어야 합니다.)

### 3. 실제로 만들기
`--dry-run`을 빼고 돌리면 `backend/data/raw/`에 다음이 생깁니다.
- `aihub/<지역>/*.wav`: 발화 하나씩 잘라 낸 모노 16bit WAV (1~5초, 피크 정규화)
- `metadata.csv`: `filename, speaker_id, region, transcript, split, duration, source_audio, start, end`
- `train.csv`, `valid.csv`, `prepare_summary.json`(지역별 개수와 건너뛴 사유)

같은 화자는 학습과 검증 중 한쪽에만 들어가고, 지역별 개수는 가장 적은 지역에 맞춰 줄입니다. `02`, `04`, `06` 전처리 스크립트는 `metadata.csv`에 `split` 열이 있으면 그 나눔을 그대로 씁니다.

자주 쓰는 옵션 (`--help`로 전체 확인):
| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--per-region` | 0 | 지역별 학습 샘플 상한(검증은 1/4). 0이면 가장 적은 지역에 맞춤 |
| `--max-per-speaker` | 200 | 한 화자에서 쓸 최대 발화 수 |
| `--min-seconds` / `--max-seconds` | 1.0 / 5.0 | 너무 짧은 발화는 버리고, 긴 발화는 앞부분만 사용 |
| `--valid-ratio` | 0.2 | 검증 비율(화자 단위) |
| `--text-field` | dialect | transcript에 방언 표기(dialect) 또는 표준어 표기(standard) |
| `--target-sr` | 0 | 0이면 원본 샘플레이트로 저장(학습 시 librosa가 22050Hz로 다시 읽음) |
| `--pcm-sample-rate` | 16000 | 헤더 없는 `.pcm` 파일의 샘플레이트 |
| `--speaker-scope` | auto | 화자 id가 데이터 전체에서 고유한지(global), 파일 안에서만인지(file) |
| `--overwrite` | 꺼짐 | 기존 `metadata.csv`를 덮어씀 |

### 4. 테스트
실제 데이터 없이, 공개 문서의 라벨 형식을 흉내 낸 가짜 데이터로 파이프라인을 끝까지 돌려 봅니다.
```bash
cd backend
python -m unittest discover -s ml/tests -v
```
