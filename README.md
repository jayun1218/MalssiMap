# 말씨 지도 AI (Malssi Map AI) 🗺️🎙️

사용자의 목소리를 분석하여 어떤 지역 방언(사투리)의 특징이 가장 많이 담겨있는지 알려주는 AI 웹 서비스입니다. 
한국어를 포함한 대규모 음성으로 사전학습된 Whisper 인코더가 뽑은 음성 특징 위에 작은 분류기를 얹어, 전국 6대 지역(경상도, 전라도, 충청도, 강원도, 제주도, 표준어)의 사투리 농도를 예측합니다. 
분석 후에는 재미있는 '사투리 칭호 뱃지'가 부여되며, 최근 분석 기록들이 실시간으로 함께 공유됩니다!

## ✨ 주요 기능
- **직접 녹음 및 파일 업로드**: 브라우저 마이크를 통한 실시간 녹음 및 오디오 파일 업로드 지원
- **사전학습 음성 모델 기반 사투리 분석**:
  - STT: OpenAI Whisper로 말한 문장을 받아 적음
  - 방언 분류: 같은 Whisper 모델의 인코더(고정)에서 레이어별 음성 특징을 뽑고, 학습한 분류 헤드가 6개 지역 확률을 냄
  - 긴 녹음은 5초 조각으로 나눠 조각별 결과를 합침
- **UI 게임화 (Gamification)**: 사투리 농도(확률)에 따라 다이내믹하고 재치 있는 칭호 뱃지(예: `🔥 불타는 찐 갱상도 네이티브`, `🍊 뀰맛 나는 제주도 네이티브`) 부여 및 미려한 Glassmorphism 디자인 적용
- **히스토리 공유 API**: SQLite 기반의 가벼운 데이터베이스를 연동하여 최근 분석된 다른 유저들의 말씨 기록을 카드 형태로 실시간 조회

## 🛠 기술 스택
- **Frontend**: Next.js (App Router), React, Tailwind CSS, Lucide-react, SVG 지도(Natural Earth 시도 경계)
- **Backend**: FastAPI, Python, SQLAlchemy, SQLite
- **AI / ML**: PyTorch, OpenAI Whisper, Librosa, NumPy

## 📂 프로젝트 구조
```text
.
├── frontend/             # Next.js 프론트엔드 코드
│   ├── src/app/          # 메인 UI, 칭호 게임화 로직 및 히스토리 조회 (page.tsx)
│   └── ...
├── backend/              # FastAPI 백엔드 코드
│   ├── main.py           # API 서버, STT + 방언 분류 추론, DB 연동
│   ├── dialect_model.py  # Whisper 인코더 + 6개 지역 분류 헤드
│   ├── audio_utils.py    # 학습·추론 공통 오디오 처리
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
서버 실행 시 초기 1회 Whisper 모델이 다운로드 되며(학습된 방언 모델이 있으면 그 모델이 쓴 크기, 없으면 `tiny`), SQLite DB(`malssi.db`)가 자동 생성됩니다. 학습된 방언 모델(`models/dialect_whisper_head.pt`)이 없으면 `/api/analyze`는 예시 결과를 `model_ready: false`와 함께 돌려줍니다.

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

## ☁️ 배포하기 (공개 주소로 띄우기)

프론트(Next.js)와 백엔드(FastAPI + Whisper)를 따로 올립니다. 백엔드는 PyTorch와 Whisper를 메모리에 올리므로 **RAM 2GB 이상**인 곳을 쓰세요 (512MB 무료 인스턴스에서는 뜨지 않습니다).

### 환경 변수
| 위치 | 이름 | 설명 |
|---|---|---|
| 프론트 | `NEXT_PUBLIC_API_URL` | 백엔드 공개 주소 (예: `https://malssimap-api.example.com`). 빌드할 때 코드에 박히므로 바꾸면 다시 배포해야 합니다. 비우면 `http://localhost:8000` |
| 백엔드 | `MALSSI_CORS_ORIGINS` | 허용할 프론트 주소, 쉼표로 여러 개 (예: `https://malssimap.vercel.app`). 비우면 모두 허용(로컬 개발용) |
| 백엔드 | `MALSSI_CORS_ORIGIN_REGEX` | 미리보기 배포처럼 바뀌는 주소용 정규식 (선택) |
| 백엔드 | `MALSSI_MAX_UPLOAD_MB` | 업로드 크기 상한, 기본 20 |
| 백엔드 | `MALSSI_DATABASE_URL` | DB 주소, 기본 `sqlite:///./malssi.db` |
| 백엔드 | `MALSSI_MODEL_PATH`, `MALSSI_WHISPER_MODEL` | 학습된 모델 경로와, 모델이 없을 때 쓸 Whisper 크기 |

예시는 `frontend/.env.example`, `backend/.env.example`에 있습니다.

### 1. 백엔드 (Docker)
`backend/Dockerfile`은 CPU 전용 PyTorch와 서버에 필요한 패키지만(`requirements-server.txt`) 설치하고, Whisper 가중치를 이미지 안에 미리 받아 둡니다. 컨테이너는 `PORT` 환경 변수(기본 8000)로 뜹니다.
```bash
docker build -t malssimap-api backend
docker run -p 8000:8000 -e MALSSI_CORS_ORIGINS=http://localhost:3000 malssimap-api
curl http://localhost:8000/api/health
```
- 학습된 모델 없이 올리면 지금처럼 **예시 결과**를 돌려줍니다 (`model_ready: false`).
- 학습된 모델을 쓰려면 `backend/models/dialect_whisper_head.pt`를 넣고 그 모델이 쓴 크기로 빌드하세요: `docker build --build-arg WHISPER_MODEL=base -t malssimap-api backend`. (`models/`는 git에 올라가지 않으므로 GitHub에서 바로 빌드하는 호스팅에는 따로 넣어야 합니다.)
- SQLite 기록은 컨테이너 안에 저장돼서, 다시 배포하거나 재시작하면 사라집니다.

GitHub 저장소에서 바로 빌드하는 호스팅이라면 **작업 폴더(빌드 경로)를 `backend`**로, 빌드 방식을 **Dockerfile**로, 포트를 **8000**으로 정하면 됩니다.

#### Google Cloud Run에 올리기
브라우저의 [Cloud Shell](https://shell.cloud.google.com)에는 `gcloud`가 깔려 있어서 따로 설치할 것이 없습니다. 결제가 켜진 프로젝트가 필요합니다.
```bash
git clone https://github.com/jayun1218/MalssiMap.git && cd MalssiMap
gcloud config set project <프로젝트 ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy malssimap-api --source backend --region asia-northeast3 \
  --memory 2Gi --cpu 1 --cpu-boost \
  --concurrency 4 --min-instances 0 --max-instances 2 --timeout 300 \
  --update-env-vars OMP_NUM_THREADS=1,MALSSI_MAX_UPLOAD_MB=20 \
  --allow-unauthenticated
```
- `--source backend`: `backend/Dockerfile`로 Cloud Build가 이미지를 만들어 Artifact Registry(`cloud-run-source-deploy`)에 저장합니다. 업로드에서 뺄 파일은 `backend/.gcloudignore`에 있습니다.
- `--memory 2Gi`: PyTorch와 Whisper가 1GB 남짓을 씁니다. 512Mi나 1Gi로는 뜨지 않을 수 있습니다.
- `--cpu-boost`: 컨테이너가 뜨는 동안 CPU를 2개로 늘려 콜드 스타트를 줄입니다 (그 시간만큼 과금).
- `--min-instances 0`: 아무도 안 쓰면 꺼져서 비용이 들지 않지만, 다음 첫 요청은 컨테이너가 뜨는 동안 기다립니다. 발표처럼 꼭 빨라야 할 때만 잠깐 `--min-instances 1`로 바꾸세요 (켜 둔 시간만큼 과금).
- `--concurrency 4`: 분석은 서버 안에서 한 번에 하나씩 돌고, 그동안 기록 조회 같은 가벼운 요청은 바로 응답합니다. `--max-instances 2`는 비용 상한 역할을 합니다.
- `OMP_NUM_THREADS=1`: CPU 1개에 맞춰 PyTorch 스레드 수를 고정합니다.
- 서울(`asia-northeast3`)은 Tier 2 리전이라 무료 사용량이 Tier 1 리전보다 조금 덜 덮입니다.
- 결제 계정에 예산 알림을 걸어 두면 예상치 못한 비용을 막을 수 있습니다.

배포가 끝나면 주소를 확인하고, 프론트 주소가 생긴 뒤 CORS를 넣습니다.
```bash
gcloud run services describe malssimap-api --region asia-northeast3 --format 'value(status.url)'
curl "$(gcloud run services describe malssimap-api --region asia-northeast3 --format 'value(status.url)')/api/health"

# 프론트 배포 뒤
gcloud run services update malssimap-api --region asia-northeast3 \
  --update-env-vars MALSSI_CORS_ORIGINS=https://<프론트 주소>
```
코드를 고친 뒤에는 같은 `gcloud run deploy` 명령을 다시 실행하면 새 버전이 올라갑니다. `--update-env-vars`는 이미 넣은 `MALSSI_CORS_ORIGINS` 같은 값을 지우지 않고 더하기만 합니다.

### 2. 프론트 (Vercel 등)
1. 저장소를 가져오고 **Root Directory를 `frontend`**로 정합니다.
2. 환경 변수 `NEXT_PUBLIC_API_URL`에 1단계에서 받은 백엔드 주소를 넣고 배포합니다.
3. 받은 프론트 주소를 백엔드의 `MALSSI_CORS_ORIGINS`에 넣고 백엔드를 다시 배포합니다.

배포 뒤 `https://<백엔드 주소>/api/health`가 `{"status":"ok"}`를 돌려주는지, 프론트에서 업로드→결과→지도까지 되는지 확인하세요.

> 최근 기록(`/api/history`)은 방문한 모든 사람에게 보입니다. 공개 주소로 띄울 때 참고하세요.

## 🧠 머신러닝 파이프라인 가이드 (Whisper 인코더 + 분류 헤드)
Whisper 인코더는 그대로 두고(학습하지 않음) 그 위의 작은 분류 헤드만 학습합니다. 인코더 특징을 한 번 뽑아 두면 헤드 학습은 CPU에서도 몇 분이면 끝납니다.

1. **데이터 준비**: `backend/data/raw`에 WAV와 `metadata.csv`를 만듭니다. 실제 방언 데이터는 아래 'AI-Hub 방언 데이터로 학습 데이터 만들기'대로 `python ml/00_prepare_aihub.py`로 만들고, 테스트만 하려면 `python ml/01_generate_dummy.py`로 6개 지역 가짜 오디오를 만드세요. (01은 `metadata.csv`를 덮어쓰니 실제 데이터를 만든 뒤에는 돌리지 마세요.)
2. **특징 추출**: `python ml/08_extract_whisper_features.py --encoder base`
   - `metadata.csv`의 `split` 열(화자 단위 train/valid)을 그대로 따릅니다.
   - 결과: `data/processed/whisper_base_features.pt` (float16, 클립당 약 14KB)
   - GPU가 없으면 CPU로 돌아갑니다. Whisper는 짧은 클립도 30초 창으로 계산해서 CPU에서는 오래 걸릴 수 있으니, 먼저 `--limit 300`으로 시간을 재 보세요.
3. **헤드 학습**: `python ml/09_train_whisper_head.py --features data/processed/whisper_base_features.pt`
   - 지역별 개수 차이를 가중치로 보정하고, 검증 macro F1이 가장 좋은 에포크를 저장합니다.
   - 검증 정확도, macro F1, 화자 단위 정확도, 혼동 행렬을 출력하고 `models/dialect_whisper_head.metrics.json`에 저장합니다.
   - 결과: `models/dialect_whisper_head.pt`
4. 백엔드 서버를 다시 시작하면 새 모델이 적용되고, 체크포인트에 적힌 Whisper 크기로 STT도 함께 돌아갑니다.

| Whisper 크기 | 인코더 파라미터 | 다운로드 | 언제 |
|---|---|---|---|
| `tiny` | 약 8M | 약 75MB | 빠르게 시험해 볼 때 |
| `base` (기본) | 약 20M | 약 140MB | 노트북 CPU에서도 서비스 가능한 기본값 |
| `small` | 약 88M | 약 460MB | GPU가 있고 정확도를 더 올리고 싶을 때 |

크기를 바꾸면 08부터 다시 돌려야 합니다(특징 크기가 달라짐). 서버의 모델 경로는 `MALSSI_MODEL_PATH`, 학습된 모델이 없을 때의 Whisper 크기는 `MALSSI_WHISPER_MODEL` 환경 변수로 바꿀 수 있습니다.

예전 CNN 파이프라인(`04`~`07`)은 비교용으로 남겨 두었지만 서버는 더 이상 그 모델(`dialect_multimodal_model.pth`)을 읽지 않습니다.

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
실제 데이터 없이, 공개 문서의 라벨 형식을 흉내 낸 가짜 데이터로 파이프라인을 끝까지 돌려 봅니다. Whisper 헤드 테스트(`test_whisper_head.py`)는 무작위 가중치의 작은 Whisper 인코더로 08 → 09 → 서버 추론까지 확인하며, 사전학습 가중치를 받지 않습니다(torch와 openai-whisper가 없으면 건너뜀).
```bash
cd backend
python -m unittest discover -s ml/tests -v
```
