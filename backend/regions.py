# 말씨 지도에서 다루는 지역 라벨 (README 기준 6개 지역)
# 모델 출력 클래스 순서 = 이 리스트의 순서이므로, 순서를 바꾸면 기존에 학습한 모델과 맞지 않게 됩니다.
# 실제 데이터(예: AI-Hub)의 지역 이름은 이 영문 키로 바꿔서 metadata.csv의 region 열에 넣으면 됩니다.
REGIONS = ["gyeongsang", "jeolla", "chungcheong", "gangwon", "jeju", "standard"]

REGION_NAMES_KO = {
    "gyeongsang": "경상도",
    "jeolla": "전라도",
    "chungcheong": "충청도",
    "gangwon": "강원도",
    "jeju": "제주도",
    "standard": "표준어",
}

LABEL_MAP = {region: idx for idx, region in enumerate(REGIONS)}
NUM_CLASSES = len(REGIONS)
