"""AI-Hub 방언 음성 데이터를 말씨 지도 학습용 데이터로 바꾸는 전처리 스크립트.

내려받아 압축을 푼 AI-Hub 폴더(라벨 JSON + 원천 오디오)를 읽어서
1) 각 발화를 backend/regions.py 의 6개 지역 키로 매핑하고
2) 발화 구간만 잘라 모노 16bit WAV로 정규화해 저장하고
3) 화자가 학습/검증에 섞이지 않게 나눈 뒤 지역별 개수를 맞추고
4) 기존 학습 스크립트(04, 06)가 그대로 읽는 metadata.csv 와 train.csv / valid.csv 를 씁니다.

필요한 패키지는 numpy 하나뿐입니다(오디오 읽기·쓰기는 표준 라이브러리 wave 사용).
flac 등 다른 형식은 soundfile 이 설치되어 있으면 읽습니다.

예시:
    python ml/00_prepare_aihub.py --input ~/aihub/경상도 --input ~/aihub/중노년층_강원경상 --dry-run
    python ml/00_prepare_aihub.py --input ~/aihub/경상도=gyeongsang --input ~/aihub/표준어=standard
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)
from regions import REGIONS  # noqa: E402

AUDIO_EXTS = (".wav", ".pcm", ".raw", ".flac")
DEFAULT_OUTPUT = os.path.join(BACKEND_DIR, "data", "raw")

# ---------------------------------------------------------------------------
# 지역 이름 → regions.py 키
# ---------------------------------------------------------------------------

# 중·노년층 방언 데이터의 speaker.residenceProvince 코드 등, 값 전체가 정확히 일치해야 하는 별칭
EXACT_ALIASES = {
    "gs": "gyeongsang", "gyeongsang": "gyeongsang", "경상": "gyeongsang",
    "jl": "jeolla", "jeolla": "jeolla", "전라": "jeolla",
    "cc": "chungcheong", "chungcheong": "chungcheong", "충청": "chungcheong",
    "gw": "gangwon", "gangwon": "gangwon", "강원": "gangwon",
    "jj": "jeju", "jeju": "jeju", "제주": "jeju",
    "standard": "standard", "seoul": "standard", "gyeonggi": "standard",
    "sudogwon": "standard", "표준어": "standard", "표준": "standard",
}

# 값 안에 들어 있으면 그 지역으로 보는 한국어 키워드 (예: "경상남도 창원시", "[라벨]제주도_학습")
# 순서가 중요합니다: 앞에 있는 지역이 먼저 매칭됩니다.
KEYWORD_ALIASES = [
    ("gangwon", ["강원"]),
    ("jeju", ["제주"]),
    ("gyeongsang", ["경상", "경북", "경남", "부산", "대구", "울산"]),
    ("jeolla", ["전라", "전북", "전남", "광주광역"]),
    ("chungcheong", ["충청", "충북", "충남", "대전", "세종"]),
    ("standard", ["서울", "경기", "인천", "수도권", "표준어"]),
]


def normalize_region(value, code_map=None):
    """자유 형식 지역 값을 regions.py 키로 바꿉니다. 모르면 None."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if code_map and s in code_map:
        return code_map[s]
    low = s.lower()
    if low in EXACT_ALIASES:
        return EXACT_ALIASES[low]
    for region, words in KEYWORD_ALIASES:
        if any(w in s for w in words):
            return region
    for region in REGIONS:  # 영문 키가 경로 등에 섞여 있는 경우
        if region in low:
            return region
    return None


def parse_code_map(text):
    """"1=standard,2=gangwon" 형식을 dict로."""
    result = {}
    if not text:
        return result
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, region = part.partition("=")
        region = region.strip()
        if region not in REGIONS:
            raise SystemExit(f"--code-map 의 지역 '{region}' 은 {REGIONS} 중 하나여야 합니다.")
        result[key.strip()] = region
    return result


def get_path(obj, dotted):
    """"speaker.residenceProvince" 같은 점 경로로 값 꺼내기. 리스트면 첫 원소를 봅니다."""
    cur = obj
    for key in dotted.split("."):
        if isinstance(cur, list):
            cur = cur[0] if cur else None
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    if isinstance(cur, list):
        cur = cur[0] if cur else None
    return cur


# ---------------------------------------------------------------------------
# 시간 · 텍스트 정리
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")


def parse_time(value):
    """초(숫자), "12.34", "HH:MM:SS(.fff)", "MM:SS" 를 초 단위 float으로. 실패하면 None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    m = _TIME_RE.match(s)
    if m:
        h = int(m.group(1) or 0)
        return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    try:
        return float(s)
    except ValueError:
        return None


_DUAL_RE = re.compile(r"\(([^()]*)\)/\(([^()]*)\)")
_NOISE_TAG_RE = re.compile(r"(?<![^\s])[a-zA-Z]/")
_BRACKET_RE = re.compile(r"\{[^{}]*\}|<[^<>]*>|&[^&\s]*&|\[[^\[\]]*\]")


def clean_transcript(text):
    """AI-Hub 전사 기호를 걷어 내고 사람이 읽는 문장만 남깁니다.

    - "(철자)/(발음)" 이중 전사 → 앞쪽(철자)
    - {웃음}, <noise>, &name&, [기타] 같은 태그 제거
    - "b/", "n/" 같은 잡음 표시 제거
    """
    if not text:
        return ""
    s = str(text)
    s = _DUAL_RE.sub(lambda m: m.group(1), s)
    s = _BRACKET_RE.sub(" ", s)
    s = _NOISE_TAG_RE.sub(" ", s)
    s = s.replace("+", " ").replace("*", " ").replace("/", " ")
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# 라벨 JSON 파싱
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    label_path: str
    audio_stem: str
    start: float  # 초. None 이면 파일 처음부터
    end: float    # 초. None 이면 파일 끝까지
    speaker_raw: str
    speaker_key: str
    region_raw: str
    transcript: str
    region: str = None
    audio_path: str = None
    split: str = ""
    filename: str = ""
    duration: float = 0.0
    extra: dict = field(default_factory=dict)


def _first(*values):
    for v in values:
        if v not in (None, ""):
            return v
    return None


def _speaker_key(label_stem, speaker_id, scope):
    if speaker_id in (None, ""):
        return f"{label_stem}:unknown"
    sid = str(speaker_id)
    if scope == "global":
        return sid
    if scope == "file":
        return f"{label_stem}:{sid}"
    # auto: 짧거나 숫자만 있는 id("1", "A")는 파일 안에서만 유효하다고 봅니다.
    if len(sid) <= 3 or sid.isdigit():
        return f"{label_stem}:{sid}"
    return sid


def _audio_stem_from_label(obj, label_path):
    """라벨 안에 오디오 파일 이름이 적혀 있으면 그걸, 없으면 라벨 파일 이름을 씁니다."""
    found = []

    def walk(o, depth=0):
        if depth > 4 or found:
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, list):
            for v in o[:3]:
                walk(v, depth + 1)
        elif isinstance(o, str) and o.lower().endswith(AUDIO_EXTS):
            found.append(o)

    walk(obj)
    if found:
        return os.path.splitext(os.path.basename(found[0].replace("\\", "/")))[0]
    return os.path.splitext(os.path.basename(label_path))[0]


def parse_dialect_utterance(obj, label_path, opts):
    """'한국어 방언 발화(○○도)' 형식: utterance[] 에 start/end, speaker[] 에 거주지."""
    label_stem = os.path.splitext(os.path.basename(label_path))[0]
    speakers = {}
    for sp in obj.get("speaker") or []:
        if isinstance(sp, dict) and sp.get("id") is not None:
            speakers[str(sp["id"])] = sp
    meta = obj.get("meta data") or obj.get("metadata") or obj.get("meta_data") or {}
    meta_region = _first(*(meta.get(k) for k in ("title", "category", "topic"))) if isinstance(meta, dict) else None

    segments = []
    for utt in obj.get("utterance") or []:
        if not isinstance(utt, dict):
            continue
        sid = utt.get("speaker_id")
        sp = speakers.get(str(sid), {}) if sid is not None else {}
        if opts.text_field == "standard":
            text = _first(utt.get("standard_form"), utt.get("form"), utt.get("dialect_form"))
        else:
            text = _first(utt.get("dialect_form"), utt.get("form"), utt.get("standard_form"))
        region_raw = _first(sp.get("principal_residence"), sp.get("birthplace"),
                            sp.get("current_residence"), meta_region)
        segments.append(Segment(
            label_path=label_path,
            audio_stem=_audio_stem_from_label(obj, label_path),
            start=parse_time(utt.get("start")),
            end=parse_time(utt.get("end")),
            speaker_raw=str(sid) if sid is not None else "",
            speaker_key=_speaker_key(label_stem, sid, opts.speaker_scope),
            region_raw=region_raw,
            transcript=clean_transcript(text),
        ))
    return segments


def parse_elderly_dialect(obj, label_path, opts):
    """'중·노년층 한국어 방언 데이터' 형식: speaker.residenceProvince, transcription.sentences[]."""
    label_stem = os.path.splitext(os.path.basename(label_path))[0]
    speaker = obj.get("speaker") or {}
    if isinstance(speaker, list):
        speaker = speaker[0] if speaker else {}
    sid = _first(speaker.get("speakerId"), speaker.get("id"))
    region_raw = _first(speaker.get("residenceProvince"), speaker.get("residence"))
    tr = obj.get("transcription") or {}
    text_key = "standard" if opts.text_field == "standard" else "dialect"
    other_key = "dialect" if text_key == "standard" else "standard"

    pieces = tr.get("sentences") or tr.get("segments") or []
    segments = []
    stem = _audio_stem_from_label(obj, label_path)
    for p in pieces:
        if not isinstance(p, dict):
            continue
        segments.append(Segment(
            label_path=label_path, audio_stem=stem,
            start=parse_time(p.get("startTime")), end=parse_time(p.get("endTime")),
            speaker_raw=str(sid or ""), speaker_key=_speaker_key(label_stem, sid, opts.speaker_scope),
            region_raw=region_raw,
            transcript=clean_transcript(_first(p.get(text_key), p.get(other_key), p.get("pronunciation"), p.get("value"))),
        ))
    if not segments:  # 문장 구간이 없으면 파일 전체를 한 발화로
        audio = obj.get("audio") or {}
        segments.append(Segment(
            label_path=label_path, audio_stem=stem,
            start=parse_time(audio.get("speechStartTime")), end=parse_time(audio.get("speechEndTime")),
            speaker_raw=str(sid or ""), speaker_key=_speaker_key(label_stem, sid, opts.speaker_scope),
            region_raw=region_raw,
            transcript=clean_transcript(_first(tr.get(text_key), tr.get(other_key))),
        ))
    return segments


def parse_generic(obj, label_path, opts):
    """형식을 모르는 라벨: 파일 전체를 한 발화로 보고, 지역은 --region-field 나 폴더 이름으로 찾습니다."""
    label_stem = os.path.splitext(os.path.basename(label_path))[0]
    sid = None
    for key in ("speaker.speakerId", "speaker.id", "speaker_id", "speakerId"):
        sid = get_path(obj, key)
        if sid:
            break
    text = None
    for key in ("transcription.dialect", "transcription.standard", "text", "transcript", "form"):
        text = get_path(obj, key)
        if isinstance(text, str) and text:
            break
    return [Segment(
        label_path=label_path, audio_stem=_audio_stem_from_label(obj, label_path),
        start=None, end=None, speaker_raw=str(sid or ""),
        speaker_key=_speaker_key(label_stem, sid, opts.speaker_scope),
        region_raw=None, transcript=clean_transcript(text if isinstance(text, str) else ""),
    )]


def parse_label(obj, label_path, opts):
    if isinstance(obj, dict) and isinstance(obj.get("utterance"), list):
        return "dialect_utterance", parse_dialect_utterance(obj, label_path, opts)
    if isinstance(obj, dict) and isinstance(obj.get("transcription"), dict):
        return "elderly_dialect", parse_elderly_dialect(obj, label_path, opts)
    return "generic", parse_generic(obj, label_path, opts)


def load_json(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError:
            continue
    raise ValueError("인코딩을 읽을 수 없습니다")


# ---------------------------------------------------------------------------
# 오디오 읽기 · 쓰기
# ---------------------------------------------------------------------------

class AudioFile:
    """wav(PCM 8/16/24/32bit), headerless pcm(16bit LE), soundfile이 있으면 flac 등."""

    def __init__(self, path, pcm_sample_rate):
        self.path = path
        ext = os.path.splitext(path)[1].lower()
        if ext in (".pcm", ".raw"):
            self.kind = "pcm"
            self.sr = pcm_sample_rate
            self.channels = 1
            self.n_frames = os.path.getsize(path) // 2
        elif ext == ".wav":
            try:
                with wave.open(path, "rb") as w:
                    self.kind = "wav"
                    self.sr = w.getframerate()
                    self.channels = w.getnchannels()
                    self.sampwidth = w.getsampwidth()
                    self.n_frames = w.getnframes()
            except (wave.Error, EOFError):
                self._init_soundfile()
        else:
            self._init_soundfile()

    def _init_soundfile(self):
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("이 형식을 읽으려면 soundfile 패키지가 필요합니다") from exc
        info = sf.info(self.path)
        self.kind = "soundfile"
        self.sr = info.samplerate
        self.channels = info.channels
        self.n_frames = info.frames

    @property
    def seconds(self):
        return self.n_frames / float(self.sr)

    def read(self, start_s, end_s):
        """[start_s, end_s) 구간을 float32 모노 배열(-1~1)로."""
        a = max(0, int(round((start_s or 0.0) * self.sr)))
        b = self.n_frames if end_s is None else min(self.n_frames, int(round(end_s * self.sr)))
        if b <= a:
            return np.zeros(0, dtype=np.float32)
        if self.kind == "pcm":
            data = np.memmap(self.path, dtype="<i2", mode="r")[a:b]
            return np.asarray(data, dtype=np.float32) / 32768.0
        if self.kind == "soundfile":
            import soundfile as sf
            data, _ = sf.read(self.path, start=a, stop=b, dtype="float32", always_2d=True)
            return data.mean(axis=1)
        with wave.open(self.path, "rb") as w:
            w.setpos(a)
            raw = w.readframes(b - a)
        width = self.sampwidth
        if width == 1:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            ints = (b8[:, 0].astype(np.int32) | (b8[:, 1].astype(np.int32) << 8) | (b8[:, 2].astype(np.int32) << 16))
            ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
            x = ints.astype(np.float32) / float(1 << 23)
        elif width == 4:
            x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
        else:
            raise RuntimeError(f"지원하지 않는 샘플 폭: {width}")
        if self.channels > 1:
            x = x.reshape(-1, self.channels).mean(axis=1)
        return x


def resample(x, sr_in, sr_out):
    if sr_in == sr_out or len(x) == 0:
        return x
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr_in, sr_out)
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except ImportError:
        # scipy 가 없으면 선형 보간 (품질은 낮지만 학습 스크립트가 librosa로 다시 리샘플합니다)
        n_out = int(round(len(x) * sr_out / sr_in))
        return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def write_wav(path, x, sr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = np.clip(x, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def normalize_audio(x, peak=0.95):
    x = x - float(np.mean(x)) if len(x) else x
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m < 1e-4:
        return None  # 사실상 무음
    return (x * (peak / m)).astype(np.float32)


# ---------------------------------------------------------------------------
# 파일 찾기
# ---------------------------------------------------------------------------

def parse_input_spec(spec):
    """"경로" 또는 "경로=지역키"."""
    path, region = spec, None
    if "=" in spec:
        head, _, tail = spec.rpartition("=")
        if tail.strip() in REGIONS:
            path, region = head, tail.strip()
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise SystemExit(f"입력 폴더가 없습니다: {path}")
    return path, region


def scan(inputs):
    labels = []  # (json_path, forced_region, root)
    audio_index = defaultdict(list)  # stem -> [paths]
    for root, forced in inputs:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                low = name.lower()
                full = os.path.join(dirpath, name)
                if low.endswith(".json"):
                    labels.append((full, forced, root))
                elif low.endswith(AUDIO_EXTS):
                    audio_index[os.path.splitext(name)[0]].append(full)
    return labels, audio_index


def _common_prefix_len(a, b):
    return len(os.path.commonpath([a, b])) if os.path.splitdrive(a)[0] == os.path.splitdrive(b)[0] else 0


def find_audio(stem, label_path, audio_index):
    cands = audio_index.get(stem)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    return max(cands, key=lambda p: _common_prefix_len(p, label_path))


# ---------------------------------------------------------------------------
# 균형 맞추기 · 나누기
# ---------------------------------------------------------------------------

def split_by_speaker(segments, valid_ratio, rng):
    """지역마다 화자 단위로 검증 세트를 고릅니다. 한 화자는 한쪽에만 들어갑니다."""
    by_region = defaultdict(lambda: defaultdict(list))
    for s in segments:
        by_region[s.region][s.speaker_key].append(s)
    for region, speakers in by_region.items():
        keys = sorted(speakers)
        rng.shuffle(keys)
        total = sum(len(speakers[k]) for k in keys)
        target = total * valid_ratio
        valid_n = 0
        for i, k in enumerate(keys):
            # 화자가 2명 이상이면 마지막 한 명은 반드시 학습용으로 남깁니다.
            if valid_n < target and valid_ratio > 0 and i < len(keys) - 1:
                for s in speakers[k]:
                    s.split = "valid"
                valid_n += len(speakers[k])
            else:
                for s in speakers[k]:
                    s.split = "train"


def round_robin_sample(segments, n, rng):
    """화자별로 돌아가며 하나씩 뽑아 n개. 특정 화자에 쏠리지 않게."""
    if len(segments) <= n:
        return list(segments)
    by_spk = defaultdict(list)
    for s in segments:
        by_spk[s.speaker_key].append(s)
    queues = []
    for k in sorted(by_spk):
        items = by_spk[k][:]
        rng.shuffle(items)
        queues.append(items)
    rng.shuffle(queues)
    picked = []
    while len(picked) < n:
        progressed = False
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop())
                progressed = True
        if not progressed:
            break
    return picked


def cap_per_speaker(segments, max_per_speaker, rng):
    if not max_per_speaker:
        return segments
    by_spk = defaultdict(list)
    for s in segments:
        by_spk[(s.region, s.speaker_key)].append(s)
    kept = []
    for key in sorted(by_spk):
        items = by_spk[key]
        rng.shuffle(items)
        kept.extend(items[:max_per_speaker])
    return kept


def balance(segments, per_region, no_balance, rng):
    """지역 × split 별로 같은 개수가 되게 줄입니다."""
    groups = defaultdict(list)
    for s in segments:
        groups[(s.region, s.split)].append(s)
    present = sorted({s.region for s in segments}, key=REGIONS.index)
    selected = []
    for split in ("train", "valid"):
        counts = {r: len(groups[(r, split)]) for r in present}
        if no_balance:
            target = None
        else:
            nonzero = [c for c in counts.values() if c > 0]
            target = min(nonzero) if nonzero else 0
            if per_region:
                share = per_region if split == "train" else max(1, round(per_region * 0.25))
                target = min(target, share) if target else share
        for r in present:
            items = groups[(r, split)]
            n = len(items) if target is None else min(target, len(items))
            selected.extend(round_robin_sample(items, n, rng))
    return selected


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="AI-Hub 방언 음성 데이터 → 말씨 지도 학습용 WAV + metadata.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", action="append", required=True, metavar="DIR[=REGION]",
                   help="압축을 푼 AI-Hub 폴더. 한 지역만 담긴 데이터는 '폴더=gyeongsang'처럼 지역을 붙이면 라벨보다 우선합니다. 여러 번 쓸 수 있어요.")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="결과 폴더 (학습 스크립트는 backend/data/raw 를 읽습니다)")
    p.add_argument("--overwrite", action="store_true", help="출력 폴더에 metadata.csv 가 있어도 덮어씁니다")
    p.add_argument("--dry-run", action="store_true", help="오디오는 쓰지 않고 지역별 개수만 셉니다")
    p.add_argument("--min-seconds", type=float, default=1.0, help="이보다 짧은 발화는 버립니다")
    p.add_argument("--max-seconds", type=float, default=5.0,
                   help="이보다 긴 발화는 앞부분만 자릅니다 (현재 CNN은 22050Hz 기준 약 3초만 봅니다)")
    p.add_argument("--target-sr", type=int, default=0,
                   help="저장 샘플레이트. 0이면 원본 그대로 (학습 스크립트가 librosa로 22050Hz로 다시 읽습니다)")
    p.add_argument("--pcm-sample-rate", type=int, default=16000, help="헤더 없는 .pcm 파일의 샘플레이트")
    p.add_argument("--text-field", choices=["dialect", "standard"], default="dialect",
                   help="transcript 열에 넣을 전사: 방언 표기 또는 표준어 표기")
    p.add_argument("--valid-ratio", type=float, default=0.2, help="검증용 비율 (화자 단위)")
    p.add_argument("--per-region", type=int, default=0,
                   help="지역별 학습 샘플 최대 개수 (검증은 그 1/4). 0이면 가장 적은 지역 개수에 맞춥니다")
    p.add_argument("--no-balance", action="store_true", help="지역별 개수를 맞추지 않습니다")
    p.add_argument("--max-per-speaker", type=int, default=200, help="한 화자에서 쓸 최대 발화 수 (0이면 제한 없음)")
    p.add_argument("--speaker-scope", choices=["auto", "global", "file"], default="auto",
                   help="화자 id를 데이터 전체에서 고유하다고 볼지, 파일 안에서만 고유하다고 볼지")
    p.add_argument("--region-field", action="append", default=[], metavar="DOTTED.PATH",
                   help="지역이 들어 있는 라벨 필드(점 경로). 기본 형식이 아닌 데이터에 씁니다")
    p.add_argument("--code-map", default="",
                   help="--region-field 값이 숫자 코드일 때의 매핑. 예: '1=standard,2=gangwon,3=chungcheong,4=gyeongsang,5=jeolla,6=jeju'")
    p.add_argument("--require-all-regions", action="store_true", help="6개 지역 중 하나라도 비면 멈춥니다")
    p.add_argument("--seed", type=int, default=42)
    return p


def resolve_region(seg, obj, forced, root, opts, code_map):
    if forced:
        return forced
    field_seen = False
    for path in opts.region_field:
        value = get_path(obj, path)
        if value not in (None, ""):
            field_seen = True
        r = normalize_region(value, code_map)
        if r:
            return r
    if field_seen:
        # 지정한 필드에 값이 있는데 매핑되지 않으면(예: 표준어만 고를 때 다른 지역 코드) 버립니다.
        return None
    r = normalize_region(seg.region_raw, code_map)
    if r:
        return r
    # 마지막으로 폴더 이름("[라벨]경상도_학습데이터" 등)에서 찾기
    rel = os.path.relpath(seg.label_path, os.path.dirname(root))
    for part in reversed(rel.replace("\\", "/").split("/")[:-1]):
        r = normalize_region(part)
        if r:
            return r
    return None


def collect(opts, log=print):
    inputs = [parse_input_spec(s) for s in opts.input]
    code_map = parse_code_map(opts.code_map)
    labels, audio_index = scan(inputs)
    log(f"라벨 JSON {len(labels)}개, 오디오 파일 {sum(len(v) for v in audio_index.values())}개를 찾았습니다.")

    stats = Counter()
    formats = Counter()
    unmapped_regions = Counter()
    segments = []
    audio_cache = {}
    for label_path, forced, root in labels:
        try:
            obj = load_json(label_path)
        except (ValueError, OSError) as exc:
            stats["라벨을 읽지 못함"] += 1
            log(f"  ! {label_path}: {exc}")
            continue
        fmt, segs = parse_label(obj, label_path, opts)
        formats[fmt] += 1
        for seg in segs:
            seg.audio_path = find_audio(seg.audio_stem, label_path, audio_index)
            if not seg.audio_path:
                stats["짝이 되는 오디오 없음"] += 1
                continue
            seg.region = resolve_region(seg, obj, forced, root, opts, code_map)
            if not seg.region:
                stats["지역을 알 수 없음"] += 1
                unmapped_regions[str(seg.region_raw)] += 1
                continue
            if seg.audio_path not in audio_cache:
                try:
                    audio_cache[seg.audio_path] = AudioFile(seg.audio_path, opts.pcm_sample_rate)
                except (RuntimeError, OSError) as exc:
                    audio_cache[seg.audio_path] = None
                    log(f"  ! {seg.audio_path}: {exc}")
            af = audio_cache[seg.audio_path]
            if af is None:
                stats["오디오를 열 수 없음"] += 1
                continue
            start = seg.start or 0.0
            end = seg.end if seg.end is not None else af.seconds
            # 시간이 밀리초로 적힌 경우를 감지 (파일 길이보다 훨씬 길면 1/1000)
            if end > af.seconds * 1.5 and end / 1000.0 <= af.seconds + 1.0:
                start, end = start / 1000.0, end / 1000.0
            end = min(end, af.seconds)
            if end - start < opts.min_seconds:
                stats["너무 짧음"] += 1
                continue
            if opts.max_seconds and end - start > opts.max_seconds:
                end = start + opts.max_seconds
            seg.start, seg.end, seg.duration = start, end, end - start
            segments.append(seg)
    return segments, stats, formats, unmapped_regions, audio_cache


def summarize(segments, title, log=print):
    table = Counter((s.region, s.split or "-") for s in segments)
    spk = defaultdict(set)
    for s in segments:
        spk[s.region].add(s.speaker_key)
    log(title)
    for r in REGIONS:
        tr, va = table.get((r, "train"), 0), table.get((r, "valid"), 0)
        other = table.get((r, "-"), 0)
        n = tr + va + other
        detail = f"학습 {tr} / 검증 {va}" if (tr or va) else f"{other}"
        log(f"  {r:12s} {n:7d}  ({detail}, 화자 {len(spk[r])}명)")


def main(argv=None, log=print):
    opts = build_parser().parse_args(argv)
    if not 0.0 <= opts.valid_ratio < 1.0:
        raise SystemExit("--valid-ratio 는 0 이상 1 미만이어야 합니다.")
    rng = random.Random(opts.seed)

    segments, stats, formats, unmapped, audio_cache = collect(opts, log)
    log(f"라벨 형식: {dict(formats)}")
    if stats:
        log(f"건너뜀: {dict(stats)}")
    if unmapped:
        log(f"지역으로 바꾸지 못한 값(상위 10개): {unmapped.most_common(10)}  → --input 폴더=지역 또는 --region-field/--code-map 을 쓰세요.")
    if not segments:
        raise SystemExit("쓸 수 있는 발화가 없습니다. 폴더 구조와 위 '건너뜀' 사유를 확인하세요.")

    summarize(segments, "\n[매핑된 발화 수]", log)
    missing = [r for r in REGIONS if not any(s.region == r for s in segments)]
    if missing:
        msg = f"데이터가 없는 지역: {missing}"
        if opts.require_all_regions:
            raise SystemExit(msg)
        log(f"\n⚠️  {msg} (이 지역은 학습되지 않습니다)")

    segments = cap_per_speaker(segments, opts.max_per_speaker, rng)
    split_by_speaker(segments, opts.valid_ratio, rng)
    selected = balance(segments, opts.per_region, opts.no_balance, rng)
    selected.sort(key=lambda s: (REGIONS.index(s.region), s.split, s.speaker_key, s.audio_path, s.start))
    summarize(selected, "\n[균형 맞춘 뒤]", log)

    if opts.dry_run:
        log("\n--dry-run 이라 파일은 쓰지 않았습니다.")
        return selected

    out_dir = os.path.abspath(opts.output)
    meta_path = os.path.join(out_dir, "metadata.csv")
    if os.path.exists(meta_path) and not opts.overwrite:
        raise SystemExit(f"{meta_path} 가 이미 있습니다. 덮어쓰려면 --overwrite 를 붙이세요.")
    os.makedirs(out_dir, exist_ok=True)

    written = []
    silent = 0
    used_names = set()
    for i, seg in enumerate(selected):
        af = audio_cache[seg.audio_path]
        x = normalize_audio(af.read(seg.start, seg.end))
        if x is None:
            silent += 1
            continue
        sr = af.sr
        if opts.target_sr and opts.target_sr != sr:
            x = resample(x, sr, opts.target_sr)
            sr = opts.target_sr
        base = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", seg.audio_stem)[:60]
        name = f"{base}_{int(round(seg.start * 100)):07d}"
        while name in used_names:
            name += "_"
        used_names.add(name)
        rel = f"aihub/{seg.region}/{name}.wav"
        write_wav(os.path.join(out_dir, rel), x, sr)
        seg.filename = rel
        written.append(seg)
        if (i + 1) % 1000 == 0:
            log(f"  {i + 1}/{len(selected)} 저장")
    if silent:
        log(f"무음이라 버린 발화: {silent}개")

    columns = ["filename", "speaker_id", "region", "transcript", "split", "duration", "source_audio", "start", "end"]

    def row(s):
        return {
            "filename": s.filename, "speaker_id": s.speaker_key, "region": s.region,
            "transcript": s.transcript, "split": s.split, "duration": f"{s.duration:.2f}",
            "source_audio": os.path.basename(s.audio_path), "start": f"{s.start:.2f}", "end": f"{s.end:.2f}",
        }

    for path, subset in ((meta_path, written),
                         (os.path.join(out_dir, "train.csv"), [s for s in written if s.split == "train"]),
                         (os.path.join(out_dir, "valid.csv"), [s for s in written if s.split == "valid"])):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            for s in subset:
                w.writerow(row(s))

    summary = {
        "regions": REGIONS,
        "counts": {r: {sp: sum(1 for s in written if s.region == r and s.split == sp) for sp in ("train", "valid")}
                   for r in REGIONS},
        "missing_regions": missing,
        "skipped": dict(stats),
        "label_formats": dict(formats),
        "options": {k: v for k, v in vars(opts).items() if k not in ("input",)},
    }
    with open(os.path.join(out_dir, "prepare_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log(f"\n✅ {len(written)}개 발화 저장 완료: {meta_path}")
    log("다음 단계: python ml/06_preprocess_multimodal.py  →  python ml/07_train_multimodal.py")
    return written


if __name__ == "__main__":
    main()
