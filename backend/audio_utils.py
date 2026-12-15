"""학습과 서버 추론이 똑같이 쓰는 오디오 처리 함수 (numpy + 표준 라이브러리만 사용).

학습 데이터(00_prepare_aihub.py가 만든 1~5초 WAV)와 서버에 들어오는 녹음이
같은 방식으로 다듬어져야 모델이 헷갈리지 않습니다.
"""
import wave

import numpy as np

SAMPLE_RATE = 16000  # Whisper 인코더 입력 샘플레이트


def resample(x, sr_in, sr_out=SAMPLE_RATE):
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr_in), int(sr_out))
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except ImportError:
        n_out = int(round(len(x) * sr_out / sr_in))
        return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def load_wav_16k(path):
    """WAV를 16kHz 모노 float32로 읽습니다.

    16bit PCM WAV는 표준 라이브러리로 읽고, 그 밖의 형식은 librosa로 읽습니다.
    """
    try:
        with wave.open(path, "rb") as w:
            if w.getsampwidth() != 2:
                raise wave.Error("not 16-bit")
            sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return resample(x, sr, SAMPLE_RATE)
    except (wave.Error, EOFError):
        import librosa

        x, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        return x.astype(np.float32)


def trim_silence(x, top_db=35.0, frame=400, hop=160, pad=0.1):
    """앞뒤 무음을 잘라 냅니다. 가장 큰 프레임보다 top_db 이상 작은 구간을 무음으로 봅니다."""
    if len(x) < frame:
        return x
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / rms.max())
    loud = np.where(db > -top_db)[0]
    if len(loud) == 0:
        return x
    margin = int(pad * SAMPLE_RATE)
    start = max(0, loud[0] * hop - margin)
    end = min(len(x), loud[-1] * hop + frame + margin)
    return x[start:end]


def normalize_audio(x, peak=0.95):
    """평균을 빼고 피크를 맞춥니다 (00_prepare_aihub.py와 같은 방식). 무음이면 None."""
    if len(x) == 0:
        return None
    x = x - float(np.mean(x))
    m = float(np.max(np.abs(x)))
    if m < 1e-4:
        return None
    return (x * (peak / m)).astype(np.float32)


def prepare_audio(x):
    """무음 자르기 + 피크 정규화. 소리가 거의 없으면 None."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    return normalize_audio(trim_silence(x))


def split_into_clips(x, clip_seconds=5.0, max_clips=6, min_seconds=1.0):
    """긴 녹음을 학습 데이터 길이(기본 5초) 조각으로 나눕니다.

    마지막 조각이 min_seconds보다 짧으면 버리고(조각이 하나뿐이면 남김),
    조각이 max_clips보다 많으면 고르게 골라 씁니다.
    """
    n = max(1, int(clip_seconds * SAMPLE_RATE))
    if len(x) <= n:
        return [x]
    clips = [x[i:i + n] for i in range(0, len(x), n)]
    if len(clips) > 1 and len(clips[-1]) < int(min_seconds * SAMPLE_RATE):
        clips = clips[:-1]
    if len(clips) > max_clips:
        picks = np.linspace(0, len(clips) - 1, max_clips).round().astype(int)
        clips = [clips[i] for i in picks]
    return clips
