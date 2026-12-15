"""사전학습 Whisper 인코더 + 6개 지역 분류 헤드.

구조
  1. Whisper 인코더(고정, 학습하지 않음)에 오디오를 넣어 레이어마다 은닉 상태를 얻습니다.
  2. 실제 소리가 있는 프레임만 골라 레이어마다 평균과 표준편차를 구합니다 (통계 풀링).
  3. 분류 헤드가 레이어별 특징을 학습 가능한 가중치로 섞은 뒤 작은 MLP로 6개 지역 점수를 냅니다.

인코더는 고정이라 학습할 때는 특징을 한 번만 뽑아 두고(ml/08) 헤드만 빠르게 학습합니다(ml/09).
서버는 STT에 쓰는 Whisper 모델을 그대로 공유하므로 모델을 따로 받지 않습니다.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audio_utils import SAMPLE_RATE, prepare_audio, split_into_clips
from regions import NUM_CLASSES, REGIONS

CHECKPOINT_FORMAT = 1
N_SAMPLES = 30 * SAMPLE_RATE  # Whisper 인코더는 30초 창 하나를 입력으로 받음
SAMPLES_PER_FRAME = 320  # mel hop 160 x conv2 stride 2 = 인코더 출력 1프레임(20ms)


# ---------------------------------------------------------------------------
# 1. 인코더 특징 추출
# ---------------------------------------------------------------------------
def log_mel(audio, n_mels):
    """클립 하나의 Whisper log-mel (30초로 패딩). 배치로 계산하면 정규화 기준이 섞이므로 하나씩."""
    import whisper

    x = whisper.pad_or_trim(torch.as_tensor(np.asarray(audio, dtype=np.float32)), N_SAMPLES)
    try:
        return whisper.log_mel_spectrogram(x, n_mels=n_mels)
    except TypeError:  # n_mels 인자가 없던 옛 openai-whisper
        return whisper.log_mel_spectrogram(x)


def encoder_hidden_states(encoder, mel):
    """openai-whisper AudioEncoder.forward 와 같은 계산을 하면서 레이어마다 출력을 모읍니다.

    반환: [임베딩 출력, 블록1, ..., 마지막 블록(ln_post 적용)] 길이 n_layer + 1, 각 [B, T, D]
    """
    x = F.gelu(encoder.conv1(mel))
    x = F.gelu(encoder.conv2(x))
    x = x.permute(0, 2, 1)
    x = (x + encoder.positional_embedding[: x.shape[1]]).to(x.dtype)
    states = [x]
    for block in encoder.blocks:
        x = block(x)
        states.append(x)
    states[-1] = encoder.ln_post(x)
    return states


def pooled_layer_features(states, valid_frames):
    """레이어마다 실제 소리 구간 프레임의 평균과 표준편차 → [B, n_layer + 1, 2D]"""
    t = states[0].shape[1]
    mask = (torch.arange(t, device=valid_frames.device)[None, :] < valid_frames[:, None])
    mask = mask.to(states[0].dtype).unsqueeze(-1)  # [B, T, 1]
    n = mask.sum(dim=1)  # [B, 1]
    feats = []
    for h in states:
        mean = (h * mask).sum(dim=1) / n
        var = (((h - mean[:, None, :]) ** 2) * mask).sum(dim=1) / n
        feats.append(torch.cat([mean, var.clamp_min(1e-6).sqrt()], dim=-1))
    return torch.stack(feats, dim=1)


class WhisperFeatureExtractor:
    """고정된 Whisper 인코더로 클립마다 레이어별 풀링 특징을 뽑습니다."""

    def __init__(self, encoder, n_mels, device="cpu"):
        self.encoder = encoder.to(device).eval()
        self.n_mels = n_mels
        self.device = torch.device(device)
        self.n_layers = len(encoder.blocks) + 1
        self.feat_dim = 2 * encoder.positional_embedding.shape[1]
        self.max_frames = encoder.positional_embedding.shape[0]

    @classmethod
    def from_whisper(cls, whisper_model, device=None):
        device = device or next(whisper_model.parameters()).device
        return cls(whisper_model.encoder, whisper_model.dims.n_mels, device)

    @torch.no_grad()
    def __call__(self, clips):
        """clips: 16kHz float 배열 리스트 → float32 텐서 [len(clips), n_layers, feat_dim]"""
        mels = torch.stack([log_mel(c[:N_SAMPLES], self.n_mels) for c in clips]).to(self.device)
        dtype = next(self.encoder.parameters()).dtype
        valid = torch.tensor(
            [min(self.max_frames, max(1, math.ceil(len(c) / SAMPLES_PER_FRAME))) for c in clips],
            device=self.device,
        )
        states = encoder_hidden_states(self.encoder, mels.to(dtype))
        return pooled_layer_features(states, valid).float().cpu()


# ---------------------------------------------------------------------------
# 2. 분류 헤드
# ---------------------------------------------------------------------------
class DialectHead(nn.Module):
    """레이어 가중합 + LayerNorm + 2층 MLP."""

    def __init__(self, n_layers, feat_dim, num_classes=NUM_CLASSES, hidden=256, dropout=0.3):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(feat_dim)
        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def layer_weights(self):
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, feats):  # feats: [B, n_layers, feat_dim]
        w = self.layer_weights().to(feats.dtype)
        x = (feats * w[None, :, None]).sum(dim=1)
        return self.mlp(self.norm(x))


def build_checkpoint(head, *, encoder_name, n_layers, feat_dim, hidden, dropout, clip_seconds, metrics=None):
    return {
        "format": CHECKPOINT_FORMAT,
        "encoder": encoder_name,
        "regions": list(REGIONS),
        "n_layers": int(n_layers),
        "feat_dim": int(feat_dim),
        "hidden": int(hidden),
        "dropout": float(dropout),
        "clip_seconds": float(clip_seconds),
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "metrics": metrics or {},
    }


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


# ---------------------------------------------------------------------------
# 3. 추론
# ---------------------------------------------------------------------------
class DialectClassifier:
    """서버에서 쓰는 추론기: 오디오 → 6개 지역 확률."""

    def __init__(self, extractor, head, checkpoint):
        self.extractor = extractor
        self.head = head.eval()
        self.checkpoint = checkpoint
        self.clip_seconds = checkpoint.get("clip_seconds", 5.0)

    @classmethod
    def from_checkpoint(cls, checkpoint, whisper_model, device=None):
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"지원하지 않는 체크포인트 형식입니다: {checkpoint.get('format')}")
        if list(checkpoint.get("regions", [])) != list(REGIONS):
            raise ValueError(
                f"체크포인트의 지역 순서 {checkpoint.get('regions')} 가 regions.py {REGIONS} 와 다릅니다. 다시 학습하세요."
            )
        extractor = WhisperFeatureExtractor.from_whisper(whisper_model, device)
        if (extractor.n_layers, extractor.feat_dim) != (checkpoint["n_layers"], checkpoint["feat_dim"]):
            raise ValueError(
                f"Whisper '{checkpoint['encoder']}' 인코더로 학습한 헤드인데, 로드된 Whisper 모델의 크기가 다릅니다."
            )
        head = DialectHead(
            checkpoint["n_layers"], checkpoint["feat_dim"], len(REGIONS),
            hidden=checkpoint["hidden"], dropout=checkpoint["dropout"],
        )
        head.load_state_dict(checkpoint["state_dict"])
        return cls(extractor, head, checkpoint)

    @torch.no_grad()
    def predict(self, audio):
        """16kHz 오디오 배열 → ({지역: 확률}, 사용한 조각 수). 소리가 거의 없으면 (None, 0)."""
        x = prepare_audio(audio)
        if x is None:
            return None, 0
        clips = split_into_clips(x, clip_seconds=self.clip_seconds)
        feats = self.extractor(clips)
        log_probs = torch.log_softmax(self.head(feats), dim=-1)
        # 조각별 로그 확률 평균 → 다시 정규화 (조각들이 모두 동의하는 지역이 높아짐)
        probs = torch.softmax(log_probs.mean(dim=0), dim=-1).numpy()
        return {region: float(p) for region, p in zip(REGIONS, probs)}, len(clips)
