"""Whisper 인코더 + 분류 헤드 파이프라인 스모크 테스트.

실제 데이터와 사전학습 가중치 없이 돌아갑니다. 작은 Whisper 인코더를 무작위 가중치로 만들어
08(특징 추출) → 09(헤드 학습) → 체크포인트 저장/로드 → 서버 추론 함수까지 끝까지 확인합니다.
torch 와 openai-whisper 가 없으면 해당 테스트는 건너뜁니다 (오디오 유틸 테스트는 numpy 만 필요).

    cd backend
    python -m unittest discover -s ml/tests -v
"""
import csv
import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
import wave

import numpy as np

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.dirname(ML_DIR)
sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, ML_DIR)

import audio_utils  # noqa: E402
from regions import REGIONS  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import whisper
    from whisper.model import AudioEncoder

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ML_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tone(seconds, freq, sr=16000, silence=0.0, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * freq * t) + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    pad = np.zeros(int(silence * sr))
    return np.concatenate([pad, x, pad]).astype(np.float32)


def write_wav(path, x, sr=16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


class AudioUtilsTest(unittest.TestCase):
    def test_trim_and_normalize(self):
        x = tone(2.0, 220, silence=1.0)
        y = audio_utils.prepare_audio(x)
        self.assertLess(len(y), len(x) - 16000)  # 앞뒤 무음 1초씩이 대부분 잘림
        self.assertGreater(len(y), 2.0 * 16000)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 0.95, places=3)

    def test_silence_is_none(self):
        self.assertIsNone(audio_utils.prepare_audio(np.zeros(16000, dtype=np.float32)))
        self.assertIsNone(audio_utils.prepare_audio(np.zeros(0, dtype=np.float32)))

    def test_split_into_clips(self):
        sr = 16000
        self.assertEqual(len(audio_utils.split_into_clips(np.ones(3 * sr), 5.0)), 1)
        clips = audio_utils.split_into_clips(np.ones(int(10.5 * sr)), 5.0)
        self.assertEqual([len(c) for c in clips], [5 * sr, 5 * sr])  # 마지막 0.5초는 버림
        clips = audio_utils.split_into_clips(np.ones(int(11.5 * sr)), 5.0)
        self.assertEqual(len(clips), 3)
        clips = audio_utils.split_into_clips(np.ones(100 * sr), 5.0, max_clips=6)
        self.assertEqual(len(clips), 6)

    def test_load_wav_resamples(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "a.wav")
            write_wav(p, tone(1.0, 220, sr=22050), sr=22050)
            x = audio_utils.load_wav_16k(p)
            self.assertAlmostEqual(len(x) / 16000, 1.0, places=2)
        finally:
            shutil.rmtree(d)


@unittest.skipUnless(HAVE_TORCH, "torch / openai-whisper 가 없어 건너뜀")
class WhisperHeadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.encoder = AudioEncoder(n_mels=80, n_ctx=1500, n_state=32, n_head=2, n_layer=2).eval()

        class TinyWhisper(nn.Module):  # whisper.load_model 결과처럼 .encoder, .dims 만 흉내
            def __init__(self, enc):
                super().__init__()
                self.encoder = enc
                self.dims = type("Dims", (), {"n_mels": 80})()

        cls.fake_whisper = TinyWhisper(cls.encoder)
        cls.dm = importlib.import_module("dialect_model")
        cls.extract = load_script("extract_whisper", "08_extract_whisper_features.py")
        cls.train = load_script("train_whisper_head", "09_train_whisper_head.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_hidden_states_match_whisper_forward(self):
        mel = self.dm.log_mel(tone(2.0, 300), 80)[None]
        with torch.no_grad():
            ours = self.dm.encoder_hidden_states(self.encoder, mel)[-1]
            theirs = self.encoder(mel)
        self.assertEqual(len(self.dm.encoder_hidden_states(self.encoder, mel)), 3)
        self.assertTrue(torch.allclose(ours, theirs, atol=1e-5))

    def _make_dataset(self):
        raw = os.path.join(self.tmp, "raw")
        freqs = [180, 260, 380, 520, 700, 950]
        rows = []
        for region, f0 in zip(REGIONS, freqs):
            for spk, split in (("a", "train"), ("b", "train"), ("c", "valid")):
                for i in range(3):
                    name = f"aihub/{region}/{spk}_{i}.wav"
                    write_wav(os.path.join(raw, name), tone(1.5 + 0.5 * i, f0 * (1 + 0.03 * i)))
                    rows.append({"filename": name, "speaker_id": f"{region}_{spk}", "region": region,
                                 "transcript": "", "split": split})
        with open(os.path.join(raw, "metadata.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return raw, rows

    def test_end_to_end(self):
        raw, _ = self._make_dataset()
        rows = self.extract.read_metadata(os.path.join(raw, "metadata.csv"))
        extractor = self.dm.WhisperFeatureExtractor.from_whisper(self.fake_whisper, "cpu")
        data, skipped = self.extract.build_features(
            rows, raw, extractor, encoder_name="test", clip_seconds=5.0, batch_size=4, log_every=0)
        self.assertEqual(skipped, [])
        self.assertEqual(tuple(data["train"]["x"].shape), (36, 3, 64))
        self.assertEqual(len(data["valid"]["y"]), 18)

        # torch.save → weights_only 로드가 되는지 (09 가 그렇게 읽음)
        feat_path = os.path.join(self.tmp, "feats.pt")
        torch.save(data, feat_path)
        data = torch.load(feat_path, weights_only=True)

        head, metrics = self.train.train_head(data, epochs=60, patience=60, batch_size=8, verbose=False)
        self.assertIn("valid", metrics)
        self.assertEqual(len(metrics["layer_weights"]), 3)
        self.assertGreaterEqual(metrics["train"]["accuracy"], 0.5)  # 무작위 인코더라도 음 높이는 구분

        ckpt = self.dm.build_checkpoint(
            head, encoder_name="test", n_layers=data["n_layers"], feat_dim=data["feat_dim"],
            hidden=256, dropout=0.3, clip_seconds=data["clip_seconds"], metrics={"valid": metrics["valid"]})
        ckpt_path = os.path.join(self.tmp, "head.pt")
        torch.save(ckpt, ckpt_path)
        clf = self.dm.DialectClassifier.from_checkpoint(self.dm.load_checkpoint(ckpt_path), self.fake_whisper)

        probs, n = clf.predict(tone(12.0, 180, silence=0.5))
        self.assertEqual(n, 3)  # 12초 → 5초 조각 2개 + 2초 조각 1개
        self.assertEqual(list(probs), REGIONS)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)

        self.assertEqual(clf.predict(np.zeros(16000, dtype=np.float32)), (None, 0))

    def test_rejects_mismatched_checkpoint(self):
        head = self.dm.DialectHead(3, 64)
        ckpt = self.dm.build_checkpoint(head, encoder_name="test", n_layers=3, feat_dim=64,
                                        hidden=256, dropout=0.3, clip_seconds=5.0)
        bad = dict(ckpt, regions=list(reversed(REGIONS)))
        with self.assertRaises(ValueError):
            self.dm.DialectClassifier.from_checkpoint(bad, self.fake_whisper)
        bad = dict(ckpt, n_layers=7)
        with self.assertRaises(ValueError):
            self.dm.DialectClassifier.from_checkpoint(bad, self.fake_whisper)


if __name__ == "__main__":
    unittest.main()
