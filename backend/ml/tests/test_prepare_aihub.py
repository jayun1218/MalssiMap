"""00_prepare_aihub.py 스모크 테스트.

실제 AI-Hub 데이터 없이, 공개 문서에 적힌 라벨 형식을 흉내 낸 작은 가짜 데이터를
임시 폴더에 만들어 파이프라인을 끝까지 돌려 봅니다. numpy 만 있으면 됩니다.

    cd backend
    python -m unittest discover -s ml/tests -v
"""

import csv
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
import wave

import numpy as np

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("prepare_aihub", os.path.join(ML_DIR, "00_prepare_aihub.py"))
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def tone(seconds, sr, freq=220.0, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t)
    if channels > 1:
        x = np.stack([x] * channels, axis=1)
    return (x * 32767).astype("<i2")


def write_wav(path, seconds, sr=16000, channels=1, freq=220.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(tone(seconds, sr, freq, channels).tobytes())


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def dialect_utterance_label(name, residence, n_utts=6, ms=False):
    """'한국어 방언 발화' 공개 문서의 필드 이름을 따른 라벨 (화자 2명이 번갈아 말함)."""
    utts = []
    for i in range(n_utts):
        start, end = 1.0 + i * 3.0, 3.0 + i * 3.0
        if ms:
            start, end = start * 1000, end * 1000
        utts.append({
            "id": f"{name}.{i}", "form": "밥 묵었나", "standard_form": "밥 먹었니",
            "dialect_form": "(밥)/(밥) 묵었나 {웃음}", "speaker_id": str(1 + i % 2),
            "start": start, "end": end, "note": "", "eojeolList": [],
        })
    speakers = [{"id": str(k), "name": f"화자{k}", "age": "50대", "sex": "여",
                 "birthplace": residence, "principal_residence": residence,
                 "current_residence": residence} for k in (1, 2)]
    return {"id": name, "meta data": {"title": "방언 발화"}, "speaker": speakers,
            "setting": {"relation": "친구"}, "utterance": utts}


def elderly_label(name, province, speaker_id):
    """'중·노년층 한국어 방언 데이터' 공개 문서의 필드 이름을 따른 라벨."""
    sentences = [{"startTime": f"00:00:{1 + i * 3:02d}.000", "endTime": f"00:00:{3 + i * 3:02d}.500",
                  "dialect": "감자 먹었드래요", "standard": "감자 먹었어요", "pronunciation": "감자 머걷드래요"}
                 for i in range(4)]
    return {"speaker": {"speakerId": speaker_id, "residenceProvince": province, "residenceCity": 1},
            "audio": {"speechStartTime": "00:00:00", "speechEndTime": "00:00:14"},
            "transcription": {"dialect": "...", "standard": "...", "sentences": sentences}}


class PrepareAihubTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.out = os.path.join(self.tmp, "out")
        root = self.tmp

        # 1) 경상: 방언 발화 형식, 지역은 principal_residence 에서
        for k in range(3):
            write_json(f"{root}/gs/라벨링데이터/GS_{k}.json", dialect_utterance_label(f"GS_{k}", "경상남도 창원시"))
            write_wav(f"{root}/gs/원천데이터/GS_{k}.wav", 20)

        # 2) 전라: 같은 형식, 시간이 밀리초, 지역 필드가 비어 폴더 이름(전라도)에서 찾음
        for k in range(3):
            write_json(f"{root}/[라벨]전라도_학습/JL_{k}.json", dialect_utterance_label(f"JL_{k}", "", ms=True))
            write_wav(f"{root}/[원천]전라도_학습/JL_{k}.wav", 20, sr=22050)

        # 3) 강원·제주: 중·노년층 형식, 스테레오 44.1kHz
        for k in range(4):
            write_json(f"{root}/elderly/label/GW_{k}.json", elderly_label(f"GW_{k}", "gw", f"speakergw{k:04d}"))
            write_wav(f"{root}/elderly/wav/GW_{k}.wav", 15, sr=44100, channels=2)
            write_json(f"{root}/elderly/label/JJ_{k}.json", elderly_label(f"JJ_{k}", "jj", f"speakerjj{k:04d}"))
            write_wav(f"{root}/elderly/wav/JJ_{k}.wav", 15, sr=44100, channels=2)

        # 4) 충청: 형식을 모르는 라벨 + --region-field/--code-map
        for k in range(4):
            write_json(f"{root}/other/CC_{k}.json", {"info": {"dialect_code": "3"}, "speaker": {"speakerId": f"cc_spk_{k}"},
                                                    "text": "그려유"})
            write_wav(f"{root}/other/CC_{k}.wav", 2.5)

        # 충청 폴더에 섞인 다른 코드(1)는 --code-map 에 없으니 버려져야 함
        write_json(f"{root}/other/XX_0.json", {"info": {"dialect_code": "1"}, "speaker": {"speakerId": "xx"}, "text": "x"})
        write_wav(f"{root}/other/XX_0.wav", 2.5)

        # 5) 표준어: 헤더 없는 16kHz pcm, 폴더=standard 로 지역 지정
        for k in range(4):
            path = f"{root}/std/STD_{k}.pcm"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tone(2.5, 16000).tofile(path)
            write_json(f"{root}/std/STD_{k}.json", {"speaker": {"speakerId": f"std_spk_{k}"}, "text": "밥 먹었어요"})

        self.args = [
            "--input", f"{root}/gs", "--input", root + "/[라벨]전라도_학습", "--input", root + "/[원천]전라도_학습",
            "--input", f"{root}/elderly", "--input", f"{root}/other", "--input", f"{root}/std=standard",
            "--region-field", "info.dialect_code", "--code-map", "3=chungcheong",
            "--output", self.out, "--seed", "1",
        ]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_prepare(self, extra=()):
        logs = []
        result = prepare.main(self.args + list(extra), log=logs.append)
        return result, "\n".join(logs)

    def read_csv(self, name):
        with open(os.path.join(self.out, name), encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_end_to_end(self):
        written, logs = self.run_prepare()
        rows = self.read_csv("metadata.csv")
        self.assertEqual(len(rows), len(written))

        # 기존 학습 스크립트가 읽는 열이 있어야 함
        for col in ("filename", "speaker_id", "region", "transcript", "split"):
            self.assertIn(col, rows[0])

        # 6개 지역 모두 매핑되고, 학습 세트는 지역별 개수가 같아야 함
        regions = {r["region"] for r in rows}
        self.assertEqual(regions, set(prepare.REGIONS), logs)
        train_counts = {r: sum(1 for x in rows if x["region"] == r and x["split"] == "train") for r in regions}
        self.assertEqual(len(set(train_counts.values())), 1, train_counts)
        self.assertGreater(min(train_counts.values()), 0)

        # 같은 화자가 학습과 검증에 동시에 들어가면 안 됨
        train_spk = {r["speaker_id"] for r in rows if r["split"] == "train"}
        valid_spk = {r["speaker_id"] for r in rows if r["split"] == "valid"}
        self.assertTrue(valid_spk, "검증 세트가 비었습니다")
        self.assertFalse(train_spk & valid_spk)

        # 잘린 오디오: 모노 16bit, 길이는 min~max 초 사이
        for r in rows:
            path = os.path.join(self.out, r["filename"])
            with wave.open(path, "rb") as w:
                self.assertEqual(w.getnchannels(), 1)
                self.assertEqual(w.getsampwidth(), 2)
                secs = w.getnframes() / w.getframerate()
            self.assertGreaterEqual(secs, 0.99)
            self.assertLessEqual(secs, 5.01)

        self.assertNotIn("xx", {r["speaker_id"] for r in rows})

        # 전사 기호 정리
        gs = [r for r in rows if r["region"] == "gyeongsang"]
        self.assertEqual(gs[0]["transcript"], "밥 묵었나")

        # train.csv + valid.csv = metadata.csv
        self.assertEqual(len(self.read_csv("train.csv")) + len(self.read_csv("valid.csv")), len(rows))
        self.assertTrue(os.path.exists(os.path.join(self.out, "prepare_summary.json")))

    def test_dry_run_writes_nothing(self):
        self.run_prepare(["--dry-run"])
        self.assertFalse(os.path.exists(self.out))

    def test_refuses_to_overwrite(self):
        self.run_prepare()
        with self.assertRaises(SystemExit):
            self.run_prepare()
        self.run_prepare(["--overwrite"])

    def test_normalize_region(self):
        n = prepare.normalize_region
        self.assertEqual(n("경상북도 안동시"), "gyeongsang")
        self.assertEqual(n("gw"), "gangwon")
        self.assertEqual(n("서울특별시"), "standard")
        self.assertEqual(n("경기도 광주시"), "standard")
        self.assertEqual(n("광주광역시"), "jeolla")
        self.assertEqual(n("충청남도"), "chungcheong")
        self.assertIsNone(n("해외"))
        self.assertEqual(n("1", {"1": "standard"}), "standard")

    def test_parse_time(self):
        p = prepare.parse_time
        self.assertEqual(p(1.25), 1.25)
        self.assertEqual(p("00:01:02.5"), 62.5)
        self.assertEqual(p("01:00"), 60.0)
        self.assertIsNone(p("abc"))


if __name__ == "__main__":
    unittest.main()
