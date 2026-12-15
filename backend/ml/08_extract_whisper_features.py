"""[Whisper 1/2] metadata.csv 의 오디오에서 Whisper 인코더 특징을 뽑아 저장합니다.

인코더는 학습하지 않으므로 특징을 한 번만 뽑아 두면 헤드 학습(09)은 CPU에서도 금방 끝납니다.

    cd backend
    python ml/08_extract_whisper_features.py --encoder base

출력: data/processed/whisper_<encoder>_features.pt
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audio_utils import load_wav_16k, prepare_audio  # noqa: E402
from dialect_model import WhisperFeatureExtractor  # noqa: E402
from regions import LABEL_MAP, REGIONS  # noqa: E402
from split_utils import split_indices  # noqa: E402


def read_metadata(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = sorted({r["region"] for r in rows if r["region"] not in LABEL_MAP})
    if bad:
        raise SystemExit(f"❌ metadata.csv 에 모르는 지역 키가 있습니다: {bad} (가능: {REGIONS})")
    return rows


def extract_split(rows, raw_dir, extractor, clip_seconds, batch_size=16, log_every=200):
    """rows 의 오디오를 읽어 특징을 뽑습니다. 읽을 수 없거나 무음인 파일은 건너뜁니다."""
    feats, labels, speakers, files, skipped = [], [], [], [], []
    batch, batch_rows = [], []
    max_len = int(clip_seconds * 16000)
    started = time.time()

    def flush():
        if not batch:
            return
        feats.append(extractor(batch).to(torch.float16))
        for r in batch_rows:
            labels.append(LABEL_MAP[r["region"]])
            speakers.append(r["speaker_id"])
            files.append(r["filename"])
        batch.clear()
        batch_rows.clear()

    for i, row in enumerate(rows, 1):
        path = os.path.join(raw_dir, row["filename"])
        try:
            audio = prepare_audio(load_wav_16k(path))
        except Exception as e:  # 깨진 파일 하나 때문에 전체가 멈추지 않도록
            skipped.append((row["filename"], f"읽기 실패: {e}"))
            continue
        if audio is None:
            skipped.append((row["filename"], "무음"))
            continue
        batch.append(audio[:max_len])  # 학습 클립은 clip_seconds 이하 (서버도 같은 길이로 조각냄)
        batch_rows.append(row)
        if len(batch) >= batch_size:
            flush()
        if log_every and i % log_every == 0:
            rate = i / max(time.time() - started, 1e-6)
            print(f"  {i}/{len(rows)}  ({rate:.1f} 클립/초)")
    flush()

    if feats:
        x = torch.cat(feats)
    else:
        x = torch.zeros((0, extractor.n_layers, extractor.feat_dim), dtype=torch.float16)
    return {"x": x, "y": torch.tensor(labels, dtype=torch.long), "speakers": speakers, "files": files}, skipped


def build_features(rows, raw_dir, extractor, *, encoder_name, clip_seconds, batch_size=16, log_every=200):
    regions = [r["region"] for r in rows]
    groups = [r["speaker_id"] for r in rows]
    splits = [r.get("split", "") for r in rows]
    train_idx, valid_idx = split_indices(splits, np.zeros(len(rows)), np.array(regions), np.array(groups))
    out = {
        "encoder": encoder_name,
        "regions": list(REGIONS),
        "n_layers": extractor.n_layers,
        "feat_dim": extractor.feat_dim,
        "clip_seconds": float(clip_seconds),
    }
    all_skipped = []
    for name, idx in (("train", train_idx), ("valid", valid_idx)):
        print(f"🎧 {name}: {len(idx)}개 클립 특징 추출 중...")
        out[name], skipped = extract_split(
            [rows[i] for i in idx], raw_dir, extractor, clip_seconds, batch_size, log_every
        )
        all_skipped += skipped
    return out, all_skipped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", default="base",
                   help="Whisper 크기: tiny, base, small, medium ... (기본 base). 서버도 이 크기를 씁니다.")
    p.add_argument("--raw-dir", default=os.path.join(BACKEND_DIR, "data", "raw"))
    p.add_argument("--metadata", default=None, help="기본: <raw-dir>/metadata.csv")
    p.add_argument("--out", default=None, help="기본: data/processed/whisper_<encoder>_features.pt")
    p.add_argument("--clip-seconds", type=float, default=5.0, help="클립 최대 길이(초). 00_prepare_aihub 의 --max-seconds 와 맞추세요")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, mps")
    p.add_argument("--limit", type=int, default=0, help="빠른 시험용: 앞에서부터 이 개수만 사용")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    metadata = args.metadata or os.path.join(args.raw_dir, "metadata.csv")
    out_path = args.out or os.path.join(BACKEND_DIR, "data", "processed", f"whisper_{args.encoder}_features.pt")
    if not os.path.exists(metadata):
        raise SystemExit(f"❌ {metadata} 가 없습니다. ml/00_prepare_aihub.py (또는 01_generate_dummy.py) 를 먼저 실행하세요.")
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(f"❌ {out_path} 가 이미 있습니다. 다시 뽑으려면 --overwrite")

    rows = read_metadata(metadata)
    if args.limit:
        rows = rows[: args.limit]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    import whisper

    print(f"⏬ Whisper '{args.encoder}' 로드 중 (처음 한 번은 다운로드)... device={device}")
    model = whisper.load_model(args.encoder, device=device)
    extractor = WhisperFeatureExtractor.from_whisper(model, device)

    data, skipped = build_features(
        rows, args.raw_dir, extractor,
        encoder_name=args.encoder, clip_seconds=args.clip_seconds, batch_size=args.batch_size,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(data, out_path)

    print(f"✅ 저장: {out_path}")
    print(f"   train {len(data['train']['y'])}개, valid {len(data['valid']['y'])}개, 특징 {data['n_layers']} x {data['feat_dim']}")
    if skipped:
        print(f"⚠️ 건너뜀 {len(skipped)}개 (처음 5개): {skipped[:5]}")


if __name__ == "__main__":
    main()
