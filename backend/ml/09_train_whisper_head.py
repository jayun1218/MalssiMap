"""[Whisper 2/2] 뽑아 둔 Whisper 특징으로 6개 지역 분류 헤드를 학습합니다.

    cd backend
    python ml/09_train_whisper_head.py --features data/processed/whisper_base_features.pt

출력: models/dialect_whisper_head.pt (서버가 시작할 때 자동으로 읽음)
      models/dialect_whisper_head.metrics.json (검증 성적)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

from dialect_model import DialectHead, build_checkpoint  # noqa: E402
from regions import REGION_NAMES_KO, REGIONS  # noqa: E402


def evaluate(head, x, y, speakers, batch_size=256):
    """발화 단위 정확도, macro F1, 지역별 재현율, 혼동 행렬, 화자 단위 정확도."""
    k = len(REGIONS)
    head.eval()
    with torch.no_grad():
        logp = torch.cat([
            torch.log_softmax(head(x[i:i + batch_size].float()), dim=-1) for i in range(0, len(x), batch_size)
        ])
    pred = logp.argmax(dim=-1).numpy()
    true = y.numpy()
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    recall, f1s = {}, []
    for c in range(k):
        tp = cm[c, c]
        support, predicted = cm[c].sum(), cm[:, c].sum()
        r = tp / support if support else 0.0
        pr = tp / predicted if predicted else 0.0
        recall[REGIONS[c]] = float(r)
        if support:
            f1s.append(2 * pr * r / (pr + r) if pr + r else 0.0)
    # 화자 단위: 한 화자의 발화 로그 확률을 평균 내서 판정 (실서비스에서 여러 조각을 평균 내는 것과 비슷)
    spk_correct, spk_total = 0, 0
    by_spk = {}
    for i, s in enumerate(speakers):
        by_spk.setdefault(s, []).append(i)
    for idx in by_spk.values():
        spk_total += 1
        spk_correct += int(logp[idx].mean(dim=0).argmax().item() == true[idx[0]])
    return {
        "accuracy": float((pred == true).mean()) if len(true) else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "speaker_accuracy": spk_correct / spk_total if spk_total else 0.0,
        "recall": recall,
        "confusion": cm.tolist(),
        "n": int(len(true)),
        "n_speakers": spk_total,
    }


def print_report(m):
    print(f"   정확도 {m['accuracy']*100:.1f}% | macro F1 {m['macro_f1']*100:.1f}% | "
          f"화자 단위 정확도 {m['speaker_accuracy']*100:.1f}% ({m['n']}개 발화, 화자 {m['n_speakers']}명)")
    names = [REGION_NAMES_KO[r] for r in REGIONS]
    print("   혼동 행렬 (행=정답, 열=예측)")
    # 지역 이름은 모두 한글 3글자(화면 폭 6칸)라 숫자 칸을 7칸으로 맞춤
    print(" " * 10 + "".join(" " + n for n in names))
    for n, row in zip(names, m["confusion"]):
        print("   " + n + " " + "".join(f"{v:>7}" for v in row))


def train_head(data, *, hidden=256, dropout=0.3, epochs=40, batch_size=64, lr=1e-3,
               weight_decay=1e-2, patience=8, label_smoothing=0.05, seed=42, device="cpu", verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if list(data["regions"]) != list(REGIONS):
        raise SystemExit(f"❌ 특징 파일의 지역 순서 {data['regions']} 가 regions.py {REGIONS} 와 다릅니다. 08 을 다시 돌리세요.")
    tr, va = data["train"], data["valid"]
    if len(tr["y"]) == 0:
        raise SystemExit("❌ 학습 데이터가 없습니다.")
    has_valid = len(va["y"]) > 0
    if not has_valid and verbose:
        print("⚠️ 검증 데이터가 없어 조기 종료 없이 정해진 에포크만큼 학습합니다.")

    k = len(REGIONS)
    counts = torch.bincount(tr["y"], minlength=k).float()
    missing = [REGIONS[i] for i in range(k) if counts[i] == 0]
    if missing and verbose:
        print(f"⚠️ 학습 데이터에 없는 지역: {missing} (이 지역은 예측하지 못합니다)")
    # 지역별 개수가 달라도 고르게 배우도록 가중치 (없는 지역은 0)
    weights = torch.where(counts > 0, counts.sum() / (k * counts.clamp_min(1)), torch.zeros_like(counts))

    head = DialectHead(data["n_layers"], data["feat_dim"], k, hidden=hidden, dropout=dropout).to(device)
    # 레이어 가중치와 LayerNorm 은 weight decay 를 걸지 않음 (0 쪽으로 끌려가 레이어 선택이 무뎌지지 않게)
    no_decay = [p_ for n_, p_ in head.named_parameters() if n_ == "layer_logits" or n_.startswith("norm.")]
    decay = [p_ for n_, p_ in head.named_parameters() if not (n_ == "layer_logits" or n_.startswith("norm."))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=label_smoothing)
    loader = DataLoader(TensorDataset(tr["x"], tr["y"]), batch_size=batch_size, shuffle=True)

    best, best_state, best_epoch, bad = float("-inf"), None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device).float(), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        sched.step()
        train_loss = total / len(tr["y"])
        head_cpu = head.to("cpu")
        if has_valid:
            m = evaluate(head_cpu, va["x"], va["y"], va["speakers"])
            score = m["macro_f1"]
            msg = f"valid 정확도 {m['accuracy']*100:.1f}% macro F1 {score*100:.1f}%"
        else:
            score, msg = -train_loss, ""
        history.append({"epoch": epoch, "train_loss": train_loss, "score": score})
        if verbose:
            print(f"Epoch {epoch:>3}/{epochs}  loss {train_loss:.4f}  {msg}")
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k_: v.detach().clone() for k_, v in head_cpu.state_dict().items()}
        else:
            bad += 1
        head.to(device)
        if has_valid and bad >= patience:
            if verbose:
                print(f"⏹️ {patience} 에포크 동안 나아지지 않아 멈춥니다.")
            break

    head = head.to("cpu")
    head.load_state_dict(best_state)
    metrics = {"best_epoch": best_epoch, "history": history,
               "layer_weights": [float(w) for w in head.layer_weights().detach()]}
    if has_valid:
        metrics["valid"] = evaluate(head, va["x"], va["y"], va["speakers"])
    metrics["train"] = evaluate(head, tr["x"], tr["y"], tr["speakers"])
    return head, metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default=os.path.join(BACKEND_DIR, "data", "processed", "whisper_base_features.pt"))
    p.add_argument("--out", default=os.path.join(BACKEND_DIR, "models", "dialect_whisper_head.pt"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    if not os.path.exists(args.features):
        raise SystemExit(f"❌ {args.features} 가 없습니다. ml/08_extract_whisper_features.py 를 먼저 실행하세요.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data = torch.load(args.features, map_location="cpu", weights_only=True)
    print(f"🚀 Whisper '{data['encoder']}' 특징으로 헤드 학습: train {len(data['train']['y'])}개, "
          f"valid {len(data['valid']['y'])}개, device={device}")
    head, metrics = train_head(
        data, hidden=args.hidden, dropout=args.dropout, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay, patience=args.patience, seed=args.seed, device=device,
    )

    if "valid" in metrics:
        print(f"\n📊 검증 결과 (best epoch {metrics['best_epoch']})")
        print_report(metrics["valid"])
    print("   레이어 가중치: " + ", ".join(f"{w:.2f}" for w in metrics["layer_weights"]))

    ckpt = build_checkpoint(
        head, encoder_name=data["encoder"], n_layers=data["n_layers"], feat_dim=data["feat_dim"],
        hidden=args.hidden, dropout=args.dropout, clip_seconds=data["clip_seconds"],
        metrics={k: metrics[k] for k in ("valid", "best_epoch") if k in metrics},
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(ckpt, args.out)
    with open(os.path.splitext(args.out)[0] + ".metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"✅ 저장: {args.out}  (서버를 다시 시작하면 적용됩니다)")


if __name__ == "__main__":
    main()
