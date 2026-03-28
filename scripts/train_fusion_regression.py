from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gufcpr.fusion.data import build_torch_loaders, load_fusion_split
from gufcpr.fusion.engine import FusionTrainConfig, evaluate_splits_torch, save_loss_curve, save_metrics_json, save_predictions_csv, train_torch_model
from gufcpr.fusion.models import AttentionFusionCNNRegressor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GUFCPR attention-fusion regression")
    parser.add_argument("--target", required=True)
    parser.add_argument("--generated-train", required=True, type=Path)
    parser.add_argument("--generated-test", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=44)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--fusion-len", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = args.output_dir or (ROOT / "artifacts" / "fusion_regression" / args.target)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = load_fusion_split(ROOT, args.target, args.generated_train, args.generated_test, val_ratio=args.val_ratio, random_state=args.random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_torch_loaders(split, batch_size=args.batch_size, device=device)
    model = AttentionFusionCNNRegressor(hidden_dim=args.hidden_dim, fusion_len=args.fusion_len, num_heads=args.num_heads).to(device)
    cfg = FusionTrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, random_state=args.random_state, print_every=args.print_every, use_scheduler=not args.no_scheduler)

    model, losses = train_torch_model(model, loaders, cfg, device)
    metrics, predictions = evaluate_splits_torch(model, loaders, device)
    torch.save({"state_dict": model.state_dict(), "config": vars(cfg), "model_hparams": {"hidden_dim": args.hidden_dim, "fusion_len": args.fusion_len, "num_heads": args.num_heads}}, out_dir / "model.pt")
    save_loss_curve(losses, out_dir / "loss_curve.svg")
    save_metrics_json(metrics, out_dir / "metrics.json")
    for split_name, pred in predictions.items():
        save_predictions_csv(pred["y_true"], pred["y_pred"], out_dir / f"{split_name}_predictions.csv")
    (out_dir / "meta.json").write_text(json.dumps({"target": args.target, "generated_train": str(args.generated_train), "generated_test": str(args.generated_test)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
