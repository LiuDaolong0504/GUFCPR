from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gufcpr.regression.config import GLOBAL_DEFAULTS, MODEL_HPARAMS
from gufcpr.regression.data import build_torch_loaders, load_regression_split
from gufcpr.regression.engine import TorchTrainConfig, evaluate_splits_pls, evaluate_splits_torch, fit_pls, save_loss_curve, save_metrics_json, save_pls_bundle, save_predictions_csv, train_torch_model
from gufcpr.regression.models import build_torch_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run single-target raw regression baseline")
    parser.add_argument("--sensor", choices=["atp8000", "bruker"], required=True)
    parser.add_argument("--model", choices=["pls", "bp", "cnn", "cnn_lstm", "lstm_cnn"], required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val-ratio", type=float, default=GLOBAL_DEFAULTS["val_ratio"])
    parser.add_argument("--random-state", type=int, default=GLOBAL_DEFAULTS["random_state"])
    parser.add_argument("--print-every", type=int, default=GLOBAL_DEFAULTS["print_every"])
    parser.add_argument("--max-components", type=int, default=None)
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def resolve_hparams(args: argparse.Namespace) -> dict:
    hparams = dict(MODEL_HPARAMS[args.model])
    if args.epochs is not None:
        hparams["epochs"] = args.epochs
    if args.batch_size is not None:
        hparams["batch_size"] = args.batch_size
    if args.lr is not None:
        hparams["lr"] = args.lr
    if args.max_components is not None:
        hparams["max_components"] = args.max_components
    if args.no_scheduler:
        hparams["use_scheduler"] = False
    return hparams


def run_experiment(sensor: str, model_name: str, target: str, *, val_ratio: float, random_state: int, print_every: int, overrides: dict | None = None, output_dir: Path | None = None) -> dict:
    hparams = dict(MODEL_HPARAMS[model_name])
    if overrides:
        hparams.update(overrides)

    split = load_regression_split(project_root=ROOT, sensor=sensor, target=target, val_ratio=val_ratio, random_state=random_state)
    out_dir = output_dir or (ROOT / "artifacts" / "raw_regression" / target / sensor / model_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {"target": target, "sensor": sensor, "model": model_name, "train_shape": list(split.train_x.shape), "val_shape": list(split.val_x.shape), "test_shape": list(split.test_x.shape), "hparams": hparams}

    if model_name == "pls":
        pls_result = fit_pls(split.train_x, split.train_y, max_components=hparams["max_components"])
        metrics, predictions = evaluate_splits_pls(pls_result["model"], split)
        save_pls_bundle(pls_result, split.scaler, out_dir)
        meta["best_n_components"] = pls_result["best_n_components"]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaders = build_torch_loaders(split, batch_size=hparams["batch_size"], device=device)
        model = build_torch_model(model_name, sensor).to(device)
        cfg = TorchTrainConfig(epochs=hparams["epochs"], batch_size=hparams["batch_size"], lr=hparams["lr"], random_state=random_state, print_every=print_every, use_scheduler=hparams.get("use_scheduler", True))
        model, losses = train_torch_model(model, loaders, cfg, device)
        torch.save({"state_dict": model.state_dict(), "config": vars(cfg)}, out_dir / "model.pt")
        save_loss_curve(losses, out_dir / "loss_curve.svg")
        metrics, predictions = evaluate_splits_torch(model, loaders, device)

    save_metrics_json(metrics, out_dir / "metrics.json")
    for split_name, pred in predictions.items():
        save_predictions_csv(pred["y_true"], pred["y_pred"], out_dir / f"{split_name}_predictions.csv")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"meta": meta, "metrics": metrics, "out_dir": str(out_dir)}


def main() -> None:
    args = build_parser().parse_args()
    result = run_experiment(sensor=args.sensor, model_name=args.model, target=args.target, val_ratio=args.val_ratio, random_state=args.random_state, print_every=args.print_every, overrides=resolve_hparams(args), output_dir=args.output_dir)
    print(json.dumps(result["metrics"]["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
