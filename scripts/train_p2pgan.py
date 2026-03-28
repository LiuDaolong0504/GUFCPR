from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gufcpr.p2pgan.data import build_dataloader, load_data
from gufcpr.p2pgan.metrics import evaluate_generation
from gufcpr.p2pgan.models import PatchDiscriminator, UNetGenerator
from gufcpr.p2pgan.plotting import configure_plot_style, plot_generated_spectra_with_zoom, plot_loss_curve
from gufcpr.p2pgan.trainer import TrainConfig, model_trainer


DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "p2pgan"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate P2PGAN")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-g", type=float, default=1e-4)
    parser.add_argument("--lr-d", type=float, default=5e-5)
    parser.add_argument("--lambda-l1", type=float, default=100.0)
    parser.add_argument("--lambda-gp", type=float, default=10.0)
    parser.add_argument("--lambda-deriv", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_plot_style()
    out_dir = args.output_dir
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    train_bundle = load_data(
        ROOT / "data" / "trainval" / "ATP8000_A-C.csv",
        ROOT / "data" / "trainval" / "Bruker_A-C.csv",
        ROOT / "data" / "trainval" / "Labels_A-C.csv",
    )
    test_bundle = load_data(
        ROOT / "data" / "test" / "ATP8000_D.csv",
        ROOT / "data" / "test" / "Bruker_D.csv",
        ROOT / "data" / "test" / "Labels_D.csv",
    )

    cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        lambda_l1=args.lambda_l1,
        lambda_gp=args.lambda_gp,
        lambda_deriv=args.lambda_deriv,
        print_every=args.print_every,
    )

    loader = build_dataloader(train_bundle.atp_spectra.to_numpy(), train_bundle.bruker_spectra.to_numpy(), batch_size=cfg.batch_size)
    generator = UNetGenerator().to(device)
    discriminator = PatchDiscriminator().to(device)
    generator, history = model_trainer(cfg, loader, generator, discriminator, device)

    plot_loss_curve(history, out_dir / "loss_curve.svg", start_i=10)

    x_test = torch.tensor(test_bundle.atp_spectra.to_numpy(), dtype=torch.float32, device=device)
    with torch.no_grad():
        pred_test = generator(x_test).cpu().numpy()
    true_test = test_bundle.bruker_spectra.to_numpy()

    plot_generated_spectra_with_zoom(
        pred_spectra=pred_test,
        x_axis=np.array(test_bundle.bruker_wavenumber),
        out_path=out_dir / "generated_spectra.svg",
        title="P2PGAN: Generated Spectrum",
    )

    metrics = evaluate_generation(true_test, pred_test)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({"epoch": np.arange(1, len(history["g_losses"]) + 1), "g_loss": history["g_losses"], "d_loss": history["d_losses"]}).to_csv(out_dir / "losses.csv", index=False)
    pred_df = pd.DataFrame(pred_test, columns=test_bundle.bruker_spectra.columns)
    pred_df.insert(0, "Series", pd.read_csv(ROOT / "data" / "test" / "ATP8000_D.csv")["Series"])
    pred_df.to_csv(out_dir / "generated_bruker_D.csv", index=False)
    torch.save({"generator_state_dict": generator.state_dict(), "config": asdict(cfg), "history": history}, model_dir / "final_checkpoint.pth")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
