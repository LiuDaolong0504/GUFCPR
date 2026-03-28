from __future__ import annotations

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
from gufcpr.p2pgan.evaluation import evaluation_fast
from gufcpr.p2pgan.models import PatchDiscriminator, UNetGenerator
from gufcpr.p2pgan.trainer import TrainConfig, model_trainer


OUTPUT_ROOT = ROOT / "artifacts" / "p2pgan_ablation"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_full_metrics() -> dict:
    metrics_path = ROOT / "artifacts" / "p2pgan" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "variant": "full",
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "CosineSimilarity": metrics["CosineSimilarity"],
        "MMD": metrics["MMD"],
        "PeakMatch": metrics["PeakMatch"],
        "note": "Loaded from artifacts/p2pgan/metrics.json",
    }


def run_variant(name: str, cfg: TrainConfig, device: torch.device) -> dict:
    out_dir = OUTPUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    train_bundle = load_data(ROOT / "data" / "trainval" / "ATP8000_A-C.csv", ROOT / "data" / "trainval" / "Bruker_A-C.csv", ROOT / "data" / "trainval" / "Labels_A-C.csv")
    test_bundle = load_data(ROOT / "data" / "test" / "ATP8000_D.csv", ROOT / "data" / "test" / "Bruker_D.csv", ROOT / "data" / "test" / "Labels_D.csv")

    loader = build_dataloader(train_bundle.atp_spectra.to_numpy(), train_bundle.bruker_spectra.to_numpy(), batch_size=cfg.batch_size)
    generator = UNetGenerator().to(device)
    discriminator = PatchDiscriminator().to(device) if cfg.use_patchgan else None
    generator, history = model_trainer(cfg, loader, generator, discriminator, device)
    generator.eval()

    with torch.no_grad():
        x_test = torch.tensor(test_bundle.atp_spectra.to_numpy(), dtype=torch.float32, device=device)
        pred_test = generator(x_test).cpu().numpy()
    real_test = test_bundle.bruker_spectra.to_numpy()

    metrics = evaluation_fast(real_test=real_test, fake_test=pred_test, visualize=False)
    record = {
        "variant": name,
        "MAE": metrics["MAE_test"],
        "RMSE": metrics["RMSE_test"],
        "CosineSimilarity": metrics["CosineSimilarity_test"],
        "MMD": metrics["MMD_test"],
        "PeakMatch": metrics["PeakMatch_test"],
        "note": "",
    }

    pred_df = pd.DataFrame(pred_test, columns=test_bundle.bruker_spectra.columns)
    pred_df.insert(0, "Series", pd.read_csv(ROOT / "data" / "test" / "ATP8000_D.csv")["Series"])
    pred_df.to_csv(out_dir / "generated_bruker_D.csv", index=False)
    pd.DataFrame({"epoch": np.arange(1, len(history["g_losses"]) + 1), "g_loss": history["g_losses"], "d_loss": history["d_losses"]}).to_csv(out_dir / "losses.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"generator_state_dict": generator.state_dict(), "config": asdict(cfg), "history": history}, out_dir / "final_checkpoint.pth")
    return record


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_cfg = TrainConfig(seed=42, epochs=1000, batch_size=32, lr_g=1e-4, lr_d=5e-5, lambda_l1=100.0, lambda_gp=10.0, lambda_deriv=20.0, d_steps=1, g_steps=1, grad_clip_g=1.0, grad_clip_d=1.0, ema_decay=0.999, print_every=100, use_derivative_loss=True, use_patchgan=True)

    records = [load_full_metrics()]
    records.append(run_variant("without_derivative_loss", TrainConfig(**{**asdict(base_cfg), "use_derivative_loss": False, "lambda_deriv": 0.0}), device))
    records.append(run_variant("without_patchgan", TrainConfig(**{**asdict(base_cfg), "use_patchgan": False}), device))

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(OUTPUT_ROOT / "ablation_summary.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
