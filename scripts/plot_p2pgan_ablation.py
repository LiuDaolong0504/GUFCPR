from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gufcpr.p2pgan.data import load_data
from gufcpr.p2pgan.plotting import configure_plot_style, plot_ablation_generated_spectra


def main() -> None:
    configure_plot_style()
    output_root = ROOT / "artifacts" / "p2pgan_ablation"
    test_bundle = load_data(ROOT / "data" / "test" / "ATP8000_D.csv", ROOT / "data" / "test" / "Bruker_D.csv", ROOT / "data" / "test" / "Labels_D.csv")
    x_axis = np.array(test_bundle.bruker_wavenumber)

    for variant, title in [("without_derivative_loss", "w/o derivative loss"), ("without_patchgan", "w/o PatchGAN")]:
        out_dir = output_root / variant
        pred_df = pd.read_csv(out_dir / "generated_bruker_D.csv")
        pred_test = pred_df.iloc[:, 1:].to_numpy()
        plot_ablation_generated_spectra(pred_test, x_axis, out_dir / "generated_spectra.svg", title)
        print(f"Saved: {out_dir / 'generated_spectra.svg'}")


if __name__ == "__main__":
    main()
