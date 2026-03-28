from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "artifacts" / "raw_regression"


def main() -> None:
    rows = []
    for metrics_path in ARTIFACT_ROOT.glob("*/*/*/metrics.json"):
        target, sensor, model = metrics_path.parts[-4:-1]
        df = pd.read_json(metrics_path).T.reset_index().rename(columns={"index": "split"})
        for _, row in df.iterrows():
            rows.append({"target": target, "sensor": sensor, "model": model, **row.to_dict()})

    summary = pd.DataFrame(rows)
    if summary.empty:
        raise RuntimeError("No regression metrics found under artifacts/raw_regression")

    summary.to_csv(ARTIFACT_ROOT / "regression_summary.csv", index=False)
    test_only = summary[summary["split"] == "test"].copy()
    test_only.to_csv(ARTIFACT_ROOT / "regression_test_only.csv", index=False)

    paper_table = test_only.pivot_table(index=["target", "sensor"], columns="model", values=["RMSE", "R2", "PearsonR", "RPIQ", "MAE"])
    paper_table.columns = [f"{metric}_{model}" for metric, model in paper_table.columns]
    paper_table.reset_index().to_csv(ARTIFACT_ROOT / "regression_paper_table.csv", index=False)


if __name__ == "__main__":
    main()
