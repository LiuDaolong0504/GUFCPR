from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gufcpr.regression.config import DEFAULT_MODELS, DEFAULT_SENSORS, DEFAULT_TARGETS, GLOBAL_DEFAULTS, MODEL_HPARAMS
from run_raw_regression import run_experiment


def main() -> None:
    out_csv = ROOT / "artifacts" / "raw_regression" / "batch_run_status.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    status_rows = []
    total = len(DEFAULT_TARGETS) * len(DEFAULT_SENSORS) * len(DEFAULT_MODELS)
    step = 0

    for target in DEFAULT_TARGETS:
        for sensor in DEFAULT_SENSORS:
            for model_name in DEFAULT_MODELS:
                step += 1
                print(f"[{step}/{total}] target={target}, sensor={sensor}, model={model_name}")
                try:
                    result = run_experiment(sensor=sensor, model_name=model_name, target=target, val_ratio=GLOBAL_DEFAULTS["val_ratio"], random_state=GLOBAL_DEFAULTS["random_state"], print_every=GLOBAL_DEFAULTS["print_every"], overrides=dict(MODEL_HPARAMS[model_name]))
                    status_rows.append({"target": target, "sensor": sensor, "model": model_name, "status": "ok", "output_dir": result["out_dir"], "error": ""})
                except Exception as exc:
                    status_rows.append({"target": target, "sensor": sensor, "model": model_name, "status": "failed", "output_dir": "", "error": str(exc)})
                    print(f"Failed: {exc}")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["target", "sensor", "model", "status", "output_dir", "error"])
        writer.writeheader()
        writer.writerows(status_rows)


if __name__ == "__main__":
    main()
