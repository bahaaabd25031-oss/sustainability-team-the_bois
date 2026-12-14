"""
train.py – one-command reproduction of the full Track 1 pipeline.

    python train.py

Steps: clean data → compare models (CV + validation) → refit the best model
on all training data → predict the test file → write

* ``submission_track1.csv``   (Record_ID, Dust_Storm) – the deliverable
* ``outputs/leaderboard.csv`` – metrics for every model
* ``outputs/metrics.json``    – summary used in the README
"""

import json
from pathlib import Path

import pandas as pd

import dust_pipeline as dp

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train_raw = pd.read_csv(DATA / "iraq_dust_train.csv")
    test_raw = pd.read_csv(DATA / "iraq_dust_test.csv")

    print("Running experiment (cleaning, CV, validation)…")
    res = dp.run_experiment(train_raw)

    r = res.report
    print(f"\nCleaning: {r.rows_in} rows → {r.rows_out} rows "
          f"({r.duplicates_removed} duplicates removed)")
    print(f"  governorate spellings fixed: {r.governorate_rows_fixed} rows")
    print(f"  impossible values set to NaN: {r.total_outliers} → {r.outliers}")

    lb = res.leaderboard
    print("\nLeaderboard (sorted by cross-validated F1):")
    print(lb.round(4).to_string(index=False))
    print(f"\nBest model: {res.best_name}")

    sub = dp.make_submission(res.final_model, test_raw)
    sub.to_csv(ROOT / "submission_track1.csv", index=False)
    print(f"\nWrote submission_track1.csv  ({len(sub)} rows, "
          f"{int(sub[dp.TARGET].sum())} predicted storms)")

    lb.to_csv(OUT / "leaderboard.csv", index=False)
    best = lb.iloc[0]
    metrics = {
        "best_model": res.best_name,
        "rows_raw": r.rows_in,
        "rows_clean": r.rows_out,
        "duplicates_removed": r.duplicates_removed,
        "governorate_rows_fixed": r.governorate_rows_fixed,
        "outliers_fixed": r.outliers,
        "cv_f1": round(float(best["CV_F1_mean"]), 4),
        "val_accuracy": round(float(best["Val_Accuracy"]), 4),
        "val_f1": round(float(best["Val_F1"]), 4),
        "val_roc_auc": round(float(best["Val_ROC_AUC"]), 4),
        "early_warning_val": {k: round(float(v), 4) for k, v in res.early_warning_metrics.items()},
        "test_predicted_storms": int(sub[dp.TARGET].sum()),
        "test_rows": len(sub),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Wrote outputs/leaderboard.csv and outputs/metrics.json")


if __name__ == "__main__":
    main()
