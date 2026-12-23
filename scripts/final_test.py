"""Step 14 - the final test. Runs ONCE; the guard refuses a second run.

1. Refit the selected late-delivery pipeline (same settings) on train + validation (2006-2013).
2. Score the frozen 2014-2015 test set through guard.final_test (PR-AUC). The model's scores from that
   single call are kept, so accuracy, recall, precision and the confusion matrix come from the same run.
3. The flagging threshold is the one chosen on validation, moved onto the refitted model through the
   calibrated late chance (the score scale changes when the class balance of the training rows changes).
4. Same for the air-leg model (its own frozen test set, MAE in minutes vs the airline schedule).

Run only after the user approves the final test:  uv run python scripts/final_test.py
Owner: Member 1 (Data & ML).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml_pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))
import guard  # noqa: E402
from error_analysis import classification_report  # noqa: E402
from freight_opt.config import path  # noqa: E402
from freight_opt.features.shipment_features import TARGET, feature_columns  # noqa: E402

STATE = ROOT / "ml_pipeline"


def class_weight_ratio(y) -> float:
    return float((y == 0).sum() / (y == 1).sum())


def main() -> None:
    proc, models = path("processed"), path("models")
    train = pd.read_parquet(proc / "split_train.parquet")
    val = pd.read_parquet(proc / "split_val.parquet")
    frozen = pd.read_parquet(proc / "split_test.parquet")
    feats = feature_columns()
    meta = json.loads((models / "delay_model.json").read_text())
    with open(models / "delay_model.pkl", "rb") as f:
        selected = pickle.load(f)

    # validation threshold -> calibrated late chance -> threshold for the refitted model
    w_train = class_weight_ratio(train[TARGET])
    s = meta["threshold"]
    chance = s / (s + (1 - s) * w_train)
    both = pd.concat([train, val], ignore_index=True)
    w_both = class_weight_ratio(both[TARGET])
    thr = chance * w_both / (1 - chance + chance * w_both)

    final = clone(selected).fit(both[feats], both[TARGET])
    kept = {}

    def predict(frame):
        kept["score"] = final.predict_proba(frame[feats])[:, 1]
        return kept["score"]

    pr_auc = guard.final_test(predict, frozen, target=TARGET, metric_fn=average_precision_score, state_dir=STATE)
    y = frozen[TARGET].to_numpy()
    results = {"late_model": {"pr_auc": pr_auc, "threshold_raw": thr, "threshold_calibrated_chance": chance,
                              **classification_report(y, kept["score"], thr),
                              "balanced_threshold": classification_report(y, kept["score"], 0.5)}}
    with open(models / "delay_model_final.pkl", "wb") as f:
        pickle.dump(final, f)

    # air legs: frozen test set in its own guard folder
    with open(models / "air_time_model.pkl", "rb") as f:
        air = pickle.load(f)
    air_frozen = pd.read_parquet(proc / "air_split_test.parquet")
    air_feats = json.loads((models / "air_time_model.json").read_text())["features"]

    def air_mae_minutes(y_true, y_pred):
        return mean_absolute_error(y_true, y_pred)

    mae = guard.final_test(lambda fr: air.predict(fr[air_feats]), air_frozen, target="actual_elapsed_time",
                           metric_fn=air_mae_minutes, state_dir=STATE / "air", pipeline_md=STATE / "PIPELINE.md")
    results["air_model"] = {"mae_min": mae, "schedule_mae_min": float(
        np.mean(np.abs(air_frozen["actual_elapsed_time"] - air_frozen["crs_elapsed_time"])))}

    (ROOT / "reports" / "final_test.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
