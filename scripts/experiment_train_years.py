"""Experiment: does leaving out 2006-2009 help? Same models, same tuning, same 2013 validation.

Only the training window changes. Nothing is saved except reports/experiment_train_years.csv,
so the chosen pipeline (scripts/train_delay_model.py) is not affected.

Run:  uv run python scripts/experiment_train_years.py
Owner: Member 1 (Data & ML).
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_delay_model import SEED, TARGET, TIME_COL, feature_columns, path, scores, tune  # noqa: E402


def main() -> None:
    proc = path("processed")
    train_all = pd.read_parquet(proc / "split_train.parquet").sort_values(TIME_COL).reset_index(drop=True)
    val = pd.read_parquet(proc / "split_val.parquet")
    feats = feature_columns()
    rows = []
    for label, start in [("2006-2012 (all years)", "2006-01-01"), ("2010-2012 only", "2010-01-01")]:
        train = train_all[train_all[TIME_COL] >= start].reset_index(drop=True)
        X, y = train[feats], train[TARGET]
        pos_weight = float((y == 0).sum() / (y == 1).sum())
        print(f"\n{label}: {len(train):,} rows, {y.mean():.1%} late")
        for name, est, params, scale in [
            ("logistic", LogisticRegression(class_weight="balanced", max_iter=2000),
             {"model__C": loguniform(1e-3, 10)}, True),
            ("xgboost", XGBClassifier(n_estimators=400, scale_pos_weight=pos_weight, eval_metric="aucpr",
                                      random_state=SEED, n_jobs=-1, tree_method="hist"),
             {"model__max_depth": randint(2, 6), "model__learning_rate": loguniform(0.01, 0.2),
              "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5),
              "model__min_child_weight": randint(1, 20), "model__reg_lambda": loguniform(0.1, 20)}, False),
        ]:
            model, _, _ = tune(name, est, params, X, y, scale=scale, n_iter=15)
            s = scores(val[TARGET], model.predict_proba(val[feats])[:, 1])
            rows.append({"train_window": label, "rows": len(train), "model": name,
                         **{k: round(v, 4) for k, v in s.items()}})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "experiment_train_years.csv", index=False)
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
