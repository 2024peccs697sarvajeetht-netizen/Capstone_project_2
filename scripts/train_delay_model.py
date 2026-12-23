"""Steps 9-12 - baselines, candidate models, tuning and validation evaluation for the delay model.

Uses the train split for fitting/tuning (time-ordered folds) and the 2013 validation split for
comparison. The test split is not loaded here - it is scored once, in scripts/final_test.py.

Run:  uv run python scripts/train_delay_model.py
Writes models/delay_model.pkl (+ .json), reports/model_runs.csv, ml_pipeline/figures/09-12_*.png
Owner: Member 1 (Data & ML).
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.dummy import DummyClassifier, DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, mean_absolute_error,  # noqa: E402
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit  # noqa: E402
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml_pipeline"))
import guard  # noqa: E402
from freight_opt.config import load_config, path  # noqa: E402
from freight_opt.features.shipment_features import TARGET, TARGET_DAYS, TIME_COL, feature_columns  # noqa: E402
from freight_opt.models.baselines import GroupRateClassifier  # noqa: E402
from freight_opt.models.pipeline import make_model  # noqa: E402

STATE = ROOT / "ml_pipeline"
SEED = load_config()["random_seed"]
MIN_PRECISION = 0.5


def recall_at_precision(y, p, min_precision=MIN_PRECISION):
    """Best recall (and its threshold) among thresholds whose precision is at least `min_precision`."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = prec[:-1] >= min_precision
    if not ok.any():
        return 0.0, 1.0
    i = np.argmax(np.where(ok, rec[:-1], -1))
    return float(rec[i]), float(thr[i])


def scores(y, p) -> dict:
    rec, thr = recall_at_precision(y, p)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            f"recall_at_p{MIN_PRECISION}": rec, "threshold": thr,
            "f1_at_threshold": f1_score(y, (p >= thr).astype(int)) if rec > 0 else 0.0}


def tune(name, estimator, params, X, y, task="binary", scale=False, n_iter=25):
    """Randomised search on the training rows with time-ordered folds (never shuffled)."""
    search = RandomizedSearchCV(make_model(estimator, task, scale), params, n_iter=n_iter,
                                scoring="average_precision" if task == "binary" else "neg_mean_absolute_error",
                                cv=TimeSeriesSplit(n_splits=4), random_state=SEED, n_jobs=-1, refit=True)
    search.fit(X, y)
    print(f"  {name:<20} cv score {search.best_score_:.3f}  params {search.best_params_}")
    return search.best_estimator_, search.best_params_, search.best_score_


def main() -> None:
    proc = path("processed")
    train = pd.read_parquet(proc / "split_train.parquet").sort_values(TIME_COL).reset_index(drop=True)
    val = pd.read_parquet(proc / "split_val.parquet").sort_values(TIME_COL).reset_index(drop=True)
    feats = feature_columns()
    X_train, y_train = train[feats], train[TARGET]
    X_val, y_val = val[feats], val[TARGET]
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # ---------------- step 9: baselines
    models, runs = {}, []
    never_late = DummyClassifier(strategy="prior").fit(X_train, y_train)
    lookup = GroupRateClassifier().fit(train, y_train)
    models["B0 never late (dummy)"] = (never_late, X_val, {})
    models["B1 mode x destination rate"] = (lookup, val, {"keys": "shipment_mode,country", "smoothing": 20})

    # ---------------- steps 10-11: candidates, tuned on train with TimeSeriesSplit
    print("tuning on train (time-ordered folds):")
    logit, p, cv = tune("logistic", LogisticRegression(class_weight="balanced", max_iter=2000),
                        {"model__C": loguniform(1e-3, 10)}, X_train, y_train, scale=True, n_iter=15)
    models["B2 logistic regression"] = (logit, X_val, p | {"cv_pr_auc": round(cv, 4)})

    rf, p, cv = tune("random forest", RandomForestClassifier(class_weight="balanced_subsample", n_estimators=400,
                                                             random_state=SEED, n_jobs=-1),
                     {"model__max_depth": randint(3, 14), "model__min_samples_leaf": randint(2, 40),
                      "model__max_features": uniform(0.2, 0.6)}, X_train, y_train)
    models["M1 random forest"] = (rf, X_val, p | {"cv_pr_auc": round(cv, 4)})

    xgb, p, cv = tune("xgboost", XGBClassifier(n_estimators=400, scale_pos_weight=pos_weight, eval_metric="aucpr",
                                               random_state=SEED, n_jobs=-1, tree_method="hist"),
                      {"model__max_depth": randint(2, 6), "model__learning_rate": loguniform(0.01, 0.2),
                       "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5),
                       "model__min_child_weight": randint(1, 20), "model__reg_lambda": loguniform(0.1, 20)},
                      X_train, y_train)
    models["M2 xgboost"] = (xgb, X_val, p | {"cv_pr_auc": round(cv, 4)})

    # ---------------- step 12: validation comparison
    preds = {}
    for name, (m, Xv, params) in models.items():
        preds[name] = m.predict_proba(Xv)[:, 1]
        runs.append({"model": name, **{k: round(v, 4) for k, v in scores(y_val, preds[name]).items()},
                     "params": json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in params.items()})})
    runs = pd.DataFrame(runs).sort_values("pr_auc", ascending=False)
    runs.to_csv(ROOT / "reports" / "model_runs.csv", index=False)
    # every retraining is kept, so improvements (or regressions) over time stay visible
    history = ROOT / "reports" / "model_runs_history.csv"
    runs.assign(run_at=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")).to_csv(
        history, mode="a", header=not history.exists(), index=False)
    print("\nvalidation (2013):\n" + runs.drop(columns="params").to_string(index=False))

    candidates = runs[runs["model"].str.startswith(("B2", "M"))]
    best_name = candidates.iloc[0]["model"]
    best = models[best_name][0]
    best_p = preds[best_name]
    best_row = runs.set_index("model").loc[best_name]
    base_pr = runs.set_index("model").loc["B0 never late (dummy)", "pr_auc"]
    lookup_pr = runs.set_index("model").loc["B1 mode x destination rate", "pr_auc"]

    # PR curves
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in preds.items():
        if name.startswith("B0"):  # a constant guess has one operating point: precision = the late rate
            ax.axhline(y_val.mean(), color="black", ls="--", lw=1, label=f"{name} (AP {y_val.mean():.2f})")
            continue
        prec, rec, _ = precision_recall_curve(y_val, p)
        ax.plot(rec, prec, label=f"{name} (AP {average_precision_score(y_val, p):.2f})",
                lw=2.5 if name == best_name else 1.2)
    ax.axhline(MIN_PRECISION, color="grey", ls=":", lw=1)
    ax.set(xlabel="recall (share of late shipments caught)", ylabel="precision (share of alarms that were right)",
           title="Precision-recall on 2013 validation")
    ax.legend(fontsize=8)
    guard.fig(12, "pr_curves_validation", fig,
              f"Best model: {best_name} with PR-AUC {best_row['pr_auc']:.2f} vs {base_pr:.2f} for 'never late' and "
              f"{lookup_pr:.2f} for the mode x destination lookup. At precision >= {MIN_PRECISION} it catches "
              f"{best_row[f'recall_at_p{MIN_PRECISION}']:.0%} of 2013's late shipments.", state_dir=STATE)

    # confusion matrix at the chosen threshold
    thr = float(best_row["threshold"])
    cm = confusion_matrix(y_val, (best_p >= thr).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["on time", "late"], yticklabels=["on time", "late"],
           xlabel="predicted", ylabel="actual", title=f"{best_name}, threshold {thr:.2f}")
    tn, fp, fn, tp = cm.ravel()
    guard.fig(12, "confusion_matrix_validation", fig,
              f"At threshold {thr:.2f} the model flags {tp + fp:,} shipments: {tp:,} really were late and {fp:,} were "
              f"false alarms; {fn:,} late shipments were missed. Missed late shipments mean stock-outs, false alarms "
              f"mean paying for a faster mode - the threshold trades one for the other.", state_dir=STATE)

    # calibration
    frac, mean_p = calibration_curve(y_val, best_p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    ax.plot(mean_p, frac, "o-", label=best_name)
    ax.set(xlabel="predicted chance of being late", ylabel="actual share late", title="Calibration (2013)")
    ax.legend()
    guard.fig(12, "calibration_validation", fig,
              f"Average predicted late chance is {best_p.mean():.0%} vs an actual {y_val.mean():.0%} in 2013. "
              f"Scores rank shipments well but are not literal probabilities (class weights and the low-late "
              f"2006-2009 training years shift them), so the optimizer must use calibrated values.", state_dir=STATE)

    # ---------------- secondary: delay in days (regression)
    reg_train, reg_val = train[train[TARGET_DAYS].notna()], val[val[TARGET_DAYS].notna()]
    zero = DummyRegressor(strategy="constant", constant=0).fit(reg_train[feats], reg_train[TARGET_DAYS])
    median = DummyRegressor(strategy="median").fit(reg_train[feats], reg_train[TARGET_DAYS])
    reg, p, cv = tune("xgboost (delay days)", XGBRegressor(n_estimators=400, objective="reg:absoluteerror",
                                                           random_state=SEED, n_jobs=-1, tree_method="hist"),
                      {"model__max_depth": randint(2, 6), "model__learning_rate": loguniform(0.01, 0.2),
                       "model__subsample": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 20)},
                      reg_train[feats], reg_train[TARGET_DAYS], task="continuous", n_iter=15)
    reg_scores = {n: mean_absolute_error(reg_val[TARGET_DAYS], m.predict(reg_val[feats]))
                  for n, m in [("arrives on scheduled date (0)", zero), ("training median", median), ("xgboost", reg)]}
    print("\ndelay_days MAE on validation:", {k: round(v, 2) for k, v in reg_scores.items()})
    late_val = reg_val[reg_val[TARGET] == 1]
    late_mae = {n: mean_absolute_error(late_val[TARGET_DAYS], m.predict(late_val[feats]))
                for n, m in [("zero", zero), ("xgboost", reg)]}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(reg_scores), list(reg_scores.values()), color=["#BBBBBB", "#BBBBBB", "#4C72B0"])
    ax.set(ylabel="MAE (days)", title="Delay in days - mean absolute error, 2013 validation")
    guard.fig(12, "delay_days_mae_validation", fig,
              f"Predicting the delay in days: 'arrives on the scheduled date' is off by "
              f"{reg_scores['arrives on scheduled date (0)']:.1f} days on average, XGBoost by "
              f"{reg_scores['xgboost']:.1f}. On the shipments that really were late, the error is "
              f"{late_mae['zero']:.1f} days for the baseline vs {late_mae['xgboost']:.1f} for the model.",
              state_dir=STATE)

    # ---------------- save the selected pipelines (trained on train only; refit happens at the final test)
    models_dir = path("models")
    with open(models_dir / "delay_model.pkl", "wb") as f:
        pickle.dump(best, f)
    with open(models_dir / "delay_days_model.pkl", "wb") as f:
        pickle.dump(reg, f)
    meta = {"classifier": best_name, "threshold": thr, "features": feats,
            "validation": {k: float(v) for k, v in best_row.drop("params").items()},
            "params": json.loads(best_row["params"]), "delay_days_mae": reg_scores,
            "trained_on": f"{train[TIME_COL].min():%Y-%m-%d} to {train[TIME_COL].max():%Y-%m-%d}"}
    (models_dir / "delay_model.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nsaved {best_name} -> models/delay_model.pkl (threshold {thr:.3f})")


if __name__ == "__main__":
    main()
