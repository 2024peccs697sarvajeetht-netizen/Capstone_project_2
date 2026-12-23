"""Step 13 - error analysis on the 2013 validation split (the test split is not used here).

Answers: how accurate is it (accuracy next to the measures that matter on imbalanced data), where does
it fail (by mode, destination, route type), and why does it predict what it predicts (feature effects).

Run:  uv run python scripts/error_analysis.py
Writes reports/validation_metrics.json and ml_pipeline/figures/13_*.png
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
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml_pipeline"))
import guard  # noqa: E402
from freight_opt.config import path  # noqa: E402
from freight_opt.features.shipment_features import TARGET, feature_columns  # noqa: E402

STATE = ROOT / "ml_pipeline"


def classification_report(y, score, thr) -> dict:
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "accuracy_if_always_on_time": float((y == 0).mean()),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "pr_auc": average_precision_score(y, score),
            "roc_auc": roc_auc_score(y, score), "flagged": int(tp + fp), "caught_late": int(tp),
            "false_alarms": int(fp), "missed_late": int(fn), "correct_on_time": int(tn)}


def main() -> None:
    proc = path("processed")
    train = pd.read_parquet(proc / "split_train.parquet")
    val = pd.read_parquet(proc / "split_val.parquet")
    feats = feature_columns()
    with open(path("models") / "delay_model.pkl", "rb") as f:
        model = pickle.load(f)
    meta = json.loads((path("models") / "delay_model.json").read_text())
    y, score = val[TARGET].to_numpy(), model.predict_proba(val[feats])[:, 1]

    # accuracy at three thresholds, so the trade-off is visible
    w = float((train[TARGET] == 0).sum() / (train[TARGET] == 1).sum())
    thresholds = {"strict (precision >= 0.5, chosen on validation)": meta["threshold"],
                  "balanced (raw score 0.5)": 0.5,
                  "calibrated late chance >= 30%": 0.3 * w / (1 - 0.3 + 0.3 * w)}
    report = {name: classification_report(y, score, t) | {"raw_threshold": t} for name, t in thresholds.items()}
    (ROOT / "reports" / "validation_metrics.json").write_text(json.dumps(report, indent=2, default=float))
    for name, r in report.items():
        print(f"{name}: accuracy {r['accuracy']:.1%} (always-on-time {r['accuracy_if_always_on_time']:.1%}), "
              f"recall {r['recall']:.1%}, precision {r['precision']:.1%}, flagged {r['flagged']}")

    fig, ax = plt.subplots(figsize=(10, 4))
    names = ["always 'on time'"] + [n.split(" (")[0] for n in report]
    acc = [report[next(iter(report))]["accuracy_if_always_on_time"]] + [r["accuracy"] for r in report.values()]
    rec = [0.0] + [r["recall"] for r in report.values()]
    x = np.arange(len(names))
    ax.bar(x - 0.2, np.array(acc) * 100, 0.4, label="accuracy", color="#BBBBBB")
    ax.bar(x + 0.2, np.array(rec) * 100, 0.4, label="late shipments caught (recall)", color="#C44E52")
    ax.set_xticks(x, names)
    ax.set(ylabel="%", title="Why accuracy alone misleads (2013 validation)")
    ax.legend()
    b = report["balanced (raw score 0.5)"]
    guard.fig(13, "accuracy_vs_recall_validation", fig,
              f"Guessing 'on time' for every shipment is {acc[0]:.0%} accurate yet catches 0 late shipments. "
              f"At a balanced threshold the model is {b['accuracy']:.0%} accurate but catches {b['recall']:.0%} "
              f"of late shipments ({b['caught_late']} of {b['caught_late'] + b['missed_late']}), with "
              f"{b['false_alarms']} false alarms. Accuracy is reported, but recall/precision decide.",
              state_dir=STATE)

    # where it fails: PR-AUC per slice (with the slice's own late rate as its baseline)
    v = val.assign(score=score)
    rows = []
    for col in ("shipment_mode", "fulfill_via", "country"):
        for level, g in v.groupby(col):
            if len(g) >= 40 and 0 < g[TARGET].sum() < len(g):
                rows.append({"slice": f"{col}={level}", "n": len(g), "late_rate": g[TARGET].mean(),
                             "pr_auc": average_precision_score(g[TARGET], g["score"])})
    sl = pd.DataFrame(rows)
    sl["lift"] = sl["pr_auc"] / sl["late_rate"]
    sl = sl.sort_values("lift")
    sl.to_csv(ROOT / "reports" / "error_by_slice.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, max(4, 0.3 * len(sl))))
    ax.barh(sl["slice"], sl["lift"], color=np.where(sl["lift"] < 1.5, "#C44E52", "#4C72B0"))
    ax.axvline(1, color="black", lw=1)
    ax.set(xlabel="PR-AUC / slice late rate  (1 = no better than guessing)", title="Where the model works and fails")
    worst, best = sl.iloc[0], sl.iloc[-1]
    guard.fig(13, "error_by_slice_validation", fig,
              f"The model is weakest for {worst['slice']} (lift {worst['lift']:.1f}x, n={worst['n']}) and strongest "
              f"for {best['slice']} (lift {best['lift']:.1f}x, n={best['n']}). Slices near 1x are where planners "
              f"should not rely on the risk score.", state_dir=STATE)

    # why: for a linear model, contribution = coefficient x (value - training mean) - exact SHAP values
    prep, lr = model.named_steps["prep"], model.named_steps["model"]
    names_out = prep.get_feature_names_out()
    xt_train, xt_val = prep.transform(train[feats]), prep.transform(val[feats])
    contrib = (xt_val - xt_train.mean(axis=0)) * lr.coef_[0]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=names_out).sort_values().tail(15)
    direction = pd.Series(lr.coef_[0], index=names_out)[imp.index]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color=np.where(direction > 0, "#C44E52", "#4C72B0"))
    ax.set(xlabel="mean |contribution| to the late score (log-odds)", title="What drives the late-risk score (red = raises risk)")
    top = imp.index[::-1][:3].tolist()
    guard.fig(13, "feature_importance_validation", fig,
              f"The three biggest drivers are {', '.join(top)}. Red bars raise the late risk, blue lower it. For a "
              f"linear model these contributions are exact SHAP values, so the same numbers explain single "
              f"shipments in the dashboard.", state_dir=STATE)
    print("top drivers:", top)


if __name__ == "__main__":
    main()
