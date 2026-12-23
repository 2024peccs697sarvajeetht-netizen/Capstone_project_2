"""ML 2 - air-leg travel time: predict actual flight time (minutes) from what is known at booking.

Data: US BTS On-Time Performance, Jan-Mar 2024. Chronological split by flight date via the guard
(its own state folder ml_pipeline/air/, so the shipment model's frozen test set is untouched).
Baseline: the airline's own scheduled elapsed time. Scored on validation only here.

Run:  uv run python scripts/train_air_model.py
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
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml_pipeline"))
import guard  # noqa: E402
from freight_opt.config import load_config, path  # noqa: E402

STATE = ROOT / "ml_pipeline" / "air"
TARGET = "actual_elapsed_time"
CATS = ["origin", "dest", "reporting_airline"]
NUMS = ["distance", "dep_hour", "day_of_week", "month", "crs_elapsed_time"]


def prepare() -> pd.DataFrame:
    fl = pd.read_parquet(path("processed") / "flight_legs_raw.parquet")
    # cancelled / diverted flights have no flight time; they are a delay-risk question, not a time question
    fl = fl[(fl["cancelled"] == 0) & (fl["diverted"] == 0)].dropna(subset=[TARGET, "crs_elapsed_time"])
    fl["dep_hour"] = (fl["crs_dep_time"] // 100).astype(int)
    fl["month"] = fl["flight_date"].dt.month
    keep = ["flight_date", TARGET] + CATS + NUMS
    # 300k flights is plenty for this model and keeps training under a minute
    return fl[keep].sample(300_000, random_state=load_config()["random_seed"]).reset_index(drop=True)


def model(estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATS),
        ("num", "passthrough", NUMS),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def main() -> None:
    df = prepare()
    # Retraining re-creates the same split (fixed seed). After the final test the guard's state must not be
    # reset, so it is restored afterwards and the frozen test rows are checked to be identical.
    state_file = STATE / guard.STATE_FILE
    saved_state = state_file.read_text() if state_file.exists() else None
    train, val, test = guard.split(df, target=TARGET, time_col="flight_date", test_size=0.2, val_size=0.2,
                                   state_dir=STATE)
    if saved_state and json.loads(saved_state).get("test_touches", 0) > 0:
        if json.loads(state_file.read_text())["test_fingerprint"] != json.loads(saved_state)["test_fingerprint"]:
            raise SystemExit("retraining produced a different air test set - stop and check the data")
        state_file.write_text(saved_state)
    test.to_parquet(path("processed") / "air_split_test.parquet", index=False)
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,} (frozen)")

    feats = CATS + NUMS
    schedule_mae = mean_absolute_error(val[TARGET], val["crs_elapsed_time"])
    # simple model: flight time = a + b x distance
    linear = LinearRegression().fit(train[["distance"]], train[TARGET])
    # airline is categorical; airports (333 > the 255-category limit) go in as ordinal codes trees can split
    hgb = model(HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, categorical_features=[2],
                                              random_state=load_config()["random_seed"]))
    hgb.fit(train[feats], train[TARGET])
    res = {"airline schedule (baseline)": schedule_mae,
           "linear on distance": mean_absolute_error(val[TARGET], linear.predict(val[["distance"]])),
           "gradient boosting": mean_absolute_error(val[TARGET], hgb.predict(val[feats]))}
    print("validation MAE (minutes):", {k: round(v, 2) for k, v in res.items()})

    err = val[TARGET] - hgb.predict(val[feats])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(list(res), list(res.values()), color=["#BBBBBB", "#BBBBBB", "#4C72B0"])
    ax[0].set(ylabel="MAE (minutes)", title="Flight time error, validation weeks")
    ax[0].tick_params(axis="x", rotation=15)
    ax[1].hist(err.clip(-60, 60), bins=60)
    ax[1].set(xlabel="actual - predicted (minutes, clipped)", title="Gradient boosting residuals")
    gain = 1 - res["gradient boosting"] / schedule_mae
    guard.fig(12, "air_leg_time_mae", fig,
              f"The airline's own schedule is off by {schedule_mae:.1f} min on average; gradient boosting is off "
              f"by {res['gradient boosting']:.1f} min ({gain:.0%} better), using route, airline, hour and day. "
              f"90% of residuals fall within {np.percentile(err.abs(), 90):.0f} min, which sets the air-leg "
              f"time buffer for the optimizer.", state_dir=ROOT / "ml_pipeline")

    with open(path("models") / "air_time_model.pkl", "wb") as f:
        pickle.dump(hgb, f)
    (path("models") / "air_time_model.json").write_text(json.dumps(
        {"features": feats, "validation_mae_min": res, "p90_abs_error_min": float(np.percentile(err.abs(), 90))},
        indent=2))


if __name__ == "__main__":
    main()
