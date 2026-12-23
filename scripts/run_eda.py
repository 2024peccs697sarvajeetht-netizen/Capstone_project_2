"""Steps 1-2 - data inspection and exploratory data analysis.

Writes ml_pipeline/data_profile.json and the figures in ml_pipeline/figures/, and records
one plain-English explanation per figure in ml_pipeline/PIPELINE.md.

Run:  uv run python scripts/run_eda.py
Owner: Member 1 (Data & ML).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml_pipeline"))
import guard  # noqa: E402
from freight_opt.config import path  # noqa: E402

STATE = ROOT / "ml_pipeline"
MODES = ["Air", "Air Charter", "Truck", "Ocean"]


def to_number(s: pd.Series) -> pd.Series:
    """Numeric value where the cell is a number, NaN where it is text like 'See ASN-...'."""
    return pd.to_numeric(s, errors="coerce")


def shipment_figures(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # 1. how often each mode is used, and how often it is late
    by_mode = (df.assign(mode=df["shipment_mode"].fillna("(missing)"))
                 .groupby("mode")
                 .agg(shipments=("id", "size"), late_rate=("is_late", "mean")))
    by_mode = by_mode.sort_values("shipments", ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    by_mode["shipments"].plot.bar(ax=ax[0], color="#4C72B0", title="Shipments per mode")
    (by_mode["late_rate"] * 100).plot.bar(ax=ax[1], color="#DD8452", title="% delivered late, per mode")
    ax[1].set_ylabel("% late")
    for a in ax:
        a.set_xlabel("")
        a.tick_params(axis="x", rotation=0)
    air_share = by_mode.loc["Air", "shipments"] / len(df)
    worst = by_mode["late_rate"].idxmax()
    guard.fig(2, "mode_usage_and_late_rate", fig,
              f"Air carries {air_share:.0%} of all shipments while Ocean carries only "
              f"{by_mode.loc['Ocean', 'shipments']:,}; the highest late rate is '{worst}' at "
              f"{by_mode.loc[worst, 'late_rate']:.0%}. Mode is clearly a key feature, and the heavy use of air "
              f"is the cost the optimizer can attack.", state_dir=STATE)

    # 2. how late, when late (delay in days, clipped for readability)
    late = df[df["delay_days"] > 0]
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=late[late["shipment_mode"].isin(MODES)], x="shipment_mode", y="delay_days",
                order=MODES, showfliers=False, ax=ax)
    ax.set(title="Days late (late shipments only, outliers hidden)", xlabel="", ylabel="days late")
    med = late.groupby("shipment_mode")["delay_days"].median()
    guard.fig(2, "delay_days_when_late", fig,
              f"When a shipment is late, the median delay is {late['delay_days'].median():.0f} days overall "
              f"(Air {med.get('Air', np.nan):.0f}, Truck {med.get('Truck', np.nan):.0f}, Ocean "
              f"{med.get('Ocean', np.nan):.0f}). Delays are right-skewed with a long tail, so MAE (not RMSE) "
              f"and a log transform are the sensible choices.", state_dir=STATE)

    # 3. late rate over time - decides whether a time-based split is fair
    yearly = df.groupby(df["scheduled_delivery_date"].dt.year).agg(
        shipments=("id", "size"), late_rate=("is_late", "mean"))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(yearly.index, yearly["shipments"], color="#4C72B0", alpha=0.6, label="shipments")
    ax2 = ax.twinx()
    ax2.plot(yearly.index, yearly["late_rate"] * 100, color="#C44E52", marker="o", label="% late")
    ax.set(title="Shipments and late rate by scheduled year", xlabel="year", ylabel="shipments")
    ax2.set_ylabel("% late")
    ax2.grid(False)
    guard.fig(2, "late_rate_by_year", fig,
              f"The late rate moves from {yearly['late_rate'].iloc[0]:.0%} to "
              f"{yearly['late_rate'].iloc[-1]:.0%} across the years, with a range of "
              f"{yearly['late_rate'].min():.0%}-{yearly['late_rate'].max():.0%}. Because behaviour changes over "
              f"time, we must split by date (train on the past, test on the latest years) - a random split "
              f"would hide this drift.", state_dir=STATE)

    # 4. text hiding inside number and date columns
    cols = {"weight_kilograms": "weight", "freight_cost_usd": "freight cost",
            "line_item_insurance_usd": "insurance", "line_item_value": "line value"}
    share_text = {label: (to_number(df[c]).isna() & df[c].notna()).mean() for c, label in cols.items()}
    share_text["PO sent date"] = df["po_sent_to_vendor_date"].isna().mean()
    share_text["PQ sent date"] = df["pq_first_sent_to_client_date"].isna().mean()
    s = pd.Series(share_text).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    (s * 100).plot.barh(ax=ax, color="#8172B2")
    ax.set(title="% of cells that are text or missing instead of a value", xlabel="%")
    top = df.loc[to_number(df["freight_cost_usd"]).isna(), "freight_cost_usd"].str.slice(0, 22)
    guard.fig(2, "text_inside_numeric_columns", fig,
              f"{share_text['weight']:.0%} of weight and {share_text['freight cost']:.0%} of freight-cost cells "
              f"are text (most common: '{top.value_counts().index[0]}...'), and "
              f"{share_text['PO sent date']:.0%} of PO dates are not real dates. Step 4 must convert these "
              f"to missing values with a flag, and recover values that point to another shipment's ASN.",
              state_dir=STATE)

    # 5. freight cost per kg by mode - the price gap the optimizer exploits
    w, c = to_number(df["weight_kilograms"]), to_number(df["freight_cost_usd"])
    per_kg = (c / w).where((w > 0) & (c > 0))
    d = df.assign(usd_per_kg=per_kg).dropna(subset=["usd_per_kg"])
    d = d[d["shipment_mode"].isin(MODES)]
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=d, x="shipment_mode", y="usd_per_kg", order=MODES, showfliers=False, ax=ax)
    ax.set(yscale="log", title="Freight cost per kg (shipments with numeric cost and weight)",
           xlabel="", ylabel="USD per kg (log scale)")
    med = d.groupby("shipment_mode")["usd_per_kg"].median()
    guard.fig(2, "freight_cost_per_kg_by_mode", fig,
              f"Median freight cost is ${med['Air']:.2f}/kg by Air vs ${med['Ocean']:.2f}/kg by Ocean and "
              f"${med['Truck']:.2f}/kg by Truck (n={len(d):,} usable rows). Air costs about "
              f"{med['Air'] / med['Ocean']:.0f}x ocean per kg: moving even some shipments off air is where "
              f"the money is. These medians (train years only) will calibrate the optimizer costs.",
              state_dir=STATE)

    # 6. busiest lanes and their late rate
    lanes = (df.assign(lane=df["origin_country"] + " -> " + df["country"])
               .groupby("lane").agg(shipments=("id", "size"), late_rate=("is_late", "mean"))
               .sort_values("shipments", ascending=False).head(12))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(lanes.index[::-1], lanes["late_rate"][::-1] * 100, color="#55A868")
    for i, (n, r) in enumerate(zip(lanes["shipments"][::-1], lanes["late_rate"][::-1] * 100)):
        ax.text(r + 0.3, i, f"n={n:,}", va="center", fontsize=8)
    ax.set(title="Late rate on the 12 busiest lanes (origin -> destination)", xlabel="% late")
    guard.fig(2, "late_rate_by_lane", fig,
              f"Late rates differ a lot between lanes: from {lanes['late_rate'].min():.0%} to "
              f"{lanes['late_rate'].max():.0%} among the busiest 12. A lane's history is a useful feature, "
              f"but it must be computed from training years only or it leaks the answer.", state_dir=STATE)


def flight_figures(fl: pd.DataFrame) -> None:
    flown = fl[(fl["cancelled"] == 0) & (fl["diverted"] == 0)].dropna(subset=["actual_elapsed_time"])
    sample = flown.sample(20_000, random_state=0)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].scatter(sample["distance"], sample["actual_elapsed_time"], s=2, alpha=0.3)
    ax[0].set(title="Flight time vs distance (20k sample)", xlabel="distance (miles)",
              ylabel="actual elapsed time (min)")
    sns.histplot(flown["arr_delay"].clip(-60, 180), bins=60, ax=ax[1])
    ax[1].set(title="Arrival delay (clipped to -60..180 min)", xlabel="minutes")
    corr = flown["distance"].corr(flown["actual_elapsed_time"])
    late15 = (flown["arr_delay"] > 15).mean()
    sched_err = (flown["actual_elapsed_time"] - flown["crs_elapsed_time"]).abs().mean()
    guard.fig(2, "flights_time_vs_distance_and_delay", fig,
              f"Flight time follows distance almost linearly (correlation {corr:.2f}); "
              f"{late15:.0%} of {len(flown):,} flights arrived more than 15 min late and "
              f"{fl['cancelled'].mean():.1%} were cancelled. The airline's own schedule is off by "
              f"{sched_err:.0f} min on average - that schedule is the baseline the air model must beat.",
              state_dir=STATE)


def main() -> None:
    proc = path("processed")
    df = pd.read_csv(proc / "shipments_raw.csv", parse_dates=[
        "pq_first_sent_to_client_date", "po_sent_to_vendor_date", "scheduled_delivery_date",
        "delivered_to_client_date", "delivery_recorded_date"], low_memory=False)

    # Step 1: profile. delay_days is the same fact as is_late in another unit, so it is left out of the
    # profiled frame; the delivery dates stay in so the guard flags them as leakage suspects.
    prof = guard.profile(df.drop(columns=["delay_days"]), target="is_late",
                         time_col="scheduled_delivery_date", state_dir=STATE)
    print("traits:", prof.get("traits"))
    print("leakage suspects:", [s.get("column") for s in prof.get("leakage_suspects", [])])

    # Step 2: required figures + our own
    guard.eda_figures(df.drop(columns=["delay_days"]), target="is_late",
                      time_col="scheduled_delivery_date", state_dir=STATE)
    shipment_figures(df)
    flight_figures(pd.read_parquet(proc / "flight_legs_raw.parquet"))
    print("figures:", sorted(p.name for p in (STATE / "figures").glob("*.png")))


if __name__ == "__main__":
    main()
