"""Scenario helpers shared by the scripts, the API and the dashboards.
Owner: Member 2 (Network & optimization).
"""
import pandas as pd

from freight_opt.config import load_config, path


def load_batch(date_from: str, date_to: str, window_days: int) -> pd.DataFrame:
    """Direct-drop shipments from a network origin to a network destination in the date range.

    'From RDC' shipments left from a regional warehouse, not the factory, so their factory location
    is not where the goods started - they are left out of routing.
    """
    cfg = load_config()
    df = pd.read_csv(path("processed") / "shipments_raw.csv", low_memory=False,
                     parse_dates=["scheduled_delivery_date"])
    df["weight_kg"] = pd.to_numeric(df["weight_kilograms"], errors="coerce")
    df["dest_hub"] = df["country"].map(cfg["destination_hubs"])
    mask = ((df["fulfill_via"] == "Direct Drop") & df["origin_hub"].notna() & df["dest_hub"].notna()
            & (df["weight_kg"] > 0) & df["scheduled_delivery_date"].between(date_from, date_to))
    b = df.loc[mask, ["id", "origin_hub", "dest_hub", "country", "shipment_mode", "weight_kg",
                      "scheduled_delivery_date"]].copy()
    b = b.rename(columns={"id": "shipment_id", "scheduled_delivery_date": "deadline"})
    b["ready_date"] = b["deadline"] - pd.Timedelta(days=window_days)
    return b.reset_index(drop=True)
