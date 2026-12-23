"""Step 5 - one row per shipment with features that are known at booking time.

Only row-local arithmetic happens here (dates -> day counts, ratios). Anything that learns from the
data - imputation, scaling, encoding, lane late-rates - lives in the model pipeline and is fitted on
the training split only.
Owner: Member 1 (Data & ML).
"""
import numpy as np
import pandas as pd

TARGET = "is_late"
TARGET_DAYS = "delay_days"
TIME_COL = "scheduled_delivery_date"

# recorded after the outcome, identifiers, or era markers - never model inputs
BANNED = [
    "delivered_to_client_date", "delivery_recorded_date", "delay_days", "is_late",
    "freight_cost_usd", "freight_usd", "freight_source", "freight_included_in_cost",
    "line_item_insurance_usd", "insurance_usd", "asn_dn", "pq", "po_so", "id", "project_code",
    "item_description", "pq_first_sent_to_client_date_note", "delay_days_outlier",
]

NUMERIC = ["line_item_quantity", "line_item_value", "pack_price", "unit_price", "weight_kg",
           "value_per_kg", "days_pq_to_scheduled", "days_po_to_scheduled", "unit_of_measure_per_pack"]
LOW_CARD = ["shipment_mode", "fulfill_via", "vendor_inco_term", "managed_by", "product_group",
            "sub_classification", "dosage_form", "first_line_designation", "origin_country_eff",
            "weight_source", "sched_quarter"]
HIGH_CARD = ["country", "lane", "vendor", "manufacturing_site", "molecule_test_type", "brand"]
# the *_outlier flags are for the data quality report only: their IQR limits are computed on all rows
FLAGS = ["zero_value", "date_conflict", "sched_month", "sched_weekday"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 'From RDC' shipments leave a regional warehouse, so the factory country is not the origin
    df["origin_country_eff"] = np.where(df["fulfill_via"] == "From RDC", "RDC",
                                        df["origin_country"].fillna("Unknown"))
    df["lane"] = df["origin_country_eff"] + " -> " + df["country"]

    sched = df[TIME_COL]
    df["sched_month"] = sched.dt.month
    df["sched_quarter"] = "Q" + sched.dt.quarter.astype(str)
    df["sched_weekday"] = sched.dt.weekday

    # how much time the plan allowed: a tight schedule is more likely to slip
    df["days_pq_to_scheduled"] = (sched - df["pq_first_sent_to_client_date"]).dt.days
    df["days_po_to_scheduled"] = (sched - df["po_sent_to_vendor_date"]).dt.days

    df["value_per_kg"] = df["line_item_value"] / df["weight_kg"]
    df["unit_of_measure_per_pack"] = pd.to_numeric(df["unit_of_measure_per_pack"], errors="coerce")
    return df


def feature_columns() -> list[str]:
    cols = NUMERIC + LOW_CARD + HIGH_CARD + FLAGS
    assert not set(cols) & set(BANNED), "a banned column slipped into the features"
    return cols
