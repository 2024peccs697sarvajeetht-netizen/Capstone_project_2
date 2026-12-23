"""Step 4 - cleaning rules for the shipment table.

Every rule is row-local or looks up another row by its ID, so nothing here learns statistics from
the data - filling gaps with medians etc. happens later inside the model pipeline, fitted on the
training split only. Each rule returns how many rows it touched, for the data quality report.
Owner: Member 1 (Data & ML).
"""
import re

import numpy as np
import pandas as pd

REF = re.compile(r"See (?:DN|ASN)-\S+ \(ID#:(\d+)\)")
CONSTANT_NOTE_COLS = ["scheduled_delivery_date_note", "delivered_to_client_date_note",
                      "delivery_recorded_date_note"]


def _resolve_refs(df: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
    """Numeric value per row; 'See DN-123 (ID#:456)' takes the value of row id 456.

    Returns (values, source) where source is measured / recovered / text / missing.
    A recovered value belongs to the whole delivery note (all lines shipped together),
    not just this line, so it is kept with its own source label.
    """
    raw = df[col].astype("string").str.strip()
    values = pd.to_numeric(raw, errors="coerce")
    by_id = pd.Series(values.values, index=df["id"])
    ref_id = raw.str.extract(REF)[0].astype("Int64")
    recovered = ref_id.map(lambda i: by_id.get(i, np.nan) if pd.notna(i) else np.nan).astype(float)

    source = pd.Series("missing", index=df.index)
    source[values.notna()] = "measured"
    source[values.isna() & recovered.notna()] = "recovered"
    source[values.isna() & recovered.isna() & raw.notna()] = "text"
    return values.fillna(recovered), source


def clean_shipments(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    log = []

    def note(rule, rows, action):
        log.append({"rule": rule, "rows": int(rows), "action": action})

    # 1. strip stray spaces in text columns
    text_cols = df.select_dtypes(include="object").columns
    changed = sum(int((df[c].notna() & (df[c] != df[c].str.strip())).sum()) for c in text_cols)
    for c in text_cols:
        df[c] = df[c].str.strip()
    note("leading/trailing spaces in text", changed, "stripped")

    # 2. weight and freight: numbers hidden behind text
    df["weight_kg"], df["weight_source"] = _resolve_refs(df, "weight_kilograms")
    df["freight_usd"], df["freight_source"] = _resolve_refs(df, "freight_cost_usd")
    for col, src in [("weight_kg", "weight_source"), ("freight_usd", "freight_source")]:
        for kind in ("recovered", "text"):
            example = "'Weight Captured Separately'" if col == "weight_kg" else "'Freight Included in Commodity Cost'"
            note(f"{col}: {kind}", (df[src] == kind).sum(),
                 "value taken from the referenced shipment row" if kind == "recovered"
                 else f"set to missing (e.g. {example}), source flag kept")
    df["freight_included_in_cost"] = (df["freight_cost_usd"] == "Freight Included in Commodity Cost").astype(int)
    df["insurance_usd"] = pd.to_numeric(df["line_item_insurance_usd"], errors="coerce")

    # 3. impossible values
    bad_w = df["weight_kg"].le(0)
    note("weight <= 0", bad_w.sum(), "set to missing")
    df.loc[bad_w, "weight_kg"] = np.nan
    for col in ("line_item_quantity", "line_item_value", "pack_price", "unit_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    neg = (df[["line_item_quantity", "line_item_value", "pack_price", "unit_price"]] < 0).any(axis=1)
    note("negative quantity / value / price", neg.sum(), "set to missing")
    df.loc[neg, ["line_item_quantity", "line_item_value", "pack_price", "unit_price"]] = np.nan
    zero_value = df["line_item_value"].eq(0)
    note("line item value = 0", zero_value.sum(), "kept (free / donated goods), flagged")
    df["zero_value"] = zero_value.astype(int)

    # 4. dates that contradict each other
    early = df["delivered_to_client_date"] < df["po_sent_to_vendor_date"]
    note("delivered before the PO was sent", early.sum(), "kept, flagged (cannot tell which date is wrong)")
    df["date_conflict"] = early.astype(int)

    # 5. missing categories
    m = df["shipment_mode"].isna()
    note("shipment_mode missing", m.sum(), "set to 'Unknown' (missing mode is information, not noise)")
    df["shipment_mode"] = df["shipment_mode"].fillna("Unknown")

    # 6. duplicates
    dup_all = df.duplicated().sum()
    dup_no_id = df.drop(columns=["id"]).duplicated().sum()
    note("exact duplicate rows", dup_all, "dropped")
    note("rows identical except for id", dup_no_id, "kept (separate order lines with the same content)")
    df = df.drop_duplicates()

    # 7. outliers: flagged, not deleted - a 100-day delay can be real
    for col in ("weight_kg", "line_item_value", "delay_days"):
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        out = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        why = " (61% of delays are exactly 0, so the IQR is tiny and any delay counts)" if col == "delay_days" else ""
        note(f"IQR outliers in {col}", out.sum(), "kept, flagged" + why)
        df[f"{col}_outlier"] = out.fillna(False).astype(int)  # missing values are not outliers

    # 8. columns with a single value carry no information
    df = df.drop(columns=CONSTANT_NOTE_COLS)
    note("constant columns", len(CONSTANT_NOTE_COLS), "dropped: " + ", ".join(CONSTANT_NOTE_COLS))
    return df, log
