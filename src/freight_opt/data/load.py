"""Read the raw downloads into tidy pandas tables.

Nothing here fixes or drops data - that is cleaning (step 4) and happens after Gate A.
We only rename columns, parse the dates we need to define the target, and join lookups.
"""
import re
import zipfile

import pandas as pd

from freight_opt.config import PROJECT_ROOT, load_config, path

DATE_COLS = [
    "pq_first_sent_to_client_date",
    "po_sent_to_vendor_date",
    "scheduled_delivery_date",
    "delivered_to_client_date",
    "delivery_recorded_date",
]

BTS_COLS = [
    "FlightDate", "DayOfWeek", "Reporting_Airline", "Origin", "Dest",
    "CRSDepTime", "CRSElapsedTime", "ActualElapsedTime", "AirTime",
    "ArrDelay", "Cancelled", "Diverted", "Distance",
]


def snake(name: str) -> str:
    """'PQ First Sent to Client Date' -> 'pq_first_sent_to_client_date', 'CRSDepTime' -> 'crs_dep_time'."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name.strip())
    name = re.sub(r"\(.*?\)", lambda m: "_" + m.group(0)[1:-1], name.lower())
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def load_shipments() -> pd.DataFrame:
    df = pd.read_csv(path("raw") / "scms_shipments.csv", dtype=str, encoding="utf-8-sig")
    df.columns = [snake(c) for c in df.columns]

    # Date columns hold real dates mixed with text such as "Date Not Captured" or
    # "N/A - From RDC". Keep the text in a *_note column so cleaning can still see why it is missing.
    # The file uses two formats: '29-Aug-14' for delivery dates and '9/11/2014' for PQ/PO dates.
    for col in DATE_COLS:
        parsed = pd.to_datetime(df[col], format="%d-%b-%y", errors="coerce")
        parsed = parsed.fillna(pd.to_datetime(df[col], format="%m/%d/%Y", errors="coerce"))
        df[col + "_note"] = df[col].where(parsed.isna())
        df[col] = parsed

    df["id"] = df["id"].astype(int)

    sites = pd.read_csv(PROJECT_ROOT / "configs" / "manufacturing_sites.csv", dtype=str)
    sites = sites.rename(columns={"city": "origin_city", "country": "origin_country",
                                  "confidence": "origin_confidence"})
    df = df.merge(sites, on="manufacturing_site", how="left")

    # target: days between the promised date and the real delivery date
    df["delay_days"] = (df["delivered_to_client_date"] - df["scheduled_delivery_date"]).dt.days
    df["is_late"] = (df["delay_days"] > 0).astype(int)
    return df


def load_flights() -> pd.DataFrame:
    frames = []
    for year, month in load_config()["sources"]["bts_months"]:
        zpath = path("raw") / f"bts_ontime_{year}_{month:02d}.zip"
        with zipfile.ZipFile(zpath) as z:
            csv_name = next(n for n in z.namelist() if n.endswith(".csv"))
            with z.open(csv_name) as f:
                frames.append(pd.read_csv(f, usecols=BTS_COLS, low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df.columns = [snake(c) for c in df.columns]
    df["flight_date"] = pd.to_datetime(df["flight_date"])
    return df


def load_ports() -> pd.DataFrame:
    df = pd.read_csv(path("raw") / "portwatch_ports.csv", encoding="utf-8-sig")
    keep = ["portid", "portname", "country", "ISO3", "lat", "lon", "vessel_count_total",
            "vessel_count_container", "LOCODE"]
    return df[keep].rename(columns={"ISO3": "iso3", "LOCODE": "locode"})


def load_airports() -> pd.DataFrame:
    df = pd.read_csv(path("raw") / "airports.csv", low_memory=False)
    df = df[df["iata_code"].notna() & df["type"].isin(["large_airport", "medium_airport", "small_airport"])]
    return df[["iata_code", "name", "iso_country", "municipality", "latitude_deg", "longitude_deg", "type"]]


def load_disruptions() -> pd.DataFrame:
    df = pd.read_csv(path("raw") / "portwatch_disruptions.csv", encoding="utf-8-sig")
    keep = ["eventid", "eventtype", "eventname", "alertlevel", "country", "fromdate", "todate",
            "lat", "long", "affectedports", "n_affectedports", "severitytext"]
    df = df[keep].rename(columns={"long": "lon"})
    for col in ("fromdate", "todate"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce").dt.tz_localize(None)
    return df
