"""Step 0b - turn data/raw/* into flat tables in data/processed/.

Run:  uv run python scripts/build_tables.py
Owner: Member 1 (Data & ML).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freight_opt.config import path  # noqa: E402
from freight_opt.data import load  # noqa: E402


def main() -> None:
    out = path("processed")

    ships = load.load_shipments()
    ships.to_csv(out / "shipments_raw.csv", index=False)
    unmapped = ships["origin_country"].isna().sum()
    print(f"shipments_raw.csv   {len(ships):>9,} rows  ({unmapped} rows with an unmapped factory)")

    flights = load.load_flights()
    # 1.7M rows: parquet is ~10x smaller than CSV and keeps the dtypes
    flights.to_parquet(out / "flight_legs_raw.parquet", index=False)
    print(f"flight_legs_raw     {len(flights):>9,} rows")

    for name, frame in [("ports", load.load_ports()), ("airports", load.load_airports()),
                        ("disruptions", load.load_disruptions())]:
        frame.to_csv(out / f"{name}.csv", index=False)
        print(f"{name + '.csv':<19} {len(frame):>9,} rows")


if __name__ == "__main__":
    main()
