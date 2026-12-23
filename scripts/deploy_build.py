"""Build step for the hosted API (Render): rebuild the data from free sources, no training.

The repository holds no licensed rows, so the server downloads the USAID file itself, rebuilds the shipment
tables and the chronological split, and copies in the network files (built from free, open data). The trained
late-risk model is committed (it holds model parameters, not data rows), so the small free server does not retrain.

Run (Render does this):  uv run python scripts/deploy_build.py
Owner: Member 3 (Product & MLOps).
"""
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from download_data import download  # noqa: E402
import prepare_data  # noqa: E402
from freight_opt.config import load_config, path  # noqa: E402
from freight_opt.data.load import load_shipments  # noqa: E402


def main() -> None:
    raw, processed = path("raw"), path("processed")
    download(load_config()["sources"]["scms_shipments"], raw / "scms_shipments.csv")
    ships = load_shipments()
    ships.to_csv(processed / "shipments_raw.csv", index=False)
    print(f"shipments_raw.csv  {len(ships):,} rows")

    for f in (ROOT / "deploy" / "network").iterdir():
        shutil.copy(f, processed / f.name)
    print("network files copied:", sorted(p.name for p in (ROOT / "deploy" / "network").iterdir()))

    prepare_data.main()   # cleaning, features, chronological split - same code as on the laptop

    with open(path("models") / "delay_model.pkl", "rb") as fh:
        pickle.load(fh)
    print("committed late-risk model loads: ok")


if __name__ == "__main__":
    main()
