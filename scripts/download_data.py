"""Step 0 - download every free data source into data/raw/.

Run:  uv run python scripts/download_data.py

Files that already exist are skipped, so it is safe to run again.
Owner: Member 1 (Data & ML).
"""
import shutil
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freight_opt.config import load_config, path  # noqa: E402


def download(url: str, out: Path, retries: int = 5) -> None:
    if out.exists() and out.stat().st_size > 0:
        print(f"  skip  {out.name} (already downloaded)")
        return
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                # PortWatch and the Internet Archive both rate-limit; wait and try again
                if r.status_code in (429, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                tmp = out.with_suffix(out.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                tmp.rename(out)
            print(f"  done  {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
            return
        except (requests.RequestException, OSError) as e:
            wait = 15 * attempt
            print(f"  retry {out.name}: {e} - waiting {wait}s ({attempt}/{retries})")
            time.sleep(wait)
    raise RuntimeError(f"could not download {url}")


def fetch_shipments() -> None:
    """The unmodified USAID file is kept in data_sources/ (CC BY-ND allows that); download only if it is missing."""
    out = path("raw") / "scms_shipments.csv"
    local = ROOT / "data_sources" / "usaid_scms_shipments.csv"
    if local.exists():
        shutil.copy(local, out)
        print(f"  copy  {out.name} from data_sources/ (unmodified original)")
    else:
        download(load_config()["sources"]["scms_shipments"], out)


def main() -> None:
    cfg = load_config()["sources"]
    raw = path("raw")

    print("USAID shipments")
    fetch_shipments()

    print("BTS flights")
    for year, month in cfg["bts_months"]:
        download(cfg["bts_ontime"].format(year=year, month=month), raw / f"bts_ontime_{year}_{month:02d}.zip")

    print("IMF PortWatch")
    download(cfg["portwatch_ports"], raw / "portwatch_ports.csv")
    download(cfg["portwatch_disruptions"], raw / "portwatch_disruptions.csv")

    print("OurAirports")
    download(cfg["airports"], raw / "airports.csv")


if __name__ == "__main__":
    main()
