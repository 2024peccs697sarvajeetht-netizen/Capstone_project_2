"""Rebuild everything from scratch, in pipeline order: data -> EDA -> network -> features -> models -> routes.

Run:  uv run python scripts/run_all.py            (everything)
      uv run python scripts/run_all.py --retrain  (only retrain the models and re-plan routes)

The final test (scripts/final_test.py) is deliberately NOT part of this: it runs once, by hand.
Owner: Member 3 (Product & MLOps).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = ["download_data.py", "build_tables.py", "run_eda.py", "build_network.py", "prepare_data.py",
        "train_delay_model.py", "train_air_model.py", "error_analysis.py", "plan_routes.py"]
RETRAIN = ["train_delay_model.py", "train_air_model.py", "error_analysis.py", "plan_routes.py"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="skip data download/cleaning; retrain and re-plan")
    steps = RETRAIN if ap.parse_args().retrain else FULL
    for script in steps:
        t = time.time()
        print(f"\n=== {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], check=True)
        print(f"=== {script} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
