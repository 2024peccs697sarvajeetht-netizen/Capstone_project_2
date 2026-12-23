"""Load configs/config.yaml once and give every module the same paths and settings."""
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "configs" / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for a key under `paths:` in the config, created if missing."""
    p = PROJECT_ROOT / load_config()["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
