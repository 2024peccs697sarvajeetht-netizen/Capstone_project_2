"""Distances between hubs for each mode.

sea  : searoute (real shipping lanes around land, through Suez / Malacca)
air  : great-circle distance
road : OSRM on OpenStreetMap; falls back to great-circle x circuity if OSRM is unreachable
rail : great-circle x circuity (no free rail network routing at this scale)

OSRM answers are cached in data/raw/osrm_cache.json so the public server is asked only once.
Owner: Member 2 (Network & optimization).
"""
import json
import math
import time

import requests
import searoute

from freight_opt.config import load_config, path

EARTH_RADIUS_KM = 6371.0


def great_circle_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def sea_km(lat1, lon1, lat2, lon2) -> float:
    # searoute takes [lon, lat]
    route = searoute.searoute([lon1, lat1], [lon2, lat2], units="km")
    return float(route.properties["length"])


class RoadRouter:
    def __init__(self):
        self.url = load_config()["sources"]["osrm"]
        self.cache_file = path("raw") / "osrm_cache.json"
        self.cache = json.loads(self.cache_file.read_text()) if self.cache_file.exists() else {}

    def km_and_hours(self, lat1, lon1, lat2, lon2) -> tuple[float, float, str]:
        """Return (km, car hours, source). Source is 'osrm' or 'estimate'."""
        key = f"{lat1:.4f},{lon1:.4f};{lat2:.4f},{lon2:.4f}"
        if key in self.cache:
            km, hours = self.cache[key]
            return km, hours, "osrm"
        try:
            r = requests.get(self.url.format(lat1=lat1, lon1=lon1, lat2=lat2, lon2=lon2), timeout=30)
            r.raise_for_status()
            route = r.json()["routes"][0]
            km, hours = route["distance"] / 1000, route["duration"] / 3600
            self.cache[key] = [km, hours]
            self.cache_file.write_text(json.dumps(self.cache))
            time.sleep(1.0)  # OSRM demo server usage policy: at most 1 request per second
            return km, hours, "osrm"
        except (requests.RequestException, KeyError, IndexError):
            road = load_config()["modes"]["road"]
            km = great_circle_km(lat1, lon1, lat2, lon2) * road["circuity"]
            return km, km / 60.0, "estimate"  # 60 km/h car average when OSRM is unavailable
