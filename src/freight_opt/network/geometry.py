"""Map geometry for every lane, so routes are drawn on their real paths.

sea  : the shipping-lane line searoute computes (around coasts, through Suez / Malacca / Panama)
road : the road line from OSRM (OpenStreetMap), cached in data/raw/osrm_geometry_cache.json
air  : a great-circle arc - the path aircraft actually fly
rail : a straight line between the terminals (approximate: no free rail routing at this scale)

Coordinates are [lon, lat], as map libraries expect. Owner: Member 2 (Network & optimization).
"""
import json
import math
import time

import pandas as pd
import requests
import searoute

from freight_opt.config import path

OSRM_GEOMETRY = ("https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
                 "?overview=simplified&geometries=geojson")


def great_circle(lon1, lat1, lon2, lat2, points: int = 48) -> list[list[float]]:
    """Points along the shortest path on the globe (spherical linear interpolation)."""
    p1, l1, p2, l2 = map(math.radians, (lat1, lon1, lat2, lon2))
    d = 2 * math.asin(math.sqrt(math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2))
    if d == 0:
        return [[lon1, lat1], [lon2, lat2]]
    out = []
    for i in range(points + 1):
        f = i / points
        a, b = math.sin((1 - f) * d) / math.sin(d), math.sin(f * d) / math.sin(d)
        x = a * math.cos(p1) * math.cos(l1) + b * math.cos(p2) * math.cos(l2)
        y = a * math.cos(p1) * math.sin(l1) + b * math.cos(p2) * math.sin(l2)
        z = a * math.sin(p1) + b * math.sin(p2)
        out.append([math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))])
    return unwrap(out)


def unwrap(coords: list[list[float]]) -> list[list[float]]:
    """Keep longitudes continuous (e.g. 179 -> 181 instead of 179 -> -179) so lines do not jump across the map."""
    out = [coords[0]]
    for lon, lat in coords[1:]:
        prev = out[-1][0]
        while lon - prev > 180:
            lon -= 360
        while lon - prev < -180:
            lon += 360
        out.append([lon, lat])
    return out


def thin(coords: list, max_points: int = 120) -> list:
    """Keep at most `max_points` points (first and last always kept) to keep the payload small."""
    if len(coords) <= max_points:
        return coords
    step = (len(coords) - 1) / (max_points - 1)
    return [coords[round(i * step)] for i in range(max_points)]


class RoadGeometry:
    def __init__(self):
        self.cache_file = path("raw") / "osrm_geometry_cache.json"
        self.cache = json.loads(self.cache_file.read_text()) if self.cache_file.exists() else {}

    def line(self, lon1, lat1, lon2, lat2) -> list[list[float]]:
        key = f"{lon1:.4f},{lat1:.4f};{lon2:.4f},{lat2:.4f}"
        if key not in self.cache:
            try:
                r = requests.get(OSRM_GEOMETRY.format(lon1=lon1, lat1=lat1, lon2=lon2, lat2=lat2), timeout=30)
                r.raise_for_status()
                self.cache[key] = r.json()["routes"][0]["geometry"]["coordinates"]
                self.cache_file.write_text(json.dumps(self.cache))
                time.sleep(1.0)  # OSRM demo server usage policy
            except (requests.RequestException, KeyError, IndexError):
                return [[lon1, lat1], [lon2, lat2]]  # straight line if OSRM is unreachable
        return self.cache[key]


def build_geometry(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, list]:
    """{"FROM|TO|mode": [[lon, lat], ...]} for every lane."""
    n = nodes.set_index("hub")
    roads = RoadGeometry()
    out = {}
    for e in edges.itertuples():
        a, b = n.loc[e.from_hub], n.loc[e.to_hub]
        if e.mode == "sea":
            line = searoute.searoute([a.port_lon, a.port_lat], [b.port_lon, b.port_lat]).geometry["coordinates"]
            # start and end at the hub's city point, so sea lanes meet the other legs on the map
            line = [[a.lon, a.lat], *line, [b.lon, b.lat]]
        elif e.mode == "road":
            line = roads.line(a.lon, a.lat, b.lon, b.lat)
        elif e.mode == "air":
            line = great_circle(a.lon, a.lat, b.lon, b.lat)
        else:
            line = [[a.lon, a.lat], [b.lon, b.lat]]
        out[f"{e.from_hub}|{e.to_hub}|{e.mode}"] = [[round(x, 3), round(y, 3)] for x, y in thin(unwrap(line))]
    return out
