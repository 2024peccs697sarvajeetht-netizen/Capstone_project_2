"""Build the multimodal network: nodes (hubs) and edges (one per hub pair and mode).

Edge times here are the *base* plan times from config. The ML models later replace or adjust
them (air legs from the flight model, delay risk from the shipment model).
Owner: Member 2 (Network & optimization).
"""
import networkx as nx
import pandas as pd

from freight_opt.config import load_config, path
from freight_opt.network.distances import RoadRouter, great_circle_km, sea_km

KNOT_KMH = 1.852


def build_nodes() -> pd.DataFrame:
    cfg = load_config()
    airports = pd.read_csv(path("processed") / "airports.csv").set_index("iata_code")
    ports = pd.read_csv(path("processed") / "ports.csv").set_index("portname")

    rows = []
    for h in cfg["hubs"]:
        ap = airports.loc[h["airport"]]
        row = {"hub": h["id"], "city": h["city"], "country": h["country"], "role": h["role"],
               "lat": ap["latitude_deg"], "lon": ap["longitude_deg"], "airport": h["airport"],
               "port": h["port"], "port_lat": None, "port_lon": None, "port_vessels": None,
               "gateway_ports": ",".join(h["gateway_ports"]), "rail": h["rail"]}
        if h["port"]:
            p = ports.loc[h["port"]]
            if isinstance(p, pd.DataFrame):  # same port name in two countries
                p = p.iloc[0]
            row.update(port_lat=p["lat"], port_lon=p["lon"], port_vessels=p["vessel_count_total"])
        rows.append(row)
    return pd.DataFrame(rows)


def _edge(frm, to, mode, km, days, cfg_mode, frm_country, to_country, source):
    return {
        "from_hub": frm, "to_hub": to, "mode": mode, "distance_km": round(km, 1),
        "base_days": round(days, 2),
        "usd_per_kg": round(cfg_mode["usd_per_kg"] + cfg_mode["usd_per_kg_km"] * km, 3),
        "co2_kg_per_kg": round(cfg_mode["co2_g_per_tonne_km"] * km / 1e6, 5),
        "capacity_kg_week": cfg_mode["capacity_tonnes_week"] * 1000,
        "cross_border": frm_country != to_country, "distance_source": source,
    }


def build_edges(nodes: pd.DataFrame) -> pd.DataFrame:
    modes = load_config()["modes"]
    n = nodes.set_index("hub")
    origins = n[n["role"] == "origin"]
    receivers = n[n["role"].isin(["destination", "gateway"])]
    edges = []

    # AIR: every origin airport to every receiving airport
    a = modes["air"]
    for o, ro in origins.iterrows():
        for d, rd in receivers.iterrows():
            km = great_circle_km(ro.lat, ro.lon, rd.lat, rd.lon) * a["circuity"]
            days = km / a["speed_kmh"] / 24 + a["handling_days"] + a["headway_days"] / 2
            edges.append(_edge(o, d, "air", km, days, a, ro.country, rd.country, "great_circle"))

    # SEA: every origin port to every receiving port
    s = modes["sea"]
    for o, ro in origins[origins["port"].notna()].iterrows():
        for d, rd in receivers[receivers["port"].notna()].iterrows():
            km = sea_km(ro.port_lat, ro.port_lon, rd.port_lat, rd.port_lon)
            days = km / (s["speed_knots"] * KNOT_KMH) / 24 + s["handling_days"] + s["headway_days"] / 2
            edges.append(_edge(o, d, "sea", km, days, s, ro.country, rd.country, "searoute"))

    # ROAD and RAIL: inland hub <-> its gateway port, both directions
    router = RoadRouter()
    r, rl = modes["road"], modes["rail"]
    for hub, row in n.iterrows():
        for gw in filter(None, row["gateway_ports"].split(",")):
            g = n.loc[gw]
            for frm, to, rf, rt in [(hub, gw, row, g), (gw, hub, g, row)]:
                km, car_h, src = router.km_and_hours(rf.lat, rf.lon, rt.lat, rt.lon)
                days = car_h / r["speed_factor"] / 24 + r["handling_days"]
                if rf.country != rt.country:
                    days += r["border_days"]
                edges.append(_edge(frm, to, "road", km, days, r, rf.country, rt.country, src))
                if row["rail"] and g["rail"] and rf.country == rt.country:
                    km_rail = great_circle_km(rf.lat, rf.lon, rt.lat, rt.lon) * rl["circuity"]
                    days_rail = km_rail / rl["speed_kmh"] / 24 + rl["handling_days"] + rl["headway_days"] / 2
                    edges.append(_edge(frm, to, "rail", km_rail, days_rail, rl, rf.country, rt.country,
                                       "great_circle"))
    return pd.DataFrame(edges)


def to_graph(edges: pd.DataFrame) -> nx.MultiDiGraph:
    """One graph edge per (from, to, mode); the mode is the edge key so parallel modes coexist."""
    g = nx.MultiDiGraph()
    for e in edges.to_dict("records"):
        g.add_edge(e["from_hub"], e["to_hub"], key=e["mode"], **e)
    return g
