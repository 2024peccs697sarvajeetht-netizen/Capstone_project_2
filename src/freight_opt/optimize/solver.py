"""Choose one route per shipment: cheapest overall while respecting deadlines and lane capacity.

Mixed-integer program (PuLP + the free HiGHS solver):

    x[s, r] = 1 if shipment s uses route r
    minimise   sum  x[s,r] * ( weight_s * cost_r  +  late_penalty * weight_s * late_days[s,r]
                              + co2_price * weight_s * co2_r )
    such that  every shipment gets exactly one route
               the kg put on each lane in each week <= that lane's weekly capacity
               (hard deadline mode) routes that arrive late are not allowed when an on-time one exists

Owner: Member 2 (Network & optimization).
"""
import math

import pandas as pd
import pulp

from freight_opt.config import load_config
from freight_opt.optimize.candidate_paths import Route, candidate_routes


def lane_week(ready: pd.Timestamp, route: Route, leg_index: int, t0: pd.Timestamp) -> int:
    start = ready + pd.Timedelta(days=route.leg_start_days[leg_index])
    return math.floor((start - t0).days / 7)


def arrival(ready: pd.Timestamp, route: Route, extra_days: float = 0.0) -> pd.Timestamp:
    return ready + pd.Timedelta(days=route.days + extra_days)


def route_cost(ship: dict, route: Route, cfg: dict, extra_days: float = 0.0) -> dict:
    """Money, lateness and CO2 of sending one shipment on one route."""
    late = max(0.0, (arrival(ship["ready_date"], route, extra_days) - ship["deadline"]).total_seconds() / 86400)
    freight = ship["weight_kg"] * route.usd_per_kg
    penalty = cfg["late_penalty_usd_per_kg_day"] * ship["weight_kg"] * late
    co2_kg = ship["weight_kg"] * route.co2_kg_per_kg
    carbon = cfg["co2_price_usd_per_tonne"] * co2_kg / 1000
    return {"freight_usd": freight, "late_days": late, "penalty_usd": penalty,
            "co2_kg": co2_kg, "objective": freight + penalty + carbon}


def build_candidates(graph, shipments: pd.DataFrame) -> dict:
    cache, cands = {}, {}
    for s in shipments.to_dict("records"):
        key = (s["origin_hub"], s["dest_hub"])
        if key not in cache:
            cache[key] = candidate_routes(graph, *key)
        cands[s["shipment_id"]] = cache[key]
    return cands


def solve(graph, shipments: pd.DataFrame, candidates: dict | None = None,
          capacity: dict | None = None, extra_days: dict | None = None,
          settings: dict | None = None) -> pd.DataFrame:
    """Return one row per shipment with the chosen route and its cost, lateness and CO2.

    capacity   : optional {(from, to, mode, week): kg already used} - used when re-planning
    extra_days : optional {(shipment_id, route_label): days} added to a route's time (risk margin
                 from the ML model, or a disruption)
    settings   : optional overrides of config.yaml's optimizer section (e.g. from the web app's sliders)
    """
    cfg = {**load_config()["optimizer"], **(settings or {})}
    candidates = candidates or build_candidates(graph, shipments)
    extra_days = extra_days or {}
    used = capacity or {}
    t0 = shipments["ready_date"].min().normalize()

    prob = pulp.LpProblem("route_choice", pulp.LpMinimize)
    x, terms, lane_load = {}, [], {}
    ships = {s["shipment_id"]: s for s in shipments.to_dict("records")}

    for sid, s in ships.items():
        routes = candidates.get(sid, [])
        if not routes:
            continue
        costs = {r.label: route_cost(s, r, cfg, extra_days.get((sid, r.label), 0.0)) for r in routes}
        allowed = routes
        if cfg["deadline"] == "hard":
            on_time = [r for r in routes if costs[r.label]["late_days"] == 0]
            # if nothing can make it, allow the least-late route so the plan stays feasible
            allowed = on_time or [min(routes, key=lambda r: costs[r.label]["late_days"])]
        for i, r in enumerate(allowed):
            var = pulp.LpVariable(f"x_{sid}_{i}", cat="Binary")
            x[sid, r.label] = (var, r, costs[r.label])
            terms.append(costs[r.label]["objective"] * var)
            for j, (u, v, mode) in enumerate(r.legs):
                lane = (u, v, mode, lane_week(s["ready_date"], r, j, t0))
                lane_load.setdefault(lane, []).append(s["weight_kg"] * var)
        prob += pulp.lpSum(var for (k, _), (var, _, _) in x.items() if k == sid) == 1, f"one_route_{sid}"

    prob += pulp.lpSum(terms)
    for (u, v, mode, week), loads in lane_load.items():
        cap = graph.edges[u, v, mode]["capacity_kg_week"] - used.get((u, v, mode, week), 0.0)
        prob += pulp.lpSum(loads) <= max(cap, 0.0), f"cap_{u}_{v}_{mode}_{week}"

    status = prob.solve(pulp.HiGHS(msg=False, timeLimit=cfg["time_limit_s"]))
    # HiGHS is free (MIT) and runs natively on Apple Silicon, unlike the CBC binary bundled with PuLP
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"solver status: {pulp.LpStatus[status]}")

    rows = []
    for (sid, label), (var, r, c) in x.items():
        if var.value() is not None and var.value() > 0.5:
            s = ships[sid]
            rows.append({"shipment_id": sid, "route": label, "main_mode": r.main_mode,
                         "legs": len(r.legs), "days": round(r.days + extra_days.get((sid, label), 0.0), 2),
                         "arrival": arrival(s["ready_date"], r, extra_days.get((sid, label), 0.0)),
                         "deadline": s["deadline"], "weight_kg": s["weight_kg"], **c})
    return pd.DataFrame(rows)


def lane_usage(graph, shipments: pd.DataFrame, plan: pd.DataFrame, candidates: dict) -> pd.DataFrame:
    """kg per lane per week for a plan - used to check (and report) capacity use."""
    t0 = shipments["ready_date"].min().normalize()
    ready = shipments.set_index("shipment_id")["ready_date"]
    by_label = {(sid, r.label): r for sid, rs in candidates.items() for r in rs}
    rows = []
    for p in plan.itertuples():
        r = by_label[(p.shipment_id, p.route)]
        for j, (u, v, mode) in enumerate(r.legs):
            rows.append({"from_hub": u, "to_hub": v, "mode": mode,
                         "week": lane_week(ready[p.shipment_id], r, j, t0), "kg": p.weight_kg})
    if not rows:
        return pd.DataFrame(columns=["from_hub", "to_hub", "mode", "week", "kg", "capacity_kg", "utilisation"])
    use = pd.DataFrame(rows).groupby(["from_hub", "to_hub", "mode", "week"], as_index=False)["kg"].sum()
    use["capacity_kg"] = [graph.edges[u, v, m]["capacity_kg_week"] for u, v, m in
                          zip(use["from_hub"], use["to_hub"], use["mode"])]
    use["utilisation"] = use["kg"] / use["capacity_kg"]
    return use
