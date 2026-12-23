"""Dynamic re-routing: when a disruption hits, re-plan the shipments it affects.

A disruption is one of
    {"type": "close_port", "hub": "DAR", "start": date, "end": date}        sea lanes into/out of DAR closed
    {"type": "slow", "hub": "DAR", "mode": "sea", "factor": 1.5, "start": date, "end": date}

For each planned shipment we find where it is when the disruption starts. If it has not yet used an
affected lane, it is re-planned from where it is now, on the network with the disruption applied.
We compare that against "carry on with the old plan and wait it out".
Owner: Member 2 (Network & optimization).
"""
import copy

import pandas as pd

from freight_opt.config import load_config
from freight_opt.optimize.candidate_paths import candidate_routes
from freight_opt.optimize.solver import route_cost


def affected(edge_from: str, edge_to: str, mode: str, event: dict) -> bool:
    if event["hub"] not in (edge_from, edge_to):
        return False
    if event["type"] == "close_port":
        return mode == "sea"
    return mode == event.get("mode", mode)


def disrupted_graph(graph, event: dict):
    """Copy of the network with the disruption applied (closed lanes removed, slow lanes slower)."""
    g = copy.deepcopy(graph)
    for u, v, mode in list(g.edges(keys=True)):
        if affected(u, v, mode, event):
            if event["type"] == "close_port":
                g.remove_edge(u, v, key=mode)
            else:
                g.edges[u, v, mode]["base_days"] *= event["factor"]
    return g


def position_at(route, ready: pd.Timestamp, when: pd.Timestamp):
    """(hub, index of the next leg not yet started, time it can leave that hub) at time `when`.

    A shipment already on its last leg cannot be re-routed, so it reports the final hub.
    """
    for i, start in enumerate(route.leg_start_days):
        leg_start = ready + pd.Timedelta(days=start)
        if leg_start >= when:
            return route.legs[i][0], i, leg_start
    return route.legs[-1][1], len(route.legs), ready + pd.Timedelta(days=route.days)


def replan(graph, shipments: pd.DataFrame, plan: pd.DataFrame, candidates: dict, event: dict,
           settings: dict | None = None) -> pd.DataFrame:
    cfg = {**load_config()["optimizer"], **(settings or {})}
    start, end = pd.Timestamp(event["start"]), pd.Timestamp(event["end"])
    g_new = disrupted_graph(graph, event)
    by_label = {(sid, r.label): r for sid, rs in candidates.items() for r in rs}
    ships = shipments.set_index("shipment_id")

    rows = []
    for p in plan.itertuples():
        s = ships.loc[p.shipment_id].to_dict() | {"shipment_id": p.shipment_id}
        r = by_label[(p.shipment_id, p.route)]
        if s["ready_date"] > end or s["ready_date"] + pd.Timedelta(days=r.days) < start:
            continue
        hub, next_leg, free_at = position_at(r, s["ready_date"], start)
        remaining = r.legs[next_leg:]
        if not any(affected(u, v, m, event) for u, v, m in remaining):
            continue

        # keep the old plan: wait until the lane re-opens (closure) or suffer the slow-down
        if event["type"] == "close_port":
            wait = max(0.0, (end - free_at).total_seconds() / 86400)
        else:
            wait = sum(graph.edges[u, v, m]["base_days"] * (event["factor"] - 1)
                       for u, v, m in remaining if affected(u, v, m, event))
        keep = route_cost(s, r, cfg, extra_days=wait)

        # re-plan from where the shipment is now
        best = None
        if hub == s["dest_hub"]:
            continue
        # freight already paid for the legs behind us is the same in both options
        paid = sum(graph.edges[u, v, m]["usd_per_kg"] for u, v, m in r.legs[:next_leg]) * s["weight_kg"]
        for alt in candidate_routes(g_new, hub, s["dest_hub"]):
            sent = route_cost(s | {"ready_date": free_at}, alt, cfg)
            sent["freight_usd"] += paid
            sent["objective"] += paid
            if best is None or sent["objective"] < best[1]["objective"]:
                best = (alt, sent)
        if best is None:
            continue
        alt, new = best
        rows.append({
            "shipment_id": p.shipment_id, "at_hub": hub, "old_route": p.route, "new_route": alt.label,
            "old_late_days": round(keep["late_days"], 1), "new_late_days": round(new["late_days"], 1),
            "old_cost_usd": round(keep["objective"], 0), "new_cost_usd": round(new["objective"], 0),
            "days_saved": round(keep["late_days"] - new["late_days"], 1),
            "rerouted": alt.label != " ".join([hub] + [f"-{m}-> {v}" for _, v, m in remaining]),
        })
    return pd.DataFrame(rows)
