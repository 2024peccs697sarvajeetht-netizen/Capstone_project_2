"""Routing baselines - how shipments are planned today, so the optimizer has something to beat.

actual        : the mode the shipment really used (Air / Air Charter -> cheapest air route,
                Ocean -> cheapest sea route, anything else -> cheapest route)
rule_of_thumb : fly it if there are fewer than N days until the deadline, otherwise ship it
cheapest      : always the cheapest route, ignoring the deadline

None of these look at lane capacity, so we also count how often they overload a lane.
Owner: Member 2 (Network & optimization).
"""
import pandas as pd

from freight_opt.config import load_config
from freight_opt.optimize.solver import arrival, route_cost


def _pick(routes, main_mode=None, key="usd_per_kg"):
    pool = [r for r in routes if main_mode is None or r.main_mode == main_mode] or routes
    return min(pool, key=lambda r: getattr(r, key))


def plan_baseline(shipments: pd.DataFrame, candidates: dict, rule: str,
                  extra_days: dict | None = None, settings: dict | None = None) -> pd.DataFrame:
    cfg = {**load_config()["optimizer"], **(settings or {})}
    extra_days = extra_days or {}
    rows = []
    for s in shipments.to_dict("records"):
        routes = candidates.get(s["shipment_id"], [])
        if not routes:
            continue
        if rule == "actual":
            mode = {"Air": "air", "Air Charter": "air", "Ocean": "sea"}.get(s.get("shipment_mode"))
            r = _pick(routes, mode)
        elif rule == "rule_of_thumb":
            window = (s["deadline"] - s["ready_date"]).days
            r = _pick(routes, "air", "days") if window < cfg["rule_of_thumb_air_below_days"] else _pick(routes, "sea")
        elif rule == "cheapest":
            r = _pick(routes)
        else:
            raise ValueError(rule)
        extra = extra_days.get((s["shipment_id"], r.label), 0.0)
        rows.append({"shipment_id": s["shipment_id"], "route": r.label, "main_mode": r.main_mode,
                     "legs": len(r.legs), "days": round(r.days + extra, 2), "arrival": arrival(s["ready_date"], r, extra),
                     "deadline": s["deadline"], "weight_kg": s["weight_kg"], **route_cost(s, r, cfg, extra)})
    return pd.DataFrame(rows)
