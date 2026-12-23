"""Optimizer rules that must never break. Uses a tiny hand-made network so it runs without data.
Owner: Member 3 (Product & MLOps).

Network:  A --air--> C   (fast, expensive)
          A --sea--> B --road--> C   (slow, cheap)
"""
import pandas as pd
import pytest

from freight_opt.network.build_graph import to_graph
from freight_opt.optimize.candidate_paths import candidate_routes
from freight_opt.optimize.replan import replan
from freight_opt.optimize.solver import build_candidates, lane_usage, solve


def lane(frm, to, mode, days, usd, cap_kg=1e9):
    return {"from_hub": frm, "to_hub": to, "mode": mode, "distance_km": 1000, "base_days": days,
            "usd_per_kg": usd, "co2_kg_per_kg": 0.01, "capacity_kg_week": cap_kg,
            "cross_border": True, "distance_source": "test"}


@pytest.fixture
def graph():
    return to_graph(pd.DataFrame([
        lane("A", "C", "air", 3, 10.0, cap_kg=1000),
        lane("A", "B", "sea", 20, 1.0),
        lane("B", "C", "road", 2, 0.5),
    ]))


def shipments(n, window_days, weight=600):
    deadline = pd.Timestamp("2013-03-01")
    return pd.DataFrame({
        "shipment_id": range(1, n + 1), "origin_hub": "A", "dest_hub": "C",
        "weight_kg": weight, "deadline": deadline,
        "ready_date": deadline - pd.Timedelta(days=window_days), "shipment_mode": "Air",
    })


def test_candidate_routes_reach_destination(graph):
    routes = candidate_routes(graph, "A", "C")
    labels = {r.label for r in routes}
    assert labels == {"A -air-> C", "A -sea-> B -road-> C"}
    assert all(r.legs[-1][1] == "C" for r in routes)


def test_every_shipment_gets_exactly_one_route(graph):
    s = shipments(3, window_days=40)
    plan = solve(graph, s)
    assert sorted(plan["shipment_id"]) == [1, 2, 3]


def test_cheap_route_chosen_when_there_is_time(graph):
    plan = solve(graph, shipments(1, window_days=40))
    assert plan.loc[0, "main_mode"] == "sea"
    assert plan.loc[0, "late_days"] == 0


def test_air_chosen_when_lateness_costs_more_than_air(graph, monkeypatch):
    from freight_opt import config
    cfg = config.load_config()
    monkeypatch.setitem(cfg["optimizer"], "late_penalty_usd_per_kg_day", 100.0)
    plan = solve(graph, shipments(1, window_days=10))
    assert plan.loc[0, "main_mode"] == "air"


def test_lane_capacity_is_never_exceeded(graph, monkeypatch):
    from freight_opt import config
    cfg = config.load_config()
    monkeypatch.setitem(cfg["optimizer"], "late_penalty_usd_per_kg_day", 100.0)
    s = shipments(3, window_days=10)          # all three want air, but air holds 1,000 kg a week
    cands = build_candidates(graph, s)
    plan = solve(graph, s, cands)
    use = lane_usage(graph, s, plan, cands)
    assert (use["utilisation"] <= 1 + 1e-9).all()
    assert (plan["main_mode"] == "air").sum() == 1


def test_port_closure_reroutes_affected_shipment(graph, monkeypatch):
    from freight_opt import config
    cfg = config.load_config()
    monkeypatch.setitem(cfg["optimizer"], "late_penalty_usd_per_kg_day", 100.0)
    s = shipments(1, window_days=40)
    cands = build_candidates(graph, s)
    plan = solve(graph, s, cands)
    assert plan.loc[0, "main_mode"] == "sea"
    ready = s.loc[0, "ready_date"]
    event = {"type": "close_port", "hub": "B", "start": ready - pd.Timedelta(days=1),
             "end": ready + pd.Timedelta(days=60)}
    out = replan(graph, s, plan, cands, event)
    assert len(out) == 1
    assert out.loc[0, "new_route"] == "A -air-> C"
    assert out.loc[0, "new_late_days"] <= out.loc[0, "old_late_days"]
