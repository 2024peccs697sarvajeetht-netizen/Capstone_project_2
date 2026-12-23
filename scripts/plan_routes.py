"""Run the route optimizer on a batch of real shipments and compare it with today's way of working.

The days between "goods ready" and "promised date" (the planning window) are not in the data, and
they decide how much can go by sea. So every comparison is repeated for several windows.
Then a port closure is replayed on the plan to show dynamic re-routing.

Run:  uv run python scripts/plan_routes.py
Writes reports/routing_comparison.csv, reports/plan_*.csv, reports/replan_*.csv, reports/figures/*.png
Owner: Member 2 (Network & optimization).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freight_opt.config import load_config, path  # noqa: E402
from freight_opt.network.build_graph import to_graph  # noqa: E402
from freight_opt.optimize.baselines import plan_baseline  # noqa: E402
from freight_opt.optimize.replan import replan  # noqa: E402
from freight_opt.optimize.risk import DelayRisk  # noqa: E402
from freight_opt.optimize.scenario import load_batch  # noqa: E402
from freight_opt.optimize.solver import route_cost  # noqa: E402
from freight_opt.optimize.solver import build_candidates, lane_usage, solve  # noqa: E402

PLANS = ["actual", "rule_of_thumb", "cheapest", "optimized", "optimized_ml"]


def summarise(plan: pd.DataFrame, overloaded_lanes: int) -> dict:
    return {
        "shipments": len(plan),
        "freight_usd": round(plan["freight_usd"].sum()),
        "on_time_pct": round(100 * (plan["late_days"] == 0).mean(), 1),
        "late_days_total": round(plan["late_days"].sum(), 1),
        "co2_tonnes": round(plan["co2_kg"].sum() / 1000, 1),
        "air_share_pct": round(100 * (plan["main_mode"] == "air").mean(), 1),
        "overloaded_lane_weeks": overloaded_lanes,
    }


def rescore(plan: pd.DataFrame, batch: pd.DataFrame, cands: dict, extra: dict) -> pd.DataFrame:
    """Score a plan with the ML expected delays (the plan itself may have been made without them)."""
    cfg = load_config()["optimizer"]
    by_label = {(sid, r.label): r for sid, rs in cands.items() for r in rs}
    ships = batch.set_index("shipment_id")
    plan = plan.copy()
    for i, p in plan.iterrows():
        s = ships.loc[p["shipment_id"]].to_dict() | {"shipment_id": p["shipment_id"]}
        c = route_cost(s, by_label[(p["shipment_id"], p["route"])], cfg, extra.get((p["shipment_id"], p["route"]), 0.0))
        for k, v in c.items():
            plan.at[i, k] = v
    return plan


def run_window(graph, window: int, risk: DelayRisk) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    opt = load_config()["optimizer"]
    batch = load_batch(opt["scenario_from"], opt["scenario_to"], window)
    cands = build_candidates(graph, batch)
    batch = batch[batch["shipment_id"].map(lambda s: len(cands.get(s, [])) > 0)].reset_index(drop=True)
    extra = risk.extra_days({sid: cands[sid] for sid in batch["shipment_id"]})
    plans = {name: plan_baseline(batch, cands, name, extra) for name in PLANS[:3]}
    plans["optimized"] = rescore(solve(graph, batch, cands), batch, cands, extra)   # plans on base times
    plans["optimized_ml"] = solve(graph, batch, cands, extra_days=extra)           # plans with ML delay risk
    rows = []
    for name, plan in plans.items():
        use = lane_usage(graph, batch, plan, cands)
        rows.append({"window_days": window, "plan": name,
                     **summarise(plan, int((use["utilisation"] > 1).sum()))})
    return pd.DataFrame(rows), plans, batch, cands


def busiest_sea_gateway(plan: pd.DataFrame) -> str:
    return plan["route"].str.extract(r"-sea-> (\w+)")[0].value_counts().index[0]


def closure_event(plan: pd.DataFrame, batch: pd.DataFrame, cands: dict) -> dict:
    """Close the chosen port for N days, starting when the most planned sea legs are heading into it."""
    sc = load_config()["replan_scenario"]
    hub = busiest_sea_gateway(plan) if sc["hub"] == "auto" else sc["hub"]
    ready = batch.set_index("shipment_id")["ready_date"]
    by_label = {(sid, r.label): r for sid, rs in cands.items() for r in rs}
    starts = []
    for p in plan.itertuples():
        r = by_label[(p.shipment_id, p.route)]
        for j, (_, to, mode) in enumerate(r.legs):
            if mode == "sea" and to == hub:
                starts.append(ready[p.shipment_id] + pd.Timedelta(days=r.leg_start_days[j]))
    start = pd.Series(starts).median().normalize()
    return {"type": "close_port", "hub": hub, "start": start,
            "end": start + pd.Timedelta(days=sc["closure_days"])}


def main() -> None:
    opt = load_config()["optimizer"]
    proc, figs, reports = path("processed"), path("figures"), ROOT / "reports"
    graph = to_graph(pd.read_csv(proc / "edges.csv"))
    risk = DelayRisk()

    results, chosen = [], None
    for window in opt["window_sensitivity_days"]:
        comp, plans, batch, cands = run_window(graph, window, risk)
        results.append(comp)
        if window == opt["planning_window_days"]:
            chosen = (plans, batch, cands)
    comp = pd.concat(results, ignore_index=True)
    comp.to_csv(reports / "routing_comparison.csv", index=False)
    print(comp.to_string(index=False))

    plans, batch, cands = chosen
    for name, plan in plans.items():
        plan.to_csv(reports / f"plan_{name}.csv", index=False)

    # savings vs today's plan, for every window
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for name, style in zip(PLANS, ["k--", "C1-o", "C2-s", "C0-o", "C3-D"]):
        d = comp[comp["plan"] == name]
        ax[0].plot(d["window_days"], d["freight_usd"] / 1e6, style, label=name)
        ax[1].plot(d["window_days"], d["on_time_pct"], style, label=name)
    ax[0].set(title="Freight cost", xlabel="days between goods ready and promised date", ylabel="USD million")
    ax[1].set(title="On-time deliveries", xlabel="days between goods ready and promised date", ylabel="%")
    ax[0].legend()
    fig.suptitle(f"{len(batch)} direct-drop shipments, {opt['scenario_from'][:4]} (validation year)")
    fig.tight_layout()
    fig.savefig(figs / "routing_window_sensitivity.png", dpi=120)
    plt.close(fig)

    event = closure_event(plans["optimized_ml"], batch, cands)
    print(f"\nscenario: port {event['hub']} closed {event['start']:%Y-%m-%d} to {event['end']:%Y-%m-%d} "
          f"({load_config()['replan_scenario']['closure_days']} days, modelled on Cyclone Idai at Beira)")
    rp = replan(graph, batch, plans["optimized_ml"], cands, event)
    rp.to_csv(reports / f"replan_{event['hub']}.csv", index=False)
    if rp.empty:
        print("no planned shipment was affected")
    else:
        print(f"affected: {len(rp)}  re-routed: {int(rp['rerouted'].sum())}  "
              f"late days if we wait: {rp['old_late_days'].sum():.0f}  after re-plan: {rp['new_late_days'].sum():.0f}  "
              f"cost change: ${(rp['new_cost_usd'] - rp['old_cost_usd']).sum():,.0f}")


if __name__ == "__main__":
    main()
