"""Dashboard for the live demo.

Run:  uv run streamlit run app/streamlit_app.py
Tabs: 1) late risk of a shipment by mode, 2) plan a batch of real shipments, 3) close a port and re-plan.
Owner: Member 3 (Product & MLOps).
"""
import sys
from datetime import date
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "."):
    sys.path.insert(0, str(ROOT / p))
import json  # noqa: E402
import subprocess  # noqa: E402

import api.main as api  # noqa: E402
from api.main import Shipment, predict_delay, to_feature_row  # noqa: E402
from freight_opt.models import explain  # noqa: E402
from freight_opt.config import load_config, path  # noqa: E402
from freight_opt.network.build_graph import to_graph  # noqa: E402
from freight_opt.optimize.baselines import plan_baseline  # noqa: E402
from freight_opt.optimize.replan import replan  # noqa: E402
from freight_opt.optimize.risk import DelayRisk  # noqa: E402
from freight_opt.optimize.solver import build_candidates, solve  # noqa: E402
from plan_routes import load_batch  # noqa: E402

st.set_page_config(page_title="Route Optimization Platform", layout="wide")
MODE_COLOUR = {"air": "#d62728", "sea": "#1f77b4", "road": "#2ca02c", "rail": "#9467bd"}


@st.cache_resource
def network():
    nodes = pd.read_csv(path("processed") / "nodes.csv")
    return nodes, to_graph(pd.read_csv(path("processed") / "edges.csv"))


@st.cache_resource
def risk_model():
    return DelayRisk()


def route_map(plan: pd.DataFrame, nodes: pd.DataFrame) -> folium.Map:
    xy = nodes.set_index("hub")[["lat", "lon"]]
    m = folium.Map(location=[10, 50], zoom_start=2, tiles="OpenStreetMap")
    legs = {}
    for route in plan["route"]:
        parts = route.split(" ")
        for i in range(1, len(parts), 2):
            frm, mode, to = parts[i - 1], parts[i].strip("->").strip("-"), parts[i + 1]
            legs[(frm, to, mode)] = legs.get((frm, to, mode), 0) + 1
    for (frm, to, mode), n in legs.items():
        folium.PolyLine([xy.loc[frm].tolist(), xy.loc[to].tolist()], color=MODE_COLOUR[mode],
                        weight=1 + min(n, 20) / 3, opacity=0.7, dash_array="6" if mode == "sea" else None,
                        tooltip=f"{frm} → {to} by {mode}: {n} shipments").add_to(m)
    for h in nodes.itertuples():
        folium.CircleMarker([h.lat, h.lon], radius=4, color="#333", fill=True,
                            tooltip=f"{h.hub} — {h.city}, {h.country}").add_to(m)
    return m


def kpis(plan: pd.DataFrame) -> dict:
    return {"Freight cost": plan["freight_usd"].sum(), "On time": 100 * (plan["late_days"] == 0).mean(),
            "CO2 (t)": plan["co2_kg"].sum() / 1000, "By air": 100 * (plan["main_mode"] == "air").mean()}


st.title("Intelligent Route Optimization Platform")
st.caption("Multimodal freight (road · rail · air · sea) from India, China and the USA. "
           "Data: USAID shipments (CC BY-ND 4.0), IMF PortWatch, BTS, OpenStreetMap.")
nodes, graph = network()
cfg = load_config()
tab1, tab2, tab3, tab4 = st.tabs(["1 · Late risk by mode", "2 · Plan routes", "3 · Disruption re-plan",
                                  "4 · Model & retraining"])

with tab1:
    st.subheader("How likely is this shipment to be late, by each mode?")
    c1, c2, c3 = st.columns(3)
    country = c1.selectbox("Destination country", sorted(cfg["destination_hubs"]))
    origin = c1.selectbox("Origin country", ["India", "China", "United States", "Germany", "South Africa"])
    weight = c2.number_input("Weight (kg)", 1.0, 100_000.0, 1200.0)
    value = c2.number_input("Order value (USD)", 0.0, 5_000_000.0, 45_000.0)
    when = c3.date_input("Promised delivery date", date(2013, 6, 15))
    lead = c3.number_input("Days between quote and promised date", 0, 720, 120)
    shipment = Shipment(country=country, origin_country=origin, weight_kg=weight, line_item_value=value,
                        scheduled_delivery_date=when, days_pq_to_scheduled=lead)
    ans = predict_delay(shipment)
    chances = pd.Series(ans["late_chance_by_mode"]).mul(100).round(1)
    st.bar_chart(chances, y_label="% chance of arriving late", horizontal=True)

    mode = st.selectbox("Why? Explain the risk for mode", list(chances.index))
    row = to_feature_row(shipment)
    row["shipment_mode"] = mode
    why = explain.contributions(row)
    st.dataframe(why.assign(contribution=why["contribution"].round(3)), width="stretch", hide_index=True)
    st.caption("Contribution in log-odds versus an average training shipment (exact SHAP values for this "
               "linear model). Positive = pushes towards 'late'.")
    st.caption("Logistic regression trained on 2006–2012 shipments; validated on 2013 (PR-AUC 0.34 vs 0.18 for "
               "'never late'). It ranks risk well but is not a precise probability.")

with tab2:
    st.subheader("Plan a year of real shipments (2013, direct drop)")
    c1, c2, c3 = st.columns(3)
    window = c1.slider("Days between goods ready and promised date", 7, 60, cfg["optimizer"]["planning_window_days"])
    penalty = c2.slider("Cost of one day late (USD per kg)", 0.0, 5.0,
                        float(cfg["optimizer"]["late_penalty_usd_per_kg_day"]), 0.1)
    co2 = c3.slider("CO2 price (USD per tonne)", 0, 200, int(cfg["optimizer"]["co2_price_usd_per_tonne"]), 10)
    cfg["optimizer"].update(late_penalty_usd_per_kg_day=penalty, co2_price_usd_per_tonne=co2)

    batch = load_batch(cfg["optimizer"]["scenario_from"], cfg["optimizer"]["scenario_to"], window)
    cands = build_candidates(graph, batch)
    batch = batch[batch["shipment_id"].map(lambda s: len(cands.get(s, [])) > 0)].reset_index(drop=True)
    extra = risk_model().extra_days({sid: cands[sid] for sid in batch["shipment_id"]})
    today = plan_baseline(batch, cands, "actual", extra)
    best = solve(graph, batch, cands, extra_days=extra)
    st.session_state.update(batch=batch, cands=cands, best=best)

    k_today, k_best = kpis(today), kpis(best)
    cols = st.columns(4)
    for col, (name, v) in zip(cols, k_best.items()):
        fmt = "${:,.0f}" if name == "Freight cost" else ("{:.1f}%" if name in ("On time", "By air") else "{:,.0f}")
        col.metric(name, fmt.format(v), delta=fmt.format(v - k_today[name]),
                   delta_color="inverse" if name in ("Freight cost", "CO2 (t)", "By air") else "normal")
    st.caption(f"{len(batch)} shipments. Delta = optimized plan minus today's plan (the mode each shipment really "
               "used). Both are scored with the ML model's expected delays.")
    st_folium(route_map(best, nodes), height=480, use_container_width=True, key="plan_map")

with tab3:
    st.subheader("Close a port and re-plan the shipments heading there")
    if "best" not in st.session_state:
        st.info("Open tab 2 first to make a plan.")
    else:
        batch, cands, best = st.session_state["batch"], st.session_state["cands"], st.session_state["best"]
        ports = sorted(nodes.loc[nodes["port"].notna() & nodes["role"].isin(["destination", "gateway"]), "hub"])
        used = best["route"].str.extract(r"-sea-> (\w+)")[0].value_counts()
        default = ports.index(used.index[0]) if len(used) else 0
        c1, c2, c3 = st.columns(3)
        hub = c1.selectbox("Port to close", ports, index=default)
        days = c2.slider("Closed for (days)", 1, 30, cfg["replan_scenario"]["closure_days"])
        start = c3.date_input("Closure starts", date(2013, 6, 11))
        event = {"type": "close_port", "hub": hub, "start": pd.Timestamp(start),
                 "end": pd.Timestamp(start) + pd.Timedelta(days=days)}
        rp = replan(graph, batch, best, cands, event)
        if rp.empty:
            st.warning("No planned shipment uses this port during the closure. Try another port or date.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Shipments affected", len(rp))
            c2.metric("Late days avoided", f"{rp['days_saved'].sum():.0f}")
            c3.metric("Extra cost", f"${(rp['new_cost_usd'] - rp['old_cost_usd']).sum():,.0f}")
            st.dataframe(rp, width="stretch", hide_index=True)
            st_folium(route_map(rp.rename(columns={"new_route": "route"}), nodes), height=420,
                      use_container_width=True, key="replan_map")

with tab4:
    st.subheader("How good is the model, and retrain it")
    runs = pd.read_csv(ROOT / "reports" / "model_runs.csv")
    st.markdown("**Latest validation results (2013 shipments, never used for training)**")
    st.dataframe(runs.drop(columns="params"), width="stretch", hide_index=True)
    st.caption("PR-AUC: how well the model ranks risky shipments (0.18 = guessing for 2013). "
               "Recall at precision 0.5: share of late shipments caught when half the alarms are right.")

    history_file = ROOT / "reports" / "model_runs_history.csv"
    if history_file.exists():
        hist = pd.read_csv(history_file)
        best = hist.loc[hist.groupby("run_at")["pr_auc"].idxmax()]
        st.markdown("**Best validation PR-AUC per training run**")
        st.line_chart(best.set_index("run_at")["pr_auc"])

    state_file = ROOT / "ml_pipeline" / ".guard_state.json"
    touches = json.loads(state_file.read_text()).get("test_touches", 0) if state_file.exists() else 0
    if touches:
        st.success("Final test (2014-2015) has been run: see reports/final_test.json. "
                   "Retraining is still possible, but the reported test score stays the first one.")
    else:
        st.info("Final test (2014-2015) not run yet - it runs once, by hand, at the end (scripts/final_test.py).")

    st.markdown("**Retrain** — re-runs training, the flight model, error analysis and route planning "
                "(about 2 minutes). Use it after changing data, features or settings.")
    if st.button("Retrain now", type="primary"):
        with st.spinner("Retraining..."):
            out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all.py"), "--retrain"],
                                 capture_output=True, text=True, cwd=ROOT)
        if out.returncode == 0:
            api.delay_model.cache_clear()
            explain._model_and_baseline.cache_clear()
            st.cache_resource.clear()
            st.success("Retrained. The new model is live in every tab.")
            st.rerun()
        else:
            st.error("Retraining failed - details below.")
            st.code(out.stderr[-3000:])

    for fig in sorted((ROOT / "ml_pipeline" / "figures").glob("1[23]_*.png")):
        st.image(str(fig), caption=fig.stem)
