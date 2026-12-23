"""REST API behind the web app: late-risk prediction, route planning, disruption replay, model status, retraining.

Run:   uv run uvicorn api.main:app --reload --port 8000
Docs:  http://127.0.0.1:8000/docs
Owner: Member 3 (Product & MLOps).
"""
import json
import os
import pickle
import subprocess
import sys
import threading
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freight_opt.config import load_config, path  # noqa: E402
from freight_opt.features.shipment_features import TARGET, feature_columns  # noqa: E402
from freight_opt.models import explain  # noqa: E402
from freight_opt.network.build_graph import to_graph  # noqa: E402
from freight_opt.optimize.baselines import plan_baseline  # noqa: E402
from freight_opt.optimize.replan import replan  # noqa: E402
from freight_opt.optimize.risk import DelayRisk  # noqa: E402
from freight_opt.optimize.scenario import load_batch  # noqa: E402
from freight_opt.optimize.solver import build_candidates, solve  # noqa: E402

app = FastAPI(title="Intelligent Route Optimization Platform",
              description="Late-delivery risk by transport mode, multimodal route planning and disruption replay.")
# the website calls the API straight from the browser: localhost in development, the Vercel site in production
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_origin_regex=r"https://dynamic-route-optimization[a-z0-9-]*\.vercel\.app",
                   allow_methods=["*"], allow_headers=["*"])

MODES = ["Air", "Ocean", "Truck", "Air Charter"]


# ------------------------------------------------------------------ cached resources
@lru_cache(maxsize=1)
def delay_model():
    with open(path("models") / "delay_model.pkl", "rb") as f:
        model = pickle.load(f)
    train = pd.read_parquet(path("processed") / "split_train.parquet")
    weight = float((train[TARGET] == 0).sum() / (train[TARGET] == 1).sum())
    return model, weight


@lru_cache(maxsize=1)
def network():
    nodes = pd.read_csv(path("processed") / "nodes.csv")
    edges = pd.read_csv(path("processed") / "edges.csv")
    return nodes, edges, to_graph(edges)


@lru_cache(maxsize=1)
def risk_model() -> DelayRisk:
    return DelayRisk()


@lru_cache(maxsize=8)
def batch_for(window_days: int):
    """Shipments, candidate routes and ML expected delays for one planning window (reused by every slider move)."""
    opt = load_config()["optimizer"]
    _, _, g = network()
    batch = load_batch(opt["scenario_from"], opt["scenario_to"], window_days)
    cands = build_candidates(g, batch)
    batch = batch[batch["shipment_id"].map(lambda s: len(cands.get(s, [])) > 0)].reset_index(drop=True)
    extra = risk_model().extra_days({sid: cands[sid] for sid in batch["shipment_id"]})
    return batch, cands, extra


def clear_caches() -> None:
    for fn in (delay_model, risk_model, batch_for, typical_shipment, explain._model_and_baseline):
        fn.cache_clear()


# ------------------------------------------------------------------ request / response shapes
class Shipment(BaseModel):
    """Booking details. Anything left out is treated as unknown and filled by the model pipeline."""
    country: str = Field(..., examples=["Nigeria"])
    origin_country: str = Field("India", examples=["India"])
    fulfill_via: str = Field("Direct Drop", examples=["Direct Drop"])
    vendor_inco_term: str | None = Field(None, examples=["EXW"])
    product_group: str | None = Field(None, examples=["ARV"])
    vendor: str | None = None
    weight_kg: float | None = Field(None, gt=0, examples=[1200])
    line_item_quantity: float | None = Field(None, ge=0, examples=[5000])
    line_item_value: float | None = Field(None, ge=0, examples=[45000])
    scheduled_delivery_date: date = Field(..., examples=["2013-06-15"])
    days_pq_to_scheduled: float | None = Field(None, examples=[120])
    explain_mode: str = Field("Ocean", description="Mode whose prediction is explained")


class RiskAnswer(BaseModel):
    late_chance_by_mode: dict[str, float]
    why: list[dict]
    note: str


class PlanItem(BaseModel):
    shipment_id: int
    origin_hub: str = Field(..., examples=["HYD"])
    dest_hub: str = Field(..., examples=["LOS"])
    weight_kg: float = Field(..., gt=0)
    ready_date: date
    deadline: date

    @field_validator("deadline")
    @classmethod
    def deadline_after_ready(cls, v, info):
        if "ready_date" in info.data and v < info.data["ready_date"]:
            raise ValueError("deadline is before the ready date")
        return v


class ScenarioSettings(BaseModel):
    window_days: int = Field(21, ge=5, le=90, description="Days between goods ready and promised date")
    late_penalty_usd_per_kg_day: float = Field(0.5, ge=0, le=20)
    co2_price_usd_per_tonne: float = Field(0, ge=0, le=500)

    def optimizer(self) -> dict:
        return {"late_penalty_usd_per_kg_day": self.late_penalty_usd_per_kg_day,
                "co2_price_usd_per_tonne": self.co2_price_usd_per_tonne}


class DisruptionRequest(ScenarioSettings):
    hub: str = Field(..., examples=["SGN"])
    start: date = Field(..., examples=["2013-06-11"])
    days: int = Field(10, ge=1, le=60)


# ------------------------------------------------------------------ helpers
@lru_cache(maxsize=4)
def typical_shipment(fulfill_via: str) -> dict:
    """Most common value (categories) / median (numbers) of 2010-2012 training shipments of the same kind.

    Fields a user leaves empty take these values. Sending them as "missing" would be wrong: in the
    training data a missing planning date marks the 2006-2009 era, when almost nothing was late.
    Direct-drop and warehouse (RDC) shipments differ in vendor, terms and size, so each has its own defaults.
    """
    train = pd.read_parquet(path("processed") / "split_train.parquet")
    same = train[(train["scheduled_delivery_date"] >= "2010-01-01") & (train["fulfill_via"] == fulfill_via)]
    row = {}
    for c in feature_columns():
        col = same[c].dropna()
        numeric = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        row[c] = (col.median() if numeric else col.mode().iloc[0]) if len(col) else None
    return row


def to_feature_row(s: Shipment) -> pd.DataFrame:
    row = dict(typical_shipment(s.fulfill_via))
    row.update({k: v for k, v in s.model_dump(exclude={"origin_country", "explain_mode"}).items() if v is not None})
    sched = pd.Timestamp(s.scheduled_delivery_date)
    row.update({
        "origin_country_eff": "RDC" if s.fulfill_via == "From RDC" else s.origin_country,
        "sched_month": sched.month, "sched_quarter": f"Q{sched.quarter}", "sched_weekday": sched.weekday(),
        "weight_source": "measured", "zero_value": int(row["line_item_value"] == 0), "date_conflict": 0,
        "value_per_kg": row["line_item_value"] / row["weight_kg"] if row["weight_kg"] else None,
    })
    row["lane"] = f"{row['origin_country_eff']} -> {s.country}"
    df = pd.DataFrame([row])[feature_columns()]
    return df.astype({c: float for c in df.columns if df[c].isna().all()})


def readable(feature: str, row: pd.DataFrame | None = None) -> str:
    """'shipment_mode_Ocean' -> 'shipment mode = Ocean'; 'missingindicator_weight_kg' -> 'weight kg is missing'.

    For a missing-value flag the shipment's own input decides the wording (the model sees the flag scaled,
    so its transformed value cannot be read as 0/1).
    """
    if feature.startswith("missingindicator_"):
        col = feature.removeprefix("missingindicator_")
        missing = row is None or col not in row or pd.isna(row[col].iloc[0])
        return f"{col.replace('_', ' ')} is {'missing' if missing else 'recorded'}"
    for col in feature_columns():
        if feature.startswith(col + "_") and feature != col:
            return f"{col.replace('_', ' ')} = {feature[len(col) + 1:]}"
    return feature.replace("_", " ")


def kpis(plan: pd.DataFrame) -> dict:
    return {"freight_usd": float(plan["freight_usd"].sum()),
            "on_time_pct": float(100 * (plan["late_days"] == 0).mean()),
            "late_days": float(plan["late_days"].sum()),
            "co2_tonnes": float(plan["co2_kg"].sum() / 1000),
            "air_share_pct": float(100 * (plan["main_mode"] == "air").mean())}


def legs(routes: pd.Series) -> list[dict]:
    """Aggregate route labels ('A -air-> B -road-> C') into map segments with shipment counts."""
    counts: dict[tuple, int] = {}
    for label in routes:
        parts = label.split(" ")
        for i in range(1, len(parts), 2):
            key = (parts[i - 1], parts[i + 1], parts[i].strip("->").strip("-"))
            counts[key] = counts.get(key, 0) + 1
    return [{"from": f, "to": t, "mode": m, "shipments": n} for (f, t, m), n in counts.items()]


def plan_for(s: ScenarioSettings):
    batch, cands, extra = batch_for(s.window_days)
    _, _, g = network()
    today = plan_baseline(batch, cands, "actual", extra, s.optimizer())
    best = solve(g, batch, cands, extra_days=extra, settings=s.optimizer())
    return batch, cands, today, best


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/meta")
def meta():
    cfg = load_config()
    nodes, _, _ = network()
    ships = pd.read_csv(path("processed") / "shipments.csv", low_memory=False,
                        usecols=["shipment_mode", "is_late", "freight_usd", "weight_kg"])
    per_kg = (ships["freight_usd"] / ships["weight_kg"]).where(ships["weight_kg"] > 0)
    return {
        "hubs": [{k: (None if pd.isna(v) else v) for k, v in h.items()}
                 for h in nodes[["hub", "city", "country", "role", "lat", "lon", "port"]].to_dict("records")],
        "closable_ports": nodes.loc[nodes["port"].notna() & nodes["role"].isin(["destination", "gateway"]), "hub"].tolist(),
        "destination_countries": sorted(cfg["destination_hubs"]),
        "origin_countries": ["India", "China", "United States", "Germany", "South Africa", "Japan", "Ireland"],
        "defaults": {"window_days": cfg["optimizer"]["planning_window_days"],
                     "late_penalty_usd_per_kg_day": cfg["optimizer"]["late_penalty_usd_per_kg_day"],
                     "co2_price_usd_per_tonne": cfg["optimizer"]["co2_price_usd_per_tonne"],
                     "closure_days": cfg["replan_scenario"]["closure_days"]},
        "scenario": {"from": cfg["optimizer"]["scenario_from"], "to": cfg["optimizer"]["scenario_to"]},
        "facts": {"shipments": int(len(ships)), "late_pct": float(100 * ships["is_late"].mean()),
                  "air_share_pct": float(100 * ships["shipment_mode"].eq("Air").mean()),
                  "usd_per_kg_by_mode": per_kg.groupby(ships["shipment_mode"]).median().round(2).dropna().to_dict()},
    }


@app.get("/network")
def get_network():
    _, edges, _ = network()
    cols = ["from_hub", "to_hub", "mode", "distance_km", "base_days", "usd_per_kg"]
    return {"lanes": edges[cols].to_dict("records"),
            "by_mode": edges.groupby("mode").size().to_dict()}


@lru_cache(maxsize=1)
def edge_geometry() -> dict:
    return json.loads((path("processed") / "edge_geometry.json").read_text())


@app.get("/network/geometry")
def network_geometry():
    """Map line for every lane: {"FROM|TO|mode": [[lon, lat], ...]} (sea lanes, great-circle air, roads)."""
    return edge_geometry()


@app.post("/predict-delay", response_model=RiskAnswer)
def predict_delay(s: Shipment):
    model, w = delay_model()
    base = to_feature_row(s)
    out = {}
    for mode in MODES:
        row = base.copy()
        row["shipment_mode"] = mode
        score = float(model.predict_proba(row)[0, 1])
        out[mode] = round(score / (score + (1 - score) * w), 4)   # undo the balanced class weights
    row = base.copy()
    row["shipment_mode"] = s.explain_mode
    why = explain.contributions(row)
    return {"late_chance_by_mode": out,
            "why": [{"feature": readable(r.feature, row), "contribution": round(float(r.contribution), 4),
                     "effect": r.effect} for r in why.itertuples()],
            "note": "Chance the shipment is delivered after its scheduled date, if sent by each mode."}


@app.post("/plan")
def plan(items: list[PlanItem]):
    _, _, g = network()
    hubs = set(g.nodes)
    bad = [i.shipment_id for i in items if i.origin_hub not in hubs or i.dest_hub not in hubs]
    if bad:
        raise HTTPException(422, f"unknown hub for shipments {bad}; known hubs: {sorted(hubs)}")
    df = pd.DataFrame([i.model_dump() for i in items])
    df["ready_date"], df["deadline"] = pd.to_datetime(df["ready_date"]), pd.to_datetime(df["deadline"])
    result = solve(g, df)
    cols = ["shipment_id", "route", "main_mode", "days", "arrival", "late_days", "freight_usd", "co2_kg"]
    result["arrival"] = result["arrival"].dt.strftime("%Y-%m-%d")
    return {"settings": {k: load_config()["optimizer"][k] for k in ("late_penalty_usd_per_kg_day", "deadline")},
            "routes": result[cols].round(2).to_dict("records")}


@app.post("/scenario/plan")
def scenario_plan(s: ScenarioSettings):
    batch, _, today, best = plan_for(s)
    joined = (batch[["shipment_id", "origin_hub", "dest_hub", "country", "weight_kg", "deadline"]]
              .merge(today[["shipment_id", "route", "main_mode", "late_days", "freight_usd"]]
                     .rename(columns=lambda c: c if c == "shipment_id" else f"today_{c}"), on="shipment_id")
              .merge(best[["shipment_id", "route", "main_mode", "late_days", "freight_usd", "co2_kg"]], on="shipment_id"))
    joined["deadline"] = joined["deadline"].dt.strftime("%Y-%m-%d")
    return {"shipments": len(batch), "today": kpis(today), "optimized": kpis(best),
            "legs": legs(best["route"]), "today_legs": legs(today["route"]),
            "rows": joined.round(2).to_dict("records")}


@app.get("/scenario/sensitivity")
def sensitivity():
    comp = pd.read_csv(ROOT / "reports" / "routing_comparison.csv")
    return comp.to_dict("records")


@app.post("/scenario/disruption")
def scenario_disruption(r: DisruptionRequest):
    nodes, _, g = network()
    if r.hub not in set(nodes["hub"]):
        raise HTTPException(422, f"unknown hub {r.hub}")
    batch, cands, _, best = plan_for(r)
    start = pd.Timestamp(r.start)
    event = {"type": "close_port", "hub": r.hub, "start": start, "end": start + pd.Timedelta(days=r.days)}
    rp = replan(g, batch, best, cands, event, settings=r.optimizer())
    if rp.empty:
        return {"affected": 0, "rows": [], "old_legs": [], "new_legs": [],
                "summary": {"late_days_avoided": 0, "extra_cost_usd": 0, "rerouted": 0}}
    return {"affected": len(rp), "rows": rp.to_dict("records"),
            "old_legs": legs(rp["old_route"]), "new_legs": legs(rp["new_route"]),
            "summary": {"late_days_avoided": float(rp["days_saved"].sum()),
                        "extra_cost_usd": float((rp["new_cost_usd"] - rp["old_cost_usd"]).sum()),
                        "rerouted": int(rp["rerouted"].sum())}}


@app.get("/model")
def model_status():
    rep = ROOT / "reports"
    runs = pd.read_csv(rep / "model_runs.csv").drop(columns="params")
    history = []
    if (rep / "model_runs_history.csv").exists():
        h = pd.read_csv(rep / "model_runs_history.csv")
        history = h.loc[h.groupby("run_at")["pr_auc"].idxmax(), ["run_at", "model", "pr_auc"]].to_dict("records")
    state_file = ROOT / "ml_pipeline" / ".guard_state.json"
    touches = json.loads(state_file.read_text()).get("test_touches", 0) if state_file.exists() else 0
    final = json.loads((rep / "final_test.json").read_text()) if (rep / "final_test.json").exists() else None
    return {"runs": runs.to_dict("records"), "history": history,
            "validation": json.loads((rep / "validation_metrics.json").read_text()),
            "slices": pd.read_csv(rep / "error_by_slice.csv").round(3).to_dict("records"),
            "air": json.loads((path("models") / "air_time_model.json").read_text()),
            "selected": json.loads((path("models") / "delay_model.json").read_text())["classifier"],
            "final_test": {"done": bool(touches), "results": final}}


# ------------------------------------------------------------------ retraining as a background job
JOB = {"state": "idle", "lines": [], "returncode": None}
JOB_LOCK = threading.Lock()


def _run_retrain() -> None:
    proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "run_all.py"), "--retrain"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Warning" not in line and "warnings.warn" not in line:
            JOB["lines"].append(line.rstrip())
    proc.wait()
    JOB["returncode"] = proc.returncode
    if proc.returncode == 0:
        clear_caches()
    JOB["state"] = "done" if proc.returncode == 0 else "failed"


@app.post("/retrain")
def retrain():
    if os.environ.get("DISABLE_RETRAIN") == "1":
        raise HTTPException(403, "Retraining is turned off on the hosted server - run it on the laptop "
                                 "(uv run python scripts/run_all.py --retrain).")
    with JOB_LOCK:
        if JOB["state"] == "running":
            raise HTTPException(409, "retraining is already running")
        JOB.update(state="running", lines=[], returncode=None)
    threading.Thread(target=_run_retrain, daemon=True).start()
    return {"state": "running"}


@app.get("/retrain/status")
def retrain_status(since: int = 0):
    return {"state": JOB["state"], "lines": JOB["lines"][since:], "next": len(JOB["lines"]),
            "returncode": JOB["returncode"]}
