# Dynamic Route Optimization

Multimodal freight planning (road, rail, air, sea) for shipments from India, China and the USA.
The platform predicts which shipments are likely to arrive late, picks the cheapest route and mode mix
that still meets each deadline within lane capacity, and re-plans when a port closes.

AI Educator ML Capstone — team of 3. Full plan: [`docs/project_plan.md`](docs/project_plan.md).
Pipeline progress and decisions: [`ml_pipeline/PIPELINE.md`](ml_pipeline/PIPELINE.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/) (it installs the pinned Python 3.12 and every package from `uv.lock`).

```bash
uv sync                                   # create .venv from the lock file
uv run python scripts/download_data.py    # ~97 MB of free data into data/raw/
uv run python scripts/build_tables.py     # flat tables into data/processed/
uv run python scripts/run_eda.py          # data profile + EDA figures (ml_pipeline/figures/)
uv run python scripts/build_network.py    # 34 hubs, 409 road/rail/sea/air lanes
uv run python scripts/prepare_data.py     # clean, features, chronological split (test set frozen)
uv run python scripts/train_delay_model.py   # baselines + models, validation results, models/delay_model.pkl
uv run python scripts/train_air_model.py     # flight-time model
uv run python scripts/plan_routes.py      # optimizer vs baselines (with ML delay risk) + port-closure re-plan
uv run pytest                             # tests

uv run python scripts/run_all.py          # or: everything above in one go (--retrain = models + routes only)

uv run streamlit run app/streamlit_app.py # dashboard (live demo)
uv run uvicorn api.main:app --reload      # API, docs at http://127.0.0.1:8000/docs
```

Every random step uses `random_seed` from `configs/config.yaml`. All assumptions (speeds, costs, CO₂,
capacities, late penalty, planning window) are in that one file.

## Project layout

```
configs/      config.yaml (all settings and assumptions), manufacturing_sites.csv (factory -> city lookup)
scripts/      one script per pipeline stage (run in the order above)
src/freight_opt/
  data/       loading raw files into tables
  network/    hubs, lanes and distances (searoute, OSRM, great-circle)
  optimize/   candidate routes, MILP solver (PuLP + HiGHS), baselines, re-planning
  features/   features known at booking time (banned columns enforced in code)
  models/     preprocessing + model pipeline, baselines
ml_pipeline/  PIPELINE.md (steps, gates, decisions), data_profile.json, figures/, guard.py
app/          Streamlit dashboard
api/          FastAPI service
reports/      routing results (CSV) and figures
tests/        pytest
docs/         project plan, data quality report, model card, change log
```

## Results so far (validation year 2013 — the 2014-15 test set has not been touched yet)

**Late-delivery model** (2006-2012 train, 2013 validation): logistic regression PR-AUC **0.34** vs **0.18** for
"never late" and 0.28 for a mode x destination lookup. It ranks risk ~1.9x better than chance but rarely raises
confident alarms. The delay-in-days model did *not* beat "arrives on time" and is not used.

**Air-leg time model** (US flights): MAE **9.2 min** vs **11.7 min** for the airline's own schedule.

**Routing** (170 direct-drop shipments, scored with the ML model's expected delays):

| Days between goods ready and deadline | Today's plan (real modes, 91% air) | Optimized with ML risk | On time today → optimized |
|---|---|---|---|
| 21 | $3.63M | $1.26M | 94.1% → 61.8% |
| 30 | $3.63M | $1.23M | 96.5% → 81.8% |
| 45 | $3.63M | $1.21M | 100% → 100% |

These numbers depend on two assumptions that are **not in the data**: the planning window, and the
cost of one day late (`late_penalty_usd_per_kg_day`, $0.50/kg/day by default — at that price the optimizer
accepts some lateness to avoid air). See `reports/routing_comparison.csv`; the dashboard has sliders for both.
Port-closure scenario: 5 shipments re-routed, 17 late days avoided for about $48k.

## The website

A one-page site (React + shadcn/ui + MapLibre/deck.gl) with live demos backed by the FastAPI service:

```bash
uv run uvicorn api.main:app --port 8000        # backend (models, optimizer)
cd web && npm install && npm run dev            # website at http://localhost:5173
```

Sections: the problem, how it works, **live risk check**, **route planner** (sliders re-plan 170 real shipments),
**disruption lab** (close a port, watch routes re-plan on the map), honest results with a **Retrain** button,
and data sources. Maps use free OpenFreeMap vector tiles; sea routes follow real shipping lanes (searoute),
air routes are great-circle arcs. Road legs are drawn straight (the public OSRM servers refused geometry requests).

## Deployment

- **API → Render** (free plan) from `render.yaml`. The build downloads the free USAID file and rebuilds the tables
  (`scripts/deploy_build.py`); no licensed rows are in this repository. The selected model (`models/delay_model.pkl`)
  is committed, so the free server does not retrain; retraining stays a laptop task. The free plan sleeps after
  15 minutes idle — open the site a minute before a demo.
- **Website → Vercel** from `web/`. `web/vercel.json` forwards `/api/*` to the Render service.

## The Streamlit dashboard (internal tool)

`uv run streamlit run app/streamlit_app.py` opens four tabs:

1. **Late risk by mode** — enter a shipment, see its chance of arriving late by air / ocean / truck, and *why*
   (the features that push the risk up or down).
2. **Plan routes** — plan a year of real shipments; sliders for days of slack, cost of a late day and CO₂ price;
   KPIs against today's plan and a world map of the chosen routes.
3. **Disruption re-plan** — close a port for N days and see which shipments are re-routed, the late days
   avoided and the extra cost.
4. **Model & retraining** — validation scores, training history, and a **Retrain now** button.

Retraining and the test-set rule are explained in [`docs/retraining_plan.md`](docs/retraining_plan.md).

## Data sources and licences

| Data | Licence | Use |
|---|---|---|
| USAID Supply Chain Shipment Pricing Data (via Internet Archive copy of data.usaid.gov) | CC BY-ND 4.0 | shipments; we do not redistribute a modified copy — the script downloads it |
| US BTS Airline On-Time Performance (Jan–Mar 2024) | Public domain | air-leg times |
| IMF PortWatch — ports and disruptions | IMF terms: reuse with attribution | port locations, disruption scenarios |
| OurAirports | Public domain | airport locations |
| OpenStreetMap via the OSRM demo server | ODbL | road distances |
| searoute (Python library) | Apache-2.0 | sea distances |

`data/` is not committed. Re-create it with the commands above.

## Team

| Member | Role | Owns |
|---|---|---|
| Member 1 | Data & ML | `scripts/download_data.py`, `build_tables.py`, `run_eda.py`, `src/freight_opt/data/`, models |
| Member 2 | Network & optimization | `scripts/build_network.py`, `plan_routes.py`, `src/freight_opt/network/`, `optimize/` |
| Member 3 | Product & MLOps | `tests/`, API, dashboard, README, docs |

## AI assistance

Parts of this code and documentation were drafted with an AI assistant (Claude) and then reviewed,
run and tested by the team. Each member is responsible for, and can explain, the modules they own.
