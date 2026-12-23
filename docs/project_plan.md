# Intelligent Route Optimization Platform — Project Plan (v2)

AI Educator ML Capstone · Capstone_project_2 · Team of 3 · Draft for G1 sign-off

> v2 change: the scope moved from city van deliveries to **international multimodal freight** (road, rail, air, sea) across India, China and the USA, on free data only.
>
> **v2.1 updates after the first data work (21 Dec 2026):**
> - IMF PortWatch data starts in 2019 and the shipments end in 2015, so **port congestion cannot be a feature of the delay model**. PortWatch is used for port locations and disruption scenarios only.
> - Shipments from 2006–2009 behave differently (0–4% late vs 8–24% from 2010). Proposed: model 2010–2015 only (train 2010–12, validate 2013, test 2014–15).
> - 52% of shipments are "From RDC" (sent from a regional warehouse), so the factory is not their shipping origin. The route optimizer uses "Direct Drop" shipments only.
> - The optimizer uses the free **HiGHS** solver (PuLP's bundled CBC does not run on Apple Silicon).
> - Figures are saved to `ml_pipeline/figures/` (EDA) and `reports/figures/` (routing).
> - First routing results depend strongly on two unmeasured assumptions: the planning window and the late penalty. Both are reported as sensitivity analyses, not single numbers.

---

## 1. What this project is, in plain words

A company makes goods in one country (for example, medicines in Hyderabad) and has to get them to a customer in another country (for example, a clinic in Nigeria) before a deadline. There are many ways to do it:

- truck to Chennai port, then ship to Lagos, then truck inland, or
- truck to Hyderabad airport, then plane to Lagos, or
- rail to Mumbai port, then ship, then rail, and so on.

Each way has a different **cost, time, risk of delay, capacity, and CO₂**. Air is fast but costs many times more than sea. Sea is cheap but slow, and ports get congested. Today, people often pick the mode out of habit ("always fly it"). That either wastes money or makes the shipment late.

We are building a platform that:

1. **Predicts transit time and delay risk** for a shipment on each mode and lane (machine learning, on real shipment and flight data).
2. **Chooses the best route and mode mix** for each shipment so it arrives inside its delivery window at the lowest cost, without overloading any lane's capacity (optimization).
3. **Re-plans when something goes wrong**: a port closes, a storm hits, a flight is cancelled. Affected shipments get re-routed (dynamic updates).

How this maps to the brief:

| Brief objective | How we cover it |
|---|---|
| Predict travel times | ML models for delivery delay / arrival date per shipment, and flight-time and delay per air leg |
| Optimize vehicle routes | Optimizer picks the path and modes (truck / rail / ship / plane) per shipment |
| Vehicle capacity and delivery windows | Each lane has a capacity (tonnes per week); each shipment has a ready date and a deadline |
| Dynamically update routes | Disruption events (real ones from IMF PortWatch) trigger a re-plan of affected shipments |

## 2. Scope: which countries, and why

| Option | What it is | Our view |
|---|---|---|
| **A (recommended)** | **Hubs in India, China and the USA** shipping to the destination countries in our shipment data (Africa, Asia, the Caribbean) | Best fit for the data. Most real shipments start at Indian factories, BTS gives real US flight data, and PortWatch covers ports in all three countries. |
| B | India only: road + rail + air + coastal shipping between Indian cities | Smaller and easier, but we have almost no free Indian transit-time data to train on. |
| C | Everything, worldwide | Too big for 3 people in 7 weeks. |

We go with **Option A**. The network has these hubs (final list agreed at G1):

- **India:** Hyderabad, Mumbai / Nhava Sheva (JNPT), Chennai, Bengaluru, Goa, Nashik, Delhi
- **China:** Shanghai, Shenzhen, Beijing
- **USA:** Los Angeles / Long Beach, New York / Newark, Chicago, Memphis (air cargo hub)
- **Destinations:** the main receiving countries in the data, for example South Africa, Nigeria, Côte d'Ivoire, Uganda, Vietnam, Zambia, Haiti

## 3. The data (all free)

| # | Dataset | What we use it for | Size | Licence |
|---|---|---|---:|---|
| 1 | **USAID Supply Chain Shipment Pricing Data** (official USAID file, retrieved from the Internet Archive copy of data.usaid.gov, because USAID's portal is now offline) | Main ML data: 10,324 real international shipments with mode, origin factory, destination country, scheduled vs actual delivery date, weight, freight cost | 3.8 MB | **CC BY-ND 4.0**: free use with credit; we do not republish a modified copy, so the data is downloaded by script and never committed |
| 2 | **US BTS Airline On-Time Performance** | Real flight times and arrival delays, used for the air-leg model | ~27 MB per month (we use 3 months) | US Government, public domain |
| 3 | **IMF PortWatch**: Ports, Daily Port Activity, Chokepoints, Disruptions | Port locations, how busy each port is (congestion), real disruption events (storms, closures, the Red Sea) for dynamic re-routing | a few MB (filtered to our ports) | IMF terms: reuse with attribution |
| 4 | **OurAirports** | Airport locations and codes | ~12 MB | Public domain |
| 5 | **searoute** (Python library) | Realistic sea distances between ports (goes around land, through Suez / Malacca) | library | Apache-2.0 |
| 6 | **OpenStreetMap via OSRM** | Road distances and times between hubs | queries only | ODbL |

**Total download: under 150 MB.** (The earlier Amazon plan needed 2.3 GB, which we no longer need.)

**Rail:** we found **no free dataset of real rail freight transit times** for India, China or the USA. Rail legs therefore use distance and an average freight speed, and those numbers are written in `configs/config.yaml` as **stated assumptions**. This is reported as a limit. It is also a natural place to add data if the client asks for it in the Week 4 change request.

### 3.1 What a first look at the shipment data already shows

- **10,324 shipments, delivered 2006–2015, to 43 countries, from 88 factories.**
- **Mostly Indian origins:** Aurobindo (Hyderabad) 3,172 · Mylan (Nashik) 1,415 · Hetero (Hyderabad) 869 · Cipla (Goa) 665 · Strides (Bengaluru) 540.
- **Modes:** Air 6,113 · Truck 2,830 · Air Charter 650 · Ocean 371 · **missing 360**. Air dominates, even though sea would be far cheaper. That is the habit our platform questions.
- **11.5% of shipments arrived after their scheduled date.** Late is the minority class, so we must **not** report accuracy alone (−5 marks).
- **About 4 in 10 weight and freight-cost cells are not numbers.** They hold text such as "See ASN-…" or "Freight Included in Commodity Cost". This is a real cleaning job and goes in the data quality report.
- **Median time from purchase order to delivery:** about 99 days by air and 167 by ocean. This includes production time, not only transport, so we will not treat it as pure travel time.
- **The data is from the medicine supply chain** (HIV drugs and test kits). A late shipment means a stock-out at a clinic, which makes the business story strong for the pitch.

### 3.2 The new CSV files we create

The old Company Data files are gone. Scripts will build these in `data/processed/`:

| File | One row per | Built from |
|---|---|---|
| `shipments.csv` | shipment | USAID data, cleaned; origin factory mapped to city and country |
| `flight_legs.csv` | flight | BTS On-Time sample (3 months) |
| `nodes.csv` | hub (port, airport, rail terminal, factory city) | PortWatch ports + OurAirports + our hub list |
| `edges.csv` | lane (hub → hub by one mode) | distances from searoute / OSRM / great-circle, plus time, cost, capacity, CO₂ |
| `port_activity.csv` | port per day | PortWatch daily activity |
| `disruptions.csv` | disruption event | PortWatch disruptions |

`data/` is ignored by Git. `python scripts/download_data.py` followed by `python scripts/build_tables.py` rebuilds everything from scratch.

## 4. How the system fits together

```
 Free sources (USAID · BTS · PortWatch · OurAirports · searoute · OSRM)
        │  scripts/download_data.py → scripts/build_tables.py
        ▼
 shipments · flight_legs · nodes · edges · port_activity · disruptions
        │
        ├──► [ML 1] Shipment delay model ─────┐  "this shipment by air on this lane:
        │                                     │   expected 3 days late, 40% risk of being late"
        ├──► [ML 2] Air-leg time/delay model ─┤
        │                                     ▼
        └──► Multimodal network ──────► [OPT] Route + mode chooser (PuLP / OR-Tools)
             (road · rail · sea · air)         deadline + lane capacity + cost + CO₂
                                                │
                                                ▼
                                   Plan per shipment ─► Dashboard + API
                                                │
                    disruption event ──────────► [RE-PLAN] re-route affected shipments
```

**Why ML and optimization need each other:** the optimizer can only protect a deadline if it knows how late each option is likely to be. Using a planned transit time alone is how shipments end up late today. The ML models supply realistic, risk-adjusted times, so the optimizer plans with, say, the "80% sure it arrives by" time instead of the brochure time.

## 5. Part A — Machine learning

### 5.1 ML 1: Shipment delivery-delay model (main model, full rigour)

| | |
|---|---|
| **Target (regression)** | Delay in days = actual delivery date − scheduled delivery date |
| **Target (classification)** | Late or not: delivered after the scheduled date (11.5% positive) |
| **Prediction unit** | One shipment |
| **When we predict** | At booking, when mode, origin, destination, product, quantity, weight and vendor terms are known |
| **Not allowed as inputs (leakage)** | Delivery recorded date, delivered date, ASN/DN numbers, freight cost (billed after shipping), the row `id` (it follows time order), anything recorded after dispatch |

**Features (fitted on training data only):**

- Mode, origin country/city, destination country, lane (origin → destination)
- Distance of the lane
- Weight, quantity, line-item value
- Product group, dosage form
- Vendor INCO term (who controls the transport: EXW, DDP, FCA, …)
- Fulfil via (direct from factory vs from a regional warehouse)
- Month and season of the scheduled date
- Historical late rate of the lane and of the vendor, computed **on training rows only** and with a cut-off so a shipment never sees its own outcome

**Split: by time.** Train on shipments scheduled 2010–2012, validate on 2013, and test on 2014–2015 (2006–2009 left out, see the v2.1 note). The test set is locked and scored once at G3. A random split would let the model learn from future shipments on the same lane, which is leakage (−10).

**Baselines first:**

| # | Model | Why |
|---|---|---|
| B0 | **"Arrives on the scheduled date"** (delay = 0, never late) | This is exactly how the client plans today. Everything must beat it. |
| B1 | Median delay per mode and lane from training data | Simple lookup a planner could do in Excel |
| B2 | Linear / logistic regression | Simple, explainable ML baseline (course) |
| M1 | Random Forest | Course model; handles mixed features well |
| M2 | XGBoost | Usually strongest on tabular data (course) |

Tuning with `GridSearchCV` / `RandomizedSearchCV` on the training side with time-ordered folds only (`TimeSeriesSplit`). The best pipeline is saved with `pickle`.

**Metrics:**

- Regression: **MAE in days** (primary), RMSE, and error on late shipments specifically.
- Classification: **recall at a fixed precision** (primary, as the brief suggests for this kind of problem), plus PR-AUC, F1 and the confusion matrix. **Never accuracy alone.**
- Probability calibration (reliability curve), because the optimizer uses these probabilities as risk.

The numeric KPI target (for example "catch at least X% of late shipments at Y% precision", or "beat the scheduled-date MAE by Z%") is fixed with our mentor at G1, after we measure B0 on our own split.

### 5.2 ML 2: Air-leg time and delay model (supporting model)

| | |
|---|---|
| **Data** | BTS On-Time Performance, 3 months of real US flights |
| **Target** | Actual elapsed flight time (minutes) and arrival delay |
| **Features** | distance, origin/destination airport, carrier, scheduled hour, weekday, month |
| **Split** | by date (last weeks held out) |
| **Baseline** | the airline's scheduled elapsed time |
| **Use** | gives realistic air-leg times and delay spread on the air edges of the network |

**Limit:** this data is US domestic flights. Using it on international lanes means extrapolating from it, and we say so.

### 5.3 Sea, road and rail leg times

- **Sea:** searoute distance ÷ vessel speed, plus port waiting time. Waiting time grows with PortWatch congestion at that port.
- **Road:** OSRM driving time on OpenStreetMap roads, plus border and loading time.
- **Rail:** rail distance ÷ average freight-train speed, plus terminal handling time.

All speeds and handling times are config values with their source written next to them.

## 6. Part B — Route and mode optimization

### 6.1 The network

- **Nodes:** factories, inland cities, ports, airports, rail terminals.
- **Edges:** one per (from, to, mode). Each edge has distance, transit time (from Part A), cost per kg, CO₂ per tonne-km, **capacity in tonnes per week**, and departure frequency (daily flights, weekly sailings).
- **Transfers:** switching mode at a hub (truck → ship) adds handling time and cost.

### 6.2 The decision

For a batch of shipments (each with origin, destination, weight, **ready date** and **deadline**), choose one route and mode chain per shipment.

### 6.3 How we solve it

1. For each shipment, generate candidate paths, for example: all-air, all-sea, road+sea+road, rail+sea+rail, road+air+road (k-shortest paths per mode combination).
2. Pick one path per shipment with a **mixed-integer program** (PuLP with the free HiGHS solver):
   - **Minimise:** freight cost + expected late penalty (from ML 1's late probability) + optional CO₂ price
   - **Subject to:**
     - every shipment gets exactly one path
     - total weight on each lane per week ≤ lane capacity
     - the path's risk-adjusted arrival (P80) ≤ deadline (hard), or lateness is penalised (soft); we report both settings
3. Weights between cost, time and CO₂ live in config, so the client can change priorities.

### 6.4 Baselines for routing

| Baseline | Meaning |
|---|---|
| **The mode actually used** in the data | How the client works today (mostly air) |
| **Rule of thumb** | "Air if the deadline is under N days, otherwise ocean" |
| **Cheapest-only** | Always the cheapest path, ignoring deadlines |

### 6.5 Routing metrics

- Total freight cost (USD and ₹)
- On-time rate, and total days late
- CO₂ (tonnes)
- Lane utilisation (%)
- Solve time

**Fair scoring:** routes are scored on held-out real outcomes where the data allows it. Where it does not (lanes nobody used), we say the number is an estimate.

## 7. Part C — Dynamic re-routing

We replay **real disruption events** from IMF PortWatch, for example a port closed by a storm, or the Red Sea crisis forcing ships around Africa:

1. An event hits: a port's capacity drops, or a sea lane's time goes up.
2. Shipments that have not yet passed the affected point are found.
3. The optimizer re-plans only those, starting from where each shipment is now.
4. We measure **days saved and late shipments avoided** vs keeping the old plan, plus the extra cost.

In the dashboard this is a button: "Apply disruption → Re-plan", with old vs new routes on a world map.

## 8. Explainability and responsible AI

- **Global:** SHAP importance for ML 1. We expect mode, lane, vendor terms and season to matter. If something like an ID column shows up near the top, we treat it as a leak and investigate.
- **Local:** a SHAP waterfall chart per shipment. For example: "predicted 6 days late: +3 because of the ocean leg, +2 because this lane is often late, +1 because of the rainy season".
- **Route explanation:** for each plan, show why one mode was chosen over the others (cost vs time vs risk table).
- **Fairness:** compare error and late rates across destination countries. If the model is systematically worse for some countries, poorer regions get worse service planning, and we report that.
- **Privacy:** the data has no personal information. Vendor names are public companies.
- **Limits stated openly:**
  - The shipment data is from 2006–2015 and from the medicine sector.
  - The air model comes from US domestic flights.
  - Rail and sea times rely on assumptions.
  - Results show the method works; they do not promise exact savings for another company.

## 9. MVP (what the panel sees live)

- **Streamlit dashboard:**
  1. Enter or pick a shipment (origin, destination, weight, deadline).
  2. See each option (air, sea, rail+sea, …) with predicted arrival, late risk, cost and CO₂.
  3. See the recommended plan on a world map (folium).
  4. "Apply disruption → Re-plan".
  5. KPI cards for a whole batch: cost saved, on-time %, CO₂.
- **FastAPI** (course Module 10):
  - `POST /predict-delay`: send shipment details, get expected delay and late probability.
  - `POST /plan`: send shipments, get routes back.
  - Both load the saved pipeline from `models/`.
- **pytest** (course Module 8):
  - the reloaded model gives identical predictions
  - the optimizer never breaks capacity or deadline rules
  - the API rejects bad input cleanly

## 10. Business impact (with stated assumptions)

We use **real cost numbers from the data itself**: freight cost per kg by mode, from the shipments where freight cost is a number.

```
shipments moved from air to sea/rail × kg × (air cost/kg − sea cost/kg)   → freight money saved
late shipments avoided × cost of one late delivery (stock-out cost)       → service value
tonne-km moved off air × (air CO₂ − sea CO₂ per tonne-km)                 → CO₂ saved
```

All assumptions (late-delivery cost, exchange rate, CO₂ factors, rail speed and cost) live in config and appear in a table in the report. We also show the **cost of a wrong call**:

- **The model says "on time" but the shipment is late:** a clinic runs out of medicine. This is the expensive error, so we tune for recall on late shipments.
- **The model says "late" but the shipment is on time:** we pay for air when sea was fine. We put a money figure on this one too.

## 11. Ready for the Week 4 change request

| Likely request | Why it is a small change for us |
|---|---|
| New constraint (carbon cap, banned port, max transfers, a new lane capacity) | Constraints are separate functions in the solver; limits come from config |
| Extra data (a new year of shipments, a rail dataset, weather) | Loading and features are separate modules; add a source and re-run the pipeline |
| Shifted metric ("optimise CO₂", "on-time % first") | Objective weights and metrics are config; every metric is already logged |

Each change is logged in `docs/change_log.md`: what was asked, impact estimate, what changed, and before/after numbers.

## 12. Code layout (plain Python files, no notebooks)

```
Capstone_project_2/
├── README.md                    ← setup, one-command rebuild, results, data credits, AI-assistance note
├── pyproject.toml, uv.lock      ← pinned environment (uv)
├── configs/config.yaml          ← paths, split years, hubs, speeds, costs, CO₂ factors, solver weights
├── scripts/
│   ├── download_data.py         ← fetch all free sources
│   ├── build_tables.py          ← raw → data/processed/*.csv
│   ├── run_eda.py               ← data quality report + figures → reports/figures/
│   ├── train_delay_model.py     ← baselines + models, saves models/delay_pipeline.pkl
│   ├── train_air_model.py
│   ├── evaluate.py              ← validation results; final test run once
│   └── plan_routes.py           ← run the optimizer on a batch, write results
├── src/freight_opt/
│   ├── data/          load.py, clean.py, quality_checks.py
│   ├── features/      shipment_features.py, network_features.py
│   ├── models/        baselines.py, train.py, predict.py, explain.py
│   ├── network/       build_graph.py, distances.py (searoute / OSRM / great-circle)
│   ├── optimize/      candidate_paths.py, solver.py, replan.py
│   └── evaluate/      metrics.py, impact.py, plots.py
├── app/streamlit_app.py
├── api/main.py
├── tests/
├── ml_pipeline/PIPELINE.md      ← step checklist and gate approvals
├── reports/figures/             ← every chart as PNG
└── docs/
    ├── project_plan.md          ← this file
    ├── data_quality_report.md
    ├── model_card.md
    ├── report.md
    └── change_log.md
```

## 13. Data-cleaning checklist (course method)

Before/after counts for every step go into `data_quality_report.md`.

1. **Wrong types:** dates stored as text, including values like "Date Not Captured"; weight and freight stored as text.
2. **Text inside number columns:** "See ASN-…" and "Weight Captured Separately" become missing values, keeping a flag column. Where an ASN reference points to another row, we recover the value from that row.
3. **Spelling and format:** country names, factory names, mode labels.
4. **Missing values:** the 360 blank modes, missing weights and missing dates. Numbers are filled with the median and categories with the mode, **fitted on training data only**. KNNImputer is the advanced option. Missing rows are never silently dropped.
5. **Impossible values:** negative or zero weight, delivery before the order date.
6. **Duplicates:** repeated shipment lines.
7. **Outliers:** boxplots and the IQR rule on weight, value and delay. We flag rather than delete, because a 90-day delay can be real.
8. **Skewness:** weight, value and freight cost are right-skewed, so we use `log1p`.
9. **Multicollinearity:** correlation heatmap, then drop one of each pair above 0.7 for the linear models (for example, unit price vs pack price).
10. **Cardinality:** columns like PQ #, PO #, ASN # and item description are near-unique, so they are dropped as features. Rare factories are grouped into "Other".
11. **Class imbalance (11.5% late):** class weights first. Oversampling, if we use it, is done **inside training folds only**, never before the split.

## 14. Team of 3 — roles

Every member commits their own work from their own GitHub account. The rubric checks balanced contribution in Git, and each person answers for their own code at G3.

| Member | Role | Owns |
|---|---|---|
| **You** | Data & ML lead | download/build scripts, cleaning, EDA, ML 1 + ML 2, SHAP, model card |
| **Member 2** | Network & optimization lead | hubs and edges, distances (searoute / OSRM), candidate paths, solver, re-routing |
| **Member 3** | Product & MLOps lead | API, dashboard, tests, README, impact calculator, task board, change log |

## 15. Seven-week plan

| Week | Stage | You (Data & ML) | Member 2 (Optimization) | Member 3 (Product) | Rubric criteria |
|---|---|---|---|---|---|
| 1 | Onboard | download + build `shipments.csv` | hub list, `nodes.csv` | repo, task board, env, README skeleton | 7, 12 |
| 2 | **G1** | data profile, B0/B1 baselines measured | `edges.csv`, first distances | charter slides from this plan | 1, 12 |
| 3 | Build | cleaning, EDA, data quality report, feature pipeline | candidate paths, first solver run | API skeleton, tests for data checks | 2, 3 |
| 4 | **G2** | B2 + RF + XGBoost on the same split | solver vs "mode actually used" | impact calculator v1; **log the change request** | 2, 3, 4 |
| 5 | Iterate | tuning, SHAP, ML 2 air model, **peer review** | capacity + deadlines, re-routing on PortWatch events | dashboard with map | 4, 6, 7 |
| 6 | Ship | **final test, run once**, model card | final routing results | API + dashboard load the saved model; README tested on a clean clone | 5, 8, 9, 10 |
| 7 | **G3 pitch** | explain the model and its limits | explain the routing and its savings | run the live demo | 11, 12 |

## 16. Deduction checklist

| Risk | How we avoid it |
|---|---|
| Data leakage (−10) | Time split; no post-dispatch columns; lane/vendor history computed on training rows with a cut-off; imputers and encoders fitted on train only; oversampling only inside training folds |
| No baseline (−8) | "Scheduled date" and lane-median baselines for ML; "mode actually used" and rule-of-thumb baselines for routing, all measured first |
| Accuracy-only on imbalanced data (−5) | 11.5% late, so recall at fixed precision, PR-AUC, F1 and the confusion matrix |
| Not reproducible (−5) | `uv` pinned environment, fixed seeds, download + build scripts, README tested on a clean clone |
| Can't explain own code (up to −15) | Plain code with comments explaining *why*; each member owns and presents their modules |
| Uncredited reuse | All data sources cited with licences; AI assistance acknowledged in the README |

## 17. Questions for our mentor at G1

1. Is the USAID medicine shipment data acceptable as the main dataset, given it is 2006–2015?
2. Are rail times based on stated assumptions acceptable, given no free rail transit data exists?
3. Headline KPI: **freight cost saved**, **on-time %**, or **late shipments caught**?
4. Are deadlines hard (never late) or soft (late allowed with a penalty)?
5. Which business assumptions should we use: cost of a late delivery, exchange rate, CO₂ price?
6. Is Streamlit + FastAPI enough for the MVP, or is a public cloud URL expected?
