# ML Pipeline — Intelligent Route Optimization Platform

Tracks the 16 pipeline steps, their results, and every gate approval. Read this first in any new session.

## Status

| # | Step | Status | Result (one line) |
|---|---|---|---|
| 1 | Data inspection | done | 10,324 shipments x 43 columns, 2006-05 to 2015-12; 0 exact duplicates; 1 leakage suspect + 4 known post-outcome columns |
| 2 | EDA | done | 12 figures (below); air = 59% of shipments at ~6x ocean cost/kg; 11.5% late; regime change in 2010 |
| 3 | Define the prediction problem | approved-gate | contract below; target is_late, PR-AUC, all years, chronological split |
| 4 | Data cleaning | done | 2,319 weights + 2,340 freight costs recovered from referenced rows; 360 missing modes -> 'Unknown'; outliers flagged not deleted; see docs/data_quality_report.md |
| 5 | Data engineering | done | effective origin (RDC vs factory country), lane, schedule month/quarter/weekday, planning lead days (PQ/PO -> scheduled), value per kg |
| 6 | Train / validation / test split | done | guard.split by scheduled date: train 6,507 (2006-12, 9.3% late), val 1,272 (2013, 17.9%), test 2,545 (2014-15, 14.0%, frozen) |
| 7 | Feature engineering | done | 9 numeric, 11 low-cardinality, 6 high-cardinality, 4 flag features; banned list enforced in code |
| 8 | Preprocessing | done | one sklearn Pipeline: median impute + missing flags, signed log1p, one-hot (rare grouped), target encoding (cross-fitted), scaling for linear models |
| 9 | Baseline model | done | 'never late' PR-AUC 0.18; mode x destination lookup 0.28 |
| 10 | Model training | done | logistic, random forest, XGBoost on the same train split; runs logged in reports/model_runs.csv |
| 11 | Hyperparameter tuning | done | RandomizedSearchCV, TimeSeriesSplit(4) on train only, scoring average_precision |
| 12 | Model evaluation | done | best = logistic regression, val PR-AUC 0.34 (ROC-AUC 0.75); delay-days regression does NOT beat 'on time' (MAE 17.3 vs 13.6); air-leg model MAE 9.2 vs schedule 11.7 min |
| 13 | Error analysis | done | validation: accuracy 82% strict / 59% balanced vs 82% "always on time"; works for Direct Drop (5.1x lift), fails for From RDC, Truck, Zimbabwe, Zambia (~1x); top drivers line value, weight measured, first-line drug |
| 14 | Final test | todo | |
| 15 | Deployment | todo | |
| 16 | Monitoring + retraining plan | todo | |

Not ML, done outside the gates (no model fitting): multimodal network (34 hubs, 409 lanes) and the
route optimizer with baselines and port-closure re-planning — see `scripts/build_network.py`, `scripts/plan_routes.py`.

## Step 1 — Data inspection (findings)

- Source: USAID Supply Chain Shipment Pricing Data (CC BY-ND 4.0), official file via the Internet Archive.
- 10,324 rows; scheduled delivery dates 2006-05-02 to 2015-12-31; no exact duplicate rows.
- All 88 factories mapped to a city/country by `configs/manufacturing_sites.csv` (manual lookup; 16 factories, covering 127 shipments, marked low confidence).
- Text inside number columns: 38% of weight cells and 40% of freight-cost cells are text ("Weight Captured Separately", "See ASN-...", "Freight Included in Commodity Cost").
- 56% of PO dates are not dates ("N/A - From RDC" for 52% of rows, "Date Not Captured").
- **Leakage suspects:**
  - `delivered_to_client_date`, `delivery_recorded_date` — recorded after the outcome; they *are* the answer.
  - `freight_cost_usd`, `line_item_insurance_usd` — billed after shipping; not known at booking.
  - `asn_dn` — shipment notice number, issued at dispatch.
  - `id` — follows time order; strongest correlation with is_late (0.27). A row number must never be a feature.
  - `pq_first_sent_to_client_date_note` (flagged by the guard, 99% purity) — "Pre-PQ Process" only exists in 2006-2009, when almost nothing was late. It encodes the era, not the shipment. Dropped.

## Step 2 — EDA (findings and hypotheses)

- Air carries 59% of shipments; ocean only 371 (3.6%). Ocean has the highest late rate (18%).
- Median freight cost: air $10.02/kg, truck $2.50/kg, ocean $1.68/kg (5,963 usable rows) — air is ~6x ocean.
- 11.5% of shipments are late; when late, the median delay is 12 days (ocean 31). Delay is right-skewed.
- **Regime change:** 2006-2009 late rate 0-4%; 2010-2015 late rate 8-24%. Most likely a process or recording change.
- Late rate by lane ranges 1% (India -> Vietnam) to 35% (India -> Congo DRC) among the busiest 12 lanes — all from India.
- **52% of shipments are "From RDC"**: shipped from a regional warehouse, so the factory is not the shipping origin. Lane features for these rows must use the destination only.
- US flights: elapsed time vs distance correlation 0.96; 20% arrive >15 min late; airline schedule off by 12 min on average.

## Step 3 — Prediction contract (approved at Gate A)

| | |
|---|---|
| **Primary target** | `is_late` = delivered after the scheduled delivery date (binary, 11.5% positive overall) |
| **Secondary target** | `delay_days` = delivered − scheduled, in days (regression; negative = early) |
| **Prediction unit** | one shipment line |
| **Prediction time** | at booking: mode, origin, destination, product, quantity, weight, vendor terms, scheduled date known |
| **Population** | all shipments, scheduled 2006-05-02 to 2015-12-31 (user decision 2026-12-22; the 2006-2009 low-late regime stays in training — validation on 2013 will show whether it hurts) |
| **Inputs allowed** | shipment_mode, fulfill_via, vendor_inco_term, country, origin_country, origin_hub, managed_by, product_group, sub_classification, dosage_form, first_line_designation, line_item_quantity, line_item_value, weight (cleaned, with a "weight missing" flag), unit/pack price, scheduled month / weekday, lane & vendor late-rate history computed from earlier training rows only |
| **Inputs banned** | delivered_to_client_date, delivery_recorded_date, freight_cost_usd, line_item_insurance_usd, asn_dn, pq, po_so, id, project_code, item_description, *_note columns of the delivery dates, pq_first_sent_to_client_date_note |
| **Split** | chronological on scheduled_delivery_date via `guard.split(time_col=...)`: train 2006-2012 (6,507), validation 2013 (1,272), test 2014-2015 (2,545, touched once) |
| **Objective** | catch late shipments early so the planner can pick a safer route or mode |
| **Primary metric** | PR-AUC (average precision) on validation |
| **Secondary metrics** | recall at precision >= 0.5; F1; confusion matrix; calibration curve. Regression: MAE in days vs the "arrives on the scheduled date" baseline |
| **Baselines** | (a) "never late" / delay = 0 — exactly today's planning assumption; (b) late rate per mode x destination from training rows; (c) logistic regression (class_weight=balanced) |
| **Candidates** | XGBoost with early stopping (medium tabular data); random forest |
| **Constraints** | no random split; no fitting on test; no accuracy-only reporting; resampling only inside training data |

Supporting model (air legs, BTS flights): target actual elapsed minutes; baseline = scheduled elapsed time;
split by flight date (last 4 weeks = test); metric MAE in minutes.

**Decisions at Gate A:**
1. Years: **all years 2006-2015** — decided by the user 2026-12-22 (recommendation was 2010+; risk noted: the model may under-predict lateness because 2006-2009 was almost never late).
2. Primary target: **`is_late`**, scored with PR-AUC — approved by the user 2026-12-22. `delay_days` (MAE) is the secondary model.
3. Pace after Gate A: user chose "run through, stop before the final test" (2026-12-22). The run pauses after step 12 (validation results), before the one-time final test.

## Steps 4-8 — decisions

- Cleaning never learns statistics from the data; all imputation/encoding happens inside the model Pipeline, fitted on train only.
- IQR outlier flags are report-only: their limits use all rows, so as features they would leak test information.
- Planning lead (`days_pq_to_scheduled`) is missing for all 2006-2009 rows ("Pre-PQ Process"), so its missing flag partly marks the old era. Validation (2013) shows whether that hurts.
- Train is 9.3% late vs 17.9% in validation: the 2006-2009 low-late years (kept by user decision) pull the base rate down. Probabilities will need calibration before the optimizer uses them.

Model rationale:
- traits: binary, 10,324 rows (medium tabular), minority 11.5%, has_datetime, no groups, high-cardinality categoricals (vendor, lane, country, site, molecule, brand)
- baseline: "never late" dummy (today's planning assumption) + late rate per mode x destination from train + logistic regression (class_weight=balanced)
- candidates: XGBoost with shallow trees and scale_pos_weight; random forest (balanced_subsample)
- ruled out: neural nets (6.5k training rows of tabular data); k-NN / SVM (mixed types, high-cardinality); random split and k-fold (temporal data -> chronological split + TimeSeriesSplit); one-hot on high-cardinality columns (target encoding instead); SMOTE (class weights first)
- metric: PR-AUC primary; recall at precision >= 0.5, F1, calibration secondary; delay_days regression: MAE in days vs the zero-delay baseline

## Steps 9-12 — results on 2013 validation (test set not touched)

| Model | PR-AUC | ROC-AUC | Recall at precision >= 0.5 |
|---|---:|---:|---:|
| B0 never late (today's assumption) | 0.18 | 0.50 | 0% |
| B1 mode x destination late rate | 0.28 | 0.64 | 0% |
| **B2 logistic regression (selected)** | **0.34** | **0.75** | 8% |
| M1 random forest | 0.31 | 0.73 | 3% |
| M2 XGBoost | 0.31 | 0.73 | 0% |

- The models beat both baselines at *ranking* risk (about 1.9x the base rate), but confident alarms are rare: at precision >= 0.5 only 8% of late shipments are caught. Booking data only partly explains lateness.
- Simpler beat complex: logistic regression edges out XGBoost and random forest. Gradient boosting was the expected winner (playbook default); on this data it is not.
- Training-window experiment (reports/experiment_train_years.csv): training on 2010-2012 only gives PR-AUC 0.32 (logistic) vs 0.34 with all years, so the user's choice to keep all years is supported by the evidence.
- Calibration: raw scores average 46% vs an actual 18% (balanced class weights). The optimizer applies the prior correction p = s / (s + (1 - s) * w) before using them.
- Delay in days (secondary): XGBoost MAE 17.3 days vs 13.6 for "arrives on the scheduled date" — the regression model is worse than the baseline and is **not used**. Reported, not hidden.
- Air legs (ML 2, BTS flights, separate frozen test set in ml_pipeline/air/): gradient boosting MAE 9.2 min vs 11.7 for the airline schedule (21% better).
- ML in the optimizer: planning with the model's expected delays raises on-time share vs planning on base times (e.g. 58.2% -> 61.8% at a 21-day window, +$5k) — modest, consistent with a moderate model.

Pausing here, before step 13-14, as the user asked: the final test runs once, only after the user has seen these validation results.

## Gates

- Gate A: approved 2026-12-22
- Override: Gate B - user approved skipping to training 2026-12-22 - reason: user asked to run cleaning, features, baselines, models, tuning and validation evaluation without stopping, pausing before the final test

## Figures

- Figure 01_missingness.png: 12 of 43 columns have missing values; worst is scheduled_delivery_date_note at 100.0%.
- Figure 02_target_balance.png: is_late=0 is 88.5% of 10,324 rows, so a majority-class dummy scores 88.5%; the minority share is 11.5%.
- Figure 02_distributions.png: Histograms of 10 numeric features; 6 are strongly skewed (unit_of_measure_per_pack, line_item_quantity, line_item_value, pack_price, unit_price), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with is_late: id (0.27); anything above 0.95 is a leakage suspect.
- Figure 02_temporal_coverage.png: scheduled_delivery_date spans 2006-05-02 to 2015-12-31 over 115 months; a chronological split must hold out the latest period.
- Figure 02_mode_usage_and_late_rate.png: Air carries 59% of all shipments while Ocean carries only 371; the highest late rate is 'Ocean' at 18%. Mode is clearly a key feature, and the heavy use of air is the cost the optimizer can attack.
- Figure 02_delay_days_when_late.png: When a shipment is late, the median delay is 12 days overall (Air 11, Truck 12, Ocean 31). Delays are right-skewed with a long tail, so MAE (not RMSE) and a log transform are the sensible choices.
- Figure 02_late_rate_by_year.png: The late rate moves from 0% to 12% across the years, with a range of 0%-24%. Because behaviour changes over time, we must split by date (train on the past, test on the latest years) - a random split would hide this drift.
- Figure 02_text_inside_numeric_columns.png: 38% of weight and 40% of freight-cost cells are text (most common: 'Freight Included in Co...'), and 56% of PO dates are not real dates. Step 4 must convert these to missing values with a flag, and recover values that point to another shipment's ASN.
- Figure 02_freight_cost_per_kg_by_mode.png: Median freight cost is $10.02/kg by Air vs $1.68/kg by Ocean and $2.50/kg by Truck (n=5,963 usable rows). Air costs about 6x ocean per kg: moving even some shipments off air is where the money is. These medians (train years only) will calibrate the optimizer costs.
- Figure 02_late_rate_by_lane.png: Late rates differ a lot between lanes: from 1% to 35% among the busiest 12. A lane's history is a useful feature, but it must be computed from training years only or it leaks the answer.
- Figure 02_flights_time_vs_distance_and_delay.png: Flight time follows distance almost linearly (correlation 0.96); 20% of 1,626,052 flights arrived more than 15 min late and 1.7% were cancelled. The airline's own schedule is off by 12 min on average - that schedule is the baseline the air model must beat.
- Figure 04_cleaning_recovered_values.png: Following 'See DN/ASN (ID#:...)' references to the shipment that holds the value raised usable weights from 62% to 84% of rows and freight costs from 60% to 83%. The rest is genuinely missing ('Weight Captured Separately', 'Freight Included in Commodity Cost') and is filled inside the model pipeline from training rows only.
- Figure 04_split_sizes_and_late_rate.png: Train (6,507 rows, 2006-2012) is 9% late, validation (1,272, 2013) 18%, test (2,545) 14%. Train is much less late than the later years because it includes 2006-2009 - the model must be judged on validation, and probability calibration matters.
- Figure 12_pr_curves_validation.png: Best model: B2 logistic regression with PR-AUC 0.34 vs 0.18 for 'never late' and 0.28 for the mode x destination lookup. At precision >= 0.5 it catches 8% of 2013's late shipments.
- Figure 12_confusion_matrix_validation.png: At threshold 0.93 the model flags 36 shipments: 18 really were late and 18 were false alarms; 210 late shipments were missed. Missed late shipments mean stock-outs, false alarms mean paying for a faster mode - the threshold trades one for the other.
- Figure 12_calibration_validation.png: Average predicted late chance is 46% vs an actual 18% in 2013. Scores rank shipments well but are not literal probabilities (class weights and the low-late 2006-2009 training years shift them), so the optimizer must use calibrated values.
- Figure 12_delay_days_mae_validation.png: Predicting the delay in days: 'arrives on the scheduled date' is off by 13.6 days on average, XGBoost by 17.3. On the shipments that really were late, the error is 30.0 days for the baseline vs 36.5 for the model.
- Figure 12_air_leg_time_mae.png: The airline's own schedule is off by 11.7 min on average; gradient boosting is off by 9.2 min (21% better), using route, airline, hour and day. 90% of residuals fall within 19 min, which sets the air-leg time buffer for the optimizer.
- Figure 13_accuracy_vs_recall_validation.png: Guessing 'on time' for every shipment is 82% accurate yet catches 0 late shipments. At a balanced threshold the model is 59% accurate but catches 89% of late shipments (203 of 228), with 495 false alarms. Accuracy is reported, but recall/precision decide.
- Figure 13_error_by_slice_validation.png: The model is weakest for country=Zimbabwe (lift 0.8x, n=81) and strongest for country=Cameroon (lift 5.3x, n=40). Slices near 1x are where planners should not rely on the risk score.
- Figure 13_feature_importance_validation.png: The three biggest drivers are line_item_value, weight_source_measured, first_line_designation_False. Red bars raise the late risk, blue lower it. For a linear model these contributions are exact SHAP values, so the same numbers explain single shipments in the dashboard.
