# Retraining and monitoring plan

How the models are kept useful after the project ships (pipeline step 16).

## How to retrain

| When | Command |
|---|---|
| Settings, features or model code changed | `uv run python scripts/run_all.py --retrain` (about 2 minutes), or the **Retrain now** button in dashboard tab 4 |
| New raw data (e.g. a new year of shipments) | `uv run python scripts/run_all.py` (rebuilds everything from download) |

Every training run is appended to `reports/model_runs_history.csv` with its validation scores, so a change
that makes the model worse is visible immediately.

## The rule about the test set

- Retraining and comparing on the **2013 validation** year can happen as often as needed.
- The **2014–2015 test set is scored once** (`scripts/final_test.py`). That first score is the one reported.
- After the final test, retraining is still allowed (for example to use more data in production), but no
  model change may be justified by looking at the test score. A genuinely new test needs new data that
  the model has never seen (for example shipments from a later year), agreed with the mentor and
  recorded in `ml_pipeline/PIPELINE.md` as an override line.

## What to watch (monitoring)

| Signal | Why | Trigger for retraining |
|---|---|---|
| Share of shipments by mode, destination, vendor | the model learned 2006–2013 patterns; a new mix means drift | any category's share moves by more than 10 percentage points |
| Average predicted late chance vs actual late rate (monthly) | calibration drifts first | gap larger than 5 percentage points for 2 months |
| PR-AUC on the last 3 months of delivered shipments | the headline quality measure | drops below 0.28 (the simple lookup baseline) |
| Flight-time MAE vs airline schedule | air-leg estimates feed the optimizer | model no longer beats the schedule |
| Optimizer: share of plans that arrived late | the business outcome | above the agreed on-time target |

Retraining always reuses this same pipeline from step 1 (data → cleaning → split → training → validation),
so a retrained model goes through the same leakage checks and baselines as the original.
