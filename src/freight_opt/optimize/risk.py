"""Where ML meets optimization: turn the delay model into extra days on each candidate route.

For every shipment we ask the delay model "what if this went by air / by sea / by road?" by changing
only the shipment_mode feature. The late chance for that mode, times the typical delay of a late
shipment on that mode (from training rows), becomes the route's expected extra days.

The classifier was trained with balanced class weights, which inflates its scores. We undo that with
the standard prior correction  p = s / (s + (1 - s) * w),  w = on-time rows / late rows in training.
Owner: Member 2 (Network & optimization), using Member 1's model.
"""
import pickle

import pandas as pd

from freight_opt.config import path
from freight_opt.features.shipment_features import TARGET, TARGET_DAYS, feature_columns

DATA_MODE = {"air": "Air", "sea": "Ocean", "rail": "Truck", "road": "Truck"}


class DelayRisk:
    def __init__(self):
        with open(path("models") / "delay_model.pkl", "rb") as f:
            self.model = pickle.load(f)
        train = pd.read_parquet(path("processed") / "split_train.parquet")
        self.weight = float((train[TARGET] == 0).sum() / (train[TARGET] == 1).sum())
        late = train[train[TARGET] == 1]
        self.late_days = late.groupby("shipment_mode")[TARGET_DAYS].median().to_dict()
        self.features = feature_columns()
        self.shipments = pd.read_csv(path("processed") / "shipments.csv", low_memory=False).set_index("id")

    def late_chance(self, shipment_ids, data_mode: str) -> pd.Series:
        rows = self.shipments.loc[list(shipment_ids), self.features].copy()
        rows["shipment_mode"] = data_mode
        s = self.model.predict_proba(rows)[:, 1]
        p = s / (s + (1 - s) * self.weight)
        return pd.Series(p, index=rows.index)

    def extra_days(self, candidates: dict) -> dict:
        """{(shipment_id, route_label): expected extra days} for every candidate route."""
        ids = list(candidates)
        chance = {m: self.late_chance(ids, dm) for m, dm in DATA_MODE.items()}
        out = {}
        for sid, routes in candidates.items():
            for r in routes:
                dm = DATA_MODE[r.main_mode]
                out[(sid, r.label)] = float(chance[r.main_mode][sid] * self.late_days.get(dm, 0.0))
        return out
