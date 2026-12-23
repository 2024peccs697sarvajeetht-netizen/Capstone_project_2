"""Explain one prediction: which features pushed this shipment's late risk up or down.

For a linear model, contribution = coefficient x (value - training average), measured in log-odds.
These are exactly the SHAP values of the model, so global and local explanations agree.
Owner: Member 1 (Data & ML).
"""
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from freight_opt.config import path
from freight_opt.features.shipment_features import feature_columns


@lru_cache(maxsize=1)
def _model_and_baseline():
    with open(path("models") / "delay_model.pkl", "rb") as f:
        model = pickle.load(f)
    train = pd.read_parquet(path("processed") / "split_train.parquet")
    prep = model.named_steps["prep"]
    return model, prep.transform(train[feature_columns()]).mean(axis=0), prep.get_feature_names_out()


def contributions(rows: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """Top contributions for the first row of `rows` (feature columns as in feature_columns())."""
    model, mean, names = _model_and_baseline()
    if not hasattr(model.named_steps["model"], "coef_"):
        raise TypeError("contributions() needs a linear model")
    coef = model.named_steps["model"].coef_[0]
    x = model.named_steps["prep"].transform(rows[feature_columns()])[0]
    c = pd.DataFrame({"feature": names, "value": x, "contribution": (x - mean) * coef})
    c = c.loc[c["contribution"].abs().sort_values(ascending=False).index].head(top)
    c["effect"] = np.where(c["contribution"] > 0, "raises risk", "lowers risk")
    return c.reset_index(drop=True)
