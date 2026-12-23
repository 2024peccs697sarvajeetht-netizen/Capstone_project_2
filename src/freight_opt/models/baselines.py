"""Simple baselines every model must beat.
Owner: Member 1 (Data & ML).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class GroupRateClassifier(BaseEstimator, ClassifierMixin):
    """Late rate of the shipment's group (e.g. mode x destination) in the training rows.

    This is what a planner could do in Excel. Rare groups are pulled towards the overall rate
    (`smoothing` pseudo-rows), unseen groups get the overall rate.
    """

    def __init__(self, keys=("shipment_mode", "country"), smoothing=20.0):
        self.keys = keys
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.array([0, 1])
        self.prior_ = float(y.mean())
        g = y.groupby([X[k] for k in self.keys]).agg(["sum", "count"])
        self.rates_ = ((g["sum"] + self.smoothing * self.prior_) / (g["count"] + self.smoothing)).to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame):
        keys = zip(*(X[k] for k in self.keys))
        p = np.array([self.rates_.get(k, self.prior_) for k in keys])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
