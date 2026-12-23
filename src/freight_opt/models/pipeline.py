"""Steps 7-8 - preprocessing wrapped together with the model in one scikit-learn Pipeline.

Because imputers, encoders and scalers sit inside the Pipeline, `fit` only ever sees training rows
and the saved model applies exactly the same transformations at prediction time.
Owner: Member 1 (Data & ML).
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from freight_opt.features.shipment_features import FLAGS, HIGH_CARD, LOW_CARD, NUMERIC


def signed_log1p(x):
    """log1p that keeps the sign - money, weights and day counts are right-skewed."""
    return np.sign(x) * np.log1p(np.abs(x))


def preprocessor(task: str = "binary", scale: bool = False) -> ColumnTransformer:
    """task: 'binary' for is_late, 'continuous' for delay_days (changes the target encoder)."""
    numeric_steps = [SimpleImputer(strategy="median", add_indicator=True),
                     FunctionTransformer(signed_log1p, feature_names_out="one-to-one")]
    if scale:  # linear models need comparable scales; trees do not care
        numeric_steps.append(StandardScaler())
    high_card = [TargetEncoder(target_type=task, random_state=42)]  # cross-fitted on train rows
    if scale:
        high_card.append(StandardScaler())
    return ColumnTransformer([
        ("num", make_pipeline(*numeric_steps), NUMERIC),
        ("low", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                            sparse_output=False)), LOW_CARD),
        ("high", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), *high_card), HIGH_CARD),
        ("flags", SimpleImputer(strategy="constant", fill_value=0), FLAGS),
    ], verbose_feature_names_out=False)


def make_model(estimator, task: str = "binary", scale: bool = False) -> Pipeline:
    return Pipeline([("prep", preprocessor(task, scale)), ("model", estimator)])
