"""API checks: the saved model loads and answers, bad input is rejected cleanly.
Skipped when the models or data have not been built yet. Owner: Member 3 (Product & MLOps).
"""
import pickle
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "delay_model.pkl").exists()
                                or not (ROOT / "data" / "processed" / "edges.csv").exists(),
                                reason="run the training and network scripts first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


SHIPMENT = {"country": "Nigeria", "origin_country": "India", "weight_kg": 1200,
            "line_item_value": 45000, "scheduled_delivery_date": "2013-06-15"}


def test_predict_delay_returns_a_chance_per_mode(client):
    r = client.post("/predict-delay", json=SHIPMENT)
    assert r.status_code == 200
    chances = r.json()["late_chance_by_mode"]
    assert set(chances) == {"Air", "Ocean", "Truck", "Air Charter"}
    assert all(0 <= p <= 1 for p in chances.values())


def test_bad_weight_is_rejected(client):
    r = client.post("/predict-delay", json=SHIPMENT | {"weight_kg": -5})
    assert r.status_code == 422


def test_plan_returns_one_route_per_shipment(client):
    items = [{"shipment_id": i, "origin_hub": "HYD", "dest_hub": "LOS", "weight_kg": 800,
              "ready_date": "2013-05-01", "deadline": "2013-06-15"} for i in (1, 2)]
    r = client.post("/plan", json=items)
    assert r.status_code == 200
    assert [x["shipment_id"] for x in r.json()["routes"]] == [1, 2]


def test_unknown_hub_is_rejected(client):
    items = [{"shipment_id": 1, "origin_hub": "XXX", "dest_hub": "LOS", "weight_kg": 800,
              "ready_date": "2013-05-01", "deadline": "2013-06-15"}]
    assert client.post("/plan", json=items).status_code == 422


def test_reloaded_model_gives_identical_predictions():
    from freight_opt.features.shipment_features import feature_columns
    with open(ROOT / "models" / "delay_model.pkl", "rb") as f:
        model = pickle.load(f)
    rows = pd.read_parquet(ROOT / "data" / "processed" / "split_val.parquet").head(50)[feature_columns()]
    first = model.predict_proba(rows)[:, 1]
    again = pickle.loads(pickle.dumps(model)).predict_proba(rows)[:, 1]
    assert (first == again).all()
