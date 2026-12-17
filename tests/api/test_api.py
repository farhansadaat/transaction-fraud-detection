"""API tests: validation, single and batch scoring, health, and latency header."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fraud.api.main import create_app
from fraud.api.schemas import EXAMPLE_TRANSACTION
from fraud.models.bundle import ModelBundle
from fraud.models.bundle import Prediction as BundlePrediction
from tests.conftest import TrainedModel


@pytest.fixture
def client(trained: TrainedModel) -> Iterator[TestClient]:
    with TestClient(create_app(trained.model_dir)) as c:
        yield c


def _txn(**overrides: Any) -> dict[str, Any]:
    return {**EXAMPLE_TRANSACTION, **overrides}


def test_health_ok(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert 0 < body["threshold"] < 1


def test_health_unavailable_without_model(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "missing")) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=_txn()).status_code == 503


def test_predict_single(client: TestClient) -> None:
    r = client.post("/predict", json=_txn())
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == EXAMPLE_TRANSACTION["TransactionID"]
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"flag", "approve"}
    assert body["decision"] == (
        "flag" if body["fraud_probability"] >= body["threshold"] else "approve"
    )
    assert len(body["top_features"]) == 5
    assert float(r.headers["X-Process-Time-Ms"]) > 0


def test_transaction_id_is_optional(client: TestClient) -> None:
    body = {k: v for k, v in EXAMPLE_TRANSACTION.items() if k != "TransactionID"}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert r.json()["transaction_id"] is None


def test_api_matches_direct_bundle_prediction(client: TestClient, trained: TrainedModel) -> None:
    """The HTTP layer must not change the model's output."""
    from fraud.api.main import transactions_to_frame
    from fraud.api.schemas import Transaction

    direct: BundlePrediction = ModelBundle.load(trained.model_dir).predict(
        transactions_to_frame([Transaction.model_validate(_txn())])
    )[0]
    via_api = client.post("/predict", json=_txn()).json()
    assert via_api["fraud_probability"] == pytest.approx(direct.fraud_probability)


def test_predict_batch(client: TestClient) -> None:
    txns = [_txn(TransactionID=i, Amount=10.0 * (i + 1)) for i in range(3)]
    r = client.post("/predict/batch", json={"transactions": txns})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["transaction_id"] for p in preds] == [0, 1, 2]


@pytest.mark.parametrize(
    "bad",
    [
        _txn(Amount=-5),  # amount must be non-negative
        _txn(Time=-1),  # time must be non-negative
        _txn(V3=1e30),  # absurd PCA component
        _txn(V4="abc"),  # wrong type
        _txn(unexpected_field=1),  # typos are rejected, not silently ignored
        {k: v for k, v in EXAMPLE_TRANSACTION.items() if k != "V14"},  # required
    ],
)
def test_invalid_input_rejected(client: TestClient, bad: dict[str, Any]) -> None:
    assert client.post("/predict", json=bad).status_code == 422


def test_batch_limits(client: TestClient) -> None:
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    too_many = {"transactions": [_txn()] * 1_001}
    assert client.post("/predict/batch", json=too_many).status_code == 422
