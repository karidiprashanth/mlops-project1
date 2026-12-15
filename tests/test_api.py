import sys
from pathlib import Path

if not __package__:
    # Direct execution ("python tests/test_api.py" / IDE Run button) puts
    # tests/ on sys.path instead of the project root. Under pytest this is a
    # no-op, since __package__ is "tests".
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.app import app, model


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json() == {"status": "ok"}


def test_predict_single_row(client):
    r = client.post("/predict", json={"features": [[5.1, 3.5, 1.4, 0.2]]})
    assert r.status_code == 200
    preds = r.get_json()["predictions"]
    assert len(preds) == 1
    assert all(isinstance(p, int) for p in preds)


def test_predict_batch_keeps_row_order(client):
    rows = [[5.1, 3.5, 1.4, 0.2], [6.2, 3.4, 5.4, 2.3]]
    batch = client.post("/predict", json={"features": rows}).get_json()["predictions"]
    singles = [
        client.post("/predict", json={"features": [row]}).get_json()["predictions"][0]
        for row in rows
    ]
    assert batch == singles


@pytest.mark.parametrize(
    "payload",
    [
        {"rows": []},                              # "features" key missing
        {},                                        # empty body
        {"features": None},                        # null features
        {"features": [[1.0, 2.0, 3.0]]},           # too few values for a row
        {"features": [["a", "b", "c", "d"]]},      # non-numeric values
    ],
    ids=["missing-key", "empty-body", "null-features", "short-row", "non-numeric"],
)
def test_predict_rejects_bad_input(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_predict_rejects_non_json_body(client):
    r = client.post("/predict", data="not json", content_type="text/plain")
    assert r.status_code == 400


# --- known endpoint bugs: these should pass once app.predict is fixed ---

@pytest.mark.xfail(
    reason="empty feature list reaches model.predict and raises 500 instead of 400",
    strict=True,
)
def test_predict_empty_feature_list_is_rejected(client):
    r = client.post("/predict", json={"features": []})
    assert r.status_code == 400


@pytest.mark.xfail(
    reason="reshape(-1, n) silently folds a malformed row into several rows",
    strict=True,
)
def test_predict_rejects_row_with_too_many_values(client):
    n = model.n_features_in_
    r = client.post("/predict", json={"features": [[1.0] * (2 * n)]})
    assert r.status_code == 400


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
