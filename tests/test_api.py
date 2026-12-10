import pytest
from fastapi.testclient import TestClient

from earlyalert.api import EXAMPLE


@pytest.fixture(scope="module")
def client(trained, monkeypatch_module):
    monkeypatch_module.setenv("EARLYALERT_MODEL_PATH", str(trained["model_path"]))
    from earlyalert.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_example(client):
    r = client.post("/predict", json={"students": [EXAMPLE]})
    assert r.status_code == 200
    body = r.json()[0]
    assert body["student_id"] == EXAMPLE["student_id"]
    assert 0 <= body["risk_score"] <= 1
    assert body["risk_level"] in {"High", "Medium", "Low"}
    # an inactive learner who missed the first assessment should be flagged
    assert body["at_risk"] is True


def test_missing_feature_is_rejected(client):
    bad = {"student_id": "x", "features": {"code_module": "AAA"}}
    r = client.post("/predict", json={"students": [bad]})
    assert r.status_code == 422
    assert "Missing features" in r.json()["detail"]
