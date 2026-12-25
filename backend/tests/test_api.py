import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import artifact, explain, score, vector

FIXTURES = json.loads((Path(__file__).parent / "fixtures.json").read_text())
client = TestClient(app)


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_score_matches_lightgbm():
    for features, expected in zip(FIXTURES["features"], FIXTURES["probability"]):
        assert score(features) == pytest.approx(expected, abs=1e-9)


def test_contributions_match_lightgbm():
    names = artifact("model.json")["features"]
    for features, expected in zip(FIXTURES["features"], FIXTURES["contrib"]):
        baseline, phi = explain(features)
        assert [phi[n] for n in names] == pytest.approx(expected[:-1], abs=1e-6)
        assert baseline == pytest.approx(expected[-1], abs=1e-6)


def test_stream_and_batch_agree():
    rows = client.get("/api/stream").json()
    body = {"rows": [{"features": r["features"]} for r in rows[:5]]}
    assert client.post("/api/score", json=body).json()["scores"] == [r["score"] for r in rows[:5]]


def test_rejects_bad_input():
    features = dict(FIXTURES["features"][0])
    features.pop("V1")
    assert client.post("/api/explain", json={"features": features}).status_code == 422
    too_many = {"rows": [{"features": FIXTURES["features"][0]}] * 501}
    assert client.post("/api/score", json=too_many).status_code == 422


def test_note_falls_back_to_template():
    body = {"features": FIXTURES["features"][0], "threshold": 0.45, "lang": "id"}
    result = client.post("/api/note", json=body).json()
    assert result["source"] == "template" and "Skor risiko" in result["note"]
