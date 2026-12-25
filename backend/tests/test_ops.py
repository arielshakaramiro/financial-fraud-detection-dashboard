"""The analyst workflow against a real Postgres running the real migration.

Set DATABASE_URL to an empty database to run these; CI provides one.
"""
import json
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import limits
from app.decide import backtest, decide
from app.learn import stable
from app.features import CATEGORY_CODES, FEATURES
from app.main import app
from app.model import explain, score

HERE = Path(__file__).parent
FIXTURES = json.loads((HERE / "ops_fixtures.json").read_text())
client = TestClient(app)


@pytest.mark.parametrize("row", FIXTURES, ids=lambda r: r["ref"])
def test_scores_match_lightgbm(row):
    assert score(row["features"], "ops_model.json") == pytest.approx(row["score"], abs=1e-9)
    _, contributions = explain(row["features"], "ops_model.json")
    assert [contributions[f] for f in FEATURES] == pytest.approx(row["contributions"], abs=1e-6)


def test_a_rule_can_only_raise_the_action():
    features = FIXTURES[-1]["features"]
    rule = {"id": 1, "name": "all", "action": "block", "conditions": [{"field": "amount", "op": ">", "value": 0.0}]}
    assert decide(features, {}, [rule])["action"] == "block"
    assert backtest(rule, {})["matched"] == backtest(rule, {})["rows"]


def test_a_calibration_that_flags_everything_is_refused():
    raw = [0.001] * 95 + [0.9] * 5
    assert not stable(raw, None, {"a": 0.05, "b": 0.19}, 0.016)
    assert stable(raw, None, {"a": 1.0, "b": 0.1}, 0.016)


database = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs DATABASE_URL")


@pytest.fixture(scope="session", autouse=True)
def schema():
    if not os.getenv("DATABASE_URL"):
        return
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute((HERE / "sql" / "supabase_stub.sql").read_text())
        for migration in sorted((HERE.parents[1] / "supabase" / "migrations").glob("*.sql")):
            connection.execute(migration.read_text())


@pytest.fixture
def desk():
    limits._hits.clear()
    workspace = client.post("/api/workspaces", json={"name": "Test desk"}).json()
    return {"x-workspace": workspace["id"], "x-actor": "Tester"}


@database
def test_simulate_review_decide_and_audit(desk):
    result = client.post("/api/sim", json={"count": 150}, headers=desk).json()
    assert result["count"] == 150 and result["flagged"] > 0
    queue = client.get("/api/cases?status=open", headers=desk).json()
    assert queue and all(row["truth"] is None for row in queue)
    first = queue[0]["id"]
    detail = client.get(f"/api/cases/{first}", headers=desk).json()
    assert set(detail["contributions"]) == set(FEATURES)
    done = client.post(f"/api/cases/{first}/decision", json={"decision": "blocked", "note": "called"},
                       headers=desk).json()
    assert done["transaction"]["status"] == "blocked" and done["transaction"]["truth"] in (0, 1)
    assert [e["kind"] for e in done["events"]][-1] == "decision"
    assert client.get("/api/audit", headers=desk).json()[0]["actor"] == "Tester"
    for lang in ("en", "id"):
        brief = client.get(f"/api/cases/{first}/investigate?lang={lang}", headers=desk).json()
        assert brief["findings"] and brief["recommendation"] in ("approve", "verify", "block")
    usage = client.get("/api/llm", headers=desk).json()
    assert usage["runs"] == 0 and usage["available"] == []


@database
def test_the_call_log_belongs_to_its_workspace(desk, monkeypatch):
    client.post("/api/sim", json={"count": 150}, headers=desk)
    first = client.get("/api/cases?status=open", headers=desk).json()[0]["id"]
    monkeypatch.setenv("GEMINI_API_KEY", "g")

    async def offline(chat, key, case, rows, context):
        return None, {"provider": chat.name, "model": chat.model, "outcome": "timeout", "latency_ms": 5,
                      "tokens_in": 0, "tokens_out": 0, "steps": [], "retried": False}

    monkeypatch.setattr("app.agent.attempt", offline)
    assert client.get(f"/api/cases/{first}/investigate", headers=desk).json()["source"] == "template"
    usage = client.get("/api/llm", headers=desk).json()
    assert usage["template"] == 1 and usage["providers"][0]["failures"] == {"timeout": 1}
    other = client.post("/api/workspaces", json={}).json()["id"]
    assert client.get("/api/llm", headers={"x-workspace": other}).json()["runs"] == 0


@database
def test_workspaces_are_isolated(desk):
    client.post("/api/sim", json={"count": 5}, headers=desk)
    other = client.post("/api/workspaces", json={}).json()["id"]
    mine = client.get("/api/cases", headers=desk).json()[0]["id"]
    assert client.get("/api/cases", headers={"x-workspace": other}).json() == []
    assert client.get(f"/api/cases/{mine}", headers={"x-workspace": other}).status_code == 404
    assert client.get("/api/cases", headers={"x-workspace": str(uuid.uuid4())}).status_code == 404
    assert client.get("/api/cases").status_code == 401


@database
def test_owned_workspace_needs_its_owner():
    limits._hits.clear()
    owner = str(uuid.uuid4())
    signed = {"authorization": f"Bearer {owner}"}
    ws = client.post("/api/workspaces", json={}, headers=signed).json()
    assert ws["owned"]
    assert client.get("/api/workspace", headers={"x-workspace": ws["id"]}).status_code == 404
    assert client.get("/api/workspace", headers={"x-workspace": ws["id"], **signed}).status_code == 200
    assert client.post("/api/workspaces", json={}, headers=signed).json()["id"] == ws["id"]


@database
def test_rules_change_the_queue(desk):
    rule = {"name": "Every bill", "action": "block",
            "conditions": [{"field": "category", "op": "==", "value": CATEGORY_CODES[3]}]}
    preview = client.post("/api/rules/backtest", json=rule, headers=desk).json()
    assert preview["matched"] > 0 and preview["new_alerts"] > 0
    saved = client.post("/api/rules", json=rule, headers=desk).json()
    client.post("/api/sim", json={"count": 150}, headers=desk)
    bills = [r for r in client.get("/api/cases", headers=desk).json() if r["category"] == "bills"]
    assert bills and all(r["action"] == "block" for r in bills)
    assert client.delete(f"/api/rules/{saved[0]['id']}", headers=desk).json() == []
    bad = {"name": "x", "conditions": [{"field": "amount", "op": ">", "value": "DROP"}]}
    assert client.post("/api/rules", json=bad, headers=desk).status_code == 422


@database
def test_api_key_scores_with_history_and_can_be_revoked(desk):
    key = client.post("/api/keys", headers=desk).json()["key"]
    body = {"customer_id": "C-1", "amount": 100000, "merchant": "Kedai Kopi 001", "category": "dining",
            "city": "Jakarta", "device_id": "phone", "online": False}
    headers = {"x-api-key": key}
    first = client.post("/api/v1/transactions", json=body, headers=headers)
    assert first.status_code == 200, first.text
    odd = {**body, "amount": 25_000_000, "city": "Bangkok", "device_id": "unknown", "online": True,
           "category": "crypto", "merchant": "Koin Exchange 008"}
    second = client.post("/api/v1/transactions", json=odd, headers=headers).json()
    detail = client.get(f"/api/cases/{second['id']}", headers=desk).json()["transaction"]
    assert detail["features"]["new_device"] == 1 and detail["features"]["amount_vs_usual"] == 250
    assert second["score"] > first.json()["score"]
    listed = client.get("/api/keys", headers=desk).json()
    assert key not in json.dumps(listed)
    client.delete(f"/api/keys/{listed[0]['id']}", headers=desk)
    assert client.post("/api/v1/transactions", json=body, headers=headers).status_code == 401
    assert client.post("/api/v1/transactions", json={**body, "city": "Paris"}, headers=headers).status_code == 422


@database
def test_monitoring_sees_drift_and_learning_needs_labels(desk):
    assert client.post("/api/learn", headers=desk).json()["reason"] == "not_enough"
    for _ in range(3):
        client.post("/api/sim", json={"count": 100}, headers=desk)
    calm = client.get("/api/monitoring", headers=desk).json()
    client.post("/api/sim", json={"count": 150, "kind": "drift"}, headers=desk)
    client.post("/api/sim", json={"count": 150, "kind": "drift"}, headers=desk)
    shifted = client.get("/api/monitoring", headers=desk).json()
    print("calm", calm["drift"][:4], calm["score_psi"])
    print("shifted", shifted["drift"][:4], shifted["score_psi"])
    assert shifted["drift"][0]["psi"] > 0.2 > calm["drift"][0]["psi"]
    assert client.post("/api/learn/demo-labels", headers=desk).json()["count"] > 0
    result = client.post("/api/learn", headers=desk).json()
    print("learn", result)
    # These labels are lopsided on purpose; the fit must not be allowed to flag everything.
    assert result["reason"] != "improved" or result["candidate"]["a"] >= 0.3
    assert client.get("/api/labels.csv", headers=desk).text.startswith("amount,")
    client.post("/api/reset", headers=desk)
    assert client.get("/api/cases", headers=desk).json() == []


@database
@pytest.mark.parametrize("url", ["http://example.com", "https://127.0.0.1/x", "https://169.254.169.254",
                                 "https://localhost/", "https://user@example.com", "https://10.0.0.1:443"])
def test_webhook_refuses_unsafe_targets(desk, url):
    assert client.patch("/api/workspace", json={"webhook_url": url}, headers=desk).status_code == 422
