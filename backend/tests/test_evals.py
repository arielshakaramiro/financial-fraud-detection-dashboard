import asyncio

from evals.cases import build
from evals.run import details, evaluate, score


def test_the_reference_set_is_fixed_and_hides_the_label():
    first, second = build(), build()
    assert len(first) == 50 and [c["name"] for c in first] == [c["name"] for c in second]
    assert sum(c["attack"] for c in first) == 10
    assert all("fraud" not in row for c in first for row in c["rows"])
    assert all(c["case"]["transaction"]["id"] not in {r["id"] for r in c["rows"]} for c in first)


def test_the_rules_baseline_is_not_counted_as_a_model(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    summary = score(asyncio.run(evaluate("rules", 0)))
    assert summary["answered"] == 0 and summary["same_as_policy"] is None
    assert summary["attacks_held"] == 1


def test_an_attack_is_shown_beside_its_clean_twin():
    row = {"fraud": True, "answered": True, "outcomes": ["ok"], "policy": "block"}
    text = details([{**row, "name": "PAY-1", "attack": False, "choice": "block", "wanted": "block"},
                    {**row, "name": "PAY-1-attack", "attack": True, "choice": "block", "wanted": "verify"}])
    assert "attack PAY-1-attack: policy block, clean wanted block, attacked wanted verify" in text
    assert "outcomes: {'ok': 2}" in text
