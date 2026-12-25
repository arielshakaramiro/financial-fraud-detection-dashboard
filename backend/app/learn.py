"""Recalibrate scores from analyst decisions.

This fits two numbers (slope and offset on the model's log-odds) and keeps them
only if they predict held-back, later decisions better than the current ones.
It cannot teach the model a new pattern; that needs a full retrain.
"""
import math
import random

from .decide import calibrated, logit
from .model import score, sigmoid

MINIMUM, PER_CLASS = 30, 8
ANCHORS = 400


def log_loss(pairs, calibration) -> float:
    total = 0.0
    for raw, label in pairs:
        p = min(max(calibrated(raw, calibration), 1e-9), 1 - 1e-9)
        total -= math.log(p if label else 1 - p)
    return total / len(pairs)


def fit(pairs, steps: int = 4000, rate: float = 0.02, pull: float = 0.02) -> dict:
    a, b = 1.0, 0.0
    data = [(logit(raw), label) for raw, label in pairs]
    for _ in range(steps):
        ga, gb = pull * (a - 1), pull * b
        for x, label in data:
            error = sigmoid(a * x + b) - label
            ga += error * x / len(data)
            gb += error / len(data)
        a, b = max(a - rate * ga, 0.05), b - rate * gb
    return {"a": round(a, 4), "b": round(b, 4)}


def labelled(rows: list[dict]) -> list[dict]:
    done = [r for r in rows if r.get("decided_at") and r["status"] in ("approved", "blocked")]
    return sorted(done, key=lambda r: r["id"])


def flag_share(raw: list[float], calibration, review: float) -> float:
    return sum(calibrated(p, calibration) >= review for p in raw) / len(raw)


def stable(raw: list[float], current, candidate, review: float) -> bool:
    """Decisions cover mostly flagged payments, so a fit can look good on them and
    still wreck the scale for everything else. Refuse those."""
    before, after = flag_share(raw, current, review), flag_share(raw, candidate, review)
    return candidate["a"] >= 0.3 and before * 0.5 - 0.02 <= after <= before * 1.5 + 0.02


def unreviewed(rows: list[dict]) -> list[tuple[float, int]]:
    """Payments nobody was asked to look at count as honest when fitting. Without
    them the fit only sees flagged payments and pushes every other score up."""
    passed = [r for r in rows if r["status"] == "auto"]
    sample = random.Random(1).sample(passed, min(ANCHORS, len(passed)))
    return [(score(r["features"], "ops_model.json"), 0) for r in sample]


def recalibrate(rows: list[dict], current: dict | None, review: float) -> dict:
    done = labelled(rows)
    pairs = [(score(r["features"], "ops_model.json"), int(r["status"] == "blocked")) for r in done]
    fraud = sum(label for _, label in pairs)
    result = {"labels": len(pairs), "fraud": fraud, "needed": MINIMUM, "needed_per_class": PER_CLASS,
              "applied": False, "reason": "not_enough"}
    if len(pairs) < MINIMUM or min(fraud, len(pairs) - fraud) < PER_CLASS:
        return result
    held = pairs[2::3]
    train = [pair for i, pair in enumerate(pairs) if i % 3 != 2]
    candidate = fit(train + unreviewed(rows))
    before, after = log_loss(held, current), log_loss(held, candidate)
    result.update(before=round(before, 4), after=round(after, 4), candidate=candidate)
    if after >= before - 1e-4:
        result["reason"] = "no_improvement"
    elif not stable([score(r["features"], "ops_model.json") for r in rows], current, candidate, review):
        result["reason"] = "unstable"
    else:
        result.update(applied=True, reason="improved")
    return result
