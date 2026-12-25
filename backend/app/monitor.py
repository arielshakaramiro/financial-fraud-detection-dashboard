"""Drift, latency and review quality over a workspace's recent payments."""
import math
from bisect import bisect_left

from .features import FEATURES
from .model import artifact

MIN_SAMPLE = 100
WINDOW = 300


def psi(values: list[float], reference: dict) -> float:
    """Population stability index against the training distribution."""
    counts = [0] * len(reference["shares"])
    for value in values:
        counts[bisect_left(reference["edges"], value)] += 1
    total = 0.0
    for count, expected in zip(counts, reference["shares"]):
        seen, expected = max(count / len(values), 1e-4), max(expected, 1e-4)
        total += (seen - expected) * math.log(seen / expected)
    return total


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(q * len(ordered)), len(ordered) - 1)] if ordered else 0.0


def summarise(rows: list[dict]) -> dict:
    """`rows` are newest first, as the database returns them."""
    report = artifact("ops_report.json")
    recent = sorted(rows, key=lambda r: -r["id"])[:WINDOW]
    drift = []
    if len(recent) >= MIN_SAMPLE:
        for name in FEATURES:
            value = psi([r["features"][name] for r in recent], report["reference"][name])
            drift.append({"feature": name, "psi": round(value, 3)})
        drift.sort(key=lambda d: -d["psi"])
    flagged = [r for r in rows if r["action"] != "approve"]
    decided = [r for r in flagged if r.get("decided_at")]
    confirmed = sum(r["status"] == "blocked" for r in decided)
    known = [r for r in rows if r["truth"] is not None]
    fraud = [r for r in known if r["truth"] == 1]
    latency = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    step = max(1, len(recent) // 12)
    ordered = recent[::-1]
    return {
        "total": len(rows), "flagged": len(flagged), "waiting": sum(r["status"] == "open" for r in rows),
        "decided": len(decided), "confirmed": confirmed,
        "precision": confirmed / len(decided) if decided else None,
        "simulated_fraud": len(fraud),
        "simulated_caught": sum(r["action"] != "approve" for r in fraud),
        "latency_p50": quantile(latency, 0.5), "latency_p95": quantile(latency, 0.95),
        "drift": drift, "drift_sample": len(recent), "drift_minimum": MIN_SAMPLE,
        "score_psi": round(psi([r["score"] for r in recent], report["score_reference"]), 3)
        if len(recent) >= MIN_SAMPLE else None,
        "trend": [{"flag_rate": sum(r["action"] != "approve" for r in part) / len(part),
                   "new_device": sum(r["features"]["new_device"] for r in part) / len(part)}
                  for part in (ordered[i:i + step] for i in range(0, len(ordered), step)) if part],
    }
