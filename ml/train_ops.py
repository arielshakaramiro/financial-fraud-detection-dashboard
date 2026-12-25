"""Train the operations model on synthetic payments and write its artifacts.

Usage: python ml/train_ops.py [labels.csv]
"""
import csv
import json
import random
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth import CATEGORY_CODES, CITIES, FEATURES, generate  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "backend" / "app" / "artifacts"
REVIEW_COST = 50_000.0  # assumed analyst cost per alert, rupiah
SEED = 42


def slim(node: dict) -> dict:
    if "leaf_value" in node:
        return {"v": node["leaf_value"], "n": node.get("leaf_count", 0)}
    return {"f": node["split_feature"], "t": node["threshold"], "n": node["internal_count"],
            "l": slim(node["left_child"]), "r": slim(node["right_child"])}


def public(row: dict, i: int, prefix: str) -> dict:
    keys = ("customer", "merchant", "category", "city", "device", "amount", "online",
            "home_city", "usual_amount", "features", "is_fraud")
    return {"ref": f"{prefix}-{i:05d}", "at": row["at"].isoformat(), **{k: row[k] for k in keys}}


def matrix(rows):
    return np.array([[r["features"][f] for f in FEATURES] for r in rows])


def histogram(values: np.ndarray) -> dict:
    edges = sorted(set(np.quantile(values, np.linspace(0.1, 0.9, 9)).round(4).tolist()))
    counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1)
    return {"edges": edges, "shares": (counts / len(values)).round(5).tolist()}


def labelled(path: str) -> list[dict]:
    """Analyst decisions exported from the app, as extra training rows."""
    with open(path, newline="") as handle:
        return [{"features": {f: float(row[f]) for f in FEATURES}, "is_fraud": int(row["label"]),
                 "amount": float(row["amount"])} for row in csv.DictReader(handle)]


def main(labels: str | None = None) -> None:
    rows = generate(SEED)
    n = len(rows)
    train, valid, test = rows[: int(n * 0.6)], rows[int(n * 0.6): int(n * 0.8)], rows[int(n * 0.8):]
    if labels:
        train = train + labelled(labels)
    y = [np.array([r["is_fraud"] for r in part]) for part in (train, valid, test)]
    booster = lgb.train(
        dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=100,
             reg_lambda=5, metric="average_precision", seed=SEED, deterministic=True,
             num_threads=2, verbose=-1),
        lgb.Dataset(matrix(train), y[0], feature_name=FEATURES, categorical_feature=[]),
        num_boost_round=600,
        valid_sets=[lgb.Dataset(matrix(valid), y[1])],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    scores = {k: booster.predict(matrix(part)) for k, part in (("valid", valid), ("test", test))}
    amounts = np.array([r["amount"] for r in valid])
    grid = np.unique(np.quantile(scores["valid"], np.linspace(0.9, 0.9999, 300)))
    costs = [(scores["valid"] >= t).sum() * REVIEW_COST + amounts[(scores["valid"] < t) & (y[1] == 1)].sum()
             for t in grid]
    threshold = float(grid[int(np.argmin(costs))])
    flagged = scores["test"] >= threshold

    dump = booster.dump_model(num_iteration=booster.best_iteration)
    (OUT / "ops_model.json").write_text(json.dumps(
        {"features": FEATURES, "trees": [slim(t["tree_structure"]) for t in dump["tree_info"]]},
        separators=(",", ":")))
    test_amounts = np.array([r["amount"] for r in test])
    report = {
        "synthetic": True,
        "rows": n, "fraud": int(sum(part.sum() for part in y)), "test": len(test),
        "test_fraud": int(y[2].sum()),
        "test_ap": round(float(average_precision_score(y[2], scores["test"])), 3),
        "test_auc": round(float(roc_auc_score(y[2], scores["test"])), 3),
        "precision": round(float(y[2][flagged].mean()), 3),
        "recall": round(float(flagged[y[2] == 1].mean()), 3),
        "missed_amount": float(test_amounts[~flagged & (y[2] == 1)].sum()),
        "threshold": round(threshold, 4),
        "block_threshold": 0.9,
        "review_cost": REVIEW_COST,
        "categories": CATEGORY_CODES,
        "cities": list(CITIES),
        "reference": {f: histogram(matrix(train)[:, i]) for i, f in enumerate(FEATURES)},
        "score_reference": histogram(booster.predict(matrix(train))),
    }
    (OUT / "ops_report.json").write_text(json.dumps(report, separators=(",", ":")))

    rng = random.Random(SEED)
    fraud = [r for r in test if r["is_fraud"]]
    normal = [r for r in test if not r["is_fraud"]]
    pool = rng.sample(normal, 576) + rng.sample(fraud, min(24, len(fraud)))
    rng.shuffle(pool)
    (OUT / "ops_pool.json").write_text(json.dumps(
        [public(r, i, "PAY") for i, r in enumerate(pool)], separators=(",", ":")))

    shifted = generate(SEED + 7, events=6_000, fraud_rate=0.03, kinds=("wallet_drain",))
    bad = [r for r in shifted if r["is_fraud"]][-120:]
    drift = rng.sample([r for r in shifted if not r["is_fraud"]], 180) + bad
    rng.shuffle(drift)
    (OUT / "ops_drift.json").write_text(json.dumps(
        [public(r, i, "NEW") for i, r in enumerate(drift)], separators=(",", ":")))

    history = rng.sample(test, 4000)
    (OUT / "ops_history.json").write_text(json.dumps(
        {"features": FEATURES, "rows": [
            [*(r["features"][f] for f in FEATURES), r["is_fraud"], round(float(s), 5)]
            for r, s in zip(history, booster.predict(matrix(history)))]}, separators=(",", ":")))

    sample = [public(r, i, "FIX") for i, r in enumerate(fraud[:3] + normal[:3])]
    x = matrix(sample)
    fixtures = [{**row, "score": float(score), "contributions": [float(v) for v in phi[:-1]]}
                for row, score, phi in zip(sample, booster.predict(x), booster.predict(x, pred_contrib=True))]
    (OUT.parents[1] / "tests" / "ops_fixtures.json").write_text(json.dumps(fixtures, separators=(",", ":")))

    print({k: report[k] for k in ("rows", "fraud", "test_ap", "test_auc", "precision", "recall", "threshold")},
          "trees", len(dump["tree_info"]))
    print("drift pool fraud caught:",
          float((booster.predict(matrix(bad)) >= threshold).mean().round(3)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
