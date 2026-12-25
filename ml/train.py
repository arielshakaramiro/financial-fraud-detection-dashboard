"""Train the scoring model and write the files the API serves.

Usage: python ml/train.py path/to/creditcard.csv

The split is by time (first 60% train, next 20% validation, last 20% test),
so the test figures describe transactions that happened after training.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parents[1] / "backend" / "app" / "artifacts"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["amount", "hour"]
REVIEW_COST = 5.0  # assumed analyst cost per alert, in the dataset currency (EUR)
SEED = 42


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates().sort_values("Time", kind="stable")
    df = df.rename(columns={"Amount": "amount", "Class": "is_fraud"})
    df["hour"] = ((df["Time"] // 3600) % 24).astype(int)
    return df.reset_index(drop=True)


def cost_at(scores, labels, amounts, threshold: float, review_cost: float) -> float:
    """Money lost: every alert costs a review, every missed fraud costs its amount."""
    flagged = scores >= threshold
    return float(flagged.sum() * review_cost + amounts[~flagged & (labels == 1)].sum())


def scores_of(label, va_scores, te_scores, va, te) -> dict:
    return {
        "name": label,
        "val_ap": round(float(average_precision_score(va.is_fraud, va_scores)), 3),
        "test_ap": round(float(average_precision_score(te.is_fraud, te_scores)), 3),
        "test_auc": round(float(roc_auc_score(te.is_fraud, te_scores)), 3),
    }


def main(path: str) -> None:
    df = load(path)
    n = len(df)
    tr, va, te = df[: int(n * 0.6)], df[int(n * 0.6) : int(n * 0.8)], df[int(n * 0.8) :]

    booster = lgb.train(
        dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=100,
             reg_lambda=5, metric="average_precision", seed=SEED, deterministic=True,
             num_threads=2, verbose=-1),
        lgb.Dataset(tr[FEATURES], tr.is_fraud),
        num_boost_round=1500,
        valid_sets=[lgb.Dataset(va[FEATURES], va.is_fraud)],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    va_p = booster.predict(va[FEATURES], num_iteration=booster.best_iteration)
    te_p = booster.predict(te[FEATURES], num_iteration=booster.best_iteration)

    scaler = StandardScaler().fit(tr[FEATURES])
    logreg = LogisticRegression(max_iter=2000).fit(scaler.transform(tr[FEATURES]), tr.is_fraud)
    forest = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=2,
                                    random_state=SEED).fit(tr[FEATURES], tr.is_fraud)
    iso = IsolationForest(n_estimators=100, random_state=SEED).fit(tr[FEATURES])
    comparison = [
        scores_of("LightGBM", va_p, te_p, va, te),
        scores_of("Random Forest",
                  forest.predict_proba(va[FEATURES])[:, 1],
                  forest.predict_proba(te[FEATURES])[:, 1], va, te),
        scores_of("Logistic Regression",
                  logreg.predict_proba(scaler.transform(va[FEATURES]))[:, 1],
                  logreg.predict_proba(scaler.transform(te[FEATURES]))[:, 1], va, te),
        scores_of("Isolation Forest (no labels)",
                  -iso.score_samples(va[FEATURES]), -iso.score_samples(te[FEATURES]), va, te),
    ]

    # Threshold is picked on validation only, then reported on test.
    grid = np.unique(np.concatenate([np.logspace(-4, np.log10(0.99), 120), [0.5]]))
    va_y, va_a = va.is_fraud.to_numpy(), va.amount.to_numpy()
    threshold = float(min(grid, key=lambda t: cost_at(va_p, va_y, va_a, t, REVIEW_COST)))

    te_y, te_a = te.is_fraud.to_numpy(), te.amount.to_numpy()
    curve = []
    for t in grid:
        flagged = te_p >= t
        curve.append({
            "t": float(t),
            "tp": int((flagged & (te_y == 1)).sum()),
            "fp": int((flagged & (te_y == 0)).sum()),
            "missed_amount": round(float(te_a[~flagged & (te_y == 1)].sum()), 2),
        })

    # Demo stream: every test fraud plus a random draw of normal rows (fraud is over-represented).
    normal = te[te.is_fraud == 0].sample(526, random_state=SEED)
    sample = pd.concat([te[te.is_fraud == 1], normal]).sort_values("Time", kind="stable")
    rows = [
        {"id": f"TX-{i:06d}", "seconds": int(r["Time"]), "is_fraud": int(r["is_fraud"]),
         "features": {f: (int(r[f]) if f == "hour" else round(float(r[f]), 5)) for f in FEATURES}}
        for i, r in zip(sample.index, sample.to_dict("records"))
    ]

    dump = booster.dump_model(num_iteration=booster.best_iteration)

    def slim(node):
        if "leaf_value" in node:
            return {"v": node["leaf_value"], "n": node.get("leaf_count", 0)}
        return {"f": node["split_feature"], "t": node["threshold"], "n": node["internal_count"],
                "l": slim(node["left_child"]), "r": slim(node["right_child"])}

    OUT.mkdir(parents=True, exist_ok=True)
    write = lambda name, obj: (OUT / name).write_text(json.dumps(obj, separators=(",", ":")))
    write("model.json", {"features": FEATURES,
                         "trees": [slim(t["tree_structure"]) for t in dump["tree_info"]]})
    write("sample.json", rows)
    write("report.json", {
        "dataset": {"rows": n, "fraud": int(df.is_fraud.sum()),
                    "train": len(tr), "validation": len(va), "test": len(te),
                    "test_fraud": int(te_y.sum()), "test_fraud_amount": round(float(te_a[te_y == 1].sum()), 2)},
        "trees": booster.best_iteration,
        "review_cost": REVIEW_COST,
        "threshold": threshold,
        "comparison": comparison,
        "curve": curve,
    })
    # Reference outputs so the tests can prove the pure-Python scorer matches LightGBM.
    check = sample[FEATURES].iloc[::40]
    exact = pd.DataFrame([{k: r[k] for k in FEATURES} for r in
                          [row["features"] for row in rows[::40]]])[FEATURES]
    fixtures = Path(__file__).resolve().parents[1] / "backend" / "tests" / "fixtures.json"
    fixtures.write_text(json.dumps({
        "features": exact.to_dict("records"),
        "probability": booster.predict(exact, num_iteration=booster.best_iteration).tolist(),
        "contrib": booster.predict(exact, num_iteration=booster.best_iteration,
                                   pred_contrib=True).tolist(),
    }))
    print(json.dumps({"threshold": threshold, "trees": booster.best_iteration,
                      "comparison": comparison, "checked": len(check)}, indent=1))
    best = min(curve, key=lambda c: abs(c["t"] - threshold))
    print(best)


if __name__ == "__main__":
    main(sys.argv[1])
