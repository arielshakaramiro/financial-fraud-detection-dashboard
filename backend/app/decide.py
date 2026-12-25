"""Score a payment, apply the workspace's calibration and rules, pick an action."""
import math
import operator
import time

from .features import CATEGORY_CODES, FEATURES
from .model import artifact, score, sigmoid

MODEL = "ops_model.json"
OPERATORS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le,
             "==": operator.eq, "!=": operator.ne}
STATUS = {"approve": "auto", "review": "open", "block": "blocked"}


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def calibrated(p: float, calibration: dict | None) -> float:
    if not calibration:
        return p
    return sigmoid(calibration["a"] * logit(p) + calibration["b"])


def thresholds(workspace: dict) -> tuple[float, float]:
    report = artifact("ops_report.json")
    review = workspace.get("threshold") or report["threshold"]
    block = workspace.get("block_threshold") or report["block_threshold"]
    return review, max(block, review)


def matches(rule: dict, features: dict) -> bool:
    for condition in rule["conditions"]:
        field, value = condition["field"], condition["value"]
        actual = features[field]
        if field == "category":
            actual = CATEGORY_CODES[int(actual)]
        if not OPERATORS[condition["op"]](actual, value):
            return False
    return True


def decide(features: dict, workspace: dict, rules: list[dict]) -> dict:
    started = time.perf_counter()
    probability = calibrated(score(features, MODEL), workspace.get("calibration"))
    review, block = thresholds(workspace)
    action = "block" if probability >= block else "review" if probability >= review else "approve"
    hits = []
    for rule in rules:
        if rule.get("enabled", True) and matches(rule, features):
            hits.append({"id": rule["id"], "name": rule["name"], "action": rule["action"]})
            if rule["action"] == "block" or action == "approve":
                action = rule["action"]
    return {"score": round(probability, 6), "action": action, "status": STATUS[action],
            "rule_hits": hits, "latency_ms": round((time.perf_counter() - started) * 1000, 2)}


def backtest(rule: dict, workspace: dict) -> dict:
    """Replay a rule on held-out synthetic history that the model never saw."""
    history = artifact("ops_history.json")
    report = artifact("ops_report.json")
    review, _ = thresholds(workspace)
    total = {"rows": len(history["rows"]), "fraud": 0, "matched": 0, "matched_fraud": 0,
             "new_alerts": 0, "new_fraud": 0, "new_amount": 0.0}
    for row in history["rows"]:
        features = dict(zip(FEATURES, row))
        is_fraud, raw = row[-2], row[-1]
        total["fraud"] += is_fraud
        if not matches(rule, features):
            continue
        total["matched"] += 1
        total["matched_fraud"] += is_fraud
        if calibrated(raw, workspace.get("calibration")) < review:
            total["new_alerts"] += 1
            total["new_fraud"] += is_fraud
            total["new_amount"] += features["amount"] * is_fraud
    total["precision"] = total["matched_fraud"] / total["matched"] if total["matched"] else 0.0
    total["cost_change"] = total["new_alerts"] * report["review_cost"] - total["new_amount"]
    return total
