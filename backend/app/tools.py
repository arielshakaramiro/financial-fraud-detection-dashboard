"""What the investigator may look at. Every tool only reads."""
import math
from statistics import median

from .decide import MODEL, calibrated
from .features import CATEGORY_CODES, FEATURES
from .model import score

TYPICAL = {"amount_vs_usual": 1.0, "distance_km": 0.0, "new_device": 0.0, "new_merchant": 0.0,
           "abroad": 0.0, "count_1h": 0.0, "count_24h": 1.0, "hour": 14.0, "minutes_since_last": 1440.0}
BINARY = ("new_device", "new_merchant", "abroad", "online")


def _none(name: str, description: str) -> dict:
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": {}}}


SUBMIT = {
    "name": "submit",
    "description": "Finish the investigation. Call once, after looking at the evidence.",
    "parameters": {"type": "object", "properties": {
        "recommendation": {"type": "string", "enum": ["approve", "verify", "block"]},
        "summary": {"type": "string", "description": "At most 70 words."},
        "evidence": {"type": "array", "items": {"type": "string"},
                     "description": "Two to four short facts that support the recommendation."},
    }, "required": ["recommendation", "summary", "evidence"]},
}
TOOLS = [
    _none("customer_history", "This customer's earlier payments and how analysts decided them."),
    _none("merchant_activity", "Other payments at the same merchant and how many were flagged or blocked."),
    _none("similar_cases", "The most similar payments that an analyst already decided."),
    _none("matched_rules", "The team's rules that this payment matched."),
    {"name": "what_if", "description": "Risk score if one input were ordinary. Shows how much it matters.",
     "parameters": {"type": "object", "properties": {
         "feature": {"type": "string", "enum": list(TYPICAL)}}, "required": ["feature"]}},
    SUBMIT,
]


def customer_history(case: dict, rows: list[dict]) -> dict:
    txn = case["transaction"]
    past = [h for h in case["history"] if h["id"] != txn["id"]]
    if not past:
        return {"earlier_payments": 0}
    return {"earlier_payments": len(past),
            "median_amount_idr": round(median(float(h["amount"]) for h in past)),
            "cities": sorted({h["city"] for h in past})[:6],
            "seen_this_device": any(h["device"] == txn["device"] for h in past),
            "blocked": sum(h["status"] == "blocked" for h in past),
            "released": sum(h["status"] == "approved" for h in past)}


def merchant_activity(case: dict, rows: list[dict]) -> dict:
    txn = case["transaction"]
    others = [r for r in rows if r["merchant"] == txn["merchant"] and r["id"] != txn["id"]]
    return {"other_payments": len(others),
            "flagged": sum(r["action"] != "approve" for r in others),
            "blocked_by_analyst": sum(r["status"] == "blocked" for r in others)}


def _distance(a: dict, b: dict) -> float:
    gap = sum(a[f] != b[f] for f in BINARY) + (a["category"] != b["category"])
    gap += sum(abs(math.log1p(a[f]) - math.log1p(b[f]))
               for f in ("amount", "amount_vs_usual", "distance_km", "count_1h")) / 2
    return gap


def similar_cases(case: dict, rows: list[dict]) -> dict:
    txn = case["transaction"]
    decided = [r for r in rows if r["id"] != txn["id"] and r["decided_at"]]
    near = sorted(decided, key=lambda r: _distance(txn["features"], r["features"]))[:5]
    return {"compared": len(decided), "cases": [
        {"decision": r["status"], "amount_idr": round(float(r["amount"])),
         "category": CATEGORY_CODES[int(r["features"]["category"])],
         "new_device": bool(r["features"]["new_device"]),
         "distance_km": round(r["features"]["distance_km"])} for r in near]}


def matched_rules(case: dict, rows: list[dict]) -> dict:
    return {"matched": [{"name": h["name"], "action": h["action"]} for h in case["transaction"]["rule_hits"]]}


def what_if(case: dict, rows: list[dict], feature: str, calibration: dict | None = None) -> dict:
    if feature not in TYPICAL or feature not in FEATURES:
        return {"error": "unknown feature"}
    features = {**case["transaction"]["features"], feature: TYPICAL[feature]}
    changed = calibrated(score(features, MODEL), calibration)
    return {"feature": feature, "ordinary_value": TYPICAL[feature],
            "risk_percent_now": round(case["transaction"]["score"] * 100, 1),
            "risk_percent_if_ordinary": round(changed * 100, 1)}


def run(name: str, args: dict, case: dict, rows: list[dict], calibration: dict | None) -> dict:
    if name == "what_if":
        return what_if(case, rows, str(args.get("feature")), calibration)
    tool = {f.__name__: f for f in (customer_history, merchant_activity, similar_cases, matched_rules)}.get(name)
    return tool(case, rows) if tool else {"error": "unknown tool"}
