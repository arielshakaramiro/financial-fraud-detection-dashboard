"""Model inputs for the operations model. Training and serving share this file."""
import math
from datetime import datetime

CITIES = {
    "Jakarta": (-6.2, 106.82, "ID"), "Depok": (-6.40, 106.79, "ID"),
    "Bekasi": (-6.24, 106.99, "ID"), "Bandung": (-6.91, 107.61, "ID"),
    "Semarang": (-6.99, 110.42, "ID"), "Yogyakarta": (-7.80, 110.36, "ID"),
    "Surabaya": (-7.26, 112.75, "ID"), "Denpasar": (-8.65, 115.22, "ID"),
    "Medan": (3.59, 98.67, "ID"), "Makassar": (-5.14, 119.43, "ID"),
    "Singapore": (1.35, 103.82, "SG"), "Kuala Lumpur": (3.14, 101.69, "MY"),
    "Bangkok": (13.75, 100.50, "TH"),
}
CATEGORY_CODES = [
    "groceries", "dining", "transport", "bills", "fashion",
    "electronics", "travel", "gaming", "crypto",
]
FEATURES = [
    "amount", "hour", "amount_vs_usual", "distance_km", "new_device", "new_merchant",
    "abroad", "online", "count_1h", "count_24h", "minutes_since_last", "category",
]
MAX_GAP = 10_080.0


def km(a: str, b: str) -> float:
    (la1, lo1, _), (la2, lo2, _) = CITIES[a], CITIES[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 12742 * math.asin(math.sqrt(h))


def featurize(txn: dict, profile: dict, history: list[dict]) -> dict[str, float]:
    """Turn a raw payment into model inputs, using only what happened before it.

    `txn` and `history` items need: at (datetime), amount, merchant, device,
    city, category, online. `profile` needs: home_city, usual_amount.
    """
    at = txn["at"]
    earlier = [h for h in history if h["at"] <= at]
    gaps = [(at - h["at"]).total_seconds() / 60 for h in earlier]
    devices = {h["device"] for h in earlier} | set(profile.get("devices", ()))
    merchants = {h["merchant"] for h in earlier} | set(profile.get("merchants", ()))
    usual = profile.get("usual_amount") or txn["amount"]
    return {
        "amount": float(txn["amount"]),
        "hour": float((at.hour + 7) % 24),  # WIB
        "amount_vs_usual": round(txn["amount"] / max(usual, 1.0), 4),
        "distance_km": round(km(profile["home_city"], txn["city"]), 1),
        "new_device": float(bool(devices) and txn["device"] not in devices),
        "new_merchant": float(txn["merchant"] not in merchants),
        "abroad": float(CITIES[txn["city"]][2] != "ID"),
        "online": float(bool(txn["online"])),
        "count_1h": float(sum(g <= 60 for g in gaps)),
        "count_24h": float(sum(g <= 1440 for g in gaps)),
        "minutes_since_last": round(min(min(gaps, default=MAX_GAP), MAX_GAP), 1),
        "category": float(CATEGORY_CODES.index(txn["category"])),
    }
