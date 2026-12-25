"""Synthetic Indonesian card and wallet payments with readable fields.

Everything here is generated: customers, merchants, devices and fraud. It exists
so reviewers can read a case. Scores on it say how well the model learned these
rules, not how it would do on a real bank.
"""
import math
import random
import sys
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.features import CATEGORY_CODES, CITIES, FEATURES, featurize  # noqa: E402

# name: (typical spend in rupiah, share online, shop name stems)
CATEGORIES = {
    "groceries": (120_000, 0.1, ["Toko Sinar", "Pasar Segar", "Mart Kita"]),
    "dining": (90_000, 0.2, ["Warung Rasa", "Kedai Kopi", "Dapur Nusa"]),
    "transport": (45_000, 0.7, ["Ojek Cepat", "Tiket Kereta", "Parkir Pintar"]),
    "bills": (350_000, 0.9, ["Bayar Listrik", "Paket Data", "Air Bersih"]),
    "fashion": (300_000, 0.5, ["Butik Laras", "Sepatu Jaya", "Kain Indah"]),
    "electronics": (2_500_000, 0.5, ["Gawai Store", "Elektro Prima", "Laptop Hub"]),
    "travel": (1_800_000, 0.8, ["Tiket Terbang", "Hotel Singgah", "Wisata Kita"]),
    "gaming": (150_000, 1.0, ["Top Up Arena", "Voucher Game", "Pixel Play"]),
    "crypto": (1_200_000, 1.0, ["Koin Exchange", "Aset Digital", "Token Pasar"]),
}
HOME = list(CITIES)[:10]
START = datetime(2026, 7, 1, tzinfo=timezone.utc)


class World:
    def __init__(self, seed: int, customers: int = 1500, merchants: int = 450):
        self.rng = random.Random(seed)
        self.merchants = {c: [] for c in CATEGORIES}
        for i in range(merchants):
            category = CATEGORY_CODES[i % len(CATEGORY_CODES)]
            stem = self.rng.choice(CATEGORIES[category][2])
            self.merchants[category].append(f"{stem} {i:03d}")
        self.customers = [self._customer(i) for i in range(customers)]

    def _customer(self, i: int) -> dict:
        r = self.rng
        liked = r.sample(CATEGORY_CODES[:8], 4)
        return {
            "id": f"CUST-{i:05d}",
            "home_city": r.choice(HOME),
            "wealth": math.exp(r.gauss(0, 0.5)),
            "liked": liked,
            "shops": {c: r.sample(self.merchants[c], 4) for c in liked},
            "devices": [f"DEV-{i:05d}-A"],
            "seen": deque(maxlen=60),
        }

    def _payment(self, who, at, category, merchant, city, device, scale, online=None):
        base, share, _ = CATEGORIES[category]
        amount = base * who["wealth"] * scale * math.exp(self.rng.gauss(0, 0.55))
        return {
            "at": at, "customer": who["id"], "merchant": merchant, "category": category,
            "city": city, "device": device, "amount": float(round(max(amount, 5_000), -2)),
            "online": self.rng.random() < share if online is None else online,
        }

    def normal(self, who, at) -> list[dict]:
        r = self.rng
        category = r.choice(who["liked"]) if r.random() < 0.85 else r.choice(CATEGORY_CODES)
        usual_shop = category in who["shops"] and r.random() < 0.7
        merchant = r.choice(who["shops"][category] if usual_shop else self.merchants[category])
        city = who["home_city"] if r.random() < 0.9 else r.choice(list(CITIES))  # trips
        device = who["devices"][0]
        roll = r.random()
        if roll < 0.004:  # replaced phone
            device = f"{who['id'].replace('CUST', 'DEV')}-{r.randrange(9999)}"
            who["devices"] = [device]
        elif roll < 0.03:  # a family member's phone or a shop terminal
            device = f"DEV-G{r.randrange(10**6):06d}"
        scale = r.uniform(3, 9) if r.random() < 0.03 else 1.0  # big honest purchase
        first = self._payment(who, at, category, merchant, city, device, scale)
        if r.random() >= 0.012:
            return [first]
        # several quick payments that are perfectly fine: top-ups, split bills
        return [first] + [self._payment(who, at + timedelta(minutes=k * r.uniform(1, 9)), category,
                                        merchant, city, device, r.uniform(0.2, 1.2))
                          for k in range(1, r.randint(2, 6))]

    def fraud(self, who, at, kind: str) -> list[dict]:
        r = self.rng
        if kind != "wallet_drain" and r.random() < 0.25:  # careful fraudster: looks ordinary
            category = r.choice(who["liked"])
            device = who["devices"][0] if r.random() < 0.6 else f"DEV-X{r.randrange(10**6):06d}"
            return [self._payment(who, at, category, r.choice(self.merchants[category]),
                                  who["home_city"], device, r.uniform(0.8, 2.5))]
        stranger = f"DEV-X{r.randrange(10**6):06d}"
        device = stranger if r.random() < 0.85 else who["devices"][0]
        if kind == "card_testing":
            category, city = "gaming", who["home_city"]
            return [self._payment(who, at + timedelta(minutes=k * r.uniform(0.5, 4)), category,
                                  r.choice(self.merchants[category]), city, device, 0.15, True)
                    for k in range(r.randint(3, 8))]
        if kind == "stolen_card":
            city = r.choice(list(CITIES))
            return [self._payment(who, at + timedelta(minutes=k * r.uniform(5, 40)), c,
                                  r.choice(self.merchants[c]), city, device, r.uniform(1, 3.5), False)
                    for k, c in enumerate(r.choices(["electronics", "fashion", "travel"], k=r.randint(1, 3)))]
        if kind == "account_takeover":
            night = at.replace(hour=r.randint(16, 21))  # 23:00-04:00 WIB
            category = r.choice(["crypto", "electronics", "travel"])
            return [self._payment(who, night + timedelta(minutes=k * 6), category,
                                  r.choice(self.merchants[category]), who["home_city"],
                                  device, r.uniform(1.5, 5), True)
                    for k in range(r.randint(1, 3))]
        # wallet_drain: a newer pattern, used only to demonstrate drift
        return [self._payment(who, at + timedelta(minutes=k * 2), "bills",
                              r.choice(self.merchants["bills"]), r.choice(["Medan", "Makassar"]),
                              device, r.uniform(0.6, 1.4), True)
                for k in range(r.randint(4, 9))]


def generate(seed: int = 42, events: int = 160_000, fraud_rate: float = 0.0016,
             kinds=("card_testing", "stolen_card", "account_takeover")) -> list[dict]:
    """Rows in time order, each with raw fields, features and the true label."""
    world = World(seed)
    r = world.rng
    raw = []
    for _ in range(events):
        who = r.choice(world.customers)
        at = START + timedelta(seconds=r.uniform(0, 150 * 86400))
        at = at.replace(hour=(int(r.triangular(6, 23, 12)) - 7) % 24)  # daytime in WIB
        if r.random() < fraud_rate:
            raw += [(who, p, 1) for p in world.fraud(who, at, r.choice(kinds))]
        else:
            raw += [(who, p, 0) for p in world.normal(who, at)]
    raw.sort(key=lambda item: item[1]["at"])
    rows = []
    for who, txn, label in raw:
        seen = who["seen"]
        amounts = sorted(h["amount"] for h in seen)
        profile = {
            "home_city": who["home_city"],
            "usual_amount": amounts[len(amounts) // 2] if amounts else None,
        }
        features = featurize(txn, profile, list(seen))
        rows.append({**txn, "home_city": who["home_city"], "usual_amount": profile["usual_amount"],
                     "features": features, "is_fraud": label, "warm": len(seen) >= 5})
        seen.append(txn)
    return [row for row in rows if row["warm"]]
