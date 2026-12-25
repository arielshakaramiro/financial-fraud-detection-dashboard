import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .analyst import case_note
from .model import artifact, explain, score

MAX_BATCH = 500

app = FastAPI(title="Fraud Desk API", docs_url="/api/docs", openapi_url="/api/openapi.json")


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float] = Field(max_length=64)

    def checked(self) -> dict[str, float]:
        expected = artifact("model.json")["features"]
        missing = [name for name in expected if name not in self.features]
        if missing:
            raise HTTPException(422, f"Missing features: {', '.join(missing[:6])}")
        if any(abs(v) > 1e9 or v != v for v in self.features.values()):
            raise HTTPException(422, "Feature values must be finite numbers")
        return self.features


class Batch(BaseModel):
    rows: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH)


class NoteRequest(Transaction):
    threshold: float = Field(ge=0, le=1)
    lang: Literal["en", "id"] = "en"


# Per-instance limit for the only route that can spend money on an LLM call.
_hits: dict[str, deque] = defaultdict(deque)


def limit(request: Request, per_minute: int = 12) -> None:
    client = request.headers.get("x-real-ip") or (request.client.host if request.client else "?")
    now, window = time.monotonic(), _hits[client]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= per_minute:
        raise HTTPException(429, "Too many requests. Try again in a minute.")
    window.append(now)


@app.get("/api/health")
def health():
    return {"status": "ok", "trees": len(artifact("model.json")["trees"])}


@app.get("/api/report")
def report():
    return artifact("report.json")


@app.get("/api/stream")
def stream():
    """Held-out demo transactions with their scores. Fraud is over-represented."""
    return [{**row, "score": score(row["features"])} for row in artifact("sample.json")]


@app.post("/api/score")
def score_batch(batch: Batch):
    return {"scores": [score(row.checked()) for row in batch.rows]}


@app.post("/api/explain")
def explain_one(transaction: Transaction):
    features = transaction.checked()
    baseline, contributions = explain(features)
    return {"score": score(features), "baseline": baseline, "contributions": contributions}


@app.post("/api/note")
async def note(body: NoteRequest, request: Request):
    limit(request)
    features = body.checked()
    _, contributions = explain(features)
    return await case_note(score(features), body.threshold, features["amount"],
                           int(features["hour"]), contributions, body.lang)
