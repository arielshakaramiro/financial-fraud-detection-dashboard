"""The analyst workflow: cases, rules, monitoring, learning and integration."""
import csv
import hashlib
import io
import os
import random
import secrets
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Literal
from urllib.parse import unquote
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import agent, db, llm, llm_stats, webhook
from .decide import MODEL, OPERATORS, backtest, decide, thresholds
from .features import CATEGORY_CODES, CITIES, FEATURES, featurize
from .learn import labelled, recalibrate
from .limits import limit
from .model import artifact, explain
from .monitor import summarise

router = APIRouter(prefix="/api")


class Session:
    def __init__(self, x_workspace: str | None = Header(None), authorization: str | None = Header(None),
                 x_actor: str | None = Header(None)):
        try:
            self.ws = str(UUID(x_workspace or ""))
        except ValueError:
            raise HTTPException(401, "Start a workspace first.") from None
        self.token = bearer(authorization)
        self.actor = unquote(x_actor or "").strip()[:60] or "analyst"

    async def call(self, name: str, **params):
        return await db.rpc(name, {"p_ws": self.ws, **params}, self.token)

    async def rows(self, status: str | None = None, count: int = 2000) -> list[dict]:
        return await self.call("fd_list_transactions", p_status=status, p_limit=count)


def bearer(authorization: str | None) -> str | None:
    scheme, _, token = (authorization or "").partition(" ")
    return token if scheme.lower() == "bearer" and token else None


def public_workspace(workspace: dict) -> dict:
    review, block = thresholds(workspace)
    return {**workspace, "review_at": review, "block_at": block}


def hide_truth(row: dict) -> dict:
    """The simulated outcome stays hidden until a person has decided."""
    return row if row.get("decided_at") else {**row, "truth": None}


@router.get("/config")
def config():
    report = artifact("ops_report.json")
    return {
        "database": db.backend(),
        "auth": {"url": os.getenv("SUPABASE_URL"), "key": os.getenv("SUPABASE_KEY")}
        if db.backend() == "supabase" else None,
        "model": {k: report[k] for k in ("synthetic", "rows", "test_ap", "test_auc", "precision", "recall",
                                          "threshold", "block_threshold", "review_cost")},
        "features": FEATURES, "categories": CATEGORY_CODES, "cities": list(CITIES),
        "llm": llm.enabled(),
    }


# Workspace --------------------------------------------------------------

class NewWorkspace(BaseModel):
    name: str = Field(default="Demo desk", min_length=1, max_length=60)


@router.post("/workspaces")
async def create_workspace(body: NewWorkspace, request: Request, authorization: str | None = Header(None)):
    limit(request, 10, "workspace")
    token = bearer(authorization)
    name = "fd_my_workspace" if token else "fd_create_workspace"
    return public_workspace(await db.rpc(name, {"p_name": body.name}, token))


@router.get("/workspace")
async def get_workspace(session: Session = Depends()):
    return public_workspace(await session.call("fd_get_workspace"))


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold: float | None = Field(None, gt=0, lt=1)
    block_threshold: float | None = Field(None, gt=0, le=1)
    webhook_url: str | None = Field(None, max_length=500)


@router.patch("/workspace")
async def update_workspace(body: Settings, session: Session = Depends()):
    patch = body.model_dump(exclude_unset=True)
    if patch.get("webhook_url"):
        refusal = await webhook.check_url(patch["webhook_url"])
        if refusal:
            raise HTTPException(422, refusal)
    return public_workspace(await session.call("fd_update_workspace", p_patch=patch, p_actor=session.actor))


# Payments ---------------------------------------------------------------

async def store(session: Session, rows: list[dict]) -> dict:
    ids = await session.call("fd_insert_transactions", p_rows=rows)
    workspace = await session.call("fd_get_workspace")
    flagged = [r for r in rows if r["action"] != "approve"]
    hook = await webhook.deliver(workspace, alert(flagged)) if flagged else None
    return {"ids": ids, "count": len(rows), "flagged": len(flagged), "webhook": hook}


def alert(rows: list[dict]) -> dict:
    keys = ("ref", "at", "customer", "merchant", "amount", "score", "action", "rule_hits")
    return {"event": "payments.flagged", "payments": [{k: r[k] for k in keys} for r in rows]}


class Simulate(BaseModel):
    kind: Literal["normal", "drift"] = "normal"
    count: int = Field(60, ge=1, le=150)


@router.post("/sim")
async def simulate(body: Simulate, request: Request, session: Session = Depends()):
    limit(request, 20, "sim")
    workspace = await session.call("fd_get_workspace")
    rules = await session.call("fd_list_rules")
    pool = artifact("ops_pool.json" if body.kind == "normal" else "ops_drift.json")
    now = datetime.now(timezone.utc)
    rows = []
    for i, item in enumerate(random.sample(pool, body.count)):
        row = {k: v for k, v in item.items() if k != "is_fraud"}
        row.update(decide(item["features"], workspace, rules), truth=item["is_fraud"], source="simulator",
                   ref=f"{item['ref']}-{secrets.token_hex(2)}",
                   at=(now - timedelta(seconds=(body.count - i) * 7)).isoformat())
        rows.append(row)
    return await store(session, rows)


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1, max_length=60)
    amount: float = Field(gt=0, le=1e11, description="Rupiah")
    merchant: str = Field(min_length=1, max_length=80)
    category: str
    city: str
    device_id: str = Field(min_length=1, max_length=60)
    online: bool
    home_city: str | None = None
    ref: str | None = Field(None, max_length=60)
    at: datetime | None = None

    @field_validator("category")
    @classmethod
    def known_category(cls, value):
        if value not in CATEGORY_CODES:
            raise ValueError(f"category must be one of {', '.join(CATEGORY_CODES)}")
        return value

    @field_validator("city", "home_city")
    @classmethod
    def known_city(cls, value):
        if value is not None and value not in CITIES:
            raise ValueError(f"city must be one of {', '.join(CITIES)}")
        return value


def prepare(payment: Payment, history: list[dict], workspace: dict, rules: list[dict], source: str) -> dict:
    """Build features from this workspace's earlier payments by the same customer."""
    at = payment.at or datetime.now(timezone.utc)
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    past = [{**h, "at": datetime.fromisoformat(h["at"])} for h in history]
    home = payment.home_city or (history[0]["home_city"] if history else payment.city)
    usual = median(float(h["amount"]) for h in history) if history else None
    txn = {"at": at, "amount": payment.amount, "merchant": payment.merchant, "device": payment.device_id,
           "city": payment.city, "category": payment.category, "online": payment.online}
    features = featurize(txn, {"home_city": home, "usual_amount": usual}, past)
    return {"ref": payment.ref or f"API-{secrets.token_hex(4)}", "at": at.isoformat(),
            "customer": payment.customer_id, "merchant": payment.merchant, "category": payment.category,
            "city": payment.city, "home_city": home, "device": payment.device_id, "amount": payment.amount,
            "online": payment.online, "usual_amount": usual, "features": features, "source": source,
            **decide(features, workspace, rules)}


@router.post("/v1/transactions", tags=["integration"])
async def ingest(payment: Payment, x_api_key: str = Header(..., max_length=80)):
    """Score one payment from your own system. Returns the action to take."""
    digest = hashlib.sha256(x_api_key.encode()).hexdigest()
    context = await db.rpc("fd_key_context", {"p_hash": digest, "p_customer": payment.customer_id})
    row = prepare(payment, context["history"], context["workspace"], context["rules"], "api")
    ids = await db.rpc("fd_key_insert", {"p_hash": digest, "p_rows": [row]})
    if row["action"] != "approve":
        await webhook.deliver(context["workspace"], alert([row]))
    return {"id": ids[0], **{k: row[k] for k in ("ref", "score", "action", "rule_hits")}}


@router.post("/payments")
async def manual(payment: Payment, request: Request, session: Session = Depends()):
    """The same scoring as the public endpoint, for the form in the app."""
    limit(request, 30, "manual")
    workspace = await session.call("fd_get_workspace")
    rules = await session.call("fd_list_rules")
    history = [r for r in await session.rows() if r["customer"] == payment.customer_id][:60]
    row = prepare(payment, history, workspace, rules, "manual")
    result = await store(session, [row])
    return {"id": result["ids"][0], **{k: row[k] for k in ("ref", "score", "action", "rule_hits")}}


# Cases ------------------------------------------------------------------

@router.get("/cases")
async def cases(status: Literal["open", "blocked", "approved", "auto"] | None = None,
                session: Session = Depends()):
    return [hide_truth(row) for row in await session.rows(status, 200)]


@router.get("/cases/{case_id}")
async def case(case_id: int, session: Session = Depends()):
    found = await session.call("fd_get_transaction", p_id=case_id)
    txn = found["transaction"]
    baseline, contributions = explain(txn["features"], MODEL)
    return {**found, "transaction": hide_truth(txn), "history": [hide_truth(h) for h in found["history"]],
            "baseline": baseline, "contributions": contributions}


class Decision(BaseModel):
    decision: Literal["approved", "blocked", "open"]
    note: str = Field("", max_length=500)


@router.post("/cases/{case_id}/decision")
async def decision(case_id: int, body: Decision, session: Session = Depends()):
    await session.call("fd_decide", p_id=case_id, p_decision=body.decision, p_actor=session.actor,
                       p_note=body.note)
    return await case(case_id, session)


class Note(BaseModel):
    note: str = Field(min_length=1, max_length=800)


@router.post("/cases/{case_id}/notes")
async def add_note(case_id: int, body: Note, session: Session = Depends()):
    await session.call("fd_add_note", p_id=case_id, p_actor=session.actor, p_note=body.note)
    return await case(case_id, session)


@router.get("/cases/{case_id}/investigate")
async def investigate(case_id: int, request: Request, lang: Literal["en", "id"] = "en",
                      provider: Literal["auto", "gemini", "groq"] = "auto", session: Session = Depends()):
    limit(request, 10, "investigate")
    found = await session.call("fd_get_transaction", p_id=case_id)
    workspace = await session.call("fd_get_workspace")
    review, block = thresholds(workspace)
    answer, records = await agent.investigate(found, await session.rows(), review, block, lang,
                                              workspace.get("calibration"), provider)
    if records:
        run = secrets.token_hex(6)
        keep = ("provider", "model", "outcome", "latency_ms", "tokens_in", "tokens_out", "retried")
        try:
            await session.call("fd_llm_log", p_rows=[
                {"run": run, "tools": len(r["steps"]), **{k: r[k] for k in keep}} for r in records])
        except HTTPException:
            pass  # A lost log line must not lose the analyst's answer.
    return answer


@router.get("/llm")
async def llm_usage(session: Session = Depends()):
    return {**llm_stats.summarise(await session.call("fd_llm_list")),
            "available": [p.name for p, _ in llm.available()]}


@router.get("/audit")
async def audit(session: Session = Depends()):
    return await session.call("fd_audit", p_limit=60)


@router.post("/reset")
async def reset(session: Session = Depends()):
    await session.call("fd_reset")
    return {"ok": True}


# Rules ------------------------------------------------------------------

class Condition(BaseModel):
    field: str
    op: str
    value: float | str

    def checked(self) -> "Condition":
        if self.field not in FEATURES or self.op not in OPERATORS:
            raise HTTPException(422, "Unknown field or comparison")
        if self.field == "category":
            if self.value not in CATEGORY_CODES or self.op not in ("==", "!="):
                raise HTTPException(422, "Compare category with == or != and a known category")
        elif not isinstance(self.value, float) or self.value != self.value or abs(self.value) > 1e12:
            raise HTTPException(422, "Value must be a number")
        return self


class Rule(BaseModel):
    id: int | None = None
    name: str = Field(min_length=1, max_length=80)
    conditions: list[Condition] = Field(min_length=1, max_length=6)
    action: Literal["review", "block"] = "review"
    enabled: bool = True

    def checked(self) -> dict:
        for condition in self.conditions:
            condition.checked()
        return self.model_dump()


@router.get("/rules")
async def list_rules(session: Session = Depends()):
    return await session.call("fd_list_rules")


@router.post("/rules")
async def save_rule(rule: Rule, session: Session = Depends()):
    return await session.call("fd_save_rule", p_rule=rule.checked(), p_actor=session.actor)


@router.delete("/rules/{rule_id}")
async def delete_rule(rule_id: int, session: Session = Depends()):
    return await session.call("fd_delete_rule", p_id=rule_id, p_actor=session.actor)


@router.post("/rules/backtest")
async def test_rule(rule: Rule, request: Request, session: Session = Depends()):
    limit(request, 30, "backtest")
    return backtest(rule.checked(), await session.call("fd_get_workspace"))


# Monitoring and learning ------------------------------------------------

@router.get("/monitoring")
async def monitoring(session: Session = Depends()):
    rows = await session.rows()
    workspace = await session.call("fd_get_workspace")
    done = labelled(rows)
    return {**summarise(rows), "calibration": workspace["calibration"], "labels": len(done),
            "label_fraud": sum(r["status"] == "blocked" for r in done)}


@router.post("/learn")
async def learn(request: Request, session: Session = Depends()):
    limit(request, 6, "learn")
    workspace = await session.call("fd_get_workspace")
    result = recalibrate(await session.rows(), workspace["calibration"], thresholds(workspace)[0])
    if result["applied"]:
        await session.call("fd_update_workspace", p_patch={"calibration": result["candidate"]},
                           p_actor=session.actor)
    return result


@router.delete("/learn")
async def forget(session: Session = Depends()):
    await session.call("fd_update_workspace", p_patch={"calibration": None}, p_actor=session.actor)
    return {"ok": True}


@router.post("/learn/demo-labels")
async def demo_labels(request: Request, session: Session = Depends()):
    """Demo helper: decide up to 40 simulated cases using their known outcome."""
    limit(request, 4, "demo")
    waiting = [r for r in await session.rows() if r["truth"] is not None and not r["decided_at"]]
    fraud = [r for r in waiting if r["truth"] == 1][:20]
    honest = sorted((r for r in waiting if r["truth"] == 0), key=lambda r: -r["score"])[:40 - len(fraud)]
    for row in fraud + honest:
        await session.call("fd_decide", p_id=row["id"], p_decision="blocked" if row["truth"] else "approved",
                           p_actor="demo helper", p_note="filled from the simulated outcome")
    return {"count": len(fraud) + len(honest)}


@router.get("/labels.csv", response_class=PlainTextResponse)
async def export_labels(session: Session = Depends()):
    """Analyst decisions in the shape ml/train_ops.py accepts."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([*FEATURES, "label"])
    for row in labelled(await session.rows()):
        writer.writerow([*(row["features"][f] for f in FEATURES), int(row["status"] == "blocked")])
    return PlainTextResponse(out.getvalue(), headers={"content-disposition": "attachment; filename=labels.csv"})


# Keys -------------------------------------------------------------------

@router.get("/keys")
async def keys(session: Session = Depends()):
    return await session.call("fd_list_keys")


@router.post("/keys")
async def create_key(request: Request, session: Session = Depends()):
    limit(request, 6, "keys")
    key = "fd_" + secrets.token_urlsafe(30)
    await session.call("fd_create_key", p_prefix=key[:9], p_hash=hashlib.sha256(key.encode()).hexdigest(),
                       p_actor=session.actor)
    return {"key": key}


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: int, session: Session = Depends()):
    await session.call("fd_revoke_key", p_id=key_id, p_actor=session.actor)
    return {"ok": True}
