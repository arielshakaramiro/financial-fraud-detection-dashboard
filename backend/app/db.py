"""Calls the database functions in supabase/migrations.

Production talks to Supabase over REST with the publishable key and, when the
visitor is signed in, their own token. Tests and local work can point
DATABASE_URL at a plain Postgres instead, which runs the same SQL.
"""
import os

import httpx
from fastapi import HTTPException

ERRORS = {
    "workspace_not_found": (404, "This workspace does not exist or has expired."),
    "transaction_not_found": (404, "That transaction no longer exists."),
    "bad_api_key": (401, "The API key is missing, wrong or revoked."),
    "rate_limited": (429, "Too many requests. Try again in a minute."),
    "too_many_workspaces": (429, "Too many new workspaces right now. Try again later."),
    "too_many_rules": (422, "A workspace can hold 20 rules."),
    "too_many_keys": (422, "A workspace can hold 5 active keys."),
    "batch_too_large": (422, "Send at most 200 transactions at once."),
    "sign_in_required": (401, "Sign in first."),
}


def _fail(message: str, status: int = 502) -> HTTPException:
    for code, (http, text) in ERRORS.items():
        if code in message:
            return HTTPException(http, text)
    if status == 401 or "JWT" in message:
        return HTTPException(401, "Your session expired. Sign in again.")
    return HTTPException(502, "The database did not accept the request.")


def backend() -> str:
    if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
        return "supabase"
    return "postgres" if os.getenv("DATABASE_URL") else "none"


async def rpc(name: str, params: dict, token: str | None = None):
    kind = backend()
    if kind == "supabase":
        key = os.environ["SUPABASE_KEY"]
        headers = {"apikey": key}
        if token:
            headers["authorization"] = f"Bearer {token}"
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.post(f"{os.environ['SUPABASE_URL']}/rest/v1/rpc/{name}",
                                             json=params, headers=headers)
        except httpx.HTTPError as error:
            raise HTTPException(502, "The database did not respond.") from error
        if response.status_code >= 400:
            raise _fail(response.text, response.status_code)
        return response.json() if response.content else None
    if kind == "postgres":
        return _postgres(name, params, token)
    raise HTTPException(503, "No database is configured.")


def _postgres(name: str, params: dict, token: str | None):
    import psycopg
    from psycopg.types.json import Jsonb

    values = [Jsonb(v) if isinstance(v, (dict, list)) else v for v in params.values()]
    arguments = ", ".join(f"{key} => %s" for key in params)
    try:
        with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
            connection.execute("set role anon")
            connection.execute("select set_config('request.jwt.claim.sub', %s, false)", [token or ""])
            return connection.execute(f"select public.{name}({arguments})", values).fetchone()[0]
    except psycopg.Error as error:
        raise _fail(str(error)) from error
