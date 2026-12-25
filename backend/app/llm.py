"""Gemini and Groq behind one small interface, with native tool calling.

A Chat holds one conversation in the provider's own message format. It is never
moved between providers: when one fails, the caller starts again on the next.
"""
import json
import os
import re
from dataclasses import dataclass, field

import httpx

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TIMEOUT = 8
ERRORS = (httpx.HTTPError, KeyError, IndexError, TypeError, AttributeError, ValueError)


@dataclass
class Call:
    id: str | None
    name: str
    args: dict


@dataclass
class Reply:
    text: str = ""
    calls: list[Call] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


class Gemini:
    name, key_name = "gemini", "GEMINI_API_KEY"

    def __init__(self, prompt: str, tools: list[dict] | None = None):
        self.model = GEMINI_MODEL
        self.contents = [{"role": "user", "parts": [{"text": prompt}]}]
        self.tools = [{"functionDeclarations": [
            {k: v for k, v in t.items() if k != "parameters" or v["properties"]} for t in tools]}] if tools else None

    async def step(self, client: httpx.AsyncClient, key: str) -> Reply:
        body = {"contents": self.contents, **({"tools": self.tools} if self.tools else {})}
        response = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": key}, json=body)
        response.raise_for_status()
        data = response.json()
        content = data["candidates"][0]["content"]
        # Kept verbatim: thinking models sign their parts and want them back.
        self.contents.append(content)
        usage = data.get("usageMetadata", {})
        reply = Reply(tokens_in=usage.get("promptTokenCount", 0),
                      tokens_out=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0))
        for part in content.get("parts", []):
            if "functionCall" in part:
                call = part["functionCall"]
                reply.calls.append(Call(call.get("id"), call["name"], call.get("args") or {}))
            elif not part.get("thought"):
                reply.text += part.get("text", "")
        return reply

    def answer(self, results: list[tuple[Call, dict]]):
        self.contents.append({"role": "user", "parts": [
            {"functionResponse": {"name": c.name, "response": r, **({"id": c.id} if c.id else {})}}
            for c, r in results]})

    def say(self, text: str):
        self.contents.append({"role": "user", "parts": [{"text": text}]})


class Groq:
    name, key_name = "groq", "GROQ_API_KEY"

    def __init__(self, prompt: str, tools: list[dict] | None = None):
        self.model = GROQ_MODEL
        self.messages = [{"role": "user", "content": prompt}]
        self.tools = [{"type": "function", "function": t} for t in tools] if tools else None

    async def step(self, client: httpx.AsyncClient, key: str) -> Reply:
        body = {"model": self.model, "messages": self.messages,
                **({"tools": self.tools} if self.tools else {})}
        # Groq answers 400 when the model writes a malformed tool call. Nothing was
        # added to the conversation, so asking again is safe.
        for _ in range(3):
            response = await client.post("https://api.groq.com/openai/v1/chat/completions",
                                         headers={"Authorization": f"Bearer {key}"}, json=body)
            if response.status_code != 400:
                break
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        self.messages.append({"role": "assistant", "content": message.get("content") or "",
                              **({"tool_calls": calls} if calls else {})})
        usage = data.get("usage", {})
        return Reply(message.get("content") or "",
                     [Call(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                      for c in calls],
                     usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    def answer(self, results: list[tuple[Call, dict]]):
        self.messages += [{"role": "tool", "tool_call_id": c.id, "content": json.dumps(r)} for c, r in results]

    def say(self, text: str):
        self.messages.append({"role": "user", "content": text})


PROVIDERS = (Gemini, Groq)


def available(prefer: str = "auto") -> list[tuple[type, str]]:
    """Providers with a key, in the order to try them. Naming one tries only that one."""
    return [(p, os.environ[p.key_name]) for p in PROVIDERS
            if os.getenv(p.key_name) and prefer in ("auto", p.name)]


def enabled() -> bool:
    return bool(available())


def reason(error: Exception) -> str:
    """A short label for the log. Never the message, which can echo the request."""
    if isinstance(error, httpx.HTTPStatusError):
        try:
            code = str(error.response.json()["error"]["code"])
        except ERRORS:
            code = ""
        status = f"http_{error.response.status_code}"
        return f"{status}:{code}" if re.fullmatch("[a-z_]{3,40}", code) else status
    return "timeout" if isinstance(error, httpx.TimeoutException) else "bad_response"


async def generate(prompt: str) -> tuple[str, str] | None:
    """(text, model name), or None so the caller keeps its template."""
    for provider, key in available():
        chat = provider(prompt)
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                text = (await chat.step(client, key)).text.strip()
        except ERRORS:
            continue
        if text:
            return text, chat.model
    return None
