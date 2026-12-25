"""Model-written text: Gemini first, Groq when Gemini is missing or fails."""
import os

import httpx

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TIMEOUT = 8


async def _gemini(client: httpx.AsyncClient, key: str, prompt: str) -> str:
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": key},
        json={"contents": [{"parts": [{"text": prompt}]}]})
    response.raise_for_status()
    return response.json()["candidates"][0]["content"]["parts"][0]["text"]


async def _groq(client: httpx.AsyncClient, key: str, prompt: str) -> str:
    response = await client.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": prompt}]})
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


PROVIDERS = (("GEMINI_API_KEY", GEMINI_MODEL, _gemini), ("GROQ_API_KEY", GROQ_MODEL, _groq))


def enabled() -> bool:
    return any(os.getenv(name) for name, _, _ in PROVIDERS)


async def generate(prompt: str) -> tuple[str, str] | None:
    """(text, model name), or None so the caller keeps its template."""
    for name, model, call in PROVIDERS:
        key = os.getenv(name)
        if not key:
            continue
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                text = (await call(client, key, prompt)).strip()
        except (httpx.HTTPError, KeyError, IndexError, TypeError, AttributeError, ValueError):
            continue
        if text:
            return text, model
    return None
