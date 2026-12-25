import asyncio

import httpx
import pytest

from app import llm


@pytest.fixture
def replies(monkeypatch):
    """Answer by host: a string is the model's text, an int is an HTTP error."""
    table, called = {}, []

    async def post(self, url, **kwargs):
        host = httpx.URL(url).host
        called.append(host)
        reply = table[host]
        request = httpx.Request("POST", url)
        if isinstance(reply, int):
            return httpx.Response(reply, request=request)
        body = ({"candidates": [{"content": {"parts": [{"text": reply}]}}]} if "google" in host
                else {"choices": [{"message": {"content": reply}}]})
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("GROQ_API_KEY", "q")
    return table, called


GOOGLE, GROQ = "generativelanguage.googleapis.com", "api.groq.com"


def run():
    return asyncio.run(llm.generate("hello"))


def test_gemini_answers_first(replies):
    table, called = replies
    table[GOOGLE] = "from gemini"
    assert run() == ("from gemini", llm.GEMINI_MODEL)
    assert called == [GOOGLE]


@pytest.mark.parametrize("failure", [401, 429, "  "])
def test_groq_covers_a_failed_or_empty_gemini(replies, failure):
    table, _ = replies
    table.update({GOOGLE: failure, GROQ: "from groq"})
    assert run() == ("from groq", llm.GROQ_MODEL)


def test_template_is_kept_when_both_fail(replies):
    table, called = replies
    table.update({GOOGLE: 500, GROQ: 500})
    assert run() is None
    assert called == [GOOGLE, GROQ]


def test_groq_works_alone(replies, monkeypatch):
    table, called = replies
    monkeypatch.delenv("GEMINI_API_KEY")
    table[GROQ] = "from groq"
    assert run() == ("from groq", llm.GROQ_MODEL)
    assert called == [GROQ]
