"""Short case note for a reviewer. Uses Gemini when a key is set, else a template."""
import os

import httpx

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
LANGUAGES = {"en": "English", "id": "Indonesian"}


def _drivers(contributions: dict[str, float], sign: int) -> list[str]:
    ranked = sorted(contributions.items(), key=lambda kv: -sign * kv[1])
    return [name for name, value in ranked[:3] if value * sign > 0.05]


def template_note(score: float, threshold: float, amount: float, hour: int,
                  contributions: dict[str, float], lang: str) -> str:
    up, down = _drivers(contributions, 1), _drivers(contributions, -1)
    flagged = score >= threshold
    if lang == "id":
        lines = [
            f"Skor risiko {score:.1%}, {'di atas' if flagged else 'di bawah'} ambang {threshold:.1%}.",
            f"Nilai transaksi EUR {amount:,.2f}, sekitar jam ke-{hour} dalam siklus 24 jam data.",
            f"Yang menaikkan skor: {', '.join(up) or 'tidak ada yang berarti'}.",
            f"Yang menurunkan skor: {', '.join(down) or 'tidak ada yang berarti'}.",
            "Saran: verifikasi ke pemegang kartu sebelum diteruskan." if flagged
            else "Saran: tidak perlu ditinjau pada ambang ini.",
        ]
    else:
        lines = [
            f"Risk score {score:.1%}, {'above' if flagged else 'below'} the {threshold:.1%} threshold.",
            f"Amount EUR {amount:,.2f}, around hour {hour} of the dataset's 24-hour cycle.",
            f"Pushing the score up: {', '.join(up) or 'nothing material'}.",
            f"Pulling it down: {', '.join(down) or 'nothing material'}.",
            "Suggested action: confirm with the cardholder before releasing." if flagged
            else "Suggested action: no review needed at this threshold.",
        ]
    return " ".join(lines)


async def case_note(score: float, threshold: float, amount: float, hour: int,
                    contributions: dict[str, float], lang: str) -> dict:
    fallback = template_note(score, threshold, amount, hour, contributions, lang)
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return {"note": fallback, "source": "template"}
    top = sorted(contributions.items(), key=lambda kv: -abs(kv[1]))[:5]
    prompt = (
        f"Write a case note of at most 70 words in {LANGUAGES[lang]} for a card fraud reviewer. "
        "Use only the facts below. Features named V1 to V28 are anonymised components: "
        "never say or guess what they mean. Do not state that the transaction is fraud.\n"
        f"score={score:.4f} threshold={threshold:.4f} amount_eur={amount:.2f} hour={hour}\n"
        "contributions in log-odds: " + ", ".join(f"{k}={v:+.2f}" for k, v in top)
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=12) as client:
            response = await client.post(url, headers={"x-goog-api-key": key},
                                         json={"contents": [{"parts": [{"text": prompt}]}]})
            response.raise_for_status()
            text = response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return {"note": fallback, "source": "template"}
    return {"note": text, "source": MODEL} if text else {"note": fallback, "source": "template"}
