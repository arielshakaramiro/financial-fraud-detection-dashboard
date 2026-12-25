"""Turn the per-attempt log into the numbers on the monitoring page."""
from statistics import median


def summarise(rows: list[dict]) -> dict:
    """`rows` are newest first. Attempts of one investigation share a `run`."""
    runs: dict[str, list[dict]] = {}
    for row in rows:
        runs.setdefault(row["run"], []).append(row)
    providers = []
    for name in sorted({r["provider"] for r in rows}):
        mine = [r for r in rows if r["provider"] == name]
        good = [r for r in mine if r["outcome"] == "ok"]
        failures: dict[str, int] = {}
        for row in mine:
            if row["outcome"] != "ok":
                failures[row["outcome"]] = failures.get(row["outcome"], 0) + 1
        providers.append({
            "provider": name, "model": mine[0]["model"], "attempts": len(mine), "ok": len(good),
            "failures": failures, "retried": sum(r["retried"] for r in mine),
            "latency_p50": round(median(r["latency_ms"] for r in good)) if good else None,
            "tokens_in": sum(r["tokens_in"] for r in mine), "tokens_out": sum(r["tokens_out"] for r in mine),
        })
    answered = [next((r for r in group if r["outcome"] == "ok"), None) for group in runs.values()]
    return {"runs": len(runs), "providers": providers,
            "fallback": sum(bool(r) and len(group) > 1 for r, group in zip(answered, runs.values())),
            "template": sum(r is None for r in answered),
            "recent": rows[:8]}
