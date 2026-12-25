"""A small per-instance request limit. The database enforces the hard caps."""
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

_hits: dict[str, deque] = defaultdict(deque)


def limit(request: Request, per_minute: int = 12, bucket: str = "note") -> None:
    client = request.headers.get("x-real-ip") or (request.client.host if request.client else "?")
    now, window = time.monotonic(), _hits[f"{bucket}:{client}"]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= per_minute:
        raise HTTPException(429, "Too many requests. Try again in a minute.")
    window.append(now)
