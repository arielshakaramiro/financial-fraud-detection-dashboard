"""Tell an outside system about flagged payments, without becoming an open proxy."""
import asyncio
import hashlib
import hmac
import ipaddress
import json
import socket
from urllib.parse import urlsplit

import httpx


async def check_url(url: str) -> str | None:
    """Return why a webhook URL is refused, or None when it is acceptable."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        return "That is not a valid URL."
    if parts.scheme != "https" or not parts.hostname or parts.username or port not in (None, 443):
        return "Use a plain https URL on port 443."
    try:
        found = await asyncio.get_running_loop().getaddrinfo(parts.hostname, 443, type=socket.SOCK_STREAM)
    except OSError:
        return "That host name does not resolve."
    if not all(ipaddress.ip_address(item[4][0]).is_global for item in found):
        return "Private and local addresses are not allowed."
    return None


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def deliver(workspace: dict, payload: dict) -> str | None:
    """Post once. Returns a short delivery result, or None when no hook is set."""
    url = workspace.get("webhook_url")
    if not url:
        return None
    refusal = await check_url(url)
    if refusal:
        return refusal
    body = json.dumps(payload, separators=(",", ":"), default=str).encode()
    headers = {"content-type": "application/json",
               "x-frauddesk-signature": sign(workspace["webhook_secret"], body)}
    try:
        async with httpx.AsyncClient(timeout=4, follow_redirects=False) as client:
            response = await client.post(url, content=body, headers=headers)
    except httpx.HTTPError:
        return "failed"
    return str(response.status_code)
