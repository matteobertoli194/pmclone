"""Resolve a Polymarket username (or address) to its proxy wallet."""
from __future__ import annotations

import re

from .http import get_json

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")


def search_profiles(query: str, limit: int = 10) -> list[dict]:
    d = get_json(f"{GAMMA}/public-search", {"q": query, "search_profiles": "true", "limit_per_type": limit})
    out = []
    for p in (d or {}).get("profiles") or []:
        if p.get("proxyWallet"):
            out.append({"name": p.get("name") or p.get("pseudonym"), "pseudonym": p.get("pseudonym"),
                        "address": p["proxyWallet"].lower()})
    return out


def resolve_wallet(query: str) -> tuple[str, str | None]:
    """Return (address, display name) for an address, a username or a profile URL."""
    q = query.strip()
    m = re.search(r"polymarket\.com/(?:@|profile/)([^/?#]+)", q)
    if m:
        q = m.group(1)
    q = q.lstrip("@")
    if ADDRESS_RE.match(q):
        return q.lower(), display_name(q)
    hits = search_profiles(q)
    exact = [h for h in hits if (h["name"] or "").lower() == q.lower()]
    if exact:
        return exact[0]["address"], exact[0]["name"]
    if not hits:
        raise ValueError(f"No Polymarket profile found for '{query}'")
    names = ", ".join(f"{h['name']} ({h['address'][:10]}…)" for h in hits[:5])
    raise ValueError(f"No exact match for '{query}'. Did you mean: {names}")


def display_name(address: str) -> str | None:
    try:
        d = get_json(f"{DATA}/leaderboard", {"user": address.lower(), "time_period": "all"})
        name = ((d or {}).get("data") or {}).get("user_name")
        if name:
            return name
        rows = get_json(f"{DATA}/trades", {"user": address.lower(), "limit": 1}).get("data") or []
        return (rows[0].get("name") or rows[0].get("pseudonym")) if rows else None
    except Exception:
        return None


def leaderboard_entry(address: str, period: str = "month") -> dict:
    try:
        return (get_json(f"{DATA}/leaderboard", {"user": address.lower(), "time_period": period}) or {}).get("data") or {}
    except Exception:
        return {}
