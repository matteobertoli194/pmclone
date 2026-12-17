"""Polymarket data: wallet trades, BTC 5-minute markets and their trade tape."""
from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from .http import cache_get, cached, get_json

DATA = "https://data-api.polymarket.com/v2"
GAMMA = "https://gamma-api.polymarket.com"
SLUG_PREFIX = "btc-updown-5m-"
WINDOW = 300  # seconds
DEFAULT_FEE_RATE = 0.05  # taker fee rate for BTC 5m markets: fee = C * rate * p * (1-p)


def taker_fee(size, price, rate=DEFAULT_FEE_RATE):
    return size * rate * price * (1 - price)


def _paginate(path: str, params: dict) -> list[dict]:
    out: list[dict] = []
    cursor = None
    while True:
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        d = get_json(f"{DATA}{path}", p)
        out.extend(d.get("data") or [])
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return out


# --------------------------------------------------------------------------- wallet

def fetch_user_trades(user: str, start: int, end: int) -> pd.DataFrame:
    """All BTC-5m fills of `user` in [start, end], each tagged maker or taker."""
    user = user.lower()
    base = {"user": user, "start": start, "end": end, "limit": 1000}
    all_rows = _paginate("/trades", {**base, "taker_only": "false"})
    taker_rows = _paginate("/trades", {**base, "taker_only": "true"})

    def key(r):
        return (r["transaction_hash"], r["token_id"], r["side"], round(r["size"], 6), round(r["price"], 6))

    taker_left = Counter(key(r) for r in taker_rows)
    rows = []
    for r in all_rows:
        if not r.get("slug", "").startswith(SLUG_PREFIX):
            continue
        k = key(r)
        is_taker = taker_left[k] > 0
        if is_taker:
            taker_left[k] -= 1
        rows.append({
            "ts": int(r["timestamp"]),
            "window_ts": int(r["slug"].rsplit("-", 1)[1]),
            "slug": r["slug"],
            "condition_id": r["condition_id"],
            "side": r["side"],            # BUY / SELL
            "outcome": r["outcome"],      # Up / Down
            "price": float(r["price"]),
            "size": float(r["size"]),     # shares
            "taker": is_taker,
            "tx": r["transaction_hash"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["usdc"] = df["size"] * df["price"]
    return df.sort_values("ts").reset_index(drop=True)


def fetch_user_conversions(user: str, start: int, end: int) -> pd.DataFrame:
    """SPLIT (1 USDC -> 1 Up + 1 Down) and MERGE (the reverse) on BTC-5m markets.

    They are not trades, but they move cash and shares: ignoring them makes a
    wallet that splits and then sells both sides look like free money.
    """
    rows = _paginate("/activity", {"user": user.lower(), "start": start, "end": end, "limit": 1000,
                                   "type": "SPLIT,MERGE"})
    out = [{"ts": int(r["timestamp"]), "window_ts": int(r["slug"].rsplit("-", 1)[1]), "type": r["type"],
            "size": float(r["size"]), "usdc": float(r.get("usdc_size") or r["size"])}
           for r in rows if (r.get("slug") or "").startswith(SLUG_PREFIX)]
    return pd.DataFrame(out, columns=["ts", "window_ts", "type", "size", "usdc"])


def fetch_profile_name(user: str) -> str | None:
    try:
        d = get_json(f"{DATA}/trades", {"user": user.lower(), "limit": 1})
        rows = d.get("data") or []
        if rows:
            return rows[0].get("name") or rows[0].get("pseudonym")
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- markets

@dataclass
class Market:
    slug: str
    window_ts: int
    condition_id: str
    token_up: str
    token_down: str
    winner: str | None  # "Up" / "Down" / None if unresolved
    fee_rate: float


def _parse_market(m: dict) -> dict:
    outcomes = json.loads(m.get("outcomes") or "[]")
    tokens = json.loads(m.get("clobTokenIds") or "[]")
    prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
    tok = dict(zip(outcomes, tokens))
    winner = None
    if m.get("closed") and prices and max(prices) >= 0.99:
        winner = outcomes[prices.index(max(prices))]
    fs = m.get("feeSchedule") or {}
    rate = float(fs.get("rate", DEFAULT_FEE_RATE)) if m.get("feesEnabled", True) else 0.0
    return {
        "slug": m["slug"],
        "window_ts": int(m["slug"].rsplit("-", 1)[1]),
        "condition_id": m["conditionId"],
        "token_up": tok.get("Up", ""),
        "token_down": tok.get("Down", ""),
        "winner": winner,
        "fee_rate": rate,
    }


def fetch_markets(window_ts_list: list[int], workers: int = 8) -> dict[int, Market]:
    """Gamma metadata for BTC 5m windows (by window start timestamp)."""
    slugs = [f"{SLUG_PREFIX}{ts}" for ts in sorted(set(window_ts_list))]
    out: dict[int, Market] = {}
    missing = []
    # resolved markets are cached one by one
    for s in slugs:
        d = cache_get(f"market:{s}")
        if d is not None:
            out[d["window_ts"]] = Market(**d)
        else:
            missing.append(s)

    def batch(chunk):
        res = []
        for closed in ("true", "false"):
            params = [("slug", s) for s in chunk] + [("closed", closed), ("limit", len(chunk))]
            res += get_json(f"{GAMMA}/markets", params) or []
        return res

    chunks = [missing[i:i + 40] for i in range(0, len(missing), 40)]
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(batch, chunks):
            for m in res:
                d = _parse_market(m)
                if d["winner"] is not None:
                    cached(f"market:{d['slug']}", lambda d=d: d)
                out[d["window_ts"]] = Market(**d)
    return out


def fetch_market_tape(m: Market) -> pd.DataFrame:
    """Every fill (taker side) in a market: ts, outcome, side, price, size."""
    closed = m.winner is not None and m.window_ts + WINDOW < time.time() - 120

    def fetch():
        rows = _paginate("/trades", {"condition": m.condition_id, "limit": 1000})
        return [[int(r["timestamp"]), r["outcome"], r["side"], float(r["price"]), float(r["size"])] for r in rows]

    rows = cached(f"tape:{m.condition_id}", fetch, store=lambda _: closed)
    df = pd.DataFrame(rows, columns=["ts", "outcome", "side", "price", "size"])
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def fetch_tapes(markets: dict[int, Market], workers: int = 8, progress=None) -> dict[int, pd.DataFrame]:
    out = {}
    items = list(markets.items())
    with ThreadPoolExecutor(workers) as ex:
        for i, (ts, df) in enumerate(ex.map(lambda kv: (kv[0], fetch_market_tape(kv[1])), items)):
            out[ts] = df
            if progress:
                progress(i + 1, len(items))
    return out
