"""Find and rank the wallets that trade BTC 5-minute markets.

1. sample every k-th window of the period and collect who traded in it;
2. take the most frequent wallets as candidates;
3. reconstruct each candidate's full PnL over the period and rank by
   consistency (t-statistic of per-window PnL), not just total profit.
"""
from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import pandas as pd

from . import analysis
from .http import cached
from .pipeline import fmt_period, period_bounds
from .polymarket import WINDOW, _paginate, fetch_markets, fetch_user_conversions, fetch_user_trades


def _participants(m) -> list[list]:
    closed = m.winner is not None and m.window_ts + WINDOW < time.time() - 120

    def fetch():
        rows = _paginate("/trades", {"condition": m.condition_id, "limit": 1000, "taker_only": "false"})
        return [[r["proxy_wallet"].lower(), r.get("name") or r.get("pseudonym") or ""] for r in rows]

    return cached(f"participants:{m.condition_id}", fetch, store=lambda _: closed)


def wallet_stats(user: str, start: int, end: int, markets: dict, n_boot: int = 500) -> dict | None:
    t = fetch_user_trades(user, start, end + WINDOW)
    if t.empty:
        return None
    t = t[(t.window_ts >= start) & (t.window_ts <= end) & t.window_ts.isin(markets.keys())]
    if t.empty:
        return None
    t = analysis.add_fees(t, markets)
    conv = fetch_user_conversions(user, start, end + WINDOW)
    w = analysis.window_pnl(t, markets, conv).dropna(subset=["pnl"])
    if len(w) < 2:
        return None
    p = w["pnl"].to_numpy()
    rng = np.random.default_rng(0)
    boot = np.array([p[rng.integers(0, len(p), len(p))].sum() for _ in range(n_boot)])
    day = pd.Series(p, index=(w.index // 86400)).groupby(level=0).sum()
    sd = p.std(ddof=1)
    return {
        "wallet": user,
        "windows": len(w),
        "fills": len(t),
        "volume_usdc": t["usdc"].sum(),
        "pnl": p.sum(),
        "pnl_lo": np.percentile(boot, 2.5),
        "pnl_hi": np.percentile(boot, 97.5),
        "roi": p.sum() / max(t.loc[t.side == "BUY", "usdc"].sum() + w["split_usdc"].sum(), 1e-9),
        "split_usdc": w["split_usdc"].sum(),
        "t_stat": p.mean() / sd * np.sqrt(len(p)) if sd > 0 else np.nan,
        "win_rate": (p > 0).mean(),
        "green_days": f"{(day > 0).sum()}/{len(day)}",
        "taker_frac": t["taker"].mean(),
        "avg_buy_price": t.loc[t.side == "BUY", "price"].mean(),
    }


def scan(days: float = 3, sample_every: int = 6, candidates: int = 40, min_windows: int = 30,
         end: int | None = None, workers: int = 8, log: Callable[[str], None] = print) -> pd.DataFrame:
    start, end = period_bounds(days, end)
    log(f"scanning BTC 5m wallets · {fmt_period(start, end)}")
    windows = list(range(start, end + 1, WINDOW))
    markets = fetch_markets(windows, workers)
    sample = [markets[w] for w in windows[::sample_every] if w in markets]
    log(f"collecting participants from {len(sample)} sampled windows")

    seen: Counter = Counter()
    names: dict[str, str] = {}
    with ThreadPoolExecutor(workers) as ex:
        for rows in ex.map(_participants, sample):
            for wallet, name in rows:
                if name:
                    names.setdefault(wallet, name)
            seen.update({r[0] for r in rows})
    cands = [w for w, _ in seen.most_common(candidates)]
    log(f"{len(seen)} distinct wallets, analysing the {len(cands)} most active")

    out = []
    with ThreadPoolExecutor(max(1, workers // 2)) as ex:
        for i, st in enumerate(ex.map(lambda u: wallet_stats(u, start, end, markets), cands)):
            if st is not None:
                st["name"] = names.get(st["wallet"], "")
                st["seen_in_sample"] = seen[st["wallet"]]
                out.append(st)
            if (i + 1) % 10 == 0:
                log(f"analysed {i + 1}/{len(cands)} wallets")
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df = df[df.windows >= min_windows].sort_values("t_stat", ascending=False).reset_index(drop=True)
    df.index += 1
    df["edge"] = np.where(df.pnl_lo > 0, "significant", np.where(df.pnl_hi < 0, "losing", "unclear"))
    df["style"] = np.where(df.taker_frac >= 0.5, "taker", "maker")
    cols = ["name", "wallet", "style", "edge", "t_stat", "pnl", "pnl_lo", "pnl_hi", "roi", "windows", "fills",
            "volume_usdc", "win_rate", "green_days", "taker_frac", "avg_buy_price"]
    return df[cols]
