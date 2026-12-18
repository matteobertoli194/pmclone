"""Base rate for "buy the near-certain side in the last seconds" (study Type A).

    pmclone baserate --start <ts> --end <ts>

For every BTC 5m market in [start, end): find the trades in the last `last_s` seconds
before the close at price >= p on one side, and check whether that side lost.

- Per market, first crossing: the first such trade sets the side (one observation per
  market, so markets are independent). q = share of those markets where that side won.
  Buying at exactly p earns q/p - 1 per $ (maker, no fee); break-even price = q.
  95% CI on q: Clopper-Pearson; on the return: transformed from the CI on q.
- Per $, all qualifying trades: return per $ for the buyer at the traded price
  (taker buyers pay the fee), 95% CI by bootstrap over markets.
- Split by who bought: "maker bought" = the taker SOLD that side (a resting bid filled,
  what Type A bots do); "taker bought" = the taker paid the ask.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from .http import ROOT
from .pipeline import fmt_period
from .polymarket import WINDOW, fetch_markets, fetch_tapes

THRESHOLDS = (0.99, 0.995, 0.999)
FEE_RATE = 0.05


def qualifying_trades(tapes: dict, markets: dict, last_s: int = 30, p_min: float = 0.99) -> pd.DataFrame:
    """Trades with <= last_s seconds left (before the close) at price >= p_min, with the outcome."""
    rows = []
    for w, tp in tapes.items():
        m = markets.get(w)
        if m is None or m.winner not in ("Up", "Down") or tp is None or not len(tp):
            continue
        left = w + WINDOW - tp["ts"].to_numpy()
        sel = (left > 0) & (left <= last_s) & (tp["price"].to_numpy() >= p_min)
        if sel.any():
            t = tp[sel].copy()
            t["window_ts"], t["secs_left"], t["won"] = w, left[sel], (t["outcome"] == m.winner).to_numpy()
            rows.append(t)
    cols = ["ts", "outcome", "side", "price", "size", "window_ts", "secs_left", "won"]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def first_crossing(q: pd.DataFrame, p: float, who: str = "any") -> dict:
    """One observation per market: the first trade at >= p; did its side win?"""
    t = q[q["price"] >= p]
    if who == "maker":
        t = t[t["side"] == "SELL"]          # taker sold -> a resting bid (maker) bought
    elif who == "taker":
        t = t[t["side"] == "BUY"]
    first = t.sort_values("ts").groupby("window_ts").first()
    n, k = len(first), int(first["won"].sum())
    out = {"threshold": p, "who": who, "markets": n, "losses": n - k}
    if n == 0:
        return out
    qh = k / n
    lo, hi = clopper_pearson(k, n)
    out.update({"loss_rate": 1 - qh, "loss_rate_lo": 1 - hi, "loss_rate_hi": 1 - lo,
                "break_even_price": qh, "break_even_lo": lo, "break_even_hi": hi,
                "return_per_usd": qh / p - 1, "return_lo": lo / p - 1, "return_hi": hi / p - 1})
    return out


def per_dollar(q: pd.DataFrame, lo_p: float, hi_p: float, who: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Return per $ for buyers of every qualifying trade with price in [lo_p, hi_p); bootstrap over markets."""
    t = q[(q["price"] >= lo_p) & (q["price"] < hi_p)]
    if who == "maker":
        t, fee = t[t["side"] == "SELL"], 0.0
    else:
        t, fee = t[t["side"] == "BUY"], FEE_RATE
    out = {"price_band": f"[{lo_p}, {hi_p})", "who": who, "trades": len(t), "markets": t["window_ts"].nunique()}
    if t.empty:
        return out
    usd = (t["price"] * t["size"]).to_numpy()
    pnl = np.where(t["won"], t["size"] * (1 - t["price"]), -usd) - fee * t["size"] * t["price"] * (1 - t["price"])
    g = pd.DataFrame({"w": t["window_ts"].to_numpy(), "usd": usd, "pnl": pnl}).groupby("w").sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    boot = g["pnl"].to_numpy()[idx].sum(1) / g["usd"].to_numpy()[idx].sum(1)
    out.update({"usd": float(g["usd"].sum()), "return_per_usd": float(g["pnl"].sum() / g["usd"].sum()),
                "return_lo": float(np.percentile(boot, 2.5)), "return_hi": float(np.percentile(boot, 97.5)),
                "loss_markets": int((g["pnl"] < 0).sum())})
    return out


def run(start: int, end: int, last_s: int = 30, workers: int = 8, out: Path | None = None,
        log: Callable[[str], None] = print) -> Path:
    windows = list(range((start // WINDOW) * WINDOW, end, WINDOW))
    markets = fetch_markets(windows, workers)
    resolved = {w: m for w, m in markets.items() if m.winner in ("Up", "Down")}
    log(f"{len(resolved)} resolved markets · {fmt_period(windows[0], windows[-1])}")
    tapes = fetch_tapes(resolved, workers,
                        progress=lambda i, n: log(f"tapes {i}/{n}") if i % 1000 == 0 or i == n else None)
    q = qualifying_trades(tapes, resolved, last_s, min(THRESHOLDS))
    log(f"{len(q)} trades at >= {min(THRESHOLDS)} with <= {last_s}s left, in {q['window_ts'].nunique()} markets")
    fc = pd.DataFrame([first_crossing(q, p, who) for p in THRESHOLDS for who in ("any", "maker", "taker")])
    bands = [(0.99, 0.995), (0.995, 0.999), (0.999, 1.0001)]
    pdl = pd.DataFrame([per_dollar(q, a, b, who) for a, b in bands for who in ("maker", "taker")])
    stamp = datetime.fromtimestamp(end, timezone.utc).strftime("%Y%m%d_%H%M")
    out = out or ROOT / "reports" / f"baserate_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / "first_crossing.csv", index=False)
    pdl.to_csv(out / "per_dollar.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "period": fmt_period(windows[0], windows[-1]), "markets": len(resolved), "last_seconds": last_s,
        "markets_with_a_qualifying_trade": int(q["window_ts"].nunique())}, indent=2))
    log(f"results: {out}")
    return out
