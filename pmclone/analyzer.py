"""Fast trader analysis for the web app: PnL with a confidence interval, strategy type, profit sources,
and percentiles against the study wallets.

No clone is trained and no market tapes or BTC prices are loaded, so a 3-day analysis needs only the
wallet's own fills, its splits/merges and the metadata of the markets it traded.

The strategy types are heuristics derived from the study (docs: README, "Two strategy types"): simple
thresholds on behaviour that reproduce the clusters found among the 13 consistently profitable wallets.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import analysis
from .insights import STUDY_DAYS, base_rate, load_reference
from .pipeline import fmt_period, period_bounds
from .polymarket import WINDOW, fetch_markets, fetch_user_conversions, fetch_user_trades
from .profiles import resolve_wallet
from .profitable import pnl_ci

# ---- type heuristics (derived from the study's week-3 profiles of the 13 survivors)
STUDY_MIN_WINDOWS = 100          # per 7 days, as in the study's universe filter
NEAR_CERTAIN = 0.95              # a buy at or above this price is "near-certain"
A_MIN_NEAR_CERTAIN_SHARE = 0.70  # Type A: >= 70% of buy dollars at >= 0.95 ...
A_MAX_SECS_LEFT = 90             # ... and the median first fill <= 90 s before the close
B_MIN_SECS_LEFT = 180            # Type B: median first fill >= 180 s before the close ...
B_MIN_BOTH_SIDES = 0.30          # ... and both Up and Down bought in >= 30% of windows
BIG_Q = 0.95

TYPES = {
    "A_maker": "Type A – resting bids (maker)",
    "A_taker": "Type A – taking (taker)",
    "B": "Type B – two-sided early trader",
    "taker": "Taker",
    "other_maker": "Other maker",
    "occasional": "Occasional",
}


@dataclass
class Analysis:
    user: str
    name: str | None
    days: int
    start: int
    end: int
    period: str
    trades: pd.DataFrame
    win: pd.DataFrame
    profile: dict
    kind: dict
    verdict: dict
    percentiles: dict
    timings: dict = field(default_factory=dict)


def min_windows(days: float) -> int:
    return math.ceil(STUDY_MIN_WINDOWS * days / STUDY_DAYS)


# ------------------------------------------------------------------ profile

def quick_profile(t: pd.DataFrame, w: pd.DataFrame, days: float, n_boot: int = 2000) -> dict:
    """Behaviour and PnL from fills with fees (analysis.add_fees) and window PnL (analysis.window_pnl)."""
    res = w.dropna(subset=["pnl"])
    vol = float(t["usdc"].sum())
    buys = t[t.side == "BUY"]
    bvol = float(buys["usdc"].sum())
    nc = buys[buys.price >= NEAR_CERTAIN]
    traded = w[w["n_fills"] > 0]
    secs_left = WINDOW - traded["first_rel_t"]
    pnl, lo, hi = pnl_ci(res["pnl"].to_numpy(), n_boot=n_boot) if len(res) else (0.0, np.nan, np.nan)

    b = res["buy_usdc"].astype(float)
    thr = float(b[b > 0].quantile(BIG_Q)) if (b > 0).any() else np.nan
    large = b > thr
    mostly_taker = res["taker_frac"] >= 0.5
    day = res["pnl"].groupby(res.index // 86400).sum()
    return {
        "fills": len(t), "windows": int(len(traded)), "windows_with_pnl": int(len(res)),
        "windows_per_day": len(traded) / days, "volume": vol,
        "pnl": pnl, "pnl_lo": lo, "pnl_hi": hi,
        "pnl_per_window": pnl / len(res) if len(res) else np.nan,
        "roi": pnl / vol if vol else np.nan,
        "fees": float(t["fee"].sum()),
        "taker_share": float(t.loc[t.taker, "usdc"].sum() / vol) if vol else np.nan,
        "sell_share": float(t.loc[t.side == "SELL", "usdc"].sum() / vol) if vol else np.nan,
        "near_certain_share": float(nc["usdc"].sum() / bvol) if bvol else 0.0,
        "near_certain_maker_share": float(nc.loc[~nc.taker, "usdc"].sum() / nc["usdc"].sum()) if len(nc) else np.nan,
        "entry_secs_left": float(secs_left.median()) if len(secs_left) else np.nan,
        "both_sides_frac": float((buys.groupby("window_ts")["outcome"].nunique() > 1).mean()) if len(buys) else 0.0,
        "buy_vwap": float((buys.price * buys["usdc"]).sum() / bvol) if bvol else np.nan,
        "fills_per_window": len(t) / max(len(traded), 1),
        "median_fill_usdc": float(t["usdc"].median()) if len(t) else np.nan,
        "win_rate_windows": float((res["pnl"] > 0).mean()) if len(res) else np.nan,
        "losing_windows": int((res["pnl"] < 0).sum()),
        "green_days": f"{int((day > 0).sum())}/{len(day)}",
        # where the profit comes from
        "pnl_hedged": float(res["pnl_hedged"].sum()), "pnl_directional": float(res["pnl_directional"].sum()),
        "bet_threshold_usdc": thr,
        "pnl_typical_bets": float(res.loc[~large, "pnl"].sum()), "pnl_large_bets": float(res.loc[large, "pnl"].sum()),
        "windows_large_bets": int(large.sum()),
        "pnl_maker_windows": float(res.loc[~mostly_taker, "pnl"].sum()),
        "pnl_taker_windows": float(res.loc[mostly_taker, "pnl"].sum()),
    }


# ------------------------------------------------------------------ type, verdict, percentiles

def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def classify(p: dict, days: float) -> dict:
    """Strategy type by heuristics derived from the study, checked in order:
    occasional, Type A (maker / taker), Type B, taker, other maker."""
    need = min_windows(days)
    evidence = {
        "windows traded": f"{p['windows']} (study threshold {need} for {days:g} days)",
        "buy $ at ≥ 0.95": f"{p['near_certain_share']:.0%}",
        "median first fill": secs_text(p["entry_secs_left"]),
        "windows with both sides bought": f"{p['both_sides_frac']:.0%}",
        "taker share of volume": f"{p['taker_share']:.0%}",
    }
    if p["windows"] < need:
        key = "occasional"
        text = (f"Traded {p['windows']} windows in {days:g} days, fewer than the {need} the study required to judge a "
                f"wallet: the numbers below are noisy.")
    elif p["near_certain_share"] >= A_MIN_NEAR_CERTAIN_SHARE and p["entry_secs_left"] <= A_MAX_SECS_LEFT:
        br = base_rate(0.99)
        if (p["near_certain_maker_share"] or 0) >= 0.5:
            key, r = "A_maker", br["maker"]
            text = ("Buys the side already priced at 0.95+ in the last seconds of each window, with resting bids. "
                    f"This is the one pattern with a proven edge in our study: across {r['markets']:,} markets, a "
                    f"resting bid filled at 0.99 in the last 30 s lost {r['loss_rate']:.2%} of the time "
                    f"[{r['loss_rate_lo']:.2%}, {r['loss_rate_hi']:.2%}], a return of {_pct(r['return_per_usd'])} per $ "
                    f"[{_pct(r['return_lo'])}, {_pct(r['return_hi'])}].")
        else:
            key, r = "A_taker", br["taker"]
            text = ("Buys the side already priced at 0.95+ in the last seconds of each window, but pays the ask. "
                    f"Our base rate shows no average edge for this: takers paying 0.99 in the last 30 s lost "
                    f"{r['loss_rate']:.2%} of the time [{r['loss_rate_lo']:.2%}, {r['loss_rate_hi']:.2%}] across "
                    f"{r['markets']:,} markets, a return of {_pct(r['return_per_usd'])} per $ "
                    f"[{_pct(r['return_lo'])}, {_pct(r['return_hi'])}].")
    elif p["entry_secs_left"] >= B_MIN_SECS_LEFT and p["both_sides_frac"] >= B_MIN_BOTH_SIDES:
        key = "B"
        text = (f"Buys both Up and Down in {p['both_sides_frac']:.0%} of its windows, starting early (median "
                f"{p['entry_secs_left'] / 60:.1f} min before close), like a market maker. In the study, none of the 7 "
                "consistently profitable wallets of this type stayed significantly profitable in the unseen week.")
    elif p["taker_share"] >= 0.5:
        key = "taker"
        text = ("Mostly takes liquidity, without the last-seconds 0.95+ pattern of Type A or the early two-sided "
                "pattern of Type B. Only 2 of 2,393 taker wallets in the study were profitable in two consecutive weeks.")
    else:
        key = "other_maker"
        text = ("Mostly trades with resting orders, but neither the last-seconds 0.95+ pattern of Type A nor the "
                "early two-sided pattern of Type B.")
    return {"key": key, "label": TYPES[key], "text": text, "evidence": evidence}


def secs_text(secs_left: float) -> str:
    if np.isnan(secs_left):
        return "n/a"
    return f"{secs_left:.0f} s before close" if secs_left >= 0 else f"{-secs_left:.0f} s after close (before resolution)"


def verdict(pnl: float, lo: float, hi: float, windows: int | None = None, need: int = 0,
            losing_windows: int | None = None) -> dict:
    """'Profitable beyond luck' if the 95% CI is above 0, 'Losing' if below 0, otherwise not distinguishable.
    With fewer windows than the study required, never 'profitable beyond luck'. A caveat is added when no
    window lost: a bootstrap cannot account for rare losses that did not happen in the sample."""
    notes = []
    if losing_windows == 0 and windows:
        notes.append("No window lost money in this period, so the interval cannot account for rare losses: at 0.99 "
                     "a single loss costs about 100 wins.")
    if windows is not None and windows < need:
        return {"key": "luck", "label": "Not distinguishable from luck",
                "text": f"Only {windows} windows traded, fewer than the {need} the study required to judge a wallet.",
                "notes": notes}
    if not np.isnan(lo) and lo > 0:
        return {"key": "profit", "label": "Profitable beyond luck",
                "text": "The whole 95% interval of total PnL is above zero.", "notes": notes}
    if not np.isnan(hi) and hi < 0:
        return {"key": "loss", "label": "Losing", "text": "The whole 95% interval of total PnL is below zero.",
                "notes": notes}
    lean = "slightly up" if pnl > 0 else "slightly down" if pnl < 0 else "flat"
    return {"key": "luck", "label": "Not distinguishable from luck",
            "text": f"{lean.capitalize()}, but the 95% interval includes zero.", "notes": notes}


PCT_METRICS = {"pnl_per_window": "PnL per window", "roi": "ROI on volume", "windows_per_day": "Activity (windows/day)"}


def percentiles(p: dict, ref: pd.DataFrame | None = None) -> dict:
    """Share of the study's reference wallets with a lower value (0-100), per metric."""
    ref = load_reference() if ref is None else ref
    out = {}
    for c in PCT_METRICS:
        v, col = p.get(c), ref[c].dropna().to_numpy()
        if v is None or np.isnan(v) or not len(col):
            out[c] = np.nan
            continue
        out[c] = float(100 * ((col < v).mean() + 0.5 * (col == v).mean()))
    return out


# ------------------------------------------------------------------ run

def analyse(wallet: str, days: int = 3, end: int | None = None, workers: int = 4,
            progress: Callable[[float, str], None] = lambda f, m: None) -> Analysis:
    t0 = time.time()
    timings = {}
    progress(0.02, "Finding the wallet…")
    user, name = resolve_wallet(wallet)
    start, end = period_bounds(days, end)
    timings["resolve"] = time.time() - t0

    progress(0.10, "Downloading the wallet's fills…")
    raw = fetch_user_trades(user, start - 3600, end + WINDOW)
    if raw.empty or not ((raw.window_ts >= start) & (raw.window_ts <= end)).any():
        raise ValueError(f"No Bitcoin 5-minute trades in the last {days} days for this wallet.")
    trades = raw[(raw.window_ts >= start) & (raw.window_ts <= end)].reset_index(drop=True)
    timings["fills"] = time.time() - t0

    progress(0.55, f"{len(trades):,} fills found. Downloading splits/merges…")
    conv = fetch_user_conversions(user, start - 3600, end + WINDOW)
    timings["conversions"] = time.time() - t0

    progress(0.65, f"Loading the {trades.window_ts.nunique():,} markets it traded…")
    markets = fetch_markets(sorted(trades.window_ts.unique()), workers)
    timings["markets"] = time.time() - t0

    progress(0.85, "Computing PnL, confidence interval and profile…")
    t = analysis.add_fees(trades, markets)
    w = analysis.window_pnl(t, markets, conv)
    prof = quick_profile(t, w, days)
    keep = ["ts", "window_ts", "side", "outcome", "price", "size", "usdc", "taker", "fee"]   # what the charts need
    out = Analysis(user=user, name=name, days=days, start=start, end=end, period=fmt_period(start, end),
                   trades=t[keep].copy(), win=w, profile=prof, kind=classify(prof, days),
                   verdict=verdict(prof["pnl"], prof["pnl_lo"], prof["pnl_hi"], prof["windows"], min_windows(days),
                                   prof["losing_windows"]),
                   percentiles=percentiles(prof))
    timings["total"] = time.time() - t0
    out.timings = timings
    progress(1.0, "Done")
    return out
