"""What do PROFITABLE bots on Polymarket BTC 5-minute markets actually do?

    pmclone study --end <ts>

Three consecutive weeks ending at `end`, each used once:
1. Universe: every wallet (maker or taker) that traded >= `min_windows` windows in week 1,
   collected from the participants of ALL week-1 markets.
2. Selection: significantly profitable in week 1 AND week 2. A wallet passes a week when
   its one-sided p-value (t-test on per-window PnL) survives Benjamini-Hochberg at q = 0.05
   across all wallets tested that week, AND its 95% bootstrap CI of total PnL is above zero.
3. Profile of each survivor on week 3 (unseen): maker/taker share, PnL, ROI on volume,
   hedged vs directional PnL, typical vs large bets, entry timing, prices paid, reaction
   speed to BTC moves vs other takers, quote offset vs market, green days, max drawdown.
4. Strategy types: hierarchical clustering of behavioural features (not PnL).
5. Cloning (secondary): only taker survivors with enough actions, tape-checked fills.

Every wallet stays in the output with the stage where it stopped. Wallets are anonymised;
the key (and a resumable week-1 checkpoint) is written to data/ only.
"""
from __future__ import annotations

import html
import json
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from . import analysis
from .http import ROOT
from .pipeline import Context, analyze, fmt_period
from .polymarket import WINDOW, fetch_markets, fetch_user_conversions, fetch_user_trades
from .profitable import pnl_ci, week_bounds
from .scan import _participants

BIG_Q = 0.95
EVENT_BPS = 5.0        # BTC move that counts as an event: |10 s return| above this
EVENT_GAP = 30         # seconds between events / reaction horizon


# ------------------------------------------------------------------ statistics

def benjamini_hochberg(p) -> np.ndarray:
    """BH-adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def week_test(per_window: np.ndarray, n_boot: int = 2000) -> dict:
    """One-sided t-test (mean per-window PnL > 0) and bootstrap CI of total PnL."""
    p = np.asarray(per_window, dtype=float)
    n = len(p)
    pnl, lo, hi = pnl_ci(p, n_boot)
    sd = p.std(ddof=1) if n > 1 else 0.0
    t = p.mean() / sd * np.sqrt(n) if sd > 0 else np.nan
    pv = float(stats.t.sf(t, n - 1)) if not np.isnan(t) else 1.0
    return {"pnl": pnl, "pnl_lo": lo, "pnl_hi": hi, "t": float(t) if not np.isnan(t) else np.nan, "p": pv,
            "windows": n}


def select(df: pd.DataFrame, week: str, q: float = 0.05) -> pd.Series:
    """BH across all wallets tested this week, plus bootstrap CI above zero."""
    tested = df[f"p_{week}"].notna()
    df.loc[tested, f"q_{week}"] = benjamini_hochberg(df.loc[tested, f"p_{week}"].to_numpy())
    return tested & (df[f"q_{week}"] < q) & (df[f"pnl_lo_{week}"] > 0)


def max_drawdown(pnl: np.ndarray) -> float:
    c = np.cumsum(np.asarray(pnl, dtype=float))
    return float(np.max(np.maximum.accumulate(np.r_[0.0, c]) - np.r_[0.0, c]))


# ------------------------------------------------------------------ universe

def week_universe(markets: dict, min_windows: int, workers: int, log) -> tuple[Counter, int]:
    """Windows traded per wallet (maker or taker side) from the participants of every market."""
    seen: Counter = Counter()
    items = list(markets.values())
    with ThreadPoolExecutor(workers) as ex:
        for i, rows in enumerate(ex.map(_participants, items), 1):
            seen.update({r[0] for r in rows})
            if i % 250 == 0 or i == len(items):
                log(f"participants {i}/{len(items)} markets · {len(seen)} wallets so far")
    return seen, len(items)


def _week1_stats(u: str, s1: int, e1: int, markets: dict) -> dict:
    tr = fetch_user_trades(u, s1 - 3600, e1 + WINDOW)
    if tr.empty:
        return {"wallet": u, "windows_w1": 0}
    tr = tr[(tr.window_ts >= s1) & (tr.window_ts <= e1) & tr.window_ts.isin(markets.keys())]
    if tr.empty:
        return {"wallet": u, "windows_w1": 0}
    t2 = analysis.add_fees(tr, markets)
    conv = fetch_user_conversions(u, s1 - 3600, e1 + WINDOW)
    w = analysis.window_pnl(t2, markets, conv).dropna(subset=["pnl"])
    r = {"wallet": u, "fills_w1": len(tr), "volume_w1": float(tr["usdc"].sum()),
         "taker_share_w1": float(tr.loc[tr.taker, "usdc"].sum() / tr["usdc"].sum()) if tr["usdc"].sum() > 0 else np.nan}
    r.update({f"{k}_w1": v for k, v in week_test(w["pnl"].to_numpy()).items()})
    return r


def week1(universe: list[str], s1: int, e1: int, markets: dict, checkpoint: Path, workers: int, log) -> pd.DataFrame:
    """Week-1 stats for every wallet; resumable (one JSON line per finished wallet)."""
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["wallet"]] = r
    todo = [u for u in universe if u not in done]
    log(f"week 1: {len(done)} wallets already in the checkpoint, {len(todo)} to do")
    t0 = time.time()

    def one(u):
        try:
            return _week1_stats(u, s1, e1, markets)
        except Exception as ex:
            return {"wallet": u, "error_w1": f"{type(ex).__name__}: {ex}"}

    with ThreadPoolExecutor(workers) as ex, checkpoint.open("a") as fh:
        for i, r in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            done[r["wallet"]] = r
            if i % 100 == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1)
                log(f"week 1: {i}/{len(todo)} wallets ({rate * 60:.0f}/min, ~{(len(todo) - i) / max(rate, 1e-9) / 60:.0f} min left)")
    return pd.DataFrame([done[u] for u in universe])


# ------------------------------------------------------------------ week-3 profile

def btc_events(btc, w: int, bps: float = EVENT_BPS, gap: int = EVENT_GAP) -> list[tuple[int, int]]:
    """(time, direction) of BTC moves inside window w: |10 s return| > bps, at least `gap` s apart."""
    t = np.arange(w + 10, w + WINDOW - 5)
    p, p10 = btc.px(t), btc.px(t - 10)
    r = (p / p10 - 1) * 1e4
    ev, last = [], -10 ** 9
    for ti, ri in zip(t, r):
        if np.isfinite(ri) and abs(ri) > bps and ti - last >= gap:
            ev.append((int(ti), 1 if ri > 0 else -1))
            last = ti
    return ev


def reaction(trades: pd.DataFrame, tapes: dict, btc, horizon: int = EVENT_GAP) -> dict:
    """How fast the wallet's TAKER trades follow BTC moves, compared with all takers on the tape.

    For each BTC event (time e, direction d) in windows the wallet traded taker, the move favours
    Up if BTC rose. A trade "follows" the move if it buys the favoured side or sells the other one
    (same directional bet; split-and-sell bots do the latter). lag = the wallet's first such taker
    trade in (e, e+horizon]; the market's lag = the first such taker trade on the tape. `rank` =
    share of the tape's following volume in (e, e+horizon] that traded before the wallet (0 = first)."""
    tk = trades[trades.taker]

    def follows(df, side):
        other = "Down" if side == "Up" else "Up"
        return ((df.side == "BUY") & (df.outcome == side)) | ((df.side == "SELL") & (df.outcome == other))

    lags, mlags, ranks, n_ev = [], [], [], 0
    for w, g in tk.groupby("window_ts"):
        tape = tapes.get(w)
        if tape is None or not len(tape):
            continue
        for e, d in btc_events(btc, w):
            n_ev += 1
            side = "Up" if d > 0 else "Down"
            mine = g[follows(g, side) & (g.ts > e) & (g.ts <= e + horizon)]
            tp = tape[follows(tape, side) & (tape.ts > e) & (tape.ts <= e + horizon)]
            if len(tp):
                mlags.append(tp.ts.min() - e)
            if len(mine):
                t1 = mine.ts.min()
                lags.append(t1 - e)
                if len(tp) and tp["size"].sum() > 0:
                    ranks.append(tp.loc[tp.ts < t1, "size"].sum() / tp["size"].sum())
    return {"btc_events": n_ev, "reacted_share": len(lags) / n_ev if n_ev else np.nan,
            "reaction_lag_s": float(np.median(lags)) if lags else np.nan,
            "market_first_lag_s": float(np.median(mlags)) if mlags else np.nan,
            "reaction_rank": float(np.median(ranks)) if ranks else np.nan}


def profile(u: str, trades: pd.DataFrame, ctx: Context, s3: int, e3: int) -> dict:
    """Strategy profile on week 3 (window starts in [s3, e3])."""
    t = trades[(trades.window_ts >= s3) & (trades.window_ts <= e3)].reset_index(drop=True)
    out = {"fills": len(t)}
    if t.empty:
        return out
    mk = {w: m for w, m in ctx.markets.items() if s3 <= w <= e3}
    t = analysis.add_fees(t, mk)
    conv = fetch_user_conversions(u, s3 - 3600, e3 + WINDOW)
    w = analysis.window_pnl(t, mk, conv).dropna(subset=["pnl"])
    vol = float(t["usdc"].sum())
    buys = t[t.side == "BUY"]
    bvol = buys["usdc"].sum()
    rel = t["ts"] - t["window_ts"]
    first = t.groupby("window_ts")["ts"].min() - t.groupby("window_ts")["window_ts"].first()
    pnl, lo, hi = pnl_ci(w["pnl"].to_numpy())
    day = w["pnl"].groupby(w.index // 86400).sum()
    out.update({
        "windows": len(w), "volume": vol,
        "taker_share": float(t.loc[t.taker, "usdc"].sum() / vol) if vol else np.nan,
        "maker_share": float(t.loc[~t.taker, "usdc"].sum() / vol) if vol else np.nan,
        "sell_share": float(t.loc[t.side == "SELL", "usdc"].sum() / vol) if vol else np.nan,
        "split_usdc": float(w["split_usdc"].sum()) if "split_usdc" in w else 0.0,
        "pnl": pnl, "pnl_lo": lo, "pnl_hi": hi, "significant_w3": bool(lo > 0),
        "roi_on_volume": pnl / vol if vol else np.nan,
        "pnl_hedged": float(w["pnl_hedged"].sum()), "pnl_directional": float(w["pnl_directional"].sum()),
        "fills_per_window": len(t) / max(len(w), 1),
        "median_fill_usdc": float(t["usdc"].median()),
        "both_sides_frac": float((buys.groupby("window_ts")["outcome"].nunique() > 1).mean()) if len(buys) else np.nan,
        "entry_secs_left": float(WINDOW - first.median()),
        "entry_spread_s": float(first.quantile(0.75) - first.quantile(0.25)),
        "fills_before_open": float((rel < 0).mean()),
        "fills_last_60s": float((rel >= WINDOW - 60).mean()),
        "buy_vwap": float((buys.price * buys["usdc"]).sum() / bvol) if bvol else np.nan,
        "buy_fav_share": float(buys.loc[buys.price > 0.65, "usdc"].sum() / bvol) if bvol else np.nan,
        "buy_mid_share": float(buys.loc[buys.price.between(0.35, 0.65), "usdc"].sum() / bvol) if bvol else np.nan,
        "buy_dog_share": float(buys.loc[buys.price < 0.35, "usdc"].sum() / bvol) if bvol else np.nan,
        "sell_vwap": float((t.loc[t.side == "SELL", "price"] * t.loc[t.side == "SELL", "usdc"]).sum()
                           / t.loc[t.side == "SELL", "usdc"].sum()) if (t.side == "SELL").any() else np.nan,
        "green_days": f"{int((day > 0).sum())}/{len(day)}", "green_days_frac": float((day > 0).mean()),
        "max_drawdown": max_drawdown(w["pnl"].sort_index().to_numpy()),
        "win_rate_windows": float((w["pnl"] > 0).mean()),
    })
    # typical vs large bets: window buys above the wallet's week-3 95th percentile
    b = w["buy_usdc"].astype(float)
    thr = float(b[b > 0].quantile(BIG_Q)) if (b > 0).any() else np.nan
    large = b > thr
    out.update({"bet_threshold_usdc": thr, "pnl_typical_bets": float(w.loc[~large, "pnl"].sum()),
                "pnl_large_bets": float(w.loc[large, "pnl"].sum()),
                "large_bets_volume_share": float(b[large].sum() / b.sum()) if b.sum() > 0 else np.nan})
    # market context per fill (prices strictly before each fill): quote offset and edge vs fair value
    e = analysis.enrich_trades(t, ctx.tapes, ctx.btc)
    side_mkt = np.where(e["outcome"] == "Up", e["up_px"], 1 - e["up_px"])
    e["below_market"] = side_mkt - e["price"]            # > 0: bought below the last traded price
    mb = e[(~e.taker) & (e.side == "BUY")]
    tb = e[e.taker & (e.side == "BUY")]
    out.update({
        "maker_offset_median": float(mb["below_market"].median()) if len(mb) >= 30 else np.nan,
        "maker_edge_vs_fair": float(mb["edge_vs_fair"].median()) if len(mb) >= 30 else np.nan,
        "taker_edge_vs_fair": float(tb["edge_vs_fair"].median()) if len(tb) >= 30 else np.nan,
    })
    if t.taker.any():
        out.update(reaction(t, ctx.tapes, ctx.btc))
    return out


# ------------------------------------------------------------------ maker rebates

# Polymarket maker rebates (docs.polymarket.com/programs/maker-rebates, changelog 20 Nov 2026):
# fee_equivalent per maker fill = C x feeRate x p x (1 - p), feeRate 0.05 for BTC 5m.
# - Until 20 Nov 2026 23:59 UTC: a daily per-market pool of rebateRate (feeSchedule: 0.2) of taker fees,
#   shared by fee-equivalent. Every fill has one maker and one taker, so the pool's fee-equivalent total
#   equals the taker fees and each maker gets rebateRate x its own fee-equivalent.
# - From then on: own fee-equivalent x tier rate, tier from 30-day maker weighted volume C x p x (1 - p).
REBATE_SWITCH = 1795219140           # 2026-11-20 23:59 UTC
LEGACY_REBATE_RATE = 0.2             # feeSchedule.rebateRate on BTC 5m markets
REBATE_TIERS = [(10e6, 0.15), (4e6, 0.10), (1e6, 0.07), (2e5, 0.03), (0.0, 0.0)]


def rebate_tier(weighted_volume_30d: float) -> float:
    return next(r for v, r in REBATE_TIERS if weighted_volume_30d >= v)


def maker_rebates(trades: pd.DataFrame, start: int, end: int, fee_rate: float = 0.05) -> dict:
    """Rebate estimates for the wallet's maker fills in windows [start, end].

    The tier uses the 30 days before `end`, from the fills passed in (BTC 5m only, so it is a lower
    bound: maker volume in other markets also counts towards the tier)."""
    mk = trades[~trades["taker"]]
    pq = mk["size"] * mk["price"] * (1 - mk["price"])
    in_week = (mk["window_ts"] >= start) & (mk["window_ts"] <= end)
    last30 = mk["window_ts"] > end + WINDOW - 30 * 86400
    fee_eq = float(fee_rate * pq[in_week].sum())
    wv30 = float(pq[last30].sum())
    tier = rebate_tier(wv30)
    return {"maker_fee_equivalent": fee_eq, "maker_weighted_volume_30d": wv30, "rebate_tier_rate": tier,
            "rebate_tiered": fee_eq * tier, "rebate_legacy_pool": fee_eq * LEGACY_REBATE_RATE,
            "maker_volume": float(mk.loc[in_week, "usdc"].sum())}


# ------------------------------------------------------------------ strategy types

CLUSTER_FEATURES = ["taker_share", "both_sides_frac", "buy_vwap", "buy_fav_share", "entry_secs_left",
                    "fills_last_60s", "fills_per_window", "median_fill_usdc", "sell_share"]
LOG_FEATURES = {"fills_per_window", "median_fill_usdc"}


def cluster(prof: pd.DataFrame, max_k: int = 5) -> tuple[np.ndarray, dict]:
    """Ward clustering on standardised behaviour (not PnL); k chosen by silhouette."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score

    X = prof[CLUSTER_FEATURES].astype(float).copy()
    for c in LOG_FEATURES:
        X[c] = np.log1p(X[c])
    X = X.fillna(X.median())
    Z = ((X - X.mean()) / X.std(ddof=0).replace(0, 1)).to_numpy()
    n = len(Z)
    if n < 4:
        return np.ones(n, dtype=int), {"k": 1, "silhouette": {}}
    L = linkage(Z, "ward")
    sil = {}
    for k in range(2, min(max_k, n - 1) + 1):
        lab = fcluster(L, k, "maxclust")
        if len(set(lab)) > 1:
            sil[k] = float(silhouette_score(Z, lab))
    k = max(sil, key=sil.get) if sil else 1
    return fcluster(L, k, "maxclust"), {"k": k, "silhouette": sil}


def describe(g: pd.DataFrame) -> str:
    """Plain-words summary of a group of wallets from their medians."""
    m = g.median(numeric_only=True)
    role = ("takers" if m["taker_share"] >= 0.7 else "makers" if m["taker_share"] <= 0.3 else "mixed makers/takers")
    price = ("favourites (> 0.65)" if m["buy_fav_share"] >= 0.5 else
             "near 50/50" if m["buy_vwap"] < 0.6 and m["buy_vwap"] > 0.4 else f"around {m['buy_vwap']:.2f}")
    when = ("in the last minute" if m["entry_secs_left"] <= 75 else "early in the window" if m["entry_secs_left"] >= 240
            else "mid-window")
    if m["sell_share"] >= 0.5:
        role += " that split USDC into Up+Down pairs and sell one side"
        price = f"{price} (sells at ~{m.get('sell_vwap', np.nan):.2f})"
    sides = "both sides of the same window" if m["both_sides_frac"] >= 0.5 else "one side per window"
    src = "hedged pairs" if m["pnl_hedged"] > m["pnl_directional"] else "directional bets"
    return (f"{role}; buy {price}, first fill {when} (median {m['entry_secs_left']:.0f}s left); "
            f"{sides}; {m['fills_per_window']:.0f} fills/window of ~{m['median_fill_usdc']:.0f}$; "
            f"profit mostly from {src}")


# ------------------------------------------------------------------ run

def run(end: int, min_windows: int = 100, boot: int = 1000, workers: int = 8, out: Path | None = None,
        log: Callable[[str], None] = print, limit: int | None = None) -> Path:
    weeks = week_bounds(end)
    (s1, e1), (s2, e2), (s3, e3) = weeks
    labels = [fmt_period(a, b) for a, b in weeks]
    for i, lb in enumerate(labels, 1):
        log(f"week {i}: {lb}")
    stamp = datetime.fromtimestamp(e3 + WINDOW, timezone.utc).strftime("%Y%m%d_%H%M")
    priv = ROOT / "data" / "study"
    priv.mkdir(parents=True, exist_ok=True)

    # 1. universe
    m1 = fetch_markets(list(range(s1, e1 + 1, WINDOW)), workers)
    seen, n_mk = week_universe(m1, min_windows, workers, log)
    universe = sorted([u for u, n in seen.items() if n >= min_windows], key=lambda u: -seen[u])
    log(f"universe: {len(universe)} wallets traded >= {min_windows} of {n_mk} week-1 windows")
    if limit:
        universe = universe[:limit]
        log(f"--limit: keeping the {len(universe)} most active (smoke test only)")

    # 2a. week 1
    df = week1(universe, s1, e1, m1, priv / f"study_{stamp}_week1.jsonl", max(1, workers // 2), log)
    for c in ("windows_w1", "taker_share_w1", "p_w1", "pnl_w1", "pnl_lo_w1", "pnl_hi_w1",
              "p_w2", "pnl_w2", "pnl_lo_w2", "pnl_hi_w2", "windows_w2", "taker_share_w2", "error_w1"):
        if c not in df:
            df[c] = np.nan
    df.insert(0, "id", [f"A{i:04d}" for i in range(1, len(df) + 1)])
    df["windows_seen_w1"] = [seen[u] for u in df["wallet"]]
    df["role_w1"] = np.where(df["taker_share_w1"] >= 0.5, "taker", np.where(df["taker_share_w1"].notna(), "maker", ""))
    ok1 = df["windows_w1"].fillna(0) >= min_windows
    df.loc[~ok1, "p_w1"] = np.nan                          # fewer windows with a computable PnL: not tested
    df["stage"] = np.where(df["error_w1"].notna(), "week 1: error",
                           np.where(ok1, "week 1: not significant", f"week 1: < {min_windows} windows with PnL"))
    pass1 = select(df, "w1")
    df.loc[pass1, "stage"] = "week 2: not significant"
    log(f"week 1: {int(ok1.sum())} tested, {int(pass1.sum())} significantly profitable after BH")

    # 2b. week 2 (and keep weeks 2-3 fills for the survivors)
    ctx = Context.load(s2, e3, workers, log)
    m2 = {w: m for w, m in ctx.markets.items() if w <= e2}
    fills23 = {}
    for i in df.index[pass1]:
        u = df.at[i, "wallet"]
        try:
            tr = fetch_user_trades(u, s2 - 3600, e3 + WINDOW)
            tr = tr[(tr.window_ts >= s2) & (tr.window_ts <= e3)] if len(tr) else tr
            fills23[u] = tr
            t2 = tr[tr.window_ts <= e2] if len(tr) else tr
            if t2.empty:
                df.at[i, "windows_w2"] = 0
                continue
            conv = fetch_user_conversions(u, s2 - 3600, e2 + WINDOW)
            w = analysis.window_pnl(analysis.add_fees(t2, m2), m2, conv).dropna(subset=["pnl"])
            for k, v in week_test(w["pnl"].to_numpy()).items():
                df.at[i, f"{k}_w2"] = v
            df.at[i, "taker_share_w2"] = float(t2.loc[t2.taker, "usdc"].sum() / t2["usdc"].sum())
        except Exception as ex:
            df.at[i, "stage"] = f"week 2: error {type(ex).__name__}"
    pass2 = select(df, "w2") & pass1
    df.loc[pass2, "stage"] = "survivor"
    surv = df[pass2].sort_values("pnl_w2", ascending=False)
    sid = {u: f"S{i:02d}" for i, u in enumerate(surv["wallet"], 1)}
    df["survivor_id"] = df["wallet"].map(sid)
    log(f"week 2: {int(pass2.sum())} of {int(pass1.sum())} survive")

    # 3. week-3 profiles
    profs = []
    for u in surv["wallet"]:
        t0 = time.time()
        try:
            p = profile(u, fills23[u], ctx, s3, e3)
        except Exception as ex:
            p = {"error": f"{type(ex).__name__}: {ex}"}
            log(traceback.format_exc(limit=2))
        profs.append({"id": sid[u], "role_w1": df.loc[df.wallet == u, "role_w1"].iat[0], **p})
        log(f"{sid[u]} profiled ({time.time() - t0:.0f}s): PnL {p.get('pnl', np.nan):+,.0f} "
            f"taker {p.get('taker_share', np.nan):.0%}")
    prof = pd.DataFrame(profs)

    # maker rebates on week 3 (tier from the 30 days before the end of week 3, BTC 5m fills only)
    rebs = []
    for u in surv["wallet"]:
        try:
            tr = fetch_user_trades(u, e3 + WINDOW - 30 * 86400 - 3600, e3 + WINDOW)
            tr = tr[(tr.window_ts > e3 + WINDOW - 30 * 86400) & (tr.window_ts <= e3)]
            rebs.append({"id": sid[u], **maker_rebates(tr, s3, e3)})
        except Exception as ex:
            rebs.append({"id": sid[u], "error": f"{type(ex).__name__}: {ex}"})
    if rebs and len(prof):
        prof = prof.merge(pd.DataFrame(rebs), on="id", how="left", suffixes=("", "_rebate"))

    # 4. strategy types
    info = {"k": 0}
    if len(prof) and "taker_share" in prof:
        okp = prof["taker_share"].notna()
        lab, info = cluster(prof[okp])
        prof.loc[okp, "type"] = [f"Type {chr(64 + int(x))}" for x in lab]
        info["descriptions"] = {t: describe(g) for t, g in prof[okp].groupby("type")}
        info["members"] = {t: list(g["id"]) for t, g in prof[okp].groupby("type")}

    # 5. cloning (secondary): taker survivors with enough actions in week 2
    clones = []
    for u in surv["wallet"]:
        tr = fills23.get(u)
        if tr is None or tr.empty:
            continue
        t2 = tr[tr.window_ts <= e2]
        share = t2.loc[t2.taker, "usdc"].sum() / max(t2["usdc"].sum(), 1e-9)
        from .batch import count_actions
        acts = count_actions(t2) if len(t2) else 0
        row = {"id": sid[u], "taker_share_w2": share, "actions_w2": acts}
        if share < 0.5 or acts < 100:
            row["clone"] = "skipped: " + ("mostly maker (maker clones can't be validated from public fills)"
                                          if share < 0.5 else "< 100 actions in week 2")
            clones.append(row)
            continue
        try:
            res = analyze(u, ctx=ctx, trades=tr, mode="taker", boot=boot, workers=workers, log=lambda m: None,
                          cut_ts=s3)
            if res.eval is None:
                row["clone"] = "not trained: " + " ".join(res.notes)
            else:
                pc, rp = res.eval["policies"]["clone"], res.eval["real"]["pnl"]
                row.update({"clone": "ok", "variant": res.policy.variant,
                            "bot_pnl_w3": rp[0], "bot_pnl_w3_lo": rp[1], "bot_pnl_w3_hi": rp[2],
                            "clone_pnl_w3": pc["pnl"][0], "clone_pnl_w3_lo": pc["pnl"][1],
                            "clone_pnl_w3_hi": pc["pnl"][2], "clone_significant_positive": bool(pc["pnl"][1] > 0),
                            "f1": pc["f1_closed"][0], "f1_baseline": res.eval["policies"]["baseline"]["f1_closed"][0],
                            "volume_ratio": pc["volume_ratio"][0], "windows_ratio": pc["windows_ratio"][0]})
        except Exception as ex:
            row["clone"] = f"error {type(ex).__name__}: {ex}"
        clones.append(row)
        log(f"{sid[u]} clone: {row.get('clone')} {row.get('clone_pnl_w3', np.nan):+,.0f}")
    cl = pd.DataFrame(clones)

    # outputs
    funnel = funnel_table(df)
    out = out or ROOT / "reports" / f"study_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    df[["id", "wallet", "survivor_id"]].to_csv(priv / f"study_{stamp}_key.csv", index=False)
    df.drop(columns=["wallet"]).to_csv(out / "wallets.csv", index=False)
    prof.to_csv(out / "survivors_profile.csv", index=False)
    cl.to_csv(out / "clones.csv", index=False)
    funnel.to_csv(out / "funnel.csv")
    (out / "summary.json").write_text(json.dumps({"weeks": labels, "min_windows": min_windows,
                                                  "funnel": funnel.to_dict(), "clusters": info},
                                                 indent=2, default=float))
    charts(df, prof, out, funnel)
    (out / "report.html").write_text(render(labels, funnel, prof, info, cl, min_windows))
    log(f"report: {out / 'report.html'} · key (private): {priv / f'study_{stamp}_key.csv'}")
    return out


def funnel_table(df: pd.DataFrame) -> pd.DataFrame:
    role = df["role_w1"].replace("", "unknown")
    tested = df["p_w1"].notna()
    pass1 = df.get("q_w1", pd.Series(np.nan, index=df.index)).lt(0.05) & df["pnl_lo_w1"].gt(0)
    steps = {
        "universe (>= min windows seen in week 1)": pd.Series(True, index=df.index),
        "tested in week 1": tested,
        "significant in week 1 (BH)": pass1,
        "significant in weeks 1 and 2 (BH)": df["stage"] == "survivor",
    }
    rows = {k: {"maker": int((v & (role == "maker")).sum()), "taker": int((v & (role == "taker")).sum()),
                "all": int(v.sum())} for k, v in steps.items()}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ charts & report

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
TYPE_COLORS = ["#2a6fdb", "#e07b39", "#2a9d8f", "#9b5de5", "#c0392b"]   # fixed order, never cycled
MAKER_C, TAKER_C = "#9aa5b1", "#2a6fdb"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _type_color(prof):
    types = sorted(prof["type"].dropna().unique())
    return {t: TYPE_COLORS[i % len(TYPE_COLORS)] for i, t in enumerate(types)}


def charts(df: pd.DataFrame, prof: pd.DataFrame, out: Path, funnel: pd.DataFrame) -> None:
    plt = _plt()
    # 1. funnel, maker vs taker (log scale)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    steps = list(funnel.index)[::-1]
    y = np.arange(len(steps))
    ax.barh(y + 0.2, funnel.loc[steps, "taker"], 0.38, color=TAKER_C, label="takers")
    ax.barh(y - 0.2, funnel.loc[steps, "maker"], 0.38, color=MAKER_C, label="makers")
    for yi, s in zip(y, steps):
        for dy, c in ((0.2, "taker"), (-0.2, "maker")):
            v = funnel.loc[s, c]
            ax.text(max(v, 1) * 1.08, yi + dy, f"{v:,}", va="center", fontsize=10, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(y, steps, fontsize=10)
    ax.set_xlabel("wallets (log scale)", color=INK2)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Who is consistently profitable?\nWeek 1 selection, week 2 confirmation (Benjamini-Hochberg)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "study_funnel.png", facecolor="white")
    plt.close(fig)
    if prof.empty or "type" not in prof:
        return
    p = prof[prof["type"].notna()]
    col = _type_color(p)
    # 2. strategy map
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    for t, g in p.groupby("type"):
        ax.scatter(g["taker_share"], g["buy_vwap"], s=40 + 260 * np.sqrt(g["volume"] / p["volume"].max()),
                   color=col[t], alpha=0.85, edgecolors="white", linewidths=1.2, label=t)
    # labels: points that sit on top of each other share one label ("S10, S12, S13")
    pts = p.sort_values(["taker_share", "buy_vwap"]).reset_index(drop=True)
    used = set()
    for i, r in pts.iterrows():
        if i in used:
            continue
        near = pts.index[((pts["taker_share"] - r["taker_share"]).abs() < 0.04)
                         & ((pts["buy_vwap"] - r["buy_vwap"]).abs() < 0.02)]
        used |= set(near)
        ax.annotate(", ".join(sorted(pts.loc[near, "id"])), (r["taker_share"], r["buy_vwap"]), fontsize=8,
                    color=INK2, xytext=(7, 5), textcoords="offset points")
    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("share of volume as taker  (0 = pure maker, 1 = pure taker)", color=INK2)
    ax.set_ylabel("average price paid per share", color=INK2)
    ax.axhline(0.5, color=GRID, lw=1, zorder=0)
    ax.legend(frameon=False, title="strategy type (dot size = volume)", loc="best")
    ax.set_title("Profitable bots: maker vs taker, and what price they pay (week 3)", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "study_map.png", facecolor="white")
    plt.close(fig)
    # 3. where the profit comes from
    q = p.sort_values(["type", "pnl"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(q) + 1.8), dpi=150)
    yy = np.arange(len(q))[::-1]
    ax.barh(yy + 0.18, q["pnl_hedged"], 0.34, color="#2a9d8f", label="hedged (Up+Down pairs)")
    ax.barh(yy - 0.18, q["pnl_directional"], 0.34, color="#e07b39", label="directional")
    ax.scatter(q["pnl"], yy, marker="|", s=120, color=INK, zorder=3, label="total")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy, [f"{a}  ({b})" for a, b in zip(q["id"], q["type"])], fontsize=9)
    ax.set_xlabel("week-3 PnL (USDC)", color=INK2)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Where the profit comes from in week 3: hedged pairs vs directional bets", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "study_pnl_sources.png", facecolor="white")
    plt.close(fig)
    # 4. timing and price by type
    fig, axes = plt.subplots(1, len(col), figsize=(4 * len(col), 3.6), dpi=150, sharey=True, squeeze=False)
    for ax, (t, g) in zip(axes[0], p.groupby("type")):
        ax.scatter(g["entry_secs_left"], g["buy_vwap"], color=col[t], s=60, edgecolors="white")
        ax.set_title(f"{t} · {len(g)} bots", loc="left", fontsize=11, color=col[t])
        ax.set_xlim(310, -10)
        ax.set_xlabel("first fill: seconds left in window", color=INK2, fontsize=9)
        ax.axhline(0.5, color=GRID, lw=1, zorder=0)
    axes[0][0].set_ylabel("average price paid", color=INK2)
    fig.suptitle("When they enter and what they pay, by strategy type", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "study_timing.png", facecolor="white")
    plt.close(fig)


def _f(v, f="{:+,.0f}"):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


PROFILE_COLS = [
    ("type", "type", "{}"), ("role_w1", "role (wk 1)", "{}"), ("taker_share", "taker share", "{:.0%}"),
    ("pnl", "PnL wk 3", "{:+,.0f}"), ("roi_on_volume", "ROI on volume", "{:+.2%}"),
    ("pnl_hedged", "hedged", "{:+,.0f}"), ("pnl_directional", "directional", "{:+,.0f}"),
    ("pnl_typical_bets", "typical bets", "{:+,.0f}"), ("pnl_large_bets", "large bets", "{:+,.0f}"),
    ("entry_secs_left", "entry (s left)", "{:.0f}"), ("buy_vwap", "avg price", "{:.2f}"),
    ("buy_fav_share", "buys > 0.65", "{:.0%}"), ("both_sides_frac", "both sides", "{:.0%}"),
    ("sell_share", "sell share", "{:.0%}"), ("sell_vwap", "avg sell price", "{:.2f}"),
    ("fills_per_window", "fills / window", "{:.0f}"), ("reaction_lag_s", "reaction lag (s)", "{:.1f}"),
    ("reaction_rank", "reaction rank", "{:.2f}"), ("maker_offset_median", "maker offset", "{:+.3f}"),
    ("green_days", "green days", "{}"), ("max_drawdown", "max drawdown", "{:,.0f}"),
]


def render(labels, funnel, prof, info, cl, min_windows) -> str:
    fun = "".join(f"<tr><td>{html.escape(k)}</td><td>{r['taker']:,}</td><td>{r['maker']:,}</td><td>{r['all']:,}</td></tr>"
                  for k, r in funnel.iterrows())
    head = "".join(f"<th>{h}</th>" for _, h, _ in PROFILE_COLS)
    rows = ""
    for r in prof.to_dict("records"):
        cells = []
        for c, _, f in PROFILE_COLS:
            v = r.get(c)
            cells.append(html.escape(str(v)) if f == "{}" else _f(v, f))
        rows += f"<tr><td><b>{r['id']}</b></td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"
    types = "".join(f"<li><b>{t}</b> ({', '.join(info.get('members', {}).get(t, []))}): {html.escape(d)}</li>"
                    for t, d in info.get("descriptions", {}).items())
    clr = "".join(f"<tr><td>{r['id']}</td><td>{html.escape(str(r.get('clone')))}</td>"
                  f"<td>{_f(r.get('bot_pnl_w3'))}</td><td>{_f(r.get('clone_pnl_w3'))} "
                  f"[{_f(r.get('clone_pnl_w3_lo'))}, {_f(r.get('clone_pnl_w3_hi'))}]</td>"
                  f"<td>{_f(r.get('f1'), '{:.2f}')}</td><td>{_f(r.get('volume_ratio'), '{:.0%}')}</td></tr>"
                  for r in cl.to_dict("records")) if len(cl) else ""
    imgs = "".join(f'<img src="{n}">' for n in ("study_funnel.png", "study_map.png", "study_pnl_sources.png",
                                                 "study_timing.png"))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>What do profitable bots do?</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Helvetica,sans-serif;max-width:1300px;margin:32px auto;padding:0 20px;color:#1d2433}}
table{{border-collapse:collapse;margin:8px 0;font-size:13px}} td,th{{padding:4px 8px;border-bottom:1px solid #eef0f4;text-align:left}}
.sub{{color:#5c6577}} img{{max-width:100%;margin:12px 0}}</style></head><body>
<h1>What do profitable bots on Polymarket BTC 5-minute markets actually do?</h1>
<p class="sub">Week 1: {labels[0]} · week 2: {labels[1]} · week 3 (profiles): {labels[2]}.
Universe: every wallet with ≥ {min_windows} windows in week 1. A wallet passes a week when its one-sided p-value
survives Benjamini-Hochberg (q &lt; 0.05) across all wallets tested that week and its 95% bootstrap CI is above zero.
Role = taker if ≥ 50% of its week-1 volume was taker fills. Wallets anonymised.</p>
<h2>Funnel</h2><table><tr><th>step</th><th>takers</th><th>makers</th><th>all</th></tr>{fun}</table>
{imgs}
<h2>Strategy types</h2><p class="sub">Ward clustering on behaviour only (taker share, both sides, prices, timing,
activity, size, selling), k = {info.get('k')} by silhouette.</p><ul>{types}</ul>
<h2>Survivor profiles (week 3)</h2>
<table><tr><th>id</th>{head}</tr>{rows}</table>
<p class="sub">Reaction lag: median seconds from a BTC move (|10 s return| &gt; {EVENT_BPS:g} bps) to the wallet's first
taker buy on the side that move favours. Reaction rank: share of other takers' same-side volume in the next
{EVENT_GAP} s that traded before it (0 = first). Maker offset: median of (last traded price of that side − the
wallet's maker buy price). Large bets: windows with buys above the wallet's week-3 95th percentile.</p>
<h2>Cloning (secondary)</h2><table><tr><th>id</th><th>status</th><th>bot PnL wk 3</th><th>clone PnL wk 3 [95% CI]</th>
<th>closed-loop F1</th><th>volume vs bot</th></tr>{clr}</table>
</body></html>"""
