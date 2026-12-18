"""Can we clone a PROFITABLE taker bot?  Three consecutive weeks, each used once:

    pmclone profitable --end <ts> --pool 240

- Week 1 (selection): screen the most active taker wallets; keep the eligible ones
  (taker share >= 50%, >= `min_actions` actions) whose week-1 PnL is significantly
  positive (bootstrap 95% CI over windows above zero).
- Week 2 (confirmation): keep only those still significantly positive in week 2.
- Clone: train on week 2, test on week 3. Week 3 is not looked at before this step.
- Where does the profit come from: each survivor's per-window PnL over the 21 days,
  split into "typical bets" (window buys <= the bot's 95th percentile) and "large bets".

Every screened wallet stays in the output with the stage where it stopped.
Wallets are anonymised as P001..; the key is written to data/batch_keys only.
"""
from __future__ import annotations

import html
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import analysis
from .batch import characteristics, find_takers, style_label
from .btc import BtcSeries
from .http import ROOT
from .pipeline import Context, analyze, fmt_period
from .polymarket import WINDOW, fetch_markets, fetch_tapes, fetch_user_conversions, fetch_user_trades

WEEK = 7 * 86400
BIG_Q = 0.95


def week_bounds(end: int) -> list[tuple[int, int]]:
    """Three consecutive weeks of window starts [start, end] (inclusive) ending before `end`."""
    end = (end // WINDOW) * WINDOW
    return [(end - (3 - i) * WEEK, end - (2 - i) * WEEK - WINDOW) for i in range(3)]


def pnl_ci(per_window: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Total PnL and its 95% bootstrap CI (resampling the wallet's windows)."""
    p = np.asarray(per_window, dtype=float)
    if len(p) == 0:
        return 0.0, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = p[rng.integers(0, len(p), (n_boot, len(p)))].sum(1)
    return float(p.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def window_pnls(user: str, trades: pd.DataFrame, markets: dict, start: int, end: int) -> pd.DataFrame:
    t = trades[(trades.window_ts >= start) & (trades.window_ts <= end) & trades.window_ts.isin(markets.keys())]
    if t.empty:
        return pd.DataFrame(columns=["pnl", "buy_usdc"])
    t = analysis.add_fees(t, markets)
    conv = fetch_user_conversions(user, start - 3600, end + WINDOW)
    return analysis.window_pnl(t, markets, conv).dropna(subset=["pnl"])


def week_stats(user: str, trades: pd.DataFrame, markets: dict, start: int, end: int) -> dict:
    w = window_pnls(user, trades, markets, start, end)
    pnl, lo, hi = pnl_ci(w["pnl"].to_numpy())
    return {"pnl": pnl, "pnl_lo": lo, "pnl_hi": hi, "windows": len(w),
            "volume": float(w["volume_usdc"].sum()) if "volume_usdc" in w else 0.0,
            "significant_positive": bool(lo > 0)}


def bet_split(w: pd.DataFrame, weeks: list[tuple[int, int]], q: float = BIG_Q) -> dict:
    """PnL of windows whose total buys are <= the bot's q-quantile ("typical") vs above ("large").

    The threshold is the q-quantile of buys per window over all windows where the bot bought
    in the 21 days (a description of the bot, not used by the clone)."""
    buys = w["buy_usdc"].astype(float)
    thr = float(buys[buys > 0].quantile(q)) if (buys > 0).any() else np.nan
    large = buys > thr
    out = {"bet_threshold_usdc": thr, "large_windows": int(large.sum()), "windows": len(w),
           "large_volume_share": float(buys[large].sum() / buys.sum()) if buys.sum() > 0 else np.nan}
    for name, (a, b) in zip(["all"] + [f"w{i}" for i in (1, 2, 3)], [(weeks[0][0], weeks[2][1])] + weeks):
        m = (w.index >= a) & (w.index <= b)
        for kind, sel in (("typical", m & ~large), ("large", m & large)):
            pnl, lo, hi = pnl_ci(w.loc[sel, "pnl"].to_numpy())
            out[f"{name}_{kind}_pnl"], out[f"{name}_{kind}_lo"], out[f"{name}_{kind}_hi"] = pnl, lo, hi
    tot = out["all_typical_pnl"] + out["all_large_pnl"]
    out["profit_source"] = ("no profit overall" if tot <= 0 else
                            "large bets" if out["all_large_pnl"] > out["all_typical_pnl"] else "typical bets")
    return out


def _light_context(start: int, end: int, workers: int, log) -> Context:
    """Markets only: enough for screening and PnL (no BTC prices or tapes)."""
    markets = fetch_markets(list(range(start, end + 1, WINDOW)), workers)
    log(f"{len(markets)} markets")
    return Context(start, end, markets, None, {})


def run(end: int, pool: int = 240, min_actions: int = 100, boot: int = 1000, workers: int = 8,
        out: Path | None = None, log: Callable[[str], None] = print) -> Path:
    weeks = week_bounds(end)
    (s1, e1), (s2, e2), (s3, e3) = weeks
    labels = [fmt_period(a, b) for a, b in weeks]
    log("week 1 (selection): " + labels[0])
    log("week 2 (confirmation, clone training): " + labels[1])
    log("week 3 (clone test): " + labels[2])

    # ---------------- week 1: screen + significance
    ctx1 = _light_context(s1, e1, workers, log)
    screened: list = []
    elig_found, _ = find_takers(ctx1, top=10 ** 9, min_actions=min_actions, max_pool=pool, workers=workers, log=log,
                screened_out=screened)
    rows, key = [], []
    for i, sc in enumerate(screened, 1):
        rid = f"P{i:03d}"
        key.append({"id": rid, "wallet": sc["wallet"]})
        c = sc["char"] or {}
        rows.append({"id": rid, "activity_rank": i, "stage": "week 1: " + sc["reason"],
                     "taker_frac_w1": c.get("taker_frac"), "actions_w1": c.get("actions"),
                     "style": style_label(c) if c else ""})
    trades1 = {e["wallet"]: e["trades"] for e in elig_found}      # week-1 fills, already filtered to week 1
    elig = [i for i, sc in enumerate(screened) if sc["reason"] == "eligible"]
    log(f"week 1: {len(screened)} screened, {len(elig)} eligible takers; computing PnL CIs")
    for i in elig:
        u = screened[i]["wallet"]
        try:
            st = week_stats(u, trades1[u], ctx1.markets, s1, e1)
            rows[i].update({f"{k}_w1": v for k, v in st.items()})
            rows[i]["stage"] = ("week 1: significantly positive" if st["significant_positive"]
                                else "week 1: not significantly positive")
        except Exception as ex:
            rows[i]["stage"] = f"week 1: error {type(ex).__name__}: {ex}"
    sel1 = [i for i in elig if rows[i].get("significant_positive_w1")]
    log(f"week 1: {len(sel1)} of {len(elig)} eligible takers significantly positive")

    # ---------------- week 2: confirmation (markets only)
    ctx23 = _light_context(s2, e3, workers, log)
    m2 = {w: m for w, m in ctx23.markets.items() if w <= e2}
    trades23 = {}
    for i in sel1:
        u = screened[i]["wallet"]
        try:
            tr = fetch_user_trades(u, s2 - 3600, e3 + WINDOW)
            trades23[i] = tr
            st = week_stats(u, tr, m2, s2, e2)
            rows[i].update({f"{k}_w2": v for k, v in st.items()})
            t2 = tr[(tr.window_ts >= s2) & (tr.window_ts <= e2)]
            rows[i]["taker_frac_w2"] = float(t2["taker"].mean()) if len(t2) else np.nan
            rows[i]["stage"] = ("week 2: still significantly positive" if st["significant_positive"]
                                else "week 2: not significantly positive")
        except Exception as ex:
            rows[i]["stage"] = f"week 2: error {type(ex).__name__}: {ex}"
    sel2 = [i for i in sel1 if rows[i].get("significant_positive_w2")]
    log(f"week 2: {len(sel2)} of {len(sel1)} survive")

    # ---------------- clone: train week 2, test week 3 (first time week 3 is used)
    if sel2:
        log("loading BTC prices and trade tapes for weeks 2-3")
        ctx23.btc = BtcSeries(s2 - 3600, e3 + WINDOW + 60, workers)
        ctx23.tapes = fetch_tapes(ctx23.markets, workers,
                                  progress=lambda i, n: log(f"market tapes {i}/{n}") if i % 500 == 0 or i == n else None)
    splits = []
    for i in sel2:
        u, rid = screened[i]["wallet"], rows[i]["id"]
        t0 = time.time()
        try:
            tr = trades23[i]
            tr = tr[(tr.window_ts >= s2) & (tr.window_ts <= e3)]
            res = analyze(u, ctx=ctx23, trades=tr, mode="taker", boot=boot, workers=workers,
                          log=lambda m: None, cut_ts=s3)
            if res.eval is None:
                rows[i]["stage"] = "clone: not trained (" + " ".join(res.notes) + ")"
            else:
                ev = res.eval
                pc, pb, rp = ev["policies"]["clone"], ev["policies"]["baseline"], ev["real"]["pnl"]
                d = ev["diff"]["clone-real"]["pnl"]
                clone_pol = res.policy.policies["clone"]
                rows[i].update({
                    "stage": "cloned", "test_windows": ev["n_windows"],
                    "bot_pnl_w3": rp[0], "bot_pnl_w3_lo": rp[1], "bot_pnl_w3_hi": rp[2],
                    "bot_significant_positive_w3": bool(rp[1] > 0),
                    "clone_pnl_w3": pc["pnl"][0], "clone_pnl_w3_lo": pc["pnl"][1], "clone_pnl_w3_hi": pc["pnl"][2],
                    "clone_significant_positive_w3": bool(pc["pnl"][1] > 0),
                    "clone_minus_bot": d[0], "clone_minus_bot_lo": d[1], "clone_minus_bot_hi": d[2],
                    "naive_rule_pnl_w3": pb["pnl"][0],
                    "f1": pc["f1_closed"][0], "f1_lo": pc["f1_closed"][1], "f1_hi": pc["f1_closed"][2],
                    "f1_baseline": pb["f1_closed"][0], "f1_open": pc["f1_pm1"][0],
                    "volume_ratio": pc["volume_ratio"][0], "windows_ratio": pc["windows_ratio"][0],
                    "variant": res.policy.variant, "clone_buy_cap_usdc": clone_pol.buy_cap,
                })
        except Exception as ex:
            rows[i]["stage"] = f"clone: error {type(ex).__name__}: {ex}"
            log(traceback.format_exc(limit=2))
        # where does the bot's profit come from (all 21 days)
        try:
            t23 = trades23[i]
            # week 1 and weeks 2-3 fills cover disjoint windows, so concatenating double-counts nothing
            tr_all = pd.concat([trades1[u], t23[(t23.window_ts >= s2) & (t23.window_ts <= e3)]], ignore_index=True)
            mk = {**ctx1.markets, **ctx23.markets}
            w = window_pnls(u, tr_all, mk, s1, e3)
            splits.append({"id": rid, **bet_split(w, weeks)})
        except Exception as ex:
            splits.append({"id": rid, "profit_source": f"error {type(ex).__name__}: {ex}"})
        r = rows[i]
        log(f"{rid} {r['stage']} bot={r.get('bot_pnl_w3', np.nan):+.0f} clone={r.get('clone_pnl_w3', np.nan):+.0f} "
            f"F1={r.get('f1', np.nan):.2f} ({time.time() - t0:.0f}s)")

    df, sp = pd.DataFrame(rows), pd.DataFrame(splits)
    funnel = {
        "weeks": labels, "screened": len(screened), "eligible_w1": len(elig),
        "significant_w1": len(sel1), "survive_w2": len(sel2),
        "cloned": int((df["stage"] == "cloned").sum()) if len(df) else 0,
        "bot_significant_w3": int(df.get("bot_significant_positive_w3", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
        "clone_significant_w3": int(df.get("clone_significant_positive_w3", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
    }
    stamp = datetime.fromtimestamp(e3 + WINDOW, timezone.utc).strftime("%Y%m%d_%H%M")
    out = out or ROOT / "reports" / f"profitable_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    keydir = ROOT / "data" / "batch_keys"
    keydir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(key).to_csv(keydir / f"profitable_{stamp}_key.csv", index=False)
    df.to_csv(out / "wallets.csv", index=False)
    sp.to_csv(out / "bet_split.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"funnel": funnel}, indent=2, default=float))
    (out / "report.html").write_text(render(df, sp, funnel))
    log(f"report: {out / 'report.html'} · key (private): {keydir / f'profitable_{stamp}_key.csv'}")
    return out


def _f(v, f="{:+,.0f}"):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def render(df: pd.DataFrame, sp: pd.DataFrame, fn: dict) -> str:
    cl = df[df["stage"] == "cloned"] if len(df) else df
    surv = "".join(
        f"<tr><td>{r['id']}</td><td>{html.escape(str(r.get('style', '')))}</td>"
        f"<td>{_f(r['pnl_w1'])} [{_f(r['pnl_lo_w1'])}, {_f(r['pnl_hi_w1'])}]</td>"
        f"<td>{_f(r['pnl_w2'])} [{_f(r['pnl_lo_w2'])}, {_f(r['pnl_hi_w2'])}]</td>"
        f"<td><b>{_f(r['bot_pnl_w3'])}</b> [{_f(r['bot_pnl_w3_lo'])}, {_f(r['bot_pnl_w3_hi'])}]</td>"
        f"<td><b>{_f(r['clone_pnl_w3'])}</b> [{_f(r['clone_pnl_w3_lo'])}, {_f(r['clone_pnl_w3_hi'])}] "
        f"{'✓' if r['clone_significant_positive_w3'] else '–'}</td>"
        f"<td>{_f(r['f1'], '{:.2f}')} [{_f(r['f1_lo'], '{:.2f}')}, {_f(r['f1_hi'], '{:.2f}')}]</td>"
        f"<td>{_f(r['volume_ratio'], '{:.0%}')}</td><td>{r['variant']}</td></tr>"
        for r in cl.to_dict("records"))
    bets = "".join(
        f"<tr><td>{r['id']}</td><td>{_f(r.get('bet_threshold_usdc'), '{:,.2f}')}$</td>"
        f"<td>{_f(r.get('large_volume_share'), '{:.0%}')}</td>"
        f"<td>{_f(r.get('all_typical_pnl'))} [{_f(r.get('all_typical_lo'))}, {_f(r.get('all_typical_hi'))}]</td>"
        f"<td>{_f(r.get('all_large_pnl'))} [{_f(r.get('all_large_lo'))}, {_f(r.get('all_large_hi'))}]</td>"
        f"<td>{_f(r.get('w3_typical_pnl'))} / {_f(r.get('w3_large_pnl'))}</td>"
        f"<td><b>{html.escape(str(r.get('profit_source')))}</b></td></tr>"
        for r in sp.to_dict("records"))
    stages = df["stage"].value_counts().to_dict() if len(df) else {}
    allrows = "".join(f"<tr><td>{r['id']}</td><td>{html.escape(r['stage'])}</td>"
                      f"<td>{_f(r.get('pnl_w1'))}</td><td>{_f(r.get('pnl_w2'))}</td></tr>"
                      for r in df.to_dict("records"))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>pmclone: profitable bots</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Helvetica,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#1d2433}}
table{{border-collapse:collapse;margin:8px 0}} td,th{{padding:4px 10px;border-bottom:1px solid #eef0f4;text-align:left}}
.sub{{color:#5c6577}}</style></head><body>
<h1>Can we clone a profitable taker bot?</h1>
<p class="sub">Week 1 (selection): {fn['weeks'][0]} · week 2 (confirmation, training): {fn['weeks'][1]} ·
week 3 (test, unseen): {fn['weeks'][2]}. Significance = 95% bootstrap CI over windows above zero. Wallets anonymised.</p>
<h2>Funnel</h2><ul>
<li>{fn['screened']} most active taker wallets screened in week 1; {fn['eligible_w1']} eligible (taker share ≥ 50%, ≥ 100 actions).</li>
<li>{fn['significant_w1']} significantly profitable in week 1.</li>
<li><b>{fn['survive_w2']}</b> still significantly profitable in week 2.</li>
<li>Week 3: bot significantly profitable in {fn['bot_significant_w3']}; clone significantly profitable in <b>{fn['clone_significant_w3']}</b> of {fn['cloned']} cloned.</li></ul>
<h2>Survivors: bot vs clone in week 3</h2>
<table><tr><th>id</th><th>style (week 1)</th><th>bot week 1</th><th>bot week 2</th><th>bot week 3</th><th>clone week 3 (✓ = CI &gt; 0)</th>
<th>closed-loop F1</th><th>volume vs bot</th><th>features</th></tr>{surv}</table>
<h2>Where does the profit come from?</h2>
<p class="sub">Per-window PnL over the 21 days, split by the bot's total buys in the window: typical (≤ its 95th
percentile) vs large (above). [95% CI]</p>
<table><tr><th>id</th><th>95th pct buys / window</th><th>volume in large bets</th><th>typical bets PnL</th>
<th>large bets PnL</th><th>week 3 typical / large</th><th>profit from</th></tr>{bets}</table>
<h2>Every screened wallet</h2><p class="sub">{html.escape(json.dumps(stages))}</p>
<table><tr><th>id</th><th>stage</th><th>PnL week 1</th><th>PnL week 2</th></tr>{allrows}</table>
</body></html>"""
