"""Batch mode: clone many taker wallets and study how well cloning works across them.

    pmclone batch --days 7 --top 30

1. Fresh taker scan: sample every k-th window, collect the wallets on the TAKER side of
   its fills, screen the most active ones (taker share >= 50%, >= `min_actions` actions)
   and keep the top N by consistency (t-statistic of per-window PnL).
2. Full taker-mode analysis of each wallet on shared market data. A wallet whose analysis
   fails stays in the results with its error: nothing is dropped.
3. Cross-wallet report: F1 distribution (median, IQR), share of wallets where the clone
   significantly beats the naive baseline, best/worst cases, and which wallet
   characteristics predict fidelity (Spearman, Holm-corrected).

Wallets are anonymised as T01..TNN in every output; the key is written to data/ only.
"""
from __future__ import annotations

import base64
import html
import io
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
from scipy.stats import spearmanr

from . import analysis
from .http import ROOT, cached
from .pipeline import Context, analyze, fmt_period, period_bounds
from .polymarket import WINDOW, _paginate, fetch_user_conversions, fetch_user_trades

STEP, PRE = 5, 60


# ------------------------------------------------------------------ discovery

def _taker_participants(m) -> list[str]:
    """Wallets on the taker side of a market's fills."""
    closed = m.winner is not None and m.window_ts + WINDOW < time.time() - 120

    def fetch():
        rows = _paginate("/trades", {"condition": m.condition_id, "limit": 1000, "taker_only": "true"})
        return [r["proxy_wallet"].lower() for r in rows]

    return cached(f"takers:{m.condition_id}", fetch, store=lambda _: closed)


def count_actions(trades: pd.DataFrame, step: int = STEP, pre: int = PRE) -> int:
    """Distinct decision slots with at least one fill (what the taker clone learns from)."""
    rel = trades["ts"] - trades["window_ts"]
    t = trades[(rel >= -pre) & (rel < WINDOW)]
    return int(len(set(zip(t["window_ts"], (t["ts"] - (t["window_ts"] - pre)) // step))))


def characteristics(trades: pd.DataFrame, n_windows_total: int, step: int = STEP, pre: int = PRE) -> dict:
    """Behavioural profile of a wallet over the whole period (before any modelling)."""
    t = trades.copy()
    t["rel_t"] = t["ts"] - t["window_ts"]
    t = t[(t.rel_t >= -pre) & (t.rel_t < WINDOW)]
    t["slot"] = (t["ts"] - (t["window_ts"] - pre)) // step
    per_slot = t.groupby(["window_ts", "slot"])["usdc"].sum()
    first = t.groupby("window_ts")["rel_t"].min()
    buys = t[t.side == "BUY"]
    nw = t["window_ts"].nunique()
    return {
        "taker_frac": float(t["taker"].mean()),
        "sell_frac": float((t.side == "SELL").mean()),
        "participation": nw / max(n_windows_total, 1),
        "actions": int(len(per_slot)),
        "actions_per_window": len(per_slot) / max(nw, 1),
        "fills_per_window": len(t) / max(nw, 1),
        "entry_secs_left": float(WINDOW - first.median()) if len(first) else np.nan,
        "entry_spread_s": float(first.quantile(0.75) - first.quantile(0.25)) if len(first) else np.nan,
        "avg_buy_price": float((buys.price * buys["size"]).sum() / buys["size"].sum()) if len(buys) else np.nan,
        "median_action_usdc": float(per_slot.median()) if len(per_slot) else np.nan,
        "size_cv": float(per_slot.std() / per_slot.mean()) if len(per_slot) > 1 and per_slot.mean() > 0 else np.nan,
        "both_sides_frac": float((buys.groupby("window_ts")["outcome"].nunique() > 1).mean()) if len(buys) else np.nan,
    }


def style_label(c: dict) -> str:
    p, e = c["avg_buy_price"], c["entry_secs_left"]
    price = "favourite buyer" if p >= 0.65 else "underdog buyer" if p <= 0.35 else "near-50/50 buyer"
    timing = "late" if e <= 90 else "early" if e >= 210 else "mid-window"
    return f"{price}, {timing} entry"


def find_takers(ctx: Context, top: int = 30, min_actions: int = 100, min_taker_frac: float = 0.5,
                sample_every: int = 6, pool_step: int = 60, max_pool: int = 360, workers: int = 8,
                log: Callable[[str], None] = print, screened_out: list | None = None) -> tuple[list[dict], dict]:
    """Screen the most active taker wallets until `top` eligible ones are found (or the pool runs out).
    `screened_out`: if given, every screened wallet is appended as {wallet, char, reason} (nothing is dropped)."""
    windows = [w for w in range(ctx.start, ctx.end + 1, WINDOW) if w in ctx.markets]
    sample = [ctx.markets[w] for w in windows[::sample_every]]
    log(f"collecting taker-side participants from {len(sample)} sampled windows")
    seen: Counter = Counter()
    with ThreadPoolExecutor(workers) as ex:
        for wallets in ex.map(_taker_participants, sample):
            seen.update(set(wallets))
    ranked = [w for w, _ in seen.most_common()]
    log(f"{len(ranked)} distinct taker wallets in the sample")

    def screen(u):
        try:
            tr = fetch_user_trades(u, ctx.start - 3600, ctx.end + WINDOW)
            tr = tr[(tr.window_ts >= ctx.start) & (tr.window_ts <= ctx.end)] if len(tr) else tr
            if tr.empty:
                return u, None, None
            c = characteristics(tr, len(ctx.markets))
            if c["taker_frac"] < min_taker_frac or c["actions"] < min_actions:
                return u, c, None
            t2 = analysis.add_fees(tr, ctx.markets)
            conv = fetch_user_conversions(u, ctx.start, ctx.end + WINDOW)
            w = analysis.window_pnl(t2, ctx.markets, conv).dropna(subset=["pnl"])
            p = w["pnl"].to_numpy()
            sd = p.std(ddof=1) if len(p) > 1 else 0
            c["t_stat"] = float(p.mean() / sd * np.sqrt(len(p))) if sd > 0 else np.nan
            c["pnl_full_period"] = float(p.sum())
            return u, c, tr
        except Exception as e:  # screening failure: not eligible, but logged
            log(f"screening error ({type(e).__name__}): {e}")
            return u, None, None

    eligible, screened = [], 0
    with ThreadPoolExecutor(max(1, workers // 2)) as ex:
        while screened < min(len(ranked), max_pool):
            batch = ranked[screened:screened + pool_step]
            for u, c, tr in ex.map(screen, batch):
                if screened_out is not None:
                    reason = ("eligible" if tr is not None else "no fills or screening error" if c is None
                              else f"taker share < {min_taker_frac:.0%}" if c["taker_frac"] < min_taker_frac
                              else f"< {min_actions} actions")
                    screened_out.append({"wallet": u, "char": c, "reason": reason, "seen_in_sample": seen[u]})
                if tr is not None:
                    eligible.append({"wallet": u, "char": c, "trades": tr, "seen_in_sample": seen[u]})
            screened += len(batch)
            log(f"screened {screened} wallets: {len(eligible)} eligible takers")
            if len(eligible) >= top:
                break
    eligible.sort(key=lambda e: -(e["char"]["t_stat"] if not np.isnan(e["char"]["t_stat"]) else -1e9))
    info = {"sampled_windows": len(sample), "distinct_takers": len(ranked), "screened": screened,
            "eligible": len(eligible), "selected": min(top, len(eligible))}
    return eligible[:top], info


# ------------------------------------------------------------------ run

def _row(rid: str, e: dict, res=None, err: str | None = None) -> dict:
    c = e["char"]
    row = {"id": rid, "status": "ok" if err is None else f"failed: {err}", "style": style_label(c),
           **{k: c[k] for k in ("taker_frac", "sell_frac", "participation", "actions", "actions_per_window",
                                "fills_per_window", "entry_secs_left", "entry_spread_s", "avg_buy_price",
                                "median_action_usdc", "size_cv", "both_sides_frac", "t_stat")}}
    if res is None or res.eval is None:
        if res is not None and err is None:
            row["status"] = "failed: " + (" ".join(res.notes) or "no clone trained")
        return row
    ev = res.eval
    pc, pb = ev["policies"]["clone"], ev["policies"]["baseline"]
    g = ev["diff"]["clone-baseline"]["f1_closed"]
    go = ev["diff"]["clone-baseline"]["f1_pm1"]
    d = ev["diff"]["clone-real"]["pnl"]
    rp = ev["real"]["pnl"]
    row.update({
        "test_windows": ev["n_windows"],
        # main metric: closed-loop F1 (the clone trading on its own position and history)
        "f1": pc["f1_closed"][0], "f1_lo": pc["f1_closed"][1], "f1_hi": pc["f1_closed"][2],
        "f1_baseline": pb["f1_closed"][0],
        "f1_gain": g[0], "f1_gain_lo": g[1], "f1_gain_hi": g[2],
        "beats_baseline": bool(g[1] > 0),
        # secondary: open-loop F1 = timing given the bot's real history
        "f1_open": pc["f1_pm1"][0], "f1_open_lo": pc["f1_pm1"][1], "f1_open_hi": pc["f1_pm1"][2],
        "f1_open_baseline": pb["f1_pm1"][0],
        "f1_open_gain": go[0], "f1_open_gain_lo": go[1], "f1_open_gain_hi": go[2],
        "beats_baseline_open": bool(go[1] > 0),
        "self_start_gap": pc["f1_pm1"][0] - pc["f1_closed"][0],
        "variant": getattr(res.policy, "variant", "current"),
        **{f"val_f1_{k}": v for k, v in getattr(res.policy, "val_f1", {}).items()},
        "clone_pnl": pc["pnl"][0], "clone_pnl_lo": pc["pnl"][1], "clone_pnl_hi": pc["pnl"][2],
        "real_pnl": rp[0], "real_pnl_lo": rp[1], "real_pnl_hi": rp[2],
        "pnl_diff": d[0], "pnl_diff_lo": d[1], "pnl_diff_hi": d[2],
        "pnl_diff_significant": bool(d[1] > 0 or d[2] < 0),
        "real_edge_significant": bool(rp[1] > 0 or rp[2] < 0),
        "volume_ratio": pc["volume_ratio"][0], "windows_ratio": pc["windows_ratio"][0],
        "too_passive_or_undersized": bool(pc["windows_ratio"][0] < 0.5 or pc["volume_ratio"][0] < 0.25),
    })
    return row


PREDICTORS = ["entry_secs_left", "entry_spread_s", "avg_buy_price", "actions_per_window", "fills_per_window",
              "participation", "actions", "median_action_usdc", "size_cv", "sell_frac", "both_sides_frac"]


def predictors_of_fidelity(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of each characteristic with clone F1 (closed-loop) across wallets, Holm-corrected."""
    ok = df[df["status"] == "ok"]
    rows = []
    for c in PREDICTORS:
        x, y = ok[c], ok["f1"]
        m = x.notna() & y.notna()
        if m.sum() >= 5 and x[m].nunique() > 1:
            rho, p = spearmanr(x[m], y[m])
            rows.append({"characteristic": c, "n": int(m.sum()), "spearman_rho": float(rho), "p": float(p)})
    cols = ["characteristic", "n", "spearman_rho", "p", "p_holm", "significant_holm"]
    if not rows:
        return pd.DataFrame(columns=cols)
    r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    if len(r):
        k = len(r)
        adj = np.maximum.accumulate([min(1.0, p * (k - i)) for i, p in enumerate(r["p"])])
        r["p_holm"] = adj
        r["significant_holm"] = r["p_holm"] < 0.05
    return r


CASE_COLS = ["id", "style", "f1", "f1_gain", "f1_open", "windows_ratio", "real_pnl", "clone_pnl"]


def distribution(df: pd.DataFrame) -> dict:
    ok = df[df["status"] == "ok"].copy()
    # failed rows leave NaN in the flag columns, which turns them into object dtype: cast back to bool
    for c in ("beats_baseline", "beats_baseline_open", "pnl_diff_significant", "real_edge_significant", "too_passive_or_undersized"):
        if c in ok:
            ok[c] = ok[c].astype(bool)
    f1 = ok["f1"]
    best = ok.nlargest(3, "f1")
    worst = ok.nsmallest(3, "f1")
    return {
        "wallets": len(df), "analysed": len(ok), "failed": int((df["status"] != "ok").sum()),
        "f1_median": float(f1.median()) if len(f1) else np.nan,
        "f1_q1": float(f1.quantile(0.25)) if len(f1) else np.nan,
        "f1_q3": float(f1.quantile(0.75)) if len(f1) else np.nan,
        "f1_gain_median": float(ok["f1_gain"].median()) if len(ok) else np.nan,
        "f1_open_median": float(ok["f1_open"].median()) if len(ok) else np.nan,
        "f1_open_q1": float(ok["f1_open"].quantile(0.25)) if len(ok) else np.nan,
        "f1_open_q3": float(ok["f1_open"].quantile(0.75)) if len(ok) else np.nan,
        "beats_baseline_open_n": int(ok["beats_baseline_open"].sum()) if len(ok) else 0,
        "self_start_gap_median": float(ok["self_start_gap"].median()) if len(ok) else np.nan,
        "beats_baseline_n": int(ok["beats_baseline"].sum()) if len(ok) else 0,
        "beats_baseline_share_of_all": float(ok["beats_baseline"].sum() / max(len(df), 1)),
        "beats_baseline_share_of_analysed": float(ok["beats_baseline"].mean()) if len(ok) else np.nan,
        "pnl_compatible_n": int((~ok["pnl_diff_significant"]).sum()) if len(ok) else 0,
        "real_edge_significant_n": int(ok["real_edge_significant"].sum()) if len(ok) else 0,
        "passive_n": int(ok["too_passive_or_undersized"].sum()) if len(ok) else 0,
        "best": best[CASE_COLS].to_dict("records"),
        "worst": worst[CASE_COLS].to_dict("records"),
    }


def run(days: float = 7, top: int = 30, min_actions: int = 100, end: int | None = None, boot: int = 1000,
        workers: int = 8, out: Path | None = None, log: Callable[[str], None] = print) -> Path:
    start, end = period_bounds(days, end)
    period = fmt_period(start, end)
    log(f"batch · {period} · top {top} takers with >= {min_actions} actions")
    ctx = Context.load(start, end, workers, log)
    picked, info = find_takers(ctx, top=top, min_actions=min_actions, workers=workers, log=log)
    if len(picked) < top:
        log(f"only {len(picked)} eligible takers found (screened {info['screened']})")

    rows, key = [], []
    for i, e in enumerate(picked, 1):
        rid = f"T{i:02d}"
        key.append({"id": rid, "wallet": e["wallet"]})
        t0 = time.time()
        try:
            res = analyze(e["wallet"], ctx=ctx, trades=e["trades"], mode="taker", boot=boot, workers=workers,
                          log=lambda m: None)
            rows.append(_row(rid, e, res))
        except Exception as ex:  # keep the wallet, record why
            rows.append(_row(rid, e, err=f"{type(ex).__name__}: {ex}"))
            log(traceback.format_exc(limit=2))
        r = rows[-1]
        log(f"{rid} {r['status']:<8} F1={r.get('f1', float('nan')):.2f} "
            f"gain={r.get('f1_gain', float('nan')):+.2f} ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    stamp = datetime.fromtimestamp(end, timezone.utc).strftime("%Y%m%d_%H%M")
    out = out or ROOT / "reports" / f"batch_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    keydir = ROOT / "data" / "batch_keys"
    keydir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(key).to_csv(keydir / f"batch_{stamp}_key.csv", index=False)

    dist = distribution(df)
    preds = predictors_of_fidelity(df)
    df.to_csv(out / "summary.csv", index=False)
    preds.to_csv(out / "predictors.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"period": period, "selection": info, "distribution": dist},
                                                 indent=2, default=float))
    (out / "report.html").write_text(render(df, dist, preds, info, period, min_actions))
    if dist["analysed"]:
        fidelity_chart(df, out / "fidelity.png", title=f"Cloning {len(df)} Polymarket bots: fidelity vs a naive rule",
                       footer=f"{days:g} days of public data · Bitcoin 5-minute Up/Down markets · "
                              "github.com/matteobertoli194/pmclone")
    log(f"report: {out / 'report.html'} · key (private): {keydir / f'batch_{stamp}_key.csv'}")
    return out


# ------------------------------------------------------------------ report

def _img(fig) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def figures(df: pd.DataFrame, preds: pd.DataFrame) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .report import ACC, DOWN, GREY, UP, _style

    ok = df[df.status == "ok"].sort_values("f1")
    figs = []
    fig, ax = plt.subplots(figsize=(9, max(3, 0.28 * len(ok) + 1)))
    y = np.arange(len(ok))
    ax.hlines(y, ok["f1_lo"], ok["f1_hi"], color=np.where(ok["beats_baseline"], UP, GREY), lw=2)
    ax.plot(ok["f1_open"], y, "o", mfc="none", mec=GREY, ms=6, label="timing given the bot's real history")
    ax.plot(ok["f1"], y, "o", color=ACC, ms=5, label="clone on its own (95% CI)")
    ax.plot(ok["f1_baseline"], y, "|", color=DOWN, ms=10, mew=2, label="naive baseline")
    ax.set_yticks(y, ok["id"])
    ax.legend(frameon=False, loc="lower right")
    _style(ax, "Fidelity per wallet (green = significantly beats the baseline)", "action F1, ±1 slot, clone trading on its own")
    figs.append(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    lim = [min(ok["real_pnl"].min(), ok["clone_pnl"].min()), max(ok["real_pnl"].max(), ok["clone_pnl"].max())]
    ax.plot(lim, lim, color=GREY, lw=0.8)
    ax.scatter(ok["real_pnl"], ok["clone_pnl"], c=np.where(ok["pnl_diff_significant"], DOWN, ACC), s=28)
    for r in ok.itertuples():
        ax.annotate(r.id, (r.real_pnl, r.clone_pnl), fontsize=7, xytext=(3, 3), textcoords="offset points")
    _style(ax, "Clone vs real PnL on test windows (red = significantly different)", "real PnL (USDC)", "clone PnL (USDC)")
    figs.append(fig)

    top = preds.head(3)["characteristic"].tolist() if len(preds) else []
    if top:
        fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 3.4))
        for ax, c in zip(np.atleast_1d(axes), top):
            ax.scatter(ok[c], ok["f1"], color=ACC, s=24)
            r = preds.set_index("characteristic").loc[c]
            _style(ax, f"{c}\nρ={r.spearman_rho:+.2f}, Holm p={r.p_holm:.3f}", c, "clone F1")
        figs.append(fig)
    return figs


def _fmt(v, f="{:.2f}"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f.format(v)


def render(df, dist, preds, info, period, min_actions) -> str:
    rows = ""
    for r in df.sort_values("id").to_dict("records"):
        ok = r["status"] == "ok"
        rows += "<tr>" + "".join(f"<td>{x}</td>" for x in [
            r["id"], html.escape(r["style"]), f"{r['taker_frac']:.0%}", r["actions"],
            f"{r['entry_secs_left']:.0f}s", _fmt(r["avg_buy_price"]), _fmt(r["actions_per_window"], "{:.1f}"),
            (f"<b>{r['f1']:.2f}</b> <span class=ci>[{r['f1_lo']:.2f}, {r['f1_hi']:.2f}]</span>" if ok else "n/a"),
            (f"{r['f1_open']:.2f}" if ok else "n/a"),
            (f"{r['windows_ratio']:.0%}" if ok else "n/a"),
            (f"{r['f1_gain']:+.2f} <span class=ci>[{r['f1_gain_lo']:+.2f}, {r['f1_gain_hi']:+.2f}]</span> "
             + ("<b>✓</b>" if r["beats_baseline"] else "–") if ok else "n/a"),
            (f"{r['clone_pnl']:+.2f} vs {r['real_pnl']:+.2f}"
             + (" <b>≠</b>" if r["pnl_diff_significant"] else " ≈")
             + (" <i>passive</i>" if r["too_passive_or_undersized"] else "") if ok else "n/a"),
            html.escape(r["status"])]) + "</tr>"
    pr = "".join(f"<tr><td>{p.characteristic}</td><td>{p.n}</td><td>{p.spearman_rho:+.2f}</td><td>{p.p:.3f}</td>"
                 f"<td>{p.p_holm:.3f}</td><td>{'yes' if p.significant_holm else 'no'}</td></tr>"
                 for p in preds.itertuples()) if len(preds) else ""

    def cases(lst):
        return "".join(f"<li><b>{c['id']}</b> ({html.escape(c['style'])}): F1 {c['f1']:.2f} (open-loop "
                       f"{c['f1_open']:.2f}), gain vs baseline {c['f1_gain']:+.2f}, trades in {c['windows_ratio']:.0%} "
                       f"of the wallet's windows, real PnL {c['real_pnl']:+.2f}$, clone {c['clone_pnl']:+.2f}$</li>"
                       for c in lst)

    d = dist
    imgs = "".join(_img(f) for f in figures(df, preds)) if d["analysed"] else ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>pmclone batch</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Helvetica,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#1d2433}}
table{{border-collapse:collapse;margin:8px 0}} td,th{{padding:4px 10px;border-bottom:1px solid #eef0f4;text-align:left;vertical-align:top}}
.ci{{color:#8a93a5;font-size:12px}} .box{{background:#eef6f5;border-left:3px solid #2a9d8f;padding:6px 16px}} img{{max-width:100%}}
.sub{{color:#5c6577}}</style></head><body>
<h1>pmclone batch · {d['wallets']} taker wallets</h1>
<p class="sub">{period} · selection: {info['distinct_takers']} distinct taker wallets in {info['sampled_windows']} sampled
windows; the {info['screened']} most active were screened, {info['eligible']} met taker share ≥ 50% and ≥ {min_actions}
actions, top {info['selected']} by consistency (t-stat of per-window PnL). Wallets are anonymised.</p>
<div class="box"><h3>Distribution across wallets</h3><ul>
<li>Analysed: <b>{d['analysed']}</b> of {d['wallets']} ({d['failed']} failed, kept in the table below).</li>
<li>Clone fidelity F1 (clone trading on its own): median <b>{_fmt(d['f1_median'])}</b>,
IQR {_fmt(d['f1_q1'])}–{_fmt(d['f1_q3'])}.</li>
<li>Timing given the bot's real history (open-loop F1): median {_fmt(d['f1_open_median'])},
IQR {_fmt(d['f1_open_q1'])}–{_fmt(d['f1_open_q3'])}; beats the baseline in {d['beats_baseline_open_n']} of {d['wallets']}.
Median gap open − closed: {_fmt(d['self_start_gap_median'], '{:+.2f}')}.</li>
<li>Clone significantly beats the naive baseline in <b>{d['beats_baseline_n']} of {d['wallets']}</b> wallets
({d['beats_baseline_share_of_all']:.0%} of all; median F1 gain {_fmt(d['f1_gain_median'], '{:+.2f}')}).</li>
<li>Clone PnL statistically compatible with the wallet's in {d['pnl_compatible_n']} of {d['analysed']};
the clone is too passive or undersized in {d['passive_n']}.</li>
<li>Wallets whose own test-period profit is distinguishable from luck: {d['real_edge_significant_n']} of {d['analysed']}.</li>
</ul><b>Best cases</b><ul>{cases(d['best'])}</ul><b>Worst cases</b><ul>{cases(d['worst'])}</ul></div>
{imgs}
<h2>What predicts high fidelity?</h2>
<p class="sub">Spearman correlation between each wallet characteristic and clone F1 across analysed wallets. With
{d['analysed']} wallets and {len(preds)} characteristics, p-values are Holm-corrected for multiple comparisons.</p>
<table><tr><th>characteristic</th><th>n</th><th>ρ</th><th>p</th><th>p (Holm)</th><th>significant</th></tr>{pr}</table>
<h2>All wallets</h2>
<table><tr><th>id</th><th>style</th><th>taker</th><th>actions</th><th>entry (s left)</th><th>avg buy</th>
<th>actions / window</th><th>clone F1 [95% CI]</th><th>open-loop F1</th><th>windows vs wallet</th><th>F1 gain vs baseline</th><th>clone vs real PnL</th><th>status</th></tr>{rows}</table>
<p class="sub">Clone F1 = the clone's own simulated actions (its own position and history) vs the wallet's,
±1 slot. Open-loop F1 = the same policy's decisions when fed the wallet's real position and action count at every slot
(timing given the bot's real history). ✓ = gain significant (CI above 0). ≈ / ≠ = clone PnL compatible / significantly different from the
wallet's. <i>passive</i> = clone trades in &lt; 50% of the wallet's windows or with &lt; 25% of its volume.</p>
</body></html>"""


# ------------------------------------------------------------------ shareable chart

BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # steps 250 → 700
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def fidelity_chart(summary: pd.DataFrame, path: Path, title: str = "Cloning 30 Polymarket bots: fidelity vs a naive rule",
                   footer: str = "") -> Path:
    """Phone-readable dot plot (4:5, 1200×1500 px): one row per wallet sorted by clone F1 (closed-loop),
    95% CI bar, naive-baseline marker, hollow open-loop marker ("timing given the bot's real history"),
    dots coloured by regularity of entry time (spread of first-entry time), dashed median line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    df = summary.copy()
    ok = df[df["status"] == "ok"].sort_values("f1")
    failed = df[df["status"] != "ok"]
    n_all = len(df)
    beats = int(ok["beats_baseline"].astype(bool).sum())
    med = float(ok["f1"].median())

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(8, 10), dpi=150, facecolor="white")
    ax = fig.add_axes([0.13, 0.11, 0.70, 0.64])
    cax = fig.add_axes([0.86, 0.32, 0.025, 0.28])

    # failed wallets sit at the bottom with a label, so every wallet is visible
    rows = list(failed["id"]) + list(ok["id"])
    y = {rid: i for i, rid in enumerate(rows)}
    cmap = LinearSegmentedColormap.from_list("regularity", BLUE_RAMP[::-1])  # low spread (regular) = dark
    spread = ok["entry_spread_s"].astype(float)
    norm = Normalize(vmin=float(spread.min()), vmax=float(spread.quantile(0.95)))

    for x in (0, 0.25, 0.5, 0.75, 1.0):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    yy = [y[r] for r in ok["id"]]
    ax.hlines(yy, ok["f1_lo"], ok["f1_hi"], color=AXIS, lw=3, zorder=1, capstyle="round")
    ax.scatter(ok["f1_baseline"], yy, marker="|", s=160, linewidths=2.2, color=INK2, zorder=2)
    if "f1_open" in ok:
        ax.scatter(ok["f1_open"], yy, marker="o", s=70, facecolors="none", edgecolors=INK2, linewidths=1.4, zorder=2)
    ax.scatter(ok["f1"], yy, c=spread.clip(upper=norm.vmax), cmap=cmap, norm=norm, s=110,
               edgecolors="white", linewidths=1.6, zorder=3)
    for r in failed.itertuples():
        ax.text(0.01, y[r.id], "analysis failed", va="center", fontsize=11, color=INK2, style="italic")

    ax.axvline(med, color=INK2, lw=1.4, ls=(0, (5, 4)), zorder=1)
    ax.text(med, len(rows) + 0.1, f"median {med:.2f}", ha="center", va="bottom", fontsize=12, color=INK2,
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none"), zorder=4)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.8, len(rows) + 0.9)
    ax.set_yticks(range(len(rows)), rows, fontsize=11, color=INK2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"], fontsize=12, color=INK2)
    ax.set_xlabel("Fidelity: F1 of the clone's own trades vs the bot's, unseen windows", fontsize=13, color=INK2, labelpad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)

    handles = [Line2D([], [], marker="o", ls="none", ms=10, mfc=BLUE_RAMP[3], mec="white", mew=1.4,
                      label="Clone trading on its own (bar = 95% CI)"),
               Line2D([], [], marker="|", ls="none", ms=13, mew=2.2, color=INK2, label="Naive rule")]
    if "f1_open" in ok:
        handles.append(Line2D([], [], marker="o", ls="none", ms=8.5, mfc="none", mec=INK2, mew=1.4,
                              label="Timing given the bot's real history"))
    # legend sits between the subtitle and the plot, so it never covers a wallet's markers
    fig.legend(handles=handles, loc="upper left", frameon=False, fontsize=12, handletextpad=0.4,
               bbox_to_anchor=(0.035, 0.85), labelspacing=0.35)

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, colors=INK2, length=0)
    cb.set_ticks([norm.vmin, norm.vmax])
    cb.set_ticklabels(["regular", "irregular"])
    cax.set_title("Entry\ntime", fontsize=12, color=INK2, loc="left", pad=8)

    fig.text(0.04, 0.955, title, fontsize=19, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.04, 0.905, f"The clone beats the naive rule in {beats} of {n_all} bots · median fidelity {med:.2f}",
             fontsize=13.5, color=INK, ha="left", va="top")
    fig.text(0.04, 0.872, "Naive rule: once per window, at the bot's usual time, buy the favourite.",
             fontsize=12, color=INK2, ha="left", va="top")
    if footer:
        fig.text(0.04, 0.025, footer, fontsize=10.5, color=INK2, ha="left", va="bottom")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
