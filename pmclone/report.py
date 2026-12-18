"""Charts and a self-contained HTML report (charts embedded as PNG)."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

UP, DOWN, GREY, ACC, GOLD = "#2a9d8f", "#e76f51", "#8d99ae", "#264653", "#e9c46a"

PNAMES_TAKER = {"clone": "Clone (conditional size)", "clone_median": "Clone (median size, old)",
                "rules": "Readable rules (tree)", "baseline": "Naive baseline"}
PNAMES_MAKER = {"clone": "Maker clone v2 (quote model)", "clone_pair": "v2 + inventory pair cap",
                "clone_v1": "Maker clone v1 (always quotes, old)", "baseline": "Naive baseline"}
PNAMES = {**PNAMES_TAKER}
PCOLORS = {"clone": DOWN, "clone_median": "#f4a261", "rules": GOLD, "baseline": GREY,
           "clone_v1": "#f4a261", "clone_pair": "#6a4c93"}


def pname(res, k):
    return (PNAMES_MAKER if res.mode == "maker" else PNAMES_TAKER).get(k, k)

SUMMARY_LABELS = {
    "fills": "Fills", "windows_traded": "Windows traded", "windows_total": "Windows in period",
    "participation": "Participation", "volume_usdc": "Volume (USDC)", "pnl": "Estimated PnL (USDC)",
    "fees": "Taker fees paid", "roi_on_buys": "ROI on buys", "win_rate_windows": "Profitable windows",
    "taker_frac": "Taker share of fills", "sell_frac": "Sell share of fills", "avg_buy_price": "Average buy price",
    "median_fill_usdc": "Median fill (USDC)", "median_window_buy_usdc": "Median buys per window (USDC)",
    "hedged_windows_frac": "Windows hedged on both sides (>50%)", "sharpe_per_window": "Sharpe per window",
    "proxy_accuracy": "Binance proxy agrees with Chainlink outcome",
    "split_usdc": "USDC split into Up+Down (not trades)",
}
PCT = {"participation", "roi_on_buys", "win_rate_windows", "taker_frac", "sell_frac", "hedged_windows_frac",
       "proxy_accuracy"}

TAKER_ROWS = [
    ("f1_closed", "Fidelity: action F1 of the clone trading on its own (±1 slot)", "{:.0%}"),
    ("precision_closed", "Clone actions the wallet really took (±1 slot)", "{:.0%}"),
    ("recall_closed", "Wallet actions the clone reproduced (±1 slot)", "{:.0%}"),
    ("f1_pm1", "Timing given the bot's real history (open-loop F1)", "{:.0%}"),
    ("window_overlap", "Overlap of windows traded", "{:.0%}"),
    ("same_action", "Same action when both act", "{:.0%}"),
    ("direction_agreement", "Same net direction", "{:.0%}"),
    ("pnl_corr", "Per-window PnL correlation", "{:.2f}"),
    ("windows_traded", "Windows traded", "{:.0f}"),
    ("windows_ratio", "Windows traded vs wallet", "{:.0%}"),
    ("volume", "Volume (USDC)", "{:,.0f}"),
    ("volume_ratio", "Volume vs wallet", "{:.0%}"),
    ("pnl", "PnL (USDC)", "{:+.2f}"),
]
MAKER_ROWS = [
    ("price_mae", "Mean error on the wallet's fill prices", "{:.3f}"),
    ("quote_f1", "Quote decision F1 (labelled test slots)", "{:.2f}"),
    ("quote_acc", "Quote decision accuracy", "{:.0%}"),
    ("window_f1", "Windows traded: F1 vs wallet", "{:.0%}"),
    ("direction_agreement", "Same net direction", "{:.0%}"),
    ("pnl_corr", "Per-window PnL correlation", "{:.2f}"),
    ("windows_traded", "Windows traded", "{:.0f}"),
    ("windows_ratio", "Windows traded vs wallet", "{:.0%}"),
    ("volume", "Volume (USDC)", "{:,.0f}"),
    ("volume_ratio", "Volume vs wallet", "{:.0%}"),
    ("pnl_hedged", "PnL from hedged pairs", "{:+.2f}"),
    ("pnl_directional", "PnL from directional shares", "{:+.2f}"),
    ("pnl", "PnL (USDC)", "{:+.2f}"),
]


# ------------------------------------------------------------------ charts

def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig_pnl(res):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    w = res.win.dropna(subset=["pnl"]).sort_index()
    ax.plot(pd.to_datetime(w.index, unit="s"), w["pnl"].cumsum(), color=ACC, lw=1.6)
    ax.axhline(0, color=GREY, lw=0.8)
    _style(ax, "Wallet cumulative PnL (USDC)")
    return fig


def fig_timing_prices(res):
    t = res.trades
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    bins = np.arange(-60, 301, 10)
    for taker, c, lab in ((False, UP, "maker"), (True, DOWN, "taker")):
        s = t.loc[t.taker == taker, "rel_t"].clip(-60, 300)
        if len(s):
            axes[0].hist(s, bins=bins, color=c, alpha=0.7, label=f"{lab} ({len(s)})")
    axes[0].legend(frameon=False)
    _style(axes[0], "When it trades (seconds from window open)", "seconds")
    b = t[t.side == "BUY"]
    for o, c in (("Up", UP), ("Down", DOWN)):
        axes[1].hist(b.loc[b.outcome == o, "price"], bins=np.linspace(0, 1, 41), color=c, alpha=0.7, label=o)
    axes[1].legend(frameon=False)
    _style(axes[1], "Price paid on buys", "price")
    return fig


def fig_context(res):
    b = res.trades[res.trades.side == "BUY"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for o, c in (("Up", UP), ("Down", DOWN)):
        s = b[b.outcome == o]
        axes[0].scatter(s["rel_t"].clip(-60, 300), s["delta_bps"].clip(-60, 60), s=6, alpha=0.4, color=c, label=f"buys {o}")
    axes[0].axhline(0, color=GREY, lw=0.8)
    axes[0].legend(frameon=False, markerscale=3)
    _style(axes[0], "BTC vs window open at each buy", "seconds from open", "delta (bps)")
    e = b["edge_vs_fair"].dropna()
    axes[1].hist(e.clip(-0.5, 0.5), bins=50, color=ACC, alpha=0.8)
    axes[1].axvline(0, color=GREY, lw=0.8)
    _style(axes[1], f"Edge vs model fair value (median {e.median():+.3f})", "fair − price paid")
    return fig


def fig_hours_sizes(res):
    t = res.trades
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.0))
    h = t.groupby(t["ts"] // 3600 % 24)["usdc"].sum().reindex(range(24), fill_value=0)
    axes[0].bar(h.index, h.values, color=ACC)
    _style(axes[0], "Volume by hour (UTC)", "hour")
    axes[1].hist(np.log10(t["usdc"].clip(lower=0.01)), bins=40, color=ACC, alpha=0.8)
    _style(axes[1], "Fill size (log10 USDC)", "log10 USDC")
    return fig


def fig_test(res):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    idx = res.sims["clone"].index
    xx = pd.to_datetime(idx, unit="s")
    ax.plot(xx, res.win["pnl"].reindex(idx).fillna(0).cumsum(), color=ACC, lw=2, label="real wallet")
    for k, s in res.sims.items():
        ax.plot(xx, s["clone_pnl"].cumsum(), color=PCOLORS.get(k, GREY), lw=1.4, label=pname(res, k))
    ax.axhline(0, color=GREY, lw=0.8)
    ax.legend(frameon=False, fontsize=9)
    exe = f"maker, queue={res.queue}" if res.mode == "maker" else res.fill
    _style(ax, f"Unseen test windows: cumulative PnL · execution {exe}")
    return fig


def fig_sizes(res):
    """USDC per action on the test windows: real wallet vs clones (taker mode)."""
    if res.mode != "taker" or res.test_actions is None or not res.sim_logs:
        return None
    fig, ax = plt.subplots(figsize=(9, 3.2))
    real = res.test_actions["label_usdc"]
    real = real[real > 0]
    allv = [real] + [lg["usdc"] for lg in res.sim_logs.values() if len(lg)]
    lo = np.log10(max(min(v.min() for v in allv), 1e-2))
    hi = np.log10(max(v.max() for v in allv)) + 0.01
    bins = np.linspace(lo, hi, 40)
    ax.hist(np.log10(real), bins=bins, color=ACC, alpha=0.55, label=f"real wallet ({len(real)} actions)")
    for k in ("clone", "clone_median"):
        lg = res.sim_logs.get(k)
        if lg is not None and len(lg):
            ax.hist(np.log10(lg["usdc"].clip(lower=1e-2)), bins=bins, histtype="step", lw=1.8,
                    color=PCOLORS[k], label=f"{pname(res, k)} ({len(lg)})")
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "Size per action on test windows (log10 USDC)", "log10 USDC per 5s slot")
    return fig


def behaviour_figures(res):
    return [fig_pnl(res), fig_timing_prices(res), fig_context(res), fig_hours_sizes(res)]


# ------------------------------------------------------------------ tables

def fmt_summary(k, v):
    if isinstance(v, float) and np.isnan(v):
        return "n/a"
    if k in PCT:
        return f"{v:.1%}"
    if isinstance(v, float):
        return f"{v:,.4f}" if abs(v) < 10 else f"{v:,.2f}"
    return f"{v:,}"


def comparison_rows(res):
    """(policy names, [(label, [(value, lo, hi, fmt) per policy])]) for the active mode."""
    rows = MAKER_ROWS if res.mode == "maker" else TAKER_ROWS
    names = list(res.eval["policies"])
    return names, [(lab, [(*res.eval["policies"][k][m], fmt) for k in names]) for m, lab, fmt in rows]


def baseline_text(res):
    pol = res.policy.policies.get("baseline") if res.policy else None
    if pol is None:
        return ""
    if res.mode == "maker":
        return (f"Naive baseline: rests bids on both sides at the market price minus a constant {pol.offset:.3f} "
                f"(the wallet's median offset), same active time and budget as the clone.")
    return (f"Naive baseline: once per window, {pol.entry_secs_left}s before the close (the wallet's typical entry), "
            f"buys whichever side trades at ≥ 0.50.")


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _fmt_cell(v, lo, hi, fmt):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "<td>n/a</td>"
    ci = "" if np.isnan(lo) else f'<br><span class="ci">[{fmt.format(lo)} · {fmt.format(hi)}]</span>'
    return f"<td><b>{fmt.format(v)}</b>{ci}</td>"


def _clone_html(res):
    if res.eval is None:
        return "<p>" + html.escape(" ".join(res.notes) or "Clone not trained.") + "</p>"
    names, rows = comparison_rows(res)
    head = "".join(f"<th>{pname(res, k)}</th>" for k in names)
    body = "".join(f"<tr><td>{lab}</td>" + "".join(_fmt_cell(*c) for c in cells) + "</tr>" for lab, cells in rows)
    r = res.eval["real"]
    p, lo, hi = r["pnl"]
    split = ""
    if "pnl_hedged" in r:
        split = (f' · hedged <b>{r["pnl_hedged"][0]:+.2f}</b> / directional <b>{r["pnl_directional"][0]:+.2f}</b>')
    body += (f'<tr class="real"><td>Real wallet</td><td colspan="{len(names)}">PnL <b>{p:+.2f}</b> '
             f'<span class="ci">[{lo:+.2f} · {hi:+.2f}]</span>{split} · volume <b>{r.get("volume", float("nan")):,.0f}</b>'
             f' · windows traded <b>{r["windows_traded"]:.0f}</b></td></tr>')
    verdict = "".join(f"<li>{html.escape(x)}</li>" for x in res.eval["verdict"] + res.notes)
    if res.mode == "taker":
        pol = res.policy
        imp = "".join(f"<tr><td>{k}</td><td>{v:.3f}</td></tr>" for k, v in list(pol.importance.items())[:8] if v > 0)
        sizes = "".join(f"<tr><td>{k}</td><td>{v:,.2f}</td></tr>" for k, v in pol.size_usdc.items())
        fs = fig_sizes(res)
        sz = res.policy.policies["clone"].sizer
        size_txt = ("Conditional size model (log-USDC gradient boosting, smearing factor "
                    f"{sz.smear:.2f}, clipped to {sz.lo:,.2f}–{sz.hi:,.2f}$)." if sz is not None else
                    "Fewer than 30 training actions: the clone uses the median size per action.")
        extra = f"""<h3>Sizing</h3><p class="sub">{size_txt}</p>{_img(fs) if fs is not None else ""}
          <div class="grid"><div><h3>Most used features</h3><table>{imp}</table></div>
          <div><h3>Size per action (median USDC)</h3><table>{sizes}</table></div></div>
          <h3>Approximate rules: when it acts</h3><pre>{html.escape(pol.rules_when)}</pre>
          <h3>Approximate rules: what it does when it acts</h3><pre>{html.escape(pol.rules_side or 'single action')}</pre>"""
        what = (f"Taker mode: every {res.step}s the clone chooses between waiting and buying/selling Up or Down. "
                f"Execution: <b>{res.fill}</b>.")
    else:
        c = res.policy.policies["clone"]
        st = res.policy.label_stats
        thr = f"{st['threshold']:.3f}" if "threshold" in st else "n/a"
        extra = f"""<h3>Quoting policy</h3><table>
          <tr><td>Reference bid for labels</td><td>{st.get('reference', 'price model')}</td></tr>
          <tr><td>Labelled training slots (taker traded through the reference bid)</td><td>{st['labelled']:,}</td></tr>
          <tr><td>… wallet filled (quoting) / not filled (not quoting)</td><td>{st['quoting']:,} / {st['not_quoting']:,}</td></tr>
          <tr><td>P(quoting) threshold</td><td>{thr}</td></tr>
          <tr><td>Inventory pair cap (v2 + pair)</td><td>{res.policy.policies.get('clone_pair').pair_cap if 'clone_pair' in res.policy.policies else 'off'}</td></tr>
          <tr><td>Active from / to (s from open)</td><td>{c.active[0]} / {c.active[1]}</td></tr>
          <tr><td>Resting size per side</td><td>{c.quote_shares:,.1f} shares</td></tr>
          <tr><td>Budget per window</td><td>{c.budget_usdc:,.2f} USDC</td></tr>
          <tr><td>Median offset below market</td><td>{c.offset:+.3f}</td></tr></table>"""
        what = (f"Maker mode: the clone learns the <b>price</b> at which the wallet bids on each side and, from slots "
                f"where takers traded through that price, <b>whether</b> the wallet was quoting at all. It rests "
                f"those bids every {res.step}s against the real trade tape (queue={res.queue}).")
    return f"""
    <div class="verdict"><h3>Verdict</h3><ul>{verdict}</ul></div>
    <p class="sub">{what} Trained on the first 70% of windows, evaluated on the most recent 30%, using its own
    position as state.</p>
    {_img(fig_test(res))}
    <h3>Comparison on {res.eval['n_windows']} test windows</h3>
    <p class="sub">Value and 95% confidence interval (bootstrap over windows). {html.escape(baseline_text(res))}</p>
    <table class="cmp"><tr><th></th>{head}</tr>{body}</table>
    {extra}"""


def render(res) -> str:
    summ = "".join(f"<tr><td>{SUMMARY_LABELS.get(k, k)}</td><td>{fmt_summary(k, v)}</td></tr>"
                   for k, v in res.summary.items())
    figs = "".join(_img(f) for f in behaviour_figures(res))
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    title = html.escape(res.name or "Wallet")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>pmclone · {title}</title>
<style>
body{{font:14px/1.5 -apple-system,Segoe UI,Helvetica,sans-serif;max-width:1150px;margin:32px auto;padding:0 20px;color:#1d2433}}
h1{{font-size:22px;margin-bottom:0}} h2{{margin-top:36px;border-bottom:1px solid #e3e6ec;padding-bottom:4px}}
.sub{{color:#5c6577}} table{{border-collapse:collapse;margin:6px 0}} td{{padding:3px 14px 3px 0;border-bottom:1px solid #eef0f4}}
td:last-child{{text-align:right;font-variant-numeric:tabular-nums}} img{{max-width:100%;margin:10px 0}}
pre{{background:#f6f7f9;padding:12px;overflow:auto;font-size:12px}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:28px}}
.cmp td,.cmp th{{padding:6px 12px;text-align:right;border-bottom:1px solid #eef0f4;vertical-align:top}}
.cmp td:first-child,.cmp th:first-child{{text-align:left}} .ci{{color:#8a93a5;font-size:12px}} .real td{{background:#f6f7f9}}
.verdict{{background:#eef6f5;border-left:3px solid #2a9d8f;padding:4px 16px;margin:12px 0}}
.note{{background:#fff7e6;border-left:3px solid #f4a261;padding:8px 12px;font-size:13px}}
</style></head><body>
<h1>{title} · BTC 5-minute Up/Down</h1>
<div class="sub">{html.escape(res.user)} · {res.period} · {res.mode} mode · generated {gen}</div>
<h2>1 · Summary</h2><table>{summ}</table>
<h2>2 · Behaviour</h2>{figs}
<h2>3 · Cloned strategy</h2>{_clone_html(res)}
<h2>Limitations</h2>
<div class="note">Only executed fills are public: cancelled orders and unfilled quotes are invisible. There is no
historical order book: taker clones pay what other takers paid in the same 5 s slot, and maker queue position is estimated. PnL excludes
maker/taker rebates. BTC comes from Binance as a proxy for the Chainlink TWAP used for resolution. Not financial advice.</div>
</body></html>"""
