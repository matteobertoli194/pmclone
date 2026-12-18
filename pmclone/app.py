"""Polymarket Bot Analyzer — the public web app.

    streamlit run streamlit_app.py        (or `pmclone ui`)

Tabs: analyse a trader (fast, no clone), market insights (the bundled study summary), advanced (cloning tools).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pmclone import analyzer, http  # noqa: E402
from pmclone.insights import load_insights  # noqa: E402
from pmclone.polymarket import WINDOW  # noqa: E402

REPO = "https://github.com/matteobertoli194/pmclone"
ACCENT, SECOND, THIRD = "#0D9488", "#D97706", "#6366F1"    # validated categorical order (light surface)
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
VERDICT_STYLE = {"profit": ("#ECFDF5", "#047857", "✓"), "luck": ("#F3F4F6", "#374151", "≈"),
                 "loss": ("#FEF2F2", "#B91C1C", "✗")}
# Session-state keys. Results must never share a key with a form or widget: Streamlit refuses to set a key
# that a widget already owns (StreamlitWidgetAlreadyInstantiatedError).
K_FORM_ANALYSE, K_FORM_CLONE = "form_analyse", "form_clone"
K_RESULT_ANALYSIS, K_RESULT_CLONE = "result_analysis", "result_clone"
MAX_CONCURRENT = 2               # trader analyses at the same time
MAX_CLONES = 1                   # clones at the same time (Advanced tab); the others wait in a queue
CLONE_QUEUE_TIMEOUT = 20 * 60    # seconds a queued clone waits before giving up
CACHE_MB = 300
RPS = 5

CSS = f"""
<style>
.block-container {{max-width: 1100px; padding-top: 2.2rem; padding-bottom: 3rem;}}
h1, h2, h3 {{letter-spacing: -0.01em; color: {INK};}}
.hero-sub {{color: {MUTED}; font-size: 1.02rem; margin-top: -0.6rem; margin-bottom: 1.2rem;}}
.card {{border: 1px solid {GRID}; border-radius: 14px; padding: 1.1rem 1.25rem; background: #fff; height: 100%;}}
.card .kicker {{font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: {MUTED}; margin-bottom: .25rem;}}
.card .big {{font-size: 1.45rem; font-weight: 650; color: {INK}; line-height: 1.25;}}
.card p {{margin: .45rem 0 0 0; color: #374151; font-size: .95rem; line-height: 1.45;}}
.badge {{display: inline-block; padding: .18rem .6rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
        background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; margin-bottom: .4rem;}}
.badge.b {{background: #EEF2FF; color: #4338CA; border-color: #C7D2FE;}}
.ev {{color: {MUTED}; font-size: .85rem; margin-top: .55rem; line-height: 1.6;}}
.footer {{margin-top: 3rem; padding-top: 1rem; border-top: 1px solid {GRID}; color: {MUTED}; font-size: .85rem;
         text-align: center;}}
.footer a {{color: {MUTED};}}
div[data-testid="stMetricValue"] {{font-size: 1.5rem;}}
@media (max-width: 640px) {{
  .block-container {{padding-left: .9rem; padding-right: .9rem; padding-top: 1.2rem;}}
  .card .big {{font-size: 1.2rem;}}
  div[data-testid="stMetricValue"] {{font-size: 1.25rem;}}
}}
</style>
"""


# ------------------------------------------------------------------ shared resources

@st.cache_resource
def _setup() -> threading.BoundedSemaphore:
    """Once per process: polite rate limit, bounded disk cache, at most MAX_CONCURRENT analyses at a time."""
    http.set_rate_limit(RPS)
    http.use_app_cache()          # its own folder: pruning never touches the research cache in data/cache
    http.prune_cache(CACHE_MB)
    return threading.BoundedSemaphore(MAX_CONCURRENT)


@st.cache_resource
def _clone_slot() -> threading.BoundedSemaphore:
    """Clones are the heavy job (every tape + BTC 1 s prices, ~200 MB, minutes): one at a time per process,
    separate from the trader analyses so a clone never blocks the main tab."""
    return threading.BoundedSemaphore(MAX_CLONES)


CACHE_TTL, CACHE_ENTRIES = 900, 16


@st.cache_resource
def _results() -> tuple[dict, threading.Lock]:
    """Finished analyses shared by all users, keyed by (query, days, 5-minute bucket). A plain dict, not
    st.cache_data, because the analysis reports progress to a widget and must not be replayed."""
    return {}, threading.Lock()


def _analyse(query: str, days: int, progress) -> analyzer.Analysis:
    store, lock = _results()
    key = (query.strip().lower(), days, int(time.time() // 300))
    now = time.time()
    with lock:
        for k in [k for k, (t, _) in store.items() if now - t > CACHE_TTL]:
            store.pop(k, None)
        if key in store:
            return store[key][1]
    res = analyzer.analyse(query, days=days, progress=progress)
    with lock:
        store[key] = (time.time(), res)
        while len(store) > CACHE_ENTRIES:
            store.pop(min(store, key=lambda k: store[k][0]))
    return res


def _chart(c):
    return (c.configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID,
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_title(color=INK, fontSize=15, anchor="start", fontWeight=600, subtitleColor=MUTED)
            .configure_legend(labelColor=INK, titleColor=MUTED, orient="top", labelFontSize=12))


def _money(v, sign: bool = True) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    s = f"{abs(v):,.0f}" if abs(v) >= 100 else f"{abs(v):,.2f}"
    return ("−" if v < 0 else "+" if sign and v > 0 else "") + "$" + s


def _ordinal(p: float) -> str:
    if np.isnan(p):
        return "n/a"
    n = int(round(p))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


# ------------------------------------------------------------------ charts (analyse tab)

def chart_cum_pnl(a: analyzer.Analysis):
    w = a.win.dropna(subset=["pnl"]).sort_index()
    df = pd.DataFrame({"time": pd.to_datetime(w.index + WINDOW, unit="s", utc=True), "pnl": w["pnl"].cumsum().values,
                       "window": w["pnl"].values})
    line = alt.Chart(df).mark_line(color=ACCENT, strokeWidth=2).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelAngle=0, tickCount=4)),
        y=alt.Y("pnl:Q", title="Cumulative PnL ($)"),
        tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M", title="Window end (UTC)"),
                 alt.Tooltip("window:Q", format="+,.2f", title="Window PnL ($)"),
                 alt.Tooltip("pnl:Q", format="+,.2f", title="Cumulative ($)")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
    return _chart((zero + line).properties(height=270, title=alt.Title(
        "Cumulative PnL", subtitle="Each step is one 5-minute window, fees included")))


def chart_sources(p: dict):
    rows = [("Hedged pairs", p["pnl_hedged"], 0), ("Directional", p["pnl_directional"], 1),
            ("Typical bets", p["pnl_typical_bets"], 0),
            (f"Large bets (> {_money(p['bet_threshold_usdc'], False)})", p["pnl_large_bets"], 1),
            ("Mostly-maker windows", p["pnl_maker_windows"], 0), ("Mostly-taker windows", p["pnl_taker_windows"], 1)]
    df = pd.DataFrame(rows, columns=["part", "pnl", "slot"])
    df["split"] = ["Hedged vs directional"] * 2 + ["Typical vs large bets"] * 2 + ["Maker vs taker"] * 2
    df["label"] = df["pnl"].map(_money)
    order = list(df["part"])
    y = alt.Y("part:N", sort=order, title=None, axis=alt.Axis(labelLimit=220))
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("pnl:Q", title="PnL ($)"), y=y,
        color=alt.Color("slot:N", scale=alt.Scale(domain=[0, 1], range=[ACCENT, SECOND]), legend=None),
        tooltip=[alt.Tooltip("split:N", title="Split"), alt.Tooltip("part:N", title="Part"),
                 alt.Tooltip("pnl:Q", format="+,.2f", title="PnL ($)")])
    text_pos = alt.Chart(df[df.pnl >= 0]).mark_text(align="left", baseline="middle", dx=4, color=INK,
                                                    fontSize=11).encode(x=alt.X("pnl:Q"), y=y, text="label:N")
    text_neg = alt.Chart(df[df.pnl < 0].assign(zero=0.0)).mark_text(  # right of zero: never over the row labels
        align="left", baseline="middle", dx=4, color=INK, fontSize=11).encode(x=alt.X("zero:Q"), y=y, text="label:N")
    text = text_pos + text_neg
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    return _chart((bars + zero + text).properties(height=270, title=alt.Title(
        "Where the profit comes from", subtitle="Each pair (same order) adds up to the total PnL")))


def chart_timing(a: analyzer.Analysis):
    w = a.win[a.win["n_fills"] > 0]
    df = pd.DataFrame({"secs": (WINDOW - w["first_rel_t"]).clip(-60, 359).values})
    zones = pd.DataFrame([{"x0": analyzer.A_MAX_SECS_LEFT, "x1": -60, "zone": "Type A zone"},
                          {"x0": 360, "x1": analyzer.B_MIN_SECS_LEFT, "zone": "Type B zone"}])
    x_scale = alt.Scale(domain=[360, -60])
    band = alt.Chart(zones).mark_rect(opacity=0.12).encode(
        x=alt.X("x0:Q", scale=x_scale), x2="x1:Q",
        color=alt.Color("zone:N", scale=alt.Scale(domain=["Type A zone", "Type B zone"], range=[SECOND, THIRD]),
                        title=None))
    hist = alt.Chart(df).mark_bar(color=ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("secs:Q", bin=alt.Bin(extent=[-60, 360], step=15), scale=x_scale,
                title="Seconds left at the first fill (negative = after the close)"),
        y=alt.Y("count():Q", title="Windows"),
        tooltip=[alt.Tooltip("secs:Q", bin=alt.Bin(extent=[-60, 360], step=15), title="Seconds left"),
                 alt.Tooltip("count():Q", title="Windows")])
    return _chart((band + hist).properties(height=270, title=alt.Title(
        "When it enters a window", subtitle="Read left to right: window open → close")))


def chart_prices(a: analyzer.Analysis):
    b = a.trades[a.trades.side == "BUY"]
    df = pd.DataFrame({"price": b["price"].clip(0, 0.9999).values, "usdc": b["usdc"].values})
    hist = alt.Chart(df).mark_bar(color=ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("price:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Price paid per share"),
        y=alt.Y("sum(usdc):Q", title="Dollars bought"),
        tooltip=[alt.Tooltip("price:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Price"),
                 alt.Tooltip("sum(usdc):Q", format="$,.0f", title="Bought")])
    band = alt.Chart(pd.DataFrame({"x0": [analyzer.NEAR_CERTAIN], "x1": [1.0]})).mark_rect(
        color=SECOND, opacity=0.14).encode(x="x0:Q", x2="x1:Q")
    return _chart((band + hist).properties(height=270, title=alt.Title(
        "What it pays", subtitle="Dollars bought by price · shaded: near-certain (≥ 0.95)")))


def chart_percentiles(pct: dict, p: dict):
    vals = {"pnl_per_window": _money(p["pnl_per_window"]),
            "roi": f"{p['roi'] * 100:+.2f}%" if not np.isnan(p["roi"]) else "n/a",
            "windows_per_day": f"{p['windows_per_day']:.0f}/day"}
    df = pd.DataFrame([{"metric": analyzer.PCT_METRICS[k], "pct": pct[k], "value": vals[k],
                        "label": f"{_ordinal(pct[k])} percentile · {vals[k]}"} for k in analyzer.PCT_METRICS])
    df["full"] = 100
    y = alt.Y("metric:N", title=None, sort=list(analyzer.PCT_METRICS.values()), axis=alt.Axis(labelLimit=200))
    x = alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]), title="Percentile among the 3,530 study wallets")
    track = alt.Chart(df).mark_bar(color="#F3F4F6", height=14, cornerRadius=7).encode(
        x=alt.X("full:Q", scale=alt.Scale(domain=[0, 100])), y=y)
    fill = alt.Chart(df).mark_bar(color=ACCENT, height=14, cornerRadius=7).encode(
        x=x, y=y, tooltip=[alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("value:N", title="This wallet"),
                           alt.Tooltip("pct:Q", format=".0f", title="Percentile")])
    text = alt.Chart(df).mark_text(align="right", baseline="bottom", dy=-9, color=INK, fontSize=12).encode(
        x=alt.value("width"), y=y, text="label:N")
    mid = alt.Chart(pd.DataFrame({"x": [50]})).mark_rule(color=MUTED, strokeDash=[3, 3]).encode(x="x:Q")
    return _chart((track + fill + mid + text).properties(height=200))


# ------------------------------------------------------------------ tabs

def tab_analyse() -> None:
    sem = _setup()
    with st.form(K_FORM_ANALYSE, border=False):
        c1, c2, c3 = st.columns([5, 2.2, 1.3], vertical_alignment="bottom")
        query = c1.text_input("Trader", key="analyse_query",
                              placeholder="Polymarket username, profile URL or 0x address")
        days = c2.segmented_control("History", [3, 7], default=3, key="analyse_days",
                                    format_func=lambda d: f"{d} days" + (" (slower)" if d == 7 else ""))
        go = c3.form_submit_button("Analyse", type="primary", width="stretch", key="analyse_go")
    st.caption("Bitcoin Up or Down 5-minute markets only. Public data; nothing about you is stored.")

    if go and query.strip():
        bar = st.progress(0.0, "Waiting for a free slot…")
        if not sem.acquire(timeout=120):
            bar.empty()
            st.warning("The app is busy right now. Please try again in a minute.")
            return
        try:
            res = _analyse(query.strip(), int(days or 3), lambda f, m: bar.progress(min(max(f, 0.0), 1.0), m))
            st.session_state[K_RESULT_ANALYSIS] = res
        except ValueError as e:
            st.session_state.pop(K_RESULT_ANALYSIS, None)
            st.error(str(e))
        except (RuntimeError, OSError) as e:  # network / API trouble (http.get_json raises RuntimeError)
            st.session_state.pop(K_RESULT_ANALYSIS, None)
            st.error(f"Polymarket's API did not answer as expected ({type(e).__name__}). Please try again shortly.")
        except Exception as e:
            st.session_state.pop(K_RESULT_ANALYSIS, None)
            st.error(f"Unexpected error ({type(e).__name__}). Please report it on GitHub.")
            print(f"analyse failed: {type(e).__name__}: {e}", file=sys.stderr)
        finally:
            sem.release()
            bar.empty()

    a = st.session_state.get(K_RESULT_ANALYSIS)
    if a is None:
        _empty_state()
        return
    render_analysis(a)


def _empty_state() -> None:
    st.write("")
    c = st.columns(3)
    cards = [("Strategy type", "Which of the study's strategy types the trader matches, explained in plain English."),
             ("PnL you can trust", "Profit with a 95% confidence interval and a clear verdict: profitable beyond "
                                   "luck, not distinguishable from luck, or losing."),
             ("How it compares", "Percentiles against the 3,530 most active wallets of our 3-week study.")]
    for col, (k, t) in zip(c, cards):
        col.markdown(f'<div class="card"><div class="big" style="font-size:1.1rem">{k}</div><p>{t}</p></div>',
                     unsafe_allow_html=True)


def render_analysis(a: analyzer.Analysis) -> None:
    p, kind, v = a.profile, a.kind, a.verdict
    who = a.name or f"{a.user[:6]}…{a.user[-4:]}"
    st.markdown(f"### {who}")
    st.caption(f"{a.period} · {p['fills']:,} fills in {p['windows']:,} windows · "
               f"analysed in {a.timings.get('total', 0):.0f} s")

    bg, fg, icon = VERDICT_STYLE[v["key"]]
    notes = "".join(f"<p style='font-size:.85rem;color:{MUTED}'>{n}</p>" for n in v.get("notes", []))
    c1, c2 = st.columns([1, 1.25])
    c1.markdown(f"""<div class="card" style="background:{bg};border-color:{bg}">
<div class="kicker">Verdict</div>
<div class="big" style="color:{fg}">{icon} {v['label']}</div>
<p><b>{_money(p['pnl'])}</b> total PnL · 95% CI [{_money(p['pnl_lo'])}, {_money(p['pnl_hi'])}]</p>
<p style="font-size:.88rem">{v['text']}</p>{notes}</div>""", unsafe_allow_html=True)
    ev = "<br>".join(f"{k}: <b>{val}</b>" for k, val in kind["evidence"].items())
    c2.markdown(f"""<div class="card"><div class="kicker">Strategy type · heuristic from the study</div>
<div class="big">{kind['label']}</div><p>{kind['text']}</p><div class="ev">{ev}</div></div>""",
                unsafe_allow_html=True)

    st.write("")
    m = st.columns(4)
    m[0].metric("Volume", _money(p["volume"], False))
    m[1].metric("ROI on volume", f"{p['roi'] * 100:+.2f}%" if not np.isnan(p["roi"]) else "n/a")
    m[2].metric("Profitable windows", f"{p['win_rate_windows']:.0%}" if not np.isnan(p["win_rate_windows"]) else "n/a")
    m[3].metric("Taker share", f"{p['taker_share']:.0%}")

    st.markdown("#### How it compares")
    st.altair_chart(chart_percentiles(a.percentiles, p), width="stretch")
    st.caption("Against the 3,530 wallets that traded at least 100 windows in one week of our study (19–26 Nov 2026). "
               "PnL and ROI are per window and per dollar, so 3 and 7 days compare fairly.")

    st.markdown("#### Charts")
    g1, g2 = st.columns(2)
    g1.altair_chart(chart_cum_pnl(a), width="stretch")
    g2.altair_chart(chart_sources(p), width="stretch")
    g3, g4 = st.columns(2)
    g3.altair_chart(chart_timing(a), width="stretch")
    g4.altair_chart(chart_prices(a), width="stretch")

    with st.expander("How these numbers are computed"):
        st.markdown(f"""
- **PnL** per 5-minute window = trade cash flows (taker fees included) + splits/merges + settlement of the shares
  held. Rebates are not included. The **95% interval** comes from resampling windows (bootstrap).
- **Strategy type** uses *heuristic rules derived from the study's 13 consistently profitable wallets*, checked in this
  order: fewer than {analyzer.min_windows(a.days)} windows → Occasional; ≥ {analyzer.A_MIN_NEAR_CERTAIN_SHARE:.0%} of buy
  dollars at ≥ {analyzer.NEAR_CERTAIN} and median first fill ≤ {analyzer.A_MAX_SECS_LEFT} s before close → Type A (resting bids
  if most of those dollars were maker fills, otherwise taking); median first fill ≥ {analyzer.B_MIN_SECS_LEFT} s before
  close and both sides bought in ≥ {analyzer.B_MIN_BOTH_SIDES:.0%} of windows → Type B; otherwise Taker (≥ 50% taker
  volume) or Other maker.
- **Profit sources**: hedged = the matched Up+Down part of each window's position; large bets = windows with buys
  above the trader's 95th percentile; maker vs taker splits windows by which role carried most of the volume.
""")
        st.download_button("Download per-window PnL (CSV)", a.win.to_csv(), file_name="windows.csv", mime="text/csv")


def tab_insights() -> None:
    ins = load_insights()
    f, u = ins["funnel"], ins.get("universe", {})
    uni = "universe (>= min windows seen in week 1)"
    s1, s2 = "significant in week 1 (BH)", "significant in weeks 1 and 2 (BH)"
    w3 = ins["week3_significant"]
    st.markdown("### Who is consistently profitable?")
    st.markdown("We followed every active wallet on the Bitcoin 5-minute markets for three weeks (19 Nov – 10 Dec 2026): "
                "select in week 1, confirm in week 2, then watch an unseen week 3. *Significant* means the 95% interval "
                "of PnL is above zero after correcting for testing thousands of wallets at once (Benjamini-Hochberg).")
    steps = [("Traded in week 1", u.get("wallets_any")), ("≥ 100 windows", f["maker"][uni] + f["taker"][uni]),
             ("Profitable wk 1", f["maker"][s1] + f["taker"][s1]),
             ("Wk 1 and 2", f["maker"][s2] + f["taker"][s2]), ("Also wk 3", w3["maker"] + w3["taker"])]
    cols = st.columns(len(steps))
    for c, (k, n) in zip(cols, steps):
        c.metric(k, f"{n:,}" if n is not None else "n/a")
    df = pd.DataFrame({"Makers": [f["maker"][uni], f["maker"][s1], f["maker"][s2], w3["maker"]],
                       "Takers": [f["taker"][uni], f["taker"][s1], f["taker"][s2], w3["taker"]]},
                      index=["≥ 100 windows in week 1", "Significant in week 1", "Significant in weeks 1 and 2",
                             "Significant in week 3"])
    st.dataframe(df.map(lambda n: f"{n:,}"), width="content",
                 column_config={"_index": st.column_config.TextColumn("", width="medium")})
    vol = ins.get("volume", {})
    if vol:
        st.caption(f"The 100-window filter keeps {f['maker'][uni] + f['taker'][uni]:,} of {u.get('wallets_any', 0):,} "
                   f"wallets but {vol['tested_taker_share']:.0%} of taker volume. Consistent profit is rare, and mostly "
                   "a maker game.")

    st.markdown("### The two strategy types")
    sv = pd.DataFrame(ins["survivors"])
    c1, c2 = st.columns(2)
    c1.markdown(f"""<div class="card"><span class="badge">Type A · {int((sv.type == 'Type A').sum())} wallets</span>
<div class="big">Last-seconds near-certainty buyer</div>
<p>Buys the side already priced at 0.99+ in the last ~30 seconds, almost always with resting bids. Thin margin
(0.1–1% of volume), but <b>5 of 6 stayed significantly profitable in the unseen week</b>.</p></div>""",
                unsafe_allow_html=True)
    c2.markdown(f"""<div class="card"><span class="badge b">Type B · {int((sv.type == 'Type B').sum())} wallets</span>
<div class="big">Two-sided early trader</div>
<p>Buys both Up and Down from the opening minutes, like a market maker, at average prices of 0.54–0.78.
<b>None of the 7 was significantly profitable in the unseen week</b>, and two were significantly negative.</p></div>""",
                unsafe_allow_html=True)
    pts = alt.Chart(sv).mark_circle(size=150, opacity=0.9, stroke="#fff", strokeWidth=2).encode(
        x=alt.X("entry_secs_left:Q", title="Median seconds left at the first fill",
                scale=alt.Scale(domain=[320, -10])),
        y=alt.Y("buy_vwap:Q", title="Average price paid", scale=alt.Scale(domain=[0.5, 1.02])),
        color=alt.Color("type:N", scale=alt.Scale(domain=["Type A", "Type B"], range=[SECOND, THIRD]), title=None),
        tooltip=[alt.Tooltip("id:N", title="Wallet"), alt.Tooltip("type:N", title="Type"),
                 alt.Tooltip("role_w1:N", title="Role"),
                 alt.Tooltip("entry_secs_left:Q", format=".0f", title="Seconds left"),
                 alt.Tooltip("buy_vwap:Q", format=".3f", title="Avg price"),
                 alt.Tooltip("pnl:Q", format="+,.0f", title="Week-3 PnL ($)"),
                 alt.Tooltip("significant_w3:N", title="Significant in week 3")])
    st.altair_chart(_chart(pts.properties(height=340, width="container", title=alt.Title(
        "The 13 consistently profitable wallets", subtitle="Anonymised · profiles measured on the unseen week 3 · "
        "hover for details"))), width="stretch")

    st.markdown("### Is Type A an edge, or luck?")
    br = ins["baserate"]
    rows = [r for r in br["rows"] if r["who"] in ("maker", "taker")]
    t = pd.DataFrame([{
        "Price": f"≥ {r['threshold']}", "Who": "Resting bid (maker)" if r["who"] == "maker" else "Taker (pays the ask)",
        "Markets": f"{r['markets']:,}", "Lost": f"{r['losses']:,}",
        "Loss rate [95% CI]": f"{r['loss_rate']:.2%} [{r['loss_rate_lo']:.2%}, {r['loss_rate_hi']:.2%}]",
        "Return per $ [95% CI]": f"{r['return_per_usd'] * 100:+.2f}% [{r['return_lo'] * 100:+.2f}%, "
                                 f"{r['return_hi'] * 100:+.2f}%]",
    } for r in rows])
    st.dataframe(t, hide_index=True, width="stretch")
    mk = next(r for r in rows if r["who"] == "maker" and r["threshold"] == 0.99)
    tk = next(r for r in rows if r["who"] == "taker" and r["threshold"] == 0.99)
    st.markdown(f"Across **{br['markets']:,} markets** ({br['period']}) we took the first trade at 0.99 or more in the "
                f"last {br['last_seconds']} s. A **resting bid** filled at 0.99 lost only **{mk['loss_rate']:.2%}** of "
                f"the time, a return of **{mk['return_per_usd'] * 100:+.2f}% per $**. A **taker** paying 0.99 lost "
                f"{tk['loss_rate']:.2%} of the time: **no edge on average**. Being filled passively is the edge.")

    o = ins.get("official")
    if o:
        st.markdown("### Cross-check with Polymarket's own numbers")
        st.markdown(f"Our PnL is rebuilt from public fills. Polymarket's official PnL series agrees in sign in "
                    f"**{o['sign_agree']} of {o['wallet_weeks']}** wallet-weeks and has all 13 wallets in profit in both "
                    "selection weeks. The 2 disagreements are accounts that also trade other markets.")
    st.caption(f"Full method, code and limitations: [github.com/matteobertoli194/pmclone]({REPO}).")


def tab_advanced() -> None:
    st.markdown("### Cloning tools")
    st.info("These train a model that imitates a trader and replay it on unseen windows. They download every market's "
            "trade tape and Bitcoin's 1-second prices, so they take **several minutes**. In our study, clones copied "
            "*when* bots trade, but priced at what real takers paid, no clone of a profitable bot made money.")
    _setup()
    slot = _clone_slot()
    with st.form(K_FORM_CLONE, border=False):
        c1, c2, c3 = st.columns([4, 1.4, 1.4], vertical_alignment="bottom")
        wallet = c1.text_input("Trader to clone", key="clone_wallet",
                               placeholder="username, profile URL or 0x address")
        days = c2.selectbox("Days", [1, 2, 3], index=2, key="clone_days")
        mode = c3.selectbox("Clone type", ["auto", "taker", "maker"], key="clone_mode")
        go = st.form_submit_button("Train and test a clone", type="primary", key="clone_go")
    if go and wallet.strip():
        from pmclone.pipeline import analyze

        if not slot.acquire(blocking=False):
            queued = st.info("⏳ **Queued.** Another clone is training right now; only one runs at a time. "
                             "Yours starts automatically when it finishes. Keep this page open.")
            got = slot.acquire(timeout=CLONE_QUEUE_TIMEOUT)
            queued.empty()
            if not got:
                st.warning("Still queued after 20 minutes: the app is very busy. Please try again later.")
                return
        try:
            with st.status("Fetching data and training the clone…", expanded=True) as s:
                res = analyze(wallet.strip(), days=days, mode=mode, workers=4, log=s.write)
                s.update(label="Done", state="complete", expanded=False)
            st.session_state[K_RESULT_CLONE] = res
        except ValueError as e:
            st.error(str(e))
        except (RuntimeError, OSError) as e:
            st.error(f"Polymarket's API did not answer as expected ({type(e).__name__}). Please try again shortly.")
        except Exception as e:
            st.error(f"Unexpected error ({type(e).__name__}). Please report it on GitHub.")
            print(f"clone failed: {type(e).__name__}: {e}", file=sys.stderr)
        finally:
            slot.release()
    res = st.session_state.get(K_RESULT_CLONE)
    if res is None:
        return
    from pmclone import report

    st.markdown(f"#### {res.name or 'Wallet'} · {res.mode} clone")
    st.caption(res.period)
    if res.eval:
        for line in res.eval["verdict"] + res.notes:
            st.markdown(f"- {line}")
        st.pyplot(report.fig_test(res), width="stretch")
        names, rows = report.comparison_rows(res)
        table = {report.pname(res, n): [] for n in names}
        for lab, cells in rows:
            for n, (val, lo, hi, fmt) in zip(names, cells):
                table[report.pname(res, n)].append(
                    "n/a" if pd.isna(val) else f"{fmt.format(val)}  [{fmt.format(lo)} · {fmt.format(hi)}]")
        st.dataframe(pd.DataFrame(table, index=[r[0] for r in rows]), width="stretch")
        if res.mode == "taker":
            with st.expander("Readable rules extracted from the clone"):
                st.code(res.policy.rules_when, language=None)
                st.code(res.policy.rules_side or "single action", language=None)
    else:
        st.info(" ".join(res.notes) or "Not enough data to train a clone.")
    st.download_button("Download the full HTML report", report.render(res), file_name="pmclone_report.html",
                       mime="text/html")


def footer() -> None:
    st.markdown(f"""<div class="footer"><b>Not financial advice.</b> Unofficial, not affiliated with Polymarket.
Public on-chain data only · <a href="{REPO}">Source code on GitHub</a></div>""", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Polymarket Bot Analyzer", page_icon="📊", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("# Polymarket Bot Analyzer")
    st.markdown('<div class="hero-sub">What does a trader on Bitcoin 5-minute markets actually do, and is it more than '
                'luck? Built on a 3-week study of 19,184 wallets.</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Analyse a trader", "Market insights", "Advanced"])
    with t1:
        tab_analyse()
    with t2:
        tab_insights()
    with t3:
        tab_advanced()
    footer()


if __name__ == "__main__":
    main()
