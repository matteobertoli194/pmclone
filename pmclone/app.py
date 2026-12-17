"""pmclone web app:  `pmclone ui`  (or `streamlit run pmclone/app.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pmclone import report  # noqa: E402
from pmclone.pipeline import analyze  # noqa: E402
from pmclone.scan import scan  # noqa: E402

st.set_page_config(page_title="pmclone · Polymarket strategy cloner", page_icon="📈", layout="wide")


def run_with_status(label, fn, **kw):
    with st.status(label, expanded=True) as s:
        lines = []

        def log(msg):
            lines.append(msg)
            s.write(msg)

        try:
            out = fn(log=log, **kw)
            s.update(label="Done", state="complete", expanded=False)
            return out
        except ValueError as e:
            s.update(label=str(e), state="error")
            return None


st.title("pmclone")
st.caption("Reverse-engineer and backtest the strategy of any Polymarket trader on **Bitcoin Up or Down – 5 minute** "
           "markets, from public on-chain data.")

tab_an, tab_scan, tab_how = st.tabs(["Analyse a trader", "Find top traders", "How it works"])

# ----------------------------------------------------------------- analyse
with tab_an:
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    wallet = c1.text_input("Username, profile URL or 0x address", value=st.session_state.get("wallet", ""),
                           placeholder="a Polymarket username or 0x… address")
    days = c2.number_input("Days of history", 1, 30, 3)
    mode = c3.selectbox("Clone type", ["auto", "taker", "maker"])
    queue = c4.selectbox("Maker queue", ["back", "touch"], help="back: filled only when the market trades through "
                         "the bid (conservative); touch: also at the bid")
    go = st.button("Analyse", type="primary", disabled=not wallet)

    if go:
        res = run_with_status("Fetching trades, markets, BTC prices and training the clone…", analyze,
                              wallet=wallet, days=days, mode=mode, queue=queue)
        st.session_state["res"] = res
    res = st.session_state.get("res")

    if res is not None:
        s = res.summary
        st.subheader(f"{res.name or 'Wallet'} · {res.mode} mode")
        st.caption(f"`{res.user}` · {res.period}")
        k = st.columns(6)
        k[0].metric("PnL (USDC)", f"{s['pnl']:+,.2f}")
        k[1].metric("Volume", f"{s['volume_usdc']:,.0f}$")
        k[2].metric("Windows traded", f"{s['windows_traded']}", f"{s['participation']:.0%} of all")
        k[3].metric("Profitable windows", f"{s['win_rate_windows']:.0%}")
        k[4].metric("Taker share", f"{s['taker_frac']:.0%}")
        k[5].metric("Avg buy price", f"{s['avg_buy_price']:.2f}")

        st.markdown("### Cloned strategy")
        if res.eval:
            for line in res.eval["verdict"] + res.notes:
                st.markdown(f"- {line}")
            st.pyplot(report.fig_test(res), width="stretch")
            names, rows = report.comparison_rows(res)
            table = {report.pname(res, n): [] for n in names}
            for lab, cells in rows:
                for n, (v, lo, hi, fmt) in zip(names, cells):
                    table[report.pname(res, n)].append(
                        "n/a" if pd.isna(v) else f"{fmt.format(v)}  [{fmt.format(lo)} · {fmt.format(hi)}]")
            st.dataframe(pd.DataFrame(table, index=[r[0] for r in rows]), width="stretch")
            r = res.eval["real"]
            st.caption(f"Real wallet on the same windows: PnL {r['pnl'][0]:+.2f} [{r['pnl'][1]:+.2f} · {r['pnl'][2]:+.2f}], "
                       f"{r['windows_traded']:.0f} windows traded. {report.baseline_text(res)}")
            fs = report.fig_sizes(res)
            if fs is not None:
                st.pyplot(fs, width="stretch")
            if res.mode == "taker":
                with st.expander("Readable rules extracted from the clone"):
                    st.code(res.policy.rules_when, language=None)
                    st.code(res.policy.rules_side or "single action", language=None)
        else:
            st.info(" ".join(res.notes) or "Not enough data to train a clone.")

        st.markdown("### Behaviour")
        for fig in report.behaviour_figures(res):
            st.pyplot(fig, width="stretch")
        with st.expander("Summary statistics"):
            st.table(pd.DataFrame({"value": [report.fmt_summary(k_, v) for k_, v in s.items()]},
                                  index=[report.SUMMARY_LABELS.get(k_, k_) for k_ in s]))
        d1, d2 = st.columns(2)
        d1.download_button("Download HTML report", report.render(res), file_name=f"pmclone_{res.name or res.user}.html",
                           mime="text/html")
        d2.download_button("Download fills (CSV)", res.trades.to_csv(index=False),
                           file_name=f"pmclone_{res.name or res.user}_fills.csv", mime="text/csv")

# ----------------------------------------------------------------- scan
with tab_scan:
    st.markdown("Samples BTC 5m windows, collects who trades them, reconstructs each candidate's PnL and ranks by "
                "**consistency** (t-statistic of per-window PnL), not just total profit.")
    c1, c2, c3 = st.columns(3)
    s_days = c1.number_input("Days", 1, 14, 3, key="s_days")
    s_cands = c2.number_input("Candidates to analyse", 10, 150, 40, step=10)
    s_min = c3.number_input("Min windows traded", 5, 500, 30)
    if st.button("Scan", type="primary"):
        st.session_state["scan"] = run_with_status("Scanning…", scan, days=s_days, candidates=int(s_cands),
                                                   min_windows=int(s_min))
    df = st.session_state.get("scan")
    if df is not None and len(df):
        show = df.copy()
        show["pnl 95% CI"] = show.apply(lambda r: f"{r.pnl_lo:+.0f} · {r.pnl_hi:+.0f}", axis=1)
        st.dataframe(show[["name", "wallet", "style", "edge", "t_stat", "pnl", "pnl 95% CI", "roi", "windows",
                           "win_rate", "green_days", "avg_buy_price"]].round(3), width="stretch")
        pick = st.selectbox("Analyse one of them", [""] + [f"{r.name or '?'} · {r.wallet}" for r in df.itertuples()])
        if pick:
            st.session_state["wallet"] = pick.split(" · ")[-1]
            st.success("Wallet copied to the 'Analyse a trader' tab.")

# ----------------------------------------------------------------- how
with tab_how:
    st.markdown("""
**1 · Reconstruction.** Every fill of the wallet (Polymarket Data API), tagged maker or taker, plus market outcomes.
PnL per window = trade cash flows + settlement of the net shares, including taker fees (`C × 0.05 × p × (1−p)`).

**2 · Context.** For every second, with no look-ahead: time to close, BTC vs the opening TWAP, 10/30/60s returns,
volatility, the Polymarket price, recent volume and `fair_up`, the probability that Up wins under a random walk that
accounts for the 60s Chainlink TWAP used for resolution.

**3 · Clone.**
- *Taker mode*: every 5s a gradient-boosting policy chooses wait / buy / sell Up or Down, including its own position
  as state. A shallow decision tree gives human-readable rules.
- *Maker mode*: for makers the fill time is set by the counterparty, so the clone learns **where** the wallet quotes
  and replays those resting bids against the real trade tape.

**4 · Honest evaluation.** Train on the first 70% of windows, test on the most recent 30%. The clone is compared with
a naive baseline and with the readable rules, and every number has a 95% bootstrap interval. The verdict says
explicitly when a difference, or the wallet's own profit, is indistinguishable from luck.
""")
