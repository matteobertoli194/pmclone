"""End-to-end tests of the web app (streamlit.testing AppTest), offline.

The clone and the trader analysis are computed for real by the pipeline on synthetic markets (BTC random walk,
trade tapes, a bot that buys the favourite late in the window); only the network fetches are replaced.
Set PMCLONE_NETWORK_TESTS=1 to also run the Advanced tab against the live API.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pmclone import analysis, analyzer, pipeline
from pmclone.btc import BtcSeries
from pmclone.polymarket import WINDOW, Market

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
T0 = 1_797_000_000 - 1_797_000_000 % WINDOW
N_WIN = 120
WALLET = "0x" + "ab" * 20


@pytest.fixture(scope="module", autouse=True)
def _isolated_cache(tmp_path_factory):
    """The app must never touch the real caches while testing."""
    old = os.environ.get("PMCLONE_CACHE")
    os.environ["PMCLONE_CACHE"] = str(tmp_path_factory.mktemp("app_cache"))
    yield
    if old is None:
        os.environ.pop("PMCLONE_CACHE", None)
    else:
        os.environ["PMCLONE_CACHE"] = old


@pytest.fixture(scope="module")
def synthetic():
    """Markets, BTC, tapes and a taker bot's fills over N_WIN 5-minute windows."""
    rng = np.random.default_rng(7)
    base = T0 - 3600
    n = N_WIN * WINDOW + 2 * 3600
    btc = BtcSeries.from_array(base, 100_000 + np.cumsum(rng.normal(0, 3.0, n)))
    markets, tapes, fills = {}, {}, []
    for i in range(N_WIN):
        w = T0 + i * WINDOW
        o, c = btc.mean(w - 60, w), btc.mean(w + WINDOW - 60, w + WINDOW)
        winner = "Up" if c >= o else "Down"
        markets[w] = Market(f"btc-updown-5m-{w}", w, f"c{i}", f"u{i}", f"d{i}", winner, 0.05)
        ts = np.sort(rng.integers(w, w + WINDOW, 60))
        drift = (btc.px(ts) - o) / 30.0
        up_px = np.clip(0.5 + np.tanh(drift) * 0.45 + rng.normal(0, 0.02, len(ts)), 0.02, 0.98)
        tapes[w] = pd.DataFrame({"ts": ts, "outcome": np.where(rng.random(len(ts)) < 0.5, "Up", "Down"),
                                 "side": "BUY", "price": up_px, "size": rng.uniform(5, 50, len(ts))})
        tapes[w]["price"] = np.where(tapes[w]["outcome"] == "Up", up_px, 1 - up_px)
        # the bot: one taker buy of the side above 0.5 at ~240 s, in 3 windows out of 4
        if rng.random() < 0.75:
            tb = tapes[w][(tapes[w].ts >= w + 230) & (tapes[w].ts < w + 260)]
            if len(tb):
                r = tb.iloc[0]
                side = r.outcome if r.price >= 0.5 else ("Down" if r.outcome == "Up" else "Up")
                px = r.price if r.price >= 0.5 else 1 - r.price
                fills.append({"ts": int(r.ts), "window_ts": w, "slug": f"btc-updown-5m-{w}", "condition_id": f"c{i}",
                              "side": "BUY", "outcome": side, "price": float(px), "size": 20.0, "taker": True,
                              "tx": f"t{i}"})
    trades = pd.DataFrame(fills)
    trades["usdc"] = trades["size"] * trades["price"]
    ctx = pipeline.Context(T0, T0 + (N_WIN - 1) * WINDOW, markets, btc, tapes)
    return ctx, trades


@pytest.fixture(scope="module")
def clone_result(synthetic):
    ctx, trades = synthetic
    mp = pytest.MonkeyPatch()
    empty = pd.DataFrame(columns=["ts", "window_ts", "type", "size", "usdc"])
    mp.setattr(pipeline, "fetch_user_conversions", lambda *a, **k: empty)
    try:
        res = pipeline.analyze(WALLET, ctx=ctx, trades=trades, mode="auto", boot=100, log=lambda m: None)
    finally:
        mp.undo()
    res.name = "synthetic-bot"
    assert res.eval is not None, res.notes          # a real clone was trained and evaluated
    return res


@pytest.fixture(scope="module")
def trader_analysis(synthetic):
    ctx, trades = synthetic
    t = analysis.add_fees(trades, ctx.markets)
    w = analysis.window_pnl(t, ctx.markets)
    days = 3
    p = analyzer.quick_profile(t, w, days, n_boot=200)
    return analyzer.Analysis(user=WALLET, name="synthetic-bot", days=days, start=ctx.start, end=ctx.end,
                             period="synthetic", trades=t, win=w, profile=p, kind=analyzer.classify(p, days),
                             verdict=analyzer.verdict(p["pnl"], p["pnl_lo"], p["pnl_hi"], p["windows"],
                                                      analyzer.min_windows(days), p["losing_windows"]),
                             percentiles=analyzer.percentiles(p), timings={"total": 0.1})


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP, default_timeout=120)


def _ok(at):
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_all_tabs_render_on_first_load():
    at = _app().run()
    _ok(at)
    assert [t.label for t in at.tabs] == ["Analyse a trader", "Market insights", "Advanced"]
    labels = {m.label for m in at.metric}
    assert {"Traded in week 1", "≥ 100 windows", "Also wk 3"} <= labels          # insights tab
    assert any("Not financial advice" in m.value and "not affiliated" in m.value for m in at.markdown)


def test_advanced_tab_clone_end_to_end(monkeypatch, clone_result):
    """Regression: storing the result under the form's key raised StreamlitWidgetAlreadyInstantiatedError."""
    def fake_analyze(wallet, log=print, **kw):
        log("training (synthetic)")
        assert kw["days"] == 3 and kw["mode"] == "auto"
        return clone_result

    monkeypatch.setattr(pipeline, "analyze", fake_analyze)
    at = _app().run()
    at.text_input(key="clone_wallet").input("laicai01")
    at.button(key="clone_go").click().run()
    _ok(at)
    assert any("synthetic-bot" in m.value and "clone" in m.value for m in at.markdown)
    assert len(at.dataframe) >= 2                                             # comparison table rendered
    at.run()                                                                  # a rerun keeps the result
    _ok(at)
    assert any("synthetic-bot" in m.value for m in at.markdown)


def test_analyse_tab_end_to_end(monkeypatch, trader_analysis):
    monkeypatch.setattr(analyzer, "analyse", lambda q, days=3, progress=None, **k: trader_analysis)
    at = _app().run()
    at.text_input(key="analyse_query").input("synthetic-bot")
    at.button(key="analyse_go").click().run()
    _ok(at)
    html = " ".join(m.value for m in at.markdown)
    assert trader_analysis.verdict["label"] in html and trader_analysis.kind["label"] in html
    assert {"Volume", "ROI on volume", "Profitable windows", "Taker share"} <= {m.label for m in at.metric}


def test_analyse_tab_shows_input_errors(monkeypatch):
    def boom(q, days=3, progress=None, **k):
        raise ValueError("No Polymarket profile found for 'nobody'")

    monkeypatch.setattr(analyzer, "analyse", boom)
    at = _app().run()
    at.text_input(key="analyse_query").input("nobody")
    at.button(key="analyse_go").click().run()
    assert not at.exception
    assert [e.value for e in at.error] == ["No Polymarket profile found for 'nobody'"]


@pytest.mark.skipif(os.environ.get("PMCLONE_NETWORK_TESTS") != "1", reason="set PMCLONE_NETWORK_TESTS=1 (live API)")
def test_advanced_tab_live_laicai01():
    at = _app()
    at.default_timeout = 1200
    at.run()
    at.text_input(key="clone_wallet").input("laicai01")
    assert at.selectbox(key="clone_days").value == 3 and at.selectbox(key="clone_mode").value == "auto"
    at.button(key="clone_go").click().run()
    _ok(at)
    assert any("clone" in m.value for m in at.markdown if m.value.startswith("####"))


def test_advanced_tab_runs_one_clone_at_a_time(monkeypatch, clone_result):
    """While another clone holds the only slot, a new request is queued and never starts training."""
    import threading
    import pmclone.app as app

    calls = []
    monkeypatch.setattr(pipeline, "analyze", lambda wallet, log=print, **kw: calls.append(wallet) or clone_result)
    monkeypatch.setattr(app, "CLONE_QUEUE_TIMEOUT", 1.0)
    assert app.MAX_CLONES == 1
    slot = app._clone_slot()
    assert slot.acquire(blocking=False)             # someone else is cloning
    try:
        at = _app().run()
        at.text_input(key="clone_wallet").input("laicai01")
        at.button(key="clone_go").click().run()
        assert not at.exception
        assert calls == []                          # never started while the slot was taken
        assert any("Still queued" in w.value for w in at.warning)
    finally:
        slot.release()

    # once the slot is free, a queued request goes through as soon as it is released
    assert slot.acquire(blocking=False)
    threading.Timer(0.5, slot.release).start()
    monkeypatch.setattr(app, "CLONE_QUEUE_TIMEOUT", 30.0)
    at = _app().run()
    at.text_input(key="clone_wallet").input("laicai01")
    at.button(key="clone_go").click().run()
    _ok(at)
    assert calls == ["laicai01"]
    assert any("synthetic-bot" in m.value for m in at.markdown)
    assert slot.acquire(blocking=False)             # released after the clone finished
    slot.release()
