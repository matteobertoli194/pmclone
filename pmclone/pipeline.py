"""End-to-end analysis of one wallet, shared by the CLI and the web app."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from . import analysis, clone, maker
from .btc import BtcSeries
from .polymarket import WINDOW, fetch_markets, fetch_tapes, fetch_user_conversions, fetch_user_trades
from .profiles import resolve_wallet


@dataclass
class Result:
    user: str
    name: str | None
    period: str
    start: int
    end: int
    summary: dict
    trades: pd.DataFrame
    win: pd.DataFrame
    mode: str = "taker"            # taker | maker
    fill: str = "taker"
    step: int = 5
    queue: str = "back"
    eval: dict | None = None
    policy: object | None = None
    sims: dict = field(default_factory=dict)
    sim_logs: dict = field(default_factory=dict)
    test_actions: pd.DataFrame | None = None
    notes: list = field(default_factory=list)


def period_bounds(days: float, end: int | None = None) -> tuple[int, int]:
    end = end or int(time.time())
    end = (end // WINDOW) * WINDOW - WINDOW          # last fully closed window start
    start = ((end - int(days * 86400)) // WINDOW) * WINDOW
    return start, end


def fmt_period(start: int, end: int) -> str:
    return (f"{datetime.fromtimestamp(start, timezone.utc):%Y-%m-%d %H:%M} → "
            f"{datetime.fromtimestamp(end + WINDOW, timezone.utc):%Y-%m-%d %H:%M} UTC")


@dataclass
class Context:
    """Market data for one period, shared by every wallet analysed over it."""
    start: int
    end: int
    markets: dict
    btc: BtcSeries
    tapes: dict

    @classmethod
    def load(cls, start: int, end: int, workers: int = 8, log: Callable[[str], None] = print) -> "Context":
        windows = list(range(start, end + 1, WINDOW))
        markets = fetch_markets(windows, workers)
        log(f"{len(markets)}/{len(windows)} markets found")
        btc = BtcSeries(start - 3600, end + WINDOW + 60, workers)
        log("BTC 1s prices loaded")
        tapes = fetch_tapes(markets, workers,
                            progress=lambda i, n: log(f"market tapes {i}/{n}") if i % 250 == 0 or i == n else None)
        return cls(start, end, markets, btc, tapes)


def analyze(wallet: str, days: float = 3, end: int | None = None, step: int = 5, mode: str = "auto",
            fill: str = "auto", slippage: float = 0.01, queue: str = "back", test_frac: float = 0.3,
            boot: int = 1000, workers: int = 8, pair_cap: float = 0.97, passive_windows: float = 0.5,
            passive_volume: float = 0.25, maker_ref: str = "model", ref_quantile: float = 0.75,
            log: Callable[[str], None] = print, ctx: Context | None = None,
            trades: pd.DataFrame | None = None, name: str | None = None, cut_ts: int | None = None,
            exec_price: str = "tape") -> Result:
    """Full analysis of one wallet. `ctx` (shared market data) and `trades` (the wallet's
    raw fills) can be passed in to avoid re-loading them, e.g. in batch mode.
    `cut_ts`: explicit train/test boundary (test = windows starting at or after it); overrides `test_frac`."""
    if ctx is not None:
        start, end = ctx.start, ctx.end
        user = wallet.lower()
    else:
        user, name = resolve_wallet(wallet)
        start, end = period_bounds(days, end)
    period = fmt_period(start, end)
    log(f"wallet {name or ''} {user} · {period}")

    if trades is None:
        trades = fetch_user_trades(user, start - 3600, end + WINDOW)
    if trades.empty or not ((trades.window_ts >= start) & (trades.window_ts <= end)).any():
        raise ValueError("No BTC 5-minute trades in this period. Try more --days, or check the wallet trades these markets.")
    trades = trades[(trades.window_ts >= start) & (trades.window_ts <= end)].reset_index(drop=True)
    log(f"{len(trades)} fills in {trades.window_ts.nunique()} windows")

    if ctx is None:
        ctx = Context.load(start, end, workers, log)
    markets, btc, tapes = ctx.markets, ctx.btc, ctx.tapes

    trades = analysis.add_fees(trades, markets)
    trades = analysis.enrich_trades(trades, tapes, btc)
    conv = fetch_user_conversions(user, start - 3600, end + WINDOW)
    if len(conv):
        log(f"{len(conv)} splits/merges included in PnL")
    win = analysis.window_pnl(trades, markets, conv)
    summ = analysis.summary(trades, win, len(markets))
    summ["proxy_accuracy"] = analysis.proxy_accuracy(markets, btc)

    n_maker_buys = int(((~trades.taker) & (trades.side == "BUY")).sum())
    if mode == "auto":
        mode = "maker" if summ["taker_frac"] < 0.5 and n_maker_buys >= 30 else "taker"
    fill = fill if fill != "auto" else ("taker" if summ["taker_frac"] >= 0.5 else "maker")
    res = Result(user, name, period, start, end, summ, trades, win, mode=mode, fill=fill, step=step, queue=queue)

    ds = clone.build_dataset(trades, markets, tapes, btc, step=step)
    wins = sorted(ds["window_ts"].unique())
    cut = cut_ts if cut_ts is not None else wins[int(len(wins) * (1 - test_frac))]
    train, test = ds[ds.window_ts < cut], ds[ds.window_ts >= cut]
    log(f"training on {train.window_ts.nunique()} windows, testing on {test.window_ts.nunique()} unseen ones ({mode} mode)")

    if mode == "maker":
        tr_tr, tr_te = trades[trades.window_ts < cut], trades[trades.window_ts >= cut]
        try:
            mt = maker.train(tr_tr, win[win.index < cut], train, tapes, step=step, pair_cap=pair_cap,
                             ref=maker_ref, ref_quantile=ref_quantile)
        except ValueError as e:
            res.notes.append(str(e))
            return res
        st = mt.label_stats
        log(f"quoting labels [{st['reference']}]: {st['labelled']} slots ({st['quoting']} quoting, "
            f"{st['not_quoting']} not quoting)")
        res.notes += mt.notes
        # test labels use the price model trained on training windows only
        q_tr = maker.quote_rows(tr_tr).dropna(subset=["up_px"])
        test_labels = maker.labelled_slots(test, tr_te, tapes, step, mt.policies["clone"].active, q_tr,
                                           model=mt.price_model, ref_offset=mt.ref_offset)
        frames = {}
        for pname, pol in mt.policies.items():
            res.sims[pname] = maker.simulate(pol, test, tapes, step=step, queue=queue)
            frames[pname] = maker.window_frame(pol, tr_te, res.sims[pname], win, test_labels)
        res.policy = mt
        res.eval = maker.compare(frames, n_boot=boot, passive_windows=passive_windows,
                                 passive_volume=passive_volume, label_stats=st)
        if (trades.side == "SELL").mean() > 0.2:
            res.notes.append("The wallet also sells often; maker mode only models its bids.")
    else:
        if (train.label != clone.NONE).sum() < 30 or not len(test):
            res.notes.append("Too few actions to train a clone: try more days.")
            return res
        tr = clone.train(train, step=step)
        res.notes += tr.notes
        frames = {}
        for pname, pol in tr.policies.items():
            res.sims[pname], res.sim_logs[pname] = clone.simulate(pol, test, fill=fill, slippage=slippage,
                                                                  exec_price=exec_price)
            frames[pname] = clone.window_frame(pol, test, res.sims[pname], win, res.sim_logs[pname])
        res.policy = tr
        res.eval = clone.compare(frames, n_boot=boot, passive_windows=passive_windows, passive_volume=passive_volume)
        res.test_actions = test.loc[test.label != clone.NONE, ["window_ts", "t", "label", "label_usdc"]]
    log("done")
    return res


def write_outputs(res: Result, out_dir: Path) -> Path:
    from . import report

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{(res.name or res.user[:10])}_{datetime.fromtimestamp(res.end, timezone.utc):%Y%m%d_%H%M}"
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    html_path = out_dir / f"{stem}.html"
    html_path.write_text(report.render(res))
    res.trades.to_csv(out_dir / f"{stem}_fills.csv", index=False)
    res.win.to_csv(out_dir / f"{stem}_windows.csv")
    (out_dir / f"{stem}_summary.json").write_text(
        json.dumps({"wallet": res.user, "name": res.name, "mode": res.mode, "summary": res.summary,
                    "evaluation": res.eval}, indent=2, default=float))
    return html_path
