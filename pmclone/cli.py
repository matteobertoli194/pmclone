"""Command line interface.

    pmclone analyze <username|address> [--days 3]
    pmclone scan [--days 3] [--top 20]
    pmclone ui
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .http import ROOT


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def _print_eval(ev):
    names = list(ev["policies"])
    print(f"\nTest on {ev['n_windows']} unseen windows (value [95% interval]):")
    print(f"{'':22}" + "".join(f"{k:>26}" for k in names))
    for m in next(iter(ev["policies"].values())):
        if m in ("volume",):
            continue
        cells = "".join(f"{v[0]:>10.2f} [{v[1]:>6.2f},{v[2]:>6.2f}]" for v in (ev["policies"][k][m] for k in names))
        print(f"{m:22}{cells}")
    r = ev["real"]
    print(f"{'real wallet':22} pnl {r['pnl'][0]:+.2f} [{r['pnl'][1]:+.2f},{r['pnl'][2]:+.2f}]"
          f" · windows traded {r['windows_traded']:.0f}")
    print("\nVerdict:")
    for line in ev["verdict"]:
        print(" -", line)


def cmd_analyze(a):
    from .pipeline import analyze, write_outputs

    try:
        res = analyze(a.wallet, days=a.days, end=a.end, step=a.step, mode=a.mode, fill=a.fill,
                      slippage=a.slippage, exec_price=a.exec_price, queue=a.queue, test_frac=a.test_frac, boot=a.boot,
                      workers=a.workers, pair_cap=a.pair_cap, passive_windows=a.passive_windows,
                      passive_volume=a.passive_volume, maker_ref=a.maker_ref, ref_quantile=a.ref_quantile, log=log)
    except ValueError as e:
        log(str(e))
        return 1
    path = write_outputs(res, a.out)
    print(json.dumps(res.summary, indent=2, default=float))
    if res.eval:
        _print_eval(res.eval)
    for n in res.notes:
        print("note:", n)
    log(f"report: {path}")
    if a.open:
        subprocess.run(["open", str(path)], check=False)
    return 0


def cmd_scan(a):
    import pandas as pd

    from .scan import scan

    df = scan(days=a.days, sample_every=a.sample_every, candidates=a.candidates, min_windows=a.min_windows,
              end=a.end, workers=a.workers, log=log)
    if df.empty:
        log("no wallets found")
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"scan_{datetime.now():%Y%m%d_%H%M}.csv"
    df.to_csv(path)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        show = df.head(a.top).copy()
        show["wallet"] = show["wallet"].str[:10] + "…"
        print(show.drop(columns=["pnl_lo", "pnl_hi"]).round(3).to_string())
    log(f"full table: {path}")
    return 0


def cmd_batch(a):
    from .batch import run

    out = run(days=a.days, top=a.top, min_actions=a.min_actions, end=a.end, boot=a.boot, workers=a.workers,
              out=a.out, log=log)
    d = json.loads((out / "summary.json").read_text())["distribution"]
    print(json.dumps({k: v for k, v in d.items() if k not in ("best", "worst")}, indent=2))
    if a.open:
        subprocess.run(["open", str(out / "report.html")], check=False)
    return 0


def cmd_profitable(a):
    from .profitable import run

    out = run(end=a.end, pool=a.pool, min_actions=a.min_actions, boot=a.boot, workers=a.workers, out=a.out, log=log)
    print(json.dumps(json.loads((out / "summary.json").read_text())["funnel"], indent=2))
    if a.open:
        subprocess.run(["open", str(out / "report.html")], check=False)
    return 0


def cmd_study(a):
    from .study import run

    out = run(end=a.end, min_windows=a.min_windows, boot=a.boot, workers=a.workers, out=a.out, log=log, limit=a.limit)
    print(json.dumps(json.loads((out / "summary.json").read_text())["funnel"], indent=2))
    if a.open:
        subprocess.run(["open", str(out / "report.html")], check=False)
    return 0


def cmd_baserate(a):
    from .baserate import run

    out = run(start=a.start, end=a.end, last_s=a.last_seconds, workers=a.workers, out=a.out, log=log)
    print((out / "first_crossing.csv").read_text())
    return 0


def cmd_crosscheck(a):
    from .official import run

    run(a.report, a.end, a.min_windows, a.workers, log=log)
    return 0


def cmd_bundle(a):
    from .insights import build

    info = build(a.study, a.baserate)
    log(f"bundle written: {len(info['survivors'])} survivors, base rate over {info['baserate']['markets']:,} markets")
    return 0


def cmd_fan(a):
    from .fan import run

    log(f"chart written: {run(a.report, a.out, n=a.n, workers=a.workers, log=log)}")
    return 0


def cmd_ui(a):
    app = Path(__file__).with_name("app.py")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "false"])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # backwards compatible: `pmclone 0x...` == `pmclone analyze 0x...`
    if argv and argv[0] not in {"analyze", "scan", "batch", "profitable", "study", "baserate", "crosscheck", "bundle", "fan", "ui", "-h", "--help"}:
        argv = ["analyze"] + argv

    ap = argparse.ArgumentParser(prog="pmclone", description="Analyse and clone Polymarket BTC 5-minute traders.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="analyse and clone one wallet")
    an.add_argument("wallet", help="username, profile URL or 0x address")
    an.add_argument("--days", type=float, default=3, help="days of history (default 3)")
    an.add_argument("--end", type=int, default=None, help="period end, epoch seconds (default: now)")
    an.add_argument("--step", type=int, default=5, help="seconds between clone decisions (default 5)")
    an.add_argument("--mode", choices=["auto", "taker", "maker"], default="auto",
                    help="clone type (auto: maker if most fills are maker)")
    an.add_argument("--fill", choices=["auto", "taker", "maker"], default="auto", help="taker-mode execution")
    an.add_argument("--exec", dest="exec_price", choices=["tape", "last"], default="tape",
                    help="taker fill price: tape = what real takers paid in the same 5 s slot (default), "
                         "last = last trade + slippage (optimistic)")
    an.add_argument("--slippage", type=float, default=0.01, help="taker slippage with --exec last (default 0.01)")
    an.add_argument("--queue", choices=["back", "touch"], default="back",
                    help="maker fills: back = only trades through the bid, touch = at the bid too")
    an.add_argument("--pair-cap", type=float, default=0.97,
                    help="maker pair constraint: holding one side at avg cost c, bid the other at most cap - c")
    an.add_argument("--maker-ref", choices=["model", "offset"], default="model",
                    help="reference bid for quoting labels: price model, or market minus the wallet's offset quantile")
    an.add_argument("--ref-quantile", type=float, default=0.75,
                    help="with --maker-ref offset: quantile of the wallet's offset below market (default 0.75)")
    an.add_argument("--passive-windows", type=float, default=0.5,
                    help="verdict flags the clone as too passive below this share of the wallet's windows")
    an.add_argument("--passive-volume", type=float, default=0.25,
                    help="verdict flags the clone as undersized below this share of the wallet's volume")
    an.add_argument("--test-frac", type=float, default=0.3)
    an.add_argument("--boot", type=int, default=1000, help="bootstrap samples for confidence intervals")
    an.add_argument("--open", action="store_true", help="open the report when done")
    an.add_argument("--out", type=Path, default=ROOT / "reports")
    an.add_argument("--workers", type=int, default=8)
    an.set_defaults(fn=cmd_analyze)

    sc = sub.add_parser("scan", help="find and rank BTC 5m wallets")
    sc.add_argument("--days", type=float, default=3)
    sc.add_argument("--end", type=int, default=None)
    sc.add_argument("--sample-every", type=int, default=6, help="sample one window every N (default 6 = every 30 min)")
    sc.add_argument("--candidates", type=int, default=40, help="most active wallets to analyse")
    sc.add_argument("--min-windows", type=int, default=30)
    sc.add_argument("--top", type=int, default=20)
    sc.add_argument("--out", type=Path, default=ROOT / "reports")
    sc.add_argument("--workers", type=int, default=8)
    sc.set_defaults(fn=cmd_scan)

    bt = sub.add_parser("batch", help="clone the top N taker wallets and compare fidelity across them")
    bt.add_argument("--days", type=float, default=7)
    bt.add_argument("--top", type=int, default=30)
    bt.add_argument("--min-actions", type=int, default=100)
    bt.add_argument("--end", type=int, default=None)
    bt.add_argument("--boot", type=int, default=1000)
    bt.add_argument("--out", type=Path, default=None)
    bt.add_argument("--open", action="store_true")
    bt.add_argument("--workers", type=int, default=8)
    bt.set_defaults(fn=cmd_batch)

    pf = sub.add_parser("profitable", help="select significantly profitable takers in week 1, confirm in week 2, "
                                           "clone on week 2 and test on week 3")
    pf.add_argument("--end", type=int, required=True, help="end of week 3 (unix time); weeks 1-3 are the 21 days before")
    pf.add_argument("--pool", type=int, default=240, help="most active taker wallets screened in week 1")
    pf.add_argument("--min-actions", type=int, default=100)
    pf.add_argument("--boot", type=int, default=1000)
    pf.add_argument("--out", type=Path, default=None)
    pf.add_argument("--open", action="store_true")
    pf.add_argument("--workers", type=int, default=8)
    pf.set_defaults(fn=cmd_profitable)

    st = sub.add_parser("study", help="what do consistently profitable bots do? (select wk 1, confirm wk 2, profile wk 3)")
    st.add_argument("--end", type=int, required=True, help="end of week 3 (unix time)")
    st.add_argument("--min-windows", type=int, default=100)
    st.add_argument("--boot", type=int, default=1000)
    st.add_argument("--limit", type=int, default=None, help="smoke test: only the N most active wallets")
    st.add_argument("--out", type=Path, default=None)
    st.add_argument("--open", action="store_true")
    st.add_argument("--workers", type=int, default=8)
    st.set_defaults(fn=cmd_study)

    br = sub.add_parser("baserate", help="how often does a side trading at >= 0.99 in the last seconds lose?")
    br.add_argument("--start", type=int, required=True)
    br.add_argument("--end", type=int, required=True)
    br.add_argument("--last-seconds", type=int, default=30)
    br.add_argument("--out", type=Path, default=None)
    br.add_argument("--workers", type=int, default=8)
    br.set_defaults(fn=cmd_baserate)

    cc = sub.add_parser("crosscheck", help="compare a study's survivor PnL with Polymarket's /v2/user-pnl; "
                                           "size of the week-1 universe and its volume share")
    cc.add_argument("report", type=Path, help="study report folder, e.g. reports/study_20261210_2055")
    cc.add_argument("--end", type=int, required=True, help="end of week 3, as passed to `study`")
    cc.add_argument("--min-windows", type=int, default=100)
    cc.add_argument("--workers", type=int, default=4)
    cc.set_defaults(fn=cmd_crosscheck)

    bd = sub.add_parser("bundle", help="rebuild the anonymised study summary shipped with the web app")
    bd.add_argument("study", type=Path, help="study report folder")
    bd.add_argument("baserate", type=Path, help="base-rate report folder")
    bd.set_defaults(fn=cmd_bundle)

    fn = sub.add_parser("fan", help="cumulative return of sampled study wallets vs the survivors (LinkedIn chart)")
    fn.add_argument("report", type=Path, help="reports/study_<stamp> folder")
    fn.add_argument("--n", type=int, default=500, help="random study wallets to draw (default 500)")
    fn.add_argument("--workers", type=int, default=6)
    fn.add_argument("--out", type=Path, default=ROOT / "docs" / "hero_fan.png")
    fn.set_defaults(fn=cmd_fan)

    ui = sub.add_parser("ui", help="launch the web app")
    ui.set_defaults(fn=cmd_ui)

    a = ap.parse_args(argv)
    return a.fn(a)
