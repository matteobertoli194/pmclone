"""LinkedIn chart: a "fan" of cumulative return over the study's three weeks.

    pmclone fan reports/study_<stamp>        ->  docs/hero_fan.png

y = cumulative PnL in units of the wallet's own daily swings (PnL standard deviation), one line per wallet: a random sample of the
study wallets in light grey, percentile bands, and the five three-week survivors on top.
Fills are downloaded once per wallet (Data API) and the daily totals kept in a private, resumable
checkpoint under data/study (it holds addresses, so it never leaves the machine).

Font: Inter (rsms/inter, SIL Open Font License), not shipped with the repo. Put the static TTFs
Inter-Light.ttf, Inter-Regular.ttf and Inter-SemiBold.ttf from the official release zip
(https://github.com/rsms/inter/releases, folder extras/ttf) in data/fonts/, or install Inter system-wide.
Without it the chart falls back to Helvetica / Arial.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import analysis
from .polymarket import WINDOW, fetch_markets, fetch_user_conversions, fetch_user_trades
from .profitable import week_bounds

DAY = 86400
N_DAYS = 21
ROOT = Path(__file__).resolve().parent.parent


def daily(u: str, s1: int, e3: int, markets: dict) -> list[dict]:
    """Per-day PnL and volume of wallet u over the 21 days (days with no trade are omitted)."""
    tr = fetch_user_trades(u, s1 - 3600, e3 + WINDOW)
    if tr.empty:
        return []
    tr = tr[(tr.window_ts >= s1) & (tr.window_ts <= e3) & tr.window_ts.isin(markets.keys())]
    if tr.empty:
        return []
    conv = fetch_user_conversions(u, s1 - 3600, e3 + WINDOW)
    w = analysis.window_pnl(analysis.add_fees(tr, markets), markets, conv).dropna(subset=["pnl"])
    w = w.assign(day=((w.index.to_numpy() - s1) // DAY).astype(int))
    g = w.groupby("day")
    return [{"day": int(d), "pnl": float(p), "volume": float(v)}
            for d, p, v in zip(g.size().index, g["pnl"].sum(), g["volume_usdc"].sum())]


def collect(report: Path, n: int = 500, seed: int = 0, workers: int = 6, end: int = 1796936100,
            log: Callable[[str], None] = print) -> pd.DataFrame:
    """Daily rows (id, day, pnl, volume) for n random study wallets plus the three-week survivors."""
    key = pd.read_csv(ROOT / "data" / "study" / f"{report.name}_key.csv")
    prof = pd.read_csv(report / "survivors_profile.csv")
    winners = set(prof.loc[prof["significant_w3"].astype(bool), "id"])
    rest = key[key["survivor_id"].isna()].sample(n, random_state=seed)
    pick = pd.concat([key[key["survivor_id"].isin(winners)], rest])

    (s1, _), _, (_, e3) = week_bounds(end)
    ckpt = ROOT / "data" / "study" / f"{report.name}_fan.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    todo = [r for r in pick.itertuples() if r.id not in done]
    log(f"fan: {len(pick)} wallets, {len(done)} in the checkpoint, {len(todo)} to download")
    if todo:
        markets = fetch_markets(list(range(s1, e3 + 1, WINDOW)), workers)
        t0 = time.time()

        def one(r):
            try:
                return {"id": r.id, "survivor_id": r.survivor_id if isinstance(r.survivor_id, str) else None,
                        "days": daily(r.wallet, s1, e3, markets)}
            except Exception as ex:
                return {"id": r.id, "error": f"{type(ex).__name__}: {ex}"}

        with ThreadPoolExecutor(workers) as ex, ckpt.open("a") as fh:
            for i, r in enumerate(ex.map(one, todo), 1):
                if "error" in r:
                    log(f"fan: {r['id']} failed: {r['error']}")
                    continue
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                done[r["id"]] = r
                if i % 25 == 0 or i == len(todo):
                    el = time.time() - t0
                    log(f"fan: {i}/{len(todo)} · {el / 60:.1f} min · ~{el / i * (len(todo) - i) / 60:.0f} min left")
    rows = [{"id": r["id"], "survivor_id": r.get("survivor_id"), **d}
            for i in pick["id"] if i in done for r in [done[i]] for d in r["days"]]
    return pd.DataFrame(rows)


def curves(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Cumulative PnL at the end of each day 0..21, in units of the wallet's own daily PnL standard deviation
    (days without trades count as 0). Luck is a random walk (spread grows like sqrt(days)); a real edge climbs
    in a straight line. Returns (one row per sample wallet, {survivor_id: curve}); wallets that never moved: dropped."""
    pnl = rows.pivot_table(index="id", columns="day", values="pnl", aggfunc="sum")
    pnl = pnl.reindex(columns=range(N_DAYS)).fillna(0.0)
    sd = pnl.std(axis=1, ddof=1)
    z = pnl.cumsum(axis=1).div(sd.where(sd > 0), axis=0).dropna()
    z = z.set_axis(range(1, N_DAYS + 1), axis=1)
    z.insert(0, 0, 0.0)
    sid = rows.drop_duplicates("id").set_index("id")["survivor_id"]
    is_win = [isinstance(sid.get(i), str) for i in z.index]
    winners = {sid[i]: z.loc[i] for i, w in zip(z.index, is_win) if w}
    return z[[not w for w in is_win]], winners


# ------------------------------------------------------------------ chart

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINE = "#a9a9a9"
BAND_OUT, BAND_IN = "#dfe3e9", "#c5ccd6"
WINNERS = ["#0D9488", "#1b64be", "#D97706", "#6366F1", "#BE185D"]

FONT_DIR = ROOT / "data" / "fonts"


def _use_inter() -> str:
    """Register Inter from data/fonts (if present) and return the family to use."""
    from matplotlib import font_manager as fm

    for f in sorted(FONT_DIR.glob("Inter-*.ttf")):
        fm.fontManager.addfont(str(f))
    return "Inter" if any(f.name == "Inter" for f in fm.fontManager.ttflist) else "Helvetica Neue"


FOOTER = ("Data: Polymarket public Data API · Bitcoin 5-minute markets, 19 Nov – 10 Dec 2026 · "
          "anonymised\ngithub.com/matteobertoli194/pmclone")


def chart(sample: pd.DataFrame, winners: dict, path: Path, start: int, footer: str = FOOTER,
          title: str = "3,530 bots. 5 winners.", height: float = 10.0) -> Path:
    """Draw the fan. 8 in wide at 150 dpi (1200 px); height 10 in -> 1200x1500, 8 in -> the 1200x1200 square.
    Margins are fixed in inches, so a shorter figure only shortens the plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    family = _use_inter()
    plt.rcParams.update({"font.family": "sans-serif", "font.weight": "regular",
                         "font.sans-serif": [family, "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    LIGHT, TITLE = "light", "semibold"            # axis labels + footer: Light; title: SemiBold
    H = height
    fig = plt.figure(figsize=(8, H), dpi=150, facecolor="white")
    top = 1 - (1.05 if title else 0.45) / H       # title="" drops it and the plot takes the space
    bottom = 1.2 / H
    ax = fig.add_axes([0.115, bottom, 0.835, top - bottom])
    x = np.arange(N_DAYS + 1)

    q = sample.quantile([0.05, 0.25, 0.75, 0.95]).to_numpy(float)
    ax.fill_between(x, q[0], q[3], color=BAND_OUT, lw=0, zorder=1)
    ax.fill_between(x, q[1], q[2], color=BAND_IN, lw=0, zorder=2)
    for _, r in sample.iterrows():                # the cloud sits on top of the bands, under the winners
        ax.plot(x, r.to_numpy(float), color=LINE, lw=0.5, alpha=0.22, zorder=3, solid_capstyle="round")
    ax.axhline(0, color=AXIS, lw=1, zorder=3)
    ax.axvline(14, color=AXIS, lw=0.9, ls=(0, (3, 3)), zorder=3)   # 3 Dec: start of the unseen week 3
    ax.text(14.25, 0.985, "unseen week →", transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=10, color=INK2)
    for colr, (sid, c) in zip(WINNERS, sorted(winners.items())):
        ax.plot(x, c.to_numpy(float), color="white", lw=4.6, zorder=4, solid_capstyle="round")
        ax.plot(x, c.to_numpy(float), color=colr, lw=2.6, zorder=5, solid_capstyle="round")

    lo, hi = np.nanpercentile(sample.to_numpy(float), [0.5, 99.5])
    w_hi = max(float(np.nanmax(c.to_numpy(float))) for c in winners.values()) if winners else hi
    ax.set_ylim(lo * 1.15, max(hi, w_hi) * 1.08)
    ax.set_xlim(0, N_DAYS)
    ticks = [0, 7, 14, 21]
    ax.set_xticks(ticks)
    ax.set_xticklabels([datetime.fromtimestamp(start + t * DAY, timezone.utc).strftime("%-d %b") for t in ticks])
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    ax.yaxis.set_major_locator(mt.MultipleLocator(10))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=12, length=0, pad=8)
    ax.set_xlabel("Day", fontsize=12.5, color=INK2, labelpad=10, fontweight=LIGHT)
    ax.set_ylabel("Cumulative profit (risk-adjusted)", fontsize=12.5, color=INK2, labelpad=10, fontweight=LIGHT)

    if title:
        fig.text(0.06, 1 - 0.55 / H, title, fontsize=27, color=INK, va="top", fontweight=TITLE)
    fig.text(0.06, 0.22 / H, footer, fontsize=9.5, color=INK2, va="bottom", linespacing=1.4, fontweight=LIGHT)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def run(report: Path, out: Path, n: int = 500, workers: int = 6, end: int = 1796936100,
        log: Callable[[str], None] = print) -> Path:
    """Write `out` (1200x1500) and the square version next to it (<stem>_square.png, 1200x1200)."""
    sample, winners = curves(collect(report, n=n, workers=workers, end=end, log=log))
    (s1, _), _, _ = week_bounds(end)
    square = chart(sample, winners, out.with_name(f"{out.stem}_square{out.suffix}"), s1, height=8.0)
    log(f"square chart written: {square}")
    return chart(sample, winners, out, s1)
