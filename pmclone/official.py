"""Cross-checks of the study against numbers we did not compute ourselves.

1. Polymarket's own PnL series (GET /v2/user-pnl) for each survivor, cut into the study weeks.
   It is a different measure from ours, so differences are expected:
   - it covers every market the account traded, not only BTC 5-minute markets;
   - it may aggregate several wallets owned by the same account;
   - it includes maker/taker rebates and other wallet income (we report rebates separately);
   - its source points are daily at 00:00 UTC, while our weeks start at 20:55 UTC, so the
     official weeks are the 7 days starting at the first midnight after each of our boundaries.
2. The size of the week-1 universe before the 100-window filter, and the share of week-1
   volume that the wallets we tested account for.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .http import cache_get, get_json
from .profitable import week_bounds

USER_PNL = "https://data-api.polymarket.com/v2/user-pnl"
DAY = 86400
FIELDS = ["position_pnl", "economic_pnl", "realized_market_pnl", "maker_rebate", "taker_rebate", "fees", "volume_usdc"]


def day_after(ts: int) -> int:
    """First 00:00 UTC at or after ts."""
    return int(math.ceil(ts / DAY) * DAY)


def user_pnl_points(wallet: str) -> pd.DataFrame:
    d = get_json(USER_PNL, {"user": wallet, "interval": "max", "fidelity": "1d"})["data"]
    df = pd.DataFrame(d["points"])
    return df.set_index("timestamp").sort_index()


def weekly_deltas(points: pd.DataFrame, bounds: list[int]) -> list[dict]:
    """Change of each cumulative field between consecutive day-aligned boundaries.
    NaN when a boundary has no point or the field is null there (null = not covered, never zero)."""
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = {"official_start": a, "official_end": b}
        for f in FIELDS:
            if f in points and a in points.index and b in points.index:
                va, vb = points.at[a, f], points.at[b, f]
                r[f] = float(vb) - float(va) if va is not None and vb is not None and not (pd.isna(va) or pd.isna(vb)) else np.nan
            else:
                r[f] = np.nan
        out.append(r)
    return out


def compare(key: pd.DataFrame, wallets: pd.DataFrame, prof: pd.DataFrame, end: int) -> pd.DataFrame:
    """One row per survivor x week: our BTC-5m PnL next to the official account-wide figures.
    `key` maps survivor_id -> wallet and never leaves the private folder; the output has ids only."""
    weeks = week_bounds(end)
    bounds = [day_after(s) for s, _ in weeks] + [day_after(weeks[-1][1] + 300)]
    ours = wallets.set_index("survivor_id")
    p3 = prof.set_index("id")
    rows = []
    for sid, wallet in key.dropna(subset=["survivor_id"]).set_index("survivor_id")["wallet"].sort_index().items():
        pts = user_pnl_points(wallet)
        for wk, d in enumerate(weekly_deltas(pts, bounds), 1):
            our = ours.at[sid, f"pnl_w{wk}"] if wk < 3 else p3.at[sid, "pnl"]
            vol = ours.at[sid, f"volume_w{wk}"] if wk == 1 and "volume_w1" in ours else (p3.at[sid, "volume"] if wk == 3 else np.nan)
            rows.append({"id": sid, "week": wk, "our_pnl_btc5m": float(our), "our_volume_btc5m": float(vol), **d})
    df = pd.DataFrame(rows)
    df["official_rebates"] = df["maker_rebate"] + df["taker_rebate"]
    df["official_minus_ours"] = df["position_pnl"] - df["our_pnl_btc5m"]
    return df


def universe_size(markets: dict, min_windows: int) -> dict:
    """Distinct week-1 wallets (any number of windows), from the cached participant lists."""
    seen: Counter = Counter()
    missing = 0
    for m in markets.values():
        rows = cache_get(f"participants:{m.condition_id}")
        if rows is None:
            missing += 1
            continue
        seen.update({r[0] for r in rows})
    n = np.array(list(seen.values()))
    return {"markets": len(markets), "markets_missing_from_cache": missing,
            "wallets_any": int(len(n)), f"wallets_ge_{min_windows}": int((n >= min_windows).sum()),
            "wallets_1_window": int((n == 1).sum()), "wallets_lt_10": int((n < 10).sum())}


def volume_share(markets: dict, tested: pd.DataFrame) -> dict:
    """Share of week-1 traded USDC that the tested wallets account for, from the cached tapes.

    The tape has one row per fill on the taker side, so it gives total taker volume exactly.
    - taker share: the tested wallets' taker volume / total taker volume (exact).
    - all-sides share: the tested wallets' volume on both sides / (2 x taker volume). Approximate,
      because when a buy of Up is matched with a buy of Down the two sides pay p and 1 - p."""
    taker_total, missing = 0.0, 0
    for m in markets.values():
        rows = cache_get(f"tape:{m.condition_id}")
        if rows is None:
            missing += 1
            continue
        taker_total += sum(r[3] * r[4] for r in rows)
    vol = tested["volume_w1"].fillna(0)
    taker_vol = float((vol * tested["taker_share_w1"].fillna(0)).sum())
    return {"tapes_missing": missing, "taker_volume_usdc": taker_total,
            "tested_volume_usdc": float(vol.sum()), "tested_taker_volume_usdc": taker_vol,
            "tested_taker_share": taker_vol / taker_total if taker_total else np.nan,
            "tested_all_sides_share": float(vol.sum()) / (2 * taker_total) if taker_total else np.nan}


def run(report: Path, end: int, min_windows: int = 100, workers: int = 4, log=print) -> dict:
    """Write official_pnl.csv and universe.json into a study report folder.
    The private wallet key is read from data/study/<report name>_key.csv and never copied."""
    from .polymarket import WINDOW, fetch_markets
    from .http import ROOT

    key = pd.read_csv(ROOT / "data" / "study" / f"{report.name}_key.csv")
    wallets = pd.read_csv(report / "wallets.csv")
    (s1, e1), _, _ = week_bounds(end)
    m1 = fetch_markets(list(range(s1, e1 + 1, WINDOW)), workers)
    info = {"universe": universe_size(m1, min_windows), "volume": volume_share(m1, wallets)}
    (report / "universe.json").write_text(pd.Series(info).to_json(indent=1))
    log(f"week 1: {info['universe']['wallets_any']:,} wallets, {info['universe'][f'wallets_ge_{min_windows}']:,} "
        f"with >= {min_windows} windows; they hold {info['volume']['tested_taker_share']:.0%} of taker volume")
    df = compare(key, wallets, pd.read_csv(report / "survivors_profile.csv"), end)
    df.to_csv(report / "official_pnl.csv", index=False)
    log(f"official PnL: {len(df)} survivor-weeks written to {report / 'official_pnl.csv'}")
    return info
