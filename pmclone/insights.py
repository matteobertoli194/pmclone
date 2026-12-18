"""The small, anonymised study summary bundled with the web app (pmclone/assets/).

`pmclone bundle` rebuilds it from a study report and a base-rate report. It keeps no wallet ids or
addresses: the reference wallets are only rounded per-window statistics, in random order.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = Path(__file__).with_name("assets")
REFERENCE = ASSETS / "study_wallets.csv.gz"
INSIGHTS = ASSETS / "insights.json"
STUDY_DAYS = 7

SURVIVOR_COLS = ["id", "type", "role_w1", "pnl", "pnl_lo", "pnl_hi", "significant_w3", "roi_on_volume",
                 "taker_share", "both_sides_frac", "buy_vwap", "buy_fav_share", "entry_secs_left",
                 "fills_per_window", "median_fill_usdc", "windows"]


def _sig(x: pd.Series, digits: int = 3) -> pd.Series:
    """Round to `digits` significant figures (keeps the distribution, drops exact identifying values)."""
    x = x.astype(float)
    mag = np.floor(np.log10(np.abs(x.where(x != 0, 1.0))))
    f = 10.0 ** (digits - 1 - mag)
    return np.round(x * f) / f


def reference_table(wallets: pd.DataFrame) -> pd.DataFrame:
    """Per-wallet week-1 rates of the study universe, comparable across period lengths."""
    w = wallets.copy()
    out = pd.DataFrame({
        "role": w["role_w1"].fillna(""),
        "pnl_per_window": w["pnl_w1"] / w["windows_w1"].where(w["windows_w1"] > 0),
        "roi": w["pnl_w1"] / w["volume_w1"].where(w["volume_w1"] > 0),
        "windows_per_day": w["windows_seen_w1"] / STUDY_DAYS,
        "survivor": w["survivor_id"].notna(),
    })
    for c in ("pnl_per_window", "roi", "windows_per_day"):
        out[c] = _sig(out[c])
    return out.sample(frac=1.0, random_state=0).reset_index(drop=True)


def build(study: Path, baserate: Path, out: Path = ASSETS) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    wallets = pd.read_csv(study / "wallets.csv")
    ref = reference_table(wallets)
    ref.to_csv(out / REFERENCE.name, index=False, compression={"method": "gzip", "mtime": 0})

    summ = json.loads((study / "summary.json").read_text())
    prof = pd.read_csv(study / "survivors_profile.csv")
    if "type" not in prof:
        prof = prof.merge(pd.read_csv(study / "rebates.csv")[["id", "type"]], on="id", how="left")
    prof = prof[[c for c in SURVIVOR_COLS if c in prof]]
    uni = json.loads((study / "universe.json").read_text()) if (study / "universe.json").exists() else {}
    official = pd.read_csv(study / "official_pnl.csv") if (study / "official_pnl.csv").exists() else None

    fc = pd.read_csv(baserate / "first_crossing.csv")
    br_summary = json.loads((baserate / "summary.json").read_text())
    info = {
        "weeks": summ["weeks"],
        "min_windows": summ["min_windows"],
        "funnel": summ["funnel"],
        "week3_significant": {"maker": int(prof[(prof.role_w1 == "maker")].significant_w3.sum()),
                              "taker": int(prof[(prof.role_w1 == "taker")].significant_w3.sum())},
        "universe": uni.get("universe", {}),
        "volume": uni.get("volume", {}),
        "survivors": json.loads(prof.round(4).to_json(orient="records")),
        "baserate": {"period": br_summary["period"], "markets": br_summary["markets_with_a_qualifying_trade"],
                     "last_seconds": br_summary["last_seconds"],
                     "rows": json.loads(fc.round(6).to_json(orient="records"))},
    }
    if official is not None:
        o = official
        info["official"] = {
            "wallet_weeks": int(len(o)),
            "sign_agree": int((np.sign(o.our_pnl_btc5m) == np.sign(o.position_pnl)).sum()),
            "all_profitable_w1_w2": bool((o[o.week < 3].position_pnl > 0).all()),
        }
    (out / INSIGHTS.name).write_text(json.dumps(info, indent=1))
    return info


@lru_cache(maxsize=1)
def load_insights() -> dict:
    return json.loads(INSIGHTS.read_text())


@lru_cache(maxsize=1)
def load_reference() -> pd.DataFrame:
    return pd.read_csv(REFERENCE)


def base_rate(threshold: float = 0.99) -> dict:
    """{'maker': row, 'taker': row} of the bundled base-rate table at `threshold`."""
    rows = load_insights()["baserate"]["rows"]
    return {r["who"]: r for r in rows if abs(r["threshold"] - threshold) < 1e-9}
