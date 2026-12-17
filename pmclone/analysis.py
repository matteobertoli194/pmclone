"""Level 1-2: reconstruct a wallet's BTC-5m activity, PnL and the context of each fill."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .btc import BtcSeries
from .features import window_features
from .polymarket import WINDOW, Market, taker_fee


def add_fees(trades: pd.DataFrame, markets: dict[int, Market]) -> pd.DataFrame:
    t = trades.copy()
    rate = t["window_ts"].map(lambda w: markets[w].fee_rate if w in markets else 0.05)
    t["fee"] = np.where(t["taker"], taker_fee(t["size"], t["price"], rate), 0.0)
    sign = np.where(t["side"] == "BUY", -1.0, 1.0)
    t["cash"] = sign * t["usdc"] - t["fee"]
    t["d_up"] = np.where(t["outcome"] == "Up", -sign * t["size"], 0.0)
    t["d_down"] = np.where(t["outcome"] == "Down", -sign * t["size"], 0.0)
    t["rel_t"] = t["ts"] - t["window_ts"]  # seconds since window open (negative = before)
    return t


def window_pnl(trades: pd.DataFrame, markets: dict[int, Market], conversions: pd.DataFrame | None = None) -> pd.DataFrame:
    """PnL per window: trade cash flows + splits/merges + settlement of the net shares held."""
    t = trades.assign(
        _cost_up=np.where((trades.side == "BUY") & (trades.outcome == "Up"), trades["usdc"], 0.0),
        _cost_dn=np.where((trades.side == "BUY") & (trades.outcome == "Down"), trades["usdc"], 0.0),
        _sh_up=np.where((trades.side == "BUY") & (trades.outcome == "Up"), trades["size"], 0.0),
        _sh_dn=np.where((trades.side == "BUY") & (trades.outcome == "Down"), trades["size"], 0.0))
    g = t.groupby("window_ts")
    w = pd.DataFrame({
        "n_fills": g.size(),
        "volume_usdc": g["usdc"].sum(),
        "cost_up": g["_cost_up"].sum(), "bought_up": g["_sh_up"].sum(),
        "cost_down": g["_cost_dn"].sum(), "bought_down": g["_sh_dn"].sum(),
        "cash": g["cash"].sum(),
        "fees": g["fee"].sum(),
        "shares_up": g["d_up"].sum(),
        "shares_down": g["d_down"].sum(),
        "buy_usdc": g.apply(lambda x: x.loc[x.side == "BUY", "usdc"].sum(), include_groups=False),
        "taker_frac": g["taker"].mean(),
        "first_rel_t": g["rel_t"].min(),
    })
    w["split_usdc"] = 0.0
    if conversions is not None and len(conversions):
        c = conversions[conversions.window_ts.isin(markets.keys())]
        sign = np.where(c["type"] == "SPLIT", 1.0, -1.0)  # split adds shares, merge removes them
        agg = pd.DataFrame({"window_ts": c["window_ts"], "sh": sign * c["size"], "cash": -sign * c["usdc"],
                            "split": np.where(sign > 0, c["usdc"], 0.0)}).groupby("window_ts").sum()
        w = w.reindex(w.index.union(agg.index))
        num = ["n_fills", "volume_usdc", "cash", "fees", "shares_up", "shares_down", "buy_usdc",
               "cost_up", "bought_up", "cost_down", "bought_down"]
        w[num] = w[num].fillna(0)
        # split shares cost 0.5 per side (a pair costs exactly 1)
        split_sh = agg["split"].reindex(w.index).fillna(0)
        w["cost_up"] += split_sh / 2
        w["cost_down"] += split_sh / 2
        w["bought_up"] += split_sh
        w["bought_down"] += split_sh
        w["split_usdc"] = agg["split"].reindex(w.index).fillna(0)
        w["cash"] += agg["cash"].reindex(w.index).fillna(0)
        w["shares_up"] += agg["sh"].reindex(w.index).fillna(0)
        w["shares_down"] += agg["sh"].reindex(w.index).fillna(0)
    w["winner"] = [markets[i].winner if i in markets else None for i in w.index]
    w["payout"] = np.where(w["winner"] == "Up", w["shares_up"], np.where(w["winner"] == "Down", w["shares_down"], np.nan))
    w["pnl"] = w["cash"] + w["payout"]
    net = w["shares_up"] - w["shares_down"]
    w["bias"] = np.where(net > 0, "Up", np.where(net < 0, "Down", "flat"))
    w["hedged_frac"] = np.minimum(w["shares_up"], w["shares_down"]).clip(lower=0) / np.maximum(
        np.maximum(w["shares_up"], w["shares_down"]), 1e-9)
    # hedged vs directional PnL, valuing held shares at their average buy cost
    from .maker import hedge_split
    with np.errstate(divide="ignore", invalid="ignore"):
        avg_up = np.where(w["bought_up"] > 0, w["cost_up"] / w["bought_up"], 0.0)
        avg_dn = np.where(w["bought_down"] > 0, w["cost_down"] / w["bought_down"], 0.0)
    w["pnl_hedged"], w["pnl_directional"] = hedge_split(
        w["shares_up"], w["shares_down"], avg_up * w["shares_up"].clip(lower=0),
        avg_dn * w["shares_down"].clip(lower=0), w["pnl"].fillna(0))
    w.loc[w["pnl"].isna(), ["pnl_hedged", "pnl_directional"]] = np.nan
    return w


def enrich_trades(trades: pd.DataFrame, tapes: dict, btc: BtcSeries) -> pd.DataFrame:
    """Attach the market state (features) at the moment of each fill."""
    parts = []
    for w, grp in trades.groupby("window_ts"):
        f = window_features(w, grp["ts"].to_numpy(), btc, tapes.get(w))
        f.index = grp.index
        parts.append(f.drop(columns=["window_ts", "t"]))
    feats = pd.concat(parts).loc[trades.index]
    out = pd.concat([trades, feats], axis=1)
    # price paid relative to the model's fair value for the side bought
    fair_side = np.where(out["outcome"] == "Up", out["fair_up"], 1 - out["fair_up"])
    out["edge_vs_fair"] = np.where(out["side"] == "BUY", fair_side - out["price"], out["price"] - fair_side)
    return out


def proxy_accuracy(markets: dict[int, Market], btc: BtcSeries) -> float:
    """How often the Binance TWAP proxy matches the official Chainlink outcome."""
    ok = n = 0
    for w, m in markets.items():
        if m.winner is None:
            continue
        o = btc.mean(w - 60, w)
        c = btc.mean(w + WINDOW - 60, w + WINDOW)
        if np.isnan(o) or np.isnan(c):
            continue
        n += 1
        ok += ("Up" if c >= o else "Down") == m.winner
    return ok / n if n else float("nan")


def summary(trades: pd.DataFrame, win: pd.DataFrame, n_windows_total: int) -> dict:
    res = win.dropna(subset=["pnl"])
    buys = trades[trades.side == "BUY"]
    return {
        "fills": len(trades),
        "windows_traded": int((win["n_fills"] > 0).sum()),
        "windows_total": n_windows_total,
        "participation": float((win["n_fills"] > 0).sum()) / max(n_windows_total, 1),
        "volume_usdc": trades["usdc"].sum(),
        "pnl": res["pnl"].sum(),
        "fees": trades["fee"].sum(),
        "roi_on_buys": res["pnl"].sum() / max(buys["usdc"].sum() + win["split_usdc"].sum(), 1e-9),
        "split_usdc": float(win["split_usdc"].sum()),
        "win_rate_windows": (res["pnl"] > 0).mean() if len(res) else float("nan"),
        "taker_frac": trades["taker"].mean(),
        "sell_frac": (trades.side == "SELL").mean(),
        "avg_buy_price": (buys["price"] * buys["size"]).sum() / buys["size"].sum() if len(buys) else float("nan"),
        "median_fill_usdc": trades["usdc"].median(),
        "median_window_buy_usdc": win.loc[win["buy_usdc"] > 0, "buy_usdc"].median(),
        "hedged_windows_frac": (win["hedged_frac"] > 0.5).mean(),
        "sharpe_per_window": res["pnl"].mean() / res["pnl"].std() if len(res) > 1 and res["pnl"].std() > 0 else float("nan"),
    }
