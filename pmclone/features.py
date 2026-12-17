"""Market state at any second of a BTC 5m window (no look-ahead).

Every feature at time t uses only information available strictly before t:
BTC closes up to second t-1 and Polymarket fills with timestamp < t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .btc import BtcSeries
from .polymarket import WINDOW

TWAP = 60  # Chainlink resolution uses a 60-second TWAP at both ends of the window

FEATURES = [
    "secs_left",      # seconds to window end (can be >300 before the window opens)
    "delta_bps",      # BTC now vs opening TWAP (partial before the window opens)
    "ret10_bps", "ret30_bps", "ret60_bps",
    "vol60_bps",      # std of 1s returns over last 60s
    "fair_up",        # model probability that Up wins given delta, vol and time left
    "up_px",          # last traded Polymarket price of Up (Down = 1 - up_px)
    "edge_up",        # fair_up - up_px
    "up_chg30",       # change of up_px over last 30s
    "tape_usdc30",    # USDC traded in the market in last 30s
]
# hour_utc is computed for reporting but deliberately NOT a model input: with a
# few days of history it lets the model memorise calendar time ("inactive on
# Tuesday morning") instead of learning a rule, and the clone goes silent.


def fair_up_prob(T0, t, btc: BtcSeries, open_ref, sigma_bps):
    """P(final 60s TWAP >= opening TWAP) under a driftless random walk."""
    t = np.asarray(t)
    end = T0 + WINDOW
    p = btc.px(t - 1)
    L = np.clip(end - t, 0, None).astype(float)           # seconds left
    s = sigma_bps / 1e4 * p                                 # $ std per second
    # case L > 60: whole final TWAP is in the future
    var_far = s**2 * np.maximum(L - TWAP + TWAP / 3, 1)
    mean_far = p
    # case L <= 60: (60-L) seconds of the final TWAP are already observed
    known = btc.mean_range(end - TWAP, t)
    w = L / TWAP
    mean_near = (1 - w) * known + w * p
    var_near = (w * s) ** 2 * np.maximum(L / 3, 1e-9)
    near = L <= TWAP
    mean = np.where(near, mean_near, mean_far)
    sd = np.sqrt(np.where(near, var_near, var_far))
    z = (mean - open_ref) / np.maximum(sd, 1e-9)
    return ndtr(z)


def window_features(T0: int, times: np.ndarray, btc: BtcSeries, tape: pd.DataFrame) -> pd.DataFrame:
    times = np.asarray(times, dtype=np.int64)
    p = btc.px(times - 1)
    # opening TWAP over [T0-60, T0); before T0 only the part seen so far
    open_end = np.minimum(times, T0)
    open_ref = np.where(open_end > T0 - TWAP, btc.mean_range(T0 - TWAP, open_end), p)
    sig = btc.vol_bps(times, 60)
    f = pd.DataFrame({
        "window_ts": T0,
        "t": times,
        "secs_left": T0 + WINDOW - times,
        "delta_bps": (p / open_ref - 1) * 1e4,
        "ret10_bps": (p / btc.px(times - 11) - 1) * 1e4,
        "ret30_bps": (p / btc.px(times - 31) - 1) * 1e4,
        "ret60_bps": (p / btc.px(times - 61) - 1) * 1e4,
        "vol60_bps": sig,
        "fair_up": fair_up_prob(T0, times, btc, open_ref, sig),
        "btc_px": p,
    })

    # Polymarket implied price of Up from the fill tape
    up_px = np.full(len(times), np.nan)
    up_px30 = np.full(len(times), np.nan)
    usdc30 = np.zeros(len(times))
    if tape is not None and len(tape):
        ts = tape["ts"].to_numpy()
        px_up = np.where(tape["outcome"].to_numpy() == "Up", tape["price"].to_numpy(), 1 - tape["price"].to_numpy())
        usdc = (tape["price"] * tape["size"]).to_numpy()
        cs = np.concatenate([[0.0], np.cumsum(usdc)])

        def last_before(tt):
            k = np.searchsorted(ts, tt, side="left") - 1  # fills with ts < tt
            return np.where(k >= 0, px_up[np.maximum(k, 0)], np.nan)

        up_px = last_before(times)
        up_px30 = last_before(times - 30)
        k1 = np.searchsorted(ts, times, side="left")
        k0 = np.searchsorted(ts, times - 30, side="left")
        usdc30 = cs[k1] - cs[k0]
    f["up_px"] = up_px
    f["edge_up"] = f["fair_up"] - f["up_px"]
    f["up_chg30"] = up_px - up_px30
    f["tape_usdc30"] = usdc30
    f["hour_utc"] = (times // 3600) % 24
    return f
