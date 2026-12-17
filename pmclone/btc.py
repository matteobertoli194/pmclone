"""BTC/USDT 1-second prices from Binance public market data, cached per hour.

Polymarket resolves these markets on Chainlink's 60s BTC/USD TWAP; Binance
spot is used as a close proxy (the report measures how often the proxy agrees
with the official outcome).
"""
from __future__ import annotations

import gzip
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .http import ROOT, get_json

URL = "https://data-api.binance.vision/api/v3/klines"
BTC_DIR = ROOT / "data" / "btc"


def _fetch_hour(h: int) -> np.ndarray:
    """Close prices for every second of hour `h` (epoch hours), length 3600."""
    path = BTC_DIR / f"BTCUSDT_1s_{h}.npy.gz"
    if path.exists():
        with gzip.open(path, "rb") as f:
            return np.load(f)
    start = h * 3600
    closes = np.full(3600, np.nan)
    t = start
    while t < start + 3600:
        rows = get_json(URL, {"symbol": "BTCUSDT", "interval": "1s", "startTime": t * 1000,
                              "endTime": (start + 3600) * 1000 - 1, "limit": 1000})
        if not rows:
            break
        for r in rows:
            i = r[0] // 1000 - start
            if 0 <= i < 3600:
                closes[i] = float(r[4])
        t = rows[-1][0] // 1000 + 1
    # seconds without trades: carry the last close forward
    idx = np.where(~np.isnan(closes), np.arange(3600), 0)
    np.maximum.accumulate(idx, out=idx)
    closes = closes[idx]
    if (start + 3600) < time.time() - 10 and not np.isnan(closes).all():
        BTC_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wb") as f:
            np.save(f, closes)
        tmp.replace(path)
    return closes


class BtcSeries:
    """Per-second BTC close: `px(t)` is the close of second t (known at t+1)."""

    def __init__(self, start: int, end: int, workers: int = 8):
        h0, h1 = start // 3600, end // 3600
        hours = list(range(h0, h1 + 1))
        with ThreadPoolExecutor(workers) as ex:
            parts = list(ex.map(_fetch_hour, hours))
        arr = np.concatenate(parts)
        # leading NaNs (hour began without trades): back-fill
        if np.isnan(arr[0]):
            first = np.flatnonzero(~np.isnan(arr))
            arr[: first[0]] = arr[first[0]] if len(first) else np.nan
        self._set(h0 * 3600, arr)

    @classmethod
    def from_array(cls, base: int, closes) -> "BtcSeries":
        """Build from an in-memory array of 1s closes starting at epoch `base` (tests, offline use)."""
        obj = cls.__new__(cls)
        obj._set(base, np.asarray(closes, dtype=float))
        return obj

    def _set(self, base: int, arr: np.ndarray):
        self.base = base
        self.close = arr
        # prefix sums for O(1) window means / volatility
        self._cs = np.concatenate([[0.0], np.cumsum(arr)])
        r = np.concatenate([[0.0], np.diff(np.log(arr))]) * 1e4  # 1s log returns in bps
        self._cr = np.concatenate([[0.0], np.cumsum(r)])
        self._cr2 = np.concatenate([[0.0], np.cumsum(r * r)])

    def _idx(self, t):
        return np.clip(np.asarray(t) - self.base, 0, len(self.close))

    def mean_range(self, a, b):
        """Vectorised mean close over seconds [a, b)."""
        i, j = self._idx(a), self._idx(b)
        n = np.maximum(j - i, 1)
        return (self._cs[j] - self._cs[i]) / n

    def vol_bps(self, t, lookback: int = 60):
        """Std of 1s log returns (bps) over the `lookback` seconds before t."""
        j = self._idx(t)
        i = np.maximum(j - lookback, 0)
        n = np.maximum(j - i, 1)
        m = (self._cr[j] - self._cr[i]) / n
        v = (self._cr2[j] - self._cr2[i]) / n - m * m
        return np.sqrt(np.maximum(v, 1e-6))

    def px(self, t):
        i = np.asarray(t) - self.base
        return self.close[np.clip(i, 0, len(self.close) - 1)]

    def mean(self, a: int, b: int) -> float:
        """Mean close over seconds [a, b)."""
        i, j = a - self.base, b - self.base
        i, j = max(i, 0), min(j, len(self.close))
        return float(np.nanmean(self.close[i:j])) if j > i else float("nan")
