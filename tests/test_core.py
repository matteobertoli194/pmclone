"""Offline unit tests on synthetic data (no network)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pmclone import analysis, clone, maker
from pmclone.btc import BtcSeries
from pmclone.features import fair_up_prob, window_features
from pmclone.polymarket import Market, taker_fee

T0 = 1_800_000_000  # a window start (multiple of 300)


def market(winner="Up"):
    return {T0: Market(f"btc-updown-5m-{T0}", T0, "0xc", "1", "2", winner, 0.05)}


def trades(rows):
    df = pd.DataFrame(rows, columns=["ts", "side", "outcome", "price", "size", "taker"])
    df["window_ts"] = T0
    df["usdc"] = df["price"] * df["size"]
    return df


# ------------------------------------------------------------------ fees & pnl

def test_taker_fee_matches_polymarket_table():
    assert taker_fee(100, 0.50) == pytest.approx(1.25)
    assert taker_fee(100, 0.30) == pytest.approx(1.05)
    assert taker_fee(100, 0.30) == pytest.approx(taker_fee(100, 0.70))


def test_window_pnl_buy_and_settle():
    t = analysis.add_fees(trades([[T0 + 10, "BUY", "Up", 0.60, 10, True]]), market("Up"))
    w = analysis.window_pnl(t, market("Up"))
    assert w.loc[T0, "pnl"] == pytest.approx(10 - 6 - taker_fee(10, 0.6))
    w = analysis.window_pnl(t, market("Down"))
    assert w.loc[T0, "pnl"] == pytest.approx(-6 - taker_fee(10, 0.6))


def test_maker_pays_no_fee():
    t = analysis.add_fees(trades([[T0 + 10, "BUY", "Up", 0.60, 10, False]]), market())
    assert t["fee"].iloc[0] == 0


def test_split_then_sell_equals_short_sell():
    """Splitting 5 USDC and selling 5 Down must give the same PnL as selling 5 Down short."""
    m = market("Up")
    t = analysis.add_fees(trades([[T0 + 10, "SELL", "Down", 0.40, 5, False]]), m)
    conv = pd.DataFrame([[T0 + 5, T0, "SPLIT", 5.0, 5.0]], columns=["ts", "window_ts", "type", "size", "usdc"])
    with_split = analysis.window_pnl(t, m, conv)
    without = analysis.window_pnl(t, m)
    assert with_split.loc[T0, "pnl"] == pytest.approx(without.loc[T0, "pnl"])
    assert with_split.loc[T0, "split_usdc"] == 5.0


# ------------------------------------------------------------------ features

def flat_btc(price=100_000.0, jump_at=None, jump=0.0):
    base = T0 - 3600
    arr = np.full(2 * 3600, price)
    if jump_at is not None:
        arr[jump_at - base:] += jump
    arr += np.random.default_rng(0).normal(0, 1.0, len(arr))  # tiny noise so volatility > 0
    return BtcSeries.from_array(base, arr)


def test_fair_up_is_half_when_flat_and_high_when_up_near_close():
    btc = flat_btc()
    p = fair_up_prob(T0, np.array([T0 + 150]), btc, btc.mean_range(T0 - 60, T0), np.array([1.0]))
    assert 0.3 < p[0] < 0.7
    btc = flat_btc(jump_at=T0 + 100, jump=200)  # +20 bps early in the window
    t = np.array([T0 + 290])
    p = fair_up_prob(T0, t, btc, btc.mean_range(T0 - 60, T0), btc.vol_bps(t))
    assert p[0] > 0.95


def test_features_have_no_lookahead():
    btc = flat_btc(jump_at=T0 + 100, jump=500)
    tape = pd.DataFrame({"ts": [T0 + 100], "outcome": ["Up"], "side": ["BUY"], "price": [0.9], "size": [10.0]})
    f = window_features(T0, np.array([T0 + 100, T0 + 101, T0 + 102]), btc, tape)
    # at t = jump second, neither the BTC jump nor the fill at that second is visible yet
    assert abs(f["delta_bps"].iloc[0]) < 5
    assert np.isnan(f["up_px"].iloc[0])
    assert f["delta_bps"].iloc[2] > 40 and f["up_px"].iloc[1] == 0.9


# ------------------------------------------------------------------ maker fills

def _maker_case(bid, queue):
    pol = maker.QuotePolicy("t", None, offset=0.0, quote_shares=10, budget_usdc=100, active=(0, 300))
    ds = pd.DataFrame({"window_ts": T0, "t": [T0 + 50], "winner": "Up", "up_px": [bid], "fair_up": [0.5]})
    for c in maker.Q_COLS:
        if c not in ds:
            ds[c] = 0.0
    ds["up_px"] = bid  # baseline bid = side_px - 0 = bid on the Up side
    tape = pd.DataFrame({"ts": [T0 + 52], "outcome": ["Up"], "side": ["SELL"], "price": [0.40], "size": [50.0]})
    return maker.simulate(pol, ds, {T0: tape}, step=5, queue=queue)


def test_maker_fill_rules():
    assert _maker_case(0.45, "back").loc[T0, "clone_up"] == 10      # traded through our bid
    assert _maker_case(0.40, "back").loc[T0, "clone_up"] == 0       # only at our price: back of queue
    assert _maker_case(0.40, "touch").loc[T0, "clone_up"] == 10     # touch fills at our price
    assert _maker_case(0.35, "touch").loc[T0, "clone_up"] == 0      # trade above our bid


# ------------------------------------------------------------------ evaluation

def test_f1_with_tolerance():
    a = {"pred": np.array([2]), "real": np.array([2]), "tp": np.array([1]), "tp1": np.array([2]),
         "tp1r": np.array([2]), "same": np.array([1]), "traded_real": np.array([True]),
         "traded_clone": np.array([True]), "dir_ok": np.array([1.0]), "pnl_real": np.array([1.0]),
         "pnl_clone": np.array([1.0]), "vol_real": np.array([10.0]), "vol_clone": np.array([2.0]),
         "cl_pred": np.array([0]), "cl_tp1": np.array([0]), "cl_tp1r": np.array([0])}
    m = clone._metrics(a)
    assert m["f1_closed"] == 0.0  # the clone never acted on its own
    assert m["precision"] == 0.5 and m["precision_pm1"] == 1.0 and m["f1_pm1"] == 1.0
    assert m["volume_ratio"] == pytest.approx(0.2) and m["windows_ratio"] == 1.0


class _AlwaysBuyUp:
    def decide(self, X):
        return np.full(len(X), "BUY_Up", dtype=object)


def _frame(sim_log):
    test = pd.DataFrame({"window_ts": T0, "t": [T0 + 0, T0 + 5, T0 + 10, T0 + 15],
                         "label": ["BUY_Up", clone.NONE, clone.NONE, "BUY_Up"]})
    sim = pd.DataFrame({"clone_actions": [len(sim_log)], "clone_up": [1.0], "clone_down": [0.0],
                        "clone_pnl": [0.0], "clone_volume": [1.0]}, index=pd.Index([T0], name="window_ts"))
    real = pd.DataFrame({"n_fills": [2], "shares_up": [2.0], "shares_down": [0.0], "pnl": [0.0],
                         "volume_usdc": [1.0]}, index=[T0])
    f = clone.window_frame(_AlwaysBuyUp(), test, sim, real, sim_log)
    return clone._metrics({c: f[c].to_numpy() for c in f.columns})


def test_closed_loop_f1_uses_the_clones_own_actions():
    # open-loop the policy acts at every slot; closed-loop it acted only where the log says
    m = _frame(pd.DataFrame({"window_ts": [T0], "t": [T0 + 15]}))
    assert m["f1_pm1"] == pytest.approx(2 * 1 * 1 / 2)          # 4 preds all within ±1 of a real action
    assert m["precision_closed"] == 1.0 and m["recall_closed"] == 0.5
    assert m["f1_closed"] == pytest.approx(2 / 3)


def test_closed_loop_f1_is_zero_when_the_clone_never_trades():
    m = _frame(pd.DataFrame(columns=["window_ts", "t"]))
    assert m["f1_pm1"] > 0.9 and m["f1_closed"] == 0.0


def _variant_ds(n_windows=100):
    rows = []
    for w in range(n_windows):
        for k in range(4):
            rows.append({"window_ts": T0 + 300 * w, "t": T0 + 300 * w + 5 * k,
                         "label": "BUY_Up" if k == 1 else clone.NONE, "label_usdc": 5.0 if k == 1 else 0.0,
                         "spent": 5.0 if k > 1 else 0.0})
    return pd.DataFrame(rows)


def test_variant_is_chosen_on_the_last_training_windows_only(monkeypatch):
    ds = _variant_ds(100)
    seen = {"fit": set(), "val": set()}
    scores = {"current": 0.2, "no_count": 0.5, "market_only": 0.5}

    def fake_calibrated(name, model, d, size, cols=None):
        seen["fit"] |= set(d["window_ts"])
        return clone.ModelPolicy(name, None, 0.5, size, [], cols=cols)

    def fake_simulate(pol, d, **kw):
        seen["val"] |= set(d["window_ts"])
        return None, pd.DataFrame({"name": [pol.name]})

    monkeypatch.setattr(clone, "_calibrated", fake_calibrated)
    monkeypatch.setattr(clone, "simulate", fake_simulate)
    monkeypatch.setattr(clone, "fit_size_model", lambda acts, m, cols=None: clone.SizeModel(None, 1.0, 0, 1, {}))
    monkeypatch.setattr(clone, "closed_loop_f1", lambda d, log: scores[log["name"].iat[0]])
    best, val = clone.choose_variant(ds)
    wins = sorted(ds["window_ts"].unique())
    assert seen["fit"] == set(wins[:80]) and seen["val"] == set(wins[80:])   # chronological, disjoint
    assert val == scores and best == "no_count"                              # tie -> earlier variant


def test_window_buy_cap_is_a_quantile_of_window_totals():
    rows = []
    for w, buys in enumerate([[10.0], [5.0, 5.0, 10.0], [], [40.0]]):   # totals 10, 20, (none), 40
        spent = 0.0
        for k in range(4):
            b = buys[k] if k < len(buys) else 0.0
            rows.append({"window_ts": T0 + 300 * w, "t": k, "label": "BUY_Up" if b else clone.NONE,
                         "label_usdc": b, "spent": spent})
            spent += b
    ds = pd.DataFrame(rows)
    assert clone.window_buy_cap(ds, q=1.0) == 40.0
    assert clone.window_buy_cap(ds, q=0.5) == 20.0          # window without buys is excluded


class _BuyEverySlot:
    name, buy_cap = "p", 25.0

    def decide(self, X):
        return np.full(len(X), "BUY_Up", dtype=object)

    def sizes(self, X, actions):
        return np.full(len(actions), 10.0)


def test_simulation_caps_total_buys_per_window():
    ds = pd.DataFrame({"window_ts": T0, "t": [T0 + 5 * k for k in range(5)], "up_px": 0.5, "winner": "Up"})
    sim, log = clone.simulate(_BuyEverySlot(), ds, slippage=0.0, exec_price="last")
    assert log["usdc"].tolist() == pytest.approx([10.0, 10.0, 5.0])   # 25$ cap, then no more buys
    assert sim["clone_volume"].iat[0] == pytest.approx(25.0)


def test_size_model_uses_the_policys_feature_set():
    rng = np.random.default_rng(0)
    n = 200
    a = pd.DataFrame({c: rng.normal(size=n) for c in clone.X_COLS})
    a["label"], a["label_usdc"], a["window_ts"] = "BUY_Up", np.exp(rng.normal(size=n)), np.arange(n) % 20
    sm = clone.fit_size_model(a, cols=clone.VARIANTS["market_only"])
    assert sm.cols == clone.VARIANTS["market_only"]
    assert sm.model.n_features_in_ == len(clone.VARIANTS["market_only"]) + len(clone.ACTIONS)
    X = a.drop(columns=["pos_up", "pos_down", "n_actions"])            # state features not needed
    assert len(sm.predict(X, a["label"])) == n


def test_variant_selection_skipped_with_too_few_windows():
    assert clone.choose_variant(_variant_ds(30)) == ("current", {})


def test_policy_uses_only_its_variant_columns():
    class M:
        def predict_proba(self, X):
            assert list(X.columns) == clone.VARIANTS["market_only"]
            return np.tile([0.0, 1.0], (len(X), 1))
    pol = clone.ModelPolicy("p", M(), 0.5, {}, ["BUY_Up", clone.NONE], cols=clone.VARIANTS["market_only"])
    X = pd.DataFrame({c: [0.0] for c in clone.X_COLS})
    assert pol.decide(X)[0] == clone.NONE


# ------------------------------------------------------------------ maker: symmetric quoting labels

def _slots(rows):
    """rows: (t, is_up, ref_bid)"""
    return pd.DataFrame([{"window_ts": T0, "t": t, "is_up": float(u), "ref_bid": r} for t, u, r in rows])


def _tape(rows):
    """rows: (ts, outcome, side, price, size)"""
    return {T0: pd.DataFrame(rows, columns=["ts", "outcome", "side", "price", "size"])}


def _fills(rows):
    """rows: (ts, outcome)"""
    return pd.DataFrame([{"window_ts": T0, "ts": ts, "outcome": o} for ts, o in rows],
                        columns=["window_ts", "ts", "outcome"])


def test_labels_only_where_a_taker_traded_through():
    slots = _slots([(T0 + 50, True, 0.45), (T0 + 60, True, 0.45), (T0 + 70, True, 0.45), (T0 + 80, True, 0.45)])
    tape = _tape([
        (T0 + 51, "Up", "SELL", 0.40, 10),   # slot 50: through 0.45
        (T0 + 61, "Up", "SELL", 0.40, 10),   # slot 60: through 0.45
        (T0 + 71, "Up", "SELL", 0.45, 10),   # slot 70: AT the bid, not through -> unknown
        # slot 80: no trades -> unknown
    ])
    fills = _fills([(T0 + 52, "Up")])         # wallet filled only in slot 50
    y = maker.label_quotes(slots, tape, fills, step=5)
    assert y[0] == 1.0 and y[1] == 0.0
    assert np.isnan(y[2]) and np.isnan(y[3])


def test_labels_are_per_side_and_use_complementary_trades():
    # taker BUYS Down at 0.62 -> it is matched against Up bids at 0.38: through an Up bid at 0.40
    slots = _slots([(T0 + 50, True, 0.40), (T0 + 50, False, 0.40)])
    tape = _tape([(T0 + 51, "Down", "BUY", 0.62, 10)])
    fills = _fills([(T0 + 52, "Down")])       # a Down fill must not count as quoting on Up
    y = maker.label_quotes(slots, tape, fills, step=5)
    assert y[0] == 0.0                         # Up: traded through, wallet not filled on Up
    assert np.isnan(y[1])                      # Down bids were not hit by this trade


def test_labels_ignore_fills_outside_the_slot():
    slots = _slots([(T0 + 50, True, 0.45)])
    tape = _tape([(T0 + 51, "Up", "SELL", 0.40, 10)])
    for ts in (T0 + 49, T0 + 55):              # just before the slot / first second of the next slot
        assert maker.label_quotes(slots, tape, _fills([(ts, "Up")]), step=5)[0] == 0.0


def test_inventory_features_use_only_fills_strictly_before_the_slot():
    btc = flat_btc()
    m = market("Up")
    tr = trades([[T0 + 12, "BUY", "Up", 0.5, 4, False], [T0 + 30, "BUY", "Up", 0.5, 6, False]])
    tr = analysis.add_fees(tr, m)
    ds = clone.build_dataset(tr, m, {T0: None}, btc, step=5, pre=0)
    pos = ds.set_index("t")["pos_up"]
    spent = ds.set_index("t")["spent"]
    assert pos[T0 + 10] == 0 and pos[T0 + 15] == 4      # fill at +12 is in slot [10,15): visible from +15
    assert pos[T0 + 30] == 4 and pos[T0 + 35] == 10     # fill at +30 visible only from the next slot
    assert spent[T0 + 35] == pytest.approx(5.0)


def test_reference_bids_are_out_of_fold():
    rng = np.random.default_rng(1)
    wins = [T0 + 300 * i for i in range(10)]
    q = pd.DataFrame({c: rng.normal(size=400) for c in maker.Q_COLS})
    q["window_ts"] = np.repeat(wins, 40)
    q["price"] = np.where(q["window_ts"] == wins[0], 0.90, 0.20)   # window 0 is an outlier
    grid = q.drop(columns="price").copy()
    ref = maker.reference_bids(grid, q)
    assert np.nanmax(ref[grid["window_ts"] == wins[0]]) < 0.5      # never learned from its own fills


# ------------------------------------------------------------------ maker: pair cap, hedged split

def test_inventory_pair_cap():
    up, dn = maker.pair_capped([0.55], [0.45], sh_up=[10], sh_dn=[0], cost_up=[6.0], cost_dn=[0], cap=0.97)
    assert up[0] == 0.55 and dn[0] == pytest.approx(0.37)          # holding Up at 0.60 -> Down <= 0.37
    up, dn = maker.pair_capped([0.55], [0.45], sh_up=[0], sh_dn=[0], cost_up=[0], cost_dn=[0], cap=0.97)
    assert up[0] == 0.55 and dn[0] == 0.45                         # no inventory: quote normally
    up, dn = maker.pair_capped([0.55], [0.30], sh_up=[10], sh_dn=[0], cost_up=[9.7], cost_dn=[0], cap=0.97)
    assert np.isnan(dn[0])                                         # cap - c below one tick: no bid


def test_hedged_plus_directional_equals_total():
    # 10 Up at 0.45 + 14 Down at 0.50, Up wins: pnl = 10 - 4.5 - 7 = -1.5
    h, d = maker.hedge_split([10], [14], [4.5], [7.0], [-1.5])
    assert h[0] == pytest.approx(10 * (1 - 0.45 - 0.50))
    assert h[0] + d[0] == pytest.approx(-1.5)
    h, d = maker.hedge_split([5], [0], [2.0], [0], [3.0])
    assert h[0] == 0 and d[0] == 3.0


def test_maker_simulation_respects_quoting_model():
    class Never:
        def predict_proba(self, X):
            return np.column_stack([np.ones(len(X)), np.zeros(len(X))])

    pol = maker.QuotePolicy("t", None, offset=0.0, quote_shares=10, budget_usdc=100, active=(0, 300),
                            clf=Never(), threshold=0.5)
    ds = pd.DataFrame({"window_ts": T0, "t": [T0 + 50], "winner": "Up", "up_px": [0.45], "fair_up": [0.5]})
    for c in maker.Q_COLS:
        if c not in ds:
            ds[c] = 0.0
    tape = pd.DataFrame({"ts": [T0 + 52], "outcome": ["Up"], "side": ["SELL"], "price": [0.40], "size": [50.0]})
    assert maker.simulate(pol, ds, {T0: tape}).loc[T0, "clone_actions"] == 0


# ------------------------------------------------------------------ taker: conditional sizing

def _acts(n, seed=0):
    rng = np.random.default_rng(seed)
    a = pd.DataFrame({c: rng.normal(size=n) for c in clone.X_COLS})
    a["window_ts"] = T0 + 300 * (np.arange(n) % 20)
    a["label"] = "BUY_Up"
    # big bets when BTC is far above the open, small otherwise (+ noise)
    a["label_usdc"] = np.where(a["delta_bps"] > 1.0, 100.0, 2.0) * np.exp(rng.normal(0, 0.3, n))
    return a


def test_size_model_learns_state_dependent_size():
    a = _acts(600)
    sm = clone.fit_size_model(a)
    assert sm.model is not None and sm.smear > 1.0               # smearing corrects the log back-transform
    hi = a[a.delta_bps > 1.5].head(50)
    lo = a[a.delta_bps < 0].head(50)
    p_hi, p_lo = sm.predict(hi, hi["label"]), sm.predict(lo, lo["label"])
    assert np.median(p_hi) > 10 * np.median(p_lo)
    assert p_hi.max() <= a["label_usdc"].max() + 1e-9 and p_lo.min() >= a["label_usdc"].min() - 1e-9
    assert clone.fit_size_model(a).predict(a.iloc[:0], []).size == 0


def test_size_model_falls_back_to_median_below_min_actions():
    a = _acts(20)
    sm = clone.fit_size_model(a, min_actions=30)
    assert sm.model is None
    assert sm.predict(a, a["label"])[0] == pytest.approx(a["label_usdc"].median())


def test_activity_warning():
    pol = {"windows_ratio": (0.3, 0, 0), "volume_ratio": (0.1, 0, 0), "windows_traded": (30, 0, 0),
           "volume": (10, 0, 0)}
    real = {"windows_traded": 100, "volume": 100}
    w = clone.activity_warning(pol, real, 0.5, 0.25)
    assert "too passive" in w and "undersized" in w
    pol.update(windows_ratio=(0.8, 0, 0), volume_ratio=(0.9, 0, 0))
    assert clone.activity_warning(pol, real, 0.5, 0.25) is None


def test_offset_reference_is_lower_than_typical_bid():
    q = pd.DataFrame({"side_px": [0.50] * 4, "price": [0.49, 0.48, 0.45, 0.40]})
    off = maker.offset_reference(q, 0.75)
    assert off > np.median(q["side_px"] - q["price"])            # deeper than the median offset
    assert off == pytest.approx(np.quantile([0.01, 0.02, 0.05, 0.10], 0.75))


# ------------------------------------------------------------------ batch

def test_count_actions_and_characteristics():
    from pmclone import batch
    t = trades([[T0 + 10, "BUY", "Up", 0.9, 1, True], [T0 + 12, "BUY", "Up", 0.9, 1, True],   # same slot
                [T0 + 200, "BUY", "Down", 0.2, 5, True], [T0 - 100, "BUY", "Up", 0.5, 1, True]])  # last one too early
    assert batch.count_actions(t) == 2
    c = batch.characteristics(t, n_windows_total=10)
    assert c["actions"] == 2 and c["participation"] == 0.1 and c["entry_secs_left"] == 290
    assert batch.style_label({"avg_buy_price": 0.9, "entry_secs_left": 40}) == "favourite buyer, late entry"


def test_predictors_are_holm_corrected_and_keep_failed_rows():
    from pmclone import batch
    rng = np.random.default_rng(0)
    n = 20
    df = pd.DataFrame({c: rng.normal(size=n) for c in batch.PREDICTORS})
    df["f1"] = df["entry_secs_left"] * -0.5 + rng.normal(0, 0.1, n)
    df["status"] = "ok"
    df.loc[0, "status"] = "failed: x"
    r = batch.predictors_of_fidelity(df)
    assert r.iloc[0]["characteristic"] == "entry_secs_left" and r.iloc[0]["n"] == n - 1
    assert (r["p_holm"] >= r["p"]).all() and r["p_holm"].is_monotonic_increasing


def test_predictors_with_too_few_wallets_is_empty_not_an_error():
    from pmclone import batch
    df = pd.DataFrame({c: [1.0, 2.0] for c in batch.PREDICTORS} | {"f1": [0.1, 0.2], "status": ["ok", "ok"]})
    assert batch.predictors_of_fidelity(df).empty


def test_rare_actions_are_relabelled_not_crashing():
    ds = pd.DataFrame({"label": ["NONE"] * 50 + ["BUY_Up"] * 10 + ["SELL_Down"],
                       "label_usdc": [0.0] * 50 + [1.0] * 10 + [3.0]})
    out, notes = clone.drop_rare_actions(ds, 5)
    assert (out["label"] == "SELL_Down").sum() == 0 and (out["label"] == "BUY_Up").sum() == 10
    assert out["label_usdc"].iloc[-1] == 0 and "SELL_Down (1)" in notes[0]


def test_distribution_counts_with_a_failed_row():
    from pmclone import batch
    df = pd.DataFrame([
        {"id": "T01", "status": "ok", "style": "s", "f1": 0.5, "f1_gain": 0.4, "beats_baseline": True,
         "f1_open": 0.8, "beats_baseline_open": True, "self_start_gap": 0.3, "windows_ratio": 1.0,
         "pnl_diff_significant": False, "real_edge_significant": False, "too_passive_or_undersized": False,
         "real_pnl": 1.0, "clone_pnl": 1.0},
        {"id": "T02", "status": "ok", "style": "s", "f1": 0.3, "f1_gain": 0.0, "beats_baseline": False,
         "f1_open": 0.9, "beats_baseline_open": True, "self_start_gap": 0.6, "windows_ratio": 0.0,
         "pnl_diff_significant": True, "real_edge_significant": True, "too_passive_or_undersized": True,
         "real_pnl": 2.0, "clone_pnl": -1.0},
        {"id": "T03", "status": "failed: x", "style": "s"}])
    d = batch.distribution(df)
    assert d["wallets"] == 3 and d["analysed"] == 2 and d["failed"] == 1
    assert d["pnl_compatible_n"] == 1 and d["beats_baseline_n"] == 1 and d["passive_n"] == 1
    assert d["beats_baseline_share_of_all"] == pytest.approx(1 / 3)
    assert d["beats_baseline_open_n"] == 2 and d["f1_open_median"] == pytest.approx(0.85)


# ------------------------------------------------------------------ profitable-bot experiment

def test_weeks_are_contiguous_disjoint_and_end_before_the_given_time():
    from pmclone.profitable import WEEK, week_bounds
    end = T0 + 30 * WEEK
    wk = week_bounds(end)
    assert wk[2][1] + 300 == end                                   # last window ends exactly at `end`
    assert all(wk[i][1] + 300 == wk[i + 1][0] for i in range(2))  # no gap, no overlap
    assert all(b - a + 300 == WEEK for a, b in wk)


def test_pnl_ci_significance():
    from pmclone.profitable import pnl_ci
    pnl, lo, hi = pnl_ci(np.full(200, 1.0) + np.random.default_rng(0).normal(0, 0.1, 200))
    assert lo > 0 and lo < pnl < hi
    _, lo, hi = pnl_ci(np.random.default_rng(1).normal(0, 1, 200))
    assert lo < 0 < hi


def test_bet_split_attributes_pnl_to_typical_and_large_windows():
    from pmclone.profitable import WEEK, bet_split, week_bounds
    wk = week_bounds(T0 + 30 * WEEK)
    idx = [wk[0][0] + 300 * k for k in range(100)]                 # all in week 1
    buys = np.r_[np.full(97, 10.0), [500.0, 600.0, 700.0]]
    pnl = np.r_[np.full(97, -1.0), [100.0, 100.0, 100.0]]
    w = pd.DataFrame({"buy_usdc": buys, "pnl": pnl}, index=idx)
    s = bet_split(w, wk)
    assert s["bet_threshold_usdc"] == 10.0 and s["large_windows"] == 3   # above the 95th percentile
    assert s["all_typical_pnl"] + s["all_large_pnl"] == pytest.approx(pnl.sum())
    assert s["w2_typical_pnl"] == 0 and s["profit_source"] == "large bets"


# ------------------------------------------------------------------ tape-checked execution

def test_exec_prices_are_never_model_features():
    exec_cols = set(clone.EXEC_COLS.values())
    assert not exec_cols & set(clone.X_COLS)
    assert all(not exec_cols & set(cols) for cols in clone.VARIANTS.values())


def test_build_dataset_exec_price_is_the_slot_vwap_of_real_takers():
    tape = pd.DataFrame({"ts": [T0 + 11, T0 + 13, T0 + 13, T0 + 20],
                         "outcome": ["Up", "Up", "Down", "Up"], "side": ["BUY"] * 4,
                         "price": [0.50, 0.60, 0.45, 0.90], "size": [10.0, 30.0, 5.0, 1.0]})
    tr = trades([(T0 + 12, "BUY", "Up", 0.55, 10, True)])
    tr["d_up"], tr["d_down"] = tr["size"], 0.0
    ds = clone.build_dataset(tr, market(), {T0: tape}, flat_btc(), step=5, pre=0).set_index("t")
    assert ds.loc[T0 + 10, "exec_BUY_Up"] == pytest.approx((0.5 * 10 + 0.6 * 30) / 40)   # slot [10, 15)
    assert ds.loc[T0 + 10, "exec_BUY_Down"] == pytest.approx(0.45)
    assert ds.loc[T0 + 20, "exec_BUY_Up"] == pytest.approx(0.90)                       # next slot only
    assert np.isnan(ds.loc[T0 + 5, "exec_BUY_Up"]) and np.isnan(ds.loc[T0 + 10, "exec_SELL_Up"])


def test_tape_execution_pays_the_real_price_and_skips_empty_slots():
    ds = pd.DataFrame({"window_ts": T0, "t": [T0, T0 + 5, T0 + 10], "up_px": 0.5, "winner": "Up",
                       "exec_BUY_Up": [0.62, np.nan, 0.70], "exec_BUY_Down": np.nan,
                       "exec_SELL_Up": np.nan, "exec_SELL_Down": np.nan})
    pol = _BuyEverySlot()
    pol.buy_cap = None
    sim, log = clone.simulate(pol, ds)
    assert log["price"].tolist() == pytest.approx([0.62, 0.70])      # no fill in the empty slot
    with pytest.raises(ValueError):
        clone.simulate(pol, ds.drop(columns=["exec_BUY_Up"]))


# ------------------------------------------------------------------ profitable-bots study

def test_benjamini_hochberg_matches_definition():
    from pmclone.study import benjamini_hochberg
    p = np.array([0.01, 0.04, 0.03, 0.20])
    q = benjamini_hochberg(p)
    # sorted: .01 .03 .04 .20 -> .04 .06 .0533 .20 -> monotone from the top: .04 .0533 .0533 .20
    assert q == pytest.approx([0.04, 0.0533333, 0.0533333, 0.20], rel=1e-4)


def test_selection_needs_bh_and_a_positive_ci():
    from pmclone.study import select
    df = pd.DataFrame({"p_w1": [1e-6, 1e-6, 0.3, np.nan], "pnl_lo_w1": [5.0, -1.0, 1.0, 9.0]})
    assert select(df, "w1").tolist() == [True, False, False, False]


def test_week_test_and_drawdown():
    from pmclone.study import max_drawdown, week_test
    r = week_test(np.r_[np.full(150, 2.0), np.full(50, -1.0)])
    assert r["p"] < 1e-6 and r["pnl"] == pytest.approx(250.0) and r["windows"] == 200
    assert max_drawdown([5, -3, -4, 10, -2]) == pytest.approx(7.0)


def test_btc_events_and_reaction_lag():
    from pmclone.study import btc_events, reaction
    btc = flat_btc(jump_at=T0 + 100, jump=500)        # +500$ on ~100k: about +50 bps
    ev = btc_events(btc, T0)
    assert ev and ev[0][1] == 1 and T0 + 100 <= ev[0][0] <= T0 + 110
    e = ev[0][0]
    tape = pd.DataFrame({"ts": [e + 1, e + 2, e + 4], "outcome": "Up", "side": "BUY",
                         "price": 0.6, "size": [10.0, 10.0, 20.0]})
    tr = trades([(e + 4, "BUY", "Up", 0.6, 20, True)])
    r = reaction(tr, {T0: tape}, btc)
    assert r["reaction_lag_s"] == 4 and r["market_first_lag_s"] == 1
    assert r["reaction_rank"] == pytest.approx(0.5)        # half of the same-side volume came first


def test_reaction_counts_selling_the_other_side_as_the_same_bet():
    from pmclone.study import btc_events, reaction
    btc = flat_btc(jump_at=T0 + 100, jump=500)
    e = btc_events(btc, T0)[0][0]
    tape = pd.DataFrame({"ts": [e + 2], "outcome": "Down", "side": "SELL", "price": 0.4, "size": [10.0]})
    tr = trades([(e + 2, "SELL", "Down", 0.4, 10, True)])
    assert reaction(tr, {T0: tape}, btc)["reaction_lag_s"] == 2


# ------------------------------------------------------------------ base rate (Type A)

def test_base_rate_first_crossing_and_per_dollar():
    from pmclone import baserate
    mk = {T0: Market("a", T0, "0xa", "1", "2", "Up", 0.05), T0 + 300: Market("b", T0 + 300, "0xb", "1", "2", "Down", 0.05)}
    tapes = {
        # market 1: Up wins; maker buys Up at 0.99 (taker SELL) 20 s before close; an early trade is ignored
        T0: pd.DataFrame({"ts": [T0 + 200, T0 + 280], "outcome": ["Up", "Up"], "side": ["SELL", "SELL"],
                          "price": [0.995, 0.99], "size": [100.0, 100.0]}),
        # market 2: Up trades at 0.995 10 s before close but Down wins (a reversal)
        T0 + 300: pd.DataFrame({"ts": [T0 + 590], "outcome": ["Up"], "side": ["SELL"], "price": [0.995], "size": [10.0]}),
    }
    q = baserate.qualifying_trades(tapes, mk, last_s=30, p_min=0.99)
    assert len(q) == 2 and q["won"].tolist() == [True, False]
    fc = baserate.first_crossing(q, 0.99, "maker")
    assert fc["markets"] == 2 and fc["losses"] == 1 and fc["break_even_price"] == 0.5
    assert fc["return_per_usd"] == pytest.approx(0.5 / 0.99 - 1)
    d = baserate.per_dollar(q, 0.99, 1.0001, "maker", n_boot=50)
    assert d["return_per_usd"] == pytest.approx((100 * 0.01 - 10 * 0.995) / (99 + 9.95))


def test_maker_rebates_tiers_and_fee_equivalent():
    from pmclone.study import maker_rebates, rebate_tier
    assert rebate_tier(1e5) == 0 and rebate_tier(2e5) == 0.03 and rebate_tier(5e6) == 0.10 and rebate_tier(2e7) == 0.15
    tr = trades([(T0 + 10, "BUY", "Up", 0.5, 1000, False), (T0 + 20, "BUY", "Up", 0.99, 1000, False),
                 (T0 + 30, "BUY", "Up", 0.5, 1000, True)])                     # taker fill: no rebate
    r = maker_rebates(tr, T0, T0)
    assert r["maker_fee_equivalent"] == pytest.approx(0.05 * (1000 * 0.25 + 1000 * 0.99 * 0.01))
    assert r["rebate_legacy_pool"] == pytest.approx(0.2 * r["maker_fee_equivalent"])
    assert r["rebate_tier_rate"] == 0 and r["rebate_tiered"] == 0          # far below $200k


def test_official_weekly_deltas_align_to_midnight_and_keep_nulls():
    from pmclone.official import day_after, weekly_deltas

    assert day_after(86400 * 10) == 86400 * 10
    assert day_after(86400 * 10 + 1) == 86400 * 11
    pts = pd.DataFrame({"position_pnl": [0.0, 5.0, 12.0], "maker_rebate": [1.0, None, 3.0]},
                       index=[0, 86400, 172800])
    d = weekly_deltas(pts, [0, 86400, 172800])
    assert d[0]["position_pnl"] == 5.0 and d[1]["position_pnl"] == 7.0
    assert np.isnan(d[0]["maker_rebate"]) and np.isnan(d[1]["maker_rebate"])   # null = not covered, never zero
    assert np.isnan(weekly_deltas(pts, [0, 999])[0]["position_pnl"])           # boundary without a point


# ------------------------------------------------------------------ web app: analyzer, bundle, http

def _prof(**kw):
    base = {"windows": 200, "near_certain_share": 0.1, "near_certain_maker_share": np.nan, "entry_secs_left": 150.0,
            "both_sides_frac": 0.0, "taker_share": 0.2}
    base.update(kw)
    return base


def test_classify_order_and_type_a_split():
    from pmclone.analyzer import classify, min_windows

    assert min_windows(3) == 43 and min_windows(7) == 100
    assert classify(_prof(windows=10), 3)["key"] == "occasional"
    a_mk = classify(_prof(near_certain_share=0.9, near_certain_maker_share=0.8, entry_secs_left=20), 3)
    assert a_mk["key"] == "A_maker" and "+0.84% per $" in a_mk["text"]           # base-rate numbers quoted
    a_tk = classify(_prof(near_certain_share=0.9, near_certain_maker_share=0.1, entry_secs_left=-5), 3)
    assert a_tk["key"] == "A_taker" and "no average edge" in a_tk["text"]
    assert a_tk["evidence"]["median first fill"].startswith("5 s after close")
    assert classify(_prof(entry_secs_left=250, both_sides_frac=0.6), 3)["key"] == "B"
    assert classify(_prof(taker_share=0.9), 3)["key"] == "taker"
    assert classify(_prof(), 3)["key"] == "other_maker"


def test_verdict_thresholds():
    from pmclone.analyzer import verdict

    assert verdict(10, 1, 20)["key"] == "profit"
    assert verdict(-10, -20, -1)["key"] == "loss"
    v = verdict(-5, -20, 3)
    assert v["key"] == "luck" and "slightly down" in v["text"].lower()
    assert verdict(10, 1, 20, windows=10, need=43)["key"] == "luck"             # too few windows: never "beyond luck"
    assert verdict(10, 1, 20, windows=100, need=43, losing_windows=0)["notes"]  # rare-loss caveat


def test_percentiles_against_reference():
    from pmclone.analyzer import percentiles

    ref = pd.DataFrame({"pnl_per_window": np.arange(100.0), "roi": np.arange(100.0) / 100,
                        "windows_per_day": np.arange(100.0)})
    p = percentiles({"pnl_per_window": 49.5, "roi": 2.0, "windows_per_day": np.nan}, ref)
    assert p["pnl_per_window"] == 50 and p["roi"] == 100 and np.isnan(p["windows_per_day"])


def test_quick_profile_sources_add_up():
    from pmclone.analyzer import quick_profile

    mk = {0: Market("s0", 0, "c0", "u", "d", "Up", 0.05), 300: Market("s1", 300, "c1", "u", "d", "Down", 0.05)}
    t = pd.DataFrame({"ts": [280, 290, 590], "window_ts": [0, 0, 300], "side": ["BUY", "BUY", "BUY"],
                      "outcome": ["Up", "Down", "Down"], "price": [0.99, 0.4, 0.97], "size": [100.0, 10.0, 50.0],
                      "taker": [False, True, False]})
    t["usdc"] = t["size"] * t["price"]
    t = analysis.add_fees(t, mk)
    w = analysis.window_pnl(t, mk)
    p = quick_profile(t, w, days=1, n_boot=200)
    assert p["windows"] == 2 and p["entry_secs_left"] == pytest.approx(15)
    for a, b in [("pnl_hedged", "pnl_directional"), ("pnl_typical_bets", "pnl_large_bets"),
                 ("pnl_maker_windows", "pnl_taker_windows")]:
        assert p[a] + p[b] == pytest.approx(p["pnl"])
    assert p["near_certain_share"] == pytest.approx((99 + 48.5) / (99 + 4 + 48.5))


def test_bundled_assets_are_anonymous():
    import gzip
    import re
    from pmclone.insights import INSIGHTS, REFERENCE, load_insights, load_reference

    text = INSIGHTS.read_text() + gzip.open(REFERENCE, "rt").read()
    assert not re.search(r"0x[0-9a-fA-F]{8,}", text)
    ref = load_reference()
    assert set(ref.columns) == {"role", "pnl_per_window", "roi", "windows_per_day", "survivor"}
    assert len(ref) == 3530 and ref["survivor"].sum() == 13
    assert {r["id"] for r in load_insights()["survivors"]} == {f"S{i:02d}" for i in range(1, 14)}


def test_rate_limit_and_cache_prune(tmp_path, monkeypatch):
    import time as _t
    from pmclone import http

    rl = http.RateLimit(50)
    t0 = _t.monotonic()
    for _ in range(6):
        rl.wait()
    assert _t.monotonic() - t0 >= 5 / 50 * 0.9
    monkeypatch.setattr(http, "CACHE_DIR", tmp_path)
    for i in range(5):
        (tmp_path / f"{i}.json").write_text("x" * 1000)
        os.utime(tmp_path / f"{i}.json", (i, i))
    assert http.prune_cache(0.0025) == 3                       # keeps the 2 newest files (2 KB)
    assert sorted(f.name for f in tmp_path.glob("*.json")) == ["3.json", "4.json"]


def test_fan_curves_and_chart(tmp_path):
    from PIL import Image
    from pmclone.fan import N_DAYS, chart, curves

    rows = pd.DataFrame({"id": ["A1", "A1", "A2", "A3", "S"], "survivor_id": [None, None, None, None, "S05"],
                         "day": [0, 2, 1, 4, 0], "pnl": [3.0, -3.0, 2.0, 0.0, 5.0],
                         "volume": [100.0, 100.0, 50.0, 10.0, 100.0]})
    sample, winners = curves(rows)
    assert list(sample.index) == ["A1", "A2"] and list(winners) == ["S05"]   # A3 never moved: dropped
    assert sample.shape[1] == N_DAYS + 1 and (sample[0] == 0).all()
    sd = np.std([3.0, 0, -3.0] + [0.0] * (N_DAYS - 3), ddof=1)
    a1 = sample.loc["A1"]
    assert a1[1] == pytest.approx(3 / sd) and a1[2] == pytest.approx(3 / sd) and a1[3] == 0 and a1[N_DAYS] == 0
    assert winners["S05"][N_DAYS] == pytest.approx(5 / np.std([5.0] + [0.0] * (N_DAYS - 1), ddof=1))
    out = chart(sample, winners, tmp_path / "f.png", 1795121700)
    assert Image.open(out).size == (1200, 1500)
