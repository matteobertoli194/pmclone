"""Maker mode: clone *where* and *when* a market maker quotes.

For a maker, a fill's timestamp is set by whoever hits the order, so the taker
clone (which learns "when to act") breaks down. Instead we learn:

1. a price model      state, side             -> bid price for that side
2. a quoting model    state, side, inventory  -> P(the wallet is quoting)

The quoting model needs negative examples, which fills alone never give. We
infer them from the public tape (symmetric labels): for every slot [t, t+step)
and side, a reference bid is the price model's prediction at t. Only slots
where a taker traded *strictly through* that reference bid are labelled:
  wallet got a maker fill on that side in the slot -> quoting (1)
  wallet got no fill                               -> not quoting (0)
Every other slot is unknown and is not used. Features use only information
strictly before t; only the label looks inside the slot.

The clone then rests bids against each test window's real tape: a bid is filled
when a taker sells into that side strictly below it (`queue="back"`) or at it
too (`queue="touch"`).

Biases to keep in mind: training prices only come from quotes that were filled,
and a "not quoting" label also covers a wallet quoting lower than usual.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.base import clone as clone_estimator
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from .features import FEATURES

Q_COLS = FEATURES + ["is_up", "side_px", "fair_side"]       # price model inputs
INV_COLS = ["inv_same", "inv_other", "spent"]                # inventory before t
C_COLS = Q_COLS + INV_COLS                                   # quoting model inputs
TICK = 0.01


def _side_cols(df: pd.DataFrame, is_up) -> pd.DataFrame:
    """Add side-relative columns. If the frame has positions, inventory is side-relative too."""
    out = df.copy()
    is_up = np.broadcast_to(np.asarray(is_up, dtype=bool), (len(df),))
    out["is_up"] = is_up.astype(float)
    out["side_px"] = np.where(is_up, df["up_px"], 1 - df["up_px"])
    out["fair_side"] = np.where(is_up, df["fair_up"], 1 - df["fair_up"])
    if "pos_up" in df:
        out["inv_same"] = np.where(is_up, df["pos_up"], df["pos_down"])
        out["inv_other"] = np.where(is_up, df["pos_down"], df["pos_up"])
    if "spent" not in out:
        out["spent"] = 0.0
    return out


def quote_rows(trades: pd.DataFrame) -> pd.DataFrame:
    """Maker BUY fills with the features of the side they bought."""
    b = trades[(~trades["taker"]) & (trades["side"] == "BUY")].copy()
    return _side_cols(b, (b["outcome"] == "Up").to_numpy())


def tape_hits(tape: pd.DataFrame):
    """For each taker trade: the price at which it hit resting Up bids / Down bids (NaN if it didn't).

    A taker SELL of Up at p hits Up bids at p; a taker BUY of Down at p is matched
    against Up bids at 1-p (complementary mint). Symmetric for Down.
    """
    ts = tape["ts"].to_numpy()
    outc, side = tape["outcome"].to_numpy(), tape["side"].to_numpy()
    px, sz = tape["price"].to_numpy(dtype=float), tape["size"].to_numpy(dtype=float)
    hit_up = np.where((outc == "Up") & (side == "SELL"), px, np.where((outc == "Down") & (side == "BUY"), 1 - px, np.nan))
    hit_dn = np.where((outc == "Down") & (side == "SELL"), px, np.where((outc == "Up") & (side == "BUY"), 1 - px, np.nan))
    return ts, hit_up, hit_dn, sz


def label_quotes(slots: pd.DataFrame, tapes: dict, fills: pd.DataFrame, step: int) -> np.ndarray:
    """Symmetric quoting labels.

    slots: rows with window_ts, t, is_up, ref_bid (one row per slot and side).
    fills: the wallet's maker BUY fills (window_ts, ts, outcome).
    Returns 1.0 (quoting), 0.0 (not quoting) or NaN (unknown) per row: only slots
    where a taker traded strictly through `ref_bid` on that side during
    [t, t+step) are labelled.
    """
    out = np.full(len(slots), np.nan)
    by_w = {w: g for w, g in fills.groupby("window_ts")}
    pos = np.arange(len(slots))
    for w, idx in pd.Series(pos).groupby(slots["window_ts"].to_numpy()).groups.items():
        tape = tapes.get(w)
        if tape is None or not len(tape):
            continue
        ts, hu, hd, _ = tape_hits(tape)
        f = by_w.get(w)
        f_up = np.sort(f.loc[f.outcome == "Up", "ts"].to_numpy()) if f is not None else np.array([])
        f_dn = np.sort(f.loc[f.outcome == "Down", "ts"].to_numpy()) if f is not None else np.array([])
        idx = np.asarray(idx)
        t = slots["t"].to_numpy()[idx]
        up = slots["is_up"].to_numpy()[idx] > 0.5
        ref = slots["ref_bid"].to_numpy()[idx]
        i0, i1 = np.searchsorted(ts, t, "left"), np.searchsorted(ts, t + step, "left")
        for j in range(len(idx)):
            if np.isnan(ref[j]) or i1[j] <= i0[j]:
                continue
            seg = (hu if up[j] else hd)[i0[j]:i1[j]]
            seg = seg[~np.isnan(seg)]
            if not len(seg) or seg.min() >= ref[j] - 1e-9:
                continue                                   # nobody traded through: unknown
            ff = f_up if up[j] else f_dn
            filled = np.searchsorted(ff, t[j] + step, "left") > np.searchsorted(ff, t[j], "left")
            out[idx[j]] = 1.0 if filled else 0.0
    return out


def _floor_tick(p):
    return np.floor(np.asarray(p, dtype=float) / TICK + 1e-9) * TICK


@dataclass
class QuotePolicy:
    name: str
    model: object | None            # price regressor on Q_COLS; None -> constant offset
    offset: float                   # baseline: bid = side_px - offset
    quote_shares: float             # resting size per side per slot
    budget_usdc: float              # max spend per window
    active: tuple[int, int]         # quoting window in seconds from open [lo, hi)
    clf: object | None = None       # P(quoting) classifier on C_COLS; None -> always quote
    threshold: float = 0.5
    pair_cap: float | None = None   # inventory pair constraint (None = off)

    def bids(self, X: pd.DataFrame) -> np.ndarray:
        p = self.model.predict(X[Q_COLS]) if self.model is not None else X["side_px"].to_numpy() - self.offset
        p = _floor_tick(p)
        return np.where(np.isnan(X["side_px"].to_numpy()), np.nan, np.clip(p, TICK, 0.99))

    def quote_prob(self, X: pd.DataFrame) -> np.ndarray:
        if self.clf is None:
            return np.ones(len(X))
        return self.clf.predict_proba(X[C_COLS])[:, 1]

    def quotes(self, X: pd.DataFrame) -> np.ndarray:
        return self.quote_prob(X) >= self.threshold


def pair_capped(bid_up, bid_dn, sh_up, sh_dn, cost_up, cost_dn, cap):
    """Inventory pair constraint: holding one side at average cost c, bid the
    other side at most cap - c (rounded down to the tick). No inventory: unchanged."""
    bid_up, bid_dn = np.asarray(bid_up, float).copy(), np.asarray(bid_dn, float).copy()
    sh_up, sh_dn = np.asarray(sh_up, float), np.asarray(sh_dn, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        c_up = np.where(sh_up > 0, np.asarray(cost_up) / sh_up, np.nan)
        c_dn = np.where(sh_dn > 0, np.asarray(cost_dn) / sh_dn, np.nan)
    bid_dn = np.where(sh_up > 0, np.minimum(bid_dn, _floor_tick(cap - c_up)), bid_dn)
    bid_up = np.where(sh_dn > 0, np.minimum(bid_up, _floor_tick(cap - c_dn)), bid_up)
    bid_up = np.where(bid_up < TICK, np.nan, bid_up)
    bid_dn = np.where(bid_dn < TICK, np.nan, bid_dn)
    return bid_up, bid_dn


def hedge_split(sh_up, sh_dn, cost_up, cost_dn, pnl):
    """Split PnL into hedged (matched Up+Down pairs, each paying exactly 1) and directional (the rest).

    hedged = min(Up, Down) * (1 - avg cost Up - avg cost Down); directional = pnl - hedged.
    """
    sh_up, sh_dn = np.maximum(np.asarray(sh_up, float), 0), np.maximum(np.asarray(sh_dn, float), 0)
    m = np.minimum(sh_up, sh_dn)
    with np.errstate(divide="ignore", invalid="ignore"):
        avg = np.where(sh_up > 0, np.asarray(cost_up) / sh_up, 0) + np.where(sh_dn > 0, np.asarray(cost_dn) / sh_dn, 0)
    hedged = np.where(m > 0, m * (1 - avg), 0.0)
    return hedged, np.asarray(pnl, float) - hedged


# ------------------------------------------------------------------ training

@dataclass
class MakerTrain:
    policies: dict
    price_model: object
    label_stats: dict
    notes: list
    ref: str = "model"
    ref_offset: float | None = None


def offset_reference(q: pd.DataFrame, quantile: float = 0.75) -> float:
    """A deliberately LOW reference bid: market price of the side minus the wallet's
    `quantile` offset below the market. A taker trading through it means the wallet
    would almost surely have been filled if it was quoting at its usual depth."""
    return float(np.quantile(q["side_px"] - q["price"], quantile))


def _hgb_reg():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.05,
                                         max_leaf_nodes=31, l2_regularization=1.0, random_state=0)


def _sides(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (slot, side) with side-relative columns."""
    return pd.concat([_side_cols(frame, True), _side_cols(frame, False)], ignore_index=True)


def reference_bids(grid: pd.DataFrame, q: pd.DataFrame, model=None, folds: int = 5) -> np.ndarray:
    """Typical bid for each (slot, side). With `model=None`, out-of-fold by window:
    the price model never scores windows whose fills it was trained on."""
    if model is not None:
        return _floor_tick(np.clip(model.predict(grid[Q_COLS]), TICK, 0.99))
    ref = np.full(len(grid), np.nan)
    wins = np.array(sorted(grid["window_ts"].unique()))
    fold_of = {w: i % folds for i, w in enumerate(wins)}
    gf = grid["window_ts"].map(fold_of).to_numpy()
    qf = q["window_ts"].map(fold_of).to_numpy()
    for k in range(folds):
        tr = q[qf != k]
        if len(tr) < 20 or not (gf == k).any():
            continue
        m = _hgb_reg().fit(tr[Q_COLS], tr["price"])
        ref[gf == k] = _floor_tick(np.clip(m.predict(grid.loc[gf == k, Q_COLS]), TICK, 0.99))
    return ref


def labelled_slots(ds: pd.DataFrame, trades: pd.DataFrame, tapes: dict, step: int, active, q: pd.DataFrame,
                   model=None, ref_offset: float | None = None) -> pd.DataFrame:
    """Label (slot, side) rows. Reference bid: the price model (out-of-fold unless `model` is given) or,
    with `ref_offset`, the market price of that side minus a fixed offset (see `offset_reference`)."""
    rel = ds["t"] - ds["window_ts"]
    grid = _sides(ds[(rel >= active[0]) & (rel < active[1])].dropna(subset=["up_px"]))
    if ref_offset is not None:
        grid["ref_bid"] = np.clip(_floor_tick(grid["side_px"].to_numpy() - ref_offset), TICK, 0.99)
    else:
        grid["ref_bid"] = reference_bids(grid, q, model)
    fills = trades[(~trades["taker"]) & (trades["side"] == "BUY")]
    grid["quoting"] = label_quotes(grid, tapes, fills, step)
    return grid[~np.isnan(grid["quoting"])].reset_index(drop=True)


def train(trades_train: pd.DataFrame, win_train: pd.DataFrame, ds_train: pd.DataFrame, tapes: dict,
          step: int = 5, pair_cap: float = 0.97, min_labels: int = 30, ref: str = "model",
          ref_quantile: float = 0.75) -> MakerTrain:
    q = quote_rows(trades_train).dropna(subset=["up_px"])
    if len(q) < 30:
        raise ValueError("not enough maker fills to learn a quoting policy")
    model = _hgb_reg().fit(q[Q_COLS], q["price"])
    offset = float(np.median(q["side_px"] - q["price"]))
    shares = float(q["size"].median())
    traded = win_train[win_train["buy_usdc"] > 0]
    budget = float(traded["buy_usdc"].median()) if len(traded) else shares
    lo, hi = np.percentile(q["rel_t"], [5, 95])
    active = (int(lo), int(hi) + 1)
    common = dict(quote_shares=shares, budget_usdc=budget, active=active)
    notes = []

    # negative examples from the tape -> P(quoting | state, side, inventory)
    ref_offset = offset_reference(q, ref_quantile) if ref == "offset" else None
    lab = labelled_slots(ds_train, trades_train, tapes, step, active, q, ref_offset=ref_offset)
    y = lab["quoting"].to_numpy().astype(int)
    stats = {"labelled": int(len(y)), "quoting": int(y.sum()), "not_quoting": int(len(y) - y.sum()),
             "reference": "price model (out-of-fold)" if ref_offset is None
             else f"market − {ref_offset:.3f} (wallet's {ref_quantile:.0%} offset)"}
    clf, thr = None, 0.5
    if y.sum() >= min_labels and (len(y) - y.sum()) >= min_labels:
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=0)
        oof = cross_val_predict(clone_estimator(clf), lab[C_COLS], y, groups=lab["window_ts"], cv=GroupKFold(5),
                                method="predict_proba")[:, 1]
        thr = float(np.quantile(oof, 1 - y.mean()))   # quote as often as the wallet did on labelled slots
        clf.fit(lab[C_COLS], y)
        stats["threshold"] = thr
    else:
        notes.append(f"Too few labelled slots to learn when the wallet quotes ({stats}); v2 quotes always.")

    v1 = QuotePolicy("clone_v1", model, offset, **common)
    v2 = replace(v1, name="clone", clf=clf, threshold=thr)
    return MakerTrain({
        "baseline": QuotePolicy("baseline", None, offset, **common),
        "clone_v1": v1,
        "clone": v2,
        "clone_pair": replace(v2, name="clone_pair", pair_cap=pair_cap),
    }, model, stats, notes, ref=ref, ref_offset=ref_offset)


# ------------------------------------------------------------------ simulation

def simulate(policy: QuotePolicy, ds: pd.DataFrame, tapes: dict, step: int = 5, queue: str = "back") -> pd.DataFrame:
    """Rest bids on both sides every slot, against the real tape, with the clone's OWN inventory as state."""
    ds = ds.sort_values(["window_ts", "t"])
    windows = ds["window_ts"].unique()
    wi = {w: i for i, w in enumerate(windows)}
    n = len(windows)
    sh_up, sh_dn, cost_up, cost_dn, spend, fills = (np.zeros(n) for _ in range(6))
    winners = ds.groupby("window_ts")["winner"].first().reindex(windows).to_numpy()
    rel = ds["t"] - ds["window_ts"]
    act = ds[(rel >= policy.active[0]) & (rel < policy.active[1])].copy()
    act["k"] = act.groupby("window_ts").cumcount()
    tp = {w: tape_hits(tapes[w]) for w in windows if tapes.get(w) is not None and len(tapes[w])}

    for _, rows in act.groupby("k", sort=True):
        idx = rows["window_ts"].map(wi).to_numpy()
        base = rows.assign(pos_up=sh_up[idx], pos_down=sh_dn[idx], spent=spend[idx])
        up, dn = _side_cols(base, True), _side_cols(base, False)
        b_up, b_dn = policy.bids(up), policy.bids(dn)
        b_up = np.where(policy.quotes(up), b_up, np.nan)
        b_dn = np.where(policy.quotes(dn), b_dn, np.nan)
        if policy.pair_cap is not None:
            b_up, b_dn = pair_capped(b_up, b_dn, sh_up[idx], sh_dn[idx], cost_up[idx], cost_dn[idx], policy.pair_cap)
        tt = rows["t"].to_numpy()
        for j, i in enumerate(idx):
            w = windows[i]
            if w not in tp or spend[i] >= policy.budget_usdc:
                continue
            ts, hu, hd, sz = tp[w]
            i0, i1 = np.searchsorted(ts, tt[j], "left"), np.searchsorted(ts, tt[j] + step, "left")
            if i1 <= i0:
                continue
            for bid, hits, is_up in ((b_up[j], hu, True), (b_dn[j], hd, False)):
                if np.isnan(bid):
                    continue
                h = hits[i0:i1]
                ok = (h < bid - 1e-9) if queue == "back" else (h <= bid + 1e-9)
                avail = sz[i0:i1][ok].sum()
                n_sh = min(policy.quote_shares, avail, (policy.budget_usdc - spend[i]) / bid)
                if n_sh <= 0:
                    continue
                spend[i] += n_sh * bid
                fills[i] += 1
                if is_up:
                    sh_up[i] += n_sh
                    cost_up[i] += n_sh * bid
                else:
                    sh_dn[i] += n_sh
                    cost_dn[i] += n_sh * bid
    payout = np.where(winners == "Up", sh_up, np.where(winners == "Down", sh_dn, 0.0))
    pnl = payout - spend
    hedged, directional = hedge_split(sh_up, sh_dn, cost_up, cost_dn, pnl)
    return pd.DataFrame({"window_ts": windows, "clone_pnl": pnl, "clone_spend": spend, "clone_volume": spend,
                         "clone_up": sh_up, "clone_down": sh_dn, "clone_cost_up": cost_up, "clone_cost_down": cost_dn,
                         "clone_actions": fills, "clone_hedged": hedged, "clone_directional": directional,
                         "winner": winners}).set_index("window_ts")


# ------------------------------------------------------------------ evaluation

def window_frame(policy: QuotePolicy, test_trades: pd.DataFrame, sim: pd.DataFrame, real_win: pd.DataFrame,
                 test_labels: pd.DataFrame) -> pd.DataFrame:
    """Per-window metrics. Price error and quote decisions are open-loop: the
    policy is scored in the exact state (and wallet inventory) of each real
    test fill / labelled test slot."""
    f = pd.DataFrame(index=sim.index)

    q = quote_rows(test_trades).dropna(subset=["up_px"])
    err = np.abs(policy.bids(q) - q["price"].to_numpy())
    g = pd.DataFrame({"w": q["window_ts"].to_numpy(), "err": err}).groupby("w")["err"].agg(["sum", "count"])
    f["err_sum"] = g["sum"].reindex(f.index).fillna(0).to_numpy()
    f["err_n"] = g["count"].reindex(f.index).fillna(0).to_numpy()

    if len(test_labels):
        y = test_labels["quoting"].to_numpy() > 0.5
        p = policy.quotes(test_labels)
        c = pd.DataFrame({"w": test_labels["window_ts"].to_numpy(), "tp": y & p, "fp": ~y & p, "fn": y & ~p,
                          "tn": ~y & ~p}).groupby("w").sum()
        for k in ("tp", "fp", "fn", "tn"):
            f[f"q_{k}"] = c[k].reindex(f.index).fillna(0).to_numpy()
    else:
        for k in ("tp", "fp", "fn", "tn"):
            f[f"q_{k}"] = 0.0

    real = real_win.reindex(sim.index)
    f["traded_real"] = real["n_fills"].fillna(0).to_numpy() > 0
    f["traded_clone"] = sim["clone_actions"].to_numpy() > 0
    net_r = (real["shares_up"] - real["shares_down"]).fillna(0).to_numpy()
    net_c = (sim["clone_up"] - sim["clone_down"]).to_numpy()
    m = f["traded_real"].to_numpy() & f["traded_clone"].to_numpy() & (net_r != 0) & (net_c != 0)
    f["dir_ok"] = np.where(m, (np.sign(net_r) == np.sign(net_c)).astype(float), np.nan)
    f["pnl_real"] = real["pnl"].fillna(0).to_numpy()
    f["pnl_clone"] = sim["clone_pnl"].to_numpy()
    f["hedged_real"] = real["pnl_hedged"].fillna(0).to_numpy()
    f["hedged_clone"] = sim["clone_hedged"].to_numpy()
    f["vol_real"] = real["volume_usdc"].fillna(0).to_numpy()
    f["vol_clone"] = sim["clone_volume"].to_numpy()
    return f


METRICS = ["price_mae", "quote_f1", "quote_acc", "window_f1", "direction_agreement", "windows_traded",
           "volume", "volume_ratio", "windows_ratio", "pnl", "pnl_hedged", "pnl_directional", "pnl_corr"]


def _metrics(a: dict, idx=None) -> dict:
    from .clone import _activity

    s = (lambda k: a[k]) if idx is None else (lambda k: a[k][idx])
    tr, tc = s("traded_real"), s("traded_clone")
    tp = (tr & tc).sum()
    p = tp / max(tc.sum(), 1)
    r = tp / max(tr.sum(), 1)
    qtp, qfp, qfn, qtn = s("q_tp").sum(), s("q_fp").sum(), s("q_fn").sum(), s("q_tn").sum()
    qn = qtp + qfp + qfn + qtn
    d = s("dir_ok")
    pr, pc = s("pnl_real"), s("pnl_clone")
    hr, hc = s("hedged_real"), s("hedged_clone")
    return {
        "price_mae": s("err_sum").sum() / max(s("err_n").sum(), 1),
        "quote_f1": 2 * qtp / (2 * qtp + qfp + qfn) if (2 * qtp + qfp + qfn) > 0 else np.nan,
        "quote_acc": (qtp + qtn) / qn if qn else np.nan,
        "quote_rate_real": (qtp + qfn) / qn if qn else np.nan,
        "window_f1": 2 * p * r / (p + r) if p + r > 0 else 0.0,
        "direction_agreement": np.nanmean(d) if (~np.isnan(d)).any() else np.nan,
        "windows_traded": float(tc.sum()),
        "pnl": float(pc.sum()),
        "pnl_hedged": float(hc.sum()),
        "pnl_directional": float((pc - hc).sum()),
        "pnl_corr": float(np.corrcoef(pr, pc)[0, 1]) if pr.std() > 0 and pc.std() > 0 else np.nan,
        "pnl_real": float(pr.sum()),
        "pnl_hedged_real": float(hr.sum()),
        "pnl_directional_real": float((pr - hr).sum()),
        **_activity(s),
    }


def compare(frames: dict, n_boot: int = 1000, seed: int = 0, passive_windows: float = 0.5,
            passive_volume: float = 0.25, label_stats: dict | None = None) -> dict:
    from .clone import _ci, _sig, bootstrap

    n, point, col = bootstrap(frames, _metrics, n_boot, seed)
    out = {"mode": "maker", "n_windows": n, "policies": {}, "diff": {}, "label_stats": label_stats or {},
           "passive_thresholds": {"windows": passive_windows, "volume": passive_volume}}
    for k in frames:
        out["policies"][k] = {m: (point[k][m], *_ci(col(k, m))) for m in METRICS}
    ref = "clone"
    out["real"] = {"pnl": (point[ref]["pnl_real"], *_ci(col(ref, "pnl_real"))),
                   "pnl_hedged": (point[ref]["pnl_hedged_real"], *_ci(col(ref, "pnl_hedged_real"))),
                   "pnl_directional": (point[ref]["pnl_directional_real"], *_ci(col(ref, "pnl_directional_real"))),
                   "volume": point[ref]["volume_real"],
                   "windows_traded": float(frames[ref]["traded_real"].sum())}

    def diff(a, b, metrics):
        return {m: (point[a][m] - point[b][m], *_ci(col(a, m) - col(b, m))) for m in metrics}

    pm = ("price_mae", "quote_f1", "window_f1", "pnl", "pnl_hedged", "pnl_directional", "volume")
    out["diff"]["clone-baseline"] = diff("clone", "baseline", pm)
    out["diff"]["clone-clone_v1"] = diff("clone", "clone_v1", pm)
    if "clone_pair" in frames:
        out["diff"]["clone_pair-clone"] = diff("clone_pair", "clone", pm)
    for k in ("clone", "clone_pair"):
        if k in frames:
            out["diff"][f"{k}-real"] = {"pnl": (point[k]["pnl"] - point[k]["pnl_real"],
                                                *_ci(col(k, "pnl") - col(k, "pnl_real")))}

    v = []
    d = out["diff"]["clone-baseline"]["price_mae"]
    mae_c, mae_b = point["clone"]["price_mae"], point["baseline"]["price_mae"]
    if _sig(d) < 0:
        v.append(f"Quote prices: the price model predicts the wallet's fill prices better than a constant offset "
                 f"(mean error {mae_c:.3f} vs {mae_b:.3f}, significant).")
    elif _sig(d) > 0:
        v.append(f"Quote prices: the price model is WORSE than a constant offset ({mae_c:.3f} vs {mae_b:.3f}).")
    else:
        v.append(f"Quote prices: no significant gain over a constant offset (mean error {mae_c:.3f}); "
                 "the wallet quotes at a roughly fixed distance from the market.")
    d = out["diff"]["clone-clone_v1"]["quote_f1"]
    if not np.isnan(d[0]):
        rate = point["clone"]["quote_rate_real"]
        v.append(f"When to quote: on labelled test slots the quoting model reaches F1 {point['clone']['quote_f1']:.2f} "
                 f"vs {point['clone_v1']['quote_f1']:.2f} for always quoting"
                 + (" (significant)" if _sig(d) != 0 else " (not significant)")
                 + f". Its accuracy ({point['clone']['quote_acc']:.0%}) is not informative: the wallet was filled in only "
                 f"{rate:.1%} of labelled slots, so always predicting 'not quoting' would score {1 - rate:.0%}.")
    d = out["diff"]["clone-clone_v1"]["pnl"]
    v.append(f"Negative examples change clone PnL by {d[0]:+.2f}$ [{d[1]:+.2f}, {d[2]:+.2f}] "
             f"({point['clone_v1']['pnl']:+.2f}$ → {point['clone']['pnl']:+.2f}$)"
             + (", significant." if _sig(d) != 0 else ", not significant."))
    if "clone_pair" in frames:
        d = out["diff"]["clone_pair-clone"]["pnl"]
        v.append(f"Inventory pair cap: PnL {point['clone']['pnl']:+.2f}$ → {point['clone_pair']['pnl']:+.2f}$ "
                 f"({d[0]:+.2f}$ [{d[1]:+.2f}, {d[2]:+.2f}]"
                 + (", significant)." if _sig(d) != 0 else ", not significant)."))
    r = out["real"]
    v.append(f"Where the money comes from — wallet: hedged {r['pnl_hedged'][0]:+.2f}$, directional "
             f"{r['pnl_directional'][0]:+.2f}$; clone: hedged {point['clone']['pnl_hedged']:+.2f}$, directional "
             f"{point['clone']['pnl_directional']:+.2f}$.")
    best = "clone_pair" if "clone_pair" in frames and point["clone_pair"]["pnl"] > point["clone"]["pnl"] else "clone"
    v += _pnl_verdict(out, n, key=best)
    out["verdict"] = v
    return out


def _pnl_verdict(out: dict, n: int, key: str = "clone") -> list[str]:
    from .clone import _sig, activity_warning

    v = []
    real = out["real"]["pnl"]
    if _sig(real) == 0:
        v.append(f"Wallet profit: {real[0]:+.2f}$ over {n} windows, but the interval [{real[1]:+.2f}, {real[2]:+.2f}] "
                 "includes zero: not distinguishable from luck in this period.")
    else:
        v.append(f"Wallet profit: {real[0]:+.2f}$ [{real[1]:+.2f}, {real[2]:+.2f}], "
                 f"significantly {'positive' if real[0] > 0 else 'negative'}.")
    th = out.get("passive_thresholds", {"windows": 0.5, "volume": 0.25})
    warn = activity_warning(out["policies"][key], out["real"], th["windows"], th["volume"])
    d = out["diff"][f"{key}-real"]["pnl"]
    who = "The clone" if key == "clone" else f"The best clone ({key})"
    if warn:
        v.append(warn)
    elif _sig(d) == 0:
        v.append(f"{who}'s PnL is compatible with the wallet's (difference {d[0]:+.2f}$, interval [{d[1]:+.2f}, {d[2]:+.2f}]).")
    if _sig(d) != 0:
        v.append(f"{who} earns significantly {'more' if d[0] > 0 else 'less'} than the wallet "
                 f"({d[0]:+.2f}$, [{d[1]:+.2f}, {d[2]:+.2f}]): "
                 + ("likely the simulated execution." if d[0] < 0 else "suspicious, check the execution assumptions."))
    if n < 300:
        v.append(f"Only {n} test windows: intervals are wide, use more days for solid conclusions.")
    return v
