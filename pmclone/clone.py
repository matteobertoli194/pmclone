"""Level 3-4: learn a wallet's decision policy and replay it on unseen windows.

The policy is a function  state -> action  evaluated every `step` seconds:
  state  = market features (see features.FEATURES) + the clone's own position
  action = NONE | BUY_Up | BUY_Down | SELL_Up | SELL_Down
Labels come from what the wallet actually did in each [t, t+step) slot.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.base import clone as clone_estimator
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

from .btc import BtcSeries
from .features import FEATURES, window_features
from .polymarket import WINDOW, Market, taker_fee

POS_FEATURES = ["pos_up", "pos_down", "n_actions"]
X_COLS = FEATURES + POS_FEATURES
# feature-set variants for the policy, chosen per wallet on a validation split of the training windows
VARIANTS = {
    "current": X_COLS,                                   # market + position + action count
    "no_count": FEATURES + ["pos_up", "pos_down"],       # (a) drop the action count, keep position
    "market_only": list(FEATURES),                       # (b) drop position and action count
}
VAL_FRAC = 0.2       # last 20% of training windows (chronological) used to choose the variant
MIN_VAL_WINDOWS = 20
ACTIONS = ["BUY_Up", "BUY_Down", "SELL_Up", "SELL_Down"]
NONE = "NONE"
# Execution prices: size-weighted price paid by real takers doing the same action in [t, t+step).
# They look inside the slot, so they are NEVER model features (not in X_COLS or any variant):
# the simulator uses them only to price the clone's own fills.
EXEC_COLS = {a: f"exec_{a}" for a in ACTIONS}


def build_dataset(trades: pd.DataFrame, markets: dict[int, Market], tapes: dict, btc: BtcSeries,
                  step: int = 5, pre: int = 60) -> pd.DataFrame:
    """One row per (window, decision time) with features and the wallet's action."""
    by_w = {w: g for w, g in trades.groupby("window_ts")}
    rows = []
    for w, m in sorted(markets.items()):
        if m.winner is None:
            continue
        times = np.arange(w - pre, w + WINDOW, step)
        f = window_features(w, times, btc, tapes.get(w))
        g = by_w.get(w)
        label = np.full(len(times), NONE, dtype=object)
        label_usdc = np.zeros(len(times))
        pos_up = np.zeros(len(times))
        pos_down = np.zeros(len(times))
        n_act = np.zeros(len(times))
        spent = np.zeros(len(times))
        if g is not None:
            slot = (g["ts"].to_numpy() - (w - pre)) // step
            act = (g["side"] + "_" + g["outcome"]).to_numpy()
            usdc = g["usdc"].to_numpy()
            d_up, d_down = g["d_up"].to_numpy(), g["d_down"].to_numpy()
            buy_usdc = np.where(g["side"].to_numpy() == "BUY", usdc, 0.0)
            for k in range(len(times)):
                before = slot < k
                pos_up[k] = d_up[before].sum()
                pos_down[k] = d_down[before].sum()
                n_act[k] = len(np.unique(slot[before]))
                spent[k] = buy_usdc[before].sum()
                here = slot == k
                if here.any():
                    s = pd.Series(usdc[here]).groupby(act[here]).sum()
                    label[k] = s.idxmax()
                    label_usdc[k] = s.max()
        f["pos_up"], f["pos_down"], f["n_actions"], f["spent"] = pos_up, pos_down, n_act, spent
        f["label"], f["label_usdc"] = label, label_usdc
        for a, col in EXEC_COLS.items():
            f[col] = np.nan
        tape = tapes.get(w)
        if tape is not None and len(tape):
            tp = tape[(tape["ts"] >= times[0]) & (tape["ts"] < times[-1] + step)]
            if len(tp):
                k = ((tp["ts"].to_numpy() - times[0]) // step).astype(int)
                act = (tp["side"] + "_" + tp["outcome"]).to_numpy()
                g = pd.DataFrame({"k": k, "a": act, "pv": tp["price"].to_numpy() * tp["size"].to_numpy(),
                                  "v": tp["size"].to_numpy()}).groupby(["k", "a"])[["pv", "v"]].sum()
                vwap = (g["pv"] / g["v"]).unstack("a")
                for a, col in EXEC_COLS.items():
                    if a in vwap:
                        f[col] = vwap[a].reindex(range(len(times))).to_numpy()
        f["winner"] = m.winner
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def _size_X(X: pd.DataFrame, actions, cols=None) -> pd.DataFrame:
    Z = X[list(cols or X_COLS)].copy()
    a = np.asarray(actions, dtype=object)
    for act in ACTIONS:
        Z[f"is_{act}"] = (a == act).astype(float)
    return Z


@dataclass
class SizeModel:
    """USDC per action conditional on state and action.

    Fitted on log(USDC) so a few huge bets don't dominate the loss; the
    back-transform exp(prediction) estimates the conditional *median*, which
    would systematically under-size, so it is multiplied by Duan's smearing
    factor mean(exp(out-of-fold residual)). Predictions are clipped to the
    range of sizes seen in training (no extrapolation to bets never made).
    """
    model: object | None
    smear: float
    lo: float
    hi: float
    median: dict
    cols: list = field(default_factory=lambda: list(X_COLS))   # same feature set as the decision policy

    def predict(self, X: pd.DataFrame, actions) -> np.ndarray:
        actions = np.asarray(actions, dtype=object)
        med = np.array([self.median.get(a, 0.0) for a in actions], dtype=float)
        if self.model is None or not len(actions):
            return med
        p = np.exp(self.model.predict(_size_X(X, actions, self.cols))) * self.smear
        return np.clip(p, self.lo, self.hi)


def fit_size_model(acts: pd.DataFrame, min_actions: int = 30, cols: list | None = None) -> SizeModel:
    """`acts`: dataset rows where the wallet acted (label != NONE, label_usdc > 0).
    `cols`: state features, normally the decision policy's own feature set."""
    cols = list(cols or X_COLS)
    acts = acts[acts["label_usdc"] > 0]
    median = acts.groupby("label")["label_usdc"].median().to_dict()
    if len(acts) < min_actions:
        return SizeModel(None, 1.0, 0.0, np.inf, median, cols)
    Z, y = _size_X(acts, acts["label"], cols), np.log(acts["label_usdc"].to_numpy())
    reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                        l2_regularization=1.0, min_samples_leaf=10, random_state=0)
    if acts["window_ts"].nunique() >= 5:
        oof = cross_val_predict(clone_estimator(reg), Z, y, groups=acts["window_ts"], cv=GroupKFold(5))
        smear = float(np.mean(np.exp(y - oof)))
    else:
        smear = 1.0
    reg.fit(Z, y)
    usdc = acts["label_usdc"].to_numpy()
    return SizeModel(reg, smear, float(usdc.min()), float(usdc.max()), median, cols)


BUY_CAP_Q = 0.95


def window_buy_cap(ds: pd.DataFrame, q: float = BUY_CAP_Q) -> float | None:
    """q-quantile of the wallet's total buys (USDC) per window, over training windows where it bought.

    `spent` counts buys strictly before each slot, so spent + the slot's own buy, maxed over the
    window, is the window total."""
    buy_here = np.where(ds["label"].astype(str).str.startswith("BUY"), ds["label_usdc"], 0.0)
    tot = pd.Series(ds["spent"].to_numpy() + buy_here).groupby(ds["window_ts"].to_numpy()).max()
    tot = tot[tot > 0]
    return float(tot.quantile(q)) if len(tot) else None


@dataclass
class ModelPolicy:
    """Any sklearn classifier over X_COLS + a threshold on P(act)."""
    name: str
    model: object
    threshold: float
    size_usdc: dict
    classes: list
    sizer: SizeModel | None = None   # None -> fixed median size per action
    cols: list = field(default_factory=lambda: list(X_COLS))
    buy_cap: float | None = None     # max total buys (USDC) per window; None -> uncapped

    def sizes(self, X: pd.DataFrame, actions) -> np.ndarray:
        if self.sizer is not None:
            return self.sizer.predict(X, actions)
        return np.array([self.size_usdc.get(a, 0.0) for a in actions], dtype=float)

    def decide(self, X: pd.DataFrame) -> np.ndarray:
        P = self.model.predict_proba(X[self.cols])
        ci = {c: i for i, c in enumerate(self.classes)}
        p_none = P[:, ci[NONE]] if NONE in ci else np.zeros(len(X))
        act_cols = [c for c in self.classes if c != NONE]
        if not act_cols:
            return np.full(len(X), NONE, dtype=object)
        A = P[:, [ci[c] for c in act_cols]]
        best = np.array(act_cols, dtype=object)[A.argmax(1)]
        return np.where(1 - p_none >= self.threshold, best, NONE)


@dataclass
class FavoritePolicy:
    """Naive baseline: once per window, at the wallet's typical entry time,
    buy whichever side the market currently favours, with the wallet's typical size."""
    name: str
    entry_secs_left: int
    step: int
    size_usdc: dict

    def decide(self, X: pd.DataFrame) -> np.ndarray:
        sl = X["secs_left"].to_numpy()
        hit = (sl <= self.entry_secs_left) & (sl > self.entry_secs_left - self.step) & (X["n_actions"].to_numpy() == 0)
        up = X["up_px"].to_numpy()
        side = np.where(up >= 0.5, "BUY_Up", "BUY_Down")
        return np.where(hit & ~np.isnan(up), side, NONE).astype(object)

    def sizes(self, X: pd.DataFrame, actions) -> np.ndarray:
        return np.array([self.size_usdc.get(a, 0.0) for a in actions], dtype=float)


def _calibrated(name: str, model, ds: pd.DataFrame, size: dict, cols: list | None = None) -> ModelPolicy:
    """Fit `model` and pick the threshold so the policy acts as often as the wallet.

    Out-of-fold probabilities (grouped by window) are used: in-sample ones are
    over-confident and would make the clone too passive on new data.
    """
    cols = list(cols or X_COLS)
    X, y = ds[cols], ds["label"].to_numpy()
    model.fit(X, y)
    classes = list(model.classes_)
    act_rate = (y != NONE).mean()
    if NONE in classes and ds["window_ts"].nunique() >= 10:
        oof = cross_val_predict(clone_estimator(model), X, y, groups=ds["window_ts"], cv=GroupKFold(5),
                                method="predict_proba")
        p_none = oof[:, classes.index(NONE)]
    else:
        p_none = model.predict_proba(X)[:, classes.index(NONE)] if NONE in classes else np.zeros(len(X))
    threshold = float(np.quantile(1 - p_none, 1 - act_rate)) if 0 < act_rate < 1 else 0.5
    return ModelPolicy(name, model, threshold, size, classes, cols=cols)


@dataclass
class TrainResult:
    policies: dict            # name -> policy; "clone" is the main one
    rules_when: str = ""
    rules_side: str = ""
    importance: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    variant: str = "current"
    val_f1: dict = field(default_factory=dict)   # variant -> closed-loop F1 on the validation windows

    @property
    def size_usdc(self):
        return self.policies["clone"].size_usdc


MIN_CLASS_COUNT = 5  # actions seen fewer times than this in training are too rare to learn


def drop_rare_actions(ds: pd.DataFrame, min_count: int = MIN_CLASS_COUNT) -> tuple[pd.DataFrame, list[str]]:
    """Relabel action types with fewer than `min_count` training examples as NONE.

    One or two examples can't be learned, and they break stratified splits inside
    the classifier (e.g. a wallet that sold Down once in a week)."""
    counts = ds["label"].value_counts()
    rare = [a for a, n in counts.items() if a != NONE and n < min_count]
    if not rare:
        return ds, []
    ds = ds.copy()
    ds.loc[ds["label"].isin(rare), ["label", "label_usdc"]] = [NONE, 0.0]
    return ds, [f"Ignored action types too rare to learn (< {min_count} training examples): "
                + ", ".join(f"{a} ({counts[a]})" for a in rare) + "."]


def _hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def closed_loop_f1(ds: pd.DataFrame, sim_log: pd.DataFrame) -> float:
    """Action F1 (±1 slot) of a simulated clone's own actions vs the wallet's labels in `ds`."""
    t = ds.sort_values(["window_ts", "t"])
    ar = t["label"].to_numpy() != NONE
    ac = closed_loop_flags(t, sim_log)

    def near(flags):
        return (pd.Series(flags.astype(float), index=t.index).groupby(t["window_ts"].to_numpy())
                .transform(lambda s: s.rolling(3, center=True, min_periods=1).max()).to_numpy() > 0)

    p = (ac & near(ar)).sum() / max(ac.sum(), 1)
    r = (ar & near(ac)).sum() / max(ar.sum(), 1)
    return float(2 * p * r / (p + r)) if p + r > 0 else 0.0


def choose_variant(ds: pd.DataFrame, min_actions: int = 30, val_frac: float = VAL_FRAC,
                   variants: dict = VARIANTS) -> tuple[str, dict]:
    """Pick the feature set by closed-loop F1 on the last `val_frac` of the TRAINING windows.

    Each variant is fitted on the earlier training windows only and simulated on the
    later ones trading on its own position; the test set is never touched. Ties keep
    the earlier (current) variant.
    """
    wins = np.sort(ds["window_ts"].unique())
    n_val = int(round(len(wins) * val_frac))
    if n_val < MIN_VAL_WINDOWS or len(wins) - n_val < MIN_VAL_WINDOWS:
        return "current", {}
    cut = wins[-n_val]
    fit, val = ds[ds["window_ts"] < cut], ds[ds["window_ts"] >= cut]
    fit, _ = drop_rare_actions(fit)
    acts = fit[fit.label != NONE]
    if acts.empty or (val.label != NONE).sum() == 0:
        return "current", {}
    size = acts.groupby("label")["label_usdc"].median().to_dict()
    cap = window_buy_cap(fit)
    scores = {}
    for name, cols in variants.items():
        sizer = fit_size_model(acts, min_actions, cols)
        pol = _calibrated(name, _hgb(), fit, size, cols)
        pol = replace(pol, sizer=sizer if sizer.model is not None else None, buy_cap=cap)
        _, log = simulate(pol, val)
        scores[name] = closed_loop_f1(val, log)
    best = max(scores, key=lambda k: scores[k])   # max keeps the first on ties
    return best, scores


def train(ds: pd.DataFrame, step: int = 5, min_actions: int = 30, select: bool = True) -> TrainResult:
    variant, val_f1 = choose_variant(ds, min_actions) if select else ("current", {})
    cols = VARIANTS[variant]
    ds, notes = drop_rare_actions(ds)
    if val_f1:
        notes.append("Feature set chosen on the last 20% of training windows (closed-loop F1): "
                     + ", ".join(f"{k} {v:.2f}" for k, v in val_f1.items()) + f" -> {variant}.")
    X, y = ds[cols], ds["label"].to_numpy()
    acts = ds[ds.label != NONE]
    size = acts.groupby("label")["label_usdc"].median().to_dict()
    leaf = max(20, len(ds) // 300)

    clone_median = _calibrated("clone_median", _hgb(), ds, size, cols)
    sizer = fit_size_model(acts, min_actions, cols)
    cap = window_buy_cap(ds)
    if cap is not None:
        notes.append(f"Clone buys capped at {cap:,.2f}$ per window (95th percentile of the wallet's "
                     "training windows).")
    # same decisions, conditional size (falls back to the median below min_actions), capped buys per window
    clone = replace(clone_median, name="clone", sizer=sizer if sizer.model is not None else None, buy_cap=cap)
    rules = _calibrated("rules", DecisionTreeClassifier(max_depth=4, min_samples_leaf=leaf, random_state=0), ds, size, cols)

    # baseline: typical first-entry time of the wallet, snapped to the decision grid
    first = acts.groupby("window_ts")["secs_left"].max()
    entry = int(round(first.median() / step) * step) if len(first) else 60
    buy_sizes = acts.loc[acts.label.str.startswith("BUY"), "label_usdc"]
    b_size = float(buy_sizes.median()) if len(buy_sizes) else 1.0
    baseline = FavoritePolicy("baseline", entry, step, {"BUY_Up": b_size, "BUY_Down": b_size})

    # readable approximations of the policy
    t_when = DecisionTreeClassifier(max_depth=4, min_samples_leaf=leaf, class_weight="balanced", random_state=0)
    t_when.fit(X, np.where(y == NONE, "wait", "act"))
    rules_side = ""
    if acts["label"].nunique() > 1:
        t_side = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(10, len(acts) // 100), random_state=0)
        t_side.fit(acts[cols], acts["label"])
        rules_side = export_text(t_side, feature_names=cols, decimals=3, show_weights=False)
    imp = dict(sorted(zip(cols, t_when.feature_importances_), key=lambda kv: -kv[1]))
    return TrainResult({"clone": clone, "clone_median": clone_median, "rules": rules, "baseline": baseline},
                       rules_when=export_text(t_when, feature_names=cols, decimals=3),
                       rules_side=rules_side, importance=imp, notes=notes, variant=variant, val_f1=val_f1)


def simulate(policy, ds: pd.DataFrame, fill: str = "taker", slippage: float = 0.01,
             fee_rate: float = 0.05, exec_price: str = "tape") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the clone on the windows in `ds`, using its OWN position as state.

    fill="taker", exec_price="tape" (default): the clone pays what real takers paid for the same
                  action (side and outcome) in the same 5 s slot, plus the taker fee. If nobody
                  traded that way in the slot, the order does not fill.
    fill="taker", exec_price="last": pays last traded price + slippage (optimistic: when the
                  last price is stale the clone trades at a price that is no longer there).
    fill="maker": assumes a resting order fills at the last traded price, no fee
                  (optimistic: queue position and adverse selection are ignored).
    """
    ds = ds.sort_values(["window_ts", "t"]).reset_index(drop=True)
    ds["k"] = ds.groupby("window_ts").cumcount()
    windows = ds["window_ts"].unique()
    wi = {w: i for i, w in enumerate(windows)}
    n = len(windows)
    pos_up, pos_down, cash, fees, n_act, vol, bought = (np.zeros(n) for _ in range(7))
    cap = getattr(policy, "buy_cap", None)
    log = []
    slip = slippage if fill == "taker" else 0.0
    tape_px = fill == "taker" and exec_price == "tape"
    if tape_px and not set(EXEC_COLS.values()) <= set(ds.columns):
        raise ValueError("exec_price='tape' needs the exec_* columns from build_dataset")
    for k, step_rows in ds.groupby("k", sort=True):
        idx = step_rows["window_ts"].map(wi).to_numpy()
        X = step_rows.copy()
        X["pos_up"], X["pos_down"], X["n_actions"] = pos_up[idx], pos_down[idx], n_act[idx]
        acts = policy.decide(X)
        acted = acts != NONE
        size_vec = np.zeros(len(acts))
        if acted.any():
            size_vec[acted] = policy.sizes(X[acted], acts[acted])
        for row_i, (a, i) in enumerate(zip(acts, idx)):
            if a == NONE:
                continue
            up = X["up_px"].iat[row_i]
            if np.isnan(up):
                continue
            side, outcome = a.split("_")
            if tape_px:
                px = X[EXEC_COLS[a]].iat[row_i]
                if np.isnan(px):
                    continue            # nobody traded this way in the slot: no fill
                px = float(np.clip(px, 0.01, 0.99))
            else:
                mkt = up if outcome == "Up" else 1 - up
                px = float(np.clip(mkt + (slip if side == "BUY" else -slip), 0.01, 0.99))
            usdc = size_vec[row_i]
            if side == "BUY" and cap is not None:
                usdc = min(usdc, cap - bought[i])
                if usdc <= 1e-9:
                    continue
            shares = usdc / px
            held = pos_up if outcome == "Up" else pos_down
            if side == "SELL":
                shares = min(shares, max(held[i], 0.0))
                if shares <= 0:
                    continue
            fee = taker_fee(shares, px, fee_rate) if fill == "taker" else 0.0
            sign = -1 if side == "BUY" else 1
            cash[i] += sign * shares * px - fee
            fees[i] += fee
            held[i] -= sign * shares
            if side == "BUY":
                bought[i] += shares * px
            n_act[i] += 1
            vol[i] += shares * px
            log.append({"window_ts": windows[i], "t": X["t"].iat[row_i], "action": a, "price": px,
                        "shares": shares, "usdc": shares * px, "fee": fee})
    winners = ds.groupby("window_ts")["winner"].first().reindex(windows).to_numpy()
    payout = np.where(winners == "Up", pos_up, np.where(winners == "Down", pos_down, 0.0))
    res = pd.DataFrame({"window_ts": windows, "clone_pnl": cash + payout, "clone_fees": fees,
                        "clone_up": pos_up, "clone_down": pos_down, "clone_actions": n_act,
                        "clone_volume": vol, "winner": winners}).set_index("window_ts")
    return res, pd.DataFrame(log, columns=["window_ts", "t", "action", "price", "shares", "usdc", "fee"])


def closed_loop_flags(t: pd.DataFrame, sim_log: pd.DataFrame) -> np.ndarray:
    """True at the slots of `t` where the simulated clone (own position) actually acted."""
    if sim_log is None or not len(sim_log):
        return np.zeros(len(t), dtype=bool)
    acted = pd.MultiIndex.from_frame(sim_log[["window_ts", "t"]])
    return pd.MultiIndex.from_frame(t[["window_ts", "t"]]).isin(acted)


def window_frame(policy, test: pd.DataFrame, sim: pd.DataFrame, real_win: pd.DataFrame,
                 sim_log: pd.DataFrame) -> pd.DataFrame:
    """Per-window fidelity counts for one policy on the test windows.

    Two timing measures:
    - closed-loop (cl_*): the clone's own simulated actions, where it trades on its
      own position and action count. This is what the clone really does.
    - open-loop (tp1/tp1r/pred): the policy's decision at every slot given the
      wallet's REAL position and action count so far ("timing given the bot's
      real history"). It can be high while the clone never starts trading.
    Traded windows, direction and PnL come from the closed-loop simulation.
    """
    t = test.sort_values(["window_ts", "t"])
    y = t["label"].to_numpy()
    pred = policy.decide(t)
    ar, ap = y != NONE, pred != NONE
    ac = closed_loop_flags(t, sim_log)
    # tolerant timing: a real action within +-1 slot, never across windows
    def near(flags):
        return (pd.Series(flags.astype(float), index=t.index).groupby(t["window_ts"].to_numpy())
                .transform(lambda s: s.rolling(3, center=True, min_periods=1).max()).to_numpy() > 0)

    near_ar = near(ar)
    g = pd.DataFrame({"w": t["window_ts"].to_numpy(), "real": ar, "pred": ap, "tp": ar & ap,
                      "tp1": ap & near_ar,       # clone actions with a real action within +-1 slot
                      "tp1r": ar & near(ap),     # real actions with a clone action within +-1 slot
                      "same": ar & ap & (pred == y),
                      "cl_pred": ac, "cl_tp1": ac & near_ar, "cl_tp1r": ar & near(ac)}).groupby("w").sum()
    f = g.reindex(sim.index).fillna(0)
    real = real_win.reindex(sim.index)
    f["traded_real"] = real["n_fills"].fillna(0).to_numpy() > 0
    f["traded_clone"] = sim["clone_actions"].to_numpy() > 0
    net_r = (real["shares_up"] - real["shares_down"]).fillna(0).to_numpy()
    net_c = (sim["clone_up"] - sim["clone_down"]).to_numpy()
    m = f["traded_real"].to_numpy() & f["traded_clone"].to_numpy() & (net_r != 0) & (net_c != 0)
    f["dir_ok"] = np.where(m, (np.sign(net_r) == np.sign(net_c)).astype(float), np.nan)
    f["pnl_real"] = real["pnl"].fillna(0).to_numpy()
    f["pnl_clone"] = sim["clone_pnl"].to_numpy()
    f["vol_real"] = real["volume_usdc"].fillna(0).to_numpy()
    f["vol_clone"] = sim["clone_volume"].to_numpy()
    return f


METRICS = ["volume", "volume_ratio", "windows_ratio", "f1_closed", "precision_closed", "recall_closed", "f1_pm1", "recall_pm1", "window_overlap", "precision_pm1", "precision", "recall", "same_action", "direction_agreement",
           "windows_traded", "pnl", "pnl_corr"]


def _metrics(a: dict, idx=None) -> dict:
    s = (lambda k: a[k]) if idx is None else (lambda k: a[k][idx])
    pred, real, tp = s("pred").sum(), s("real").sum(), s("tp").sum()
    tr, tc = s("traded_real"), s("traded_clone")
    d = s("dir_ok")
    pr, pc = s("pnl_real"), s("pnl_clone")
    corr = float(np.corrcoef(pr, pc)[0, 1]) if pr.std() > 0 and pc.std() > 0 else np.nan
    p1 = s("tp1").sum() / max(pred, 1)
    r1 = s("tp1r").sum() / max(real, 1)
    pc1 = s("cl_tp1").sum() / max(s("cl_pred").sum(), 1)
    rc1 = s("cl_tp1r").sum() / max(real, 1)
    return {
        "f1_closed": 2 * pc1 * rc1 / (pc1 + rc1) if pc1 + rc1 > 0 else 0.0,
        "precision_closed": pc1,
        "recall_closed": rc1,
        "f1_pm1": 2 * p1 * r1 / (p1 + r1) if p1 + r1 > 0 else 0.0,
        "recall_pm1": r1,
        "window_overlap": (tr & tc).sum() / max((tr | tc).sum(), 1),
        "precision_pm1": s("tp1").sum() / max(pred, 1),
        "precision": tp / max(pred, 1),
        "recall": tp / max(real, 1),
        "same_action": s("same").sum() / tp if tp else np.nan,
        "direction_agreement": np.nanmean(d) if (~np.isnan(d)).any() else np.nan,
        "windows_traded": float(tc.sum()),
        "pnl": float(pc.sum()),
        "pnl_corr": corr,
        "pnl_real": float(pr.sum()),
        **_activity(s),
    }


def _activity(s) -> dict:
    """Clone volume / windows relative to the real wallet (shared with maker mode)."""
    vr, vc = s("vol_real").sum(), s("vol_clone").sum()
    tr, tc = s("traded_real").sum(), s("traded_clone").sum()
    return {"volume": float(vc), "volume_real": float(vr),
            "volume_ratio": vc / vr if vr > 0 else np.nan,
            "windows_ratio": tc / tr if tr > 0 else np.nan}


def _ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def bootstrap(frames: dict[str, pd.DataFrame], metric_fn, n_boot: int = 1000, seed: int = 0):
    """Point metrics and a column accessor over paired bootstrap resamples of windows.

    The same resampled windows are used for every policy, so intervals on
    differences between policies (and vs the real wallet) are paired.
    """
    arrays = {k: {c: f[c].to_numpy() for c in f.columns} for k, f in frames.items()}
    n = len(next(iter(frames.values())))
    rng = np.random.default_rng(seed)
    point = {k: metric_fn(a) for k, a in arrays.items()}
    boots = {k: [] for k in arrays}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, a in arrays.items():
            boots[k].append(metric_fn(a, idx))

    def col(k, m):
        return np.array([b[m] for b in boots[k]], dtype=float)

    return n, point, col


def compare(frames: dict[str, pd.DataFrame], n_boot: int = 1000, seed: int = 0,
            passive_windows: float = 0.5, passive_volume: float = 0.25) -> dict:
    """Point estimates + 95% bootstrap intervals for every policy, plus a verdict."""
    n, point, col = bootstrap(frames, _metrics, n_boot, seed)
    out = {"mode": "taker", "n_windows": n, "policies": {}, "diff": {},
           "passive_thresholds": {"windows": passive_windows, "volume": passive_volume}}
    for k in frames:
        out["policies"][k] = {m: (point[k][m], *_ci(col(k, m))) for m in METRICS}
    out["real"] = {"pnl": (point["clone"]["pnl_real"], *_ci(col("clone", "pnl_real"))),
                   "volume": point["clone"]["volume_real"],
                   "windows_traded": float(frames["clone"]["traded_real"].sum())}
    for k in frames:
        if k == "clone":
            continue
        out["diff"][f"clone-{k}"] = {m: (point["clone"][m] - point[k][m], *_ci(col("clone", m) - col(k, m)))
                                     for m in ("f1_closed", "f1_pm1", "window_overlap", "precision_pm1", "recall_pm1", "pnl",
                                               "volume")}
    out["diff"]["clone-real"] = {"pnl": (point["clone"]["pnl"] - point["clone"]["pnl_real"],
                                         *_ci(col("clone", "pnl") - col("clone", "pnl_real")))}
    out["verdict"] = verdict(out)
    return out


def activity_warning(pol: dict, real: dict, passive_windows: float, passive_volume: float) -> str | None:
    """Explicit message when the clone trades far less than the wallet (point estimates)."""
    wr, vr = pol["windows_ratio"][0], pol["volume_ratio"][0]
    probs = []
    if not np.isnan(wr) and wr < passive_windows:
        probs.append(f"too passive: it trades in {pol['windows_traded'][0]:.0f} windows vs "
                     f"{real['windows_traded']:.0f} for the wallet ({wr:.0%}, threshold {passive_windows:.0%})")
    if not np.isnan(vr) and vr < passive_volume:
        probs.append(f"undersized: its volume is {pol['volume'][0]:,.0f}$ vs {real['volume']:,.0f}$ "
                     f"for the wallet ({vr:.0%}, threshold {passive_volume:.0%})")
    if not probs:
        return None
    return ("The clone is " + " and ".join(probs) +
            ". Its PnL cannot be compared with the wallet's: similar numbers would only reflect that it barely trades.")


def _sig(t):
    _, lo, hi = t
    return 1 if lo > 0 else -1 if hi < 0 else 0


def verdict(c: dict) -> list[str]:
    from .maker import _pnl_verdict

    v = []
    for other, label in (("baseline", "the naive rule (buy the favourite at the usual time)"),
                         ("rules", "the readable-rules version")):
        d = c["diff"].get(f"clone-{other}")
        if not d:
            continue
        s = _sig(d["f1_closed"])
        pts = d["f1_closed"][0] * 100
        if s > 0:
            v.append(f"Fidelity: trading on its own, the clone reproduces the wallet's actions better than {label}: "
                     f"+{pts:.0f} F1 points (timing ±1 slot), significant.")
        elif s < 0:
            v.append(f"Fidelity: trading on its own, the clone imitates the wallet WORSE than {label} "
                     f"({pts:+.0f} points, significant).")
        else:
            v.append(f"Fidelity: trading on its own, no significant difference vs {label} ({pts:+.0f} points).")
    pc = c["policies"]["clone"]
    gap = pc["f1_pm1"][0] - pc["f1_closed"][0]
    if gap > 0.15:
        v.append(f"Self-start gap: given the wallet's real history the clone times actions with F1 "
                 f"{pc['f1_pm1'][0]:.2f}, but trading on its own only {pc['f1_closed'][0]:.2f}. "
                 "It has learned to continue the wallet's activity more than to start it.")
    d = c["diff"].get("clone-clone_median")
    if d:
        p_new, p_old = c["policies"]["clone"], c["policies"]["clone_median"]
        v.append(f"Sizing: conditional sizes move clone volume from {p_old['volume'][0]:,.0f}$ "
                 f"({p_old['volume_ratio'][0]:.0%} of the wallet's) to {p_new['volume'][0]:,.0f}$ "
                 f"({p_new['volume_ratio'][0]:.0%}); PnL {p_old['pnl'][0]:+.2f}$ → {p_new['pnl'][0]:+.2f}$ "
                 f"(difference {d['pnl'][0]:+.2f}$ [{d['pnl'][1]:+.2f}, {d['pnl'][2]:+.2f}]).")
    return v + _pnl_verdict(c, c["n_windows"])
