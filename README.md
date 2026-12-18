# pmclone

**Reverse-engineer and backtest the strategy of any Polymarket trader on Bitcoin "Up or Down – 5 minute" markets, using only public data.**

Give it a username or a wallet address. pmclone rebuilds every trade the wallet made and the market state at each second
(BTC price, time left, Polymarket odds). It then trains a model that imitates the wallet's decisions and replays that
model on windows it has never seen. Each result comes with a confidence interval and a comparison against simple
baselines, so you can tell what the clone actually learned from what is luck.

![Clone vs real wallet on unseen windows](docs/test_pnl.png)

## Why it's interesting

- **Fully public data.** Every Polymarket fill is on-chain and tied to an address. No keys and no scraping.
- **Two kinds of traders, two models.**
  - Takers (who hit existing prices) are cloned as a *policy*: what to do every 5 seconds.
  - Makers (who rest orders) are cloned as a *quoting policy*: at what price they bid. For a maker, the fill time is decided by the counterparty.
- **Honest evaluation.**
  - Time-based train/test split.
  - The clone is compared with a naive baseline and with a readable decision tree.
  - Bootstrap confidence intervals on every metric.
  - An automatic verdict that says when a result is indistinguishable from luck.

## Example result

A taker bot, 7 days, evaluated on its 606 most recent windows. The model never saw these windows:

| | Clone | Readable rules | Naive baseline |
|---|---|---|---|
| **Timing given the bot's real history** (action F1, ±5 s) | **50%** [45–54] | 35% [29–40] | 16% [12–19] |
| Wallet actions reproduced | 47% | 24% | 18% |
| Same net direction | 100% | 100% | 94% |
| Volume vs the real wallet | 94% | 67% | 168% |
| PnL (USDC) | +3.67 [−3.58, +9.66] | −1.99 | −10.97 |

This single-bot example predates the closed-loop metric: its F1 feeds the policy the bot's real position at every
step, which flatters busy bots (see [Cloning 30 bots](#cloning-30-bots)). The real wallet made +0.88 [−5.77, +7.46] on the same windows. This bot bets about 1$ every time, so conditional
sizing changes little here: the median-size clone made +3.02 with 85% of the wallet's volume.

What we learned:
- Given the bot's history, the clone times half of its actions correctly, always in the right direction. That is 3× more faithful than the naive rule.
- This bot wins **86% of its windows yet has no measurable edge**. It buys the favourite at ~0.91, and one loss wipes out about ten wins.
- **Makers are much harder to clone**: see [below](#maker-cloning-what-we-tried-and-why-it-fails).

## Cloning 30 bots

![Cloning 30 Polymarket bots: fidelity vs a naive rule](docs/batch_fidelity.png)

`pmclone batch --days 7 --top 30` on 10–17 Dec 2026: out of 58 eligible taker wallets (≥ 100 actions, ≥ 50% taker
fills), the 30 most consistent were cloned and tested on their last 606 windows. No wallet was dropped. Wallets are
anonymised as T01–T30.

**Fidelity measures timing, not profitability.** It is the F1 score of the clone's actions against the bot's, counted
as a match when within ±1 decision slot (5 s). The clone trades *on its own*: its own position, its own history.
A clone with high fidelity buys and sells at the right moments; that says nothing about whether it makes money.

| | Median fidelity (IQR) | Beats the naive rule* | Worse than it* | Clone too passive | Clone PnL compatible with the bot's |
|---|---|---|---|---|---|
| Open-loop F1 (fed the bot's real history) | 0.52 (0.45–0.59) | 28 / 30 | 0 | 11 | 24 / 30 |
| Closed-loop F1, all features | 0.34 (0.18–0.49) | 23 / 30 | 6 | 11 | 24 / 30 |
| + feature set chosen per bot | 0.49 (0.37–0.53) | 26 / 30 | 3 | 3 | 22 / 30 |
| + sizing on the same features, buys capped | **0.48** (0.36–0.53) | **26 / 30** | 3 | 3 | 22 / 30 |

\* Significant at 95% (paired bootstrap over windows). Naive rule: once per window, at the bot's usual time, buy the favourite.

What we learned:
- **Scoring open-loop flattered the busy bots.** Fed the bot's real position and action count, a clone learns
  "keep going once you've started" and scores up to 0.95. Trading on its own, the same clone never places a first
  trade: five clones scored 0.00–0.02.
- **Fewer features fixed most of it.** For each bot the feature set is chosen on the last 20% of the *training*
  windows (closed-loop F1, test set untouched): market only for 20 bots, market + position for 3, all features for 7.
  Three of those five dead clones went to 0.51–0.83; the other two (T09, T11) still never start trading.
- **Timing is not edge.** Clone PnL is compatible with the bot's in 22 of 30, but often by wide intervals, and some
  well-timed clones of busy bots lose thousands where the bot made money. Sizing on the same features and capping
  buys per window at the bot's 95th percentile brought volume closer (median 94% of the bot's, from 115%) but did not
  change PnL compatibility. Only 4 of the 30 bots made a profit distinguishable from luck on the test windows.
- **Regular bots are easier to clone.** The only characteristic that predicts fidelity after Holm correction for 11
  tests is how regular the bot's entry time is (Spearman ρ −0.60, p 0.006). Activity, price and size do not.

## Quick start

```bash
git clone <this repo> && cd pmclone
pip install -e .

pmclone ui                           # web app
pmclone analyze <username> --days 7  # one trader → HTML report in reports/
pmclone scan --days 3                # find and rank BTC 5m traders
pmclone batch --days 7 --top 30      # clone the top 30 takers, compare fidelity across them
```

`analyze` accepts a username, a `polymarket.com/@name` URL or a `0x…` address. The first run on a new period
downloads data (about 1–2 min per day); later runs use the local cache in `data/`.

## Maker cloning: what we tried and why it fails

A maker bot that only rests buy orders, 7 days, 606 unseen test windows, conservative fills (`--queue back`).
The real wallet traded 351 of those windows with 10,065$ of volume and made +31 [−632, +648]: hedged pairs
**−420$**, directional shares **+451$**. So it earns by taking a side, not by locking in cheap pairs.

| | v1: price model, always quotes | v2: + "when to quote" model | v2 + inventory pair cap | v2, lower reference bid |
|---|---|---|---|---|
| Windows traded (wallet: 351) | 598 | 35 | 35 | 0 |
| Volume vs wallet | 120% | 3% | 3% | 0% |
| Quote-decision F1 | 0.02 | 0.03 | 0.03 | 0.02 |
| PnL (USDC) | −1,211 [−1,747, −721] | +34 [−34, +104] | +26 [−42, +97] | 0 |
| Hedged / directional | −70 / −1,140 | −5 / +39 | +2 / +24 | 0 / 0 |

- **v1** learns the *price* the wallet bids at well: mean error 3.7 cents, though no better than a constant offset
  below the market. But it quotes all the time, so it gets filled exactly when the market moves against it
  (adverse selection) and loses about 1,200$.
- **v2** adds negative examples inferred from the public tape. A slot is labelled only when a taker traded through
  the wallet's typical bid: wallet filled → "quoting", not filled → "not quoting". Only **0.65%** of 81,226 such
  slots are "quoting". The model finds no signal (F1 0.03, not significant), and calibrated to that rate the clone
  almost stops trading. Its PnL "improves" only because it barely trades; the verdict reports it as *too passive*
  and *undersized*.
- **Pair cap** (bid the other side at most 0.97 − average cost held): no significant effect.
- **Lower reference bid** (market − the wallet's 75th-percentile offset, 2 cents): the "quoting" share stays at
  0.65%, so the noise is not caused by where the reference sits. Even 2 cents below the market, when takers trade
  through, the wallet is filled in fewer than 1 in 100 cases.

**Conclusion.** Public fills reveal *where* a maker quotes, but not *when*. Those decisions live in placed and
cancelled orders that never appear on-chain. Cloning makers properly needs a recorded live order book.

## How it works

![What the wallet does: BTC move vs time when buying, and edge vs model fair value](docs/context.png)

1. **Reconstruction** ([polymarket.py](pmclone/polymarket.py), [analysis.py](pmclone/analysis.py))
   - Every fill from the Polymarket Data API v2, tagged maker or taker, plus splits and merges.
   - Outcomes come from the Gamma API.
   - PnL per window = cash flows + settlement of net shares, including the taker fee `C × 0.05 × p × (1−p)`.
2. **Market state with no look-ahead** ([features.py](pmclone/features.py), [btc.py](pmclone/btc.py)). Every second, using only data available strictly before it:
   - time to close;
   - BTC versus the opening TWAP;
   - 10/30/60 s returns and volatility (Binance 1 s data);
   - last Polymarket price and recent volume;
   - `fair_up`: the probability that Up wins under a random walk. It accounts for the fact that markets resolve on a **60-second Chainlink TWAP**, so part of the final average is already known in the last minute. The Binance proxy agrees with the official outcome in ~98% of windows.
3. **Cloning**
   - *Taker mode* ([clone.py](pmclone/clone.py)): a gradient-boosting policy picks `wait / buy / sell × Up / Down` every 5 s. Its feature set (market only; + own position; + own action count) is chosen per wallet by closed-loop F1 on the last 20% of training windows. Its activity threshold is calibrated on out-of-fold predictions. **Size is conditional**: a second model regresses log(USDC per action) on the same features plus the chosen action, with Duan's smearing correction (so large bets aren't shrunk to the median) and clipping to the sizes seen in training. It falls back to the median below 30 actions, and total buys per window are capped at the wallet's 95th percentile from training. A depth-4 tree gives human-readable rules.
   - *Maker mode* ([maker.py](pmclone/maker.py)):
     - A price model learns the bid per side.
     - A quoting model learns *when* the wallet quotes, from **negative examples inferred from the tape**. Only slots where a taker traded strictly through the wallet's typical bid are labelled: the wallet got filled → quoting, no fill → not quoting. The reference bid is predicted out-of-fold, and features use only data strictly before each slot.
     - An optional **inventory pair cap**: holding one side at average cost c, bid the other side at most `pair_cap − c` (default 0.97).
     - Bids are replayed against the real trade tape and filled only when a taker trades through them (`--queue back`) or at them (`--queue touch`).
     - PnL is split into **hedged** (matched Up+Down pairs) and **directional**, for both the wallet and the clone.
4. **Evaluation**: train on the first 70% of windows, test on the last 30%, with a paired bootstrap over windows. Taker fidelity is **closed-loop**: the clone's own simulated actions vs the wallet's (±1 slot); the open-loop score is reported as "timing given the bot's real history". Old and new variants run side by side (median-size vs conditional-size taker clone; maker v1 vs v2 vs v2 + pair cap). The verdict explicitly flags a clone that is **too passive** (< 50% of the wallet's windows) or **undersized** (< 25% of its volume) instead of calling its PnL "compatible".
5. **Scanner** ([scan.py](pmclone/scan.py)): samples windows, collects participants, rebuilds each candidate's PnL and ranks by **consistency** (t-statistic of per-window PnL), not raw profit.

## Project layout

```
pmclone/
  polymarket.py  data API, Gamma, trade tapes, splits/merges
  btc.py         Binance 1s prices, cached per hour
  features.py    market state, fair value under the TWAP rule
  analysis.py    PnL reconstruction, per-fill context
  clone.py       taker policy, baselines, bootstrap evaluation
  maker.py       maker quoting policy and tape-replay fills
  scan.py        wallet discovery and ranking
  batch.py       clone many takers, cross-wallet fidelity statistics (anonymised)
  pipeline.py    end-to-end analysis used by CLI and app
  report.py      charts and HTML report
  app.py         Streamlit web app
  cli.py         `pmclone analyze | scan | batch | ui`
tests/           offline unit tests (pytest)
```

## Limitations

- Only executed fills are public. Cancelled orders and unfilled quotes are invisible, so makers can be cloned only partially.
- There is no historical order book. The "market price" is the last fill, and slippage and queue position are modelled, not observed.
- BTC comes from Binance as a proxy for the Chainlink TWAP used for resolution.
- PnL excludes maker/taker rebates.

This is a research and data-analysis project. It is **not financial advice**. Check whether Polymarket is available in your jurisdiction before trading.

## License

MIT
