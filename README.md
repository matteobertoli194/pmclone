# pmclone

**What do *profitable* bots on Polymarket's Bitcoin "Up or Down – 5 minute" markets actually do?**

pmclone rebuilds, from public on-chain data only, every trade of every wallet in these markets, the market state at
each second, and each wallet's profit. It then asks three questions, each with confidence intervals and corrections
for testing thousands of wallets: who is *consistently* profitable, what do those wallets do, and can their
behaviour be copied?

**Polymarket Bot Analyzer**, the web app built on this study, analyses any trader in seconds: strategy type, PnL
with a 95% interval and a verdict, where the profit comes from, and how the trader compares with the 3,530 study
wallets. See [Web app](#web-app).

![Strategy map of the 13 consistently profitable wallets](docs/study_map.png)

**Headline results** (19 Nov – 10 Dec 2026; 3,530 wallets tested, holding 78% of taker volume):
- **Consistent profit is rare and mostly a maker game.** 13 wallets were significantly profitable in two consecutive
  weeks after a Benjamini-Hochberg correction: 11 makers, 2 takers, out of 1,137 makers and 2,393 takers.
- **Only one strategy keeps working.** Buying the side that is already at **0.99+ in the last ~30 seconds** with resting
  orders. 5 of the 6 wallets doing it stayed significantly profitable in the third, unseen week; their margin is
  0.1–1% of volume.
- **That edge is real, not luck.** Across 11,021 markets over 6 weeks, a resting bid filled at 0.99 in the last 30 s
  lost only **0.16%** of the time [0.10%, 0.26%]: **+0.84% per $** [+0.75%, +0.91%]. Takers paying 0.99 had no edge.
- **Two-sided "market making" from the open did not hold up**: 0 of 7 such wallets were significantly profitable in
  week 3, and rebates, even the amounts Polymarket actually credited, do not change that.
- **Our PnL matches Polymarket's own.** For accounts that trade only BTC 5m, our weekly PnL and the official
  `/v2/user-pnl` series agree to a correlation of 0.998; all 13 survivors are in profit in weeks 1 and 2 by both.
- **Copying is not the same as earning.** Clones copy *when* taker bots trade (26 of 30 beat a naive rule), but priced
  at what real takers paid, only 1 of 30 clones made money significantly, and 0 clones of profitable bots did.

## The study

`pmclone study --end <time>` uses three consecutive weeks, each for one purpose:

| Week | Dates (UTC) | Used for |
|---|---|---|
| 1 | 19 Nov 20:55 → 26 Nov 20:55 | Selection |
| 2 | 26 Nov 20:55 → 3 Dec 20:55 | Confirmation |
| 3 | 3 Dec 20:55 → 10 Dec 20:55 | Profiling (never used for selection) |

- **Universe:** every wallet, maker or taker, that traded at least 100 of the 2,016 week-1 markets, collected from the
  participants of *all* markets. A wallet is a "taker" if at least half of its week-1 volume was taker fills.
  **19,184** distinct wallets traded at least one week-1 market (9,150 traded fewer than 10, 3,059 just one); the
  **3,530** kept (18%) account for **78%** of week-1 taker volume (36.7M$ of 47.4M$) and about **90%** of volume
  counted on both sides of each fill. The filter drops the many occasional wallets, not the volume.
- **Selection:** a wallet passes a week if its mean PnL per window is above zero with a one-sided p-value that survives
  **Benjamini-Hochberg at 5%** across every wallet tested that week, *and* its 95% bootstrap interval of total PnL
  is above zero. It must pass weeks 1 and 2.
- **Profiles** are computed on week 3 only. No wallet is dropped from the outputs; wallets are anonymised (S01–S13).

![Funnel: makers vs takers](docs/study_funnel.png)

| | Takers | Makers | All |
|---|---|---|---|
| ≥ 100 windows in week 1 | 2,393 | 1,137 | 3,530 |
| Significant in week 1 | 15 | 22 | 37 |
| **Significant in weeks 1 and 2** | **2** | **11** | **13** |
| Significantly profitable in week 3 | 0 | 5 | 5 |

## Two strategy types

Survivors were grouped by behaviour only (taker share, prices, timing, activity, size, buying both sides, selling),
not by profit: Ward clustering, 2 types by silhouette (3 fit almost as well).

![When they enter and what they pay](docs/study_timing.png)

**Type A: last-seconds near-certainty buyers** (S05, S09, S10, S11, S12, S13). Mostly resting bids at **0.99–0.999**
on the side that is already winning, filled in the **last ~30 seconds** (median first fill 28 s before the close).
One side per window, 1–8 fills per window. They win 91–100% of windows and earn **0.1–1% of volume**.

**Type B: two-sided early traders** (makers S02, S03, S04, S06, S07; takers S01, S08). Buy **both Up and Down** from
the open (median first fill 270 s before the close), at 0.54–0.78, in ~4$ fills, ~9 per window. Pairs bought for less
than 1$ earn money; the unmatched shares lose it. The two takers react to a BTC move about 8 s after it, while the
first taker reacts within 1 s, so they are not winning a speed race. S08 splits USDC into Up+Down pairs and sells one
side.

Week 3 (unseen), PnL in $ with 95% bootstrap intervals:

| | Type | Role | Week-3 PnL | ROI on volume | Green days | Max drawdown |
|---|---|---|---|---|---|---|
| S05 | A | maker | **+2,639** [+2,215, +3,100] | +1.04% | 8/8 | 0 |
| S09 | A | maker | **+1,752** [+1,532, +1,975] | +0.46% | 8/8 | 0 |
| S10 | A | maker | **+69** [+9, +124] | +0.08% | 6/8 | 30 |
| S12 | A | maker | **+11** [+10, +13] | +0.10% | 7/7 | 0 |
| S13 | A | maker | **+5** [+5, +5] | +0.10% | 8/8 | 0 |
| S11 | A | maker | −3 [−18, +7] | −0.39% | 4/6 | 6 |
| S01 | B | taker | +1,820 [−2,514, +6,492] | +0.49% | 5/8 | 1,488 |
| S04 | B | maker | +1,276 [−241, +2,711] | +3.88% | 5/6 | 380 |
| S02 | B | maker | +1,151 [−729, +3,035] | +1.18% | 6/8 | 727 |
| S07 | B | maker | −340 [−2,324, +1,689] | −0.23% | 6/8 | 1,150 |
| S08 | B | taker | −799 [−1,341, −254] | −0.37% | 4/8 | 1,154 |
| S03 | B | maker | −1,254 [−5,399, +3,006] | −2.03% | 4/8 | 3,287 |
| S06 | B | maker | −1,887 [−3,243, −583] | −1.44% | 2/5 | 2,231 |

Two of the seven Type B wallets lost money *significantly* in week 3, one week after being selected as consistently
profitable.

![Where the profit comes from: hedged pairs vs directional](docs/study_pnl_sources.png)

## Is Type A an edge, or did they just avoid a reversal?

`pmclone baserate`: every BTC 5m market from 5 Nov to 17 Dec 2026 (12,097 resolved markets, 6 weeks, wider than the
study). In each market, take the **first** trade at or above a price with at most 30 seconds left, and check whether
that side lost. One observation per market; 95% Clopper-Pearson intervals.

| Bought at | Who bought | Markets | Losses | Loss rate | Break-even price | Return per $ |
|---|---|---|---|---|---|---|
| ≥ 0.99 | resting bid (maker) | 10,987 | 18 | **0.16%** [0.10, 0.26] | 0.9984 | **+0.84%** [+0.75, +0.91] |
| ≥ 0.99 | taker paying the ask | 2,358 | 26 | 1.10% [0.72, 1.61] | 0.9890 | −0.10% [−0.62, +0.28] |
| ≥ 0.995 | anyone | 4,095 | 0 | 0% [0, 0.09] | ≥ 0.9991 | +0.41% to +0.50% |
| ≥ 0.999 | anyone | 4,088 | 0 | 0% [0, 0.09] | ≥ 0.9991 | +0.01% to +0.10% |

Weighting every qualifying trade by dollars gives the same picture: resting bids filled at 0.99–0.995 earned **+0.92%
per $** [+0.82%, +0.98%] on 2.6 M$; takers paying 0.99–0.995 earned +0.12% [−0.42%, +0.56%].

- **The edge is real for makers at 0.99**: 18 losses in almost 11,000 markets, far below the 1% that 0.99 implies.
  It is also *who* trades that matters: when a taker sells into a 0.99 bid, the side almost never loses; when a taker
  pays 0.99, it loses about 1 time in 90, which is roughly the price.
- **Type A bots are not just lucky, but they are exposed.** At a 0.16% loss rate, a bot trading 155 windows a week
  (S05) expects a loss about once every 4 weeks, and one loss at 0.99 costs as much as ~100 wins. Their week-3 record
  (no drawdown) is a good week, not the long-run picture; the long-run margin is ~0.84% per $, close to what they
  earned.
- **At 0.999 there is almost nothing left** (at most 0.1% per $), and at 0.995+ fills are rare.

## Maker rebates

Polymarket pays makers a rebate on the *fee equivalent* of their fills, `shares × 0.05 × p × (1 − p)`. On
20 Nov 2026 23:59 UTC it replaced a daily 20% pool (the `rebateRate: 0.2` still in each market's `feeSchedule`) with
volume tiers (0 / 3 / 7 / 10 / 15% by 30-day maker weighted volume; [docs](https://docs.polymarket.com/programs/maker-rebates)).
Week 3 falls under the tiers.

- **Under the tiers that applied:** only S02 reaches a tier (3%): about **+56$** in week 3. Everyone else is below
  200,000$ of 30-day maker volume (a lower bound: we only see their BTC 5m fills).
- **Under the old 20% pool:** Type B makers would get **+116$ to +455$** a week, which turns S07 from −340$ to about
  +29$ but changes no significance verdict. Type A gets **0.05$ to 20$**: at 0.99, `p × (1 − p)` is tiny.
- **What Polymarket actually credited** (from `/v2/user-pnl`, next section) is more than the tier rules predict: in
  week 3, maker rebates of 59$ to 311$ went to S01, S03, S06 and S07, which our tier estimate puts at zero, and S01 also
  received **1,434$ of taker rebates**, a programme we did not model. In total, the 13 accounts were credited 2,372$ in
  week 3. These figures are account-wide and credit timing is daily, so they are approximate per week.

Even the credited amounts do not flip any week-3 verdict: S01's interval stays below zero at the low end
(−2,514$ + 1,615$), and S07 stays negative. Rebates do not explain who is profitable.

## Cross-check: Polymarket's own PnL

`pmclone crosscheck <report> --end <time>` fetches Polymarket's official PnL series (`/v2/user-pnl`) for each
survivor and cuts it into the study weeks. This is a different measure from ours, so it should not match exactly:

- it covers **every market** the account traded, not only BTC 5m, and may combine several wallets of one account;
- it is computed from daily points at 00:00 UTC, so its weeks start 3 h 05 min after ours (20:55 UTC);
- "Polymarket" below is `position_pnl` (realised + unrealised, without rebates); rebates are shown separately.

| Wallet | Type | Ours wk 1 / 2 / 3 ($) | Polymarket wk 1 / 2 / 3 ($) | Rebates credited wk 3 ($) | Their volume ÷ our BTC 5m volume |
|---|---|---|---|---|---|
| S01 | B | +6,383 / +12,297 / +1,820 | +5,953 / +12,124 / +1,717 | 1,615 | 1.0× |
| S02 | B | +8,763 / +9,076 / +1,151 | +10,189 / +11,760 / +409 | 131 | 1.3× |
| S03 | B | +2,515 / +6,499 / −1,254 | +3,063 / +6,809 / −95 | 59 | 2.6× |
| S04 | B | +1,330 / +1,920 / +1,276 | +1,307 / +2,055 / +1,516 | 0 | 1.0× |
| S05 | A | +1,695 / +1,699 / +2,639 | +1,476 / +2,499 / +5,431 | 71 | 2.0× |
| S06 | B | +1,609 / +1,695 / −1,887 | +3,484 / +3,689 / +799 | 315 | 3.1× |
| S07 | B | +2,105 / +1,458 / −340 | +2,178 / +1,386 / −455 | 181 | 1.0× |
| S08 | B | +588 / +1,388 / −799 | +218 / +1,120 / −520 | 0 | 1.0× |
| S09 | A | +860 / +868 / +1,752 | +396 / +1,206 / +1,405 | 0 | 1.4× |
| S10 | A | +147 / +135 / +69 | +146 / +146 / +63 | 0 | 1.0× |
| S11 | A | +20 / +43 / −3 | +32 / +16 / −42 | 0 | 3.5× |
| S12 | A | +31 / +31 / +11 | +58 / +62 / −229 | 0 | 1.9× |
| S13 | A | +7 / +6 / +5 | +7 / +6 / +5 | 0 | 1.0× |

- **All 13 are in profit in both selection weeks by Polymarket's own numbers too.**
- **Where the account trades only BTC 5m** (volume ratio about 1.0×: S01, S04, S07, S08, S10, S13), the two series agree
  closely: across 18 wallet-weeks, 29,795$ ours vs 28,975$ official, correlation 0.998, median gap 88$.
- **The sign agrees in 37 of 39 wallet-weeks.** The two disagreements (S06 and S12 in week 3) are accounts with 2–3×
  more volume outside BTC 5m, so their official figure includes markets we did not study.
- **Rebates add little except for S01** (see [Maker rebates](#maker-rebates)).

## Cloning (secondary)

Can a model learn a bot's behaviour from its public fills and make money with it? Short answer: it can learn *when* a
taker bot trades, not how it earns.

**In the study:** only the two taker survivors were worth trying (maker quoting can't be validated from public fills,
see below). S01's clone (the same bot as P004 below), trained on week 2, lost −9,218$ [−15,146, −2,562] in week 3 while the bot made +1,820$; S08's
clone never trades on its own.

### Cloning 30 taker bots

![Cloning 30 Polymarket bots: fidelity vs a naive rule](docs/batch_fidelity.png)


`pmclone batch --days 7 --top 30` on 10–17 Dec 2026: out of 58 eligible taker wallets (≥ 100 actions, ≥ 50% taker
fills), the 30 most consistent were cloned and tested on their last 606 windows. No wallet was dropped. Wallets are
anonymised as T01–T30.

**Fidelity measures timing, not profitability.** It is the F1 score of the clone's actions against the bot's, counted
as a match when within ±1 decision slot (5 s). The clone trades *on its own*: its own position, its own history.
A clone with high fidelity buys and sells at the right moments; that says nothing about whether it makes money.

| | Median fidelity (IQR) | Beats the naive rule* | Worse than it* | Clone too passive |
|---|---|---|---|---|
| Open-loop F1 (fed the bot's real history) | 0.52 (0.45–0.59) | 28 / 30 | 0 | 11 |
| Closed-loop F1, all features | 0.34 (0.18–0.49) | 23 / 30 | 6 | 11 |
| + feature set chosen per bot | 0.49 (0.37–0.53) | 26 / 30 | 3 | 3 |
| + sizing on the same features, buys capped | 0.48 (0.36–0.53) | 26 / 30 | 3 | 3 |
| + tape-checked fill prices (current) | **0.48** (0.36–0.54) | **26 / 30** | 3 | 3 |

\* Significant at 95% (paired bootstrap over windows). Naive rule: once per window, at the bot's usual time, buy the favourite.

**Profit, on the same 606 test windows.** An earlier version priced the clone's trades at the last traded price + 1
cent. The clone tends to trade exactly when that price is stale (BTC has already moved), so that assumption handed it
a free edge. Clones now pay what real takers paid for the same action in the same 5-second slot, or don't trade:

| | Last price + 1¢ (old, optimistic) | Tape-checked (current) |
|---|---|---|
| Clones with significantly positive PnL | 10 / 30 | **1 / 30** |
| Clones with significantly negative PnL | 3 / 30 | **10 / 30** |
| Total clone PnL, all 30 (bots: +12,610$) | +14,097$ | **−41,626$** |
| Clone PnL statistically compatible with the bot's | 22 / 30 | 21 / 30 |

"Compatible" mostly reflects wide intervals, not a good copy. The one profitable clone (T16) copies a bot that trades
once per window, which the naive rule copies almost as well.

What we learned:
- **Scoring open-loop flattered the busy bots.** Fed the bot's real position and action count, a clone learns
  "keep going once you've started" and scores up to 0.95. Trading on its own, the same clone never places a first
  trade: five clones scored 0.00–0.02.
- **Fewer features fixed most of it.** For each bot the feature set is chosen on the last 20% of the *training*
  windows (closed-loop F1, test set untouched): market only for 19 bots, market + position for 4, all features for 7.
  Three of those five dead clones went to 0.51–0.83; the other two (T09, T11) still never start trading.
- **Timing is not edge.** Well-timed clones still lose money: the bot's edge is in prices and execution the public
  data cannot show (whether it got a good fill, or skipped a trade when the price had moved). Sizing on the same
  features and capping buys per window at the bot's 95th percentile brought volume close to the bot's (median 93%)
  but did not fix PnL. Only 4 of the 30 bots made a profit distinguishable from luck on the test windows.
- **Regular bots are easier to clone.** The only characteristic that predicts fidelity after Holm correction for 11
  tests is how regular the bot's entry time is (Spearman ρ −0.60, p 0.006). Activity, price and size do not.

### Can we clone a profitable taker bot?

`pmclone profitable --end <time>`: the same three weeks, takers only, without the multiple-testing correction used in the study.

| Step | Wallets |
|---|---|
| Week 1: most active taker wallets screened | 240 |
| Eligible (≥ 50% taker fills, ≥ 100 actions) | 198 |
| Week 1 PnL significantly positive (95% bootstrap CI above 0) | 9 |
| Still significantly positive in week 2 | **5** |
| Week 3 (unseen): bot still significantly positive | 2 |
| Week 3: clone (trained on week 2) significantly positive | **0** |

About 5 of the 9 week-1 winners are what luck alone would produce among 198 bots, and only 2 of the 5 confirmed
bots stayed significantly profitable in week 3.

| Week 3 | Bot PnL [95% CI] | Clone PnL [95% CI] | Closed-loop F1 | Clone volume vs bot |
|---|---|---|---|---|
| P001 | −799 [−1,337, −275] | 0 (never trades) | 0.00 | 0% |
| P004 | +1,820 [−2,162, +6,320] | −9,218 [−15,146, −2,562] | 0.81 | 110% |
| P006 | −538 [−1,993, +849] | 0 (never trades) | 0.00 | 0% |
| P010 | +612 [+248, +1,010] | +150 [−449, +708] | 0.50 | 146% |
| P147 | +3,443 [+520, +6,651] | −9,263 [−15,354, −3,289] | 0.67 | 85% |

With the old last-price fills, P004's and P010's clones looked significantly profitable (+25,778$ and +6,004$). That
was the pricing artefact described above.

**Where the bots' profit comes from.** Splitting each bot's 21 days into windows with typical bets (total buys at or
below its 95th percentile) and large bets: all five made their money on typical bets (e.g. +24,900$ [+18,026,
+32,261] for P004), and all five *lost* money on their large bets, significantly so (e.g. −4,400$ [−6,303, −2,530]).
The large bets carry 13–27% of each bot's volume.

### Maker cloning: what we tried and why it fails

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

## Web app

`streamlit run streamlit_app.py` (or `pmclone ui`) starts **Polymarket Bot Analyzer**:

- **Analyse a trader**: username, profile URL or 0x address, last 3 or 7 days. It fetches only the trader's own fills,
  splits/merges and markets, so it takes seconds to about a minute. It shows:
  - a **strategy type**, from heuristic rules derived from the study: Type A with resting bids, Type A taking, Type B,
    Taker, Other maker, or Occasional;
  - a **verdict** from the 95% interval of PnL: profitable beyond luck, not distinguishable from luck, or losing;
  - where the profit comes from (hedged vs directional, typical vs large bets, maker vs taker windows);
  - **percentiles** against the 3,530 study wallets, and four charts.
- **Market insights**: the funnel, the two strategy types, the base-rate table and the official-PnL cross-check.
- **Advanced**: the cloning tools (several minutes per trader).

The study numbers ship as a small anonymised bundle, [pmclone/assets/](pmclone/assets/) (37 KB, no wallet ids or
addresses), rebuilt with `pmclone bundle <study report> <base-rate report>`. The app limits itself to 5 API
requests per second, 2 trader analyses and 1 clone at a time (further clones wait in a visible queue), caches results for 15 minutes, and keeps its own disk cache
(`data/app_cache`, separate from the research cache in `data/cache`) under 300 MB. `pytest tests/test_app.py` drives all
three tabs end to end with AppTest; `PMCLONE_NETWORK_TESTS=1` adds a live run of the Advanced tab.
It deploys as is on Streamlit Community Cloud (main file `streamlit_app.py`).

## Quick start

```bash
git clone <this repo> && cd pmclone
pip install -e .

pmclone ui                           # web app (= streamlit run streamlit_app.py)
pmclone analyze <username> --days 7  # one trader → HTML report in reports/
pmclone scan --days 3                # find and rank BTC 5m traders
pmclone batch --days 7 --top 30      # clone the top 30 takers, compare fidelity across them
pmclone profitable --end <unix time> # select profitable takers, confirm, clone, test on a new week
pmclone study --end <unix time>      # who is consistently profitable, and what they do (3 weeks)
pmclone baserate --start <t> --end <t> # how often a side trading at >= 0.99 in the last 30 s loses
pmclone crosscheck reports/study_<stamp> --end <unix time>  # vs Polymarket's /v2/user-pnl
pmclone bundle reports/study_<stamp> reports/baserate_<stamp>  # rebuild the app's anonymised bundle
pmclone fan reports/study_<stamp>    # docs/hero_fan.png: 500 sampled wallets vs the 5 survivors, risk-adjusted
```

`analyze` accepts a username, a `polymarket.com/@name` URL or a `0x…` address. The first run on a new period
downloads data (about 1–2 min per day); later runs use the local cache in `data/`.

`docs/hero_fan.png` uses the [Inter](https://github.com/rsms/inter) font (SIL Open Font License), which is not
included in the repo. Download the official release zip from <https://github.com/rsms/inter/releases> and copy
`extras/ttf/Inter-Light.ttf`, `Inter-Regular.ttf` and `Inter-SemiBold.ttf` into `data/fonts/` (gitignored), or
install Inter system-wide. Without it the chart falls back to Helvetica or Arial.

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
   - *Taker mode* ([clone.py](pmclone/clone.py)): the clone's fills are **tape-checked**: it pays the size-weighted price real takers paid for the same action in the same 5 s slot (plus the fee), and does not fill if nobody traded that way. These prices are used only for execution, never as features. A gradient-boosting policy picks `wait / buy / sell × Up / Down` every 5 s. Its feature set (market only; + own position; + own action count) is chosen per wallet by closed-loop F1 on the last 20% of training windows. Its activity threshold is calibrated on out-of-fold predictions. **Size is conditional**: a second model regresses log(USDC per action) on the same features plus the chosen action, with Duan's smearing correction (so large bets aren't shrunk to the median) and clipping to the sizes seen in training. It falls back to the median below 30 actions, and total buys per window are capped at the wallet's 95th percentile from training. A depth-4 tree gives human-readable rules.
   - *Maker mode* ([maker.py](pmclone/maker.py)):
     - A price model learns the bid per side.
     - A quoting model learns *when* the wallet quotes, from **negative examples inferred from the tape**. Only slots where a taker traded strictly through the wallet's typical bid are labelled: the wallet got filled → quoting, no fill → not quoting. The reference bid is predicted out-of-fold, and features use only data strictly before each slot.
     - An optional **inventory pair cap**: holding one side at average cost c, bid the other side at most `pair_cap − c` (default 0.97).
     - Bids are replayed against the real trade tape and filled only when a taker trades through them (`--queue back`) or at them (`--queue touch`).
     - PnL is split into **hedged** (matched Up+Down pairs) and **directional**, for both the wallet and the clone.
4. **Evaluation**: train on the first 70% of windows, test on the last 30%, with a paired bootstrap over windows. Taker fidelity is **closed-loop**: the clone's own simulated actions vs the wallet's (±1 slot); the open-loop score is reported as "timing given the bot's real history". Old and new variants run side by side (median-size vs conditional-size taker clone; maker v1 vs v2 vs v2 + pair cap). The verdict explicitly flags a clone that is **too passive** (< 50% of the wallet's windows) or **undersized** (< 25% of its volume) instead of calling its PnL "compatible".
5. **Scanner** ([scan.py](pmclone/scan.py)): samples windows, collects participants, rebuilds each candidate's PnL and ranks by **consistency** (t-statistic of per-window PnL), not raw profit.
6. **Study** ([study.py](pmclone/study.py)): all participants of every week-1 market, per-week one-sided tests with Benjamini-Hochberg, week-3 profiles (maker/taker share, hedged vs directional PnL, typical vs large bets, entry timing, prices, reaction to BTC moves vs other takers, maker offset, green days, drawdown, rebates), Ward clustering on behaviour. **Base rate** ([baserate.py](pmclone/baserate.py)): first trade at ≥ p in the last 30 s of every market, Clopper-Pearson intervals.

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
  profitable.py  select / confirm / clone profitable takers over three weeks
  study.py       who is consistently profitable, week-3 profiles, strategy types, rebates
  baserate.py    loss rate of near-certain sides in the last seconds
  official.py    cross-check against Polymarket's /v2/user-pnl; week-1 universe size and volume share
  analyzer.py    fast trader analysis for the web app: type heuristics, verdict, percentiles
  fan.py         LinkedIn fan chart: daily risk-adjusted cumulative profit, sample vs survivors
  insights.py    builds and loads the anonymised study bundle (assets/)
  pipeline.py    end-to-end analysis used by CLI and app
  report.py      charts and HTML report
  app.py         Polymarket Bot Analyzer (Streamlit; entry point streamlit_app.py)
  cli.py         `pmclone analyze | scan | batch | profitable | study | baserate | crosscheck | bundle | fan | ui`
tests/           offline unit tests (pytest)
```

## Limitations

- Only executed fills are public. Cancelled orders and unfilled quotes are invisible, so makers can be cloned only partially.
- There is no historical order book. Taker clones pay what other takers paid in the same 5 s slot, which approximates but does not observe the price that was available; maker queue position is modelled, not observed.
- BTC comes from Binance as a proxy for the Chainlink TWAP used for resolution.
- PnL excludes rebates unless stated. Maker rebates are estimated from the published rules, with the tier computed from BTC 5m fills only; the amounts Polymarket actually credited (account-wide) were higher, and include taker rebates we did not model.
- Our PnL is reconstructed from public fills. Polymarket's official series agrees closely for accounts that trade only BTC 5m; for the others it is not a like-for-like check.
- "Consistently profitable" means two significant weeks out of two, then one unseen week; three weeks is short, and Type A's rare losses need many weeks to measure precisely.

This is a research and data-analysis project. It is **not financial advice**. Check whether Polymarket is available in your jurisdiction before trading.

## License

MIT
