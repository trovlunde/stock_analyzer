# Strategy improvement plan

Assessment of the investing strategies in this repo (November 2026) and a phased plan for improving them and adding modern approaches. Companion to [stack-improvement-plan.md](./stack-improvement-plan.md), which covers tooling; this document covers *what we trade and how we know it works*.

For a summary of every strategy and its result, see [strategy-results.md](./strategy-results.md). For what to try next, see [strategy-roadmap.md](./strategy-roadmap.md). This document keeps the reasoning, test rules and full tables.

**Bottom line in November 2026, before the work below:** the execution side (paper broker, next-open fills, kill switch, cost model) is in better shape than the research side. The strategies themselves are single-ticker technical signals with weak or leaky evidence behind them. The highest-value work is not a fancier model — it is (1) fixing the validity problems below, (2) building one honest backtester that shares code with the daily job, and (3) moving from "predict tomorrow's direction for one ticker" to cross-sectional ranking and portfolio-level risk sizing.

---

## 1. Starting point (early November 2026)

This section and section 2 describe the repo before Phase 0 and are kept as background. Current status is in [strategy-results.md](./strategy-results.md).

| Strategy / tool | Where | Status | Wired into daily job? |
|---|---|---|---|
| MA crossover (20/50 SMA golden/death cross) | `trading/signals/ma_crossover.py`, `ai/technical_analysis/ma_signals.py` | Live in paper portfolio | Yes |
| ML movement classifier (3-class next-day / next-week, RandomForest per ticker) | `ai/technical_analysis/movement_classification.py`, `trading/signals/ml_movement.py` | Live; only AAPL has a model | Yes |
| Signal combination (consensus / priority / any) | `trading/signals/combine.py` | Live | Yes |
| RSI overbought/oversold | `ai/technical_analysis/rsi_signals.py` | Research only | No |
| Dual daily+weekly agreement signal | `movement_classification.full_analysis` | Research only | No |
| QVM sector-relative screener | `research/qvm.py` | Snapshot screen, no backtest | No |
| Stock finder (dividend / undervalued / growth) | `research/stock_finder.py` | Snapshot screen | No |
| Valuation models (DCF, EPV, Graham, reverse DCF, multiples) | `ai/fundamental_analysis/valuation_methods.py` | Per-ticker calculator | No |
| Financial-statement classifier | `ai/fundamental_analysis/fin_statement_classifier.py` | Experiment | No |
| Finviz signal classifier | `ai/finviz_classifier/` | Experiment on scraped data | No |
| Mean-variance optimiser (max Sharpe) | `research/analyze_stock_data.py::optimize_portfolio` | Interactive CLI only | No |
| Significant-day analysis (PCA, regression), intraday volatility | `ai/technical_analysis/*sig_days.py`, `intraday_volatility_analysis.py` | Exploratory | No |
| Leveraged-product cost analysis (mini futures, bull/bear) | `research/trading_cost_analysis.py` | Used by research backtester | Optional cost model |

Paper portfolio: 3 tickers (AAPL, MSFT, GOOGL), equal 10 % sizing, long-only, max 10 positions, portfolio kill switch at −5 % day / −20 % drawdown.

---

## 2. Findings

### 2.1 Validity problems (fix before trusting any number)

1. **Weekly target leaks today's return.** `prepare_classification_data.py:16` computes the weekly label as `pct_change(periods=5).shift(-4)`, i.e. `Close[t+4] / Close[t-1] − 1`. That window includes the move from `t-1` to `t`, which is exactly the `prev_day_return` feature. The weekly model can "predict" part of its label from a feature. It should be `shift(-5)` (`Close[t+5] / Close[t] − 1`). Same pattern in `nn_predictor.py:18`. Every weekly accuracy number, and the daily+weekly agreement signal, is inflated by this.
2. **Shuffled split in the financial-statement classifier.** `fin_statement_classifier.py:229` uses a random stratified `train_test_split` over pooled tickers and dates, so test rows sit between training rows in time and share dates across tickers.
3. **CV without purge or embargo.** `classifier_comparison.py` uses `TimeSeriesSplit(n_splits=5)` with no gap. With 5-day overlapping labels, the last training rows of each fold share return days with the first test rows. The scaler is also fitted on the full training set before CV rather than inside each fold.
4. **Holdout reused for model selection.** `compare_variants` ranks variants by holdout accuracy and reports the winner's holdout accuracy — a selection-biased estimate. There is no untouched final test period.
5. **Deployed model ignores the most recent 20 % of data.** The `/api/v1/train` path calls `train_classifier_single_stock` with the default `eval_split=0.2`, so the saved model is fitted on the oldest 80 % only. Nothing ever retrains it afterwards.
6. **Survivorship bias in pooled training.** S&P 500 mode trains on today's constituents (Wikipedia scrape) over 10–20 years of history.
7. **`bfill` on features** (`prepare_classification_data.py:62`) back-fills the warm-up rows from the future. Small, but it should be `dropna`.
8. **Research backtester is not comparable to paper trading.** `portfolio_evaluating.analyze_trading_strategies` enters at the signal day's close (the same close used to compute the features), assumes 10× leveraged mini futures, and uses different cost logic from `trading/cost_models.py`. `simulate_trading` sums per-trade returns with no costs or compounding. Neither reports a buy-and-hold benchmark alongside.

### 2.2 Strategy design weaknesses

- **The prediction target is close to noise.** Next-day direction of a single large-cap from 3–11 price-derived features has very little signal. Models are scored on accuracy/F1, not on what we care about (return after costs, Sharpe, drawdown, turnover).
- **One model per ticker.** ~2 500 rows per model, no cross-sectional information, and a separate training step per watchlist name (only AAPL exists today, so `ml_movement` is a no-op for MSFT/GOOGL).
- **Features are thin.** No market/sector context, no cross-asset features (VIX, rates, index trend), no relative strength, no earnings-calendar awareness. Volatility annualisation is wrong (`sqrt(252/5)` on a daily std) — harmless after scaling but confusing.
- **MA crossover is event-based, not state-based.** It emits BUY only on the cross day. If that run is skipped, the portfolio is full, or the name was added to the watchlist mid-trend, the entry is missed until the next cross — possibly months. 20/50 on single stocks also whipsaws.
- **Consensus mode is really "any non-HOLD".** HOLDs are ignored, so a single ML BUY at 55 % confidence opens a 10 % position. 55 % on an uncalibrated 3-class RandomForest is not a meaningful bar.
- **Two different RSIs.** `helpers.RSI` (Wilder/EWM) and `rsi_signals` (simple rolling mean) disagree; the RSI strategy fires every day the level is beyond the threshold rather than on a cross, and has no trend filter.
- **No portfolio construction.** Fixed 10 % notional per name regardless of volatility or correlation; three highly correlated mega-cap tech names; no cash/benchmark comparison in the daily report. `optimize_portfolio` uses mean historical returns + sample covariance → max Sharpe, which is known to produce unstable, concentrated weights.
- **Fundamental work is disconnected from trading.** QVM, the stock finder and the valuation models produce snapshots from `yfinance.info` (not point-in-time, cannot be backtested) and never feed the watchlist. QVM momentum is raw 52-week change (no skip-month); value is P/E and P/B only; negative forward P/E ranks as "cheapest".

---

## 3. Plan

Each phase is sized so its items can become individual issues / Ralph stories.

### Phase 0 — Make the numbers trustworthy

- [x] Fix weekly label to `shift(-5)`; regression tests assert the label window and that today's return cannot move it. Same fix in `nn_predictor.py`.
- [x] Replace `ffill().bfill()` with dropping rows whose features cannot be computed. `predict_latest` now refuses to predict when the latest bar is one of them.
- [x] Time-based split in `fin_statement_classifier` (`split_by_report_date`).
- [x] Purged walk-forward CV (`purged_time_series_cv`, gap = label horizon); scaler inside an sklearn `Pipeline` so it is fitted per fold. Used by `compare_classifiers`. Holdout splits take `label_horizon` and purge train rows whose labels reach into the holdout.
- [x] Three-way temporal split (`temporal_three_way_split`): `compare_variants` ranks on validation and scores only the winner on the final test period (`--validation-months`).
- [x] `/api/v1/train` evaluates on models that never saw the holdout, then saves models fitted on all labelled data; metadata records `trained_through`, `training_samples` and the holdout metrics.
- [x] Remove the mutable default `classifier=RandomForestClassifier(...)` arguments.
- [x] `compute_holdout_metrics` pairs daily and weekly predictions by date (they were paired by position, which misaligned them at the end of the series).
- [x] Re-run `stock-analysis-evaluate variants` — results below.
- [x] Saved per-ticker models (`models/AAPL_*`, February 2025, old pipeline) are no longer used: `ml_movement` was taken out of `config/portfolio.yaml` (D1). Retrain with `POST /api/v1/train/<ticker>` before putting it back.
- [x] Survivorship bias: `--universe sp500` uses historical index members rebuilt from the Wikipedia change log (`market_data/index_membership.py`). Yahoo has no prices for many delisted names, so part of the bias remains; the report shows the coverage per year.

**Before / after** — `stock-analysis-evaluate variants --ticker ^GSPC --holdout-months 12`, winning variant `threshold_1pct_extra`, same test period (from 2025-11-06, 252 days):

| Metric | Before | After |
|---|---|---|
| Daily accuracy | 77.38 % | 77.78 % |
| Weekly accuracy | 48.81 % | 40.64 % |
| Combined accuracy | 78.57 % | 78.63 % |
| Combined signal rate | 0.79 % | 0.81 % |

Reading the numbers: weekly accuracy fell by about eight points once the label stopped containing a feature. The ~78 % daily and combined accuracy is very unlikely to be skill — at a 1 % threshold most index days are "neutral" and the combined signal fires on under 1 % of days, which is what a model that rarely leaves the majority class looks like (the majority-class baseline was not computed here; add it to the report in Phase 1). Ranking variants by accuracy therefore rewards the widest threshold; Phase 1 replaces it with return-based metrics against a benchmark. One ticker and one test year — indicative only.

### Phase 1 — One honest backtester

The paper-trading loop already has the right shape (decide at close → fill at next open → costs). Reuse it instead of maintaining a second simulator.

- [x] `stock_analysis/backtest/` engine that replays history day by day through the existing `SignalStrategy.evaluate` → `combine_signals` → `decide` → `EquityCostModel` path with an in-memory portfolio state. Do not change the `DecisionResult` / `FillResult` contracts.
- [x] Standard report for every strategy: CAGR, volatility, Sharpe, Sortino, max drawdown, turnover, cost drag, exposure, hit rate — always next to buy-and-hold of the same universe and SPY.
- [x] Walk-forward mode for ML strategies (`ml_walk_forward`: retrain every N sessions on an expanding window, predict only the sessions that follow).
- [x] Guard against over-fitting to the backtest: every configuration is logged to `data/backtests/runs.jsonl`; deflated Sharpe ratio once two or more configurations exist for the same universe and period; block-bootstrap interval on Sharpe and on the comparison with buy-and-hold; probability of backtest overfitting (combinatorially symmetric cross-validation over ten blocks) from the daily returns saved with each logged run.
- [x] `stock-analysis-evaluate backtest --strategies … --tickers …` CLI; the leveraged mini-future simulation is opt-in (`train --leveraged-sim`).
- [x] Benchmark-relative return in the daily paper report (`defaults.benchmark`, SPY by default).
- [x] Majority-class baseline next to classifier accuracy in `variants` output and in `compute_holdout_metrics`.
- [x] RSI (`rsi`) and the ensemble classifier (`ensemble_walk_forward`) run through `backtest`; the legacy `strategies` command is removed.

**Phase 1 results — first baseline (2026-11-10).** AAPL, MSFT, GOOGL from `config/portfolio.yaml`, 2016-11-10 to 2026-11-09 (2512 sessions), $100,000, fills at next Open, costs from the config.

| | MA crossover 20/50 | ML walk-forward (retrain every 63 sessions) | Buy & hold (universe) | Buy & hold (SPY) |
|---|---:|---:|---:|---:|
| CAGR | 4.00 % | 4.95 % | 26.84 % | 15.11 % |
| Sharpe | 0.77 | 0.88 | 1.08 | 0.87 |
| Max drawdown | −12.00 % | −9.55 % | −34.33 % | −33.72 % |
| Cost drag (share of initial cash, whole period) | 1.12 % | 4.31 % | — | — |
| Resamples where Sharpe beats universe buy & hold | 5 % | 8 % | — | — |

Reading the numbers: neither strategy beats holding its own universe on risk-adjusted return, so by the success criterion in section 4 neither would be promoted today. Both are invested only about 20 % of the time on average (the ML run: 19.73 %), which explains the low return and the shallow drawdowns more than any timing skill does: position sizing is 10 % per ticker over three tickers, so most cash sits idle. That makes sizing and universe width (Phase 2) the first thing to fix before judging the signals themselves. The universe is three stocks picked with hindsight, so the buy-and-hold column is flattered; SPY is the fairer yardstick, and against it the strategies have a similar Sharpe at a third of the return. These two runs were made with `--no-log` and are not counted as trials.

### Phase 2 — Improve what we have

**Trend following**
- [x] State-based trend signal (`trend_state`): BUY for as long as the uptrend holds, SELL for as long as it is broken. `decide()` skips a BUY when already long and a SELL when flat, so a missed run, a full portfolio or a ticker added mid-trend is corrected on the next run.
- [x] Time-series momentum (average of 3/6/12-month returns) with the price above its own 200-day average for entry, plus an optional market-regime filter (`regime_filter`: no new BUYs while SPY is below its 200-day average). Evaluated on 20 ETFs — results below.
- [x] Trailing stops: `portfolio.stop_type: atr_trailing | pct_trailing`; the stop level also blocks re-entry. A no-trade band for `trend_state` (`trend_entry_threshold` / `trend_exit_threshold`).

**Phase 2 results — trend following on the ETF universe (2026-11-10).** `config/portfolio-etf-trend.yaml`: 20 ETFs (US equity and sectors, international, bonds, gold, commodities, property), 2016-11-10 to 2026-11-09, $100,000, fills at next Open, $1 commission + 0.05 % slippage. The four runs are missing from the current trial log (checked 2026-12-30), so the tries counted in later reports leave them out.

| | A: MA cross 20/50, fixed 5 % | B: `trend_state`, fixed 5 % | C: `trend_state`, vol-target | D: C + regime filter | Buy & hold (universe) | Buy & hold (SPY) |
|---|---:|---:|---:|---:|---:|---:|
| CAGR | 5.29 % | 6.62 % | 7.11 % | 6.84 % | 11.59 % | 15.11 % |
| Volatility | 7.71 % | 8.50 % | 8.20 % | 8.16 % | 14.30 % | 18.03 % |
| Sharpe | 0.71 | 0.80 | 0.88 | 0.85 | 0.84 | 0.87 |
| Max drawdown | −14.81 % | −13.43 % | −12.71 % | −12.67 % | −28.45 % | −33.72 % |
| Avg exposure | 64 % | 76 % | 81 % | 79 % | 100 % | 100 % |
| Trades | 1070 | 1130 | 930 | 870 | — | — |
| Resamples where Sharpe beats universe buy & hold | 25 % | 36 % | 55 % | 50 % | — | — |

Reading the numbers:
- Against the Phase 1 baseline the portfolio is now actually invested (about 80 % against 20 %) and CAGR went from 4–5 % to about 7 %.
- The best variant (C) has the same risk-adjusted return as buying and holding the same ETFs (Sharpe 0.88 against 0.84) with less than half the drawdown and about 60 % of the return. The bootstrap puts it ahead of buy-and-hold in 55 % of resamples — a coin flip. This is what trend following usually delivers: a smoother ride, not a higher return, in a decade when almost everything went up.
- The state-based signal beats the 20/50 cross (0.80 against 0.71 at the same sizing), and volatility sizing adds a little more. The regime filter did not help here: each ETF's own trend rule already keeps it out of falling markets.
- With four configurations the probability of backtest overfitting is 49 %, so the order between B, C and D is not reliable. Do not tune further on this period.
- By the success criterion in section 4 this is **not yet a promotion**: C is ahead of its universe only within noise, on a period that was also used to compare the variants. It is a reasonable candidate for a second paper portfolio run side by side with the existing one (it uses its own portfolio name), judged on what it does from here on.
- `trend_state` wins only 31 % of its round trips and trades each ETF about every four months — many small losses around the point where momentum crosses zero. A wider no-trade band is the obvious next experiment, but it has to be tested on a period not used here.

**Found on the way:** several BUYs decided in the same run each saw the full cash balance and all free slots, because orders fill the next day. With three tickers at 10 % this never mattered; with twenty it let the portfolio queue more than its cash and more than `max_positions`. Both the daily job and the backtester now count orders already queued in the run (`with_queued_order`).

**Phase 2 results — second round (2026-11-12).** Test protocol (D3): variants are compared on 2007-03-01 to 2016-11-09; only the best one is then run once on 2016-11-10 to 2026-11-09, which was already used in the first round and is not used for choosing any more.

ETF trend portfolio (`config/portfolio-etf-trend.yaml`), tuning period 2007-03-01 to 2016-11-09 (2,444 sessions, includes 2008):

| | V0: config as is | V1: no-trade band ±2 % | V2: ATR trailing stop | V3: HRP sizing | V4: band + ATR stop | Buy & hold (universe) | Buy & hold (SPY) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAGR | 4.71 % | 4.93 % | 2.12 % | 2.86 % | 2.14 % | 6.20 % | 6.76 % |
| Volatility | 7.70 % | 7.69 % | 6.81 % | 3.33 % | 6.78 % | 14.92 % | 21.08 % |
| Sharpe | 0.64 | 0.66 | 0.34 | 0.86 | 0.35 | 0.48 | 0.42 |
| Max drawdown | −11.68 % | −11.41 % | −15.12 % | −6.08 % | −14.33 % | −41.00 % | −55.19 % |
| Trades | 714 | 350 | 2,698 | 812 | 2,512 | — | — |
| Cost drag | 3.13 % | 1.43 % | 12.80 % | 2.28 % | 12.09 % | — | — |
| Resamples where Sharpe beats universe buy & hold | 70 % | 73 % | 32 % | 86 % | 32 % | — | — |

Probability of backtest overfitting over the five: 1 %, so the order is stable within this period. Final check of the winner (V3, HRP) on 2016-11-10 to 2026-11-09: CAGR 3.76 %, volatility 5.12 %, Sharpe 0.75, max drawdown −11.33 %, against Sharpe 0.84 for buy-and-hold of the same ETFs and 0.85 for the config as is (run D above). It beats buy-and-hold in 36 % of resamples.

Reading the numbers:
- **The config as is (V0) passed a real out-of-sample test.** It was chosen on 2016–2026; on 2007–2016, which it never saw, it beat buy-and-hold of its universe (Sharpe 0.64 against 0.48, in 70 % of resamples) with a drawdown of −12 % against −41 %. Together with 2016–2026 (a tie on Sharpe, half the drawdown) this is the best evidence in this document. The paper portfolio keeps this config.
- **HRP did not carry over.** On 2007–2016 it won by holding mostly bonds during a bond bull market (3 % volatility). On 2016–2026 it lost to buy-and-hold. Not adopted.
- **The no-trade band halves trading and cost** for about the same result. A cheap improvement, but too small to separate from noise. Switched on in the paper config on 2026-12-30 after a check on 2016–2026 (O4, below).
- **The trailing stops as built hurt badly** (cost drag 12–13 %). The stop level trails the highest close of the last 63 sessions regardless of entry, and re-entry is allowed as soon as the price is back above it, so a state-based BUY buys straight back and is stopped out again. A stricter re-entry rule was tested and not adopted (O1, below). Stops are opt-in; nothing live uses them.

**O1: stricter re-entry after a trailing stop (tested, not adopted, 2026-12-29).** The prototype adds a second, higher price level that must be reached before buying: `high − fraction × (high − stop)`, where `high` is the highest close of the last 63 sessions. A fraction of 1 is the current rule; 0 requires a new 63-session closing high. ETF trend portfolio, ATR stop, 2007-03-01 to 2016-11-09, run under the new rules (cash interest, Sharpe above the T-bill rate), so these numbers cannot be compared with the table above. The runs were made with `--no-log`.

| | No stop (config as is) | ATR stop, fraction 1 (current rule) | Fraction 0.5 | Fraction 0 |
|---|---:|---:|---:|---:|
| CAGR | 4.76 % | 2.23 % | 2.37 % | 1.79 % |
| Sharpe (excess) | 0.57 | 0.27 | 0.32 | 0.25 |
| Max drawdown | −11.68 % | −15.40 % | −13.34 % | −11.44 % |
| Trades | 722 | 2,726 | 1,495 | 1,065 |
| Cost drag | 3.18 % | 13.08 % | 7.33 % | 5.23 % |
| Avg exposure | 74 % | 63 % | 56 % | 47 % |

- The rule does reduce churn: trades and cost drag fall by 44–61 %.
- **Every version with a stop still loses clearly to no stop.** CAGR and Sharpe are 38–56 % of the no-stop values. Only fraction 0 matches the drawdown without a stop, and it does so with far less money invested.
- The level blocks every new BUY, including first entries, because `decide()` does not know whether a stop was hit. This probably explains part of the lower exposure.
- The prototype was not merged: it would add a setting that no portfolio should use. The stop code is unchanged. No further stop tuning on this period.

Pooled model (`ml_pooled`, `config/research-pooled.yaml`), one untuned run with default parameters: 150 tickers drawn at random from all 884 S&P 500 members since 1976, of which 105 have Yahoo prices, traded only while they were index members; 2016-11-10 to 2026-11-09.

| | `ml_pooled` | Buy & hold (members, equal weight) | Buy & hold (SPY) |
|---|---:|---:|---:|
| CAGR | 7.66 % | 13.72 % | 15.11 % |
| Volatility | 16.20 % | 18.19 % | 18.03 % |
| Sharpe | 0.54 | 0.80 | 0.87 |
| Max drawdown | −37.86 % | −39.20 % | −33.72 % |
| Turnover / cost drag | 9.2×/yr / 8.39 % | — | — |
| Avg exposure | 50 % | 100 % | 100 % |

- **It fails.** The model ranks a little better than chance (mean daily rank IC 0.013; the top 10 names beat the universe by 0.25 % per 10 sessions before costs; 2025 was the only strong year), but after costs and with half the money idle it trails buy-and-hold in 94 % of resamples. Calibration works (the predicted probabilities match observed frequencies by decile), so the model knows how little it knows.
- Volatility and beta features carry the most weight; momentum features matter less than expected.
- This run used `--no-kill-switch`. The first run with the config's risk limits tripped the kill switch on 2020-03-09 (a 6.7 % day) and bought nothing for the next six years; both runs are logged trials.
- Survivorship bias is reduced, not gone: Yahoo has no prices for 45 of the 150 sampled names (mostly acquired or delisted companies), and coverage of members is 61–71 % before 2017.

QVM (`qvm`) was first run on real data on 2026-12-30 and not adopted; see [O2](#o2-qvm-baseline-not-adopted-2026-12-30).

**ML movement model**
- [x] One pooled cross-sectional LightGBM model for the whole universe (`ai/cross_sectional/`, `ml_pooled` in the backtester), retrained walk-forward.
- [x] Target: top fifth of the 10-session forward return among that date's members (`labels.py`). Triple-barrier not done.
- [x] Features: momentum and reversal over several horizons, volatility and volume regime, distance from the 52-week high, beta-adjusted market and sector relative strength, ranked per date; VIX, 10-year yield and index trend as levels. Days since earnings is supported but off by default (free earnings history is too short).
- [x] Isotonic calibration on a held-out validation year; the entry threshold is the one that earned most net of costs there, or none.
- [x] `retrain-pooled`: champion/challenger retraining, meant for cron / Task Scheduler. Nothing in the daily job reads the saved model yet.
- [x] Gain share and SHAP contribution per feature, rank IC per year and a walk-forward calibration table in the backtest report.

**Signal combination**
- [x] `signal_mode: quorum` (N of M agree, none disagree) and `score` (weighted blend of per-strategy scores, with smaller positions for weaker blends). Existing modes unchanged.

**QVM / fundamentals**
- [x] QVM factors: 12-1 momentum, value as a composite of yields, quality with gross profitability, accruals and earnings stability; winsorised and ranked within sector (`factors/`).
- [x] Point-in-time fundamentals from EDGAR (`ai/fundamentals/point_in_time.py`): known from filing date plus a lag, trailing twelve months from quarterlies, restatements do not leak backwards. Needs `EDGAR_IDENTITY`.
- [x] Monthly-rebalanced QVM strategy in the backtester (`qvm`) and `qvm-watchlist` for a positions snippet.
- [x] EPV / reverse-DCF margin of safety with sector discount rates, as an optional value input (`qvm_margin_of_safety`).

**Portfolio construction and risk**
- [x] Volatility-targeted position sizing per position (`portfolio.sizing: vol_target`: weight = `risk_per_position` / annualised volatility, capped at `max_position_pct`). Rebalancing and a portfolio-level volatility target were added later (next two items).
- [x] `portfolio.sizing: min_variance | hrp` on a Ledoit-Wolf-shrunk covariance (PyPortfolioOpt); `target_volatility` for the portfolio as a whole.
- [x] `max_sector_pct`, a correlation cap on new positions, `rebalance_band` with a minimum trade size, and a 1 % cash buffer. No explicit turnover budget: the band and the minimum trade size are what limit turnover.
- [x] Wider universe as a separate config (`config/portfolio-etf-trend.yaml`, 20 liquid ETFs, portfolio name `paper-etf-trend`). The `trader` service runs it next to `config/portfolio.yaml` (D2).

### Phase 3 — Modern approaches worth exploring

Ordered by expected value for a hobby-scale, daily-bar, free-data setup. Each is a spike: build it in the Phase 1 backtester, compare against the Phase 2 baseline, adopt only if it survives costs out of sample.

| Approach | What it is | Why it fits here | Caveat |
|---|---|---|---|
| ~~**Cross-sectional learning-to-rank**~~ | LightGBM `lambdarank` ranking stocks per date; trade top-k | Spiked 2026-11-12, see below: a volatility bet, not adopted | Needs a universe of 100+ names |
| **LLM text signals** (next spike) | An LLM reads 10-K/10-Q changes and 8-Ks and returns fixed scores; the scores are features next to QVM | The only item here that adds information not already in prices; EDGAR adapter exists; filings are free and timestamped | The model may already know what happened next, so only filings after its training cutoff count as evidence. Spec: [Filing-score logger](#filing-score-logger-spec) |
| **Meta-labeling** | Keep a simple primary signal (trend/QVM); a second model predicts whether *that signal's* trade will pay off and sizes accordingly | Reuses existing signals; easier problem than raw direction | Needs enough primary-signal trades to train on. The ETF portfolio makes too few, see the [roadmap](./strategy-roadmap.md#not-now) |
| **Regime detection** | Hidden Markov model or simple vol/trend states to scale exposure | statsmodels already present in `diagnostics/`; improves drawdown more than return | Keep it to 2–3 states; easy to over-fit |
| **Post-earnings drift and revisions** | Earnings surprise, guidance and estimate-revision signals | Well-documented anomaly; EDGAR 8-K dates are free | Consensus-estimate history is limited on free sources |
| **Additional factor sleeves** | Low-volatility / betting-against-beta, short-term reversal, 52-week-high | Cheap to add once the ranking backtester exists; diversify momentum | Reversal is turnover-heavy; cost-sensitive |
| **Pairs / statistical arbitrage** | Cointegration-based spread trading | Stationarity helpers already exist | Needs shorting; current portfolio is long-only |
| **Conformal prediction** | Distribution-free prediction intervals; trade only when the interval excludes zero | Principled replacement for the hand-set confidence threshold | Coverage guarantees weaken under regime shift |
| **Time-series foundation models** | Pretrained forecasters (Chronos, TimesFM, etc.) zero-shot on returns or volatility | Low effort to benchmark | Evidence for return forecasting is weak; volatility forecasting is the more promising use |
| **Oslo Børs factor strategies** | Run QVM/momentum on Norwegian equities | `oslo_tickers.py` exists | Titlon's price data is open only to member institutions. Liquidity and spreads are much worse than US large-cap |

**Learning-to-rank spike (2026-11-12).** `--set pooled_objective=lambdarank` trains an `LGBMRanker` on the pooled model's features, with each date as one query and five forward-return quantile grades as relevance. It has no calibration and no threshold. As a control, `--strategies feature_rank --set rank_feature=vol_63` holds the ten most volatile members with no model. All runs use the full S&P 500 history (884 all-time members, 64–82 % with Yahoo prices), 2007-03-01 to 2016-11-09, 20-session horizon, top 10, `--no-kill-switch`:

| | Classifier | LTR | LTR, exit rank 30 | Screen: top 10 by `vol_63` | Buy & hold (members) | SPY |
|---|---:|---:|---:|---:|---:|---:|
| CAGR | 9.62 % | 19.55 % | 17.39 % | 18.21 % | 8.40 % | 6.76 % |
| Volatility | 21.62 % | 25.61 % | 28.96 % | 34.43 % | 21.69 % | 21.08 % |
| Sharpe | 0.53 | 0.82 | 0.70 | 0.66 | 0.48 | 0.42 |
| Max drawdown | −48.56 % | −51.00 % | −58.45 % | −47.93 % | −54.16 % | −55.19 % |
| Turnover / cost drag | 19.8×/yr / 16.3 % | 29.2×/yr / 42.3 % | 21.8×/yr / 26.9 % | 3.8×/yr / 5.6 % | — | — |
| Rank IC (20 sessions, all days) | −0.007 | −0.012 | −0.014 | −0.000 | — | — |
| Resamples where Sharpe beats members buy & hold | 59 % | 95 % | 87 % | 75 % | — | — |

Probability of backtest overfitting over the four: 40 %.

- **The ranker is not picking stocks. It is betting on volatility.** Its overall rank IC is negative: below zero in 2007, 2008, 2011 and 2012, and above zero in 2009, 2010 and 2016, the high-beta rebound years. Its picks sit at the 87th percentile of 63-day volatility among the day's members (the new "What the picks look like" report section). Volatility and beta are its top features.
- **A one-line screen does most of the same.** Holding the ten most volatile members earns 18 % a year with a seventh of the ranker's trading cost. The ranker's higher Sharpe comes from lower volatility than the raw screen, not from better picks: the screen's top 10 beat the universe by 1.9 % per 20 sessions, the ranker's by 1.3 %.
- **Survivorship flatters exactly this bet.** About a third of the 2007 members have no Yahoo prices, and those are mostly companies that were later delisted, which is where volatile losers end up (O6). A high-volatility tilt on the survivors looks better than it was.
- Not adopted, and not run on 2016–2026: there is no winner to confirm. Next, if this line is continued: neutralise the target so a style tilt cannot win. One option is to grade forward returns divided by each stock's volatility. Another is to rank within volatility buckets. Then judge on rank IC first and backtest returns second.

**Neural net in the pooled model (2026-12-29).** `--set pooled_model=mlp` replaces LightGBM with the average of five small neural nets (32 and 16 units). Rows, features, label, purge, calibration and threshold are the same. Full S&P 500 history, 2007-03-01 to 2016-11-09, 20-session horizon, top 10, `--no-kill-switch`. The net's settings were fixed before the run and not tuned.

Ranking skill was the test chosen beforehand. Scores are averaged over three seeds per model; the intervals are 95 % block-bootstrap intervals (60-session blocks):

| | LightGBM | Neural net | Difference (net − LightGBM) |
|---|---:|---:|---:|
| Rank IC | −0.008 (−0.043 to 0.024) | −0.005 (−0.043 to 0.034) | 0.003 (−0.014 to 0.019) |
| Rank IC with 63-day volatility held constant | −0.004 (−0.021 to 0.012) | −0.000 (−0.022 to 0.021) | 0.004 (−0.010 to 0.019) |
| Top 10 vs universe, per 20 sessions, before costs | 0.76 % (−0.02 % to 1.59 %) | 0.07 % (−0.74 % to 0.90 %) | −0.69 % (−1.41 % to −0.00 %) |
| Volatility percentile of the top 10 | 91st | 90th | |

Backtest after costs, one seed each:

| | LightGBM | Neural net | Buy & hold (members) | SPY |
|---|---:|---:|---:|---:|
| CAGR | 6.72 % | 8.08 % | 8.43 % | 6.76 % |
| Sharpe | 0.37 | 0.43 | 0.46 | 0.39 |
| Max drawdown | −48.02 % | −40.11 % | −54.08 % | −55.19 % |
| Turnover / cost drag | 21.2×/yr / 16.4 % | 25.7×/yr / 20.6 % | — | — |
| Resamples where Sharpe beats members buy & hold | 36 % | 47 % | — | — |

- **Neither model ranks stocks better than chance, and the net does not beat LightGBM at it.** Their rankings are also much alike (rank correlation 0.81), and averaging the two does not help (rank IC −0.006).
- **The net's higher backtest Sharpe is not evidence of skill.** Its top 10 did no better than the universe. The gap is small, comes from one seed, and about half the money sits in cash in both runs.
- Both models mostly pick volatile stocks, as the ranker did.
- Not adopted, and not run on 2016–2026. The limit is what the price features contain, not the type of model, which supports spending the effort on fundamentals (O2) and text (O7).
- The classifier's figures differ from the learning-to-rank table above (CAGR 9.62 % there): that run used the engine from before ended holdings were paid out and cash earned interest, and its Sharpe was not measured above the T-bill rate. The price data and member list may also have changed since.

**Volatility-neutral labels (O5, 2026-12-30).** The plain label, "top fifth by forward return", rewards finding volatile stocks. `--set pooled_label=...` offers three labels that are about equally likely for calm and volatile stocks:

- `vol_scaled`: top fifth by relative return divided by trailing 63-day volatility.
- `vol_bucket`: top fifth by return within five groups of similar volatility.
- `triple_barrier`: the relative return reaches +1 standard deviation (volatility over the horizon) before −1.

Rules, written down before the first run: full S&P 500 history, 2007-03-01 to 2016-11-09, 20-session horizon, top 10, `--no-kill-switch`, LightGBM with unchanged settings, scores averaged over three seeds. Barrier width, bucket count and volatility window are not tuned. A label goes on to a single run on 2016–2026 only if (1) its rank IC with volatility held constant is above zero with a 98.3 % block-bootstrap interval (95 % shared over three tries), and (2) its backtest Sharpe after costs beats buy and hold of the members. If several pass, the one with the highest such rank IC goes on. If none does, 2016–2026 is not touched.

Ranking skill, seed-averaged scores, prices cut off at 2016-11-09. The intervals are 98.3 % block-bootstrap intervals (60-session blocks):

| | Plain label | `vol_scaled` | `vol_bucket` | `triple_barrier` |
|---|---:|---:|---:|---:|
| Rank IC, volatility held constant | −0.002 | −0.003 | −0.000 | −0.006 |
| Its interval | −0.023 to 0.017 | −0.024 to 0.018 | −0.019 to 0.017 | −0.025 to 0.016 |
| Rank IC | −0.008 | −0.010 | −0.004 | −0.014 |
| Top 10 vs universe, per 20 sessions, before costs | 0.69 % | −0.10 % | 0.69 % | 0.14 % |
| Volatility percentile of the top 10 | 91st | 44th | 74th | 39th |

Backtest after costs, one seed each:

| | Plain label | `vol_scaled` | `vol_bucket` | `triple_barrier` | Buy & hold (members) | SPY |
|---|---:|---:|---:|---:|---:|---:|
| CAGR | 10.92 % | 2.09 % | 8.29 % | 4.06 % | 8.43 % | 6.76 % |
| Sharpe | 0.58 | 0.17 | 0.47 | 0.28 | 0.46 | 0.39 |
| Max drawdown | −41.91 % | −44.76 % | −48.97 % | −48.38 % | −54.08 % | −55.19 % |
| Turnover / cost drag | 20.6×/yr / 18.9 % | 25.1×/yr / 16.6 % | 25.5×/yr / 21.8 % | 20.3×/yr / 14.3 % | — | — |
| Resamples where Sharpe beats members buy & hold | 71 % | 12 % | 55 % | 24 % | — | — |

- **No label passes the first rule, so none is adopted and 2016–2026 was not touched.** `vol_bucket` narrowly beats buy and hold on Sharpe (0.47 against 0.46), but has no measurable ranking skill.
- **The labels removed most of the volatility bet, and no skill showed up underneath.** The two that took the picks furthest from volatile stocks also have the two weakest backtests. `triple_barrier` overshoots: its label is somewhat more common among calm stocks (22 % in the calmest fifth, 15 % in the most volatile).
- **A single backtest of this model is mostly noise.** With only the random seed changed, the plain label gives Sharpe 0.58, 0.55 and 0.38 (seeds 0, 1, 2; the last two were not written to the trial log). The same configuration gave 0.37 on 2026-12-29. The label code is not the cause: old and new code give identical plain labels. The price data had been downloaded again in between. The plain label's 0.58 is therefore not evidence of an edge, and the single-seed backtests of the ranker and the neural net above deserve the same caution.
- Four approaches on the same price features (classifier, ranker, neural net, neutral labels) have now shown no ranking skill. Further work on this model needs new information, such as text (O7), not another label or model type.

### Role of LLMs

Decided 2026-12-28: use an LLM as a source of features, not as the trader.

| Job | Owner |
|---|---|
| Read filings and return fixed scores | LLM |
| Rank stocks on QVM plus text scores | `factors/` or LightGBM |
| Sizing, stops, kill switch, execution | Existing deterministic code |

- **Why not let the LLM pick trades?** [FINSABER](https://arxiv.org/abs/2505.07078v5) re-tested published LLM strategies over longer periods and more stocks, delisted ones included, and found that the reported advantages often vanish. In a 50-day live test of 21 models, [LiveTradeBench](https://arxiv.org/html/2511.03628v1) found that a high general leaderboard score did not mean better trading.
- **Why use one at all?** Our price features are close to exhausted: the pooled model has a rank IC of 0.013 and the ranker is mostly a volatility bet. Text is new information. [One study](https://arxiv.org/html/2510.26228v1) found that LLM news scores improved a momentum strategy, also after the model's training cutoff, but it assumed costs of 2 bps; our configs use 5 bps plus commission.
- **Why expect little?** [Lopez-Lira and Tang](https://arxiv.org/html/2304.07619v6) report that returns from such signals fell as LLM use spread.
- **Scope:** individual stocks only. The ETF trend portfolio has no company filings to read and stays as it is.

The papers were read as abstracts and excerpts, not in full.

### Filing-score logger: spec

**Goal.** Record what an LLM says about each new filing before the outcome is known. The log is the test data for the text signal. It places no orders, and the daily job does not import it.

**Status 2026-12-28:** built and tested with fakes. Not yet run against EDGAR or the LLM, so section extraction and score quality are unverified; the last two points under "Done when" remain.

**Input**
- 10-K, 10-Q and 8-K filings (with amendments) from current S&P 500 members, fetched through `edgartools`. Needs `EDGAR_IDENTITY`.
- 10-K and 10-Q: Risk Factors and MD&A, compared with the same section of the previous comparable filing (10-K against last year's 10-K; 10-Q against the same quarter last year). Send the changed passages, not the whole document.
- 8-K: the item text and exhibit 99.1 (normally the earnings release) when present.

**Output of the LLM.** JSON checked against a schema. Each score is an integer from −2 (clearly worse for shareholders) to +2 (clearly better), or `null` when the filing does not cover it. `null` is never stored as 0.

| Field | Question |
|---|---|
| `guidance` | Was the outlook raised or cut? |
| `demand` | Are demand, orders or pricing described as better or worse than before? |
| `risk_change` | Were material risks removed (+) or added (−)? |
| `accounting` | Any restatement, impairment, auditor change or control weakness? (0 to −2 only) |
| `liquidity` | Has the debt, covenant or funding position improved or worsened? |
| `tone_change` | Is management's tone more or less confident than in the previous filing? |
| quote | One short verbatim quote per non-null score, stored under `evidence` |

The prompt asks what the text says, never whether the stock will rise. It leaves out ticker, prices and analyst opinion, and replaces the company name with "the company". That reduces recall of known outcomes; it does not remove it.

**Storage.** New append-only table `filing_scores` in `storage/schema.py`:

| Column | Content |
|---|---|
| `accession_no`, `cik`, `ticker`, `form` | Which filing |
| `previous_accession_no` | The filing it was compared with |
| `accepted_at` | EDGAR acceptance time, in UTC |
| `scored_at` | When the LLM answered, in UTC |
| `mode` | `live` when scored within four days of acceptance, otherwise `backfill` |
| `model_id`, `model_cutoff` | Exact model version and its documented training cutoff |
| `prompt_version`, `input_hash` | Version of the prompt; SHA-256 of the text sent |
| `status`, `error` | `ok`, `invalid_output`, `no_text` or `failed` |
| `scores_json`, `raw_response` | Validated scores; the unedited answer |
| `input_tokens`, `output_tokens` | For cost tracking |

Unique on (`accession_no`, `model_id`, `prompt_version`, `input_hash`) for rows with status `ok`. A new model or prompt adds rows; it never overwrites old ones. The database lives under `data/`, which git ignores, so it must be backed up: lost live rows cannot be recreated.

**Code**

| Part | Place |
|---|---|
| Fetch sections; anonymise and diff | `stock_analysis/ai/filing_scores/filings.py`, `text.py` |
| Run loop; "usable from" rule | `stock_analysis/ai/filing_scores/logger.py`, `timing.py` |
| Prompt, schema, validation | `stock_analysis/ai/filing_scores/scoring.py` |
| `FilingScorer` protocol and one LLM adapter | `stock_analysis/ai/filing_scores/scorer.py` |
| Read and write the table | `stock_analysis/storage/filing_score_store.py` |
| Command | `stock-analysis-evaluate score-filings --universe sp500 --since YYYY-MM-DD [--max-filings N] [--dry-run]` |

Run it once each evening from the scheduler of choice, as a process separate from the trader. `--dry-run` lists the filings with an estimated token count, without calling the LLM. `--max-filings` caps the cost of a run. Measure the real cost on 50 filings before scoring the whole index.

**Rules**
1. A score may be used from the first Open after both `accepted_at` and `scored_at`. For `backfill` rows only `accepted_at` applies, and only filings accepted after `model_cutoff` count as evidence.
2. Filing text is untrusted input. The LLM gets no tools, and nothing but schema-valid JSON is kept as a score.
3. A quote in `evidence` that is not found in the text sent makes the row `invalid_output`.
4. A failed filing is recorded and retried on the next run. One failure does not stop the others. A filing with no usable text, or whose answer is invalid, is given up on after three attempts.
5. A refusal is recorded as `invalid_output`. It is not passed to another model, because `model_id` and `model_cutoff` must describe the model that answered.

**Done when**
- Tests cover diffing, schema validation, invented quotes, retries, running twice without duplicates, and the "usable from" rule, all with a fake scorer and no network.
- A person has checked 30 filings against their scores, and scoring the same 30 twice gives the same sign in at least 90 % of the non-null scores.
- It has run on five consecutive trading days without manual help.

**How it will be judged.** Fixed now, before any data exists:
1. The text factor is the plain mean of the non-null scores, ranked within sector. No fitted weights.
2. First test: does it add rank IC over QVM on 20-session forward returns? The 90 % block-bootstrap interval of the added IC must lie above zero.
3. Only then: QVM plus text against QVM alone in the backtester, after costs, followed by the promotion rule in section 4.
4. No decision before 12 months of live rows. For an earlier indication, backfill with an older open-weight model that has a documented cutoff, which gives a longer clean window than a recent model.

### Explicitly not recommended

| Idea | Reason |
|---|---|
| Deep sequence models (LSTM/Transformer) trained from scratch on daily bars | Too little data per asset; tree models on good features win at this scale |
| Reinforcement-learning trading agents | Sample-inefficient, very hard to validate, no edge over supervised + rules here |
| Intraday / high-frequency strategies | Data, latency and cost model are all daily-bar; yfinance intraday history is short |
| Leveraged mini-future / bull-bear execution of ML signals | Financing and spread dominate; the cost analysis in this repo already shows the decay |
| An LLM that picks trades or sizes positions | Cannot be validated on 2007–2026, because the model may know the outcomes; see [Role of LLMs](#role-of-llms) |
| More classifier types in the grid search | Model class is not the bottleneck; labels, features and validation are |

---

## 4. Suggested order

1. Phase 0 in full (small, mechanical, changes every later conclusion).
2. Phase 1 backtest engine + benchmark report.
3. Re-evaluate the current MA and ML strategies in the new engine — this sets the baseline and may show the current ML signal has no edge.
4. Phase 2: state-based trend + vol-targeted sizing + wider universe (largest practical improvement to the paper portfolio).
5. Phase 2: pooled cross-sectional model and point-in-time QVM.
6. Phase 3 spikes, one at a time. Learning-to-rank is done (not adopted). What comes next, new markets included, is in [strategy-roadmap.md](./strategy-roadmap.md).

Success criterion throughout: a strategy is promoted to the paper portfolio only if it beats buy-and-hold of its own universe on risk-adjusted return, net of costs, on a test period that was not used to choose it.

---

## 5. Open tasks

Status on 2026-12-30: Phases 0–2 are done; every checkbox in section 3 is ticked. Results are in the Phase 1 and Phase 2 sections. What is left is listed here in the order it should be picked up. Tooling work (visualisation clean-up, Polars spike) is tracked separately in [issues/README.md](./issues/README.md).

### Backtester check (2026-12-28)

The engine is sound for the ETF portfolio. Stock-universe results are still limited by missing delisted companies (O6).

| Check | Result |
|---|---|
| Test suite | 695 passed |
| Engine forced to stay long SPY, 2016-11-10 to 2026-11-09 (before the fixes below) | CAGR 15.03 % against 15.11 % for buy-and-hold; Sharpe 0.87 for both |
| ETF config as is, 2007-03-01 to 2016-11-09, old rules | CAGR 4.74 %, Sharpe 0.64 (documented: 4.71 %, 0.64). With `--no-cash-interest` the new engine gives the same CAGR, drawdown and 716 trades |
| Same with the ±2 % no-trade band, old rules | CAGR 4.93 %, Sharpe 0.66 (documented: 4.93 %, 0.66) |
| Same with four times the slippage, old rules | CAGR 4.36 %, Sharpe 0.58 |
| ETF config as is, 2016-11-10 to 2026-11-09, old rules | CAGR 6.66 %, Sharpe 0.84 (documented as run D: 6.84 %, 0.85). Cause of the small difference not investigated |

Fixed:
1. **Positions whose price data ends are paid out** on the next session at the last Close, and orders queued in them are dropped. `--delisting-return -0.3` tests a harsher outcome. This rarely matters with Yahoo data: of 664 index members with prices, one has a history that ends before 2026, while 220 have no prices at all. The larger problem is O6.
2. **Idle cash earns the 13-week T-bill rate (`^IRX`), and Sharpe and Sortino are measured above it**, for the strategy and the benchmarks. `--no-cash-interest` gives the old behaviour for cash; the paper portfolio does not credit interest.

ETF config under the new rules:

| | 2007–2016: strategy | Buy & hold (universe) | SPY | 2016–2026: strategy | Buy & hold (universe) | SPY |
|---|---:|---:|---:|---:|---:|---:|
| CAGR | 4.76 % | 6.20 % | 6.76 % | 7.37 % | 11.59 % | 15.11 % |
| Sharpe (excess) | 0.57 | 0.44 | 0.39 | 0.62 | 0.67 | 0.73 |
| Max drawdown | −11.68 % | −41.00 % | −55.19 % | −10.87 % | −28.45 % | −33.72 % |
| Resamples where Sharpe beats universe buy & hold | 65 % | | | 40 % | | |

- The strategy still leads its universe on 2007–2016. On 2016–2026 the earlier tie on Sharpe becomes a small deficit. What holds in both periods is the much smaller drawdown.
- **Sharpe ratios elsewhere in this document use the old rules** (risk-free rate of zero, no interest) and cannot be compared with new runs. Runs logged before the change are flagged in the report until they are rerun.

Still open: slippage is a flat 0.05 %. That is fine for liquid ETFs. For wide stock universes, also report the result at two and four times that cost.

### Decisions taken in Phase 2

| # | Decision | Outcome |
|---|---|---|
| D1 | Keep `ml_movement` in `config/portfolio.yaml`? | Taken out: no edge in the walk-forward backtest, and the only saved models predate the label fix. |
| D2 | Run the ETF trend portfolio in paper trading? | Yes: the `trader` service runs `config/portfolio.yaml` and `config/portfolio-etf-trend.yaml` side by side. |
| D3 | Which period is the untouched test period? | Variants are compared on 2007-03-01 to 2016-11-09; only the winner is run once on 2016-11-10 to 2026-11-09. Both periods have now been used; the next clean test is paper trading, where the first paper-mode reports are dated 2026-12-30. |

### O4: no-trade band adopted (2026-12-30)

`config/portfolio-etf-trend.yaml` now uses `trend_entry_threshold: 0.02` and `trend_exit_threshold: -0.02`. Check on 2016-11-10 to 2026-11-09 with the current backtester, both runs logged:

| | No band | ±2 % band | Buy & hold (universe) |
|---|---:|---:|---:|
| CAGR | 7.37 % | 7.58 % | 11.59 % |
| Sharpe (excess) | 0.62 | 0.65 | 0.67 |
| Max drawdown | −10.87 % | −10.42 % | −28.45 % |
| Trades | 880 | 373 | — |
| Cost drag | 4.49 % | 1.75 % | — |

- The reason to adopt it is cost, not return: 58 % fewer trades here and 51 % fewer on 2007–2016, so the result depends less on the assumed slippage. The difference in return is too small to separate from luck.
- It does not change the conclusion above: the strategy still trails buy-and-hold of its universe on return, and its advantage is the smaller drawdown.
- Paper results from before and after the change follow different rules. If the ETF portfolio was already running, start the O3 review period on the day the band went live.
- `--set trend_entry_threshold=0 --set trend_exit_threshold=0` reproduces the config without the band.

### O2: QVM baseline, not adopted (2026-12-30)

`config/research-qvm.yaml`: S&P 500 members on each date, top 10 % by quality, value and momentum score, re-ranked monthly, equal-sized positions, after costs. The three variants and the rule for picking one (highest Sharpe) were fixed before the first run. All four runs are logged trials, made with `--no-kill-switch`.

The tuning period starts in July 2011, not March 2007: the SEC's machine-readable accounts begin in 2009 for the largest companies and in 2011 for the rest.

Tuning, 2011-07-01 to 2016-11-09:

| | Within sectors (standard) | Across all sectors | Standard + margin of safety | Buy & hold (universe) | Buy & hold (SPY) |
|---|---:|---:|---:|---:|---:|
| CAGR | 9.18 % | 8.72 % | 10.47 % | 12.69 % | 11.62 % |
| Sharpe (excess) | 0.75 | 0.69 | 0.85 | 0.82 | 0.79 |
| Max drawdown | −15.29 % | −15.73 % | −15.05 % | −21.91 % | −18.37 % |
| Trades | 1,158 | 1,062 | 1,112 | — | — |
| Cost drag | 2.43 % | 2.23 % | 2.37 % | — | — |
| Avg exposure | 78 % | 79 % | 78 % | — | — |
| Resamples where Sharpe beats universe buy & hold | 27 % | 15 % | 60 % | — | — |

Final check of the winner, run once, 2016-11-10 to 2026-11-09:

| | Standard + margin of safety | Buy & hold (universe) | Buy & hold (SPY) |
|---|---:|---:|---:|
| CAGR | 8.90 % | 14.14 % | 15.11 % |
| Sharpe (excess) | 0.47 | 0.68 | 0.73 |
| Max drawdown | −33.49 % | −38.15 % | −33.72 % |
| Trades | 2,354 | — | — |
| Cost drag | 5.02 % | — | — |
| Avg exposure | 83 % | — | — |
| Resamples where Sharpe beats universe buy & hold | 1 % | — | — |

- **Not adopted.** The small lead on the tuning period did not carry over. Average exposure of 83 % explains part of the lower return, but not the lower Sharpe ratio.
- **For the text scores (O7), QVM is a weak baseline.** Beating it is not enough: a combined strategy must also beat buy-and-hold of its universe, as the success criterion in section 4 says.
- **Fixed first: hindsight in the ranking.** With `--universe sp500`, `qvm` ranked every all-time member on every date, so it could buy companies before they joined the index. It now ranks only the members on each date.
- Between 313 and 492 names were ranked each month, so thin SEC data is not the cause. About 30 % of the members in 2011 have no Yahoo prices (O6), which flatters both the strategy and buy-and-hold.
- Sector neutrality uses each company's present-day sector.

### Next tasks, in order

O1 (re-entry after a trailing stop) is closed: tested and not adopted, see the second round of Phase 2 results. O4 (no-trade band) is closed: adopted, see above. O2 (QVM baseline) is closed: not adopted, see above. O5 (volatility-neutral labels) is closed: tested and not adopted, see Phase 3.

| # | Task | Size | Notes |
|---|---|---|---|
| O7 | Start collecting with the [filing-score logger](#filing-score-logger-spec) (built 2026-12-28): set the credentials, check 30 filings by hand, then schedule it every evening. Logging only, no trading. | Small | Start early: scores recorded before the outcome is known cannot be recreated later |
| O3 | Review the two paper portfolios after six and twelve months against SPY and their own universes, using the two benchmark sections of the daily report (SPY, and equal-weight buy-and-hold of the portfolio's own tickers since its first session). Both sides include dividends: since 2026-12-29 the paper simulator credits them, and catches up those it missed on positions still open. This is the only test period nothing has been tuned on. | Small, recurring | From 2026-12-30, the date of the first paper-mode reports |
| O6 | Price history for delisted companies. Yahoo has none for about a third of past S&P 500 members, so survivorship bias remains before 2017 (61–71 % coverage). Source chosen 2026-12-30: Sharadar, see [the comparison](#sources-for-delisted-prices-o6) below. Not bought: wait until there is a new stock strategy to test, most likely filing scores (O7). | Medium | A stock strategy that needs it; $299 a year |

The order of these tasks relative to new strategies and markets is in [strategy-roadmap.md](./strategy-roadmap.md).

### Sources for delisted prices (O6)

Compared 2026-12-30. 191 stocks that were index members at some point since 2007 have no Yahoo prices. Coverage is measured by matching those against the vendors' public ticker lists (first and last price date, renamed tickers included). It compares listed date ranges, not the prices themselves.

| | Sharadar | Tiingo | EODHD | Norgate Platinum |
|---|---|---|---|---|
| Covers the membership period, of 191 | 186 fully, 5 partly | 148 fully, 9 partly, 34 not | Not measured (needs an account) | Not measured |
| History from | December 1997 | 1962 (vendor's claim) | 30+ years; no start date given for delisted stocks | 1990 |
| Price, full history | $39 a month or $299 a year | $30 a month or $300 a year | $19.99 a month or $199 a year | $346.50 for 6 months or $630 a year |
| Data after cancelling | Kept after an annual plan or 12 monthly payments, otherwise deleted within 30 days | Must be deleted | Not stated | Must be deleted |
| Access | Web API and bulk files | Web API | Web API | Updater runs on Windows only |

- **Choice: Sharadar.** In its own index history, every member had prices on each of ten dates checked, one every third year from 1999 to 2026. It also includes S&P 500 membership since 1998, which could replace the list rebuilt from Wikipedia, delisting reasons, and prices adjusted for splits and dividends.
- **Licence limits.** Sharadar is for personal use, and hosted AI services may only be given limited excerpts, never full tables. Scripts on our own machine may process everything, so a coding agent must not print or read bulk data. Norgate does not allow personal AI accounts to be used with its data. Tiingo's free plan allows neither storing the data nor backtesting.
- **Why not now.** QVM and the pooled model failed on data that survivorship bias most likely flatters, so better data is unlikely to rescue them, and the ETF portfolio does not need it.
- Match on company and dates, not ticker alone: tickers are reused, and Sharadar adds a number to the older company's (`LSI` is Life Storage; the former index member LSI Corporation is `LSI1`).
- Vendor pages: [Sharadar pricing](https://sharadar.com/pricing) and [terms](https://sharadar.com/terms), [Tiingo pricing](https://www.tiingo.com/about/pricing) and [terms](https://www.tiingo.com/tos), [EODHD pricing](https://eodhd.com/pricing) and [delisted data](https://eodhd.com/financial-apis/delisted-stock-companies-data), [Norgate packages](https://norgatedata.com/stockmarketpackages.php) and [FAQ](https://norgatedata.com/faq.php). Check prices and terms again before buying.

### Small fixes

| # | Fix | Where |
|---|---|---|
| F5 | `pd.Timedelta(days=…)` warns about the NumPy "generic" unit under Python 3.14 (also inside `pandas_market_calendars` and `exchange_calendars`). Recheck after the next pandas / NumPy upgrade. | `stock_analysis/research/analyze_stock_data.py:75-76` |
