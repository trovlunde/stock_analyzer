# Strategy and model results

What has been built, what has been tested, and what came out of it. Status on 2026-12-30. Methods, rules and full tables are in the [strategy improvement plan](strategy-improvement-plan.md); what to try next is in the [roadmap](strategy-roadmap.md).

**In short:** nothing tested so far has beaten buy-and-hold of its own universe on risk-adjusted return, after costs, in a period that was not used to choose it, and also held up in the other period. The best candidate is ETF trend following. It earns less than buy-and-hold but has had much smaller losses in both periods. No stock-picking model has shown any skill.

## How to read the numbers

- **Universe** is equal-weight buy-and-hold of the same tickers. It is the yardstick for every strategy.
- **Old rules / new rules:** since 2026-12-28 the backtester pays interest on idle cash and measures Sharpe above the T-bill rate. Sharpe ratios from before and after cannot be compared, so each row says which applies.
- **Win rate** is the share of bootstrap resamples in which the strategy's Sharpe beats that of its universe. 50 % is a coin flip.
- "First period" is 2007-03-01 to 2016-11-09, "second period" 2016-11-10 to 2026-11-09. QVM's first period starts in July 2011.

## In paper trading

| Portfolio | Strategy | Verdict from backtests |
|---|---|---|
| `paper-us` (`config/portfolio.yaml`) | `ma_crossover` 20/50 on AAPL, MSFT and GOOGL | Failed. Kept running as a baseline, not because it works |
| `paper-etf-trend` (`config/portfolio-etf-trend.yaml`) | `trend_state`, volatility sizing, regime filter, ±2 % no-trade band, 20 ETFs | Smaller losses, not higher return |

There are no paper results to report yet. The first paper-mode reports for both portfolios are dated 2026-12-30, with all money in cash and no trades. The earlier reports (2026-06-10 and 2026-11-10) were dry runs.

## ETF trend following

20 US-listed ETFs. "Diluted universe" is a control: buy-and-hold of the same ETFs mixed with T-bills until its volatility equals the strategy's.

| Test | Rules | CAGR | Sharpe | Max drawdown | Universe: CAGR / Sharpe / drawdown | Win rate |
|---|---|---:|---:|---:|---|---:|
| First period, no band | New | 4.76 % | 0.57 | −11.68 % | 6.20 % / 0.44 / −41.00 % | 65 % |
| Second period, no band | New | 7.37 % | 0.62 | −10.87 % | 11.59 % / 0.67 / −28.45 % | 40 % |
| Second period, ±2 % band (**current config**) | New | 7.58 % | 0.65 | −10.42 % | 11.59 % / 0.67 / −28.45 % | 45 % |
| First period, ±2 % band | Old | 4.93 % | 0.66 | −11.41 % | 6.20 % / 0.48 / −41.00 % | 73 % |
| First period, no band, four times the slippage | Old | 4.36 % | 0.58 | −12.64 % | 6.20 % / 0.48 / −41.00 % | 61 % |

**Is the smaller drawdown only the effect of holding less risk?** No, not in these two periods (calculated 2026-12-30):

| At the same volatility | First period: CAGR / drawdown | Second period: CAGR / drawdown |
|---|---|---|
| Trend strategy (no band / band) | 4.76 % / −11.68 % | 7.58 % / −10.42 % |
| Diluted universe | 3.72 % / −22.76 % | 7.74 % / −16.64 % |
| Diluted SPY | 3.32 % / −22.51 % | 8.32 % / −15.99 % |

The diluted mixes are rebalanced daily without costs, and were calculated outside the backtester. The same script reproduced the backtester's own universe and SPY figures to within 0.01 percentage points.

Variants that were tried:

| Variant | Period, rules | Result | Decision |
|---|---|---|---|
| ±2 % no-trade band | Both | 51–58 % fewer trades, about the same return | Adopted |
| Regime filter (no buys while SPY is below its 200-day average) | Second, old | Sharpe 0.85 with, 0.88 without | In the config; no measured benefit |
| MA crossover 20/50 instead of `trend_state`, both at fixed 5 % | Second, old | Sharpe 0.71 against 0.80 | Not adopted |
| Fixed 5 % sizing instead of volatility sizing | Second, old | Sharpe 0.80 against 0.88 | Not adopted |
| HRP sizing | Both, old | Sharpe 0.86 in the first period, then 0.75 against the universe's 0.84 in the second | Not adopted |
| ATR trailing stop | First, old | Sharpe 0.34 against 0.64 without; cost drag 12.80 % | Not adopted |
| ATR stop with stricter re-entry | First, new | Best Sharpe 0.32 against 0.57 without a stop | Not adopted, not merged |

## Single-stock signals

AAPL, MSFT and GOOGL, second period, old rules. The three stocks were chosen with hindsight, which flatters the universe column.

| Strategy | CAGR | Sharpe | Max drawdown | Universe: CAGR / Sharpe | Win rate | Decision |
|---|---:|---:|---:|---|---:|---|
| `ma_crossover` 20/50 | 4.00 % | 0.77 | −12.00 % | 26.84 % / 1.08 | 5 % | Fails; still in `paper-us` |
| `ml_walk_forward` (RandomForest per ticker) | 4.95 % | 0.88 | −9.55 % | 26.84 % / 1.08 | 8 % | Fails; `ml_movement` taken out of `paper-us` |

The movement classifier was also scored on accuracy (^GSPC, 12-month holdout): 78 % daily and 41 % weekly. The daily figure is not evidence of skill: at a 1 % threshold most days are "neutral", so a model that nearly always answers that scores high. The score of always answering "neutral" was not calculated for that run.

## Stock ranking on the S&P 500

Historical index members. Yahoo lacks prices for many companies that later left the index, which probably flatters both sides.

| Strategy | Period, rules | CAGR | Sharpe | Max drawdown | Universe: CAGR / Sharpe | Win rate |
|---|---|---:|---:|---:|---|---:|
| `ml_pooled`, LightGBM, 10 sessions ahead, 105 stocks | Second, old | 7.66 % | 0.54 | −37.86 % | 13.72 % / 0.80 | 6 % |
| `ml_pooled`, LightGBM, 20 sessions ahead | First, old | 9.62 % | 0.53 | −48.56 % | 8.40 % / 0.48 | 59 % |
| Same, rerun 2026-12-29 | First, new | 6.72 % | 0.37 | −48.02 % | 8.43 % / 0.46 | 36 % |
| Same, rerun 2026-12-30 | First, new | 10.92 % | 0.58 | −41.91 % | 8.43 % / 0.46 | 71 % |
| Neural net (`pooled_model=mlp`) | First, new | 8.08 % | 0.43 | −40.11 % | 8.43 % / 0.46 | 47 % |
| Label `vol_scaled` | First, new | 2.09 % | 0.17 | −44.76 % | 8.43 % / 0.46 | 12 % |
| Label `vol_bucket` | First, new | 8.29 % | 0.47 | −48.97 % | 8.43 % / 0.46 | 55 % |
| Label `triple_barrier` | First, new | 4.06 % | 0.28 | −48.38 % | 8.43 % / 0.46 | 24 % |
| Learning to rank (`lambdarank`) | First, old | 19.55 % | 0.82 | −51.00 % | 8.40 % / 0.48 | 95 % |
| Learning to rank, exit rank 30 | First, old | 17.39 % | 0.70 | −58.45 % | 8.40 % / 0.48 | 87 % |
| `feature_rank`: ten most volatile stocks, no model | First, old | 18.21 % | 0.66 | −47.93 % | 8.40 % / 0.48 | 75 % |
| `qvm`, within sectors | First, new | 9.18 % | 0.75 | −15.29 % | 12.69 % / 0.82 | 27 % |
| `qvm`, across sectors | First, new | 8.72 % | 0.69 | −15.73 % | 12.69 % / 0.82 | 15 % |
| `qvm` + margin of safety | First, new | 10.47 % | 0.85 | −15.05 % | 12.69 % / 0.82 | 60 % |
| `qvm` + margin of safety, final check | Second, new | 8.90 % | 0.47 | −33.49 % | 14.14 % / 0.68 | 1 % |

**None is adopted.**

- **Price-based models have no measurable ranking skill.** The rank correlation between score and later return (rank IC) was 0.013 in the first run. In the later tests of LightGBM, the neural net and the three labels, every interval included zero.
- **Learning to rank looks best but is a bet on volatile stocks.** Its rank IC is negative (−0.012), and holding the ten most volatile stocks without a model earns nearly the same return.
- **One backtest of the pooled model says little.** Changing only the random seed moved its Sharpe between 0.38 and 0.58.
- **QVM's small lead in the first period disappeared in the second.**

## Built, but no result recorded

No evidence for or against these.

| What | Where | Status |
|---|---|---|
| `rsi` | `trading/signals/rsi.py` | Runs in the daily job and the backtester; no recorded backtest |
| `ensemble_walk_forward` | `backtest/walk_forward.py` | Backtester only; no recorded backtest |
| Signal modes `quorum` and `score` | `trading/signals/combine.py` | No recorded backtest |
| `min_variance` sizing, `target_volatility`, `pct_trailing` stop, sector and correlation caps, `rebalance_band` | `trading/` | No recorded backtest |
| Low-volatility screen (`feature_rank` with `rank_ascending: true`) | `ai/cross_sectional/screen.py` | No recorded backtest |
| LLM filing scores | `ai/filing_scores/` | Tested with fakes only; the local table is empty, so collection has not started |
| `nn_predictor` (MLP per ticker) | `ai/technical_analysis/` | Experiment, no recorded result |
| Financial-statement classifier, Finviz classifier | `ai/fundamental_analysis/`, `ai/finviz_classifier/` | Experiments, no recorded result |
| Stock finder, valuation models, `optimize_portfolio` | `research/`, `ai/fundamental_analysis/` | Research tools on current data; cannot be backtested as they are |

## The trial log is incomplete

`data/backtests/runs.jsonl` (local, not in git) held 33 runs on 2026-12-30. The backtest report counts earlier tries from it, so gaps make a result look better than it should.

- The four first-round ETF runs (A–D in the plan) are not in it. It has two other ETF trend runs from the same day that the plan does not report (Sharpe 0.68 and 0.67, old rules).
- The first-round ML run on AAPL, MSFT and GOOGL was made with `--no-log`. A separate logged run gave Sharpe 0.94.
- Three early trials of the ATR stop with stricter re-entry are in it. The runs reported in the plan, made later under the new rules, are not.

## Keeping this page current

Every evaluated strategy or model gets a row here in the same pull request, also when it fails: period, rules, CAGR, Sharpe, drawdown, the universe's figures, win rate and decision. Run without `--no-log`.
