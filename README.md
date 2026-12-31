# Stock Analysis

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14+.

```bash
# First-time setup (creates .venv and installs dependencies)
uv sync

# Copy environment config
cp .env.example .env
```

After changing `pyproject.toml` dependencies, run `uv sync` again.

### Project plans

- [Strategy results](docs/strategy-results.md) — every strategy and model built or tested, with its result
- [Strategy roadmap](docs/strategy-roadmap.md) — which strategies and markets to try next
- [Strategy improvement plan](docs/strategy-improvement-plan.md) — test rules, full result tables, open tasks
- [Trader container readiness](tasks/trader-container-readiness.md) — coding tasks before the `trader` service runs unattended
- [Architecture](docs/architecture.md) — entry surfaces, layers, import boundaries
- [GitHub issues #1–#13](docs/issues/README.md) — stack tooling epic and child tasks (status per issue)
- [PRD: Stack & tooling improvements](docs/prd-stack-tooling-improvements.md) — problem statement, user stories, implementation & testing decisions
- [Stack & tooling improvements](docs/stack-improvement-plan.md) — phased checklist (dependency hygiene, data sources, ML upgrades)
- [Database cache](docs/database-cache-plan.md) — SQLite cache architecture and phase-2 scope

## Command Line Usage

### Interactive CLI (Recommended for Beginners)

Run the interactive command-line interface:

```bash
uv run python -m stock_analysis.research.main
```

This will start an interactive menu where you can:
1. Single Stock Analysis - Analyze individual stocks
2. Portfolio Analysis - Analyze multiple stocks and optimize portfolio
3. Stock Finder - Find stocks by criteria (high dividend, undervalued, growth)
4. Sector Analysis - Analyze sectors across different markets

### Web API (Flask Application)

Start the Flask web server:

```bash
uv run python -m stock_analysis.web.app
```

The API will be available at `http://localhost:5000` (or the port specified in your `.env` file).

**Available API Endpoints:**
- `GET /` - Landing page
- `GET /movement-analysis` - Movement analysis page
- `GET /health` - Health check
- `GET /api/v1/status` - API status
- `GET /api/v1/models` - List available models
- `DELETE /api/v1/models/cache` - Clear the in-memory model cache
- `POST /api/v1/predict/<model_name>/<model_type>` - Predict with a named model
- `POST /api/v1/train/<ticker>` - Train movement classifier for a ticker
- `GET /api/v1/predict/movement/<ticker>` - Get movement predictions
- `GET /api/v1/models/movement` - List movement classifier models

### Direct Python Script Execution

You can also run individual modules directly:

**Run valuation example:**
```bash
uv run python -m stock_analysis.ai.fundamental_analysis.valuation_example
```

**Run finviz classifier** (requires local scrape data under `finviz_recs/`, not committed to git):
```bash
# From repo root — populates finviz_recs/*.json (Windows: scripts\finviz\finviz_scrape.bat)
uv run python scripts/finviz/finviz_scrape.py

uv run python -m stock_analysis.ai.finviz_classifier.finviz_classifier
```

**Run technical analysis:**
```bash
uv run python -m stock_analysis.ai.technical_analysis.movement_classification
```

### ML Model Evaluation

Compare classifiers with a temporal holdout (train on past, test on recent data):

```bash
# Grid-search all classifiers (sklearn + LightGBM); evaluate best on last 12 months
uv run stock-analysis-evaluate compare --ticker ^GSPC --holdout-months 12 --extra-features

# Run only the LightGBM booster (faster grid-search, leaf-wise trees)
uv run stock-analysis-evaluate compare --ticker ^GSPC --holdout-months 12 --classifier lightgbm

# Run only sklearn ensembles (Random Forest, Voting Classifier, etc.)
uv run stock-analysis-evaluate compare --ticker ^GSPC --holdout-months 12 --classifier "Random Forest" "Voting Classifier"

# Train daily+weekly RandomForest and score them on the holdout
uv run stock-analysis-evaluate train --ticker ^GSPC --holdout-months 6 --extra-features
# Without --holdout-months, evaluation uses the internal chronological 20% test split only
# Add --leveraged-sim for the legacy 10x mini-future profit simulation (off by default)

# Compare dual-RF pipeline variants on the same holdout (features, threshold, RF params)
uv run stock-analysis-evaluate variants --ticker ^GSPC --holdout-months 12
```

**Booster vs ensemble tradeoffs:**

| | LightGBM | sklearn ensembles (RF, Voting) |
|---|---|---|
| Speed | Fast grid-search (leaf-wise growth) | Slower — many tree estimators |
| Tabular data | Often best-in-class on tabular | Competitive; more tuning options |
| Install weight | ~15 MB extra dependency | Bundled with scikit-learn |
| When to prefer | Small dataset, fast iteration, production scoring | Interpretability, no extra deps, voting ensembles |

Use `--classifier lightgbm` for a quick booster benchmark; omit `--classifier` to grid-search all registered classifiers and let CV pick the best.

Interactive CLI (mode 1 with holdout, or mode 5 for classifier comparison):

```bash
uv run python -m stock_analysis.ai.technical_analysis.movement_classification
# Mode 1: enter holdout months when prompted (e.g. 12)
# Mode 5: compare ML classifiers with temporal holdout
# Mode 6: compare dual-RF pipeline variants (baseline, extra features, thresholds, RF depth)
# Mode 2: SP500-trained model — excludes analysis ticker and truncates all tickers at the same holdout cutoff
```

API training with temporal holdout:

```bash
curl -X POST http://localhost:5000/api/v1/train/%5EGSPC \
  -H "Content-Type: application/json" \
  -d '{"period": "10y", "holdout_months": 12, "use_extra_features": true}'
```

### Strategy Backtest

Replays a portfolio config over history with the same rules as the daily job: signals on each session's close, orders filled at the next session's Open, costs and sizing from the config. The report puts the strategy next to buy-and-hold of the same tickers and of SPY.

```bash
# Moving-average crossover on the config's watchlist, last 10 years
uv run stock-analysis-evaluate backtest --strategies ma_crossover

# ML model retrained every 63 sessions on past data only (slow: minutes per ticker-decade)
uv run stock-analysis-evaluate backtest --strategies ml_walk_forward --retrain-every 63

# Other tickers, a fixed window, report saved to a file
uv run stock-analysis-evaluate backtest --strategies ma_crossover \
  --tickers NVDA AMZN JPM --start 2018-01-01 --end 2024-12-31 --output data/backtests/ma.md
```

Reading the report:

- **Strategy vs buy & hold** — CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar; plus trades, hit rate, turnover, cost drag and average exposure for the strategy.
- **Cash and risk-free rate** — idle cash earns the 13-week T-bill rate (`^IRX`, the yield known at the previous close), and Sharpe and Sortino are measured above that rate, for the benchmarks too. `--no-cash-interest` leaves cash at zero, as in the paper portfolio.
- **Price data that ends** — a holding whose history stops for good (acquired, delisted) is paid out on the next session at its last Close. `--delisting-return -0.3` takes a further 30 % off, to see how much a result depends on it.
- **Is it better than chance?** — a block-bootstrap interval for the Sharpe ratio and the share of resamples in which the strategy beats buy-and-hold.
- **Configurations tried** — every run is recorded in `data/backtests/runs.jsonl`. Runs count as tries at the same thing when at least 90 % of their tickers and of their period overlap, however the dates were typed. Once several configurations have been tried, the report adds two checks. The deflated Sharpe ratio discounts the result for the number of attempts. The probability of backtest overfitting splits the period into ten blocks, picks the best configuration on every possible half, and reports how often that pick lands in the bottom half on the remaining blocks: near 0 % means the ranking holds up, 50 % or more means choosing the best backtest is no better than choosing at random. Use `--no-log` for runs that should not count.

`ml_movement` (the saved model) is refused by default because the saved model was trained on the period being tested; use `ml_walk_forward` instead, or `--allow-in-sample-ml` to override.

**Trying a variation without editing the config:** `--set KEY=VALUE` (repeatable) overrides a strategy parameter or, with a `portfolio.` prefix, a portfolio field. Values are parsed as YAML. Each distinct variation is a new logged trial.

```bash
uv run stock-analysis-evaluate backtest --config config/portfolio-etf-trend.yaml \
  --set trend_entry_threshold=0.02 --set portfolio.stop_type=atr_trailing
```

**Strategies only available in the backtester** (they need the whole universe or train as history unfolds):

| Name | What it does |
|---|---|
| `ml_walk_forward` | Per-ticker movement classifier, retrained every `--retrain-every` sessions on past bars only |
| `ensemble_walk_forward` | Same, with the ensemble classifier |
| `ml_pooled` | One LightGBM model for the whole universe (see below) |
| `feature_rank` | Control for `ml_pooled`: holds the `pooled_top_k` members ranked highest on one feature of the pooled panel (`rank_feature`, default `vol_63`; `rank_ascending: true` for lowest first). No model. If it matches the model, the model is a style bet |
| `qvm` | Monthly quality/value/momentum ranking on point-in-time fundamentals (see below) |

**Historical index members:** `--universe sp500` trades the S&P 500 as it was on each date, rebuilt from the Wikipedia change log, so companies that were later removed or delisted take part while they were members. `--universe-sample N` draws N tickers at random from all members ever (not today's members), so a smaller test universe is not picked with hindsight. Price history is cached for a day; `--no-price-cache` skips the cache. The report lists how many members per year had price data — Yahoo has nothing for many delisted names, so some survivorship bias remains.

**Pooled cross-sectional model (`ml_pooled`):** one LightGBM model for the whole universe. It predicts whether a stock ends in the best fifth of its universe over the next 10 sessions, from features ranked per date (momentum and reversal over several horizons, volatility and volume regime, distance from the 52-week high, market- and sector-relative strength) plus VIX, rates and index trend. It is retrained every 63 sessions on labels that were complete by then; probabilities are calibrated on a held-out validation year, and an entry threshold is used only if it earned more after costs on that year. The strategy buys the `pooled_top_k` highest-scored names and sells a holding once it falls below rank `pooled_exit_rank`. The report adds feature importance (gain share and SHAP), rank correlation per year and a calibration table. `config/research-pooled.yaml` is a backtest-only config for it:

```bash
uv run stock-analysis-evaluate backtest --config config/research-pooled.yaml \
  --universe sp500 --universe-sample 150 --period max --start 2016-11-10 --end 2026-11-09 \
  --no-kill-switch
```

**Neural net instead of LightGBM:** `--set pooled_model=mlp` trains a small neural net on the same rows, features and label, with the same calibration and threshold, so the two can be compared directly. It is the average of five scikit-learn MLPs (32 and 16 units) that differ only in their random start. `pooled_mlp_params` overrides its settings (for example `--set "pooled_mlp_params={members: 10, max_iter: 5}"`), and `--set pooled_seed=1` changes the random start of either model. It works with the `binary` objective only. The importance table then shows how much shuffling each feature changes the predicted probability.

**Volatility-neutral labels:** the default label (top fifth by forward return) rewards finding volatile stocks. `--set pooled_label=vol_scaled` ranks relative return divided by trailing volatility, `vol_bucket` ranks within groups of similar volatility, and `triple_barrier` asks whether the relative return reaches +1 standard deviation before −1. They work with the `binary` objective only. None of them showed ranking skill on 2007–2016 (see the [plan](docs/strategy-improvement-plan.md)). The report also gives the rank IC with volatility held constant.

**Learning to rank:** `--set pooled_objective=lambdarank` swaps the classifier for a LightGBM ranker. Each date is one query; the target is the stock's forward-return quantile within that date (`pooled_relevance_grades`, 5 by default), and the model is trained to get the order right, weighting the top of the list most. The features, label horizon, purge and retraining schedule are the same as for the classifier. Ranker scores only mean something as an order within a date. That means no calibration and no entry threshold: the top `pooled_top_k` names are always bought. A validation fold only adds a rank-IC line to the report, so `pooled_validation_sessions=0` lets the model train on the most recent year as well. `pooled_lgbm_params` overrides LightGBM settings (for example `--set "pooled_lgbm_params={lambdarank_truncation_level: 30}"`).

```bash
uv run stock-analysis-evaluate backtest --config config/research-pooled.yaml \
  --universe sp500 --period max --start 2007-03-01 --end 2016-11-09 --no-kill-switch \
  --set pooled_objective=lambdarank --set pooled_horizon=20 --set pooled_validation_sessions=0
```

`--no-kill-switch` matters for long research runs: in a backtest a tripped kill switch blocks new BUYs for the rest of the run (in production someone clears it), so one bad day — 9 March 2020 in this run — can leave the strategy in cash for years and say nothing about the signal.

Retraining on a schedule: `retrain-pooled` trains a new model on data up to today and saves it only if it ranks the latest validation year at least as well as the saved one (`--force` overrides). Nothing in the daily job uses the saved model yet. Scheduling examples (cron, Task Scheduler, Docker) are in `stock_analysis/cli/retrain.py`.

```bash
uv run stock-analysis-evaluate retrain-pooled --universe sp500
```

**QVM on point-in-time fundamentals (`qvm`):** quality, value and momentum ranked within sectors, rebalanced monthly. Fundamentals come from SEC EDGAR filings as they were known on each date (filing date plus a day; restatements do not leak backwards). Needs `EDGAR_IDENTITY="Your Name you@example.com"` in the environment — the SEC requires a contact on every request. Parameters: `qvm_top_fraction`, `qvm_sector_neutral`, `qvm_min_sector_size`, `qvm_margin_of_safety`. With `--universe sp500` only the index members on each date are ranked. `config/research-qvm.yaml` is a backtest-only config for it; start no earlier than mid-2011, when the SEC's machine-readable accounts cover the whole index. It did not beat buy-and-hold (see O2 in the strategy plan). For today's top names as a `positions:` snippet to paste into a config:

```bash
uv run stock-analysis-evaluate qvm-watchlist --universe sp500 --top 20
```

### Filing Scores (LLM, logging only)

Reads new 10-K, 10-Q and 8-K filings, asks an LLM what they say, and appends the scores to the `filing_scores` table. It places no orders; the log is test data for a possible text signal. The full spec and the rules for judging it are in [docs/strategy-improvement-plan.md](docs/strategy-improvement-plan.md#filing-score-logger-spec).

Needs `EDGAR_IDENTITY="Your Name you@example.com"` and Claude API credentials: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`. Filing text is sent to the Claude API, and every scored filing costs tokens.

```bash
# What would be scored, with estimated tokens: no LLM call, nothing stored
uv run stock-analysis-evaluate score-filings --tickers AAPL MSFT --since 2026-11-01 --dry-run

# Score at most 5 filings
uv run stock-analysis-evaluate score-filings --tickers AAPL MSFT --since 2026-11-01 --max-filings 5

# Every evening, from Task Scheduler or cron: current S&P 500 members, last 7 days
uv run stock-analysis-evaluate score-filings --universe sp500
```

A filing is scored once per model and prompt version. The scores live in `data/stock_analysis.db`, which git ignores: **back it up**, because scores made before the outcome was known cannot be recreated.

### Using Python Interactively

You can also import and use functions directly in Python:

```python
# In Python shell or script
from stock_analysis.research.fetch_stock_data import fetch_stock_data
from stock_analysis.research.analyze_stock_data import analyze_stock_data
from stock_analysis.ai.fundamental_analysis.valuation_methods import StockValuation

# Fetch and analyze a stock
df, events = fetch_stock_data('AAPL', period='1y')
analysis = analyze_stock_data(df)

# Get valuations
valuation = StockValuation('AAPL')
all_valuations = valuation.get_all_valuations()
```

### Command Line Examples

**Analyze a single stock:**
```bash
uv run python -c "from stock_analysis.research.fetch_stock_data import fetch_stock_data; from stock_analysis.research.analyze_stock_data import analyze_stock_data; df, _ = fetch_stock_data('AAPL', period='1y'); print(analyze_stock_data(df))"
```

**Find high dividend stocks:**
```bash
uv run python -c "from stock_analysis.research.stock_finder import find_high_dividend_stocks, display_stocks; from stock_analysis.market_data import YFinanceProvider; stocks = YFinanceProvider().get_tickers_obj(['AAPL', 'MSFT', 'GOOGL']); result = find_high_dividend_stocks(stocks=stocks); display_stocks(result)"
```

**Get market index tickers:**
```bash
uv run python -c "from stock_analysis.research.market_indices import MarketIndices; print(MarketIndices.get_sp500_tickers())"
```

### Tests

```bash
uv run pytest
```

### Paper Trading (Daily Job)

Config-driven paper portfolio. Evaluates US equities with the configured signal strategies, queues fills at next open, persists state in SQLite.

**Config:** `config/portfolio.yaml` — watchlist, sizing, risk limits, strategy defaults, per-ticker overrides.

**Signals:** `ma_crossover`, `ml_movement`, `trend_state` and `rsi`, combined per `signal_mode`.
- `ma_crossover` — BUY/SELL on the day the short average crosses the long one.
- `ml_movement` — HOLDs for a ticker until a model trained on the current feature set exists; train one with `POST /api/v1/train/<ticker>`. No longer in `config/portfolio.yaml`: the walk-forward backtest showed no edge.
- `trend_state` — BUY every day the ticker is in an uptrend (average of its 3-, 6- and 12-month returns above zero and price above its 200-day average), SELL every day that average return is at or below zero. Because it reports the state rather than the day of a change, an entry missed one day is made the next. Parameters: `trend_lookbacks`, `trend_ma`, and `trend_entry_threshold` / `trend_exit_threshold` for a no-trade band around zero (e.g. buy above +2 %, sell below −2 %).
- `rsi` — BUY when the RSI crosses back up through `rsi_oversold` (30) while the price is above its `rsi_trend_ma`-day average (200); SELL when it crosses up through `rsi_overbought` (70).

**Combining signals (`signal_mode`):** `consensus` (default: any non-HOLD, conflicting signals cancel), `priority` (first strategy that is not HOLD), `any`, `quorum` (at least `signal_quorum` strategies — default all — must agree and none disagree; `signal_exit_quorum` for sells), and `score` (weighted average of the strategies' scores with `signal_weights`; BUY above `signal_score_buy`, SELL below `signal_score_sell`, and a weaker blend buys a smaller position unless `signal_score_sizing: false`).

**Sizing (`portfolio.sizing`):**
- `fixed` (default) — `position_size_pct` of the portfolio per new position.
- `vol_target` — calmer assets get larger positions: weight = `risk_per_position` / annualised volatility over `vol_lookback` sessions, capped at `max_position_pct`.
- `min_variance` / `hrp` — weights from a Ledoit-Wolf-shrunk covariance of the whole watchlist over `allocation_lookback` sessions (minimum variance or hierarchical risk parity).
- `target_volatility` (optional) scales new positions down while the portfolio's own volatility is above it.
- New BUYs always leave `cash_buffer_pct` (1 %) in cash, so a higher Open plus costs cannot overdraw.

**Stops (`portfolio.stop_type`):** `fixed` (default; `stop_loss_pct` below the average cost), `pct_trailing` (that percentage below the highest close of the last `stop_lookback` sessions) or `atr_trailing` (`stop_atr_multiple` × ATR below that high). After a trailing stop the ticker is not bought back until the price is above the stop level again.

**Caps and rebalancing:** `max_sector_pct` caps a sector's share of the portfolio (set `sector:` on a position); with `max_correlation` set, no new position is opened while `max_correlated_positions` (2) holdings already have a return correlation of at least that with it. `rebalance_band` (a fraction of the target weight, e.g. 0.25) moves a holding back to its target weight on the first session of each `rebalance_frequency` period (`daily`, `weekly`, `monthly`) once it has drifted further than that; trades under `rebalance_min_trade_pct` of the portfolio are skipped.

**Regime filter:** optional top-level `regime_filter: {ticker: SPY, ma: 200}` blocks new BUY orders while that ticker is below its moving average. Existing positions are still sold by their own signals.

**ETF trend portfolio:** `config/portfolio-etf-trend.yaml` runs `trend_state` with volatility sizing and the regime filter on 20 ETFs. It has its own portfolio name, so it keeps separate state from `config/portfolio.yaml`:

```bash
uv run stock-analysis-evaluate backtest --config config/portfolio-etf-trend.yaml
uv run stock-analysis-daily --config config/portfolio-etf-trend.yaml --dry-run
```

**Run once:**
```bash
uv run stock-analysis-daily
uv run stock-analysis-daily --dry-run
uv run stock-analysis-daily --config config/portfolio.yaml
```

**Run on a schedule:** `stock-analysis-trader` is a long-running scheduler that triggers the daily job once per NYSE trading day (16:05 ET with `schedule.run_after_close: true`, otherwise 09:35 ET). A slot missed by more than two hours is skipped and alerted rather than run late. It takes several configs and runs each in turn at the same slot; a failure in one does not stop the others. The `trader` compose service runs both `config/portfolio.yaml` and `config/portfolio-etf-trend.yaml` (see [Docker](#docker)).

```bash
uv run stock-analysis-trader
uv run stock-analysis-trader --config config/portfolio.yaml config/portfolio-etf-trend.yaml
```

**Broker:** selected by `BROKER_MODE` in `.env`.
- `paper_sim` (default) — local simulator, no external account.
- `alpaca` — Alpaca's paper endpoint; needs `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`.

**Kill switch:** trips on a breach of `risk.max_daily_loss_pct` / `risk.max_drawdown_pct`, an unclean shutdown (process killed mid-run), or a broker/local state mismatch. While tripped, new BUY orders are blocked. Clearing it is manual:

```bash
uv run stock-analysis-risk status
uv run stock-analysis-risk reconcile                       # diff local state vs broker
uv run stock-analysis-risk reconcile --accept-broker-truth
uv run stock-analysis-risk clear --reason "why it is safe to resume"
```

When the trader runs in Docker it has its own database, so run these inside its container. Without `docker compose exec trader` they look at the local database and miss the real state:

```bash
docker compose exec trader uv run stock-analysis-risk status
docker compose exec trader uv run stock-analysis-risk --config config/portfolio-etf-trend.yaml status
```

**Live trading:** off by default and refused unless every check in `stock_analysis/trading/live_gate.py` passes: `BROKER_MODE=alpaca`, `LIVE_TRADING_ENABLED=true`, `LIVE_TRADING_CONFIRM` set to the exact confirmation phrase, `ALPACA_PAPER=false`, both risk limits configured, kill switch clear, 20 consecutive clean runs, and `LIVE_MAX_NOTIONAL_PER_ORDER` / `LIVE_MAX_PORTFOLIO_NOTIONAL` set. The first live run is read-only (reconcile and report, no orders).

**Email alerts:** optional. Set `SMTP_HOST` and `SMTP_TO` (plus `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_USE_TLS` as needed) to receive the daily summary and failure / kill-switch alerts.

**Outputs:**
- State: `data/stock_analysis.db` (`paper_*` tables), or `data/trader.db` when the trader runs in Docker. Do not open `trader.db` from the host while the container runs: SQLite can corrupt a file that Windows and a container use at the same time. The reports below are safe to read
- Report: `data/reports/YYYY-MM-DD-<portfolio name>.md` — includes the portfolio's return since its first session next to buy-and-hold of SPY (change the ticker with `defaults.benchmark` in the config; an empty value turns it off), and next to equal-weight buy-and-hold of the portfolio's own enabled tickers from that session — the fair yardstick for a portfolio that picks from a fixed universe. Tickers without a price on the first date are listed as left out
- Dividends and splits: the paper simulator credits dividends to cash (gross, on the ex-date) and restates share counts for splits, since the benchmark prices include both. Each one is recorded in `paper_corporate_actions` and applied once. A real broker books these itself

**Add strategies later:** implement `SignalStrategy` in `stock_analysis/trading/signals/` and register in `registry.py`.

### Docker

```bash
docker compose up --build
```

Starts two services from the same image:

- `stock-analysis` — the Flask API at `http://localhost:5000`. Published on loopback only (the API has no auth); reach it remotely via an SSH tunnel or VPN.
- `trader` — the `stock-analysis-trader` scheduler for both paper portfolios (`config/portfolio.yaml` and `config/portfolio-etf-trend.yaml`). Reads `.env`, mounts `./config`, `./data` and `./models`. Its state is in `data/trader.db`, separate from the database that the API and local commands use. **Back it up** with the container stopped: paper-trading history cannot be recreated.

### Optional: activate the virtualenv

```bash
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

After activation you can run `python -m stock_analysis.research.main` directly without the `uv run` prefix.

---

Data fetched from https://titlon.uit.no/

Data feched from Yahoo Finance


statsmodels - For more advanced statistical analysis
empyrical - For financial risk metrics
QuantStats - For detailed portfolio analytics
mlfinlab - For machine learning-based financial analysis

scikit-learn - For machine learning

zipline - For backtesting
quantlib - For financial calculations
quantopian - For backtesting
quantstats - For portfolio analytics


1. Certainty - return correlation
2. Certainty based scan 
3. Current portfolio
4. Potential stocks
5. Add volatility/volume features
6. Check different timperiods for backtesting
7. Spread vs hold cost
8. Test models concrete score



Trading bot 4fun, 
IKBR


Reddit 

BnBank
Santander
Odal
DnB
Nordnet
Firi

## Stock Analysis Functions

This section documents the available functions for stock analysis functionality in the codebase.

### Data Fetching

**Module:** `stock_analysis.research.fetch_stock_data`

- `fetch_stock_data(tickers, start_date=None, end_date=None, period="1mo")`
  - Fetches stock price data and events (dividends, earnings) from Yahoo Finance
  - Returns: Tuple of (DataFrame with stock data, DataFrame with events)
  - Supports date ranges or predefined periods (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)

- `fetch_stocks_data(tickers)`
  - Fetches basic information for multiple stocks
  - Returns: DataFrame with company info, market cap, P/E ratios, margins

- `fetch_stocks_data_alt(tickers)`
  - Alternative function with enhanced data cleaning and validation
  - Filters out invalid values and sorts by market cap

### Stock Analysis

**Module:** `stock_analysis.research.analyze_stock_data`

- `analyze_stock_data(df)`
  - Analyzes stock data for risk and return metrics
  - Returns: Dictionary with volatility, annual return, Sharpe ratio, RSI, max drawdown, VaR

- `analyze_portfolio_correlation(stock_data)`
  - Analyzes correlation between stocks in a portfolio
  - Returns: Correlation matrix DataFrame

- `optimize_portfolio(stock_data)`
  - Optimizes portfolio weights using Modern Portfolio Theory
  - Maximizes Sharpe ratio using Efficient Frontier
  - Returns: Dictionary of optimized weights per ticker

### Stock Finding & Screening

**Module:** `stock_analysis.research.stock_finder`

- `find_stocks_by_method(method='high_dividend', stockTickers=[...])`
  - Main function to find stocks based on specified method
  - Methods: 'high_dividend', 'undervalued', 'growth'

- `find_high_dividend_stocks(min_yield=0.03, min_market_cap=1e9, stocks=[])`
  - Finds stocks with high dividend yields
  - Filters by minimum yield and market cap
  - Returns: List of dictionaries with stock information

- `find_undervalued_stocks(min_market_cap=1e9, stocks=[], percentile_threshold=25)`
  - Finds undervalued stocks by comparing metrics within sectors
  - Uses percentile ranking for P/E and P/B ratios
  - Returns: List of potentially undervalued stocks

- `find_growth_stocks(min_market_cap=1e9, marketTicker='^GSPC', growth_threshold=0.2)`
  - Finds growth stocks based on revenue and earnings growth
  - Filters by minimum growth threshold
  - Returns: List of growth stocks

- `display_stocks(stocks, method='high_dividend')`
  - Displays filtered stocks in a formatted table
  - Saves results to CSV file
  - Returns: Formatted DataFrame

### Sector Analysis

**Module:** `stock_analysis.research.sector_analysis`

- `analyze_and_display_sector_metrics(stocks_df, min_market_cap=1e9)`
  - Analyzes and visualizes key metrics for each sector
  - Creates box plots and summary tables
  - Metrics: Forward P/E, Trailing P/E, Price to Book, Profit Margins, Operating Margins
  - Returns: Summary DataFrame and full data DataFrame

- `display_sector_comparison(sector_data, metrics=['forward_pe'])`
  - Creates detailed comparison visualization across sectors
  - Uses violin plots with individual data points
  - Returns: Visualization plots

- `find_undervalued_sectors(marketTicker='^GSPC')`
  - Finds undervalued sectors (placeholder function)

### Market Indices

**Module:** `stock_analysis.research.market_indices`

**Class:** `MarketIndices`
  - Contains methods to scrape ticker lists from Wikipedia for various market indices

- `get_sp500_tickers()` - S&P 500 companies
- `get_nasdaq100_tickers()` - NASDAQ-100 companies
- `get_dow30_tickers()` - Dow Jones Industrial Average
- `get_ftse100_tickers()` - FTSE 100 (UK)
- `get_dax40_tickers()` - DAX 40 (Germany)
- `get_cac40_tickers()` - CAC 40 (France)
- `get_nikkei225_tickers()` - Nikkei 225 (Japan)

- `get_market_tickers(market='sp500')`
  - Convenience function to get tickers for any supported market

### Fundamental Analysis & Valuation

**Module:** `stock_analysis.ai.fundamental_analysis.valuation_methods`

**Class:** `StockValuation`
  - Comprehensive stock valuation class with multiple valuation methods

**Valuation Methods:**

- `asset_based_valuation()` - Asset-based valuation (best for asset-heavy companies)
- `income_based_valuation(discount_rate=0.10, projection_years=5)` - Income-based valuation (best for stable earnings)
- `market_based_valuation()` - Market-based valuation using EBITDA multiples (service and retail companies)
- `dcf_valuation(discount_rate=0.10, growth_rate=0.03, projection_years=5)` - Discounted Cash Flow valuation
- `equity_multiplier_valuation()` - Equity multiplier valuation (financial institutions)
- `book_value_valuation()` - Book value calculation (asset-heavy businesses)
- `liquidation_value()` - Liquidation value (distressed companies)
- `breakup_value()` - Break-up value (conglomerates)
- `epv_valuation(cost_of_capital=0.10)` - Earnings Power Value (Bruce Greenwald method)
- `reverse_dcf(current_price=None)` - Reverse DCF to find implied growth rate
- `graham_valuation()` - Benjamin Graham's intrinsic value (original and revised formulas)
- `calculate_multiples()` - Calculates common valuation multiples (P/E, P/B, P/S, EV/EBITDA, ROE, ROA, ROIC, margins, etc.)
- `get_all_valuations(discount_rate=0.10, growth_rate=0.03, projection_years=5)` - Returns all valuation methods

**Helper Functions:**

- `format_valuation_results(results, currency='USD')` - Formats valuation results into readable DataFrame
- `compare_stocks_valuation(tickers, methods=None, currency='USD')` - Compares valuation metrics across multiple stocks

### Technical Analysis

**Module:** `stock_analysis.ai.technical_analysis.movement_classification`

- `train_classifier_single_stock(stock_data, use_extra_features=False, predict_weekly=False, threshold=0.005, plot=False, overfit_check=False, classifier=...)`
  - Trains a movement classifier for a single stock
  - Returns: Model, scaler, and prepared data

- `train_classifier_tickers(tickers, predict_weekly=False, threshold=0.005, plot=False, overfit_check=False, classifier=..., use_extra_features=False)`
  - Trains classifiers for multiple tickers

- `get_recent_predictions(stock_data, daily_data, daily_model, daily_scaler, weekly_data, weekly_model, weekly_scaler, days=5, threshold=0.005, use_extra_features=False)`
  - Gets recent movement predictions for a stock
  - Returns: DataFrame with predictions

- `full_analysis(stock_data, daily_data, daily_model, daily_scaler, weekly_data, weekly_model, weekly_scaler, threshold=0.01, use_extra_features=False)`
  - Performs comprehensive analysis with predictions and metrics

**Module:** `stock_analysis.ai.technical_analysis.ma_signals`

- `generate_ma_signals(...)` - Generates moving average trading signals
- `generate_multi_ma_signals(...)` - Generates multiple moving average signals

**Module:** `stock_analysis.ai.technical_analysis.rsi_signals`

- `generate_rsi_signals(...)` - Generates RSI-based trading signals

**Module:** `stock_analysis.ai.technical_analysis.nn_predictor`

> **Experimental** — not wired into `stock-analysis-daily` or `stock-analysis-evaluate`. Uses `sklearn.neural_network.MLPRegressor` backend (no TensorFlow or Keras required).

- `train_nn_predictor(data, predict_weekly=False, test_size=0.2, do_tuning=True)` - Trains MLP regressor; `do_tuning=True` runs `RandomizedSearchCV` over hyperparameters. Returns `(model, scaler, history)`.
- `predict_returns(model, scaler, data, predict_weekly=False)` - Makes return predictions using trained model; returns `pd.Series` aligned to prepared feature index.

**Module:** `stock_analysis.ai.technical_analysis.intraday_volatility_analysis`

- `calculate_intraday_metrics(ticker='^GSPC', period='1y', threshold=0.5)` - Calculates intraday volatility metrics
- `analyze_return_distribution(data)` - Analyzes return distribution
- `analyze_trading_strategy(data, target_gain=0.3, stop_loss=0.3, spread_cost=0.5, leverage=1)` - Analyzes trading strategy performance

### Portfolio & Trading Analysis

**Module:** `stock_analysis.research.portfolio_evaluating`

- `analyze_trading_strategies(stock_data, signals, initial_investment=10000, leverage=10, signal_type="")`
  - Analyzes trading strategies with backtesting
  - Returns: Dictionary with performance metrics

- `calculate_max_drawdown(values)` - Calculates maximum drawdown
- `calculate_sharpe_ratio(values, risk_free_rate=0.02)` - Calculates Sharpe ratio
- `plot_trading_analysis(stock_data, results, title="Trading Analysis")` - Plots trading analysis results

**Module:** `stock_analysis.research.trading_cost_analysis`

**Classes:**
- `CalculateCost` - Base class for cost calculations
- `MiniFutureAnalyzer(CalculateCost)` - Analyzes mini futures costs
- `BullBearAnalyzer(CalculateCost)` - Analyzes bull/bear products

- `compare_products(days=31)` - Compares different trading products
- `compare_products_with_volatility(days=31, volatility=0.1)` - Compares products with volatility consideration

### Visualization

**Module:** `stock_analysis.research.efficient_frontier_plot`

- `plot_efficient_frontier(stock_data)` - Plots efficient frontier for portfolio optimization

**Module:** `stock_analysis.research.display_stock_data`

- `display_stock_data(df, events, ticker)` - Displays stock data with events

**Module:** `stock_analysis.visualization.trading_plots`

- `plot_trading_signals(simulation, stock_data, metrics=None, title="Trading Analysis")` - Plots trading signals and performance

### Data Caching

Market and index OHLCV data are cached in SQLite (`data/stock_analysis.db` by default). Configure with `DATABASE_URL` in `.env`. Legacy CSV files under `data/` are imported automatically on first read. See `docs/database-cache-plan.md` for architecture and phase-2 scope.

**Module:** `stock_analysis.storage`

- `get_cache_store()` - Returns the shared `SqlCacheStore` instance
- `CacheStore.get(key, max_age=..., validator=...)` - Read cached DataFrame
- `CacheStore.put(key, df)` - Write cached DataFrame
- `CacheStore.delete(key)` / `clear_prefix(prefix)` - Invalidate entries

**Module:** `stock_analysis.research.cache_data`

- `get_cached_stock_data(market)` - Retrieves cached stock data
- `save_stock_data(stocks_df, market)` - Saves stock data to cache

### Helper Functions

**Module:** `stock_analysis.ai.helpers`

- `get_ticker(ticker)` - Gets yfinance Ticker object
- `get_index_data(ticker, period='10y', start_date=None)` - Gets index/stock data
- `get_indexes_data(indexes, period='10y')` - Gets data for multiple indexes
- `get_ticker_data(ticker)` - Gets ticker price data
- `get_ticker_financials(ticker)` - Gets ticker financial statements
- `get_significant_changes(data, filter_consecutive=False, filter_return=0.03)` - Identifies significant price changes
- `RSI(data, window=14, adjust=False)` - Calculates Relative Strength Index
- `get_features(use_extra_features=False)` - Gets feature list for ML models

### AI/ML Models

**Module:** `stock_analysis.ai.model_manager`

**Class:** `ModelManager`
  - Manages ML model loading, saving, and caching
  - Methods: `load_model()`, `save_model()`, `list_models()`, `clear_cache()`, `get_model_metadata()`

**Module:** `stock_analysis.ai.finviz_classifier.finviz_classifier`

- `prepare_features(signals_df, returns_df, threshold=0.05, use_technical_features=False, use_market_features=False)` - Prepares features for classification
- `train_classifier(df, feature_columns, target='next_day_positive')` - Trains binary classifier
- `train_multiclass_classifier(df, feature_columns, return_type='next_day_return')` - Trains multiclass classifier
- `train_regressor(df, feature_columns, return_type='next_day_return')` - Trains regression model

### Usage Examples

```python
# Fetch stock data
from stock_analysis.research.fetch_stock_data import fetch_stock_data
df, events = fetch_stock_data('AAPL', period='1y')

# Analyze stock
from stock_analysis.research.analyze_stock_data import analyze_stock_data
analysis = analyze_stock_data(df)

# Get valuations
from stock_analysis.ai.fundamental_analysis.valuation_methods import StockValuation
valuation = StockValuation('AAPL')
all_valuations = valuation.get_all_valuations()

# Find high dividend stocks
from stock_analysis.research.stock_finder import find_high_dividend_stocks
stocks = find_high_dividend_stocks(min_yield=0.03, min_market_cap=1e9)

# Optimize portfolio
from stock_analysis.research.analyze_stock_data import optimize_portfolio
weights = optimize_portfolio(stock_data)
```