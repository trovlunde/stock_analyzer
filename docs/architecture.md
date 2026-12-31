# Architecture

Single-repo modular monolith: one Python package (`stock_analysis/`) with several entry surfaces sharing storage and market-data infrastructure.

## Entry surfaces

| Surface | Entry point | Purpose |
|---------|-------------|---------|
| Interactive CLI | `python -m stock_analysis.research.main` | Exploratory analysis, stock finder, sector views |
| Web API | `python -m stock_analysis.web.app` | Flask REST API for movement classifiers |
| Daily trading job | `stock-analysis-daily` (`jobs.daily`) | One run: signal evaluation, orders via the configured broker, report |
| Trader scheduler | `stock-analysis-trader` (`jobs.scheduler`) | Long-running; triggers the daily job once per NYSE trading day (the `trader` compose service) |
| Risk CLI | `stock-analysis-risk` (`cli.risk`) | Inspect/clear the kill switch, reconcile local state against the broker |
| ML evaluation | `stock-analysis-evaluate` CLI | Temporal holdout classifier comparison |
| Strategy backtest | `stock-analysis-evaluate backtest` (`cli.backtest`) | Replays a portfolio config over history with the daily job's rules; report against buy-and-hold |
| Other research commands | `stock-analysis-evaluate retrain-pooled`, `qvm-watchlist`, `score-filings` | Retrain the pooled model, list today's top QVM names, log LLM scores of SEC filings |
| Research scripts | `stock_analysis.ai.*` modules | Notebooks-style ML and valuation experiments |

## Layer diagram

```mermaid
flowchart TB
  subgraph surfaces [Entry surfaces]
    CLI["research.main"]
    Web["web.app"]
    Daily["jobs.daily"]
    EvalCLI["cli.evaluate_models"]
  end

  subgraph core [Shared core]
    MarketData["market_data/"]
    Storage["storage/"]
    Trading["trading/"]
  end

  subgraph research_layer [Research and ML]
    Research["research/"]
    AI["ai/"]
    Diagnostics["diagnostics/ opt-in"]
  end

  CLI --> Research
  Research --> core
  Web --> AI
  Daily --> Trading
  Daily --> Storage
  Daily --> MarketData
  Trading --> AI
  EvalCLI --> AI
  EvalCLI --> Diagnostics
  AI --> MarketData
  AI --> Storage
  Research --> MarketData
```

## Import boundaries

- **`jobs/` and `trading/`** — production trading path. Use `market_data`, `storage`, `trading`, and `notifications` only. Do not import `research/`, `diagnostics/` or heavy research viz. Exception: `trading/signals/` reuses `ai/` for signal maths and model loading (`ma_signals`, `model_manager`, `movement_inference`).
- **`cli/risk.py`** — operator CLI. Uses `storage` and `trading` only.
- **`web/app.py`** — serves ML endpoints. Imports `ai/` only; no diagnostics by default.
- **`diagnostics/`** — opt-in statsmodels helpers. Never imported by `jobs/daily`, `web/app`, or paper-trading modules. Researchers and `cli/evaluate_models` may call it explicitly.
- **`backtest/`** — historical replay of the trading path. Calls the same `trading/` functions as the daily job (`get_signal_strategy`, `combine_signals`, `decide`, cost models, `check_kill_switch`) with in-memory state; no database, no broker. Uses `ai/` for walk-forward model training. Never imported by `jobs/` or `trading/`.
- **`research/`** — interactive CLI and exploratory scripts (sector analysis, stock finder, portfolio plots). May import `market_data` and `storage`; not used by the daily job.
- **`factors/`** — factor definitions (QVM metrics, sector-relative scoring, valuation margin of safety) and the QVM ranking strategy. Pure pandas on the data it is handed: it never imports `research/`, `backtest/` or `ai/`, so `research/`, `backtest/`, `cli/` and `trading/` can all use it. `factors/qvm_strategy.py` imports `trading/signals/ranked.py`; fundamentals reach it through a small protocol that `ai/fundamentals/point_in_time.PointInTimeFundamentals` satisfies.

## Package layout

| Path | Role |
|------|------|
| `stock_analysis/market_data/` | `MarketDataProvider` protocol and `YFinanceProvider` |
| `stock_analysis/storage/` | SQLite cache and paper-trading portfolio store |
| `stock_analysis/trading/` | Signals, `Broker` abstraction (paper simulator, Alpaca), kill switch, live-trading gate, daily report |
| `stock_analysis/jobs/` | Daily job (`daily.py`) and its scheduler (`scheduler.py`) |
| `stock_analysis/notifications/` | Email alerts (daily summary, failures, kill-switch trips) |
| `stock_analysis/backtest/` | Backtest engine, performance metrics, buy-and-hold benchmarks, walk-forward ML strategy, run log |
| `stock_analysis/factors/` | QVM factor definitions and scoring, sector discount rates, monthly-rebalanced QVM score provider and watchlist |
| `stock_analysis/cli/` | Non-interactive CLIs (`evaluate_models`, `backtest`, `qvm`, `retrain`, `filing_scores`, `universe`, `risk`) |
| `stock_analysis/web/` | Flask app and templates |
| `stock_analysis/research/` | Interactive CLI and exploratory analysis modules |
| `stock_analysis/ai/` | ML models, classifiers, valuation; `ai/cross_sectional/` holds the pooled model, LightGBM or a small neural net (features, labels, walk-forward fitting, calibration, champion/challenger); `ai/fundamentals/point_in_time.py` holds EDGAR fundamentals as known on a date |
| `stock_analysis/market_data/index_membership.py` | Historical S&P 500 members rebuilt from the Wikipedia change log |
| `stock_analysis/diagnostics/` | Opt-in time-series diagnostics (statsmodels) |
| `config/` | Paper portfolios (`portfolio*.yaml`) and backtest-only configs (`research-*.yaml`) |
| `scripts/ralph/` | Agent loop tooling (not runtime) |
| `scripts/finviz/` | Finviz scrape script (outputs to `finviz_recs/`) |
| `finviz_recs/` | Local scrape data (gitignored JSON) |

## Naming: `fundamentals` vs `fundamental_analysis`

Two similarly named areas under `ai/` serve different layers:

- **`ai/fundamentals/`** — data layer: `FundamentalsProvider` protocol, yfinance and EDGAR adapters, composite fallback, and `point_in_time.py` (EDGAR facts with filing dates, answering "what was known on this date"; needs `EDGAR_IDENTITY`).
- **`ai/filing_scores/`** — logs what an LLM says about new SEC filings (table `filing_scores`), as test data for a text signal. Run through `cli/filing_scores.py` only; never imported by `jobs/`, `trading/` or `web/`.
- **`ai/fundamental_analysis/`** — analysis layer: valuation models (`StockValuation`), fin statement classifier, examples.

When adding features, put data fetching in `fundamentals/` and valuation logic in `fundamental_analysis/` (or a future `ai/valuation/` rename).

## Development tooling

Agent infrastructure (`.agents/`, `scripts/ralph/`, `skills-lock.json`) lives in the repo for Ralph/Cursor workflows but is not part of the runtime product.

See also [strategy-results.md](strategy-results.md), [AGENTS.md](../AGENTS.md) and [stack-improvement-plan.md](stack-improvement-plan.md).
