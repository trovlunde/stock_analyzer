# Strategy roadmap

Which models, strategies and markets to try next, and why. Written 2026-12-30, based on the [results so far](strategy-results.md). Task details for O3, O6 and O7 are in the [improvement plan](strategy-improvement-plan.md#5-open-tasks).

**Recommendation:** stop building models on daily S&P 500 prices. Put the effort into trend following across more markets, in products that can actually be bought from Norway, and start collecting filing scores now because that data cannot be recreated later.

## What the results tell us

1. **Daily prices of large US stocks look exhausted.** A classifier, a ranker, a neural net and three alternative labels found no ranking skill. Another model type is unlikely to change that.
2. **Trend following is the only idea with support in both periods,** and what it gives is smaller losses. At the same volatility as a diluted buy-and-hold, its worst loss was −12 % against −23 % in the first period and −10 % against −17 % in the second.
3. **Both test periods are used up** for the 20 ETFs, and the first is for the S&P 500 models. Markets we have not looked at offer fresh data. That is a reason to go wider, besides diversification.
4. **Trading costs decide.** The pooled models with a 20-session horizon turned over 20–29 times a year, and their costs over the first period added up to 14–42 % of starting capital. Prefer strategies that trade a few times a year.

## Limits on what can be traded

This assumes a private investor living in Norway.

- **The ETF trend portfolio cannot be bought as it stands.** Since 1 October 2024 Norwegian retail investors have not been able to buy funds listed in the US and Canada, according to [DNB](https://dnb.no/en/markets/shares/exchange-traded-products/etf/etf-priips-kid), because they lack the required key information document. European (UCITS) versions are the usual replacement.
- **Tax affects frequent trading.** A share savings account (ASK) defers tax on gains, but holds only EEA shares and equity funds, [not pure bond funds](https://www.skatteetaten.no/person/skatt/hjelp-til-rett-skatt/aksjer-og-verdipapirer/om/aksjesparekonto-ask/). Bonds, gold and crypto fall outside it. The backtester ignores tax.
- **The code assumes** long-only positions, one currency and the NYSE calendar.

## Plan, in order

| # | What | Market | Size | Why this place in the order |
|---|---|---|---|---|
| R1 | Start the filing-score log (O7) | US stocks | Small | Every week not collected is lost |
| R2 | Add two controls to the backtest report | All | Small | Every later test needs them |
| R3 | ETF trend with UCITS funds | Global stocks, bonds, gold, commodities | Medium | Turns the best result into something that can be bought |
| R4 | Trend on Bitcoin and Ether | Crypto | Medium | New market, free data, existing signal |
| R5 | Trend with short positions, or a ready-made fund | Futures: rates, currencies, commodities, indices | Small as a fund, large if built | Strongest published evidence, but the data is a problem |
| R6 | Text scores combined with QVM | US stocks | Medium | Needs 12 months of R1 first |

The paper-portfolio review (O3) runs alongside. Twelve months can show that the system works and that costs are as assumed. It cannot prove skill: the uncertainty of a Sharpe ratio measured over one year is about ±1.

### R1. Start the filing-score log

Everything is built. Remaining: set the credentials, check 30 filings by hand, schedule it each evening. The rules for judging it are already fixed in the [spec](strategy-improvement-plan.md#filing-score-logger-spec), including no decision before 12 months of live data.

### R2. Two controls in every report

- **Diluted buy-and-hold:** the universe mixed with T-bills to the strategy's volatility. It shows whether a smaller drawdown is timing or just less risk.
- **Always invested:** the same tickers and sizing with a signal that always says BUY, rebalanced monthly. It shows whether the trend signal adds anything beyond the volatility sizing. **This has not been tested, and could weaken the case for trend following.**

Done when both appear next to the universe and SPY columns and have been run for the ETF portfolio on both periods.

### R3. ETF trend with UCITS funds

Same rules as today, no tuning, 10–15 European-listed funds.

- **Data:** checked on 2026-12-30, Yahoo has prices for candidates from 2008–2011 (US and world equity, European equity, property, US Treasuries, corporate bonds, gold), 2014 (emerging markets), 2015 (long Treasuries) and 2017 (commodities).
- **Needed first:** currency conversion to NOK, a European trading calendar, and the broker's real commission, spread and currency fee.
- **What it can show:** whether the result survives real products and costs. The markets and years overlap with earlier tests, so it is not new evidence that trend works.
- **Continue if**, after costs, the maximum drawdown is at least a quarter smaller than the diluted control's and CAGR is no more than 0.5 percentage points lower. Then replace the US ETFs in paper trading.

### R4. Trend on Bitcoin and Ether

`trend_state` with its current parameters and volatility sizing, long or in cash, as a small part of a portfolio.

- **Why:** [one study with realistic costs](https://acfr.aut.ac.nz/__data/assets/pdf_file/0009/918729/Time_Series_and_Cross_Sectional_Momentum_in_the_Cryptocurrency_Market_with_IA.pdf) finds strong evidence for trend within each coin, but weak evidence for picking coins against each other. So: no coin ranking.
- **Data:** Yahoo has Bitcoin from September 2014 and Ether from November 2017.
- **Traps:** choosing the two coins that won is hindsight. The same study finds the effect mostly in rising markets and many versions unprofitable after costs. There are only a handful of market cycles.
- **Needed first:** a seven-day calendar, and cost assumptions at least five times those for ETFs.
- **Access:** Nordnet offers [exchange-traded crypto products](https://www.nordnet.no/faq/skatt-og-skattemelding/skatt-pa-aksje-og-fondskonto/hvordan-rapportere-krypto-og-bitcoin-instrumenter-i-skattemeldingen). Gains are taxed at [22 %](https://www.skatteetaten.no/en/person/taxes/get-the-taxes-right/shares-and-securities/about-shares-and-securities/digital-currency/tax-regulations-virtual-currency).
- **Continue if**, with parameters unchanged and one run per coin, both coins beat their diluted buy-and-hold on Sharpe and drawdown at the assumed cost and at twice that. Then paper trade with at most 5 % of the portfolio.

### R5. Trend with short positions

- **Why:** [Hurst, Ooi and Pedersen](https://fairmodel.econ.yale.edu/ec439/hurst.pdf) find trend following profitable across 67 markets back to 1880. Shorting and more independent markets are what our version lacks. The authors work at AQR, which sells such funds.
- **Step 1, a fund:** test 10 % and 20 % of a managed-futures ETF next to the R3 portfolio. DBMF has US prices from May 2019, KMLM from December 2020, and DBMF trades in London since April 2025. The history is too short to prove anything, but shows how the pieces move together.
- **Step 2, build it:** only if step 1 looks useful. It needs short positions, margin and contract rolls in the engine, and proper futures data. Yahoo's front-month series go back to 2000, but gaps between contracts must be assumed to be in them until checked, and those would create false returns.

### R6. Text scores combined with QVM

As specified in the plan. QVM alone failed, so the combination must also beat buy-and-hold of its universe. Buy delisted prices (Sharadar, O6, $299 a year) only when there is a stock strategy to test here.

## Not now

| Idea | Reason |
|---|---|
| Meta-labeling on `trend_state` | Moved down from the earlier plan. The ETF portfolio makes about 350 round trips in 20 years with the band, too few to train a second model on. Reconsider if R3–R5 give several times as many |
| Oslo Børs factor strategies | [Titlon](https://uit.no/go/target/417205) is open only to member institutions, and Yahoo's current ticker list leaves out delisted companies. A [master's thesis](https://research.cbs.dk/en/studentProjects/71926ed7-b24f-434b-b91d-e22dc42c0ddb/) found that costs almost erase the momentum profit. Reconsider with access to Titlon |
| Post-earnings drift | [Evidence is mixed](https://anderson-review.ucla.edu/is-post-earnings-announcement-drift-a-thing-again) and weakest for large companies, which is the universe we have |
| Low-volatility, low-beta and reversal strategies | Costs take much of the return, by one estimate [almost 60 %](https://alphaarchitect.com/betting-against-beta-bab-construction/) for betting against beta |
| Selling put options | Cboe's own PUT index trailed the S&P 500 from 2007 to September 2025: 6.7 % against 10.7 % a year, Sharpe [0.49 against 0.60](https://cdn.cboe.com/resources/indices/factsheet/CboeGlobalIndices_PUT-Index.pdf). We also have no option data |
| Regime models (HMM) | The simple regime filter did not help, and there are few regimes to learn from |
| Scaling exposure by market volatility | [Tested on 103 strategies](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117), it did not systematically help. [Later work](https://lbsresearch.london.edu/id/eprint/3716) disagrees |
| Pairs trading | Needs shorting and trades often. Reconsider after R5 step 2 |
| More models or labels on daily S&P 500 prices | See point 1 above |

The papers and pages above were read as search excerpts and abstracts, not in full. Check product access and tax rules before using real money.

## Rules for every test

1. Write down parameters, periods, costs and the pass rule before the first run. The pass rules above are set now, before any of these tests have been run.
2. Compare with the universe, SPY and both controls from R2.
3. Repeat at two and four times the assumed slippage.
4. Record the result in [strategy-results.md](strategy-results.md), also when it fails.
5. Paper trade before real money. The rule for promotion is in the improvement plan, [section 4](strategy-improvement-plan.md#4-suggested-order).
