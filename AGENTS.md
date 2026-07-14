# AGBCPT Repository – Agent Memory

## Repository Purpose
Reproduce the AGBCPT (Adaptive Genetic-Based Correlated Pairs Trading) paper across four
experiments: parameter sensitivity, trend robustness, AGBCPT vs GBCPT, and medium-horizon
profitability.

## Key Implementation Files

| File | Role |
|------|------|
| `src/agbcpt_engine.py` | Core daily simulation engine (Chromosome, BollingerBands, trade P&L) |
| `src/ga_optimizer.py` | GA with MMA crossover, tournament selection, AGBCPT/GBCPT modes |
| `src/metrics.py` | BAH profit, pair-profit aggregation, risk, fitness |
| `src/plotting.py` | Sensitivity charts, comparison bar/line charts |
| `data/download.py` | Yahoo Finance downloader with CSV cache |
| `data/taiwan_stocks.py` | 44-stock Taiwan universe (`.TW` tickers) |

## Data
- Cache: `data/taiwan_prices.csv` — 44 stocks, 2008-01-02 to 2020-12-30, adjusted close
- Parquet cache: `data/taiwan_prices_2009_2020.parquet` (not committed)
- Source: Yahoo Finance (`yfinance`) — Massive API does not carry Taiwan TWSE stocks
- Lot size: 1 000 shares; buy mult 1.001425; sell/short mult 1.004425

## GA Reconstruction Assumptions
- `population_size=8, max_generations=5` (reduced for runtime; paper unspecified)
- `tournament_size=2, mma_d=0.7, crossover_rate=0.8, mutation_rate=0.1`
- Single seed per run (stochastic; results vary)

## Critical Engine Details
- Correlation: Pearson over `T-cDay … T-1` (not T); `np.corrcoef` with `errstate(invalid='ignore')`
- Bollinger: MA and `ddof=0` sigma over `T-mDay … T-1`; entry bands use BBentryWidth; exit use BBoutWidth
- Candidate pairs: CC ≤ cLimit (negative threshold → negatively correlated pairs)
- Entry: stock i crosses UB downward, stock j crosses LB upward over `oDay` lag
- Execution: same-day close price (operationally optimistic but paper-faithful)
- No stop-loss, no take-profit, no max holding period
- Position sizing: expensive stock = 1 lot; cheap stock = `round(high/low)` lots
- tpC = sum of two opening-leg amounts; net tpP = (short entry - short exit) + (long exit - long entry)

## Documented Paper Ambiguities
1. `BBentryWidth=2.3` (Sec 4.1) vs `<2` (Table 2) — preserved inconsistency
2. Exact 44-stock list not in paper
3. GA hyperparameters missing — documented reconstruction
4. GBCPT under-specified — fixed cDay=10, mDay=10, oDay=1; totalProfit fitness
5. Open positions at end of sample — not force-closed (paper-faithful)

## Tests
52 unit tests in `tests/` — all pass. Run with `pytest tests/ -v`.
Tests cover: Chromosome validation, Bollinger correctness, correlation alignment,
candidate-pair count (946 = C(44,2)), position sizing, tpC/tpP accounting,
simulation smoke tests, GA operators, metrics.

## Common Commands
```bash
python data/download.py                    # refresh/download price data
python exp/exp1_sensitivity.py             # parameter sensitivity
python exp/exp2_trend_robustness.py        # trend robustness
python exp/exp3_agbcpt_vs_gbcpt.py        # AGBCPT vs GBCPT (2019)
python exp/exp4_medium_horizon.py          # medium-horizon (train 2015)
pytest tests/ -v                           # run all tests
```
