# AGBCPT – Adaptive Genetic-Based Correlated Pairs Trading

Faithful reproduction of the AGBCPT strategy from the paper using Taiwan 50 stocks,
covering parameter-sensitivity analysis, trend-robustness comparison, and multi-horizon
profitability tests.

## Strategy Overview

AGBCPT optimises a six-gene chromosome `[cLimit, BBentryWidth, BBoutWidth, mDay, cDay, oDay]`
using a custom Genetic Algorithm with MMA (Min-Max-Arithmetic) crossover.

- **Pair selection** – stock pairs with Pearson correlation ≤ `cLimit` (negative threshold)
- **Entry** – one stock crosses its upper Bollinger band downward, the other its lower band
  upward, both measured over an `oDay`-day lag
- **Exit** – opposite crossing on the exit bands (`BBoutWidth < BBentryWidth`)
- **Sizing** – equal-cost integer lots: more expensive stock gets 1 board-lot (1 000 shares);
  cheaper stock gets `round(high_price/low_price)` lots
- **Costs** – buy multiplier 1.001425; sell/short multiplier 1.004425 (Taiwan TWSE inferred)
- **Fitness** – `totalProfit / risk` where `risk = min(pair_profits, 1)`

## Experiments

| ID | Title | Train | Test |
|----|-------|-------|------|
| Exp 1 | Parameter Sensitivity (cDay, mDay, oDay) | deterministic sweep | same periods |
| Exp 2 | Trend Robustness vs Buy-and-Hold | up/correction/down regimes | 1-year OOS |
| Exp 3 | AGBCPT vs GBCPT | 2016-2018, 2017-2018, 2018 | 2019 |
| Exp 4 | Medium-Horizon Profitability | 2015 | 2016, 2016-2017, 2016-2018 |

## Project Structure

```
├── data/
│   ├── download.py        # Yahoo Finance downloader (with cache)
│   ├── taiwan_stocks.py   # Taiwan 50 stock ticker list
│   └── taiwan_prices.csv  # Cached daily closes 2008-2020
├── src/
│   ├── agbcpt_engine.py   # Core trading simulation engine
│   ├── ga_optimizer.py    # Genetic algorithm with MMA crossover
│   ├── metrics.py         # P&L aggregation, risk, BAH benchmark
│   └── plotting.py        # Sensitivity and comparison charts
├── exp/
│   ├── exp1_sensitivity.py
│   ├── exp2_trend_robustness.py
│   ├── exp3_agbcpt_vs_gbcpt.py
│   └── exp4_medium_horizon.py
├── tests/
│   ├── test_agbcpt_engine.py  (29 tests)
│   ├── test_ga_optimizer.py   (15 tests)
│   └── test_metrics.py        (8 tests)
└── results/
    ├── RESULTS.md
    └── *.png / *.csv
```

## Setup

```bash
pip install numpy pandas scipy matplotlib seaborn yfinance pytest
```

## Reproduce

```bash
# Download / refresh data
python data/download.py

# Run experiments
python exp/exp1_sensitivity.py
python exp/exp2_trend_robustness.py
python exp/exp3_agbcpt_vs_gbcpt.py
python exp/exp4_medium_horizon.py

# Run tests
pytest tests/ -v
```

## Key Documented Ambiguities

| Ambiguity | Resolution |
|-----------|-----------|
| `BBentryWidth=2.3` (Sec 4.1) vs `<2` (Table 2) | Preserved; Exp 1 uses 2.3; GA experiments search `(0,2)` |
| Exact 44-stock list missing | Reconstructed from Taiwan 50 with complete 2008-2020 histories |
| GA hyperparameters unspecified | `pop=8, gen=5` (documented reconstruction assumption) |
| GBCPT specification incomplete | Fixed `cDay=10, mDay=10, oDay=1`, totalProfit fitness |
| Open positions at sample end | Not force-closed (paper-faithful); documented per experiment |
| Corporate-action treatment | Yahoo Finance adjusted close; paper unspecified |

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full tables, charts, and qualitative
comparison with paper-reported values.
