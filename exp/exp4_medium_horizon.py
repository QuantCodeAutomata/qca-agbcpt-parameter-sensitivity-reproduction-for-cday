"""
Exp 4: AGBCPT vs GBCPT Medium-Horizon Profitability Extension.

Train both methods on 2015, then test on three nested horizons:
  1-year:  2016
  2-year:  2016-2017
  3-year:  2016-2018

GA reconstruction assumptions:
  population_size = 15
  max_generations = 10
  n_seeds = 1
"""
import sys
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.download import download_taiwan_prices
from src.agbcpt_engine import Chromosome, simulate_agbcpt, summarize_simulation
from src.ga_optimizer import (
    GAConfig, run_ga,
    GBCPT_FIXED_MDAY, GBCPT_FIXED_CDAY, GBCPT_FIXED_ODAY,
)
from src.plotting import plot_horizon_comparison

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

RESULTS_DIR = Path('/workspace/project/results')
RESULTS_DIR.mkdir(exist_ok=True)

TRAIN_START = '2015-01-01'
TRAIN_END   = '2015-12-31'

HORIZONS: Dict[str, Tuple[str, str]] = {
    '2016':      ('2016-01-01', '2016-12-31'),
    '2016-2017': ('2016-01-01', '2017-12-31'),
    '2016-2018': ('2016-01-01', '2018-12-31'),
}

GA_POP = 8   # reduced for runtime; paper omits production GA hyperparameters
GA_GEN = 5
N_SEEDS = 1


def train_method(
    prices: pd.DataFrame,
    method: str,
    n_seeds: int = N_SEEDS,
) -> Tuple[np.ndarray, float, float]:
    """
    Train AGBCPT or GBCPT on 2015 and return (best_genes, best_fitness, train_total_profit).
    """
    train_prices = prices.loc[TRAIN_START:TRAIN_END]
    best_genes, best_fitness = None, -np.inf

    for seed in range(n_seeds):
        config = GAConfig(
            population_size=GA_POP,
            max_generations=GA_GEN,
            crossover_rate=0.8,
            mutation_rate=0.1,
            mma_d=0.7,
            tournament_size=2,
            seed=seed * 100 + 42,
            n_genes=6 if method == 'agbcpt' else 3,
            use_risk_fitness=(method == 'agbcpt'),
        )
        genes, fitness, _ = run_ga(train_prices, config, method=method)
        if fitness > best_fitness:
            best_fitness = fitness
            best_genes = genes.copy()

    # Compute training total_profit with best chromosome
    if method == 'gbcpt':
        full_genes = np.array([
            best_genes[0], best_genes[1], best_genes[2],
            float(GBCPT_FIXED_MDAY), float(GBCPT_FIXED_CDAY), float(GBCPT_FIXED_ODAY)
        ])
    else:
        full_genes = best_genes
    chrom = Chromosome.from_array(full_genes)
    _, _, train_tp, _, _ = simulate_agbcpt(train_prices, chrom)
    return best_genes, best_fitness, train_tp


def test_on_horizon(
    prices: pd.DataFrame,
    genes: np.ndarray,
    method: str,
    test_start: str,
    test_end: str,
) -> Dict:
    """Evaluate frozen chromosome over a test horizon."""
    if method == 'gbcpt':
        full_genes = np.array([
            genes[0], genes[1], genes[2],
            float(GBCPT_FIXED_MDAY), float(GBCPT_FIXED_CDAY), float(GBCPT_FIXED_ODAY)
        ])
    else:
        full_genes = genes
    chrom = Chromosome.from_array(full_genes)
    test_prices = prices.loc[test_start:test_end]
    closed, open_pos, tp, risk, fitness = simulate_agbcpt(test_prices, chrom)
    return summarize_simulation(closed, open_pos, tp, risk, fitness)


def run_experiment_4() -> Dict:
    """Main entry point for Experiment 4: medium-horizon profitability."""
    logger.info('=== Experiment 4: Medium-Horizon Profitability (Train 2015) ===')
    logger.info('GA config: pop=%d, gen=%d, seeds=%d', GA_POP, GA_GEN, N_SEEDS)

    prices = download_taiwan_prices()
    results = {}

    for method in ('agbcpt', 'gbcpt'):
        logger.info('Training %s on 2015 ...', method.upper())
        genes, train_fitness, train_tp = train_method(prices, method)
        logger.info('%s train_profit=%.4f, train_fitness=%.4f', method.upper(), train_tp, train_fitness)

        horizon_results = {}
        for horizon_name, (h_start, h_end) in HORIZONS.items():
            logger.info('  Testing %s on horizon %s ...', method.upper(), horizon_name)
            summary = test_on_horizon(prices, genes, method, h_start, h_end)
            horizon_results[horizon_name] = summary
            logger.info('    profit=%.4f, n_trades=%d', summary['total_profit'], summary['n_closed_trades'])

        results[method] = {
            'genes': genes.tolist(),
            'train_fitness': train_fitness,
            'train_total_profit': train_tp,
            'horizons': horizon_results,
        }

    # --- Save results ---
    rows = []
    for method, res in results.items():
        for horizon, summary in res['horizons'].items():
            rows.append({
                'method': method.upper(),
                'train_total_profit': res['train_total_profit'],
                'horizon': horizon,
                'test_total_profit': summary['total_profit'],
                'test_n_trades': summary['n_closed_trades'],
                'test_open_positions': summary['n_open_positions'],
            })
    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / 'exp4_medium_horizon_results.csv'
    df.to_csv(out_csv, index=False)
    logger.info('Saved: %s', out_csv)

    # --- Chart ---
    horizons = list(HORIZONS.keys())
    agbcpt_profits = [results['agbcpt']['horizons'][h]['total_profit'] for h in horizons]
    gbcpt_profits  = [results['gbcpt']['horizons'][h]['total_profit'] for h in horizons]
    plot_horizon_comparison(
        horizons=horizons,
        agbcpt_profits=agbcpt_profits,
        gbcpt_profits=gbcpt_profits,
        title='AGBCPT vs GBCPT: 2015-Trained, Multi-Horizon Testing',
        filename='exp4_medium_horizon.png',
    )

    # --- Print summary ---
    print('\n=== EXP 4 MEDIUM-HORIZON RESULTS ===')
    print(df.to_string(index=False))
    print('\nPaper reference values (approximate):')
    print('  Train 2015: AGBCPT ~21.9%  GBCPT ~13.39%')
    print('  Test 2016:      AGBCPT ~0%    GBCPT ~0%')
    print('  Test 2016-2017: AGBCPT ~16.34% GBCPT ~1.35%')
    print('  Test 2016-2018: AGBCPT ~20.26% GBCPT ~8.26%')

    return results


if __name__ == '__main__':
    run_experiment_4()
