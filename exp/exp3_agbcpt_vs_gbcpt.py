"""
Exp 3: AGBCPT vs GBCPT on Common Train/Test Splits (Test Year: 2019).

Three train/test splits, all tested on 2019:
  Split 1: train 2016-2018, test 2019
  Split 2: train 2017-2018, test 2019
  Split 3: train 2018,      test 2019

GBCPT specification (best-faith reconstruction from paper description):
  - 3 genes: [cLimit, BBentryWidth, BBoutWidth]
  - Fixed exogenous: cDay=10, mDay=10, oDay=1
  - Fitness: totalProfit only (return-only objective)
  - Same execution engine as AGBCPT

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
from src.plotting import plot_comparison_bar

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

RESULTS_DIR = Path('/workspace/project/results')
RESULTS_DIR.mkdir(exist_ok=True)

TEST_YEAR = '2019'
TEST_START = '2019-01-01'
TEST_END = '2019-12-31'

SPLITS: Dict[str, Tuple[str, str]] = {
    '2016-2018': ('2016-01-01', '2018-12-31'),
    '2017-2018': ('2017-01-01', '2018-12-31'),
    '2018':      ('2018-01-01', '2018-12-31'),
}

GA_POP = 8   # reduced for runtime; paper omits production GA hyperparameters
GA_GEN = 5
N_SEEDS = 1


def train_method(
    prices: pd.DataFrame,
    train_start: str,
    train_end: str,
    method: str,
    n_seeds: int = N_SEEDS,
) -> Tuple[np.ndarray, float]:
    """Train AGBCPT or GBCPT and return best genes + fitness."""
    train_prices = prices.loc[train_start:train_end]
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
    return best_genes, best_fitness


def evaluate_on_test(
    prices: pd.DataFrame,
    genes: np.ndarray,
    method: str,
) -> Dict:
    """Evaluate trained chromosome on 2019 test period."""
    test_prices = prices.loc[TEST_START:TEST_END]
    if method == 'gbcpt':
        # Reconstruct 6-gene chromosome with fixed exogenous GBCPT params
        full_genes = np.array([
            genes[0], genes[1], genes[2],
            float(GBCPT_FIXED_MDAY),
            float(GBCPT_FIXED_CDAY),
            float(GBCPT_FIXED_ODAY),
        ])
    else:
        full_genes = genes
    chrom = Chromosome.from_array(full_genes)
    closed, open_pos, tp, risk, fitness = simulate_agbcpt(test_prices, chrom)
    return summarize_simulation(closed, open_pos, tp, risk, fitness)


def run_experiment_3() -> Dict:
    """Main entry point for Experiment 3: AGBCPT vs GBCPT on 2019 test."""
    logger.info('=== Experiment 3: AGBCPT vs GBCPT (2019 Test) ===')
    logger.info('GA config: pop=%d, gen=%d, seeds=%d', GA_POP, GA_GEN, N_SEEDS)
    logger.info('GBCPT fixed params: cDay=%d, mDay=%d, oDay=%d',
                GBCPT_FIXED_CDAY, GBCPT_FIXED_MDAY, GBCPT_FIXED_ODAY)

    prices = download_taiwan_prices()
    all_results = {}

    for split_name, (train_start, train_end) in SPLITS.items():
        logger.info('--- Split: train %s, test 2019 ---', split_name)
        split_result = {}

        for method in ('agbcpt', 'gbcpt'):
            logger.info('  Training %s on %s to %s ...', method.upper(), train_start, train_end)
            genes, train_fitness = train_method(prices, train_start, train_end, method)

            # Training profit
            train_prices = prices.loc[train_start:train_end]
            if method == 'gbcpt':
                full_genes = np.array([genes[0], genes[1], genes[2],
                                       float(GBCPT_FIXED_MDAY), float(GBCPT_FIXED_CDAY),
                                       float(GBCPT_FIXED_ODAY)])
            else:
                full_genes = genes
            chrom = Chromosome.from_array(full_genes)
            _, _, train_tp, _, _ = simulate_agbcpt(train_prices, chrom)

            # Test profit
            test_summary = evaluate_on_test(prices, genes, method)

            split_result[method] = {
                'genes': genes.tolist(),
                'chromosome': chrom,
                'train_total_profit': train_tp,
                'train_fitness': train_fitness,
                'test_summary': test_summary,
            }
            logger.info(
                '  %s: train_profit=%.4f, test_profit=%.4f',
                method.upper(), train_tp, test_summary['total_profit']
            )

        all_results[split_name] = split_result

    # --- Save results ---
    rows = []
    for split_name, res in all_results.items():
        for method in ('agbcpt', 'gbcpt'):
            rows.append({
                'split': split_name,
                'method': method.upper(),
                'train_total_profit': res[method]['train_total_profit'],
                'test_total_profit': res[method]['test_summary']['total_profit'],
                'test_n_trades': res[method]['test_summary']['n_closed_trades'],
            })
    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / 'exp3_agbcpt_vs_gbcpt_results.csv'
    df.to_csv(out_csv, index=False)
    logger.info('Saved: %s', out_csv)

    # --- Charts (one per split) ---
    for split_name, res in all_results.items():
        methods = ['AGBCPT', 'GBCPT']
        train_p = [res['agbcpt']['train_total_profit'], res['gbcpt']['train_total_profit']]
        test_p  = [res['agbcpt']['test_summary']['total_profit'],
                   res['gbcpt']['test_summary']['total_profit']]
        plot_comparison_bar(
            methods=methods,
            train_profits=train_p,
            test_profits=test_p,
            title=f'AGBCPT vs GBCPT: Train {split_name}, Test 2019',
            filename=f'exp3_comparison_{split_name.replace("-", "")}.png',
        )

    # --- Print summary ---
    print('\n=== EXP 3 AGBCPT vs GBCPT RESULTS (Test 2019) ===')
    print(df.to_string(index=False))
    print('\nPaper reference values (approximate):')
    print('  2016-2018: AGBCPT ~3.15% vs GBCPT ~-2.33%')
    print('  2017-2018: AGBCPT ~0.91% vs GBCPT ~2.46%')
    print('  2018:      AGBCPT ~0.00% vs GBCPT ~-1.47%')

    return all_results


if __name__ == '__main__':
    run_experiment_3()
