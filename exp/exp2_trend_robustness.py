"""
Exp 2: AGBCPT Robustness Across Upward, Correction, and Downward Market Trends vs BAH.

Three market scenarios with train/test splits:
  Upward:     train 2016-2019, test 2020
  Correction: train 2009-2011, test 2012
  Downward:   train 2011-2014, test 2015

GA reconstruction assumptions (not specified in paper):
  population_size = 8   [reduced for runtime; paper example uses 60; paper omits production value]
  max_generations = 5
  crossover_rate  = 0.8
  mutation_rate   = 0.1
  mma_d           = 0.7
  tournament_size = 2
  n_seeds         = 1   [single seed for reproducibility]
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
from src.ga_optimizer import GAConfig, run_ga
from src.metrics import compute_bah_profit
from src.plotting import plot_trend_comparison

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

RESULTS_DIR = Path('/workspace/project/results')
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Market trend scenarios
# ---------------------------------------------------------------------------
SCENARIOS: Dict[str, Dict] = {
    'Upward (2016-2019 train, 2020 test)': {
        'train_start': '2016-01-01', 'train_end': '2019-12-31',
        'test_start':  '2020-01-01', 'test_end':  '2020-12-31',
    },
    'Correction (2009-2011 train, 2012 test)': {
        'train_start': '2009-01-01', 'train_end': '2011-12-31',
        'test_start':  '2012-01-01', 'test_end':  '2012-12-31',
    },
    'Downward (2011-2014 train, 2015 test)': {
        'train_start': '2011-01-01', 'train_end': '2014-12-31',
        'test_start':  '2015-01-01', 'test_end':  '2015-12-31',
    },
}

# GA configuration (reconstruction assumptions documented)
GA_CONFIG = GAConfig(
    population_size=8,
    max_generations=5,
    crossover_rate=0.8,
    mutation_rate=0.1,
    mma_d=0.7,
    tournament_size=2,
    n_genes=6,
    use_risk_fitness=True,
)
N_SEEDS = 1


def train_agbcpt(
    prices: pd.DataFrame,
    train_start: str,
    train_end: str,
    n_seeds: int = N_SEEDS,
) -> Tuple[np.ndarray, float]:
    """
    Train AGBCPT on training period using GA with multiple seeds.
    Returns best chromosome (array) and its training fitness.
    """
    train_prices = prices.loc[train_start:train_end]
    best_genes = None
    best_fitness = -np.inf

    for seed in range(n_seeds):
        config = GAConfig(
            population_size=GA_CONFIG.population_size,
            max_generations=GA_CONFIG.max_generations,
            crossover_rate=GA_CONFIG.crossover_rate,
            mutation_rate=GA_CONFIG.mutation_rate,
            mma_d=GA_CONFIG.mma_d,
            tournament_size=GA_CONFIG.tournament_size,
            seed=seed * 100 + 42,
            n_genes=6,
            use_risk_fitness=True,
        )
        genes, fitness, _ = run_ga(train_prices, config, method='agbcpt')
        logger.info('  Seed %d: best_fitness=%.4f', seed, fitness)
        if fitness > best_fitness:
            best_fitness = fitness
            best_genes = genes.copy()

    return best_genes, best_fitness


def test_agbcpt(
    prices: pd.DataFrame,
    best_genes: np.ndarray,
    test_start: str,
    test_end: str,
) -> Dict:
    """Evaluate the trained AGBCPT chromosome on the test period."""
    chrom = Chromosome.from_array(best_genes)
    test_prices = prices.loc[test_start:test_end]
    closed, open_pos, tp, risk, fitness = simulate_agbcpt(test_prices, chrom)
    return summarize_simulation(closed, open_pos, tp, risk, fitness)


def run_experiment_2() -> Dict:
    """Main entry point for Experiment 2: trend robustness."""
    logger.info('=== Experiment 2: Trend Robustness vs BAH ===')
    logger.info('GA reconstruction assumptions: pop=%d, gen=%d, seeds=%d',
                GA_CONFIG.population_size, GA_CONFIG.max_generations, N_SEEDS)

    prices = download_taiwan_prices()
    scenario_results = {}

    for scenario_name, cfg in SCENARIOS.items():
        logger.info('--- Scenario: %s ---', scenario_name)

        # Train AGBCPT
        logger.info('Training AGBCPT on %s to %s ...', cfg['train_start'], cfg['train_end'])
        best_genes, train_fitness = train_agbcpt(
            prices, cfg['train_start'], cfg['train_end']
        )
        best_chrom = Chromosome.from_array(best_genes)
        logger.info('Best chromosome: %s', best_chrom)

        # Training profit (evaluate best chromosome on training period)
        train_prices = prices.loc[cfg['train_start']:cfg['train_end']]
        train_closed, train_open, train_tp, train_risk, _ = simulate_agbcpt(train_prices, best_chrom)
        train_summary = summarize_simulation(train_closed, train_open, train_tp, train_risk, train_fitness)

        # Test AGBCPT
        logger.info('Testing AGBCPT on %s to %s ...', cfg['test_start'], cfg['test_end'])
        test_summary = test_agbcpt(prices, best_genes, cfg['test_start'], cfg['test_end'])

        # BAH benchmark
        bah_profit = compute_bah_profit(prices, cfg['test_start'], cfg['test_end'])
        logger.info('BAH test profit: %.4f', bah_profit)

        scenario_results[scenario_name] = {
            'train_summary': train_summary,
            'test_summary': test_summary,
            'bah_profit': bah_profit,
            'best_chromosome': best_chrom,
            'config': cfg,
        }

        logger.info(
            'AGBCPT train=%.4f test=%.4f | BAH test=%.4f',
            train_tp, test_summary['total_profit'], bah_profit
        )

    # --- Save results ---
    rows = []
    for scenario_name, res in scenario_results.items():
        rows.append({
            'scenario': scenario_name,
            'train_total_profit': res['train_summary']['total_profit'],
            'test_total_profit': res['test_summary']['total_profit'],
            'bah_profit': res['bah_profit'],
            'test_n_trades': res['test_summary']['n_closed_trades'],
            'test_n_pairs': res['test_summary']['n_traded_pairs'],
        })
    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / 'exp2_trend_robustness_results.csv'
    df.to_csv(out_csv, index=False)
    logger.info('Saved: %s', out_csv)

    # --- Chart ---
    scenario_labels = [s.split(' (')[0] for s in scenario_results.keys()]
    agbcpt_test = [r['test_summary']['total_profit'] for r in scenario_results.values()]
    bah_test = [r['bah_profit'] for r in scenario_results.values()]
    plot_trend_comparison(
        scenarios=scenario_labels,
        agbcpt_profits=agbcpt_test,
        bah_profits=bah_test,
        title='AGBCPT vs BAH: Test Period Profit by Market Trend',
        filename='exp2_trend_robustness.png',
    )

    # --- Print summary ---
    print('\n=== EXP 2 TREND ROBUSTNESS RESULTS ===')
    print(df.to_string(index=False))
    print('\nPaper reference values (approximate):')
    print('  Upward:     AGBCPT ~9.86% vs BAH ~5.98%')
    print('  Correction: AGBCPT ~6.25% vs BAH ~6.37%')
    print('  Downward:   AGBCPT ~0.00% vs BAH ~-17.01%')

    return scenario_results


if __name__ == '__main__':
    run_experiment_2()
