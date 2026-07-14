"""
Exp 1: AGBCPT Parameter-Sensitivity Reproduction for cDay, mDay, and oDay.

Reproduces the paper's one-factor-at-a-time parameter sweeps on four datasets:
  2009-2012, 2010-2012, 2011-2012, 2012

Fixed parameters (Section 4.1 defaults):
  cLimit      = -0.73
  BBentryWidth = 2.3   [Note: contradicts Table 2 range BBentryWidth<2; paper inconsistency preserved]
  BBoutWidth   = 1.5

Sweep design:
  cDay in {5,10,15,20}  hold mDay=10, oDay=1
  mDay in {5,10,15,20}  hold cDay=10, oDay=1
  oDay in {1,2,3}       hold cDay=10, mDay=10
"""
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.download import download_taiwan_prices
from src.agbcpt_engine import Chromosome, simulate_agbcpt, summarize_simulation
from src.plotting import plot_sensitivity_curves

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

RESULTS_DIR = Path('/workspace/project/results')
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Fixed parameters (Section 4.1 defaults)
# ---------------------------------------------------------------------------
C_LIMIT: float = -0.73
BB_ENTRY_WIDTH: float = 2.3   # documented inconsistency: Table 2 says < 2; Section 4.1 uses 2.3
BB_OUT_WIDTH: float = 1.5

# Paper ambiguities documented:
AMBIGUITIES = [
    'BBentryWidth=2.3 (Section 4.1 default) contradicts Table 2 range BBentryWidth<2.',
    'Exact 44-stock list not provided; reconstructed from Taiwan 50 common constituents.',
    'Corporate-action treatment unspecified; using adjusted close from Yahoo Finance.',
    'Open positions at period end are NOT force-closed (paper-faithful base case).',
    'Zero-trade handling: totalProfit=0, fitness reported as 0.0.',
]

# ---------------------------------------------------------------------------
# Dataset definitions
# ---------------------------------------------------------------------------
DATASETS: Dict[str, Tuple[str, str]] = {
    '2009-2012': ('2009-01-01', '2012-12-31'),
    '2010-2012': ('2010-01-01', '2012-12-31'),
    '2011-2012': ('2011-01-01', '2012-12-31'),
    '2012':      ('2012-01-01', '2012-12-31'),
}

# Parameter sweep definitions
CDAY_VALUES: List[int] = [5, 10, 15, 20]
MDAY_VALUES: List[int] = [5, 10, 15, 20]
ODAY_VALUES: List[int] = [1, 2, 3]


def run_sensitivity_sweep(
    prices: pd.DataFrame,
    dataset_name: str,
    start: str,
    end: str,
) -> Dict[str, Dict[int, Dict]]:
    """
    Run three one-factor-at-a-time sweeps for a single dataset.

    Returns
    -------
    Dict with keys 'cDay', 'mDay', 'oDay', each mapping param value -> simulation summary.
    """
    period_prices = prices.loc[start:end]
    results = {'cDay': {}, 'mDay': {}, 'oDay': {}}

    # --- Sweep cDay ---
    logger.info('[%s] Sweeping cDay ...', dataset_name)
    for cday in CDAY_VALUES:
        chrom = Chromosome(
            cLimit=C_LIMIT,
            BBentryWidth=BB_ENTRY_WIDTH,
            BBoutWidth=BB_OUT_WIDTH,
            mDay=10,
            cDay=cday,
            oDay=1,
        )
        closed, open_pos, tp, risk, fitness = simulate_agbcpt(period_prices, chrom)
        summary = summarize_simulation(closed, open_pos, tp, risk, fitness)
        results['cDay'][cday] = summary
        logger.info('  cDay=%d -> totalProfit=%.4f, fitness=%.4f', cday, tp, fitness)

    # --- Sweep mDay ---
    logger.info('[%s] Sweeping mDay ...', dataset_name)
    for mday in MDAY_VALUES:
        chrom = Chromosome(
            cLimit=C_LIMIT,
            BBentryWidth=BB_ENTRY_WIDTH,
            BBoutWidth=BB_OUT_WIDTH,
            mDay=mday,
            cDay=10,
            oDay=1,
        )
        closed, open_pos, tp, risk, fitness = simulate_agbcpt(period_prices, chrom)
        summary = summarize_simulation(closed, open_pos, tp, risk, fitness)
        results['mDay'][mday] = summary
        logger.info('  mDay=%d -> totalProfit=%.4f, fitness=%.4f', mday, tp, fitness)

    # --- Sweep oDay ---
    logger.info('[%s] Sweeping oDay ...', dataset_name)
    for oday in ODAY_VALUES:
        chrom = Chromosome(
            cLimit=C_LIMIT,
            BBentryWidth=BB_ENTRY_WIDTH,
            BBoutWidth=BB_OUT_WIDTH,
            mDay=10,
            cDay=10,
            oDay=oday,
        )
        closed, open_pos, tp, risk, fitness = simulate_agbcpt(period_prices, chrom)
        summary = summarize_simulation(closed, open_pos, tp, risk, fitness)
        results['oDay'][oday] = summary
        logger.info('  oDay=%d -> totalProfit=%.4f, fitness=%.4f', oday, tp, fitness)

    return results


def build_profit_map(
    all_results: Dict[str, Dict[str, Dict[int, Dict]]],
    param: str,
) -> Dict[str, Dict[int, float]]:
    """
    Build {dataset: {param_value: totalProfit}} for plotting.
    """
    profit_map = {}
    for dataset, sweeps in all_results.items():
        profit_map[dataset] = {
            v: sweeps[param][v]['total_profit']
            for v in sweeps[param]
        }
    return profit_map


def run_experiment_1() -> Dict:
    """
    Main entry point for Experiment 1: parameter sensitivity.
    """
    logger.info('=== Experiment 1: Parameter Sensitivity ===')  
    logger.info('Documented ambiguities:')
    for a in AMBIGUITIES:
        logger.info('  [AMB] %s', a)

    prices = download_taiwan_prices()
    all_results = {}

    for dataset_name, (start, end) in DATASETS.items():
        logger.info('--- Dataset: %s (%s to %s) ---', dataset_name, start, end)
        all_results[dataset_name] = run_sensitivity_sweep(prices, dataset_name, start, end)

    # --- Generate charts ---
    for param, param_values, param_label in [
        ('cDay', CDAY_VALUES, 'cDay (Correlation Lookback Days)'),
        ('mDay', MDAY_VALUES, 'mDay (Bollinger Lookback Days)'),
        ('oDay', ODAY_VALUES, 'oDay (Forward Observation Lag)'),
    ]:
        profit_map = build_profit_map(all_results, param)
        plot_sensitivity_curves(
            results=profit_map,
            param_name=param_label,
            param_values=param_values,
            title=f'AGBCPT Sensitivity: {param} vs Total Profit',
            filename=f'exp1_sensitivity_{param}.png',
        )

    # --- Build summary table ---
    rows = []
    for dataset, sweeps in all_results.items():
        for param in ('cDay', 'mDay', 'oDay'):
            for val, summary in sweeps[param].items():
                rows.append({
                    'dataset': dataset,
                    'param': param,
                    'param_value': val,
                    'total_profit': summary['total_profit'],
                    'fitness': summary['fitness'],
                    'n_closed_trades': summary['n_closed_trades'],
                    'n_open_positions': summary['n_open_positions'],
                    'n_traded_pairs': summary['n_traded_pairs'],
                })

    summary_df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / 'exp1_sensitivity_results.csv'
    summary_df.to_csv(out_csv, index=False)
    logger.info('Saved: %s', out_csv)

    # Print summary table
    print('\n=== EXP 1 SENSITIVITY RESULTS ===')
    for param in ('cDay', 'mDay', 'oDay'):
        print(f'\n--- {param} Sweep ---')
        pdf = summary_df[summary_df['param'] == param].pivot(
            index='param_value', columns='dataset', values='total_profit'
        ).round(4)
        print(pdf.to_string())

    return all_results


if __name__ == '__main__':
    run_experiment_1()
