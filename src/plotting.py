"""
Visualization utilities for AGBCPT sensitivity and comparison experiments.

Creates publication-style charts matching the paper's reporting style.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RESULTS_DIR = Path('/workspace/project/results')
RESULTS_DIR.mkdir(exist_ok=True)


def plot_sensitivity_curves(
    results: Dict[str, Dict[int, float]],
    param_name: str,
    param_values: List[int],
    title: str,
    filename: str,
) -> None:
    """
    Plot totalProfit vs parameter value for multiple datasets.

    Parameters
    ----------
    results : Dict[str, Dict[int, float]]
        Outer key = dataset label, inner key = param value, value = profit.
    param_name : str
        Name of the varied parameter (e.g., 'cDay').
    param_values : List[int]
        Parameter values on x-axis.
    title : str
        Plot title.
    filename : str
        Output filename (saved under results/).
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    markers = ['o-', 's--', '^-.', 'D:']
    for (label, profit_map), marker in zip(results.items(), markers):
        y = [profit_map.get(v, np.nan) for v in param_values]
        ax.plot(param_values, y, marker, label=label, linewidth=1.8)
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel(param_name, fontsize=12)
    ax.set_ylabel('Total Profit (fraction)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = RESULTS_DIR / filename
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_comparison_bar(
    methods: List[str],
    train_profits: List[float],
    test_profits: List[float],
    title: str,
    filename: str,
) -> None:
    """Grouped bar chart comparing train vs test profit for multiple methods."""
    x = np.arange(len(methods))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, [p * 100 for p in train_profits], width, label='Train Profit (%)', color='steelblue')
    ax.bar(x + width / 2, [p * 100 for p in test_profits], width, label='Test Profit (%)', color='tomato')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylabel('Profit (%)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = RESULTS_DIR / filename
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_horizon_comparison(
    horizons: List[str],
    agbcpt_profits: List[float],
    gbcpt_profits: List[float],
    title: str,
    filename: str,
) -> None:
    """Line chart comparing AGBCPT vs GBCPT across testing horizons."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(horizons, [p * 100 for p in agbcpt_profits], 'o-', label='AGBCPT', linewidth=2, color='steelblue')
    ax.plot(horizons, [p * 100 for p in gbcpt_profits], 's--', label='GBCPT', linewidth=2, color='tomato')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Testing Horizon', fontsize=12)
    ax.set_ylabel('Total Profit (%)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = RESULTS_DIR / filename
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')


def plot_trend_comparison(
    scenarios: List[str],
    agbcpt_profits: List[float],
    bah_profits: List[float],
    title: str,
    filename: str,
) -> None:
    """Bar chart comparing AGBCPT vs BAH across market trend scenarios."""
    x = np.arange(len(scenarios))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, [p * 100 for p in agbcpt_profits], width, label='AGBCPT (%)', color='steelblue')
    ax.bar(x + width / 2, [p * 100 for p in bah_profits], width, label='BAH (%)', color='orange')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=11)
    ax.set_ylabel('Test Period Profit (%)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = RESULTS_DIR / filename
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved: {out}')
