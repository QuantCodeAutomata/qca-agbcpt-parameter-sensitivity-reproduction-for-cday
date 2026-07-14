"""
AGBCPT performance metrics and reporting utilities.

Implements paper-specific metrics:
  - totalProfit: sum of pair transaction returns
  - risk: min(pair_profits, 1)
  - fitness: totalProfit / risk
  - BAH profit: buy-and-hold baseline
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.agbcpt_engine import ClosedTrade, LOT_SIZE, BUY_MULTIPLIER, SELL_MULTIPLIER


def compute_bah_profit(
    prices: pd.DataFrame,
    start_date: str,
    end_date: str,
    lots_per_stock: int = 1,
) -> float:
    """
    Compute Buy-and-Hold profit: buy all stocks on first trading day,
    sell all on last trading day. One lot per stock by default.

    P&L per stock = sell_amount - buy_cost
      buy_cost    = buy_price  * LOT_SIZE * lots * BUY_MULTIPLIER
      sell_amount = sell_price * LOT_SIZE * lots * SELL_MULTIPLIER

    Transaction return = total_pnl / total_buy_cost

    Parameters
    ----------
    prices : pd.DataFrame
        Full price matrix.
    start_date : str
        Test period start (buy date).
    end_date : str
        Test period end (sell date).
    lots_per_stock : int
        Number of lots per stock (1 by default).

    Returns
    -------
    float
        BAH transaction return (fraction).
    """
    period = prices.loc[start_date:end_date].dropna(how='all')
    if len(period) < 2:
        return 0.0

    buy_prices = period.iloc[0].dropna()
    sell_prices = period.iloc[-1].reindex(buy_prices.index).dropna()
    common = buy_prices.index.intersection(sell_prices.index)
    if common.empty:
        return 0.0

    bp = buy_prices[common]
    sp = sell_prices[common]

    total_buy_cost = (bp * LOT_SIZE * lots_per_stock * BUY_MULTIPLIER).sum()
    total_sell = (sp * LOT_SIZE * lots_per_stock * SELL_MULTIPLIER).sum()
    total_pnl = total_sell - total_buy_cost

    return float(total_pnl / total_buy_cost) if total_buy_cost > 0 else 0.0


def aggregate_pair_profits(closed_trades: List[ClosedTrade]) -> Dict:
    """Aggregate transaction returns by pair and compute summary metrics."""
    pair_returns: Dict = {}
    for t in closed_trades:
        pk = t.pair_id
        pair_returns[pk] = pair_returns.get(pk, 0.0) + t.transaction_return

    total_profit = sum(pair_returns.values())
    if pair_returns:
        risk = min(min(pair_returns.values()), 1.0)
        fitness = total_profit / risk if risk != 0 else (0.0 if total_profit == 0 else 1e9)
    else:
        risk = 1.0
        fitness = 0.0

    return {
        'pair_profits': pair_returns,
        'total_profit': total_profit,
        'risk': risk,
        'fitness': fitness,
        'n_pairs': len(pair_returns),
        'n_trades': len(closed_trades),
    }


def trades_to_dataframe(closed_trades: List[ClosedTrade]) -> pd.DataFrame:
    """Convert closed trades list to a pandas DataFrame."""
    if not closed_trades:
        return pd.DataFrame()
    rows = [
        {
            'pair_id': str(t.pair_id),
            'short_stock': t.short_stock,
            'long_stock': t.long_stock,
            'entry_date': t.entry_date,
            'exit_date': t.exit_date,
            'short_entry_price': t.short_entry_price,
            'long_entry_price': t.long_entry_price,
            'short_exit_price': t.short_exit_price,
            'long_exit_price': t.long_exit_price,
            'short_units': t.short_units,
            'long_units': t.long_units,
            'tpC': t.tpC,
            'tpP': t.tpP,
            'transaction_return': t.transaction_return,
        }
        for t in closed_trades
    ]
    return pd.DataFrame(rows)
