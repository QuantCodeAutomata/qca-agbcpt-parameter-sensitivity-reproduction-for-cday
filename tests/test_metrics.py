"""
Unit tests for metrics module.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.metrics import compute_bah_profit, aggregate_pair_profits, trades_to_dataframe
from src.agbcpt_engine import ClosedTrade


@pytest.fixture
def sample_prices():
    """Simple price DataFrame for BAH tests."""
    dates = pd.date_range('2020-01-02', periods=10, freq='B')
    return pd.DataFrame({
        'A': [100.0] * 10,
        'B': [200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 210.0],
    }, index=dates)


@pytest.fixture
def sample_trades():
    """List of mock ClosedTrade objects."""
    t1 = ClosedTrade(
        pair_id=('A', 'B'), entry_date=pd.Timestamp('2020-01-02'),
        exit_date=pd.Timestamp('2020-01-10'),
        short_stock='A', long_stock='B',
        short_units=1, long_units=1,
        short_entry_price=100.0, long_entry_price=50.0,
        short_exit_price=90.0, long_exit_price=55.0,
        entry_short_amount=100500.0, entry_long_cost=50071.25,
        exit_buyback_cost=90128.5, exit_sell_amount=55243.375,
        tpC=150571.25, tpP=15043.625, transaction_return=0.0998,
    )
    t2 = ClosedTrade(
        pair_id=('C', 'D'), entry_date=pd.Timestamp('2020-01-03'),
        exit_date=pd.Timestamp('2020-01-11'),
        short_stock='C', long_stock='D',
        short_units=1, long_units=2,
        short_entry_price=80.0, long_entry_price=40.0,
        short_exit_price=75.0, long_exit_price=42.0,
        entry_short_amount=80354.0, entry_long_cost=80228.0,
        exit_buyback_cost=75107.0, exit_sell_amount=84372.0,
        tpC=160582.0, tpP=9283.0, transaction_return=0.0578,
    )
    return [t1, t2]


def test_bah_profit_no_change(sample_prices):
    """
    BAH on constant price: per paper multipliers, SELL_MULTIPLIER (1.004425) >
    BUY_MULTIPLIER (1.001425), so sell proceeds slightly exceed buy cost
    even with zero price movement.  The net return is small and positive.
    """
    dates = pd.date_range('2020-01-02', periods=5, freq='B')
    prices = pd.DataFrame({'A': [100.0] * 5}, index=dates)
    profit = compute_bah_profit(prices, '2020-01-02', '2020-01-08')
    # |profit| < 0.01 (tiny spread between multipliers): verify near-zero magnitude
    assert abs(profit) < 0.01


def test_bah_profit_positive_return(sample_prices):
    """Rising price should yield positive BAH profit after costs."""
    dates = pd.date_range('2020-01-02', periods=5, freq='B')
    prices = pd.DataFrame({'A': [100.0, 100.0, 100.0, 100.0, 200.0]}, index=dates)
    profit = compute_bah_profit(prices, '2020-01-02', '2020-01-08')
    assert profit > 0


def test_bah_profit_insufficient_data():
    """BAH on single-day data returns 0."""
    dates = pd.date_range('2020-01-02', periods=1, freq='B')
    prices = pd.DataFrame({'A': [100.0]}, index=dates)
    profit = compute_bah_profit(prices, '2020-01-02', '2020-01-02')
    assert profit == 0.0


def test_aggregate_pair_profits_total(sample_trades):
    """Total profit equals sum of all transaction returns."""
    result = aggregate_pair_profits(sample_trades)
    expected_tp = 0.0998 + 0.0578
    assert result['total_profit'] == pytest.approx(expected_tp)


def test_aggregate_pair_profits_risk_bounded(sample_trades):
    """Risk <= 1."""
    result = aggregate_pair_profits(sample_trades)
    assert result['risk'] <= 1.0


def test_aggregate_pair_profits_empty():
    """Empty trades list returns zero profit and unity risk."""
    result = aggregate_pair_profits([])
    assert result['total_profit'] == 0.0
    assert result['risk'] == 1.0
    assert result['fitness'] == 0.0


def test_trades_to_dataframe(sample_trades):
    """trades_to_dataframe produces a DataFrame with expected columns."""
    df = trades_to_dataframe(sample_trades)
    assert len(df) == 2
    assert 'transaction_return' in df.columns
    assert 'tpP' in df.columns
    assert 'tpC' in df.columns


def test_trades_to_dataframe_empty():
    """Empty trade list produces empty DataFrame."""
    df = trades_to_dataframe([])
    assert df.empty
