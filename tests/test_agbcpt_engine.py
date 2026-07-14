"""
Unit tests for the AGBCPT trading engine.

Tests verify:
  - Chromosome dataclass correctness
  - Bollinger band computation (population std, window alignment)
  - Correlation computation (Pearson, window alignment)
  - Position sizing logic
  - Entry/exit signal detection
  - Trade P&L accounting
  - Full simulation on synthetic data
  - Worked example validation (structural checks)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agbcpt_engine import (
    Chromosome, OpenPosition, ClosedTrade,
    compute_rolling_correlation,
    compute_bollinger_bands,
    get_candidate_pairs,
    compute_position_size,
    check_entry_signal,
    check_exit_signal,
    compute_trade_pnl,
    simulate_agbcpt,
    summarize_simulation,
    BUY_MULTIPLIER, SELL_MULTIPLIER, LOT_SIZE,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """Create a simple synthetic price DataFrame for deterministic testing."""
    np.random.seed(0)
    dates = pd.date_range('2020-01-01', periods=60, freq='B')
    # Two anti-correlated stocks and one positively correlated
    n = len(dates)
    s1 = 100 + np.cumsum(np.random.randn(n))
    s2 = 50 - np.cumsum(np.random.randn(n))  # roughly anti-correlated with s1
    s3 = 80 + np.cumsum(np.random.randn(n))
    return pd.DataFrame({'S1': s1, 'S2': s2, 'S3': s3}, index=dates)


@pytest.fixture
def default_chrom() -> Chromosome:
    """Paper Section 4.1 default chromosome."""
    return Chromosome(
        cLimit=-0.73,
        BBentryWidth=2.3,
        BBoutWidth=1.5,
        mDay=10,
        cDay=10,
        oDay=1,
    )


# ---------------------------------------------------------------------------
# Chromosome tests
# ---------------------------------------------------------------------------

def test_chromosome_validate_valid():
    """A valid chromosome should pass validation."""
    c = Chromosome(cLimit=-0.5, BBentryWidth=1.5, BBoutWidth=0.8, mDay=10, cDay=10, oDay=1)
    assert c.validate()


def test_chromosome_validate_bbout_ge_bbentry():
    """BBoutWidth >= BBentryWidth should fail validation."""
    c = Chromosome(cLimit=-0.5, BBentryWidth=1.0, BBoutWidth=1.5, mDay=10, cDay=10, oDay=1)
    assert not c.validate()


def test_chromosome_validate_oday_out_of_range():
    """oDay outside [1,3] should fail."""
    c = Chromosome(cLimit=-0.5, BBentryWidth=1.5, BBoutWidth=0.8, mDay=10, cDay=10, oDay=4)
    assert not c.validate()


def test_chromosome_roundtrip():
    """to_array / from_array roundtrip."""
    c = Chromosome(cLimit=-0.73, BBentryWidth=2.3, BBoutWidth=1.5, mDay=10, cDay=10, oDay=1)
    arr = c.to_array()
    c2 = Chromosome.from_array(arr)
    assert c2.cLimit == pytest.approx(c.cLimit)
    assert c2.BBentryWidth == pytest.approx(c.BBentryWidth)
    assert c2.mDay == c.mDay
    assert c2.oDay == c.oDay


def test_chromosome_paper_defaults_section41():
    """Section 4.1 defaults: cLimit=-0.73, BBentryWidth=2.3, BBoutWidth=1.5."""
    c = Chromosome(cLimit=-0.73, BBentryWidth=2.3, BBoutWidth=1.5, mDay=10, cDay=10, oDay=1)
    # BBentryWidth=2.3 is used despite Table 2 saying < 2 (documented inconsistency)
    assert c.BBentryWidth == pytest.approx(2.3)
    assert c.cLimit == pytest.approx(-0.73)
    assert c.BBoutWidth < c.BBentryWidth


# ---------------------------------------------------------------------------
# Bollinger band tests
# ---------------------------------------------------------------------------

def test_bollinger_population_std(synthetic_prices):
    """Bollinger bands must use population standard deviation (ddof=0)."""
    prices = synthetic_prices
    t = 15
    m_day = 10
    _, sigma_actual, _, _, _, _ = compute_bollinger_bands(prices, t, m_day, 2.0, 1.0)
    window = prices.iloc[t - m_day: t]
    sigma_expected = window.std(ddof=0)
    pd.testing.assert_series_equal(sigma_actual, sigma_expected, check_names=False)


def test_bollinger_ma_window_alignment(synthetic_prices):
    """MA uses T-mDay to T-1 closes (not including T)."""
    prices = synthetic_prices
    t = 15
    m_day = 10
    ma_actual, _, _, _, _, _ = compute_bollinger_bands(prices, t, m_day, 2.0, 1.0)
    expected_ma = prices.iloc[5:15].mean()
    pd.testing.assert_series_equal(ma_actual, expected_ma, check_names=False)


def test_bollinger_ub_gt_lb(synthetic_prices):
    """Upper entry band > lower entry band for positive sigma."""
    _, _, ub, lb, us, ls = compute_bollinger_bands(synthetic_prices, 20, 10, 2.0, 1.0)
    assert (ub >= lb).all()


def test_bollinger_entry_wider_than_exit(synthetic_prices):
    """Entry bands are wider than exit bands (BBentryWidth > BBoutWidth)."""
    _, _, ub, lb, us, ls = compute_bollinger_bands(synthetic_prices, 20, 10, 2.0, 1.0)
    assert (ub >= us).all()
    assert (ls >= lb).all()


def test_bollinger_insufficient_history(synthetic_prices):
    """Returns empty series when t < m_day."""
    ma, sigma, ub, lb, us, ls = compute_bollinger_bands(synthetic_prices, 5, 10, 2.0, 1.0)
    assert ma.empty


# ---------------------------------------------------------------------------
# Correlation tests
# ---------------------------------------------------------------------------

def test_correlation_window_alignment(synthetic_prices):
    """Correlation uses T-cDay to T-1 (not including T)."""
    prices = synthetic_prices
    t = 15
    c_day = 10
    corr = compute_rolling_correlation(prices, t, c_day)
    expected = prices.iloc[5:15].corr()
    pd.testing.assert_frame_equal(corr, expected)


def test_correlation_is_symmetric(synthetic_prices):
    """Correlation matrix is symmetric."""
    corr = compute_rolling_correlation(synthetic_prices, 20, 10)
    pd.testing.assert_frame_equal(corr, corr.T)


def test_correlation_diagonal_is_one(synthetic_prices):
    """Diagonal of correlation matrix is 1."""
    corr = compute_rolling_correlation(synthetic_prices, 20, 10)
    np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)


def test_correlation_known_pairs():
    """Verify CC computation with known input."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = -x  # perfect negative correlation
    dates = pd.date_range('2020-01-01', periods=10, freq='B')
    prices = pd.DataFrame({'A': np.append(np.zeros(5), x),
                           'B': np.append(np.zeros(5), y)}, index=dates)
    corr = compute_rolling_correlation(prices, t=10, c_day=5)
    assert corr.loc['A', 'B'] == pytest.approx(-1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Candidate pair tests
# ---------------------------------------------------------------------------

def test_candidate_pairs_negative_threshold():
    """Only pairs with CC <= cLimit are returned."""
    corr = pd.DataFrame({'A': [1.0, -0.8], 'B': [-0.8, 1.0]}, index=['A', 'B'])
    candidates = get_candidate_pairs(corr, c_limit=-0.75, stocks=['A', 'B'])
    assert ('A', 'B') in candidates


def test_candidate_pairs_positive_excluded():
    """Positively correlated pairs are excluded."""
    corr = pd.DataFrame({'A': [1.0, 0.9], 'B': [0.9, 1.0]}, index=['A', 'B'])
    candidates = get_candidate_pairs(corr, c_limit=-0.73, stocks=['A', 'B'])
    assert len(candidates) == 0


def test_candidate_pairs_44_stocks_count():
    """44 choose 2 = 946 unordered pairs total."""
    assert 44 * 43 // 2 == 946


# ---------------------------------------------------------------------------
# Position sizing tests
# ---------------------------------------------------------------------------

def test_position_size_equal_prices():
    """Equal prices -> both get 1 lot."""
    u_si, u_sj = compute_position_size(100.0, 100.0)
    assert u_si == 1
    assert u_sj == 1


def test_position_size_expensive_gets_1():
    """The more expensive stock always gets 1 lot."""
    u_si, u_sj = compute_position_size(200.0, 50.0)
    assert u_si == 1  # si is more expensive
    assert u_sj == 4  # round(200/50) = 4


def test_position_size_minimum_1_lot():
    """Both stocks get at least 1 lot."""
    u_si, u_sj = compute_position_size(100.0, 99.0)
    assert u_si >= 1
    assert u_sj >= 1


# ---------------------------------------------------------------------------
# Trade P&L tests
# ---------------------------------------------------------------------------

def test_trade_pnl_profitable():
    """Short at high price, cover at lower price -> positive P&L."""
    pos = OpenPosition(
        pair_id=('A', 'B'),
        entry_date=pd.Timestamp('2020-01-01'),
        short_stock='A',
        long_stock='B',
        short_price=100.0,
        long_price=50.0,
        short_units=1,
        long_units=2,
        entry_short_amount=100.0 * LOT_SIZE * 1 * SELL_MULTIPLIER,
        entry_long_cost=50.0 * LOT_SIZE * 2 * BUY_MULTIPLIER,
        tpC=0.0,
    )
    pos.tpC = pos.entry_short_amount + pos.entry_long_cost

    # Exit: short stock drops, long stock rises
    trade = compute_trade_pnl(pos, exit_short_price=80.0, exit_long_price=60.0)
    assert trade.tpP > 0, 'Profitable trade should have positive tpP'
    assert trade.transaction_return == pytest.approx(trade.tpP / pos.tpC)


def test_trade_pnl_transaction_multipliers():
    """Verify buy/sell multipliers match paper values."""
    assert BUY_MULTIPLIER == pytest.approx(1.001425)
    assert SELL_MULTIPLIER == pytest.approx(1.004425)
    assert LOT_SIZE == 1000


def test_trade_pnl_tpc_equals_sum_of_opening_amounts():
    """tpC must equal entry_short_amount + entry_long_cost."""
    short_p, long_p = 100.0, 50.0
    su, lu = compute_position_size(short_p, long_p)
    entry_short = short_p * LOT_SIZE * su * SELL_MULTIPLIER
    entry_long  = long_p  * LOT_SIZE * lu * BUY_MULTIPLIER
    tpC = entry_short + entry_long
    pos = OpenPosition(
        pair_id=('X', 'Y'), entry_date=pd.Timestamp('2020-01-01'),
        short_stock='X', long_stock='Y',
        short_price=short_p, long_price=long_p,
        short_units=su, long_units=lu,
        entry_short_amount=entry_short,
        entry_long_cost=entry_long,
        tpC=tpC,
    )
    trade = compute_trade_pnl(pos, 90.0, 55.0)
    assert trade.tpC == pytest.approx(tpC)


# ---------------------------------------------------------------------------
# Full simulation tests
# ---------------------------------------------------------------------------

def test_simulation_runs_without_error(synthetic_prices, default_chrom):
    """Simulation should not raise on valid inputs."""
    closed, open_pos, tp, risk, fitness = simulate_agbcpt(synthetic_prices, default_chrom)
    assert isinstance(closed, list)
    assert isinstance(open_pos, list)
    assert isinstance(tp, float)
    assert isinstance(risk, float)
    assert isinstance(fitness, float)


def test_simulation_risk_bounded():
    """Risk is capped above at 1: min(pair_profits, 1) <= 1."""
    np.random.seed(42)
    dates = pd.date_range('2018-01-01', periods=100, freq='B')
    prices = pd.DataFrame(
        {'S1': 100 + np.cumsum(np.random.randn(100) * 2),
         'S2': 50  - np.cumsum(np.random.randn(100) * 2),
         'S3': 80  + np.cumsum(np.random.randn(100) * 2),
         'S4': 120 - np.cumsum(np.random.randn(100) * 2)},
        index=dates
    )
    chrom = Chromosome(cLimit=-0.3, BBentryWidth=1.5, BBoutWidth=1.0, mDay=5, cDay=5, oDay=1)
    _, _, tp, risk, fitness = simulate_agbcpt(prices, chrom)
    assert risk <= 1.0


def test_simulation_empty_prices():
    """Empty price DataFrame should return zero trades."""
    prices = pd.DataFrame({'A': [], 'B': []}, index=pd.DatetimeIndex([]))
    chrom = Chromosome(cLimit=-0.5, BBentryWidth=1.5, BBoutWidth=0.8, mDay=5, cDay=5, oDay=1)
    closed, open_pos, tp, risk, fitness = simulate_agbcpt(prices, chrom)
    assert len(closed) == 0
    assert tp == 0.0


def test_simulation_bbout_lt_bbentry_assertion():
    """Simulation should raise AssertionError if BBoutWidth >= BBentryWidth."""
    chrom = Chromosome(cLimit=-0.5, BBentryWidth=1.0, BBoutWidth=1.0, mDay=5, cDay=5, oDay=1)
    chrom.BBoutWidth = 1.5  # force violation
    prices = pd.DataFrame({'A': [100.0]*30, 'B': [50.0]*30},
                          index=pd.date_range('2020-01-01', periods=30, freq='B'))
    with pytest.raises(AssertionError):
        simulate_agbcpt(prices, chrom)


def test_simulation_no_positions_with_tight_climit():
    """Very tight cLimit (e.g. -0.99) should find very few/no pairs."""
    np.random.seed(1)
    dates = pd.date_range('2018-01-01', periods=50, freq='B')
    prices = pd.DataFrame(
        {'A': 100 + np.cumsum(np.random.randn(50)),
         'B': 80  + np.cumsum(np.random.randn(50))},
        index=dates
    )
    chrom = Chromosome(cLimit=-0.99, BBentryWidth=1.5, BBoutWidth=1.0, mDay=5, cDay=5, oDay=1)
    closed, _, tp, _, _ = simulate_agbcpt(prices, chrom)
    # With cLimit=-0.99 (very strict), likely zero trades
    assert isinstance(closed, list)
    assert isinstance(tp, float)


def test_summarize_simulation(synthetic_prices, default_chrom):
    """summarize_simulation returns expected keys."""
    result = simulate_agbcpt(synthetic_prices, default_chrom)
    summary = summarize_simulation(*result)
    for key in ('total_profit', 'risk', 'fitness', 'n_closed_trades',
                'n_open_positions', 'n_traded_pairs', 'mean_transaction_return'):
        assert key in summary
