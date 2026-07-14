"""
AGBCPT (Adaptive Genetic-Based Correlated Pairs Trading) daily trading engine.

Implements the paper-specific trading logic:
- Negative-correlation pair screening (CC <= cLimit where cLimit < 0)
- Individual-stock Bollinger-band crossing entry/exit rules
- Equal-cost integer long/short position sizing
- Transaction-cost-adjusted P&L accounting

Chromosome: [cLimit, BBentryWidth, BBoutWidth, mDay, cDay, oDay]

Key paper ambiguity documented:
  BBentryWidth=2.3 used in Section 4.1 defaults contradicts Table 2 range BBentryWidth<2.
  This is preserved for faithful replication.

Transaction multipliers (inferred from paper worked example):
  Buy-side:   price * units * 1000 * 1.001425
  Short-side: price * units * 1000 * 1.004425

Paper reference: AGBCPT pairs trading methodology.
# Custom — Context7 found no library equivalent for this specific pairs-trading engine.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Transaction cost multipliers (inferred from paper worked example)
# ---------------------------------------------------------------------------
BUY_MULTIPLIER: float = 1.001425    # long-buy expenditure multiplier
SELL_MULTIPLIER: float = 1.004425   # sell/short-side amount multiplier
LOT_SIZE: int = 1000                # shares per board lot (Taiwan convention)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Chromosome:
    """AGBCPT six-gene chromosome."""
    cLimit: float       # correlation threshold (negative, targets neg-corr pairs)
    BBentryWidth: float # Bollinger entry band width (sigma multiplier)
    BBoutWidth: float   # Bollinger exit band width (sigma multiplier, < BBentryWidth)
    mDay: int           # moving average / Bollinger lookback days
    cDay: int           # correlation lookback days
    oDay: int           # forward observation lag (signal detection window)

    def to_array(self) -> np.ndarray:
        return np.array([self.cLimit, self.BBentryWidth, self.BBoutWidth,
                         float(self.mDay), float(self.cDay), float(self.oDay)])

    @staticmethod
    def from_array(arr: np.ndarray) -> 'Chromosome':
        return Chromosome(
            cLimit=float(arr[0]),
            BBentryWidth=float(arr[1]),
            BBoutWidth=float(arr[2]),
            mDay=int(round(arr[3])),
            cDay=int(round(arr[4])),
            oDay=int(round(arr[5])),
        )

    def validate(self) -> bool:
        """Check chromosome is within valid gene ranges."""
        return (
            -1 < self.cLimit < 1
            and 0 < self.BBentryWidth
            and 0 < self.BBoutWidth < self.BBentryWidth
            and 5 <= self.mDay <= 20
            and 5 <= self.cDay <= 20
            and 1 <= self.oDay <= 3
        )


@dataclass
class OpenPosition:
    """Tracks an open pair trade."""
    pair_id: Tuple[str, str]  # (short_stock, long_stock)
    entry_date: pd.Timestamp
    short_stock: str
    long_stock: str
    short_price: float   # entry close price of short stock
    long_price: float    # entry close price of long stock
    short_units: int     # number of lots for short leg
    long_units: int      # number of lots for long leg
    entry_short_amount: float  # entry short-side amount (including fee)
    entry_long_cost: float     # entry long-buy cost (including fee)
    tpC: float                 # pair transaction cost = sum of two opening amounts


@dataclass
class ClosedTrade:
    """Completed pair trade with realized P&L."""
    pair_id: Tuple[str, str]
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    short_stock: str
    long_stock: str
    short_units: int
    long_units: int
    short_entry_price: float
    long_entry_price: float
    short_exit_price: float
    long_exit_price: float
    entry_short_amount: float
    entry_long_cost: float
    exit_buyback_cost: float   # cost to close short leg
    exit_sell_amount: float    # proceeds from closing long leg
    tpC: float
    tpP: float                 # net monetary profit
    transaction_return: float  # tpP / tpC


# ---------------------------------------------------------------------------
# Core indicator computation
# ---------------------------------------------------------------------------

def compute_rolling_correlation(
    prices: pd.DataFrame,
    t: int,
    c_day: int,
) -> pd.DataFrame:
    """
    Compute pairwise Pearson correlation matrix using closes T-cDay to T-1.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price matrix, shape (total_days, n_stocks).
    t : int
        Current day index (0-based).
    c_day : int
        Number of lookback days for correlation.

    Returns
    -------
    pd.DataFrame
        Symmetric correlation matrix (n_stocks x n_stocks).
        Returns empty DataFrame if insufficient history.
    """
    if t < c_day:
        return pd.DataFrame()
    window = prices.iloc[t - c_day: t]  # T-cDay to T-1
    return window.corr(method='pearson')


def compute_bollinger_bands(
    prices: pd.DataFrame,
    t: int,
    m_day: int,
    bb_entry_width: float,
    bb_out_width: float,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Compute moving average, population std, entry and exit Bollinger bands
    for all stocks at day T using closes T-mDay to T-1.

    Uses population standard deviation (ddof=0) as specified by the paper.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price matrix.
    t : int
        Current day index (0-based).
    m_day : int
        Lookback window for MA and sigma.
    bb_entry_width : float
        Entry band width (sigma multiplier, BBentryWidth).
    bb_out_width : float
        Exit band width (sigma multiplier, BBoutWidth).

    Returns
    -------
    Tuple of (MA, sigma, UB, LB, US, LS) as pd.Series indexed by stock.
    """
    if t < m_day:
        empty = pd.Series(dtype=float)
        return empty, empty, empty, empty, empty, empty
    window = prices.iloc[t - m_day: t]  # T-mDay to T-1
    ma = window.mean()                  # moving average
    sigma = window.std(ddof=0)          # population standard deviation
    ub = ma + bb_entry_width * sigma    # upper entry band
    lb = ma - bb_entry_width * sigma    # lower entry band
    us = ma + bb_out_width * sigma      # upper exit band
    ls = ma - bb_out_width * sigma      # lower exit band
    return ma, sigma, ub, lb, us, ls


def get_candidate_pairs(
    corr_matrix: pd.DataFrame,
    c_limit: float,
    stocks: List[str],
) -> List[Tuple[str, str]]:
    """
    Identify candidate pairs where Pearson CC <= cLimit.

    Because cLimit is negative, this targets negatively correlated pairs.

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Full pairwise correlation matrix.
    c_limit : float
        Correlation threshold (negative in paper).
    stocks : List[str]
        List of stock codes present in correlation matrix.

    Returns
    -------
    List of unordered pair tuples (stock_i, stock_j) with i < j.
    """
    candidates = []
    n = len(stocks)
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = stocks[i], stocks[j]
            if si not in corr_matrix.index or sj not in corr_matrix.index:
                continue
            cc = corr_matrix.loc[si, sj]
            if pd.isna(cc):
                continue
            if cc <= c_limit:
                candidates.append((si, sj))
    return candidates


# ---------------------------------------------------------------------------
# Position sizing (equal-cost integer-lot rule)
# ---------------------------------------------------------------------------

def compute_position_size(
    price_si: float,
    price_sj: float,
) -> Tuple[int, int]:
    """
    Determine lot counts for an equal-cost pair trade.

    The more expensive stock gets 1 lot; the cheaper stock gets
    round(high_price / low_price) lots so notionals are approximately equal.

    Parameters
    ----------
    price_si : float
        Entry close price of stock si.
    price_sj : float
        Entry close price of stock sj.

    Returns
    -------
    Tuple (units_si, units_sj) in lots (each lot = 1000 shares).
    """
    if price_si >= price_sj:
        units_si = 1
        units_sj = max(1, round(price_si / price_sj))
    else:
        units_sj = 1
        units_si = max(1, round(price_sj / price_si))
    return units_si, units_sj


# ---------------------------------------------------------------------------
# Daily signal evaluation
# ---------------------------------------------------------------------------

def check_entry_signal(
    prices: pd.DataFrame,
    t: int,
    o_day: int,
    si: str,
    sj: str,
    ub: pd.Series,
    lb: pd.Series,
) -> Optional[str]:
    """
    Check if a candidate pair has an entry signal on day T.

    Entry for orientation (short si, long sj):
      cp_{T-oDay}^{si} > UB_i(T) > cp_T^{si}   [si crosses upper band downward]
      cp_{T-oDay}^{sj} < LB_j(T) < cp_T^{sj}   [sj crosses lower band upward]

    Also checks the reverse orientation (short sj, long si).

    Parameters
    ----------
    prices : pd.DataFrame
        Full price matrix.
    t : int
        Current day index (0-based).
    o_day : int
        Observation lag.
    si, sj : str
        Stock codes for the pair.
    ub, lb : pd.Series
        Upper and lower entry Bollinger bands for all stocks at day T.

    Returns
    -------
    'si_short': short si / long sj
    'sj_short': short sj / long si
    None: no entry signal
    """
    if t < o_day:
        return None
    if si not in prices.columns or sj not in prices.columns:
        return None
    if si not in ub.index or sj not in ub.index:
        return None

    cp_t_si = prices.iloc[t][si]
    cp_t_sj = prices.iloc[t][sj]
    cp_lag_si = prices.iloc[t - o_day][si]
    cp_lag_sj = prices.iloc[t - o_day][sj]

    if any(pd.isna([cp_t_si, cp_t_sj, cp_lag_si, cp_lag_sj])):
        return None
    if any(pd.isna([ub.get(si, np.nan), lb.get(si, np.nan),
                    ub.get(sj, np.nan), lb.get(sj, np.nan)])):
        return None

    # Check orientation: short si, long sj
    si_crosses_ub_down = cp_lag_si > ub[si] > cp_t_si
    sj_crosses_lb_up = cp_lag_sj < lb[sj] < cp_t_sj
    if si_crosses_ub_down and sj_crosses_lb_up:
        return 'si_short'

    # Check reverse orientation: short sj, long si
    sj_crosses_ub_down = cp_lag_sj > ub[sj] > cp_t_sj
    si_crosses_lb_up = cp_lag_si < lb[si] < cp_t_si
    if sj_crosses_ub_down and si_crosses_lb_up:
        return 'sj_short'

    return None


def check_exit_signal(
    prices: pd.DataFrame,
    t: int,
    o_day: int,
    pos: OpenPosition,
    us: pd.Series,
    ls: pd.Series,
) -> bool:
    """
    Check if an open position should be exited on day T.

    Exit when both legs satisfy their exit band crossing:
      Short leg (si): cp_{T-oDay}^{si} > LS_i(T) > cp_T^{si}
      Long leg  (sj): cp_{T-oDay}^{sj} < US_j(T) < cp_T^{sj}

    Parameters
    ----------
    prices : pd.DataFrame
        Full price matrix.
    t : int
        Current day index.
    o_day : int
        Observation lag.
    pos : OpenPosition
        Active open position.
    us, ls : pd.Series
        Upper and lower exit bands for all stocks at day T.

    Returns
    -------
    bool
        True if exit conditions are met for both legs.
    """
    if t < o_day:
        return False
    si = pos.short_stock
    sj = pos.long_stock
    if si not in prices.columns or sj not in prices.columns:
        return False
    if si not in us.index or sj not in us.index:
        return False

    cp_t_si = prices.iloc[t][si]
    cp_t_sj = prices.iloc[t][sj]
    cp_lag_si = prices.iloc[t - o_day][si]
    cp_lag_sj = prices.iloc[t - o_day][sj]

    if any(pd.isna([cp_t_si, cp_t_sj, cp_lag_si, cp_lag_sj])):
        return False
    if any(pd.isna([us.get(si, np.nan), ls.get(si, np.nan),
                    us.get(sj, np.nan), ls.get(sj, np.nan)])):
        return False

    short_exit = cp_lag_si > ls[si] > cp_t_si  # short leg crosses lower exit band downward
    long_exit = cp_lag_sj < us[sj] < cp_t_sj   # long leg crosses upper exit band upward
    return short_exit and long_exit


# ---------------------------------------------------------------------------
# Trade accounting
# ---------------------------------------------------------------------------

def compute_trade_pnl(
    pos: OpenPosition,
    exit_short_price: float,
    exit_long_price: float,
) -> ClosedTrade:
    """
    Compute realized P&L for a closed pair trade.

    tpP = (entry_short_amount - exit_buyback_cost) + (exit_sell_amount - entry_long_cost)
    tpC = entry_short_amount + entry_long_cost   [sum of opening-leg amounts]
    transaction_return = tpP / tpC

    Parameters
    ----------
    pos : OpenPosition
        The open position being closed.
    exit_short_price : float
        Close price of the short stock on exit day.
    exit_long_price : float
        Close price of the long stock on exit day.

    Returns
    -------
    ClosedTrade
    """
    exit_buyback_cost = exit_short_price * LOT_SIZE * pos.short_units * BUY_MULTIPLIER
    exit_sell_amount = exit_long_price * LOT_SIZE * pos.long_units * SELL_MULTIPLIER
    tpP = (pos.entry_short_amount - exit_buyback_cost) + (exit_sell_amount - pos.entry_long_cost)
    transaction_return = tpP / pos.tpC if pos.tpC != 0 else 0.0
    return ClosedTrade(
        pair_id=pos.pair_id,
        entry_date=pos.entry_date,
        exit_date=pd.NaT,          # filled by caller
        short_stock=pos.short_stock,
        long_stock=pos.long_stock,
        short_units=pos.short_units,
        long_units=pos.long_units,
        short_entry_price=pos.short_price,
        long_entry_price=pos.long_price,
        short_exit_price=exit_short_price,
        long_exit_price=exit_long_price,
        entry_short_amount=pos.entry_short_amount,
        entry_long_cost=pos.entry_long_cost,
        exit_buyback_cost=exit_buyback_cost,
        exit_sell_amount=exit_sell_amount,
        tpC=pos.tpC,
        tpP=tpP,
        transaction_return=transaction_return,
    )


# ---------------------------------------------------------------------------
# Main simulation engine
# ---------------------------------------------------------------------------

def simulate_agbcpt(
    prices: pd.DataFrame,
    chrom: Chromosome,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[List[ClosedTrade], List[OpenPosition], float, float, float]:
    """
    Run AGBCPT daily trading simulation for a given chromosome.

    Paper-faithful implementation:
    - Signals computed using closes T-cDay to T-1 (correlation) and T-mDay to T-1 (bands).
    - Entry/exit evaluated using cp_{T-oDay} vs cp_T.
    - Same-day close execution (cp_T).
    - Population std (ddof=0).
    - No stop-loss, take-profit, or max holding period.
    - Open positions NOT force-closed at period end (paper-faithful).

    Performance note: inner loop uses numpy integer indexing throughout
    (replacing pandas .loc / Series.get lookups which were the main bottleneck).

    Parameters
    ----------
    prices : pd.DataFrame
        Date-indexed price matrix aligned on common calendar.
    chrom : Chromosome
        The chromosome specifying trading parameters.
    start_date : str, optional
        First date to count profits (warm-up can precede this).
    end_date : str, optional
        Last date of simulation.
    verbose : bool
        If True, log per-day activity.

    Returns
    -------
    Tuple: (closed_trades, open_positions, total_profit, risk, fitness)
    """
    assert chrom.BBoutWidth < chrom.BBentryWidth, 'BBoutWidth must be < BBentryWidth'
    assert chrom.oDay >= 1

    # Slice to requested window
    if start_date:
        prices = prices.loc[start_date:]
    if end_date:
        prices = prices.loc[:end_date]

    stocks = [c for c in prices.columns if prices[c].notna().sum() > 0]
    prices = prices[stocks].copy()
    n = len(prices)

    if n == 0 or len(stocks) < 2:
        return [], [], 0.0, 1.0, 0.0

    warm_up = max(chrom.cDay, chrom.mDay) + chrom.oDay

    # --- Convert to numpy once for fast inner-loop access ---
    arr = prices.values.astype(float)           # (T, N)
    dates = prices.index
    stock_names = list(stocks)                   # integer index → name

    # State: keyed by (short_idx, long_idx) ints for O(1) dict ops
    open_positions_np: Dict[Tuple[int, int], OpenPosition] = {}
    closed_trades: List[ClosedTrade] = []

    cDay   = chrom.cDay
    mDay   = chrom.mDay
    oDay   = chrom.oDay
    cLimit = chrom.cLimit
    bbe    = chrom.BBentryWidth
    bbo    = chrom.BBoutWidth

    for t in range(warm_up, n):
        day_date = dates[t]

        # --- Bollinger bands (numpy, ddof=0) over T-mDay .. T-1 ---
        w_band = arr[t - mDay: t, :]            # (mDay, N)
        ma     = np.nanmean(w_band, axis=0)     # (N,)
        sigma  = np.nanstd(w_band, axis=0, ddof=0)
        ub = ma + bbe * sigma                   # upper entry band
        lb = ma - bbe * sigma                   # lower entry band
        us = ma + bbo * sigma                   # upper exit band
        ls = ma - bbo * sigma                   # lower exit band

        # --- Current and lagged price vectors ---
        cp_t   = arr[t, :]                      # (N,)
        cp_lag = arr[t - oDay, :]               # (N,)

        # --- Exit open positions (integer-indexed, no pandas lookups) ---
        keys_to_close = []
        for key, pos in open_positions_np.items():
            si_idx, sj_idx = key
            # short leg crosses lower exit band downward; long leg crosses upper exit band upward
            short_exit = (cp_lag[si_idx] > ls[si_idx]) and (ls[si_idx] > cp_t[si_idx])
            long_exit  = (cp_lag[sj_idx] < us[sj_idx]) and (us[sj_idx] < cp_t[sj_idx])
            if short_exit and long_exit:
                keys_to_close.append(key)

        for key in keys_to_close:
            pos = open_positions_np.pop(key)
            exit_sp = cp_t[key[0]]
            exit_lp = cp_t[key[1]]
            if np.isnan(exit_sp) or np.isnan(exit_lp):
                open_positions_np[key] = pos   # restore: cannot close
                continue
            trade = compute_trade_pnl(pos, float(exit_sp), float(exit_lp))
            trade.exit_date = day_date
            closed_trades.append(trade)
            if verbose:
                logger.debug('Closed %s on %s tpP=%.2f', key, day_date.date(), trade.tpP)

        # --- Correlation matrix (numpy corrcoef on valid columns only) ---
        w_corr  = arr[t - cDay: t, :]          # (cDay, N)
        valid   = ~np.any(np.isnan(w_corr), axis=0)   # (N,) bool
        n_valid = int(valid.sum())
        if n_valid < 2:
            continue
        valid_idx = np.where(valid)[0]          # local→global index map
        # suppress NaN-divide warnings from zero-variance stocks (treated as NaN CC)
        with np.errstate(divide='ignore', invalid='ignore'):
            cc_local = np.corrcoef(w_corr[:, valid_idx].T)  # (n_valid, n_valid)

        # --- Candidate pairs: vectorized upper-triangle filter ---
        vi, vj = np.triu_indices(n_valid, k=1)
        cc_vals = cc_local[vi, vj]
        cand_mask = cc_vals <= cLimit
        cand_vi = vi[cand_mask]
        cand_vj = vj[cand_mask]

        # --- Entry signals for candidate pairs ---
        for ci, cj in zip(cand_vi, cand_vj):
            gi = int(valid_idx[ci])             # global stock index i
            gj = int(valid_idx[cj])             # global stock index j

            cpt_gi  = cp_t[gi];   cpt_gj  = cp_t[gj]
            clag_gi = cp_lag[gi]; clag_gj = cp_lag[gj]
            if np.isnan(cpt_gi) or np.isnan(cpt_gj) or np.isnan(clag_gi) or np.isnan(clag_gj):
                continue

            # Orientation 1: short gi, long gj
            si_short_gi = (clag_gi > ub[gi]) and (ub[gi] > cpt_gi)
            sj_long_gj  = (clag_gj < lb[gj]) and (lb[gj] < cpt_gj)
            # Orientation 2: short gj, long gi
            si_short_gj = (clag_gj > ub[gj]) and (ub[gj] > cpt_gj)
            sj_long_gi  = (clag_gi < lb[gi]) and (lb[gi] < cpt_gi)

            if si_short_gi and sj_long_gj:
                short_idx, long_idx = gi, gj
            elif si_short_gj and sj_long_gi:
                short_idx, long_idx = gj, gi
            else:
                continue

            key = (short_idx, long_idx)
            if key in open_positions_np:
                continue                        # no duplicate positions

            sp = cpt_gi if short_idx == gi else cpt_gj
            lp = cpt_gj if long_idx  == gj else cpt_gi
            if sp <= 0 or lp <= 0 or np.isnan(sp) or np.isnan(lp):
                continue

            units_short, units_long = compute_position_size(float(sp), float(lp))
            entry_short_amount = sp * LOT_SIZE * units_short * SELL_MULTIPLIER
            entry_long_cost    = lp * LOT_SIZE * units_long  * BUY_MULTIPLIER
            tpC = entry_short_amount + entry_long_cost

            open_positions_np[key] = OpenPosition(
                pair_id=(stock_names[short_idx], stock_names[long_idx]),
                entry_date=day_date,
                short_stock=stock_names[short_idx],
                long_stock=stock_names[long_idx],
                short_price=float(sp),
                long_price=float(lp),
                short_units=units_short,
                long_units=units_long,
                entry_short_amount=float(entry_short_amount),
                entry_long_cost=float(entry_long_cost),
                tpC=float(tpC),
            )
            if verbose:
                logger.debug('Opened (%s,%s) on %s', stock_names[short_idx],
                             stock_names[long_idx], day_date.date())

    # --- Aggregate results ---
    remaining_open = list(open_positions_np.values())

    # Pair-level profit aggregation
    pair_profits: Dict[Tuple, float] = {}
    for trade in closed_trades:
        pk = trade.pair_id
        pair_profits[pk] = pair_profits.get(pk, 0.0) + trade.transaction_return

    total_profit = float(sum(pair_profits.values(), 0.0))
    if pair_profits:
        risk = min(min(pair_profits.values()), 1.0)
    else:
        risk = 1.0  # no trades: guarded finite value; paper does not specify zero-trade handling

    if pair_profits and risk != 0:
        fitness = total_profit / risk
    elif total_profit == 0:
        fitness = 0.0
    else:
        fitness = total_profit / 1e-9  # avoid division by zero

    return closed_trades, remaining_open, total_profit, risk, fitness


# ---------------------------------------------------------------------------
# Results summary helper
# ---------------------------------------------------------------------------

def summarize_simulation(
    closed_trades: List[ClosedTrade],
    open_positions: List[OpenPosition],
    total_profit: float,
    risk: float,
    fitness: float,
) -> Dict:
    """Return a summary dict for a completed simulation."""
    return {
        'total_profit': total_profit,
        'risk': risk,
        'fitness': fitness,
        'n_closed_trades': len(closed_trades),
        'n_open_positions': len(open_positions),
        'n_traded_pairs': len(set(t.pair_id for t in closed_trades)),
        'mean_transaction_return': (
            float(np.mean([t.transaction_return for t in closed_trades]))
            if closed_trades else 0.0
        ),
    }
