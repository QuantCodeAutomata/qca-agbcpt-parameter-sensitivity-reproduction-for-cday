"""
Data download and caching for Taiwan 50 stock universe.
Primary source: Yahoo Finance via yfinance.
Fallback note: Massive API covers US markets only; Taiwan stocks require yfinance.
Data stored as daily close prices aligned on common Taiwan trading calendar.
"""
import os
import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf

from data.taiwan_stocks import TAIWAN_STOCKS, YF_TO_CODE

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent
_PRICE_CACHE = DATA_DIR / 'taiwan_prices.parquet'
_CSV_CACHE = DATA_DIR / 'taiwan_prices.csv'


def download_taiwan_prices(
    start: str = '2008-01-01',
    end: str = '2020-12-31',
    use_cache: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download daily adjusted close prices for the 44 Taiwan stocks.

    Parameters
    ----------
    start : str
        Start date 'YYYY-MM-DD' (include warm-up before experiment start).
    end : str
        End date 'YYYY-MM-DD'.
    use_cache : bool
        If True, load from disk cache if available.
    force_refresh : bool
        If True, ignore cache and re-download.

    Returns
    -------
    pd.DataFrame
        Date-indexed DataFrame with stock codes (S1101 etc.) as columns.
        Values are adjusted closing prices in TWD.
        NaN where data unavailable.
    """
    cache_file = _CSV_CACHE
    if use_cache and not force_refresh and cache_file.exists():
        logger.info('Loading prices from cache: %s', cache_file)
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return _filter_date_range(df, start, end)

    logger.info('Downloading Taiwan stock prices via yfinance ...')
    yf_symbols = list(TAIWAN_STOCKS.values())

    # Download in batch
    raw = yf.download(
        tickers=yf_symbols,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by='ticker',
        threads=True,
    )

    # Extract Close prices and rename to paper codes
    frames = {}
    for yf_sym in yf_symbols:
        code = YF_TO_CODE[yf_sym]
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                close_col = raw[yf_sym]['Close'] if yf_sym in raw.columns.get_level_values(0) else None
            else:
                close_col = raw['Close'] if len(yf_symbols) == 1 else None
            if close_col is not None:
                frames[code] = close_col
        except (KeyError, TypeError):
            logger.warning('No data for %s (%s)', code, yf_sym)

    if not frames:
        raise RuntimeError('No price data downloaded. Check internet connection and yfinance.')

    df = pd.DataFrame(frames)
    df.index = pd.to_datetime(df.index)
    df.index.name = 'date'
    df.sort_index(inplace=True)

    # Drop rows where all stocks are NaN (non-trading days)
    df.dropna(how='all', inplace=True)

    # Save cache
    df.to_csv(cache_file)
    logger.info('Saved price cache to %s with shape %s', cache_file, df.shape)

    return _filter_date_range(df, start, end)


def _filter_date_range(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Slice DataFrame to [start, end] date range inclusive."""
    return df.loc[start:end]


def get_prices_for_period(
    start: str,
    end: str,
    min_coverage: float = 0.8,
) -> pd.DataFrame:
    """
    Load prices for a specific period, dropping stocks below coverage threshold.

    Parameters
    ----------
    start : str
        Period start 'YYYY-MM-DD'.
    end : str
        Period end 'YYYY-MM-DD'.
    min_coverage : float
        Minimum fraction of non-NaN rows required to keep a stock.

    Returns
    -------
    pd.DataFrame
        Aligned, filtered price DataFrame.
    """
    # Always load with warm-up buffer
    buf_start = str(pd.Timestamp(start) - pd.DateOffset(months=3))[:10]
    df = download_taiwan_prices(start=buf_start, end=end)

    # Filter to period
    df_period = df.loc[start:end].copy()

    # Drop stocks with insufficient coverage
    coverage = df_period.notna().mean()
    kept = coverage[coverage >= min_coverage].index.tolist()
    df_period = df_period[kept]

    if len(kept) < 20:
        logger.warning('Only %d stocks with sufficient coverage; results may differ from paper.', len(kept))

    return df_period


def align_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forward-fill at most 1 day to handle minor calendar gaps, then drop
    any remaining NaN rows. This is conservative and documented.

    Parameters
    ----------
    df : pd.DataFrame
        Raw price DataFrame.

    Returns
    -------
    pd.DataFrame
        Aligned price DataFrame with minimal forward-filling.
    """
    df = df.ffill(limit=1)
    df = df.dropna(how='all')
    return df


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    prices = download_taiwan_prices(start='2008-01-01', end='2020-12-31')
    print(f'Downloaded {prices.shape[1]} stocks, {prices.shape[0]} trading days')
    print(f'Date range: {prices.index[0].date()} to {prices.index[-1].date()}')
    print(prices.head())
