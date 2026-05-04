"""Data loading utilities for the S&P 500 portfolio simulator.

The notebook imports this module so data acquisition and cleaning stay separate
from the analysis workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf


DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "JPM",
    "JNJ",
    "XOM",
    "AMZN",
    "META",
    "V",
    "UNH",
    "NVDA",
    "BRK-B",
]


@dataclass(frozen=True)
class MarketData:
    """Cleaned market data returned by ``load_sp500_data``."""

    prices: pd.DataFrame
    returns: pd.DataFrame
    summary: pd.DataFrame


def _adj_close_from_download(raw: pd.DataFrame) -> pd.DataFrame:
    """Extract adjusted close prices from yfinance's possible output layouts."""
    if raw.empty:
        raise ValueError("yfinance returned an empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Adj Close" in raw.columns.get_level_values(0):
            prices = raw["Adj Close"]
        elif "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"]
        else:
            raise ValueError("Downloaded data does not contain Adj Close or Close prices.")
    elif "Adj Close" in raw.columns:
        prices = raw[["Adj Close"]].copy()
    elif "Close" in raw.columns:
        prices = raw[["Close"]].copy()
    else:
        prices = raw.copy()

    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    return prices.sort_index()


def load_sp500_data(
    tickers: Iterable[str] | None = None,
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    max_missing_ratio: float = 0.05,
    auto_adjust: bool = False,
) -> MarketData:
    """Download prices, clean missing values, and compute daily log returns.

    Parameters
    ----------
    tickers:
        Iterable of Yahoo Finance ticker symbols. Defaults to a diversified
        12-stock S&P 500 sample.
    start, end:
        Date range passed to yfinance. Yahoo treats ``end`` as exclusive.
    max_missing_ratio:
        Tickers with more missing observations than this threshold are dropped.
    auto_adjust:
        Passed through to ``yf.download``. Keep ``False`` to request Adj Close
        explicitly when Yahoo provides it.
    """
    selected_tickers = list(tickers or DEFAULT_TICKERS)
    if not selected_tickers:
        raise ValueError("At least one ticker is required.")

    raw = yf.download(
        selected_tickers,
        start=start,
        end=end,
        progress=False,
        auto_adjust=auto_adjust,
        group_by="column",
    )
    raw_prices = _adj_close_from_download(raw)
    raw_prices = raw_prices.reindex(columns=selected_tickers)

    missing_ratio = raw_prices.isna().mean()
    kept_tickers = missing_ratio[missing_ratio <= max_missing_ratio].index.tolist()
    dropped_tickers = missing_ratio[missing_ratio > max_missing_ratio].index.tolist()
    if not kept_tickers:
        raise ValueError("All tickers exceeded the missing-data threshold.")

    prices = raw_prices[kept_tickers].ffill().dropna(how="any")
    returns = np.log(prices / prices.shift(1)).dropna(how="any")

    summary = pd.DataFrame(
        {
            "requested_tickers": [", ".join(selected_tickers)],
            "kept_tickers": [", ".join(kept_tickers)],
            "dropped_tickers": [", ".join(dropped_tickers) if dropped_tickers else "None"],
            "trading_days_prices": [len(prices)],
            "trading_days_returns": [len(returns)],
            "start_date": [prices.index.min()],
            "end_date": [prices.index.max()],
            "max_missing_ratio": [max_missing_ratio],
        }
    )
    return MarketData(prices=prices, returns=returns, summary=summary)
