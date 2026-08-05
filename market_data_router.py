"""Server-side market-data entitlement routing for PocketQuant."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import billing_service


DATA_SOURCE_YAHOO = "yahoo_finance"
DATA_SOURCE_COINAPI_BIGQUERY = "coinapi_bigquery"


class MarketDataAccessError(RuntimeError):
    """Raised when an account requests a market outside its data entitlement."""


def data_source_for_access_tier(access_tier: str) -> str:
    """Return the only market-data source an access tier may use."""
    tier = str(access_tier or "").strip().lower()
    if tier in {
        billing_service.ACCESS_BETA,
        billing_service.ACCESS_PREMIUM_PLUS,
    }:
        return DATA_SOURCE_YAHOO
    if tier in {
        billing_service.ACCESS_FREE,
        billing_service.ACCESS_SUBSCRIBER,
    }:
        return DATA_SOURCE_COINAPI_BIGQUERY
    raise MarketDataAccessError("This account does not have market-data access.")


def market_data_fetcher_for_access_tier(
    backtester: Any,
    access_tier: str,
) -> Callable[[list[str]], Any]:
    """Build a request-local fetcher; never store entitlement state globally."""
    source = data_source_for_access_tier(access_tier)
    if source == DATA_SOURCE_YAHOO:
        return backtester.fetch_market_data

    from coinapi_market_data import fetch_market_data

    return fetch_market_data


def market_data_label_for_access_tier(access_tier: str) -> str:
    source = data_source_for_access_tier(access_tier)
    if source == DATA_SOURCE_YAHOO:
        return "Yahoo Finance · all supported Yahoo markets"
    return "CoinAPI · crypto only"
