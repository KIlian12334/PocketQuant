"""Read CoinAPI minute candles from BigQuery and aggregate PocketQuant frames."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

import pandas as pd

from market_data_router import MarketDataAccessError


SUPPORTED_INTERVALS = {
    "1m",
    "5m",
    "15m",
    "30m",
    "1h",
    "4h",
    "1d",
    "1w",
    "1mo",
}

# The public DSL name remains exchange-neutral. The source symbol identifies the
# venue whose minute candles are stored in BigQuery.
CRYPTO_ASSETS = {
    "BTC-USD": "COINBASE_SPOT_BTC_USD",
    "BTCUSD": "COINBASE_SPOT_BTC_USD",
    "BTC/USD": "COINBASE_SPOT_BTC_USD",
    "XBT-USD": "COINBASE_SPOT_BTC_USD",
    "XBTUSD": "COINBASE_SPOT_BTC_USD",
    "ETH-USD": "COINBASE_SPOT_ETH_USD",
    "ETHUSD": "COINBASE_SPOT_ETH_USD",
    "ETH/USD": "COINBASE_SPOT_ETH_USD",
}

# Keep high-frequency result sizes bounded while preserving progressively longer
# history for larger bars. The underlying minute table remains complete.
DEFAULT_HISTORY_DAYS = {
    "1m": 30,
    "5m": 180,
    "15m": 365,
    "30m": 730,
    "1h": 1460,
    "4h": 2920,
    "1d": None,
    "1w": None,
    "1mo": None,
}


class CoinAPIMarketDataError(MarketDataAccessError):
    """Raised for unavailable, unsupported, or misconfigured crypto data."""


@dataclass(frozen=True)
class MarketRequest:
    interval: str
    dsl_asset: str
    symbol_id: str


def _setting(name: str, default: str) -> str:
    return str(os.getenv(name, default)).strip()


def bigquery_project() -> str:
    return _setting(
        "POCKETQUANT_MARKET_DATA_PROJECT",
        _setting("GOOGLE_CLOUD_PROJECT", _setting("POCKETQUANT_FIRESTORE_PROJECT", "")),
    )


def bigquery_dataset() -> str:
    return _setting("POCKETQUANT_MARKET_DATA_DATASET", "pocketquant_market_data")


def bigquery_table() -> str:
    return _setting("POCKETQUANT_MARKET_DATA_TABLE", "coinapi_ohlcv_1m")


def bigquery_location() -> str:
    return _setting("POCKETQUANT_MARKET_DATA_LOCATION", "europe-west1")


def fully_qualified_table() -> str:
    project = bigquery_project()
    if not project:
        raise CoinAPIMarketDataError(
            "CoinAPI market data is not configured: Google Cloud project is missing."
        )
    return f"{project}.{bigquery_dataset()}.{bigquery_table()}"


def normalize_crypto_asset(asset: str) -> tuple[str, str]:
    normalized = str(asset or "").strip().upper()
    symbol_id = CRYPTO_ASSETS.get(normalized)
    if symbol_id is None:
        raise CoinAPIMarketDataError(
            f"Asset {asset!r} is unavailable on the subscription market-data plan. "
            "Subscription accounts are restricted to the crypto assets stored by "
            "PocketQuant; BTC-USD and ETH-USD are currently available."
        )
    return normalized, symbol_id


def parse_market_request(interval_asset: str) -> MarketRequest:
    raw = str(interval_asset or "").strip()
    if "_" not in raw:
        raise CoinAPIMarketDataError(
            f"Invalid interval/asset combination: {interval_asset!r}."
        )
    interval, asset = raw.split("_", 1)
    if interval not in SUPPORTED_INTERVALS:
        raise CoinAPIMarketDataError(
            f"Unsupported crypto interval {interval!r}. "
            f"Available intervals: {', '.join(sorted(SUPPORTED_INTERVALS))}."
        )
    _, symbol_id = normalize_crypto_asset(asset)
    return MarketRequest(interval=interval, dsl_asset=asset, symbol_id=symbol_id)


def _bucket_expression(interval: str) -> str:
    fixed_seconds = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "4h": 14400,
        "1d": 86400,
    }
    if interval in fixed_seconds:
        seconds = fixed_seconds[interval]
        return (
            "TIMESTAMP_SECONDS("
            f"DIV(UNIX_SECONDS(time_period_start), {seconds}) * {seconds}"
            ")"
        )
    if interval == "1w":
        return "TIMESTAMP_TRUNC(time_period_start, WEEK(MONDAY), 'UTC')"
    if interval == "1mo":
        return "TIMESTAMP_TRUNC(time_period_start, MONTH, 'UTC')"
    raise CoinAPIMarketDataError(f"Unsupported crypto interval {interval!r}.")


def _history_days(interval: str) -> int | None:
    env_name = "POCKETQUANT_COINAPI_HISTORY_DAYS_" + re.sub(
        r"[^A-Z0-9]",
        "_",
        interval.upper(),
    )
    configured = str(os.getenv(env_name, "")).strip()
    if configured:
        days = int(configured)
        return days if days > 0 else None
    return DEFAULT_HISTORY_DAYS[interval]


def aggregation_sql(request: MarketRequest) -> tuple[str, list[Any]]:
    """Build parameterized GoogleSQL for causal OHLCV aggregation."""
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise CoinAPIMarketDataError(
            "google-cloud-bigquery is required for subscription market data."
        ) from exc

    filters = ["symbol_id = @symbol_id"]
    parameters: list[Any] = [
        bigquery.ScalarQueryParameter("symbol_id", "STRING", request.symbol_id)
    ]
    history_days = _history_days(request.interval)
    if history_days is not None:
        filters.append(
            "time_period_start >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), "
            "INTERVAL @history_days DAY)"
        )
        parameters.append(
            bigquery.ScalarQueryParameter("history_days", "INT64", history_days)
        )

    bucket = _bucket_expression(request.interval)
    table = fully_qualified_table()
    sql = f"""
        WITH minute_rows AS (
          SELECT
            {bucket} AS bar_start,
            time_period_start,
            price_open,
            price_high,
            price_low,
            price_close,
            volume_traded
          FROM `{table}`
          WHERE {' AND '.join(filters)}
        )
        SELECT
          bar_start,
          MIN(time_period_start) AS first_source_start,
          ARRAY_AGG(price_open IGNORE NULLS ORDER BY time_period_start ASC LIMIT 1)
            [SAFE_OFFSET(0)] AS price_open,
          MAX(price_high) AS price_high,
          MIN(price_low) AS price_low,
          ARRAY_AGG(price_close IGNORE NULLS ORDER BY time_period_start DESC LIMIT 1)
            [SAFE_OFFSET(0)] AS price_close,
          SUM(COALESCE(volume_traded, 0)) AS volume_traded
        FROM minute_rows
        GROUP BY bar_start
        HAVING price_close IS NOT NULL
        ORDER BY bar_start
    """
    return sql, parameters


def _bar_duration_offset(interval: str):
    offsets = {
        "1m": pd.Timedelta(minutes=1),
        "5m": pd.Timedelta(minutes=5),
        "15m": pd.Timedelta(minutes=15),
        "30m": pd.Timedelta(minutes=30),
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
        "1w": pd.Timedelta(weeks=1),
        "1mo": pd.DateOffset(months=1),
    }
    return offsets[interval]


def _query_request(request: MarketRequest, client=None) -> pd.DataFrame:
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise CoinAPIMarketDataError(
            "google-cloud-bigquery is required for subscription market data."
        ) from exc

    client = client or bigquery.Client(
        project=bigquery_project(),
        location=bigquery_location(),
    )
    sql, parameters = aggregation_sql(request)
    job_config = bigquery.QueryJobConfig(query_parameters=parameters)
    rows = list(
        client.query(
            sql,
            job_config=job_config,
            location=bigquery_location(),
        ).result()
    )
    if not rows:
        raise CoinAPIMarketDataError(
            f"No stored CoinAPI minute candles are available for "
            f"{request.dsl_asset} / {request.interval}."
        )

    frame = pd.DataFrame(
        [
            {
                "bar_start": row["bar_start"],
                "first_source_start": row["first_source_start"],
                "open": row["price_open"],
                "high": row["price_high"],
                "low": row["price_low"],
                "close": row["price_close"],
                "volume": row["volume_traded"],
            }
            for row in rows
        ]
    )
    frame["bar_start"] = pd.to_datetime(frame["bar_start"], utc=True)
    frame["first_source_start"] = pd.to_datetime(
        frame["first_source_start"],
        utc=True,
    )
    frame = frame.drop_duplicates(subset=["bar_start"], keep="last")
    frame = frame.set_index("bar_start").sort_index()
    if (
        request.interval != "1m"
        and not frame.empty
        and frame.iloc[0]["first_source_start"] > frame.index[0]
    ):
        # A finite minute archive can begin in the middle of a larger bucket.
        # That first partial aggregate is not a valid historical candle.
        frame = frame.iloc[1:]
    frame = frame.drop(columns=["first_source_start"])
    frame.index = frame.index + _bar_duration_offset(request.interval)
    frame.index = frame.index.tz_convert(None)
    completed_at = pd.Timestamp.now(tz="UTC").tz_localize(None)
    frame = frame.loc[frame.index <= completed_at]
    if frame.empty:
        raise CoinAPIMarketDataError(
            f"No completed CoinAPI candles are available for "
            f"{request.dsl_asset} / {request.interval}."
        )

    prefix = f"{request.interval}_{request.dsl_asset}"
    frame = frame.rename(
        columns={
            "open": f"{prefix}_open",
            "high": f"{prefix}_high",
            "low": f"{prefix}_low",
            "close": f"{prefix}_close",
            "volume": f"{prefix}_volume",
        }
    )
    frame[f"{prefix}__bar_available"] = True
    return frame


def fetch_market_data(
    unique_interval_asset_combinations: list[str],
    *,
    client=None,
) -> pd.DataFrame:
    """Return the same causal dataframe contract as the Yahoo backend."""
    if not unique_interval_asset_combinations:
        raise CoinAPIMarketDataError(
            "No interval/asset combinations found in the strategy."
        )
    requests = [
        parse_market_request(item)
        for item in sorted(set(unique_interval_asset_combinations))
    ]

    merged = pd.DataFrame()
    for request in requests:
        frame = _query_request(request, client=client)
        merged = frame if merged.empty else merged.join(frame, how="outer")

    merged = merged.sort_index()
    availability = [
        column for column in merged.columns if column.endswith("__bar_available")
    ]
    for column in availability:
        merged[column] = merged[column].fillna(False).astype(bool)
    values = [column for column in merged.columns if column not in availability]
    merged[values] = merged[values].ffill()
    return merged
