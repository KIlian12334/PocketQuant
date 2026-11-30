import copy
import datetime as dt
from typing import Any

import pandas as pd
import requests

import price_action_features


COINBASE_API_BASE_URL = "https://api.coinbase.com/api/v3/brokerage"
COINBASE_PUBLIC_HEADERS = {
    "Accept": "application/json",
    "Cache-Control": "no-cache",
    "User-Agent": "PocketQuant/coinbase-live-terminal",
}

COINBASE_INTERVAL_TO_GRANULARITY = {
    "1m": "ONE_MINUTE",
    "5m": "FIVE_MINUTE",
    "15m": "FIFTEEN_MINUTE",
    "30m": "THIRTY_MINUTE",
    "1h": "ONE_HOUR",
    "4h": "FOUR_HOUR",
    "1d": "ONE_DAY",
}
COINBASE_INTERVAL_TO_PANDAS_FREQ = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

DEFAULT_COINBASE_PRODUCTS = (
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "XRP-USD",
    "DOGE-USD",
    "ADA-USD",
)


def _coinbase_get(path: str, params: dict[str, Any] | None = None) -> dict:
    response = requests.get(
        f"{COINBASE_API_BASE_URL}{path}",
        params=params,
        headers=COINBASE_PUBLIC_HEADERS,
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def list_public_products(limit: int = 250, quote_currency: str = "USD") -> list[dict]:
    payload = _coinbase_get(
        "/market/products",
        params={"limit": int(limit)},
    )
    products = payload.get("products", [])
    normalized = []
    for product in products:
        if str(product.get("product_type", "")).upper() != "SPOT":
            continue
        if str(product.get("quote_currency_id", "")).upper() != str(quote_currency).upper():
            continue
        if bool(product.get("trading_disabled", False)):
            continue
        normalized.append(product)

    normalized.sort(key=lambda item: str(item.get("product_id", "")))
    return normalized


def fetch_public_product_snapshot(product_id: str) -> dict:
    return _coinbase_get(f"/market/products/{product_id}")


def fetch_public_market_trades(product_id: str) -> dict:
    return _coinbase_get(f"/market/products/{product_id}/ticker")


def fetch_public_product_book(product_id: str, limit: int = 15) -> dict:
    return _coinbase_get(
        "/market/product_book",
        params={
            "product_id": str(product_id).strip().upper(),
            "limit": int(limit),
        },
    )


def fetch_public_candles(product_id: str, interval: str, limit: int = 300) -> pd.DataFrame:
    normalized_interval = str(interval).strip()
    if normalized_interval not in COINBASE_INTERVAL_TO_GRANULARITY:
        supported = ", ".join(COINBASE_INTERVAL_TO_GRANULARITY)
        raise ValueError(
            f"Coinbase live mode does not support interval '{normalized_interval}'. "
            f"Choose one of: {supported}."
        )

    payload = _coinbase_get(
        f"/market/products/{str(product_id).strip().upper()}/candles",
        params={
            "granularity": COINBASE_INTERVAL_TO_GRANULARITY[normalized_interval],
            "limit": max(1, min(int(limit), 350)),
        },
    )
    candles = payload.get("candles", [])
    if not candles:
        raise ValueError(f"Coinbase returned no candles for {product_id} at interval {normalized_interval}.")

    frame = pd.DataFrame(candles)
    frame["start"] = pd.to_datetime(pd.to_numeric(frame["start"], errors="coerce"), unit="s", utc=True)
    frame = frame.dropna(subset=["start"]).sort_values("start").drop_duplicates(subset=["start"], keep="last")

    numeric_columns = ["open", "high", "low", "close", "volume"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    prefix = f"{normalized_interval}_{str(product_id).strip().upper()}"
    frame = frame.rename(
        columns={
            "open": f"{prefix}_open",
            "high": f"{prefix}_high",
            "low": f"{prefix}_low",
            "close": f"{prefix}_close",
            "volume": f"{prefix}_volume",
        }
    )
    frame = frame.set_index("start")
    frame.index.name = None
    return frame[[f"{prefix}_open", f"{prefix}_high", f"{prefix}_low", f"{prefix}_close", f"{prefix}_volume"]]


def _extract_single_strategy_market(backtester, strategy_payload) -> tuple[str, str]:
    strategy = backtester.parse_strategy_payload(strategy_payload)
    results_df = backtester.strategy_to_results_df(strategy)
    combinations = backtester.extract_interval_asset_combinations(results_df, strategy)
    if not combinations:
        raise ValueError("The strategy does not reference any interval/asset columns.")
    if len(combinations) != 1:
        raise ValueError(
            "Coinbase live mode currently supports strategies with exactly one interval/asset combination."
        )

    source_interval, source_asset = combinations[0].split("_", 1)
    return source_interval, source_asset


def _recursive_replace_market_refs(value, source_prefix: str, target_prefix: str):
    if isinstance(value, dict):
        return {key: _recursive_replace_market_refs(item, source_prefix, target_prefix) for key, item in value.items()}
    if isinstance(value, list):
        return [_recursive_replace_market_refs(item, source_prefix, target_prefix) for item in value]
    if isinstance(value, str):
        return value.replace(source_prefix, target_prefix)
    return value


def remap_strategy_market(backtester, strategy_payload, target_interval: str, target_product_id: str) -> dict:
    strategy = backtester.parse_strategy_payload(copy.deepcopy(strategy_payload))
    source_interval, source_asset = _extract_single_strategy_market(backtester, strategy)

    normalized_interval = str(target_interval).strip()
    normalized_product_id = str(target_product_id).strip().upper()
    remapped = _recursive_replace_market_refs(
        strategy,
        f"{source_interval}_{source_asset}_",
        f"{normalized_interval}_{normalized_product_id}_",
    )

    if isinstance(remapped, dict):
        base_strategy_id = str(remapped.get("strategy_id", "live_strategy")).strip() or "live_strategy"
        remapped["strategy_id"] = f"{base_strategy_id}_{normalized_product_id}_{normalized_interval}"

    return remapped


def _resolve_required_candle_limit(indicators_for_calculation: list[dict], requested_limit: int) -> int:
    max_lookback = 0
    for indicator in indicators_for_calculation:
        lookback = indicator.get("lookback")
        if isinstance(lookback, int) and lookback > max_lookback:
            max_lookback = int(lookback)

    warmup_buffer = 50
    minimum_limit = max(120, max_lookback + warmup_buffer)
    return max(minimum_limit, min(int(requested_limit), 350))


def build_live_strategy_inputs(
    backtester,
    strategy_payload,
    product_id: str,
    interval: str,
    candle_limit: int = 300,
):
    strategy = remap_strategy_market(backtester, strategy_payload, interval, product_id)
    results_df = backtester.strategy_to_results_df(strategy)
    expressions = backtester.collect_strategy_expression_strings(results_df, strategy)
    extracted_contents = backtester.extract_innermost_parentheses_from_strings(expressions)
    indicators_for_calculation = backtester.extract_indicators(extracted_contents)
    effective_limit = _resolve_required_candle_limit(indicators_for_calculation, candle_limit)

    all_data_df = fetch_public_candles(product_id, interval, limit=effective_limit)
    all_data_df = apply_strategy_to_market_data(
        backtester,
        strategy,
        results_df,
        indicators_for_calculation,
        all_data_df,
    )
    return strategy, results_df, all_data_df


def prepare_live_strategy_runtime(
    backtester,
    strategy_payload,
    product_id: str,
    interval: str,
    candle_limit: int = 300,
) -> dict:
    strategy = remap_strategy_market(backtester, strategy_payload, interval, product_id)
    results_df = backtester.strategy_to_results_df(strategy)
    expressions = backtester.collect_strategy_expression_strings(results_df, strategy)
    extracted_contents = backtester.extract_innermost_parentheses_from_strings(expressions)
    indicators_for_calculation = backtester.extract_indicators(extracted_contents)
    effective_limit = _resolve_required_candle_limit(indicators_for_calculation, candle_limit)
    market_df = fetch_public_candles(product_id, interval, limit=effective_limit)

    return {
        "strategy": strategy,
        "results_df": results_df,
        "indicators_for_calculation": indicators_for_calculation,
        "market_df": market_df,
        "effective_limit": effective_limit,
    }


def apply_strategy_to_market_data(
    backtester,
    strategy: dict,
    results_df: pd.DataFrame,
    indicators_for_calculation: list[dict],
    market_df: pd.DataFrame,
):
    all_data_df = market_df.copy()
    all_data_df = backtester.calc_kalman_price(all_data_df)
    all_data_df = backtester.calculate_indicators(all_data_df, indicators_for_calculation)
    all_data_df = backtester.calculate_indicators_without_lookback(
        all_data_df,
        backtester.indicators_without_lookback,
    )
    all_data_df = price_action_features.compile_features(
        all_data_df,
        strategy.get("features", {}),
    )
    all_data_df = backtester.append_numeric_fields_to_all_data(all_data_df, results_df)
    all_data_df = backtester.append_comparison_booleans(all_data_df, results_df)
    all_data_df = backtester.append_class_booleans(all_data_df, results_df)
    all_data_df = backtester.eval_actions(all_data_df, strategy)
    return all_data_df


def format_iso_timestamp(value: str | None) -> str:
    if not value:
        return "n/a"
    try:
        timestamp = pd.to_datetime(value, utc=True)
    except Exception:
        return str(value)
    return timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
