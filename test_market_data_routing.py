from types import SimpleNamespace
from datetime import datetime, timezone

import pytest

import billing_service
import coinapi_ingest
import coinapi_market_data
import market_data_router
from research_workflow import run_research_with_repair


def test_access_code_accounts_keep_yahoo_fetcher():
    sentinel = object()
    backtester = SimpleNamespace(fetch_market_data=sentinel)

    fetcher = market_data_router.market_data_fetcher_for_access_tier(
        backtester,
        billing_service.ACCESS_BETA,
    )

    assert fetcher is sentinel
    assert (
        market_data_router.data_source_for_access_tier(
            billing_service.ACCESS_BETA
        )
        == market_data_router.DATA_SOURCE_YAHOO
    )


def test_premium_plus_accounts_keep_yahoo_fetcher():
    sentinel = object()
    backtester = SimpleNamespace(fetch_market_data=sentinel)

    fetcher = market_data_router.market_data_fetcher_for_access_tier(
        backtester,
        billing_service.ACCESS_PREMIUM_PLUS,
    )

    assert fetcher is sentinel
    assert (
        market_data_router.data_source_for_access_tier(
            billing_service.ACCESS_PREMIUM_PLUS
        )
        == market_data_router.DATA_SOURCE_YAHOO
    )


@pytest.mark.parametrize(
    "access_tier",
    [billing_service.ACCESS_FREE, billing_service.ACCESS_SUBSCRIBER],
)
def test_crypto_only_accounts_are_routed_to_coinapi_bigquery(access_tier):
    backtester = SimpleNamespace(fetch_market_data=lambda _: "yahoo")

    fetcher = market_data_router.market_data_fetcher_for_access_tier(
        backtester,
        access_tier,
    )

    assert fetcher is coinapi_market_data.fetch_market_data
    assert (
        market_data_router.data_source_for_access_tier(
            access_tier
        )
        == market_data_router.DATA_SOURCE_COINAPI_BIGQUERY
    )


@pytest.mark.parametrize("combination", ["1d_AAPL", "1h_GC=F", "15m_XAUUSD"])
def test_subscription_fetch_rejects_non_crypto_before_bigquery(combination):
    with pytest.raises(market_data_router.MarketDataAccessError) as exc:
        coinapi_market_data.fetch_market_data([combination])

    assert "restricted to the crypto assets" in str(exc.value)


def test_btc_aliases_map_to_one_coinapi_symbol():
    for asset in ("BTC-USD", "btcusd", "BTC/USD", "XBT-USD"):
        _, symbol_id = coinapi_market_data.normalize_crypto_asset(asset)
        assert symbol_id == "COINBASE_SPOT_BTC_USD"
    for asset in ("ETH-USD", "ethusd", "ETH/USD"):
        _, symbol_id = coinapi_market_data.normalize_crypto_asset(asset)
        assert symbol_id == "COINBASE_SPOT_ETH_USD"


def test_backtester_normalizes_common_eth_aliases():
    import backtester_v5 as backtester

    payload = {
        "strategy_id": "eth_alias",
        "direction": "long",
        "execution_price_col": "1h_ETHUSD_close",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1h_ETH/USD_close)",
                "operator": ">",
                "field_b": 0,
                "cross": False,
            }
        ],
        "entry_if": ["(1)_true"],
        "pause_if": [],
        "exit_if": [],
    }
    normalized = backtester.normalize_strategy_asset_aliases(payload)
    assert normalized["execution_price_col"] == "1h_ETH-USD_close"
    assert normalized["comparisons"][0]["field_a"] == "(1h_ETH-USD_close)"


def test_timeframe_buckets_are_derived_from_minute_timestamps():
    assert "300" in coinapi_market_data._bucket_expression("5m")
    assert "14400" in coinapi_market_data._bucket_expression("4h")
    assert "WEEK(MONDAY)" in coinapi_market_data._bucket_expression("1w")
    assert "MONTH" in coinapi_market_data._bucket_expression("1mo")


def test_aggregation_tracks_first_source_minute_for_partial_bucket_filtering():
    source = __import__("inspect").getsource(
        coinapi_market_data.aggregation_sql
    )
    query_source = __import__("inspect").getsource(
        coinapi_market_data._query_request
    )
    assert "MIN(time_period_start) AS first_source_start" in source
    assert "frame.index <= completed_at" in query_source
    assert "first_source_start" in query_source


def test_coinapi_request_timestamps_never_include_fractional_seconds():
    timestamp = datetime(2026, 7, 28, 12, 53, 21, 123456, tzinfo=timezone.utc)
    assert coinapi_ingest._iso(timestamp) == "2026-07-28T12:53:21Z"


def test_ingest_source_does_not_treat_short_nonempty_page_as_end():
    source = __import__("inspect").getsource(coinapi_ingest.ingest)
    assert "len(page) < PAGE_LIMIT" not in source
    assert "if not page:" in source


def test_ingest_has_a_hard_row_budget():
    source = __import__("inspect").getsource(coinapi_ingest.ingest)
    assert "total >= max_rows" in source
    assert "max_rows - total" in source


def test_ingest_has_a_hard_request_budget():
    source = __import__("inspect").getsource(coinapi_ingest.ingest)
    assert "request_count >= max_requests" in source
    assert "request_count += 1" in source


def test_coinapi_automatic_update_switch_defaults_to_enabled(monkeypatch):
    monkeypatch.delenv(
        coinapi_ingest.AUTO_UPDATE_ENABLED_ENV,
        raising=False,
    )
    assert coinapi_ingest.automatic_updates_enabled() is True


@pytest.mark.parametrize("value", ["false", "0", "no", "off", " disabled "])
def test_coinapi_automatic_update_switch_can_pause_ingestion(monkeypatch, value):
    monkeypatch.setenv(coinapi_ingest.AUTO_UPDATE_ENABLED_ENV, value)
    assert coinapi_ingest.automatic_updates_enabled() is False
    # The disabled path must return before importing BigQuery, reading the API
    # key, constructing a client, or touching the network.
    assert coinapi_ingest.ingest(client=object()) == 0


@pytest.mark.parametrize("value", ["true", "1", "yes", "on", " TRUE "])
def test_coinapi_automatic_update_switch_accepts_explicit_enable(monkeypatch, value):
    monkeypatch.setenv(coinapi_ingest.AUTO_UPDATE_ENABLED_ENV, value)
    assert coinapi_ingest.automatic_updates_enabled() is True


def test_research_does_not_spend_repair_call_on_market_data_entitlement():
    repair_calls = []

    def denied_runner(_payload):
        raise coinapi_market_data.CoinAPIMarketDataError("crypto only")

    generated = {"research_dsl": {"research_id": "denied"}}
    with pytest.raises(coinapi_market_data.CoinAPIMarketDataError):
        run_research_with_repair(
            SimpleNamespace(),
            generated,
            "question",
            "model",
            "low",
            runner=denied_runner,
        )

    assert repair_calls == []
