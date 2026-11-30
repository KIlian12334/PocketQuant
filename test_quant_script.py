import pytest
import numpy as np
import pandas as pd

from price_action_features import compile_features
from quant_script import (
    QuantScriptError,
    compile_litescript,
    compile_quant_script,
    normalize_litescript_source,
)


def test_three_line_compact_strategy_uses_default_market_and_risk_sugar():
    source = """use BTCUSD, 1h
long when rsi crosses_above 50
risk: stop = 4%, once_per_setup"""

    assert len(source.splitlines()) == 3
    normalized = normalize_litescript_source(source)
    assert "entry = cross_above(rsi(), 50)" in normalized

    strategy = compile_litescript(source, validate=True)

    assert strategy["direction"] == "long"
    assert strategy["execution_price_col"] == "1h_BTC-USD_close"
    assert strategy["risk_management"] == {"stop_loss_pct": 4.0}
    assert strategy["max_trades_per_setup"] == 1
    assert strategy["comparisons"] == [
        {
            "id": 1,
            "class": "1",
            "field_a": "(1h_BTC-USD_rsi-14)",
            "operator": ">",
            "field_b": 50,
            "cross": True,
        }
    ]
    assert strategy["entry_if"] == ["(1)_true"]


def test_compact_strategy_exposes_position_risk_and_notional_caps():
    strategy = compile_litescript(
        """use BTCUSD, 1h
long when rsi(14) crosses_above 50
risk: stop = 4%, risk_per_trade = 0.5%, max_position_size = 10%, max_daily_loss = 2%, max_weekly_loss = 5%, max_monthly_loss = 10%, once_per_setup""",
        validate=False,
    )
    assert strategy["risk_management"] == {
        "stop_loss_pct": 4.0,
        "risk_per_trade_pct": 0.5,
        "max_position_size_pct": 10.0,
        "max_daily_loss_pct": 2.0,
        "max_weekly_loss_pct": 5.0,
        "max_monthly_loss_pct": 10.0,
    }
    assert strategy["max_trades_per_setup"] == 1


def test_compact_default_market_can_be_named_and_overridden_per_feature():
    strategy = compile_litescript(
        """use ETHUSD, 1h as eth
long when rsi(14, BTCUSD, 1min) crosses_above 50
risk: stop = 4%, once_per_setup""",
        validate=True,
    )

    assert strategy["comparisons"][0]["field_a"] == "(1m_BTC-USD_rsi-14)"
    assert strategy["execution_price_col"] == "1m_BTC-USD_close"


def test_compact_direct_advanced_feature_is_materialized_once_without_alias():
    strategy = compile_litescript(
        """use BTCUSD, 1h
long when zscore(source=close(), lookback=20) > 2
risk: stop = 4%, once_per_setup""",
        validate=True,
    )

    assert strategy["features"] == {
        "1h_BTC-USD_inline_zscore_1": (
            "zscore(source=(1h_BTC-USD_close); lookback=20)"
        )
    }
    assert strategy["comparisons"][0]["field_a"] == (
        "(1h_BTC-USD_inline_zscore_1)"
    )


def test_compact_actions_support_direct_indicators_and_readable_cross_words():
    strategy = compile_litescript(
        """use BTCUSD, 1h
long when ema(9) crosses_above ema(21)
exit when ema(9) crosses below ema(21)
risk: stop = 4%, once_per_setup""",
        validate=True,
    )

    assert strategy["entry_if"] == ["(1)_true"]
    assert strategy["exit_if"] == ["(2)_true"]
    assert strategy["comparisons"][0]["field_a"] == "(1h_BTC-USD_ema-9)"
    assert strategy["comparisons"][1]["field_b"] == "(1h_BTC-USD_ema-21)"


def test_compact_advanced_features_inherit_market_rows_and_keep_semantic_inputs():
    strategy = compile_litescript(
        """use BTCUSD, 1h
long when atr(14) > rolling_mean(20)
risk: stop = 4%, once_per_setup""",
        validate=True,
    )

    assert list(strategy["features"]) == [
        "1h_BTC-USD_inline_atr_1",
        "1h_BTC-USD_inline_rolling_mean_2",
    ]
    assert strategy["features"]["1h_BTC-USD_inline_atr_1"] == (
        "atr(high=(1h_BTC-USD_high); low=(1h_BTC-USD_low); "
        "close=(1h_BTC-USD_close); lookback=14)"
    )
    assert strategy["features"]["1h_BTC-USD_inline_rolling_mean_2"] == (
        "rolling_mean(source=(1h_BTC-USD_close); lookback=20)"
    )


def test_single_named_market_supplies_missing_trend_channel_source_and_executes():
    strategy = compile_litescript(
        """eth = asset(ETHUSD, 1h)
lower = fit_trend_channel(lookback=20, width_method=std, width_value=2, output=lower)
entry = close(eth) < lower
execution = close(eth)
stop_loss = 4%""",
        validate=True,
    )

    assert strategy["features"] == {
        "1h_ETH-USD_lower": (
            "fit_trend_channel(source=(1h_ETH-USD_close); lookback=20; "
            "width_method=std; width_value=2; output=lower)"
        )
    }

    index = pd.date_range("2026-01-01", periods=80, freq="h")
    close = np.linspace(2_000.0, 2_200.0, len(index)) + np.sin(np.arange(len(index))) * 8
    frame = pd.DataFrame(
        {
            "1h_ETH-USD_open": close - 1,
            "1h_ETH-USD_high": close + 3,
            "1h_ETH-USD_low": close - 3,
            "1h_ETH-USD_close": close,
            "1h_ETH-USD_volume": 100.0,
        },
        index=index,
    )
    compiled = compile_features(frame, strategy["features"])

    assert "1h_ETH-USD_lower" in compiled
    assert compiled["1h_ETH-USD_lower"].notna().any()


def test_bare_ohlcv_feature_arguments_resolve_without_changing_enum_values():
    source = """use ETHUSD, 1h
pivl = pivot_price(low, direction=low, left_bars=3, right_bars=3, min_prominence=0)
uplows = trend_points(pivl, direction=up, min_points=5, min_trend_duration=10, max_trend_duration=500, min_total_movement=0)
uline = fit_trendline(uplows, method=linear_regression, min_points=5, max_points=100, max_age=500, output=price)
broke = event_pulse(close, mode=cross_below, reference=uline)
retest = event_pulse(close, mode=cross_above, reference=uline)
lowest = event_window_extreme(low, broke, retest, operation=min, maximum_duration=500)
long when cross_below(close, lowest)
risk: stop = 4%, once_per_setup"""

    strategy = compile_litescript(source, validate=True)

    assert strategy["features"]["1h_ETH-USD_pivl"].startswith(
        "pivot_price(source=(1h_ETH-USD_low); direction=low"
    )
    assert strategy["features"]["1h_ETH-USD_broke"].startswith(
        "event_pulse(source=(1h_ETH-USD_close); mode=cross_below"
    )
    assert strategy["features"]["1h_ETH-USD_lowest"].startswith(
        "event_window_extreme(source=(1h_ETH-USD_low); "
    )

    index = pd.date_range("2026-01-01", periods=180, freq="h")
    base = np.linspace(2_000.0, 2_300.0, len(index))
    close = base + np.sin(np.arange(len(index)) * np.pi / 6) * 25
    frame = pd.DataFrame(
        {
            "1h_ETH-USD_open": close - 1,
            "1h_ETH-USD_high": close + 4,
            "1h_ETH-USD_low": close - 4,
            "1h_ETH-USD_close": close,
            "1h_ETH-USD_volume": 100.0,
        },
        index=index,
    )

    compiled = compile_features(frame, strategy["features"])
    assert "1h_ETH-USD_lowest" in compiled


def test_compact_indicator_script_translates_to_existing_dsl_and_defaults():
    strategy = compile_quant_script(
        """
        rsi_value = rsi(btcusd, 15min)
        oversold = rsi_value < 30
        entry = oversold
        config(name="btc_rsi", sl=0.4%, max_trades_per_setup=1)
        """,
        validate=True,
    )

    assert strategy["strategy_id"] == "btc_rsi"
    assert strategy["direction"] == "long"
    assert strategy["execution_price_col"] == "15m_BTC-USD_close"
    assert strategy["comparisons"] == [
        {
            "id": 1,
            "class": "1",
            "field_a": "(15m_BTC-USD_rsi-14)",
            "operator": "<",
            "field_b": 30,
            "cross": False,
        }
    ]
    assert strategy["entry_if"] == ["(1)_true"]
    assert strategy["risk_management"] == {"stop_loss_pct": 0.4}
    assert strategy["max_trades_per_setup"] == 1


def test_event_count_start_plus_end_shorthand_uses_distinct_causal_boundaries():
    source = """use ETHUSD, 1h
pivl = pivot_price(low, direction=low, left_bars=5, right_bars=3, min_prominence=0)
uplows = trend_points(pivl, direction=up, min_points=4, min_trend_duration=1, max_trend_duration=200, min_total_movement=0)
uline = fit_trendline(uplows, method=robust_regression, min_points=4, max_points=100, max_age=200, output=price)
broke = event_pulse(close, mode=cross_below, reference=uline)
retest = event_pulse(close, mode=cross_above, reference=uline)
window_done = event_count(event=retest, boundary_event=broke+retest, event_mode=finite, start_mode=rising_edge, end_mode=rising_edge, maximum_duration=15, include_start=false, include_end=true, output=completed)
lowest = event_window_extreme(low, start_event=broke, end_event=window_done, operation=min, maximum_duration=15)
short when cross_below(close, lowest)
risk: stop = 4%, once_per_setup
max_trades_per_setup = 1"""

    strategy = compile_litescript(source, validate=True)

    window = strategy["features"]["1h_ETH-USD_window_done"]
    assert "boundary_event=" not in window
    assert "start_event=(1h_ETH-USD_broke)" in window
    assert "end_event=(1h_ETH-USD_retest)" in window
    assert "start_mode=rising_edge" in window
    assert "end_mode=rising_edge" in window

    index = pd.date_range("2026-01-01", periods=180, freq="h")
    base = np.linspace(2_000.0, 2_300.0, len(index))
    close = base + np.sin(np.arange(len(index)) * np.pi / 6) * 25
    frame = pd.DataFrame(
        {
            "1h_ETH-USD_open": close - 1,
            "1h_ETH-USD_high": close + 4,
            "1h_ETH-USD_low": close - 4,
            "1h_ETH-USD_close": close,
            "1h_ETH-USD_volume": 100.0,
        },
        index=index,
    )

    compiled = compile_features(frame, strategy["features"])
    assert "1h_ETH-USD_window_done" in compiled
    assert "1h_ETH-USD_lowest" in compiled


def test_multi_asset_arithmetic_is_materialized_before_nested_features():
    source = """use BTCUSD, 1h as btc
eth = asset(ETHUSD, 1h)
ratio = close(eth) / close(btc)
z = zscore(ratio, 50)
entry = z < -2
exit = cross_above(z, 0) | (bars_since_cross(z, 0, direction=above, max_age=10000) >= 72)
direction = long
execution = close(eth)
stop_loss = 5%
max_trades_per_setup = 1"""

    strategy = compile_litescript(source, validate=True)

    assert list(strategy["features"]) == [
        "1h_ETH-USD_inline_formula_1",
        "1h_ETH-USD_z",
        "1h_ETH-USD_inline_bars_since_cross_2",
    ]
    assert strategy["features"]["1h_ETH-USD_inline_formula_1"] == (
        'formula(expression="[(1h_ETH-USD_close) / (1h_BTC-USD_close)]")'
    )
    assert strategy["features"]["1h_ETH-USD_z"] == (
        "zscore(source=(1h_ETH-USD_inline_formula_1); lookback=50)"
    )

    index = pd.date_range("2026-01-01", periods=200, freq="h")
    btc = np.linspace(40_000.0, 50_000.0, len(index))
    eth = np.linspace(2_000.0, 4_000.0, len(index)) + np.sin(np.arange(len(index)) / 5) * 100
    frame = pd.DataFrame(
        {
            "1h_BTC-USD_close": btc,
            "1h_ETH-USD_close": eth,
        },
        index=index,
    )

    compiled = compile_features(frame, strategy["features"])
    ratio = compiled["1h_ETH-USD_inline_formula_1"]
    assert np.allclose(ratio.to_numpy(), eth / btc)
    assert compiled["1h_ETH-USD_z"].notna().sum() == 151


def test_event_pulse_is_a_first_class_condition_but_price_is_not():
    strategy = compile_litescript(
        """use BTCUSD, 1h
trend = sma(200) > lag(sma(200), 10)
resistance = rolling_max(high, 20)
breakout = event_pulse(close, mode=cross_above, reference=resistance)
retest = event_pulse(close, mode=cross_below, reference=resistance)
distance_ok = normalized_distance(close, resistance, atr(14)) <= 5
long when trend & retest & distance_ok
risk: stop = 3%, once_per_setup""",
        validate=True,
    )

    assert strategy["features"]["1h_BTC-USD_retest"].startswith("event_pulse(")
    assert any(
        comparison["field_a"] == "(1h_BTC-USD_retest)"
        and comparison["operator"] == ">"
        and comparison["field_b"] == 0
        for comparison in strategy["comparisons"]
    )

    with pytest.raises(QuantScriptError, match="Expected a comparison"):
        compile_litescript(
            """use BTCUSD, 1h
entry = close
risk: stop = 3%"""
        )


def test_named_advanced_features_preserve_dependency_order_and_real_functions():
    strategy = compile_quant_script(
        """
        btc = asset(BTCUSD, 1h)
        atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
        pivots = pivot_price(source=low(btc), direction=low, left_bars=5,
                             right_bars=3, normalizer=atr14)
        higher_lows = trend_points(points=pivots, direction=up, min_points=5,
                                   min_trend_duration=30, normalizer=atr14)
        support = fit_trendline(points=higher_lows, method=robust_regression,
                                min_points=5, max_points=5, output=price)
        retest = close(btc) >= support
        support_exists = support > 0
        entry = edge(retest & support_exists)
        exit = cross_below(close(btc), support)
        execution = close(btc)
        """,
        validate=True,
    )

    assert list(strategy["features"]) == [
        "1h_BTC-USD_atr14",
        "1h_BTC-USD_pivots",
        "1h_BTC-USD_higher_lows",
        "1h_BTC-USD_support",
    ]
    assert strategy["features"]["1h_BTC-USD_support"].startswith(
        "fit_trendline(points=(1h_BTC-USD_higher_lows)"
    )
    assert strategy["entry_if"] == [["(1)_true_cross", "(2)_true_cross"]]
    assert strategy["exit_if"] == ["(3)_true"]


def test_boolean_logic_compiles_to_or_of_and_groups_without_losing_negation():
    strategy = compile_quant_script(
        """
        btc = asset(BTCUSD, 1h)
        r = rsi(btc)
        trend = close(btc) > sma(btc, 100)
        recovery = cross_above(r, 30)
        overheated = r > 75
        entry = (trend & recovery) | ~overheated
        """
    )

    assert strategy["entry_if"] == [
        ["(1)_true", "(2)_true"],
        "(3)_false",
    ]


def test_action_windows_switch_and_comparison_tolerance_translate_exactly():
    strategy = compile_quant_script(
        """
        btc = asset(BTCUSD, 1h)
        r = rsi(btc)
        was_low = tolerate(r < 30, bars=2)
        recovered = r > 35
        entry = switch(recent(was_low, bars=5, minimum=1) & recovered)
        """
    )

    assert strategy["comparisons"][0]["lookback_tolerance"] == 2
    assert strategy["entry_if"] == [[
        "(1)_true_0-5-ago_min-1_switch",
        "(2)_true_switch",
    ]]


def test_runtime_conditions_remain_active_conditions_not_dataframe_comparisons():
    strategy = compile_quant_script(
        """
        btc = asset(BTCUSD, 1h)
        price = close(btc)
        entry = cross_above(rsi(btc), 30)
        active_buy = all_of(rt.setup_active == true,
                            rt.bars_since_setup_entry <= 100,
                            price <= rt.avg_entry_price - 100)
        active_exit = rt.open_pnl < -500
        """,
        validate=True,
    )

    assert strategy["active_conditions"]["buy_if_all"] == [
        "rt_setup_active == true",
        "rt_bars_since_setup_entry <= 100",
        "(1h_BTC-USD_close) <= [rt_avg_entry_price - 100]",
    ]
    assert strategy["active_conditions"]["exit_if_all"] == ["rt_open_pnl < -500"]


def test_portfolio_books_ladder_state_and_dependent_order_translate_and_validate():
    strategy = compile_quant_script(
        """
        gold = asset(gold, 1h)
        btc = asset(btcusd, 1h)
        gold_book = book(gold)
        btc_book = book(btc)
        zone_low = rolling_min(source=low(gold), lookback=20)
        zone_high = rolling_mean(source=low(gold), lookback=20)
        touch = close(gold) <= zone_high
        entry = touch
        ladder_complete = order_group_complete(group=gold_ladder)
        gold_ladder = ladder(book=gold_book, activate=edge(touch), upper=zone_high,
                             lower=zone_low, orders=10, side=buy,
                             size=activation_equity(2%))
        hedge = order(state=ladder_complete == 1, book=btc_book,
                      action=target_position, side=long, size=equity(10%),
                      trigger=on_true_edge)
        execution = close(gold)
        """,
        validate=True,
    )

    portfolio = strategy["portfolio"]
    assert portfolio["markets"]["gold"]["price_col"] == "1h_GC=F_close"
    assert portfolio["markets"]["btc"]["price_col"] == "1h_BTC-USD_close"
    assert portfolio["order_groups"]["gold_ladder"]["template"]["orders"] == 10
    assert portfolio["order_groups"]["gold_ladder"]["template"]["size_each"] == {
        "type": "activation_equity_pct",
        "value": 2.0,
    }
    hedge = portfolio["order_rules"][0]
    assert hedge["state_if_all"] == ["(ladder_complete) == 1"]
    assert hedge["submit"]["size"] == {
        "type": "portfolio_equity_pct",
        "value": 10.0,
    }


def test_legacy_merge_is_exact_lossless_compatibility_path():
    strategy = compile_quant_script(
        """
        legacy({
          "strategy_id": "exact_old_dsl",
          "direction": "short",
          "execution_price_col": "1h_BTC-USD_close",
          "comparisons": [{"id": 9, "class": "5",
                           "field_a": "(1h_BTC-USD_close)", "operator": "<",
                           "field_b": 1, "cross": false}],
          "entry_if": ["(5)_true"], "pause_if": [], "exit_if": [],
          "future_engine_field": {"kept": true}
        })
        """
    )

    assert strategy["comparisons"][0]["id"] == 9
    assert strategy["entry_if"] == ["(5)_true"]
    assert strategy["future_engine_field"] == {"kept": True}


def test_named_order_group_can_be_referenced_after_its_declaration():
    strategy = compile_quant_script(
        """
        btc = asset(BTCUSD, 1h)
        btc_book = book(btc)
        floor = rolling_min(source=low(btc), lookback=20)
        ceiling = rolling_max(source=high(btc), lookback=20)
        touch = close(btc) <= ceiling
        entry = touch
        entries = ladder(book=btc_book, activate=edge(touch), upper=ceiling,
                         lower=floor, orders=3, side=buy,
                         size=activation_equity(2%))
        entries_complete = order_group_complete(group=entries)
        close_rule = order(state=entries_complete == 1, book=btc_book,
                           action=close, trigger=on_true_edge)
        """,
        validate=True,
    )

    assert "entries" in strategy["portfolio"]["order_groups"]
    assert strategy["portfolio"]["state_features"]["entries_complete"] == (
        "order_group_complete(group=entries)"
    )


def test_parser_rejects_python_execution_and_missing_entry():
    with pytest.raises(QuantScriptError, match="Only named declarations"):
        compile_quant_script("import os")
    with pytest.raises(QuantScriptError, match="requires at least one entry"):
        compile_quant_script("btc = asset(BTCUSD, 1h)")
