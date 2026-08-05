import pytest

from quant_script import QuantScriptError, compile_quant_script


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
