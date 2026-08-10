import unittest
from unittest.mock import patch

import pandas as pd

import backtester_v5 as bt


class BacktesterCausalityTests(unittest.TestCase):
    def setUp(self):
        self.strategy = {
            "strategy_id": "causality_test",
            "direction": "long",
            "execution_price_col": "1d_GC=F_close",
            "risk_management": {"stop_loss_pct": 10, "take_profit_pct": 100},
        }

    def test_market_datetime_normalization_makes_mixed_indexes_join_safe(self):
        aware = pd.date_range("2025-01-01", periods=2, freq="h", tz="Europe/Berlin")
        naive = pd.date_range("2025-01-01", periods=2, freq="h")

        normalized_aware = bt._normalize_market_datetime_index(aware)
        normalized_naive = bt._normalize_market_datetime_index(naive)

        self.assertIsNone(normalized_aware.tz)
        self.assertIsNone(normalized_naive.tz)
        left = pd.DataFrame({"left": [1, 2]}, index=normalized_aware)
        right = pd.DataFrame({"right": [3, 4]}, index=normalized_naive)
        joined = left.join(right, how="outer")
        self.assertFalse(joined.empty)

    def test_signals_fill_on_following_bar_open(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [90.0, 110.0, 120.0, 130.0],
                "1d_GC=F_close": [100.0, 111.0, 121.0, 131.0],
                "entry_allowed": [False, True, False, False],
                "pause_allowed": False,
                "exit_allowed": [False, False, True, False],
            },
            index=index,
        )

        trades, _ = bt.run_backtest(frame, strategy_payload=self.strategy)
        trade = trades.iloc[0]
        self.assertEqual((int(trade.entry_i), float(trade.entry_price)), (2, 120.0))
        self.assertEqual((int(trade.exit_i), float(trade.exit_price)), (3, 130.0))

    def test_external_signal_waits_for_genuinely_future_execution_open(self):
        index = pd.DatetimeIndex(
            ["2025-01-02 00:00", "2025-01-02 12:00", "2025-01-03 00:00", "2025-01-04 00:00"]
        )
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 100.0, 110.0, 120.0],
                "1d_GC=F_close": [105.0, 105.0, 115.0, 125.0],
                "1d_GC=F__bar_available": [True, False, True, True],
                "entry_allowed": [False, True, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
            },
            index=index,
        )

        trades, _ = bt.run_backtest(frame, strategy_payload=self.strategy)
        trade = trades.iloc[0]
        self.assertEqual((int(trade.entry_i), float(trade.entry_price)), (3, 120.0))

    def test_active_conditions_use_prior_available_information(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [90.0, 100.0, 120.0, 140.0],
                "1d_GC=F_close": [95.0, 110.0, 130.0, 150.0],
                "entry_allowed": [True, False, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "active_conditions": {
                "buy_if_all": [],
                "buy_if_any": [],
                "exit_if_all": ["(1d_GC=F_close) >= 105"],
                "exit_if_any": [],
            },
        }

        trades, _ = bt.run_backtest(frame, strategy_payload=strategy)
        trade = trades.iloc[0]
        self.assertEqual((int(trade.entry_i), float(trade.entry_price)), (1, 100.0))
        self.assertEqual((int(trade.exit_i), float(trade.exit_price)), (2, 120.0))

    def test_evaluation_pause_blocks_entry_only_on_masked_execution_row(self):
        index = pd.date_range("2025-01-01", periods=5, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 101.0, 102.0, 103.0, 104.0],
                "1d_GC=F_close": [100.0, 101.0, 102.0, 103.0, 104.0],
                # These signals are scheduled to execution rows 1 and 3.
                "entry_allowed": [True, False, True, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
                # Row 1 is blocked directly; row 3 remains eligible.
                "__evaluation_pause": [False, True, False, False, False],
            },
            index=index,
        )

        trades, _ = bt.run_backtest(frame, strategy_payload=self.strategy)

        self.assertEqual(len(trades), 1)
        self.assertEqual(int(trades.iloc[0].entry_i), 3)

    def test_evaluation_pause_blocks_runtime_buy_until_mask_clears(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": 100.0,
                "1d_GC=F_close": 100.0,
                "entry_allowed": [True, False, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
                "__evaluation_pause": [False, False, True, False],
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "risk_management": {"stop_loss_pct": 50},
            "active_conditions": {
                "buy_if_all": ["(1d_GC=F_close) >= 0"],
                "buy_if_any": [],
                "exit_if_all": [],
                "exit_if_any": [],
            },
        }

        trades, _ = bt.run_backtest(frame, strategy_payload=strategy)

        # Initial entry opens on row 1. The runtime buy is blocked on row 2,
        # then opens normally on row 3 after the external mask clears.
        self.assertEqual(trades["entry_i"].astype(int).tolist(), [1, 3])

    def test_evaluation_pause_does_not_block_strategy_exit(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 101.0, 102.0, 103.0],
                "1d_GC=F_close": [100.0, 101.0, 102.0, 103.0],
                "entry_allowed": [True, False, False, False],
                "pause_allowed": False,
                "exit_allowed": [False, True, False, False],
                "__evaluation_pause": [False, False, True, False],
            },
            index=index,
        )

        trades, _ = bt.run_backtest(frame, strategy_payload=self.strategy)
        trade = trades.iloc[0]

        self.assertEqual(int(trade.entry_i), 1)
        self.assertEqual(int(trade.exit_i), 2)
        self.assertEqual(str(trade.exit_reason), "EXIT_SIGNAL")

    def test_evaluation_pause_does_not_block_stop_loss(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 100.0, 80.0, 80.0],
                "1d_GC=F_close": [100.0, 100.0, 80.0, 80.0],
                "entry_allowed": [True, False, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
                "__evaluation_pause": [False, False, True, False],
            },
            index=index,
        )

        trades, _ = bt.run_backtest(frame, strategy_payload=self.strategy)
        trade = trades.iloc[0]

        self.assertEqual(int(trade.entry_i), 1)
        self.assertEqual(int(trade.exit_i), 2)
        self.assertEqual(str(trade.exit_reason), "SL_HIT")

    def test_strategy_can_raise_per_setup_trade_cap_explicitly(self):
        index = pd.date_range("2025-01-01", periods=9, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": 100.0,
                "1d_GC=F_close": 100.0,
                "entry_allowed": [True] * 7 + [False, False],
                "pause_allowed": False,
                "exit_allowed": False,
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "max_trades_per_setup": 5,
            "risk_management": {"stop_loss_pct": 50},
        }
        trades, _ = bt.run_backtest(frame, strategy_payload=strategy)
        self.assertEqual(len(trades), 5)

    def test_trade_counts_are_unlimited_by_default(self):
        index = pd.date_range("2025-01-01", periods=10, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": 100.0,
                "1d_GC=F_close": 100.0,
                "entry_allowed": [True] * 8 + [False, False],
                "pause_allowed": False,
                "exit_allowed": False,
            },
            index=index,
        )
        trades, _ = bt.run_backtest(frame, strategy_payload=self.strategy)
        self.assertEqual(len(trades), 8)

    def test_short_strategy_profits_when_price_falls(self):
        index = pd.date_range("2025-01-01", periods=5, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [110.0, 100.0, 95.0, 90.0, 85.0],
                "1d_GC=F_close": [110.0, 100.0, 95.0, 90.0, 85.0],
                "entry_allowed": [True, False, False, False, False],
                "pause_allowed": False,
                "exit_allowed": [False, False, True, False, False],
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "direction": "short",
            "risk_management": {
                "stop_loss_pct": 50,
                "take_profit_pct": 100,
                "trailing_tp": None,
            },
        }

        trades, _ = bt.run_backtest(frame, strategy_payload=strategy)
        trade = trades.iloc[0]
        self.assertEqual(str(trade.direction), "short")
        self.assertEqual((int(trade.entry_i), float(trade.entry_price)), (1, 100.0))
        self.assertEqual((int(trade.exit_i), float(trade.exit_price)), (3, 90.0))
        self.assertGreater(float(trade.pnl_raw), 0.0)

    def test_short_strategy_loses_when_price_rises(self):
        index = pd.date_range("2025-01-01", periods=5, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [90.0, 100.0, 105.0, 110.0, 115.0],
                "1d_GC=F_close": [90.0, 100.0, 105.0, 110.0, 115.0],
                "entry_allowed": [True, False, False, False, False],
                "pause_allowed": False,
                "exit_allowed": [False, False, True, False, False],
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "direction": "short",
            "risk_management": {
                "stop_loss_pct": 50,
                "take_profit_pct": 100,
                "trailing_tp": None,
            },
        }

        trades, _ = bt.run_backtest(frame, strategy_payload=strategy)
        self.assertLess(float(trades.iloc[0].pnl_raw), 0.0)

    def test_short_uses_sell_entry_and_buy_to_cover_slippage(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 100.0, 95.0, 90.0],
                "1d_GC=F_close": [100.0, 100.0, 95.0, 90.0],
                "entry_allowed": [True, False, False, False],
                "pause_allowed": False,
                "exit_allowed": [False, False, True, False],
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "direction": "short",
            "risk_management": {
                "stop_loss_pct": 50,
                "take_profit_pct": 100,
                "trailing_tp": None,
            },
        }

        with patch.object(bt, "SLIPPAGE_UNITS", 1.0):
            trades, _ = bt.run_backtest(frame, strategy_payload=strategy)

        trade = trades.iloc[0]
        self.assertEqual(float(trade.entry_price), 99.0)
        self.assertEqual(float(trade.exit_price), 91.0)

    def test_short_stop_loss_and_take_profit_are_mirrored(self):
        index = pd.date_range("2025-01-01", periods=4, freq="D")
        common = {
            "1d_GC=F_open": [100.0, 100.0, 100.0, 100.0],
            "entry_allowed": [True, False, False, False],
            "pause_allowed": False,
            "exit_allowed": False,
        }
        strategy = {
            **self.strategy,
            "direction": "short",
            "risk_management": {
                "stop_loss_pct": 10,
                "take_profit_pct": 10,
                "trailing_tp": None,
            },
        }

        stop_frame = pd.DataFrame(
            {**common, "1d_GC=F_close": [100.0, 100.0, 111.0, 111.0]},
            index=index,
        )
        stop_trades, _ = bt.run_backtest(stop_frame, strategy_payload=strategy)
        self.assertEqual(str(stop_trades.iloc[0].exit_reason), "SL_HIT")

        target_frame = pd.DataFrame(
            {**common, "1d_GC=F_close": [100.0, 100.0, 89.0, 89.0]},
            index=index,
        )
        target_trades, _ = bt.run_backtest(target_frame, strategy_payload=strategy)
        self.assertEqual(str(target_trades.iloc[0].exit_reason), "TP_HIT")
        self.assertGreater(float(target_trades.iloc[0].pnl_raw), 0.0)

    def test_short_trailing_stop_tracks_the_lowest_favorable_price(self):
        index = pd.date_range("2025-01-01", periods=5, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": 100.0,
                "1d_GC=F_close": [100.0, 100.0, 94.0, 99.0, 99.0],
                "entry_allowed": [True, False, False, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
            },
            index=index,
        )
        strategy = {
            **self.strategy,
            "direction": "short",
            "risk_management": {
                "stop_loss_pct": 50,
                "trailing_tp": {"activate_at_pct": 5, "lock_in_pct": 2},
            },
        }

        trades, _ = bt.run_backtest(frame, strategy_payload=strategy)
        trade = trades.iloc[0]
        self.assertEqual(str(trade.exit_reason), "TRAIL_STOP_HIT")
        self.assertEqual(int(trade.exit_i), 3)
        self.assertGreater(float(trade.pnl_raw), 0.0)

    def test_default_short_structural_stop_is_above_entry(self):
        index = pd.date_range("2025-01-01", periods=3, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 100.0, 100.0],
                "1d_GC=F_high": [104.0, 105.0, 103.0],
                "1d_GC=F_low": [96.0, 97.0, 98.0],
                "1d_GC=F_close": [100.0, 100.0, 99.0],
                "entry_allowed": [True, False, False],
                "pause_allowed": False,
                "exit_allowed": False,
            },
            index=index,
        )
        strategy = {**self.strategy, "direction": "short", "risk_management": {}}

        _, _, state = bt.run_backtest(
            frame,
            strategy_payload=strategy,
            close_open_trades_at_end=False,
            return_state=True,
        )
        self.assertEqual(state["direction"], "short")
        self.assertGreater(
            float(state["open_trades"][0]["sl_price"]),
            float(state["open_trades"][0]["entry_price"]),
        )

    def test_compiled_short_dsl_flows_into_short_execution(self):
        index = pd.date_range("2025-01-01", periods=6, freq="D")
        frame = pd.DataFrame(
            {
                "1d_GC=F_open": [100.0, 90.0, 80.0, 70.0, 60.0, 50.0],
                "1d_GC=F_close": [100.0, 90.0, 80.0, 70.0, 60.0, 50.0],
            },
            index=index,
        )
        strategy = {
            "strategy_id": "compiled_short",
            "direction": "short",
            "execution_price_col": "1d_GC=F_close",
            "risk_management": {
                "stop_loss_pct": 50,
                "take_profit_pct": 100,
                "trailing_tp": None,
            },
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1d_GC=F_close)",
                    "operator": "<",
                    "field_b": 95,
                    "cross": False,
                },
                {
                    "id": 2,
                    "class": "2",
                    "field_a": "(1d_GC=F_close)",
                    "operator": "<",
                    "field_b": 75,
                    "cross": False,
                },
            ],
            "entry_if": ["(1)_true_cross"],
            "pause_if": [],
            "exit_if": ["(2)_true_cross"],
        }

        results = bt.strategy_to_results_df(strategy)
        compiled = bt.append_numeric_fields_to_all_data(frame, results)
        compiled = bt.append_comparison_booleans(compiled, results)
        compiled = bt.append_class_booleans(compiled, results)
        compiled = bt.eval_actions(compiled, strategy)
        trades, _ = bt.run_backtest(compiled, strategy_payload=strategy)

        trade = trades.iloc[0]
        self.assertEqual((int(trade.entry_i), float(trade.entry_price)), (2, 80.0))
        self.assertEqual((int(trade.exit_i), float(trade.exit_price)), (4, 60.0))
        self.assertGreater(float(trade.pnl_raw), 0.0)

    def test_four_hour_candles_are_built_from_hourly_ohlcv(self):
        index = pd.date_range("2025-01-01", periods=8, freq="h", tz="UTC")
        hourly = pd.DataFrame(
            {
                "4h_BTC-USD_open": [100, 101, 102, 103, 104, 105, 106, 107],
                "4h_BTC-USD_high": [102, 103, 104, 105, 106, 107, 108, 109],
                "4h_BTC-USD_low": [99, 100, 101, 102, 103, 104, 105, 106],
                "4h_BTC-USD_close": [101, 102, 103, 104, 105, 106, 107, 108],
                "4h_BTC-USD_volume": [10, 20, 30, 40, 50, 60, 70, 80],
            },
            index=index,
        )

        candles = bt._resample_market_frame(hourly, "4h")
        self.assertEqual(len(candles), 2)
        first = candles.iloc[0]
        self.assertEqual(float(first["4h_BTC-USD_open"]), 100.0)
        self.assertEqual(float(first["4h_BTC-USD_high"]), 105.0)
        self.assertEqual(float(first["4h_BTC-USD_low"]), 99.0)
        self.assertEqual(float(first["4h_BTC-USD_close"]), 104.0)
        self.assertEqual(float(first["4h_BTC-USD_volume"]), 100.0)


if __name__ == "__main__":
    unittest.main()
