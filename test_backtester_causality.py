import unittest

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
