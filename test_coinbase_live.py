import pandas as pd

import coinbase_live


class _BacktesterStub:
    indicators_without_lookback = []

    @staticmethod
    def calc_kalman_price(frame):
        return frame

    @staticmethod
    def calculate_indicators(frame, _indicators):
        return frame

    @staticmethod
    def calculate_indicators_without_lookback(frame, _indicators):
        return frame

    @staticmethod
    def append_numeric_fields_to_all_data(frame, _results):
        assert "1d_BTC-USD_ret2" in frame
        return frame

    @staticmethod
    def append_comparison_booleans(frame, _results):
        return frame

    @staticmethod
    def append_class_booleans(frame, _results):
        return frame

    @staticmethod
    def eval_actions(frame, _strategy):
        return frame


def test_live_runtime_compiles_litescript_features_before_comparisons():
    index = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
    market = pd.DataFrame(
        {
            "1d_BTC-USD_open": [100, 101, 102, 103, 104],
            "1d_BTC-USD_high": [101, 102, 103, 104, 105],
            "1d_BTC-USD_low": [99, 100, 101, 102, 103],
            "1d_BTC-USD_close": [100, 102, 104, 106, 108],
            "1d_BTC-USD_volume": [1, 1, 1, 1, 1],
        },
        index=index,
    )
    strategy = {
        "features": {
            "1d_BTC-USD_ret2": (
                "change(source=(1d_BTC-USD_close); bars=2; unit=percent)"
            )
        }
    }

    result = coinbase_live.apply_strategy_to_market_data(
        _BacktesterStub(), strategy, pd.DataFrame(), [], market
    )

    assert "1d_BTC-USD_ret2" in result
    assert result["1d_BTC-USD_ret2"].iloc[-1] > 0
