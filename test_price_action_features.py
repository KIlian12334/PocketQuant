import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import backtester_v5 as bt
import price_action_features as paf
from feature_system_prompt import advanced_system_prompt


class PriceActionFeatureTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2025-01-01", periods=40, freq="h")
        close = pd.Series(np.linspace(100, 120, 40), index=self.index)
        self.frame = pd.DataFrame(
            {
                "1h_BTC-USD_open": close - 0.2,
                "1h_BTC-USD_high": close + 1.0,
                "1h_BTC-USD_low": close - 1.0,
                "1h_BTC-USD_close": close,
                "1h_BTC-USD_volume": 1000.0,
            },
            index=self.index,
        )

    def test_dependency_order_is_automatic(self):
        features = {
            "1h_BTC-USD_distance": (
                "normalized_distance(source=(1h_BTC-USD_close); "
                "reference=(1h_BTC-USD_mean); normalizer=(1h_BTC-USD_atr_custom))"
            ),
            "1h_BTC-USD_mean": "rolling_mean(source=(1h_BTC-USD_close); lookback=5)",
            "1h_BTC-USD_atr_custom": (
                "atr(high=(1h_BTC-USD_high); low=(1h_BTC-USD_low); "
                "close=(1h_BTC-USD_close); lookback=5)"
            ),
        }
        result = paf.compile_features(self.frame, features)
        self.assertIn("1h_BTC-USD_distance", result)
        self.assertTrue(result["1h_BTC-USD_distance"].tail(10).notna().all())

    def test_dependency_cycle_is_rejected(self):
        features = {
            "1h_BTC-USD_a": "rolling_mean(source=(1h_BTC-USD_b); lookback=2)",
            "1h_BTC-USD_b": "rolling_mean(source=(1h_BTC-USD_a); lookback=2)",
        }
        with self.assertRaisesRegex(ValueError, "dependency cycle"):
            paf.validate_features(features)

    def test_pivot_is_visible_only_after_right_bars(self):
        frame = self.frame.iloc[:10].copy()
        frame["1h_BTC-USD_high"] = [1, 2, 3, 8, 4, 3, 2, 3, 4, 5]
        features = {
            "1h_BTC-USD_pivot": (
                "pivot_price(source=(1h_BTC-USD_high); direction=high; "
                "left_bars=2; right_bars=2; min_prominence=0)"
            )
        }
        result = paf.compile_features(frame, features)
        self.assertTrue(np.isnan(result["1h_BTC-USD_pivot"].iloc[3]))
        self.assertEqual(float(result["1h_BTC-USD_pivot"].iloc[5]), 8.0)

    def test_feature_column_flows_through_existing_comparisons(self):
        features = {
            "1h_BTC-USD_mean": "rolling_mean(source=(1h_BTC-USD_close); lookback=5)"
        }
        frame = paf.compile_features(self.frame, features)
        comparisons = pd.DataFrame(
            [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_BTC-USD_close)",
                    "operator": ">",
                    "field_b": "(1h_BTC-USD_mean)",
                    "cross": False,
                }
            ]
        )
        frame = bt.append_numeric_fields_to_all_data(frame, comparisons)
        frame = bt.append_comparison_booleans(frame, comparisons)
        self.assertTrue(frame["comparison_1"].tail(20).all())

    def test_advanced_prompt_extends_instead_of_replacing_base_prompt(self):
        prompt = advanced_system_prompt("BASE RULES")
        self.assertIn("BASE RULES", prompt)
        self.assertIn("ADVANCED FEATURES", prompt)
        self.assertIn("fit_trendline", prompt)

    def test_feature_output_cannot_overwrite_market_data(self):
        features = {
            "1h_BTC-USD_close": "rolling_mean(source=(1h_BTC-USD_close); lookback=5)"
        }
        with self.assertRaisesRegex(ValueError, "cannot overwrite"):
            paf.compile_features(self.frame, features)

    def test_backtester_build_flow_compiles_features_before_comparisons(self):
        strategy = {
            "strategy_id": "feature_integration",
            "direction": "long",
            "features": {
                "1h_BTC-USD_mean_custom": (
                    "rolling_mean(source=(1h_BTC-USD_close); lookback=5)"
                )
            },
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_BTC-USD_close)",
                    "operator": ">",
                    "field_b": "(1h_BTC-USD_mean_custom)",
                    "cross": False,
                }
            ],
            "entry_if": ["(1)_true"],
            "pause_if": [],
            "exit_if": [],
        }
        with patch.object(bt, "fetch_market_data", return_value=self.frame.copy()):
            _, _, result = bt.build_backtest_inputs(strategy)
        self.assertIn("1h_BTC-USD_mean_custom", result)
        self.assertTrue(result["comparison_1"].tail(20).all())
        self.assertTrue(result["entry_allowed"].tail(20).all())

    def test_asset_aliases_are_normalized_in_feature_names_and_inputs(self):
        strategy = {
            "strategy_id": "feature_alias",
            "direction": "long",
            "features": {
                "1h_XAUUSD_mean": "rolling_mean(source=(1h_XAUUSD_close); lookback=5)"
            },
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_XAUUSD_close)",
                    "operator": ">",
                    "field_b": "(1h_XAUUSD_mean)",
                    "cross": False,
                }
            ],
            "entry_if": ["(1)_true"],
            "pause_if": [],
            "exit_if": [],
        }
        normalized = bt.validate_strategy_contract(strategy)
        self.assertIn("1h_GC=F_mean", normalized["features"])
        self.assertIn("(1h_GC=F_close)", normalized["features"]["1h_GC=F_mean"])


if __name__ == "__main__":
    unittest.main()
