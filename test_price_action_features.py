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

    def test_linear_transform_composes_from_another_feature_each_bar(self):
        features = {
            "1h_BTC-USD_trend_length": (
                "change(source=(1h_BTC-USD_close); bars=1; unit=price)"
            ),
            "1h_BTC-USD_tolerated_percentile": (
                "linear_transform(source=(1h_BTC-USD_trend_length); "
                "multiplier=100; offset=0; minimum=0; maximum=100)"
            ),
        }
        result = paf.compile_features(self.frame, features)
        expected = result["1h_BTC-USD_trend_length"].mul(100).clip(0, 100)
        pd.testing.assert_series_equal(
            result["1h_BTC-USD_tolerated_percentile"],
            expected,
            check_names=False,
        )

    def test_observation_statistic_equally_weights_sparse_completed_events(self):
        frame = self.frame.iloc[:10].copy()
        frame["completed"] = [np.nan, 4, np.nan, np.nan, np.nan, 6, np.nan, np.nan, 10, np.nan]
        features = {
            "mean": (
                "observation_statistic(source=(completed); statistic=mean; "
                "observations=3; minimum_observations=2; output=value)"
            ),
            "rounded": (
                "observation_statistic(source=(completed); statistic=mean; "
                "observations=3; minimum_observations=2; rounding=nearest; "
                "minimum=1; maximum=6; output=value)"
            ),
            "updates": (
                "observation_statistic(source=(completed); statistic=mean; "
                "observations=3; minimum_observations=2; output=update)"
            ),
        }
        result = paf.compile_features(frame, features)
        self.assertTrue(result["mean"].iloc[:5].isna().all())
        self.assertEqual(float(result["mean"].iloc[5]), 5.0)
        self.assertEqual(float(result["mean"].iloc[8]), 20 / 3)
        self.assertEqual(float(result["rounded"].iloc[8]), 6.0)
        self.assertEqual(result.index[result["updates"].notna()].tolist(), [frame.index[5], frame.index[8]])

    def test_event_window_extreme_freezes_only_values_between_events(self):
        frame = self.frame.iloc[:10].copy()
        frame["start_age"] = [np.nan, np.nan, 0, 1, 2, 3, 4, 5, 6, 7]
        frame["end_age"] = [np.nan, np.nan, np.nan, np.nan, np.nan, 0, 1, 2, 3, 4]
        frame["source"] = [50, 40, 30, 12, 8, 2, 7, 6, 5, 4]
        features = {
            "frozen_low": (
                "event_window_extreme(source=(source); start_event=(start_age); "
                "end_event=(end_age); operation=min; maximum_duration=5; event_value=0)"
            )
        }
        result = paf.compile_features(frame, features)
        self.assertTrue(result["frozen_low"].iloc[:5].isna().all())
        self.assertEqual(float(result["frozen_low"].iloc[5]), 8.0)
        self.assertTrue((result["frozen_low"].iloc[5:] == 8.0).all())

    def test_formula_supports_only_safe_row_arithmetic(self):
        frame = self.frame.iloc[:5].copy()
        frame["left"] = [2, 4, 6, 8, 10]
        frame["right"] = [1, 2, 3, 4, 5]
        result = paf.compile_features(
            frame,
            {
                "ratio": "formula(expression=\"[(left) / (right)]\")",
                "combined": "formula(expression=\"[((ratio) + 2) * 3]\")",
            },
        )
        np.testing.assert_allclose(result["ratio"], [2, 2, 2, 2, 2])
        np.testing.assert_allclose(result["combined"], [12, 12, 12, 12, 12])

        with self.assertRaisesRegex(ValueError, "failed in `formula`"):
            paf.compile_features(
                frame,
                {"unsafe": "formula(expression=\"__import__('os')\")"},
            )

    def test_old_compiled_feature_arithmetic_is_accepted_as_numerical_input(self):
        frame = self.frame.iloc[:80].copy()
        frame["eth_close"] = np.linspace(2_000.0, 3_000.0, len(frame))
        frame["btc_close"] = (
            np.linspace(40_000.0, 50_000.0, len(frame))
            + np.sin(np.arange(len(frame)) / 4) * 1_000
        )
        result = paf.compile_features(
            frame,
            {
                "z": (
                    "zscore(source=[(eth_close) / (btc_close)]; lookback=20)"
                )
            },
        )

        expected_ratio = frame["eth_close"] / frame["btc_close"]
        expected = (
            expected_ratio - expected_ratio.rolling(20, min_periods=20).mean()
        ) / expected_ratio.rolling(20, min_periods=20).std(ddof=0)
        np.testing.assert_allclose(
            result["z"].to_numpy(),
            expected.to_numpy(),
            equal_nan=True,
        )

    def test_event_window_extreme_expires_without_an_end_event(self):
        frame = self.frame.iloc[:8].copy()
        frame["start_age"] = [np.nan, 0, 1, 2, 3, 4, 5, 6]
        frame["end_age"] = np.nan
        frame["source"] = np.arange(8, dtype=float)
        features = {
            "expired": (
                "event_window_extreme(source=(source); start_event=(start_age); "
                "end_event=(end_age); operation=min; maximum_duration=3)"
            )
        }
        result = paf.compile_features(frame, features)
        self.assertTrue(result["expired"].isna().all())

    def test_event_window_extreme_matches_event_pulse_value_by_default(self):
        frame = self.frame.iloc[:8].copy()
        frame["start_pulse"] = [np.nan, 1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
        frame["end_pulse"] = [np.nan, np.nan, np.nan, np.nan, 1, np.nan, np.nan, np.nan]
        frame["source"] = [50, 40, 12, 8, 2, 7, 6, 5]
        features = {
            "frozen": (
                "event_window_extreme(source=(source); start_event=(start_pulse); "
                "end_event=(end_pulse); operation=min; maximum_duration=5)"
            )
        }

        result = paf.compile_features(frame, features)

        self.assertEqual(float(result["frozen"].iloc[4]), 8.0)
        self.assertTrue((result["frozen"].iloc[4:] == 8.0).all())

    def test_trendline_uses_all_causally_known_points_at_exact_confirmation_count(self):
        frame = self.frame.iloc[:14].copy()
        frame["pivots"] = np.nan
        frame.loc[frame.index[[1, 3, 5, 7, 9]], "pivots"] = [10, 11, 12, 13, 14]
        features = {
            "higher_lows": (
                "trend_points(points=(pivots); direction=up; min_points=5; "
                "min_trend_duration=8; max_trend_duration=100; min_total_movement=0)"
            ),
            "support": (
                "fit_trendline(points=(higher_lows); method=linear_regression; "
                "min_points=5; max_points=5; max_age=100; output=price)"
            ),
        }

        result = paf.compile_features(frame, features)

        self.assertTrue(result["support"].iloc[:9].isna().all())
        self.assertAlmostEqual(float(result["support"].iloc[9]), 14.0)

    def test_trendline_forgets_prior_sequence_when_structural_trend_resets(self):
        frame = self.frame.iloc[:22].copy()
        frame["pivots"] = np.nan
        pivot_indices = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
        frame.loc[frame.index[pivot_indices], "pivots"] = [10, 11, 12, 13, 14, 8, 9, 10, 11, 12]
        features = {
            "higher_lows": (
                "trend_points(points=(pivots); direction=up; min_points=5; "
                "min_trend_duration=8; max_trend_duration=100; min_total_movement=0)"
            ),
            "support": (
                "fit_trendline(points=(higher_lows); method=linear_regression; "
                "min_points=5; max_points=5; max_age=100; output=price)"
            ),
        }

        result = paf.compile_features(frame, features)

        self.assertTrue(result["support"].iloc[11:19].isna().all())
        self.assertAlmostEqual(float(result["support"].iloc[19]), 12.0)

    def test_event_projection_freezes_value_and_slope(self):
        frame = self.frame.iloc[:7].copy()
        frame["line"] = [10, 11, 12, 100, 200, 300, 400]
        frame["slope"] = [1, 1, 2, 50, 50, 50, 50]
        frame["event_age"] = [np.nan, np.nan, 0, 1, 2, 3, 4]
        features = {
            "projection": (
                "event_projection(value=(line); slope=(slope); event=(event_age); "
                "event_value=0; maximum_duration=4)"
            )
        }
        result = paf.compile_features(frame, features)
        expected = [np.nan, np.nan, 12, 14, 16, 18, 20]
        np.testing.assert_allclose(result["projection"], expected, equal_nan=True)

    def test_event_pulse_emits_only_state_transitions(self):
        frame = self.frame.iloc[:9].copy()
        frame["state"] = [0, 0, 1, 1, 1, 2, 2, 1, 1]
        features = {
            "entered": "event_pulse(source=(state); mode=enter_state; value=1)",
            "exited": "event_pulse(source=(state); mode=exit_state; value=1)",
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(result.index[result["entered"].notna()].tolist(), [frame.index[2], frame.index[7]])
        self.assertEqual(result.index[result["exited"].notna()].tolist(), [frame.index[5]])

    def test_event_pulse_cross_above_does_not_repeat_while_above(self):
        frame = self.frame.iloc[:7].copy()
        frame["source"] = [1, 2, 4, 6, 7, 4, 8]
        features = {
            "pulse": "event_pulse(source=(source); reference=5; mode=cross_above)"
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(result.index[result["pulse"].notna()].tolist(), [frame.index[3], frame.index[6]])

    def test_event_pulse_positive_counts_adjacent_observations_separately(self):
        frame = self.frame.iloc[:6].copy()
        frame["gap_size"] = [0, 2, 3, 0, 1, 0]
        features = {
            "gap_event": "event_pulse(source=(gap_size); mode=positive)"
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(
            result.index[result["gap_event"].notna()].tolist(),
            [frame.index[1], frame.index[2], frame.index[4]],
        )

    def test_event_pulse_enter_state_requires_a_previous_finite_state(self):
        frame = self.frame.iloc[:5].copy()
        frame["state"] = [np.nan, 1, 1, 0, 1]
        features = {
            "entered": "event_pulse(source=(state); mode=enter_state; value=1)"
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(
            result.index[result["entered"].notna()].tolist(),
            [frame.index[4]],
        )

    def test_event_count_separate_boundaries_outputs_completed_running_and_held(self):
        frame = self.frame.iloc[:9].copy()
        frame["start"] = [np.nan, 1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
        frame["end"] = [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 1, np.nan, np.nan]
        frame["event"] = [np.nan, np.nan, 1, np.nan, 1, np.nan, np.nan, 1, np.nan]
        expression = (
            "event_count(event=(event); start_event=(start); end_event=(end); "
            "maximum_duration=10; output={output})"
        )
        features = {
            "completed": expression.format(output="completed"),
            "running": expression.format(output="running"),
            "held": expression.format(output="held"),
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(float(result["completed"].iloc[6]), 2.0)
        self.assertTrue(result["completed"].drop(index=frame.index[6]).isna().all())
        self.assertEqual(result["running"].iloc[1:7].tolist(), [0, 1, 1, 2, 2, 2])
        self.assertTrue(result["held"].iloc[:6].isna().all())
        self.assertTrue((result["held"].iloc[6:] == 2).all())

    def test_event_count_consecutive_boundaries_close_and_reopen(self):
        frame = self.frame.iloc[:9].copy()
        frame["boundary"] = [np.nan, 1, np.nan, np.nan, 1, np.nan, np.nan, 1, np.nan]
        frame["event"] = [np.nan, np.nan, 1, 1, np.nan, 1, np.nan, np.nan, 1]
        features = {
            "counts": (
                "event_count(event=(event); boundary_event=(boundary); "
                "boundary_mode=consecutive; maximum_duration=10; output=completed)"
            )
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(float(result["counts"].iloc[4]), 2.0)
        self.assertEqual(float(result["counts"].iloc[7]), 1.0)

    def test_event_count_discards_episode_after_timeout(self):
        frame = self.frame.iloc[:8].copy()
        frame["start"] = [1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
        frame["end"] = [np.nan, np.nan, np.nan, np.nan, np.nan, 1, np.nan, np.nan]
        frame["event"] = [np.nan, 1, 1, 1, 1, np.nan, np.nan, np.nan]
        features = {
            "count": (
                "event_count(event=(event); start_event=(start); end_event=(end); "
                "maximum_duration=3; output=completed)"
            )
        }
        result = paf.compile_features(frame, features)
        self.assertTrue(result["count"].isna().all())

    def test_event_count_has_no_count_ceiling(self):
        index = pd.date_range("2025-01-01", periods=103, freq="h")
        frame = pd.DataFrame(index=index)
        frame["start"] = np.nan
        frame["end"] = np.nan
        frame["event"] = np.nan
        frame.loc[index[0], "start"] = 1
        frame.loc[index[1:101], "event"] = 1
        frame.loc[index[102], "end"] = 1
        features = {
            "count": (
                "event_count(event=(event); start_event=(start); end_event=(end); "
                "output=completed)"
            )
        }
        result = paf.compile_features(frame, features)
        self.assertEqual(float(result["count"].iloc[102]), 100.0)

    def test_event_pulse_and_count_compose_into_a_comparison(self):
        frame = self.frame.iloc[:8].copy()
        frame["state"] = [0, 1, 1, 1, 1, 2, 2, 2]
        frame["higher_low"] = [np.nan, np.nan, 101, np.nan, 103, np.nan, np.nan, np.nan]
        features = {
            "1h_BTC-USD_start": "event_pulse(source=(state); mode=enter_state; value=1)",
            "1h_BTC-USD_end": "event_pulse(source=(state); mode=exit_state; value=1)",
            "1h_BTC-USD_higher_low_event": "event_pulse(source=(higher_low); mode=finite)",
            "1h_BTC-USD_completed_count": (
                "event_count(event=(1h_BTC-USD_higher_low_event); "
                "start_event=(1h_BTC-USD_start); end_event=(1h_BTC-USD_end); "
                "maximum_duration=10; output=completed)"
            ),
        }
        result = paf.compile_features(frame, features)
        comparisons = pd.DataFrame(
            [{
                "id": 1,
                "class": "1",
                "field_a": "(1h_BTC-USD_completed_count)",
                "operator": ">=",
                "field_b": 2,
                "cross": False,
            }]
        )
        result = bt.append_numeric_fields_to_all_data(result, comparisons)
        result = bt.append_comparison_booleans(result, comparisons)
        self.assertTrue(bool(result["comparison_1"].iloc[5]))
        self.assertFalse(bool(result["comparison_1"].iloc[4]))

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
