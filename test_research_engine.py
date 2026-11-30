import unittest

import numpy as np
import pandas as pd

from research_contract import validate_research_contract
from research_contract import interval_asset_combinations
from research_engine import (
    _baseline_positions,
    _is_paired_episode_study,
    compile_research_frame,
    run_research,
)
from research_outcomes import evaluate_outcomes


def sample_dsl():
    return {
        "research_id": "return_event_study",
        "title": "Return event study",
        "question": "What follows a large positive return?",
        "features": {
            "1h_TEST_return": "return(source=(1h_TEST_close); periods=1; method=simple)"
        },
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1h_TEST_return)",
                "operator": ">",
                "field_b": 0.005,
                "cross": True,
            }
        ],
        "events": {
            "positive_jump": {
                "signal_if": ["(1)_true"],
                "cooldown_bars": 2,
            }
        },
        "studies": [
            {
                "id": "after_jump",
                "anchor": "positive_jump",
                "outcomes": {
                    "return_5": "forward_return(source=(1h_TEST_close); bars=5; method=simple)"
                },
                "overlap_policy": "drop_later",
                "overlap_bars": 5,
                "baseline": {
                    "type": "unconditional",
                    "samples_per_event": 2,
                    "seed": 731,
                    "match_on": [],
                },
            }
        ],
    }


def sample_market_data(rows=240):
    index = pd.date_range("2024-01-01", periods=rows, freq="h")
    price = 100 + np.cumsum(np.sin(np.arange(rows) / 5) + 0.2)
    return pd.DataFrame(
        {
            "1h_TEST_open": price,
            "1h_TEST_high": price + 1,
            "1h_TEST_low": price - 1,
            "1h_TEST_close": price,
            "1h_TEST_volume": 1000.0,
            "1h_TEST__bar_available": True,
        },
        index=index,
    )


def gold_rsi_research_dsl():
    return {
        "research_id": "gold_rsi30_break",
        "title": "Gold RSI event",
        "question": "What follows daily gold RSI crossing below 30?",
        "features": {
            "1d_GC=F_return_1": (
                "return(source=(1d_GC=F_close); periods=1; method=simple)"
            ),
            "1d_GC=F_rsi14_num": (
                "rolling_mean(source=(1d_GC=F_return_1); lookback=14)"
            ),
            "1d_GC=F_rsi14": "linear_transform(source=(1d_GC=F_close))",
        },
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1d_GC=F_rsi14)",
                "operator": "<",
                "field_b": 30,
                "cross": True,
            }
        ],
        "events": {
            "gold_rsi_below_30_cross": {
                "signal_if": ["(1)_true"],
                "cooldown_bars": 5,
            }
        },
        "studies": [
            {
                "id": "gold_outcomes",
                "anchor": "gold_rsi_below_30_cross",
                "outcomes": {
                    "fwd_ret_5d": (
                        "forward_return(source=(1d_GC=F_close); bars=5; method=simple)"
                    ),
                    "fwd_vol_20d": (
                        "forward_volatility(source=(1d_GC=F_return_1); bars=20)"
                    ),
                },
                "overlap_policy": "drop_later",
                "overlap_bars": 20,
                "baseline": {
                    "type": "unconditional",
                    "samples_per_event": 3,
                    "seed": 731,
                    "match_on": [],
                },
            }
        ],
    }


class ResearchEngineTests(unittest.TestCase):
    def test_matched_baseline_returns_row_positions_for_datetime_index(self):
        frame = sample_market_data(180)
        frame["regime"] = np.linspace(-1.0, 1.0, len(frame))
        events = [50, 110]
        study = {
            "baseline": {
                "type": "matched",
                "samples_per_event": 2,
                "seed": 731,
                "match_on": ["(regime)"],
            }
        }

        positions = _baseline_positions(frame, events, study, horizon=5)

        self.assertEqual(len(positions), 4)
        self.assertTrue(all(isinstance(position, int) for position in positions))
        self.assertTrue(all(0 <= position < len(frame) - 5 for position in positions))

    def test_indicator_warmup_is_not_mistaken_for_a_cross(self):
        index = pd.date_range("2024-01-01", periods=5, freq="D")
        data = pd.DataFrame(
            {
                "1d_TEST_fast": [np.nan, np.nan, 3.0, 4.0, 2.0],
                "1d_TEST_slow": [np.nan, np.nan, 2.0, 2.0, 3.0],
            },
            index=index,
        )
        comparisons = pd.DataFrame(
            [
                {
                    "id": 1,
                    "field_a": "(1d_TEST_fast)",
                    "operator": ">",
                    "field_b": "(1d_TEST_slow)",
                    "cross": True,
                }
            ]
        )
        compiled = __import__("backtester_v5").append_comparison_booleans(
            data, comparisons
        )
        self.assertFalse(compiled["comparison_1"].any())

        extended = data.copy()
        extended.loc[index[3], "1d_TEST_fast"] = 1.0
        extended.loc[index[4], "1d_TEST_fast"] = 4.0
        compiled = __import__("backtester_v5").append_comparison_booleans(
            extended, comparisons
        )
        self.assertEqual(
            compiled.index[compiled["comparison_1"]].tolist(),
            [index[4]],
        )

    def test_contract_rejects_unknown_outcome_event(self):
        dsl = sample_dsl()
        dsl["studies"][0]["outcomes"] = {
            "wait": "time_to_event(event=(missing_event); maximum_bars=20)"
        }
        with self.assertRaisesRegex(ValueError, "unknown event"):
            validate_research_contract(dsl)

    def test_event_definition_is_causal(self):
        data = sample_market_data()
        _, original = compile_research_frame(sample_dsl(), market_data=data)
        changed = data.copy()
        changed.loc[changed.index[180]:, "1h_TEST_close"] *= 5
        _, mutated = compile_research_frame(sample_dsl(), market_data=changed)
        pd.testing.assert_series_equal(
            original["positive_jump"].iloc[:180],
            mutated["positive_jump"].iloc[:180],
        )

    def test_sma_cross_uses_the_backtesters_exact_rising_edge_logic(self):
        dsl = sample_dsl()
        dsl["features"] = {}
        dsl["comparisons"] = [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1h_TEST_sma-2)",
                "operator": ">",
                "field_b": "(1h_TEST_sma-4)",
                "cross": True,
            }
        ]
        dsl["events"] = {
            "sma_cross": {"signal_if": ["(1)_true"], "cooldown_bars": 0}
        }
        dsl["studies"][0]["anchor"] = "sma_cross"
        data = sample_market_data(rows=80)
        close = pd.Series(
            100 + 4 * np.sin(np.arange(len(data)) / 3),
            index=data.index,
        )
        for suffix in ("open", "high", "low", "close"):
            data[f"1h_TEST_{suffix}"] = close
        _, frame = compile_research_frame(dsl, market_data=data)
        fast = close.rolling(2).mean()
        slow = close.rolling(4).mean()
        valid = fast.notna() & slow.notna()
        relation = fast > slow
        expected = (
            relation.fillna(False)
            & ~relation.fillna(False).shift(1).fillna(False)
            & valid
            & valid.shift(1).fillna(False)
        )
        pd.testing.assert_series_equal(
            frame["sma_cross"],
            expected.astype(bool).rename("sma_cross"),
        )

    def test_research_returns_answer_dsl_evidence(self):
        result = run_research(sample_dsl(), market_data=sample_market_data())
        self.assertGreater(result.studies[0]["event_count"], 0)
        self.assertIn("historical event study", result.answer)
        self.assertFalse(result.studies[0]["summary"].empty)
        self.assertEqual(result.research["research_id"], "return_event_study")

    def test_named_feature_is_not_mistaken_for_market_ticker(self):
        dsl = sample_dsl()
        self.assertEqual(interval_asset_combinations(dsl), ["1h_TEST"])

    def test_opposite_cross_directions_cannot_share_one_and_class(self):
        dsl = sample_dsl()
        dsl["comparisons"] = [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1d_GC=F_sma-50)",
                "operator": ">",
                "field_b": "(1d_GC=F_sma-200)",
                "cross": True,
            },
            {
                "id": 2,
                "class": "1",
                "field_a": "(1d_GC=F_sma-50)",
                "operator": "<",
                "field_b": "(1d_GC=F_sma-200)",
                "cross": True,
            },
        ]
        with self.assertRaisesRegex(ValueError, "class `1` is impossible"):
            validate_research_contract(dsl)

    def test_incomplete_fixed_horizon_is_not_counted(self):
        frame = sample_market_data(rows=10)
        observations = evaluate_outcomes(
            frame,
            [8],
            {"return_5": "forward_return(source=(1h_TEST_close); bars=5)"},
        )
        self.assertTrue(observations.loc[0, "censored"])
        self.assertTrue(np.isnan(observations.loc[0, "value"]))

    def test_time_to_event_preserves_right_censoring(self):
        frame = sample_market_data(rows=10)
        frame["other_event"] = False
        observations = evaluate_outcomes(
            frame,
            [2],
            {"wait": "time_to_event(event=(other_event); maximum_bars=4)"},
        )
        self.assertTrue(observations.loc[0, "censored"])
        self.assertEqual(observations.loc[0, "value"], 4)

    def test_episode_outcomes_share_the_same_first_end_event(self):
        frame = sample_market_data(rows=8)
        frame["1h_TEST_close"] = [100, 105, 110, 120, 119, 118, 117, 116]
        frame["episode_end"] = [False, False, False, True, False, False, False, False]
        frame["higher_low"] = [False, True, True, False, True, False, False, False]
        observations = evaluate_outcomes(
            frame,
            [0],
            {
                "duration": "time_to_event(event=(episode_end); maximum_bars=6)",
                "episode_return": (
                    "return_to_event(source=(1h_TEST_close); event=(episode_end); "
                    "maximum_bars=6; method=simple)"
                ),
                "higher_lows": (
                    "event_count_to_event(event=(higher_low); "
                    "end_event=(episode_end); maximum_bars=6)"
                ),
            },
        ).set_index("outcome")
        self.assertEqual(observations.loc["duration", "value"], 3)
        self.assertAlmostEqual(observations.loc["episode_return", "value"], 0.20)
        self.assertEqual(observations.loc["higher_lows", "value"], 2)
        self.assertFalse(observations["censored"].any())

    def test_episode_outcomes_are_censored_without_an_end_event(self):
        frame = sample_market_data(rows=5)
        frame["episode_end"] = False
        frame["higher_low"] = False
        observations = evaluate_outcomes(
            frame,
            [2],
            {
                "episode_return": (
                    "return_to_event(source=(1h_TEST_close); event=(episode_end); "
                    "maximum_bars=4)"
                ),
                "higher_lows": (
                    "event_count_to_event(event=(higher_low); "
                    "end_event=(episode_end); maximum_bars=4)"
                ),
            },
        )
        self.assertTrue(observations["censored"].all())
        self.assertTrue(observations["value"].isna().all())

    def test_dynamic_episode_outcome_is_not_a_fixed_overlap_window(self):
        study = {
            "outcomes": {
                "duration": "time_to_event(event=(episode_end); maximum_bars=2000)",
                "episode_return": (
                    "return_to_event(source=(1h_TEST_close); event=(episode_end); "
                    "maximum_bars=2000)"
                ),
            }
        }
        self.assertTrue(_is_paired_episode_study(study))
        duration_only_study = {
            "outcomes": {
                "duration": "time_to_event(event=(episode_end); maximum_bars=2000)"
            }
        }
        self.assertTrue(_is_paired_episode_study(duration_only_study))
        fixed_study = {
            "outcomes": {
                "return_20": "forward_return(source=(1h_TEST_close); bars=20)"
            }
        }
        self.assertFalse(_is_paired_episode_study(fixed_study))

    def test_paired_episode_study_rejects_random_date_baseline(self):
        dsl = sample_dsl()
        dsl["studies"][0]["outcomes"] = {
            "episode_return": (
                "return_to_event(source=(1h_TEST_close); event=(positive_jump); "
                "maximum_bars=100)"
            )
        }
        with self.assertRaisesRegex(ValueError, "baseline.type must be `none`"):
            validate_research_contract(dsl)
        dsl["studies"][0]["baseline"] = {"type": "none"}
        validate_research_contract(dsl)

    def test_misleading_rsi_shadow_feature_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "named like RSI"):
            validate_research_contract(gold_rsi_research_dsl())

    def test_forward_volatility_rejects_precomputed_return_source(self):
        dsl = gold_rsi_research_dsl()
        dsl["features"] = {
            "1d_GC=F_return_1": (
                "return(source=(1d_GC=F_close); periods=1; method=simple)"
            )
        }
        dsl["comparisons"][0]["field_a"] = "(1d_GC=F_rsi-14)"
        with self.assertRaisesRegex(ValueError, "expects a price series"):
            validate_research_contract(dsl)

    def test_direct_rsi_and_price_based_forward_volatility_are_valid(self):
        dsl = gold_rsi_research_dsl()
        dsl["features"] = {}
        dsl["comparisons"][0]["field_a"] = "(1d_GC=F_rsi-14)"
        dsl["studies"][0]["outcomes"]["fwd_vol_20d"] = (
            "forward_volatility(source=(1d_GC=F_close); bars=20)"
        )
        validated = validate_research_contract(dsl)
        self.assertEqual(
            validated["comparisons"][0]["field_a"],
            "(1d_GC=F_rsi-14)",
        )

    def test_named_research_class_is_normalized_to_numeric_grammar(self):
        dsl = sample_dsl()
        dsl["comparisons"][0]["class"] = "positive_jump"
        dsl["events"]["positive_jump"]["signal_if"] = [
            "(positive_jump)_true"
        ]
        validated = validate_research_contract(dsl)
        self.assertEqual(validated["comparisons"][0]["class"], "1")
        self.assertEqual(
            validated["events"]["positive_jump"]["signal_if"],
            ["(1)_true"],
        )

    def test_comparison_id_in_event_clause_maps_to_its_class(self):
        dsl = sample_dsl()
        dsl["comparisons"][0]["id"] = 2
        dsl["comparisons"][0]["class"] = "1"
        dsl["events"]["positive_jump"]["signal_if"] = ["(2)_true"]
        validated = validate_research_contract(dsl)
        self.assertEqual(
            validated["events"]["positive_jump"]["signal_if"],
            ["(1)_true"],
        )


if __name__ == "__main__":
    unittest.main()
