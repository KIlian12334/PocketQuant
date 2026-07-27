import unittest

import numpy as np
import pandas as pd

from research_contract import validate_research_contract
from research_engine import _is_paired_episode_study, run_research
from research_generation import validate_research_intent
from research_outcomes import evaluate_outcomes
from research_statistics import summarize_observations
from test_research_engine import sample_dsl


def gold_market_data(rows: int = 600) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=rows, freq="D")
    phase = np.arange(rows, dtype=float)
    close = 100.0 + 0.025 * phase + 8.0 * np.sin(phase / 8.0)
    return pd.DataFrame(
        {
            "1d_GC=F_open": close,
            "1d_GC=F_high": close + 1.25,
            "1d_GC=F_low": close - 1.25,
            "1d_GC=F_close": close,
            "1d_GC=F_volume": 1000.0,
            "1d_GC=F__bar_available": True,
        },
        index=index,
    )


def bollinger_comparison_dsl() -> dict:
    return {
        "research_id": "gold_bollinger_touch_comparison",
        "title": "Historical gold Bollinger touch comparison",
        "question": (
            "What historically happened after gold touched the upper versus "
            "lower Bollinger Band?"
        ),
        "features": {},
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1d_GC=F_high)",
                "operator": ">=",
                "field_b": "(1d_GC=F_bollinger_upper-20-2)",
                "cross": True,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(1d_GC=F_low)",
                "operator": "<=",
                "field_b": "(1d_GC=F_boll_lower_20_2)",
                "cross": True,
            },
        ],
        "events": {
            "upper_touch": {"signal_if": ["(1)_true"], "cooldown_bars": 5},
            "lower_touch": {"signal_if": ["(2)_true"], "cooldown_bars": 5},
        },
        "studies": [
            {
                "id": "after_upper_touch",
                "anchor": "upper_touch",
                "outcomes": {
                    "return_10": (
                        "forward_return(source=(1d_GC=F_close); bars=10)"
                    ),
                    "volatility_10": (
                        "forward_volatility(source=(1d_GC=F_close); bars=10)"
                    ),
                    "drawdown_10": (
                        "forward_drawdown(source=(1d_GC=F_close); bars=10)"
                    ),
                },
                "overlap_policy": "drop_later",
                "overlap_bars": 10,
                "baseline": {"type": "none"},
            },
            {
                "id": "after_lower_touch",
                "anchor": "lower_touch",
                "outcomes": {
                    "return_10": (
                        "forward_return(source=(1d_GC=F_close); bars=10)"
                    ),
                    "volatility_10": (
                        "forward_volatility(source=(1d_GC=F_close); bars=10)"
                    ),
                    "drawdown_10": (
                        "forward_drawdown(source=(1d_GC=F_close); bars=10)"
                    ),
                },
                "overlap_policy": "drop_later",
                "overlap_bars": 10,
                "baseline": {"type": "none"},
            },
        ],
        "contrasts": [
            {
                "id": "upper_vs_lower",
                "left_study": "after_upper_touch",
                "right_study": "after_lower_touch",
            }
        ],
    }


def drawdown_waiting_time_dsl() -> dict:
    return {
        "research_id": "gold_wait_to_drawdown",
        "title": "Historical waiting time to drawdown",
        "question": (
            "How long did it historically take for a 5% drawdown to occur "
            "after an uptrend break?"
        ),
        "features": {},
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1d_GC=F_sma-20)",
                "operator": "<",
                "field_b": "(1d_GC=F_sma-50)",
                "cross": True,
            }
        ],
        "events": {
            "uptrend_break": {
                "signal_if": ["(1)_true"],
                "cooldown_bars": 10,
            }
        },
        "studies": [
            {
                "id": "wait_after_break",
                "anchor": "uptrend_break",
                "outcomes": {
                    "bars_to_5pct_drawdown": (
                        "time_to_drawdown(source=(1d_GC=F_close); "
                        "threshold=0.05; unit=fraction; maximum_bars=100)"
                    )
                },
                "overlap_policy": "keep",
                "overlap_bars": 100,
                "baseline": {"type": "none"},
            }
        ],
        "contrasts": [],
    }


class ResearchRobustnessTests(unittest.TestCase):
    def test_indicator_aliases_are_canonicalized_before_execution(self):
        validated = validate_research_contract(bollinger_comparison_dsl())
        self.assertEqual(
            validated["comparisons"][0]["field_b"],
            "(1d_GC=F_bollingerupper-20)",
        )
        self.assertEqual(
            validated["comparisons"][1]["field_b"],
            "(1d_GC=F_bollingerlower-20)",
        )

    def test_bollinger_cohorts_execute_and_produce_a_direct_contrast(self):
        result = run_research(
            bollinger_comparison_dsl(),
            market_data=gold_market_data(),
        )
        self.assertGreater(result.studies[0]["event_count"], 0)
        self.assertGreater(result.studies[1]["event_count"], 0)
        self.assertEqual(len(result.contrasts), 1)
        contrast = result.contrasts[0]
        self.assertEqual(contrast["id"], "upper_vs_lower")
        self.assertEqual(
            set(contrast["summary"]["outcome"]),
            {"return_10", "volatility_10", "drawdown_10"},
        )
        self.assertTrue(
            np.allclose(
                contrast["summary"]["mean_difference"],
                (
                    contrast["summary"]["left_mean"]
                    - contrast["summary"]["right_mean"]
                ),
                equal_nan=True,
            )
        )
        self.assertTrue(
            contrast["summary"]["mean_difference_ci_low"].notna().all()
        )
        self.assertTrue(
            contrast["summary"]["mean_difference_ci_high"].notna().all()
        )

    def test_first_passage_drawdown_is_measured_from_the_running_peak(self):
        index = pd.date_range("2024-01-01", periods=6, freq="D")
        frame = pd.DataFrame(
            {"1d_TEST_close": [100.0, 103.0, 105.0, 104.0, 99.0, 98.0]},
            index=index,
        )
        observations = evaluate_outcomes(
            frame,
            [0],
            {
                "wait": (
                    "time_to_drawdown(source=(1d_TEST_close); threshold=0.05; "
                    "unit=fraction; maximum_bars=5)"
                )
            },
        )
        self.assertEqual(observations.loc[0, "value"], 4.0)
        self.assertFalse(observations.loc[0, "censored"])
        self.assertTrue(
            _is_paired_episode_study(
                {
                    "outcomes": {
                        "wait": (
                            "time_to_drawdown(source=(1d_TEST_close); "
                            "threshold=0.05; maximum_bars=2000)"
                        )
                    }
                }
            )
        )

    def test_unreached_drawdown_is_right_censored(self):
        index = pd.date_range("2024-01-01", periods=5, freq="D")
        frame = pd.DataFrame(
            {"1d_TEST_close": [100.0, 102.0, 104.0, 103.0, 102.0]},
            index=index,
        )
        observations = evaluate_outcomes(
            frame,
            [0],
            {
                "wait": (
                    "time_to_drawdown(source=(1d_TEST_close); threshold=5; "
                    "unit=percent; maximum_bars=4)"
                )
            },
        )
        self.assertEqual(observations.loc[0, "value"], 4.0)
        self.assertTrue(observations.loc[0, "censored"])

    def test_waiting_time_summary_uses_survival_aware_statistics(self):
        observations = pd.DataFrame(
            {
                "position": [1, 2, 3, 4],
                "outcome": ["wait"] * 4,
                "function": ["time_to_drawdown"] * 4,
                "value": [2.0, 4.0, 5.0, 5.0],
                "censored": [False, False, True, True],
            }
        )
        summary = summarize_observations(observations).iloc[0]
        self.assertEqual(summary["completion_rate"], 0.5)
        self.assertEqual(summary["km_median"], 4.0)
        self.assertTrue(np.isfinite(summary["restricted_mean"]))

    def test_waiting_time_intent_requires_the_requested_drawdown_threshold(self):
        dsl = validate_research_contract(drawdown_waiting_time_dsl())
        validate_research_intent(
            (
                "Wie lange dauerte es normalerweise, bis 5% DD nach dem Bruch "
                "eines Uptrends vorkamen?"
            ),
            dsl,
        )
        dsl["studies"][0]["outcomes"]["bars_to_5pct_drawdown"] = (
            "time_to_drawdown(source=(1d_GC=F_close); threshold=0.10; "
            "unit=fraction; maximum_bars=100)"
        )
        with self.assertRaisesRegex(ValueError, "asks for a 5% drawdown"):
            validate_research_intent(
                (
                    "Wie lange dauerte es normalerweise, bis 5% DD nach dem "
                    "Bruch eines Uptrends vorkamen?"
                ),
                dsl,
            )

    def test_compare_intent_requires_an_explicit_contrast(self):
        dsl = validate_research_contract(bollinger_comparison_dsl())
        validate_research_intent(
            (
                "What historically happened after gold touched the Bollinger "
                "Bands? Compare the behaviour for upper and lower band."
            ),
            dsl,
        )
        dsl["contrasts"] = []
        with self.assertRaisesRegex(ValueError, "direct cohort comparison"):
            validate_research_intent(
                (
                    "What historically happened after gold touched the Bollinger "
                    "Bands? Compare the behaviour for upper and lower band."
                ),
                dsl,
            )

    def test_unconditional_baseline_comparison_does_not_require_a_cohort_contrast(self):
        validate_research_intent(
            (
                "Historically, compare the five-bar returns after the event "
                "with an unconditional baseline."
            ),
            validate_research_contract(sample_dsl()),
        )


if __name__ == "__main__":
    unittest.main()
