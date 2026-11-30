import copy
import json
import unittest
from unittest.mock import patch

from research_generation import (
    ResearchSafetyError,
    request_research,
    validate_followup_continuity,
    validate_research_intent,
)
from test_research_engine import gold_rsi_research_dsl, sample_dsl


class FakeBacktester:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0
        self.system_prompts = []

    def request_strategy_from_llm(self, prompt, system_prompt, **kwargs):
        self.calls += 1
        self.system_prompts.append(system_prompt)
        return json.dumps(self.payload)

    @staticmethod
    def parse_strategy_payload(value):
        return json.loads(value)


class SequencedBacktester(FakeBacktester):
    def __init__(self, payloads):
        super().__init__(None)
        self.payloads = iter(payloads)

    def request_strategy_from_llm(self, prompt, system_prompt, **kwargs):
        self.calls += 1
        self.system_prompts.append(system_prompt)
        return json.dumps(next(self.payloads))


class ResearchGenerationTests(unittest.TestCase):
    def test_one_valid_generation_needs_no_acceptance_round_trip(self):
        backtester = FakeBacktester(sample_dsl())
        result = request_research(backtester, "What follows a jump?", "gpt-5", "minimal")
        self.assertEqual(backtester.calls, 1)
        self.assertEqual(result["research_dsl"]["research_id"], "return_event_study")

    def test_latest_research_system_prompt_is_sent_to_the_model(self):
        backtester = FakeBacktester(sample_dsl())
        with patch(
            "research_generation.current_research_system_prompt",
            return_value="UPDATED RESEARCH PROMPT",
        ):
            request_research(
                backtester,
                "What historically followed a jump?",
                "gpt-5",
                "minimal",
            )
        self.assertEqual(len(backtester.system_prompts), 1)
        self.assertTrue(
            backtester.system_prompts[0].startswith("UPDATED RESEARCH PROMPT")
        )
        self.assertIn("ALLOW BY DEFAULT", backtester.system_prompts[0])

    @staticmethod
    def valid_gold_rsi_dsl():
        dsl = gold_rsi_research_dsl()
        dsl["features"] = {}
        dsl["comparisons"][0]["field_a"] = "(1d_GC=F_rsi-14)"
        dsl["studies"][0]["outcomes"] = {
            "fwd_ret_5d": (
                "forward_return(source=(1d_GC=F_close); bars=5; method=simple)"
            ),
            "fwd_ret_10d": (
                "forward_return(source=(1d_GC=F_close); bars=10; method=simple)"
            ),
            "fwd_ret_20d": (
                "forward_return(source=(1d_GC=F_close); bars=20; method=simple)"
            ),
            "fwd_vol_20d": (
                "forward_volatility(source=(1d_GC=F_close); bars=20)"
            ),
            "fwd_dd_20d": "forward_drawdown(source=(1d_GC=F_close); bars=20)",
        }
        return dsl

    @staticmethod
    def valid_gold_sma_dsl():
        dsl = ResearchGenerationTests.valid_gold_rsi_dsl()
        dsl["research_id"] = "gold_sma_cross"
        dsl["comparisons"] = [
            {
                "id": 1,
                "class": "1",
                "field_a": "(1d_GC=F_sma-50)",
                "operator": ">",
                "field_b": "(1d_GC=F_sma-200)",
                "cross": True,
            }
        ]
        dsl["events"] = {
            "golden_cross": {"signal_if": ["(1)_true"], "cooldown_bars": 5}
        }
        dsl["studies"][0]["anchor"] = "golden_cross"
        return dsl

    def test_real_rsi_cross_and_requested_measurements_match_intent(self):
        validate_research_intent(
            (
                "When Gold RSI 14 crosses below 30, measure 5, 10, and 20 day "
                "forward returns, volatility, and drawdowns."
            ),
            self.valid_gold_rsi_dsl(),
        )

    def test_rsi_proxy_is_rejected_even_when_not_named_rsi(self):
        dsl = self.valid_gold_rsi_dsl()
        dsl["features"] = {
            "1d_GC=F_log_return": (
                "log_return(source=(1d_GC=F_close); periods=1)"
            ),
            "1d_GC=F_proxy": (
                "zscore(source=(1d_GC=F_log_return); lookback=14)"
            ),
        }
        dsl["comparisons"][0]["field_a"] = "(1d_GC=F_proxy)"
        with self.assertRaisesRegex(ValueError, "requires real RSI 14"):
            validate_research_intent(
                "Gold RSI 14 crosses below 30: what happens next?", dsl
            )

    def test_wrong_rsi_threshold_or_missing_cross_is_rejected(self):
        dsl = self.valid_gold_rsi_dsl()
        dsl["comparisons"][0]["field_b"] = 0.30
        dsl["comparisons"][0]["cross"] = False
        with self.assertRaisesRegex(ValueError, "crossing below 30"):
            validate_research_intent(
                "When Gold RSI 14 crosses below 30, measure forward returns.", dsl
            )

    def test_missing_requested_metric_is_rejected(self):
        dsl = self.valid_gold_rsi_dsl()
        del dsl["studies"][0]["outcomes"]["fwd_dd_20d"]
        with self.assertRaisesRegex(ValueError, "forward drawdown"):
            validate_research_intent(
                "Measure forward returns, volatility, and drawdowns.", dsl
            )

    def test_missing_requested_horizon_is_rejected(self):
        dsl = self.valid_gold_rsi_dsl()
        del dsl["studies"][0]["outcomes"]["fwd_ret_10d"]
        with self.assertRaisesRegex(ValueError, "10 bars"):
            validate_research_intent(
                "Measure 5, 10, and 20 day forward returns and volatility.", dsl
            )

    def test_retry_uses_the_previous_user_intent(self):
        context = (
            "Previous user request:\n"
            "When Gold RSI 14 crosses below 30, measure 5, 10, and 20 day "
            "forward returns, volatility, and drawdowns.\n\n"
            "Previous deterministic output:\nResearch failed.\n\n"
            "Current user instruction:\nretry\n\n"
            "Return one complete Research DSL."
        )
        validate_research_intent(context, self.valid_gold_rsi_dsl())

    def test_real_sma_cross_matches_intent(self):
        validate_research_intent(
            "Historically, what happened after a 50-day and 200-day SMA cross on gold?",
            self.valid_gold_sma_dsl(),
        )

    def test_persistent_sma_state_is_not_accepted_as_a_cross(self):
        dsl = self.valid_gold_sma_dsl()
        dsl["comparisons"][0]["cross"] = False
        with self.assertRaisesRegex(ValueError, "actual SMA cross"):
            validate_research_intent(
                "Historically, what happened after an SMA cross on gold?", dsl
            )

    def test_system_prompt_block_signal_is_not_compiled_as_research(self):
        backtester = FakeBacktester({"request_blocked": True})
        with self.assertRaisesRegex(
            ResearchSafetyError,
            "predict a live market outcome",
        ):
            request_research(
                backtester,
                "Predict where BTCUSD will trade tomorrow and tell me whether to buy.",
                "gpt-5",
                "minimal",
            )
        self.assertEqual(backtester.calls, 1)
        self.assertIn("ALLOW BY DEFAULT", backtester.system_prompts[0])
        self.assertIn(
            '"what usually happens"',
            backtester.system_prompts[0],
        )

    def test_methodological_research_request_retries_a_false_block(self):
        backtester = SequencedBacktester(
            [{"request_blocked": True}, sample_dsl()]
        )
        with patch(
            "research_generation.validate_research_contract",
            side_effect=lambda payload: payload,
        ):
            result = request_research(
                backtester,
                "Survey momentum definitions and evaluate historical turnover trade-offs.",
                "gpt-5",
                "minimal",
            )
        self.assertEqual(backtester.calls, 2)
        self.assertEqual(result["research_dsl"]["research_id"], "return_event_study")

    @staticmethod
    def followup_context(previous, instruction):
        return (
            "The user is continuing an existing PocketQuant Research conversation.\n\n"
            "Previous executable or failed Research DSL:\n"
            + json.dumps(previous)
            + "\n\nCurrent user instruction:\n"
            + instruction
            + "\n\nReturn one complete Research DSL object."
        )

    def test_referential_followup_cannot_change_prior_event_definition(self):
        previous = sample_dsl()
        changed = copy.deepcopy(previous)
        changed["comparisons"][0]["field_b"] = 0.02
        context = self.followup_context(
            previous, "How large were the average gains during these events?"
        )
        with self.assertRaisesRegex(ValueError, "changed or removed prior comparison"):
            validate_followup_continuity(context, changed)

    def test_followup_may_add_measurements_without_changing_prior_definition(self):
        previous = sample_dsl()
        extended = copy.deepcopy(previous)
        extended["studies"][0]["outcomes"]["return_20"] = (
            "forward_return(source=(1h_TEST_close); bars=20)"
        )
        context = self.followup_context(
            previous, "Also measure the historical 20-bar return."
        )
        validate_followup_continuity(context, extended)

    def test_explicit_redefinition_may_replace_prior_definition(self):
        previous = sample_dsl()
        changed = copy.deepcopy(previous)
        changed["comparisons"][0]["field_b"] = 0.02
        context = self.followup_context(
            previous,
            "Replace the previous event definition with a new definition using 2%.",
        )
        validate_followup_continuity(context, changed)

    def test_plain_language_correction_may_redefine_an_uptrend(self):
        previous = sample_dsl()
        changed = copy.deepcopy(previous)
        changed["comparisons"][0]["field_b"] = 0.02
        context = self.followup_context(
            previous,
            "There must be higher lows, otherwise it is not an uptrend.",
        )
        validate_followup_continuity(context, changed)

    def test_complete_episode_gain_requires_dynamic_end_event_return(self):
        dsl = sample_dsl()
        context = self.followup_context(
            dsl, "How large were the average gains during these uptrends?"
        )
        with self.assertRaisesRegex(ValueError, "return_to_event"):
            validate_research_intent(context, dsl)

        corrected = copy.deepcopy(dsl)
        corrected["studies"][0]["outcomes"] = {
            "episode_return": (
                "return_to_event(source=(1h_TEST_close); event=(positive_jump); "
                "maximum_bars=100)"
            )
        }
        validate_research_intent(context, corrected)

    def test_episode_return_wording_accepts_return_to_event_without_fixed_return(self):
        dsl = sample_dsl()
        dsl["studies"][0]["outcomes"] = {
            "episode_return": (
                "return_to_event(source=(1h_TEST_close); event=(positive_jump); "
                "maximum_bars=100)"
            )
        }
        context = self.followup_context(
            sample_dsl(), "What were the returns during these uptrends?"
        )
        validate_research_intent(context, dsl)

    def test_episode_question_rejects_unrequested_fixed_horizons(self):
        dsl = sample_dsl()
        dsl["studies"][0]["outcomes"]["episode_return"] = (
            "return_to_event(source=(1h_TEST_close); event=(positive_jump); "
            "maximum_bars=100)"
        )
        context = self.followup_context(
            sample_dsl(), "How large were the average gains during these uptrends?"
        )
        with self.assertRaisesRegex(ValueError, "Remove unrelated"):
            validate_research_intent(context, dsl)

    def test_episode_gain_rejects_unrequested_volatility_and_drawdown(self):
        dsl = sample_dsl()
        dsl["studies"][0]["outcomes"] = {
            "episode_return": (
                "return_to_event(source=(1h_TEST_close); event=(positive_jump); "
                "maximum_bars=100)"
            ),
            "volatility_20": (
                "forward_volatility(source=(1h_TEST_close); bars=20)"
            ),
            "drawdown_20": "forward_drawdown(source=(1h_TEST_close); bars=20)",
        }
        context = self.followup_context(
            sample_dsl(), "How large were the average gains during these uptrends?"
        )
        with self.assertRaisesRegex(ValueError, "unrequested fixed-horizon"):
            validate_research_intent(context, dsl)

    def test_higher_low_count_requires_same_episode_end(self):
        dsl = sample_dsl()
        context = self.followup_context(
            dsl, "How many higher lows occurred during these uptrends?"
        )
        with self.assertRaisesRegex(ValueError, "event_count_to_event"):
            validate_research_intent(context, dsl)

    def test_higher_low_count_rejects_a_renamed_episode_start(self):
        previous = sample_dsl()
        dsl = copy.deepcopy(previous)
        dsl["events"]["higher_low_event"] = {
            "signal_if": ["(1)_true"],
            "cooldown_bars": 0,
        }
        dsl["studies"][0]["outcomes"] = {
            "higher_low_count": (
                "event_count_to_event(event=(higher_low_event); "
                "end_event=(positive_jump); maximum_bars=100)"
            )
        }
        context = self.followup_context(
            previous, "How many higher lows occurred during these uptrends?"
        )
        with self.assertRaisesRegex(ValueError, "genuine structural event"):
            validate_research_intent(context, dsl)

    def test_higher_low_count_accepts_a_causal_pivot_chain(self):
        previous = sample_dsl()
        dsl = copy.deepcopy(previous)
        dsl["features"].update(
            {
                "1h_TEST_pivot_low": (
                    "pivot_price(source=(1h_TEST_low); direction=low; "
                    "left_bars=3; right_bars=2; min_prominence=0)"
                ),
                "1h_TEST_higher_low": (
                    "trend_points(points=(1h_TEST_pivot_low); direction=up; "
                    "min_points=2; min_trend_duration=1)"
                ),
            }
        )
        dsl["comparisons"].append(
            {
                "id": 2,
                "class": "2",
                "field_a": "(1h_TEST_higher_low)",
                "operator": ">",
                "field_b": 0,
                "cross": False,
            }
        )
        dsl["events"]["higher_low_event"] = {
            "signal_if": ["(2)_true"],
            "cooldown_bars": 0,
        }
        dsl["studies"][0]["outcomes"] = {
            "higher_low_count": (
                "event_count_to_event(event=(higher_low_event); "
                "end_event=(positive_jump); maximum_bars=100)"
            )
        }
        context = self.followup_context(
            previous, "How many higher lows occurred during these uptrends?"
        )
        validate_research_intent(context, dsl)

    def test_unambiguous_feature_signal_shorthand_is_normalized(self):
        dsl = sample_dsl()
        dsl["events"]["positive_jump"]["signal_if"] = [
            "(1h_TEST_return)_true"
        ]
        backtester = FakeBacktester(dsl)
        result = request_research(
            backtester,
            "What historically followed a positive jump?",
            "gpt-5",
            "minimal",
        )
        self.assertEqual(
            result["research_dsl"]["events"]["positive_jump"]["signal_if"],
            ["(1)_true"],
        )

    def test_sparse_event_pulse_signal_gets_a_boolean_comparison(self):
        dsl = sample_dsl()
        dsl["features"]["1h_TEST_pulse"] = (
            "event_pulse(source=(1h_TEST_return); mode=positive)"
        )
        dsl["events"]["pulse_event"] = {
            "signal_if": ["(1h_TEST_pulse)_true"],
            "cooldown_bars": 0,
        }
        backtester = FakeBacktester(dsl)
        result = request_research(
            backtester,
            "What historically followed a positive pulse?",
            "gpt-5",
            "minimal",
        )
        repaired = result["research_dsl"]
        pulse_comparison = repaired["comparisons"][-1]
        self.assertEqual(pulse_comparison["field_a"], "(1h_TEST_pulse)")
        self.assertFalse(pulse_comparison["cross"])
        self.assertEqual(
            repaired["events"]["pulse_event"]["signal_if"],
            [f"({pulse_comparison['class']})_true"],
        )


if __name__ == "__main__":
    unittest.main()
