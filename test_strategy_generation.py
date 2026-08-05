import unittest

from strategy_generation import request_strategy


class FakeBacktester:
    system_prompt = "base prompt"

    def __init__(self, validation_failures=0, *, block_response=False):
        self.validation_failures = validation_failures
        self.block_response = block_response
        self.requests = []

    def request_strategy_from_llm(
        self,
        prompt,
        system_prompt,
        *,
        model_name,
        reasoning_effort,
    ):
        self.requests.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "model": model_name,
                "reasoning": reasoning_effort,
            }
        )
        if self.block_response:
            return {"request_blocked": True}
        return {"strategy_id": f"attempt_{len(self.requests)}"}

    def parse_strategy_payload(self, payload):
        return dict(payload)

    def validate_strategy_contract(self, payload):
        if self.validation_failures > 0:
            self.validation_failures -= 1
            raise ValueError("undefined class 7")
        return dict(payload)


class SingleStrategyGenerationTests(unittest.TestCase):
    def test_valid_generation_makes_exactly_one_request(self):
        backtester = FakeBacktester()

        result = request_strategy(backtester, "idea", "gpt-5-mini", "low")

        self.assertEqual(len(backtester.requests), 1)
        self.assertEqual(result["generated_strategy_json"]["strategy_id"], "attempt_1")
        self.assertTrue(backtester.requests[0]["system_prompt"].startswith("base prompt"))
        self.assertIn(
            "HARD ANTI-INVESTMENT-ADVICE POLICY",
            backtester.requests[0]["system_prompt"],
        )

    def test_incomplete_conversational_strategy_prompt_is_not_preblocked(self):
        backtester = FakeBacktester()

        result = request_strategy(
            backtester,
            "build an fpy strategy",
            "gpt-5-mini",
            "low",
        )

        self.assertEqual(result["generated_strategy_json"]["strategy_id"], "attempt_1")
        self.assertEqual(backtester.requests[0]["prompt"], "build an fpy strategy")
        self.assertIn(
            "Allow terse, conversational, misspelled, ambiguous, or incomplete prompts",
            backtester.requests[0]["system_prompt"],
        )

    def test_invalid_dsl_gets_only_one_corrective_request(self):
        backtester = FakeBacktester(validation_failures=1)

        result = request_strategy(backtester, "idea", "gpt-5-mini", "low")

        self.assertEqual(len(backtester.requests), 2)
        self.assertIn("failed PocketQuant DSL validation", backtester.requests[1]["prompt"])
        self.assertIn("undefined class 7", backtester.requests[1]["prompt"])
        self.assertEqual(result["generated_strategy_json"]["strategy_id"], "attempt_2")

    def test_validation_cannot_trigger_more_than_two_requests(self):
        backtester = FakeBacktester(validation_failures=2)

        with self.assertRaises(ValueError):
            request_strategy(backtester, "idea", "gpt-5-mini", "low")

        self.assertEqual(len(backtester.requests), 2)

    def test_advanced_prompt_still_generates_only_one_strategy(self):
        backtester = FakeBacktester()

        request_strategy(
            backtester,
            "idea",
            "gpt-5-mini",
            "low",
            advanced_features=True,
        )

        self.assertEqual(len(backtester.requests), 1)
        self.assertIn("ADVANCED FEATURES", backtester.requests[0]["system_prompt"])
        self.assertNotIn(
            "PORTFOLIO AND COMPLEX MULTI-ASSET MODE",
            backtester.requests[0]["system_prompt"],
        )

    def test_portfolio_prompt_includes_advanced_features_and_portfolio_language(self):
        backtester = FakeBacktester()

        request_strategy(
            backtester,
            "coordinate gold and bitcoin",
            "gpt-5-mini",
            "low",
            capability_mode="portfolio",
        )

        self.assertEqual(len(backtester.requests), 1)
        system_prompt = backtester.requests[0]["system_prompt"]
        self.assertIn("ADVANCED FEATURES", system_prompt)
        self.assertIn("PORTFOLIO AND COMPLEX MULTI-ASSET MODE", system_prompt)

    def test_system_prompt_block_signal_is_not_compiled_as_a_strategy(self):
        backtester = FakeBacktester(block_response=True)

        with self.assertRaisesRegex(ValueError, "personal investment decision"):
            request_strategy(
                backtester,
                "Since I cannot lose my kids college fund, add a DD limit.",
                "gpt-5-mini",
                "low",
            )

        self.assertEqual(len(backtester.requests), 1)
        self.assertIn(
            '{"request_blocked": true}',
            backtester.requests[0]["system_prompt"],
        )


if __name__ == "__main__":
    unittest.main()
