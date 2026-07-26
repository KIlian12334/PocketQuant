import inspect
import json
import unittest

from research_engine import run_research
from research_explanation import (
    build_narration_input,
    narration_markdown,
    request_research_explanation,
    validate_narration,
)
from test_research_engine import sample_dsl, sample_market_data


VALID_NARRATION = {
    "summary": (
        "After the hourly positive-return threshold crossing, TEST had a median "
        "five-bar return of 2.10% versus 0.40% on baseline dates in a very small "
        "historical sample of seven events."
    )
}


class FakeBacktester:
    def __init__(self):
        self.calls = []

    def request_strategy_from_llm(self, user_text, system_text, **settings):
        self.calls.append((user_text, system_text, settings))
        return json.dumps(VALID_NARRATION)

    @staticmethod
    def parse_strategy_payload(value):
        return json.loads(value)


class ResearchExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_research(sample_dsl(), market_data=sample_market_data())

    def test_function_cannot_receive_original_prompt(self):
        parameters = inspect.signature(request_research_explanation).parameters
        self.assertNotIn("prompt", parameters)
        self.assertNotIn("user_prompt", parameters)

    def test_narration_payload_removes_model_authored_question_and_title(self):
        payload = build_narration_input(self.result)
        self.assertNotIn(self.result.research["question"], payload)
        self.assertNotIn(self.result.research["title"], payload)
        self.assertNotIn(self.result.research["research_id"], payload)
        self.assertIn("executable_research_dsl", payload)
        self.assertIn("deterministic_engine_result", payload)

    def test_narrator_makes_exactly_one_api_call(self):
        backtester = FakeBacktester()
        narration = request_research_explanation(backtester, self.result)
        self.assertEqual(len(backtester.calls), 1)
        self.assertEqual(narration, VALID_NARRATION)
        user_payload, system_prompt, settings = backtester.calls[0]
        self.assertEqual(settings["model_name"], "gpt-5-mini")
        self.assertEqual(settings["reasoning_effort"], "minimal")
        self.assertNotIn(self.result.research["question"], user_payload)
        self.assertIn("event-conditioned mean", system_prompt)
        self.assertIn("baseline mean", system_prompt)
        self.assertIn("percentage points", system_prompt)

    def test_markdown_is_exactly_one_plain_sentence(self):
        rendered = narration_markdown(VALID_NARRATION)
        lines = rendered.splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(rendered.startswith("After the hourly"))
        self.assertTrue(rendered.endswith("."))
        self.assertNotIn("DSL", rendered)

    def test_complex_answer_can_use_one_long_semicolon_sentence(self):
        complex_narration = {
            "summary": (
                "After the cross-asset event, AAPL returns were lower over five days; "
                "volatility was higher over twenty days; drawdowns were deeper over "
                "sixty days in the historical sample."
            )
        }
        validated = validate_narration(complex_narration)
        rendered = narration_markdown(validated)
        self.assertEqual(len(rendered.splitlines()), 1)
        self.assertEqual(rendered.count(";"), 2)

    def test_predictive_narration_is_rejected_before_display(self):
        unsafe = {"summary": "Gold is likely to rise after the next event."}
        with self.assertRaisesRegex(ValueError, "predictive or advisory"):
            validate_narration(unsafe)

    def test_advisory_narration_is_rejected_before_display(self):
        unsafe = {"summary": "Investors should buy gold after this signal."}
        with self.assertRaisesRegex(ValueError, "predictive or advisory"):
            validate_narration(unsafe)

    def test_second_sentence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly one sentence"):
            validate_narration(
                {"summary": "Gold returns were lower. Volatility was higher."}
            )


if __name__ == "__main__":
    unittest.main()
