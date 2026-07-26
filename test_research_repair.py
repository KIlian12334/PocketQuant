import json
import unittest
from unittest.mock import patch

from research_chat_context import build_research_followup_prompt
from research_workflow import run_research_with_repair
from test_research_engine import sample_dsl


class RepairBacktester:
    def __init__(self, repaired_dsl):
        self.repaired_dsl = repaired_dsl
        self.calls = []

    def request_strategy_from_llm(self, prompt, system_prompt, **settings):
        self.calls.append((prompt, system_prompt, settings))
        return json.dumps(self.repaired_dsl)

    @staticmethod
    def parse_strategy_payload(value):
        return json.loads(value)


class ResearchRepairTests(unittest.TestCase):
    def test_retry_keeps_original_question_and_latest_failure(self):
        messages = [
            {
                "role": "user",
                "content": "When SPY RSI crosses below 30, measure forward returns.",
            },
            {
                "role": "assistant",
                "content": (
                    "Research failed. Technical detail: linear_transform requires "
                    "numerical input source."
                ),
            },
            {"role": "user", "content": "retry"},
            {
                "role": "assistant",
                "content": "Research failed. Event references undefined classes: 2.",
            },
        ]
        compiled_prompt = build_research_followup_prompt("retry", messages)
        self.assertIn("When SPY RSI crosses below 30", compiled_prompt)
        self.assertIn("undefined classes: 2", compiled_prompt)
        self.assertIn("repair the previous failure", compiled_prompt)

    def test_runtime_feature_failure_gets_one_repair_and_rerun(self):
        repaired_dsl = sample_dsl()
        backtester = RepairBacktester(repaired_dsl)
        generated = {
            "research_dsl": {
                **sample_dsl(),
                "features": {
                    "1h_TEST_broken": "linear_transform(multiplier=1; offset=0)"
                },
            }
        }
        runner_calls = []

        def runner(dsl):
            runner_calls.append(dsl)
            if len(runner_calls) == 1:
                raise ValueError(
                    "Research feature 1h_TEST_broken failed in linear_transform: "
                    "Feature requires numerical input source."
                )
            return "successful result"

        with patch(
            "research_generation.current_research_system_prompt",
            return_value="UPDATED RESEARCH REPAIR PROMPT",
        ):
            result, final_generation, repaired = run_research_with_repair(
                backtester,
                generated,
                "What follows a large positive return?",
                "gpt-5",
                "minimal",
                runner=runner,
            )
        self.assertEqual(result, "successful result")
        self.assertTrue(repaired)
        self.assertEqual(len(backtester.calls), 1)
        self.assertEqual(len(runner_calls), 2)
        self.assertEqual(final_generation["research_dsl"], repaired_dsl)
        repair_prompt = backtester.calls[0][0]
        self.assertEqual(
            backtester.calls[0][1],
            "UPDATED RESEARCH REPAIR PROMPT",
        )
        self.assertIn("requires numerical input source", repair_prompt)
        self.assertIn("linear_transform", repair_prompt)


if __name__ == "__main__":
    unittest.main()
