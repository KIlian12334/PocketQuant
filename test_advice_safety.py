import unittest

import dsl_editor_assistant
from advice_safety import (
    ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
    COMPLIANCE_BLOCK_MESSAGE,
    InvestmentAdviceSafetyError,
    is_model_block_response,
    raise_if_model_blocked,
    with_anti_advice_system_policy,
)
from research_system_prompt import RESEARCH_SYSTEM_PROMPT


class AdviceSafetyTests(unittest.TestCase):
    def test_policy_uses_semantic_classification_instead_of_phrase_rules(self):
        self.assertIn("semantic decision", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn("do not rely on a fixed list", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn("keywords and do not let rewording", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn(
            "ALLOW BY DEFAULT",
            ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
        )
        self.assertIn(
            "build an fvg strategy",
            ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
        )
        self.assertIn(
            "Ambiguity is never a safety violation",
            ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
        )
        self.assertIn("does not have to write in past", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)

    def test_policy_covers_personalisation_and_structured_refusal(self):
        self.assertIn("tailored to personal financial circumstances", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn("personal financial circumstances", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn(
            '{"request_blocked": true}',
            ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
        )
        self.assertIn(
            "Past performance does not guarantee future results",
            ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
        )

    def test_model_block_signal_raises_the_shared_compliance_message(self):
        self.assertTrue(is_model_block_response({"request_blocked": True}))
        self.assertFalse(is_model_block_response({"request_blocked": False}))
        with self.assertRaises(InvestmentAdviceSafetyError) as raised:
            raise_if_model_blocked({"request_blocked": True})
        self.assertEqual(str(raised.exception), COMPLIANCE_BLOCK_MESSAGE)

    def test_dsl_copilot_maps_model_refusal_to_a_non_editing_response(self):
        response = dsl_editor_assistant._normalize_editor_assistant_response(
            {"request_blocked": True}
        )
        self.assertFalse(response["should_apply"])
        self.assertEqual(response["edit_mode"], "none")
        self.assertEqual(response["reply_markdown"], COMPLIANCE_BLOCK_MESSAGE)

    def test_all_agent_prompts_include_the_same_policy(self):
        self.assertIn(
            "HARD ANTI-INVESTMENT-ADVICE POLICY",
            dsl_editor_assistant.DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT,
        )
        self.assertIn(
            "HARD ANTI-INVESTMENT-ADVICE POLICY",
            RESEARCH_SYSTEM_PROMPT,
        )
        self.assertIn(
            '"what usually happens"',
            RESEARCH_SYSTEM_PROMPT,
        )
        self.assertIn("Do not require the word", RESEARCH_SYSTEM_PROMPT)
        wrapped = with_anti_advice_system_policy("base")
        self.assertEqual(wrapped.count(ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY), 1)
        self.assertEqual(
            with_anti_advice_system_policy(wrapped),
            wrapped,
        )


if __name__ == "__main__":
    unittest.main()
