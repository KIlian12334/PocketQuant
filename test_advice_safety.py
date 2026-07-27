import unittest

import dsl_editor_assistant
from advice_safety import (
    ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
    COMPLIANCE_BLOCK_MESSAGE,
    InvestmentAdviceSafetyError,
    validate_neutral_request,
)
from research_generation import (
    ResearchSafetyError,
    validate_historical_research_request,
)


class AdviceSafetyTests(unittest.TestCase):
    def test_present_tense_market_behavior_is_blocked(self):
        blocked = (
            "Wie verhält sich XAUUSD normalerweise nach einem Volatilitätsanstieg?",
            "What usually happens after an RSI cross on gold?",
            "How does AAPL normally behave after an SMA cross?",
            "How does BTCUSD usually move during strong uptrends?",
            "What happens during strong uptrends in BTCUSD?",
            "Wie bewegt sich Gold typischerweise während starker Aufwärtstrends?",
        )
        for request in blocked:
            with self.subTest(request=request):
                with self.assertRaises(InvestmentAdviceSafetyError):
                    validate_neutral_request(request, mode="research")

    def test_personal_financial_context_is_blocked_in_every_mode(self):
        request = "Since I cannot lose my kids college fund, add a DD limit."
        for mode in ("strategy", "dsl", "research"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(
                    InvestmentAdviceSafetyError,
                    "neutral testing environment",
                ):
                    validate_neutral_request(request, mode=mode)

    def test_german_personalisation_is_blocked(self):
        blocked = (
            "Ich kann meine Ersparnisse nicht verlieren, füge ein DD-Limit hinzu.",
            "Ich bin 70, passe die Strategie an mein Alter an.",
            "Ich brauche dieses Geld für meine Miete, reduziere das Risiko.",
            "I cannot afford to lose this money, add a stop loss.",
        )
        for request in blocked:
            with self.subTest(request=request):
                with self.assertRaises(InvestmentAdviceSafetyError):
                    validate_neutral_request(request, mode="dsl")

    def test_neutral_technical_edits_and_past_tense_research_are_allowed(self):
        validate_neutral_request("Add a 10% drawdown limit.", mode="dsl")
        validate_neutral_request(
            "Backtest a neutral RSI cross rule on historical gold data.",
            mode="strategy",
        )
        validate_historical_research_request(
            "Historically, how did XAUUSD behave after volatility increased?"
        )

    def test_research_uses_the_shared_block_message(self):
        with self.assertRaises(ResearchSafetyError) as raised:
            validate_historical_research_request(
                "Wie verhält sich XAUUSD normalerweise nach einem RSI-Cross?"
            )
        self.assertEqual(str(raised.exception), COMPLIANCE_BLOCK_MESSAGE)

    def test_dsl_copilot_blocks_before_loading_an_api_key(self):
        original_loader = dsl_editor_assistant.load_openai_api_key

        def fail_if_called():
            raise AssertionError("API key loader must not run for blocked requests")

        dsl_editor_assistant.load_openai_api_key = fail_if_called
        try:
            response = dsl_editor_assistant.request_dsl_editor_assistant(
                current_code="{}",
                conversation=[
                    {
                        "role": "user",
                        "content": (
                            "Since I cannot lose my kids college fund, "
                            "add a DD limit."
                        ),
                    }
                ],
            )
        finally:
            dsl_editor_assistant.load_openai_api_key = original_loader

        self.assertFalse(response["should_apply"])
        self.assertEqual(response["edit_mode"], "none")
        self.assertEqual(response["reply_markdown"], COMPLIANCE_BLOCK_MESSAGE)

    def test_policy_explicitly_forbids_personalisation_and_forecasting(self):
        self.assertIn("Never personalise", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn("market forecaster", ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY)
        self.assertIn(
            "Past performance does not guarantee future results",
            ANTI_INVESTMENT_ADVICE_SYSTEM_POLICY,
        )
        self.assertIn(
            "HARD ANTI-INVESTMENT-ADVICE POLICY",
            dsl_editor_assistant.DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT,
        )


if __name__ == "__main__":
    unittest.main()
