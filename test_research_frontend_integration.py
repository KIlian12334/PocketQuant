from pathlib import Path
import unittest


class ResearchFrontendIntegrationTests(unittest.TestCase):
    def test_research_is_a_dedicated_workspace(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn('"Research"', source)
        self.assertIn("render_research_workspace()", source)
        self.assertIn("Research DSL · exact definition", source)
        self.assertIn("Deterministic statistical audit", source)
        self.assertIn("request_research_explanation(backtester, result)", source)
        self.assertIn("build_research_followup_prompt(", source)
        self.assertIn("run_research_with_repair(", source)
        self.assertIn("except ResearchSafetyError", source)
        self.assertIn("Historical research only", source)

    def test_research_engine_never_calls_trade_simulation(self):
        source = Path("research_engine.py").read_text(encoding="utf-8")
        self.assertNotIn("run_backtest(", source)
        self.assertNotIn("simulate_trades(", source)
        self.assertNotIn("run_strategy_backtest(", source)


if __name__ == "__main__":
    unittest.main()
