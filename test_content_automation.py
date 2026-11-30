from __future__ import annotations

from datetime import date
import tempfile
from pathlib import Path
import unittest

import pandas as pd

from content_automation.backtest_runner import BacktestArtifact, assert_publishable, compute_metrics
from content_automation.carousel import ensure_caption_hashtags
from content_automation.storage import LocalArtifactStore, daily_prefix
from content_automation.strategy_generator import deterministic_mode


class ContentAutomationTests(unittest.TestCase):
    def test_daily_mode_is_deterministic(self):
        run_date = date(2026, 8, 10)
        self.assertEqual(deterministic_mode(run_date), deterministic_mode(run_date))

    def test_metrics_are_derived_from_engine_outputs(self):
        trades = pd.DataFrame({"pnl_net_approx": [100.0, -50.0]})
        curve = pd.DataFrame({"equity": [10_000.0, 10_100.0, 10_050.0]})
        metrics = compute_metrics(trades, curve)
        self.assertEqual(metrics["total_trades"], 2)
        self.assertEqual(metrics["win_rate_pct"], 50.0)
        self.assertAlmostEqual(metrics["total_return_pct"], 0.5)

    def test_zero_trade_result_is_not_publishable(self):
        artifact = BacktestArtifact(
            strategy={},
            results_df=pd.DataFrame(),
            market_df=pd.DataFrame({"x": [1]}, index=pd.date_range("2025-01-01", periods=1)),
            trades_df=pd.DataFrame(),
            curve_df=pd.DataFrame({"equity": [10_000.0]}),
            metrics={"total_trades": 0},
        )
        with self.assertRaisesRegex(ValueError, "no closed trades"):
            assert_publishable(artifact)

    def test_local_manifest_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalArtifactStore(tmp)
            key = f"{daily_prefix('daily', date(2026, 8, 10))}/manifest.json"
            store.put_json(key, {"status": "ready"})
            self.assertTrue(store.exists(key))
            self.assertEqual(store.get_json(key)["status"], "ready")

    def test_caption_always_ends_with_relevant_hashtags(self):
        caption = ensure_caption_hashtags(
            "A neutral historical result.\n\n#Bitcoin",
            strategy_text="BTCUSD RSI strategy",
        )
        final_line = caption.splitlines()[-1]
        tags = final_line.split()
        self.assertGreaterEqual(len(tags), 5)
        self.assertLessEqual(len(tags), 8)
        self.assertIn("#PocketQuant", tags)
        self.assertIn("#Backtesting", tags)
        self.assertIn("#Bitcoin", tags)
        self.assertIn("#RSI", tags)


if __name__ == "__main__":
    unittest.main()
