import unittest

import backtester_v5 as bt


class StrategyContractValidationTests(unittest.TestCase):
    def test_rejects_comparison_ids_used_as_undefined_classes(self):
        strategy = {
            "strategy_id": "invalid_class_references",
            "direction": "long",
            "comparisons": [
                {
                    "id": 7,
                    "class": "5",
                    "field_a": "(1h_BTC-USD_close)",
                    "operator": "<=",
                    "field_b": "(1h_BTC-USD_ema-21)",
                    "cross": False,
                },
                {
                    "id": 8,
                    "class": "6",
                    "field_a": "(1h_BTC-USD_rsi-14)",
                    "operator": "<=",
                    "field_b": 45,
                    "cross": False,
                },
            ],
            "entry_if": ["(5)_true"],
            "pause_if": [],
            "exit_if": ["(7, 8)_true"],
        }

        with self.assertRaisesRegex(ValueError, "undefined class\\(es\\) 7, 8"):
            bt.validate_strategy_contract(strategy)

    def test_accepts_defined_action_classes(self):
        strategy = {
            "strategy_id": "valid_classes",
            "direction": "long",
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_BTC-USD_ema-9)",
                    "operator": ">",
                    "field_b": "(1h_BTC-USD_ema-21)",
                    "cross": True,
                },
                {
                    "id": 2,
                    "class": "2",
                    "field_a": "(1h_BTC-USD_rsi-14)",
                    "operator": "<=",
                    "field_b": 45,
                    "cross": False,
                },
            ],
            "entry_if": ["(1)_true"],
            "pause_if": [],
            "exit_if": ["(2)_true"],
        }

        self.assertEqual(bt.validate_strategy_contract(strategy), strategy)

    def test_normalizes_gold_and_crypto_asset_aliases(self):
        strategy = {
            "strategy_id": "asset_aliases",
            "direction": "long",
            "execution_price_col": "1h_XAUUSD_close",
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_XAU-USD_close)",
                    "operator": ">",
                    "field_b": "(1h_XAU/USD_ema-20)",
                    "cross": True,
                },
                {
                    "id": 2,
                    "class": "2",
                    "field_a": "(1h_BTCUSD_close)",
                    "operator": ">",
                    "field_b": "(1h_ETHUSD_close)",
                    "cross": False,
                },
            ],
            "entry_if": [["(1)_true", "(2)_true"]],
            "pause_if": [],
            "exit_if": [],
            "active_conditions": {
                "buy_if_all": ["(1h_XAUUSD_close) <= rt_avg_entry_price - 5"],
            },
        }

        normalized = bt.validate_strategy_contract(strategy)
        self.assertEqual(normalized["execution_price_col"], "1h_GC=F_close")
        self.assertEqual(normalized["comparisons"][0]["field_a"], "(1h_GC=F_close)")
        self.assertEqual(normalized["comparisons"][0]["field_b"], "(1h_GC=F_ema-20)")
        self.assertEqual(normalized["comparisons"][1]["field_a"], "(1h_BTC-USD_close)")
        self.assertEqual(normalized["comparisons"][1]["field_b"], "(1h_ETH-USD_close)")
        self.assertEqual(
            normalized["active_conditions"]["buy_if_all"][0],
            "(1h_GC=F_close) <= rt_avg_entry_price - 5",
        )


if __name__ == "__main__":
    unittest.main()
