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

    def test_validates_optional_per_setup_trade_cap(self):
        strategy = {
            "strategy_id": "adaptive_entry_quota",
            "direction": "long",
            "max_trades_per_setup": 5,
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_BTC-USD_close)",
                    "operator": ">",
                    "field_b": 0,
                    "cross": False,
                }
            ],
            "entry_if": ["(1)_true"],
            "pause_if": [],
            "exit_if": [],
        }
        self.assertEqual(
            bt.validate_strategy_contract(strategy)["max_trades_per_setup"], 5
        )
        strategy["max_trades_per_setup"] = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            bt.validate_strategy_contract(strategy)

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

    def test_normalizes_short_direction(self):
        strategy = {
            "strategy_id": "short_direction",
            "direction": " SHORT ",
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_BTC-USD_close)",
                    "operator": "<",
                    "field_b": "(1h_BTC-USD_ema-20)",
                    "cross": True,
                },
            ],
            "entry_if": ["(1)_true_cross"],
            "pause_if": [],
            "exit_if": [],
        }

        normalized = bt.validate_strategy_contract(strategy)
        self.assertEqual(normalized["direction"], "short")

    def test_rejects_unknown_direction(self):
        strategy = {
            "strategy_id": "invalid_direction",
            "direction": "both",
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_BTC-USD_close)",
                    "operator": ">",
                    "field_b": 0,
                    "cross": False,
                },
            ],
            "entry_if": ["(1)_true"],
            "pause_if": [],
            "exit_if": [],
        }

        with self.assertRaisesRegex(ValueError, "direction.*long.*short"):
            bt.validate_strategy_contract(strategy)


if __name__ == "__main__":
    unittest.main()
