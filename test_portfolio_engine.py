import unittest

import numpy as np
import pandas as pd

import backtester_v5 as bt
from portfolio_engine import (
    compile_portfolio_signals,
    evaluate_portfolio_compiled_frame,
    is_portfolio_strategy,
    run_portfolio_backtest,
)


def _compile(frame, strategy):
    validated = bt.validate_strategy_contract(strategy)
    results = bt.strategy_to_results_df(validated)
    compiled = bt.append_numeric_fields_to_all_data(frame, results)
    compiled = bt.append_comparison_booleans(compiled, results)
    compiled = bt.append_class_booleans(compiled, results)
    compiled = bt.eval_actions(compiled, validated)
    compiled = compile_portfolio_signals(
        compiled,
        validated,
        eval_actions=bt.eval_actions,
    )
    return validated, compiled


class PortfolioEngineTests(unittest.TestCase):
    def test_legacy_strategy_does_not_activate_portfolio_engine(self):
        self.assertFalse(
            is_portfolio_strategy(
                {
                    "strategy_id": "legacy",
                    "direction": "long",
                    "comparisons": [],
                }
            )
        )

    def test_ten_gold_ladder_fills_gate_later_btc_target(self):
        index = pd.date_range("2025-01-01", periods=8, freq="h")
        gold = [110.0, 100.0, 98.0, 96.0, 94.0, 92.0, 90.0, 91.0]
        bitcoin = [200.0, 200.0, 201.0, 202.0, 203.0, 204.0, 205.0, 206.0]
        frame = pd.DataFrame(
            {
                "1h_GC=F_open": gold,
                "1h_GC=F_high": [value + 1 for value in gold],
                "1h_GC=F_low": [value - 1 for value in gold],
                "1h_GC=F_close": gold,
                "1h_BTC-USD_open": bitcoin,
                "1h_BTC-USD_high": [value + 1 for value in bitcoin],
                "1h_BTC-USD_low": [value - 1 for value in bitcoin],
                "1h_BTC-USD_close": bitcoin,
                "1h_GC=F_support_upper": 100.0,
                "1h_GC=F_support_lower": 90.0,
            },
            index=index,
        )
        strategy = {
            "strategy_id": "gold_ladder_then_btc",
            "direction": "long",
            "execution_price_col": "1h_GC=F_close",
            "comparisons": [
                {
                    "id": 1,
                    "class": "1",
                    "field_a": "(1h_GC=F_close)",
                    "operator": "<=",
                    "field_b": 100,
                    "cross": False,
                }
            ],
            "entry_if": ["(1)_true_cross"],
            "pause_if": [],
            "exit_if": [],
            "portfolio": {
                "markets": {
                    "gold": {"price_col": "1h_GC=F_close"},
                    "bitcoin": {"price_col": "1h_BTC-USD_close"},
                },
                "books": {
                    "gold_support": {"market": "gold"},
                    "btc_hedge": {"market": "bitcoin"},
                },
                "state_features": {
                    "gold_ladder_complete":
                        "order_group_complete(group=gold_support_ladder)"
                },
                "order_groups": {
                    "gold_support_ladder": {
                        "book": "gold_support",
                        "activate_if": ["(1)_true_cross"],
                        "template": {
                            "type": "price_ladder",
                            "upper": "(1h_GC=F_support_upper)",
                            "lower": "(1h_GC=F_support_lower)",
                            "orders": 10,
                            "spacing": "linear",
                            "side": "buy",
                            "size_each": {
                                "type": "activation_equity_pct",
                                "value": 2,
                            },
                        },
                    }
                },
                "order_rules": [
                    {
                        "id": "btc_after_gold_ladder",
                        "signal_if": [],
                        "state_if_all": ["(gold_ladder_complete) == 1"],
                        "trigger": "on_true_edge",
                        "submit": {
                            "book": "btc_hedge",
                            "action": "target_position",
                            "side": "long",
                            "size": {
                                "type": "portfolio_equity_pct",
                                "value": 10,
                            },
                            "order_type": "market",
                        },
                    }
                ],
            },
        }

        validated, compiled = _compile(frame, strategy)
        trades, _, state = run_portfolio_backtest(
            compiled,
            validated,
            return_state=True,
        )

        group = state["groups"]["gold_support_ladder"]
        self.assertEqual(len(group["order_ids"]), 10)
        self.assertEqual(len(group["filled_ids"]), 10)
        self.assertEqual(group["completed_i"], 6)
        btc_order = next(
            order for order in state["orders"]
            if order["source_id"] == "btc_after_gold_ladder"
        )
        self.assertEqual(btc_order["fill_i"], 7)
        self.assertGreater(btc_order["fill_i"], group["completed_i"])
        self.assertAlmostEqual(group["filled_notional"], 2_000.0, places=6)
        self.assertIn("btc_hedge", set(trades["book"]))

    def test_shadow_calibration_exposure_controls_dynamic_btc_allocation(self):
        index = pd.date_range("2025-01-01", periods=20, freq="h")
        gold = [110.0, 100.0] + [99.0] * 18
        bitcoin = [200.0] * 12 + [210.0] * 8
        frame = pd.DataFrame(
            {
                "1h_GC=F_open": gold,
                "1h_GC=F_high": [value + 1 for value in gold],
                "1h_GC=F_low": [value - 1 for value in gold],
                "1h_GC=F_close": gold,
                "1h_BTC-USD_open": bitcoin,
                "1h_BTC-USD_high": [value + 1 for value in bitcoin],
                "1h_BTC-USD_low": [value - 1 for value in bitcoin],
                "1h_BTC-USD_close": bitcoin,
            },
            index=index,
        )
        strategy = {
            "strategy_id": "adaptive_cross_asset_allocation",
            "direction": "long",
            "execution_price_col": "1h_GC=F_close",
            "comparisons": [
                {
                    "id": 1, "class": "1",
                    "field_a": "(1h_GC=F_close)", "operator": "<=",
                    "field_b": 100, "cross": False,
                },
                {
                    "id": 2, "class": "2",
                    "field_a": "(1h_BTC-USD_close)", "operator": ">",
                    "field_b": 205, "cross": False,
                },
            ],
            "entry_if": ["(1)_true_cross"],
            "pause_if": [],
            "exit_if": [],
            "portfolio": {
                "markets": {
                    "gold": {"price_col": "1h_GC=F_close"},
                    "bitcoin": {"price_col": "1h_BTC-USD_close"},
                },
                "books": {
                    "gold_core": {"market": "gold"},
                    "btc_momentum": {"market": "bitcoin"},
                },
                "state_features": {
                    "gold_calibration_exposure":
                        "calibration_exposure(book=gold_core; basis=time)",
                    "btc_allocation":
                        "multiply(source=(gold_calibration_exposure); factor=0.5; offset=0)",
                },
                "order_groups": {},
                "order_rules": [
                    {
                        "id": "gold_entry",
                        "signal_if": ["(1)_true_cross"],
                        "submit": {
                            "book": "gold_core",
                            "action": "target_position",
                            "side": "long",
                            "size": {"type": "portfolio_equity_pct", "value": 20},
                            "order_type": "market",
                        },
                    },
                    {
                        "id": "btc_entry",
                        "signal_if": ["(2)_true_cross"],
                        "state_if_all": ["(gold_calibration_exposure) >= 0.30"],
                        "submit": {
                            "book": "btc_momentum",
                            "action": "target_position",
                            "side": "long",
                            "size": {
                                "type": "state_equity_fraction",
                                "source": "(btc_allocation)",
                            },
                            "order_type": "market",
                        },
                    },
                ],
            },
        }

        validated, compiled = _compile(frame, strategy)
        result = evaluate_portfolio_compiled_frame(
            compiled,
            validated,
            lambda trades, curve: {
                "total_trades": len(trades),
                "final_equity": float(curve["equity"].iloc[-1]),
            },
            calibration_enabled=True,
            calibration_percent=50,
            test_window=(51, 100),
        )

        calibration_exposure = result["evaluation"]["calibration_stats"][
            "time_exposure"
        ]["gold_core"]
        self.assertAlmostEqual(calibration_exposure, 0.8, places=8)
        self.assertTrue(result["evaluation"]["portfolio_shadow_calibration"])
        self.assertEqual(set(result["trades_df"]["book"]), {"btc_momentum"})
        btc_trade = result["trades_df"].iloc[0]
        btc_notional = float(btc_trade.entry_price * btc_trade.qty)
        self.assertAlmostEqual(btc_notional, 4_000.0, places=6)
        self.assertTrue(
            (result["curve_df"]["state_gold_calibration_exposure"] == 0.8).all()
        )
        self.assertTrue(
            (result["curve_df"]["state_btc_allocation"] == 0.4).all()
        )

    def test_thirty_percent_exposure_times_one_point_five_targets_forty_five_percent(self):
        index = pd.date_range("2025-01-01", periods=4, freq="h")
        bitcoin = [200.0, 210.0, 211.0, 212.0]
        frame = pd.DataFrame(
            {
                "1h_GC=F_open": 100.0,
                "1h_GC=F_high": 101.0,
                "1h_GC=F_low": 99.0,
                "1h_GC=F_close": 100.0,
                "1h_BTC-USD_open": bitcoin,
                "1h_BTC-USD_high": [value + 1 for value in bitcoin],
                "1h_BTC-USD_low": [value - 1 for value in bitcoin],
                "1h_BTC-USD_close": bitcoin,
            },
            index=index,
        )
        strategy = {
            "strategy_id": "thirty_to_forty_five",
            "direction": "long",
            "execution_price_col": "1h_BTC-USD_close",
            "comparisons": [
                {
                    "id": 1, "class": "1",
                    "field_a": "(1h_BTC-USD_close)", "operator": ">",
                    "field_b": 205, "cross": False,
                }
            ],
            "entry_if": ["(1)_true_cross"],
            "pause_if": [],
            "exit_if": [],
            "portfolio": {
                "markets": {
                    "gold": {"price_col": "1h_GC=F_close"},
                    "bitcoin": {"price_col": "1h_BTC-USD_close"},
                },
                "books": {
                    "gold_core": {"market": "gold"},
                    "btc_momentum": {"market": "bitcoin"},
                },
                "state_features": {
                    "gold_calibration_exposure":
                        "calibration_exposure(book=gold_core; basis=time)",
                    "btc_allocation":
                        "multiply(source=(gold_calibration_exposure); factor=1.5; offset=0)",
                },
                "order_groups": {},
                "order_rules": [
                    {
                        "id": "btc_momentum_entry",
                        "signal_if": ["(1)_true_cross"],
                        "state_if_all": ["(gold_calibration_exposure) >= 0.30"],
                        "submit": {
                            "book": "btc_momentum",
                            "action": "target_position",
                            "side": "long",
                            "size": {
                                "type": "state_equity_fraction",
                                "source": "(btc_allocation)",
                            },
                            "order_type": "market",
                        },
                    }
                ],
            },
        }

        validated, compiled = _compile(frame, strategy)
        trades, curve = run_portfolio_backtest(
            compiled,
            validated,
            calibration_stats={"time_exposure": {"gold_core": 0.30}},
        )

        self.assertTrue(np.allclose(curve["state_btc_allocation"], 0.45))
        btc_trade = trades.loc[trades["book"] == "btc_momentum"].iloc[0]
        self.assertAlmostEqual(
            float(btc_trade.entry_price * btc_trade.qty),
            4_500.0,
            places=6,
        )

    def test_portfolio_book_can_hold_an_independent_short_target(self):
        index = pd.date_range("2025-01-01", periods=4, freq="h")
        bitcoin = [200.0, 190.0, 180.0, 170.0]
        frame = pd.DataFrame(
            {
                "1h_BTC-USD_open": bitcoin,
                "1h_BTC-USD_high": [value + 1 for value in bitcoin],
                "1h_BTC-USD_low": [value - 1 for value in bitcoin],
                "1h_BTC-USD_close": bitcoin,
            },
            index=index,
        )
        strategy = {
            "strategy_id": "portfolio_short_book",
            "direction": "long",
            "execution_price_col": "1h_BTC-USD_close",
            "comparisons": [
                {
                    "id": 1, "class": "1",
                    "field_a": "(1h_BTC-USD_close)", "operator": "<",
                    "field_b": 195, "cross": False,
                }
            ],
            "entry_if": ["(1)_true_cross"],
            "pause_if": [],
            "exit_if": [],
            "portfolio": {
                "markets": {"bitcoin": {"price_col": "1h_BTC-USD_close"}},
                "books": {"btc_short": {"market": "bitcoin"}},
                "order_groups": {},
                "state_features": {},
                "order_rules": [
                    {
                        "id": "short_entry",
                        "signal_if": ["(1)_true_cross"],
                        "submit": {
                            "book": "btc_short",
                            "action": "target_position",
                            "side": "short",
                            "size": {
                                "type": "portfolio_equity_pct",
                                "value": 10,
                            },
                            "order_type": "market",
                        },
                    }
                ],
            },
        }

        validated, compiled = _compile(frame, strategy)
        trades, _ = run_portfolio_backtest(compiled, validated)
        trade = trades.iloc[0]
        self.assertEqual(trade.direction, "short")
        self.assertGreater(float(trade.pnl_raw), 0.0)

    def test_portfolio_validation_rejects_unknown_book(self):
        strategy = {
            "strategy_id": "invalid_portfolio",
            "direction": "long",
            "comparisons": [
                {
                    "id": 1, "class": "1", "field_a": "(1h_GC=F_close)",
                    "operator": ">", "field_b": 0, "cross": False,
                }
            ],
            "entry_if": ["(1)_true"],
            "pause_if": [],
            "exit_if": [],
            "portfolio": {
                "markets": {"gold": {"price_col": "1h_GC=F_close"}},
                "books": {"gold_core": {"market": "gold"}},
                "order_rules": [
                    {
                        "id": "bad",
                        "signal_if": ["(1)_true"],
                        "submit": {
                            "book": "missing",
                            "action": "add",
                            "side": "long",
                            "size": {"type": "portfolio_equity_pct", "value": 5},
                        },
                    }
                ],
            },
        }
        with self.assertRaisesRegex(ValueError, "unknown book"):
            bt.validate_strategy_contract(strategy)


if __name__ == "__main__":
    unittest.main()
