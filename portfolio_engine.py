"""Optional causal portfolio and multi-asset execution for PocketQuant.

The ordinary PocketQuant feature/comparison compiler remains the source of
market observations.  This module consumes those compiled class signals and
adds named books, order groups, cross-book state features, and portfolio-aware
orders without changing the legacy single-asset simulator.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd


PORTFOLIO_SIGNAL_PREFIX = "__portfolio_signal__"
PORTFOLIO_GROUP_PREFIX = "__portfolio_group__"
EVALUATION_PAUSE_COLUMN = "__evaluation_pause"
DEFAULT_START_EQUITY = 10_000.0
DEFAULT_FEE_RATE = 0.0002

STATE_FUNCTIONS = {
    "constant",
    "portfolio_equity",
    "cash_available",
    "gross_exposure_pct",
    "net_exposure_pct",
    "position_active",
    "position_qty",
    "position_weight",
    "average_entry_price",
    "unrealized_pnl",
    "realized_pnl",
    "bars_in_position",
    "entry_count",
    "book_time_exposure",
    "calibration_exposure",
    "order_group_order_count",
    "order_group_pending_count",
    "order_group_filled_count",
    "order_group_fill_fraction",
    "order_group_notional_filled",
    "order_group_average_fill_price",
    "order_group_complete",
    "order_group_age",
    "order_group_last_fill_age",
    "multiply",
    "linear_transform",
    "clip",
}

_CALL_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>.*)\)$")
_STATE_CONDITION_RE = re.compile(
    r"^\((?P<left>[^()]+)\)\s*(?P<operator>==|<=|>=|=!|!=|<|>)\s*(?P<right>.+?)$"
)
_ACTION_CLASS_RE = re.compile(r"^\((?P<classes>[^)]+)\)_")


def is_portfolio_strategy(strategy: Mapping[str, Any] | None) -> bool:
    return isinstance(strategy, Mapping) and isinstance(strategy.get("portfolio"), Mapping)


def portfolio_expression_strings(strategy: Mapping[str, Any] | None) -> list[str]:
    """Return market expressions needed by the ordinary data compiler."""
    if not is_portfolio_strategy(strategy):
        return []
    portfolio = strategy["portfolio"]
    expressions: list[str] = []
    for market in portfolio.get("markets", {}).values():
        if isinstance(market, Mapping):
            price_col = str(market.get("price_col", "")).strip()
            if price_col:
                expressions.append(f"({price_col})")
    expressions.extend(_flatten_strings(portfolio.get("order_groups", {})))
    expressions.extend(_flatten_strings(portfolio.get("order_rules", [])))
    return expressions


def validate_portfolio_strategy(strategy: Mapping[str, Any]) -> None:
    if not is_portfolio_strategy(strategy):
        return

    portfolio = strategy["portfolio"]
    markets = portfolio.get("markets")
    books = portfolio.get("books")
    if not isinstance(markets, Mapping) or not markets:
        raise ValueError("Portfolio DSL validation failed: `portfolio.markets` must be a non-empty object.")
    if not isinstance(books, Mapping) or not books:
        raise ValueError("Portfolio DSL validation failed: `portfolio.books` must be a non-empty object.")

    for market_name, spec in markets.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Portfolio market `{market_name}` must be an object.")
        price_col = str(spec.get("price_col", "")).strip()
        if not price_col or not price_col.endswith(("_close", "_close_kalman")):
            raise ValueError(
                f"Portfolio market `{market_name}` requires a close `price_col`, "
                "for example `1h_GC=F_close`."
            )

    for book_name, spec in books.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Portfolio book `{book_name}` must be an object.")
        market_name = str(spec.get("market", "")).strip()
        if market_name not in markets:
            raise ValueError(
                f"Portfolio book `{book_name}` references unknown market `{market_name}`."
            )

    defined_classes = _defined_classes(strategy.get("comparisons", []))
    state_features = portfolio.get("state_features", {})
    if not isinstance(state_features, Mapping):
        raise ValueError("`portfolio.state_features` must be an object.")
    for feature_name, expression in state_features.items():
        if not str(feature_name).strip():
            raise ValueError("Portfolio state-feature names cannot be empty.")
        function_name, _ = _parse_call(str(expression))
        if function_name not in STATE_FUNCTIONS:
            raise ValueError(
                f"Unknown portfolio state function `{function_name}` for `{feature_name}`. "
                f"Available functions: {', '.join(sorted(STATE_FUNCTIONS))}."
            )

    groups = portfolio.get("order_groups", {})
    if not isinstance(groups, Mapping):
        raise ValueError("`portfolio.order_groups` must be an object.")
    for group_id, group in groups.items():
        if not isinstance(group, Mapping):
            raise ValueError(f"Order group `{group_id}` must be an object.")
        _validate_book_reference(group.get("book"), books, f"order group `{group_id}`")
        _validate_signal_clauses(group.get("activate_if", []), defined_classes, f"order group `{group_id}`")
        template = group.get("template")
        if not isinstance(template, Mapping) or template.get("type") != "price_ladder":
            raise ValueError(f"Order group `{group_id}` currently requires `template.type=price_ladder`.")
        if str(template.get("spacing", "linear")).lower() != "linear":
            raise ValueError(f"Order group `{group_id}` currently supports only linear spacing.")
        try:
            count = int(template.get("orders"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Order group `{group_id}` requires a positive integer `orders`.") from exc
        if count < 1:
            raise ValueError(f"Order group `{group_id}` requires a positive integer `orders`.")
        if str(template.get("side", "")).lower() not in {"buy", "sell", "long", "short"}:
            raise ValueError(f"Order group `{group_id}` requires side buy/sell or long/short.")
        for boundary in ("upper", "lower"):
            if boundary not in template:
                raise ValueError(f"Order group `{group_id}` is missing `{boundary}`.")
        _validate_size(template.get("size_each"), f"order group `{group_id}`")
        _validate_state_conditions(group, state_features, f"order group `{group_id}`")

    rules = portfolio.get("order_rules", [])
    if not isinstance(rules, list):
        raise ValueError("`portfolio.order_rules` must be a list.")
    rule_ids: set[str] = set()
    for position, rule in enumerate(rules, start=1):
        if not isinstance(rule, Mapping):
            raise ValueError(f"Portfolio order rule {position} must be an object.")
        rule_id = str(rule.get("id", "")).strip()
        if not rule_id or rule_id in rule_ids:
            raise ValueError("Every portfolio order rule requires a unique non-empty `id`.")
        rule_ids.add(rule_id)
        _validate_signal_clauses(rule.get("signal_if", []), defined_classes, f"order rule `{rule_id}`")
        _validate_state_conditions(rule, state_features, f"order rule `{rule_id}`")
        submit = rule.get("submit")
        if not isinstance(submit, Mapping):
            raise ValueError(f"Order rule `{rule_id}` requires a `submit` object.")
        action = str(submit.get("action", "")).strip().lower()
        if action not in {"open", "add", "reduce", "close", "close_all", "target_position"}:
            raise ValueError(f"Order rule `{rule_id}` uses unsupported action `{action}`.")
        if action != "close_all":
            _validate_book_reference(submit.get("book"), books, f"order rule `{rule_id}`")
        if action not in {"close", "close_all"}:
            _validate_size(submit.get("size"), f"order rule `{rule_id}`")
        order_type = str(submit.get("order_type", "market")).lower()
        if order_type not in {"market", "limit"}:
            raise ValueError(f"Order rule `{rule_id}` uses unsupported order type `{order_type}`.")
        if order_type == "limit" and "limit_price" not in submit:
            raise ValueError(f"Limit order rule `{rule_id}` requires `limit_price`.")
        trigger = str(rule.get("trigger", "on_true_edge")).lower()
        if trigger not in {"once", "on_true_edge", "every_bar", "every_n_bars"}:
            raise ValueError(f"Order rule `{rule_id}` uses unsupported trigger `{trigger}`.")
        if trigger == "every_n_bars" and int(rule.get("repeat_every_bars", 0)) < 1:
            raise ValueError(f"Order rule `{rule_id}` requires positive `repeat_every_bars`.")


def compile_portfolio_signals(
    frame: pd.DataFrame,
    strategy: Mapping[str, Any],
    *,
    eval_actions,
) -> pd.DataFrame:
    """Compile portfolio signal clauses through the existing action compiler."""
    if not is_portfolio_strategy(strategy):
        return frame
    compiled = frame.copy()
    portfolio = strategy["portfolio"]
    for group_id, group in portfolio.get("order_groups", {}).items():
        column = _group_signal_col(group_id)
        compiled = _compile_clause_column(
            compiled,
            group.get("activate_if", []),
            column,
            eval_actions,
        )
    for rule in portfolio.get("order_rules", []):
        column = _rule_signal_col(rule["id"])
        compiled = _compile_clause_column(
            compiled,
            rule.get("signal_if", []),
            column,
            eval_actions,
        )
    return compiled


def run_portfolio_backtest(
    frame: pd.DataFrame,
    strategy: Mapping[str, Any],
    *,
    start_equity: float = DEFAULT_START_EQUITY,
    fee_rate: float = DEFAULT_FEE_RATE,
    calibration_stats: Mapping[str, Any] | None = None,
    close_open_positions_at_end: bool = True,
    return_state: bool = False,
):
    """Run one causal multi-asset portfolio simulation on a compiled frame."""
    validate_portfolio_strategy(strategy)
    if frame.empty:
        raise ValueError("Portfolio backtest requires at least one compiled row.")

    portfolio = strategy["portfolio"]
    markets = _prepare_markets(frame, portfolio["markets"])
    books = {
        str(name): {
            "market": str(spec["market"]),
            "lots": [],
            "realized_pnl": 0.0,
            "entry_count": 0,
            "active_bars": 0,
            "bars_in_position": 0,
        }
        for name, spec in portfolio["books"].items()
    }
    constraints = portfolio.get("constraints", {})
    max_gross_fraction = float(constraints.get("max_gross_exposure_pct", 100.0)) / 100.0
    allocation_policy = str(constraints.get("insufficient_equity", "strict")).lower()
    if max_gross_fraction <= 0:
        raise ValueError("portfolio.constraints.max_gross_exposure_pct must be positive.")
    if allocation_policy not in {"strict", "partial"}:
        raise ValueError("portfolio.constraints.insufficient_equity must be `strict` or `partial`.")

    cash = float(start_equity)
    realized_pnl = 0.0
    pending_orders: list[dict[str, Any]] = []
    order_records: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    group_states = {
        str(group_id): {
            "activated": False,
            "activation_i": None,
            "order_ids": [],
            "filled_ids": [],
            "fill_prices": [],
            "filled_notional": 0.0,
            "last_fill_i": None,
            "completed_i": None,
        }
        for group_id in portfolio.get("order_groups", {})
    }
    rule_states = {
        str(rule["id"]): {"fired": False, "last_true": False, "last_fire_i": None}
        for rule in portfolio.get("order_rules", [])
    }
    calibration_values = dict(calibration_stats or {})
    state_feature_history: dict[str, list[float]] = {
        str(name): [] for name in portfolio.get("state_features", {})
    }
    equity_values: list[float] = []
    cash_values: list[float] = []
    gross_values: list[float] = []
    net_values: list[float] = []
    open_positions_values: list[int] = []
    realized_values: list[float] = []
    order_seq = 1
    trade_seq = 1

    def market_mark(market_name: str, i: int) -> float:
        spec = markets[market_name]
        value = float(spec["close"][i])
        return value

    def book_qty(book_name: str) -> float:
        return float(sum(float(lot["qty"]) for lot in books[book_name]["lots"]))

    def book_avg_entry(book_name: str) -> float:
        lots = books[book_name]["lots"]
        total = sum(abs(float(lot["qty"])) for lot in lots)
        if total <= 0:
            return math.nan
        return float(sum(abs(float(lot["qty"])) * float(lot["entry_price"]) for lot in lots) / total)

    def book_unrealized(book_name: str, i: int) -> float:
        mark = market_mark(books[book_name]["market"], i)
        return float(
            sum(
                (mark - float(lot["entry_price"])) * float(lot["qty"])
                for lot in books[book_name]["lots"]
            )
        )

    def current_equity(i: int) -> float:
        return float(cash + sum(book_unrealized(name, i) for name in books))

    def exposures(i: int) -> tuple[float, float]:
        equity = current_equity(i)
        if equity <= 0:
            return math.inf, math.inf
        signed = []
        for book_name, book in books.items():
            signed.append(book_qty(book_name) * market_mark(book["market"], i) / equity)
        return float(sum(abs(value) for value in signed)), float(sum(signed))

    def make_order(
        *,
        book: str,
        side: str | None,
        order_type: str,
        submitted_i: int,
        source_id: str,
        group_id: str | None = None,
        notional: float | None = None,
        fixed_qty: float | None = None,
        target_fraction: float | None = None,
        limit_price: float | None = None,
        risk: Mapping[str, Any] | None = None,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        nonlocal order_seq
        order = {
            "id": f"order_{order_seq}",
            "book": book,
            "side": side,
            "order_type": order_type,
            "submitted_i": int(submitted_i),
            "source_id": source_id,
            "group_id": group_id,
            "notional": float(notional) if notional is not None else None,
            "fixed_qty": float(fixed_qty) if fixed_qty is not None else None,
            "target_fraction": float(target_fraction) if target_fraction is not None else None,
            "limit_price": float(limit_price) if limit_price is not None else None,
            "risk": dict(risk or {}),
            "reduce_only": bool(reduce_only),
            "status": "pending",
            "fill_i": None,
            "fill_price": None,
            "filled_qty": 0.0,
        }
        order_seq += 1
        pending_orders.append(order)
        order_records.append(order)
        return order

    def close_lot(
        lot: dict[str, Any],
        close_qty: float,
        exit_price: float,
        exit_i: int,
        exit_fee: float,
        reason: str,
        book_name: str,
        exit_order_id: str,
    ) -> None:
        nonlocal cash, realized_pnl, trade_seq
        signed_direction = 1.0 if float(lot["qty"]) > 0 else -1.0
        pnl = signed_direction * (exit_price - float(lot["entry_price"])) * close_qty
        entry_fee_pool = float(lot.get("fee_entry_remaining", lot["fee_entry"]))
        entry_fee = entry_fee_pool * (close_qty / abs(float(lot["qty"])))
        lot["fee_entry_remaining"] = max(0.0, entry_fee_pool - entry_fee)
        cash += pnl - exit_fee
        realized_pnl += pnl - exit_fee
        books[book_name]["realized_pnl"] += pnl - exit_fee
        market_name = books[book_name]["market"]
        closed_trades.append(
            {
                "trade_id": trade_seq,
                "direction": "long" if signed_direction > 0 else "short",
                "asset": market_name,
                "book": book_name,
                "entry_order_id": lot["order_id"],
                "exit_order_id": exit_order_id,
                "entry_i": int(lot["entry_i"]),
                "exit_i": int(exit_i),
                "entry_price": float(lot["entry_price"]),
                "exit_price": float(exit_price),
                "qty": float(close_qty),
                "pnl_raw": float(pnl),
                "fee_entry": float(entry_fee),
                "fee_exit": float(exit_fee),
                "exit_reason": reason,
                "price_col": markets[market_name]["price_col"],
            }
        )
        trade_seq += 1

    def execute_delta(
        book_name: str,
        delta_qty: float,
        fill_price: float,
        fill_i: int,
        order: dict[str, Any],
        reason: str = "ORDER_FILL",
    ) -> float:
        nonlocal cash, realized_pnl
        if not np.isfinite(delta_qty) or abs(delta_qty) <= 1e-12:
            return 0.0
        book = books[book_name]
        remaining = abs(float(delta_qty))
        delta_sign = 1.0 if delta_qty > 0 else -1.0
        filled = 0.0

        while remaining > 1e-12 and book["lots"]:
            lot = book["lots"][0]
            lot_sign = 1.0 if float(lot["qty"]) > 0 else -1.0
            if lot_sign == delta_sign:
                break
            close_qty = min(remaining, abs(float(lot["qty"])))
            exit_fee = abs(close_qty * fill_price) * fee_rate
            close_lot(
                lot,
                close_qty,
                fill_price,
                fill_i,
                exit_fee,
                reason,
                book_name,
                order["id"],
            )
            lot["qty"] = float(lot["qty"]) - lot_sign * close_qty
            remaining -= close_qty
            filled += close_qty
            if abs(float(lot["qty"])) <= 1e-12:
                book["lots"].pop(0)

        if remaining > 1e-12:
            entry_fee = abs(remaining * fill_price) * fee_rate
            cash -= entry_fee
            realized_pnl -= entry_fee
            book["realized_pnl"] -= entry_fee
            signed_qty = delta_sign * remaining
            risk = order.get("risk", {})
            stop_pct = _optional_positive_float(risk.get("stop_loss_pct"))
            target_pct = _optional_positive_float(risk.get("take_profit_pct"))
            book["lots"].append(
                {
                    "qty": signed_qty,
                    "entry_price": float(fill_price),
                    "entry_i": int(fill_i),
                    "order_id": order["id"],
                    "fee_entry": float(entry_fee),
                    "fee_entry_remaining": float(entry_fee),
                    "stop_loss_pct": stop_pct,
                    "take_profit_pct": target_pct,
                }
            )
            book["entry_count"] += 1
            filled += remaining

        return delta_sign * filled

    def projected_delta_for_order(order: dict[str, Any], fill_price: float, i: int) -> float:
        book_name = order["book"]
        if order["target_fraction"] is not None:
            target_notional = current_equity(i) * float(order["target_fraction"])
            target_qty = target_notional / fill_price
            return float(target_qty - book_qty(book_name))
        if order["fixed_qty"] is not None:
            magnitude = abs(float(order["fixed_qty"]))
        else:
            magnitude = abs(float(order["notional"] or 0.0)) / fill_price
        side_sign = 1.0 if order["side"] == "buy" else -1.0
        delta = side_sign * magnitude
        if order.get("reduce_only"):
            current_qty = book_qty(book_name)
            if abs(current_qty) <= 1e-12 or current_qty * delta >= 0:
                return 0.0
            return math.copysign(min(abs(delta), abs(current_qty)), delta)
        return delta

    def constrain_delta(book_name: str, delta_qty: float, fill_price: float, i: int) -> float:
        current_gross, _ = exposures(i)
        current_book_notional = abs(book_qty(book_name) * fill_price)
        projected_book_notional = abs((book_qty(book_name) + delta_qty) * fill_price)
        equity = current_equity(i)
        if equity <= 0:
            return 0.0
        projected_gross = current_gross + (projected_book_notional - current_book_notional) / equity
        if projected_gross <= max_gross_fraction + 1e-12:
            return delta_qty
        if projected_book_notional <= current_book_notional:
            return delta_qty
        if allocation_policy == "strict":
            return 0.0
        available_notional = max(
            0.0,
            (max_gross_fraction - current_gross) * equity,
        )
        allowed_change_qty = available_notional / fill_price
        current_qty = book_qty(book_name)
        target_qty = current_qty + delta_qty
        target_sign = 1.0 if target_qty >= 0 else -1.0
        allowed_target_abs = abs(current_qty) + allowed_change_qty
        allowed_target_qty = target_sign * allowed_target_abs
        return float(allowed_target_qty - current_qty)

    def try_fill_order(order: dict[str, Any], i: int) -> None:
        if order["status"] != "pending" or i <= int(order["submitted_i"]):
            return
        market_name = books[order["book"]]["market"]
        market = markets[market_name]
        if not bool(market["available"][i]):
            return
        open_price = float(market["open"][i])
        if not np.isfinite(open_price):
            return
        effective_side = order["side"]
        if order["target_fraction"] is not None:
            tentative_delta = projected_delta_for_order(order, open_price, i)
            if abs(tentative_delta) <= 1e-12:
                order["status"] = "filled"
                order["fill_i"] = int(i)
                order["fill_price"] = float(open_price)
                return
            effective_side = "buy" if tentative_delta > 0 else "sell"
        raw_fill = open_price
        if order["order_type"] == "limit":
            limit_price = float(order["limit_price"])
            low = float(market["low"][i])
            high = float(market["high"][i])
            if effective_side == "buy":
                if not np.isfinite(low) or low > limit_price:
                    return
                raw_fill = min(open_price, limit_price)
            else:
                if not np.isfinite(high) or high < limit_price:
                    return
                raw_fill = max(open_price, limit_price)
        slippage = float(market.get("slippage", 0.0))
        fill_price = raw_fill + slippage if effective_side == "buy" else raw_fill - slippage
        delta = projected_delta_for_order(order, fill_price, i)
        delta = constrain_delta(order["book"], delta, fill_price, i)
        if abs(delta) <= 1e-12:
            order["status"] = "rejected"
            return
        filled_qty = execute_delta(order["book"], delta, fill_price, i, order)
        order["status"] = "filled"
        order["fill_i"] = int(i)
        order["fill_price"] = float(fill_price)
        order["filled_qty"] = float(filled_qty)
        order["fill_side"] = effective_side
        group_id = order.get("group_id")
        if group_id is not None:
            group = group_states[group_id]
            group["filled_ids"].append(order["id"])
            group["fill_prices"].append(float(fill_price))
            group["filled_notional"] += abs(float(filled_qty) * fill_price)
            group["last_fill_i"] = int(i)
            if len(group["filled_ids"]) == len(group["order_ids"]):
                group["completed_i"] = int(i)

    def close_book_at_price(book_name: str, i: int, reason: str) -> None:
        qty = book_qty(book_name)
        if abs(qty) <= 1e-12:
            return
        market_name = books[book_name]["market"]
        price = market_mark(market_name, i)
        pseudo_order = {
            "id": f"forced_{book_name}_{i}_{reason}",
            "risk": {},
        }
        execute_delta(book_name, -qty, price, i, pseudo_order, reason=reason)

    def apply_protective_exits(i: int) -> None:
        for book_name, book in books.items():
            mark = market_mark(book["market"], i)
            for lot in list(book["lots"]):
                if int(lot["entry_i"]) >= i:
                    continue
                entry = float(lot["entry_price"])
                sign = 1.0 if float(lot["qty"]) > 0 else -1.0
                stop_pct = lot.get("stop_loss_pct")
                target_pct = lot.get("take_profit_pct")
                reason = None
                if stop_pct is not None and sign * (mark - entry) / entry <= -stop_pct / 100.0:
                    reason = "SL_HIT"
                elif target_pct is not None and sign * (mark - entry) / entry >= target_pct / 100.0:
                    reason = "TP_HIT"
                if reason is not None:
                    exit_order_id = f"risk_{book_name}_{i}_{reason}"
                    close_qty = abs(float(lot["qty"]))
                    exit_fee = close_qty * mark * fee_rate
                    close_lot(
                        lot,
                        close_qty,
                        mark,
                        i,
                        exit_fee,
                        reason,
                        book_name,
                        exit_order_id,
                    )
                    lot["qty"] = 0.0
                    if lot in book["lots"]:
                        book["lots"].remove(lot)

    def runtime_context(i: int, elapsed_bars: int) -> dict[str, float]:
        equity = current_equity(i)
        gross, net = exposures(i)
        values: dict[str, float] = {}
        for feature_name, expression in portfolio.get("state_features", {}).items():
            value = _evaluate_state_expression(
                str(expression),
                feature_values=values,
                row=frame.iloc[i],
                books=books,
                groups=group_states,
                calibration_stats=calibration_values,
                i=i,
                elapsed_bars=elapsed_bars,
                equity=equity,
                cash=cash,
                gross=gross,
                net=net,
                market_mark=lambda market_name: market_mark(market_name, i),
                book_qty=book_qty,
                book_avg_entry=book_avg_entry,
                book_unrealized=lambda book_name: book_unrealized(book_name, i),
            )
            values[str(feature_name)] = float(value)
        return values

    def submit_from_rule(
        submit: Mapping[str, Any],
        i: int,
        state_values: Mapping[str, float],
        source_id: str,
    ) -> None:
        action = str(submit["action"]).lower()
        if action == "close_all":
            for book_name in books:
                if abs(book_qty(book_name)) > 1e-12:
                    make_order(
                        book=book_name,
                        side="sell" if book_qty(book_name) > 0 else "buy",
                        order_type="market",
                        submitted_i=i,
                        source_id=source_id,
                        target_fraction=0.0,
                    )
            return

        book_name = str(submit["book"])
        order_type = str(submit.get("order_type", "market")).lower()
        limit_price = (
            _resolve_value(submit.get("limit_price"), state_values, frame.iloc[i])
            if order_type == "limit"
            else None
        )
        current_qty = book_qty(book_name)
        if action == "close":
            if abs(current_qty) <= 1e-12:
                return
            make_order(
                book=book_name,
                side="sell" if current_qty > 0 else "buy",
                order_type=order_type,
                submitted_i=i,
                source_id=source_id,
                target_fraction=0.0,
                limit_price=limit_price,
            )
            return

        side = _normalized_side(submit.get("side"))
        size = submit["size"]
        size_type = str(size["type"]).lower()
        size_value = _size_value(size, state_values, frame.iloc[i])
        target_fraction = None
        notional = None
        fixed_qty = None
        if action == "target_position":
            fraction = _size_to_fraction(size_type, size_value)
            target_fraction = fraction if side == "buy" else -fraction
        elif size_type == "fixed_qty":
            fixed_qty = size_value
        else:
            notional = _size_to_notional(
                size_type,
                size_value,
                current_equity(i),
            )
        if action == "reduce":
            side = "sell" if current_qty > 0 else "buy"
        make_order(
            book=book_name,
            side=side,
            order_type=order_type,
            submitted_i=i,
            source_id=source_id,
            notional=notional,
            fixed_qty=fixed_qty,
            target_fraction=target_fraction,
            limit_price=limit_price,
            risk=submit.get("risk"),
            reduce_only=action == "reduce",
        )

    for i in range(len(frame)):
        for order in list(pending_orders):
            try_fill_order(order, i)
        pending_orders = [order for order in pending_orders if order["status"] == "pending"]
        apply_protective_exits(i)

        for book_name, book in books.items():
            if abs(book_qty(book_name)) > 1e-12:
                book["active_bars"] += 1
                book["bars_in_position"] += 1
            else:
                book["bars_in_position"] = 0

        state_values = runtime_context(i, i + 1)
        paused = bool(frame[EVALUATION_PAUSE_COLUMN].iloc[i]) if EVALUATION_PAUSE_COLUMN in frame else False

        if not paused:
            for group_id, definition in portfolio.get("order_groups", {}).items():
                group = group_states[group_id]
                signal = bool(frame[_group_signal_col(group_id)].iloc[i])
                state_ok = _state_conditions_pass(definition, state_values, frame.iloc[i])
                if group["activated"] or not signal or not state_ok:
                    continue
                template = definition["template"]
                upper = _resolve_value(template["upper"], state_values, frame.iloc[i])
                lower = _resolve_value(template["lower"], state_values, frame.iloc[i])
                if not np.isfinite(upper) or not np.isfinite(lower):
                    continue
                count = int(template["orders"])
                levels = np.linspace(float(upper), float(lower), count)
                activation_equity = current_equity(i)
                size = template["size_each"]
                size_type = str(size["type"]).lower()
                size_value = _size_value(size, state_values, frame.iloc[i])
                if size_type == "activation_equity_pct":
                    each_notional = activation_equity * size_value / 100.0
                elif size_type == "activation_equity_fraction":
                    each_notional = activation_equity * size_value
                elif size_type == "fixed_notional":
                    each_notional = size_value
                else:
                    raise ValueError(
                        f"Order group `{group_id}` does not support size type `{size_type}`."
                    )
                side = _normalized_side(template["side"])
                group["activated"] = True
                group["activation_i"] = int(i)
                for level_index, level in enumerate(levels, start=1):
                    order = make_order(
                        book=str(definition["book"]),
                        side=side,
                        order_type="limit",
                        submitted_i=i,
                        source_id=f"{group_id}:{level_index}",
                        group_id=group_id,
                        notional=each_notional,
                        limit_price=float(level),
                        risk=definition.get("risk"),
                    )
                    group["order_ids"].append(order["id"])

            for rule in portfolio.get("order_rules", []):
                rule_id = str(rule["id"])
                rule_state = rule_states[rule_id]
                signal = bool(frame[_rule_signal_col(rule_id)].iloc[i])
                state_ok = _state_conditions_pass(rule, state_values, frame.iloc[i])
                condition = signal and state_ok
                if _rule_should_fire(rule, rule_state, condition, i):
                    submit_from_rule(rule["submit"], i, state_values, rule_id)
                    rule_state["fired"] = True
                    rule_state["last_fire_i"] = int(i)
                rule_state["last_true"] = bool(condition)

        equity = current_equity(i)
        gross, net = exposures(i)
        equity_values.append(float(equity))
        cash_values.append(float(cash))
        gross_values.append(float(gross))
        net_values.append(float(net))
        open_positions_values.append(sum(abs(book_qty(name)) > 1e-12 for name in books))
        realized_values.append(float(realized_pnl))
        for name in state_feature_history:
            state_feature_history[name].append(float(state_values[name]))

    if close_open_positions_at_end:
        final_i = len(frame) - 1
        for book_name in books:
            close_book_at_price(book_name, final_i, "EOD_CLOSE")
        equity_values[-1] = float(current_equity(final_i))
        cash_values[-1] = float(cash)
        gross_values[-1], net_values[-1] = exposures(final_i)
        open_positions_values[-1] = 0
        realized_values[-1] = float(realized_pnl)

    trades_df = pd.DataFrame(closed_trades)
    expected_trade_columns = [
        "trade_id", "direction", "asset", "book", "entry_order_id", "exit_order_id",
        "entry_i", "exit_i", "entry_price", "exit_price", "qty", "pnl_raw",
        "fee_entry", "fee_exit", "exit_reason", "price_col",
    ]
    if trades_df.empty:
        trades_df = pd.DataFrame(columns=expected_trade_columns)
    else:
        trades_df["fee_total"] = trades_df["fee_entry"] + trades_df["fee_exit"]
        trades_df["pnl_net_approx"] = trades_df["pnl_raw"] - trades_df["fee_total"]

    curve_data: dict[str, Any] = {
        "equity": equity_values,
        "cash": cash_values,
        "gross_exposure_pct": np.asarray(gross_values) * 100.0,
        "net_exposure_pct": np.asarray(net_values) * 100.0,
        "open_positions": open_positions_values,
        "realized_pnl": realized_values,
    }
    for name, values in state_feature_history.items():
        curve_data[f"state_{name}"] = values
    curve_df = pd.DataFrame(curve_data, index=frame.index)

    total_bars = len(frame)
    final_calibration_stats = {
        "time_exposure": {
            book_name: (
                float(book["active_bars"]) / float(total_bars)
                if total_bars
                else 0.0
            )
            for book_name, book in books.items()
        }
    }
    state = {
        "cash": float(cash),
        "equity": float(equity_values[-1]),
        "realized_pnl": float(realized_pnl),
        "books": {
            name: {
                "qty": book_qty(name),
                "average_entry_price": book_avg_entry(name),
                "active_bars": int(book["active_bars"]),
                "entry_count": int(book["entry_count"]),
            }
            for name, book in books.items()
        },
        "groups": group_states,
        "orders": [dict(order) for order in order_records],
        "calibration_stats": final_calibration_stats,
    }
    if return_state:
        return trades_df, curve_df, state
    return trades_df, curve_df


def evaluate_portfolio_compiled_frame(
    frame: pd.DataFrame,
    strategy: Mapping[str, Any],
    compute_metrics,
    *,
    calibration_enabled: bool,
    calibration_percent: int,
    test_window: tuple[int, int],
    start_equity: float = DEFAULT_START_EQUITY,
    fee_rate: float = DEFAULT_FEE_RATE,
) -> dict[str, Any]:
    """Run shadow calibration and one clean selected-window portfolio test."""
    from backtest_evaluation import prepare_evaluation_frame

    selected, metadata = prepare_evaluation_frame(
        frame,
        calibration_enabled=calibration_enabled,
        calibration_percent=calibration_percent,
        test_window=test_window,
    )
    frozen_calibration_stats: dict[str, Any] = {}
    calibration_rows = int(metadata["calibration_rows"])
    if calibration_enabled and calibration_rows > 0:
        calibration_frame = frame.iloc[:calibration_rows].copy(deep=True)
        calibration_frame[EVALUATION_PAUSE_COLUMN] = False
        _, _, calibration_state = run_portfolio_backtest(
            calibration_frame,
            strategy,
            start_equity=start_equity,
            fee_rate=fee_rate,
            close_open_positions_at_end=False,
            return_state=True,
        )
        frozen_calibration_stats = dict(calibration_state["calibration_stats"])

    trades_df, curve_df, portfolio_state = run_portfolio_backtest(
        selected,
        strategy,
        start_equity=start_equity,
        fee_rate=fee_rate,
        calibration_stats=frozen_calibration_stats,
        return_state=True,
    )
    metrics = compute_metrics(trades_df, curve_df)
    return {
        "all_data_df": selected,
        "trades_df": trades_df,
        "curve_df": curve_df,
        "metrics": dict(metrics),
        "portfolio_state": portfolio_state,
        "evaluation": {
            **metadata,
            "headline_period": "selected_test_window",
            "portfolio_shadow_calibration": bool(calibration_enabled and calibration_rows > 0),
            "calibration_stats": frozen_calibration_stats,
        },
    }


def _prepare_markets(frame: pd.DataFrame, definitions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    markets: dict[str, dict[str, Any]] = {}
    for name, definition in definitions.items():
        price_col = str(definition["price_col"])
        prefix = _price_prefix(price_col)
        open_col = f"{prefix}_open"
        high_col = f"{prefix}_high"
        low_col = f"{prefix}_low"
        available_col = f"{prefix}__bar_available"
        required = [price_col, open_col, high_col, low_col]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise KeyError(
                f"Portfolio market `{name}` is missing compiled columns: {', '.join(missing)}."
            )
        markets[str(name)] = {
            "price_col": price_col,
            "open": pd.to_numeric(frame[open_col], errors="coerce").to_numpy(dtype=float),
            "high": pd.to_numeric(frame[high_col], errors="coerce").to_numpy(dtype=float),
            "low": pd.to_numeric(frame[low_col], errors="coerce").to_numpy(dtype=float),
            "close": pd.to_numeric(frame[price_col], errors="coerce").to_numpy(dtype=float),
            "available": (
                frame[available_col].fillna(False).to_numpy(dtype=bool)
                if available_col in frame
                else np.ones(len(frame), dtype=bool)
            ),
            "slippage": float(definition.get("slippage_units", 0.0)),
        }
    return markets


def _evaluate_state_expression(
    expression: str,
    *,
    feature_values: Mapping[str, float],
    row: pd.Series,
    books: Mapping[str, Any],
    groups: Mapping[str, Any],
    calibration_stats: Mapping[str, Any],
    i: int,
    elapsed_bars: int,
    equity: float,
    cash: float,
    gross: float,
    net: float,
    market_mark,
    book_qty,
    book_avg_entry,
    book_unrealized,
) -> float:
    function_name, arguments = _parse_call(expression)

    def arg(name: str, default: Any = None) -> Any:
        return arguments.get(name, default)

    def resolved(name: str, default: Any = None) -> float:
        return _resolve_value(arg(name, default), feature_values, row)

    if function_name == "constant":
        return float(resolved("value", 0.0))
    if function_name == "portfolio_equity":
        return float(equity)
    if function_name == "cash_available":
        return float(cash)
    if function_name == "gross_exposure_pct":
        return float(gross * 100.0)
    if function_name == "net_exposure_pct":
        return float(net * 100.0)
    if function_name in {
        "position_active", "position_qty", "position_weight",
        "average_entry_price", "unrealized_pnl", "realized_pnl",
        "bars_in_position", "entry_count", "book_time_exposure",
    }:
        book_name = str(arg("book", "")).strip()
        if book_name not in books:
            raise ValueError(f"State function `{function_name}` references unknown book `{book_name}`.")
        if function_name == "position_active":
            return 1.0 if abs(book_qty(book_name)) > 1e-12 else 0.0
        if function_name == "position_qty":
            return float(book_qty(book_name))
        if function_name == "position_weight":
            market_name = books[book_name]["market"]
            return float(book_qty(book_name) * market_mark(market_name) / equity) if equity else math.nan
        if function_name == "average_entry_price":
            return float(book_avg_entry(book_name))
        if function_name == "unrealized_pnl":
            return float(book_unrealized(book_name))
        if function_name == "realized_pnl":
            return float(books[book_name]["realized_pnl"])
        if function_name == "bars_in_position":
            return float(books[book_name]["bars_in_position"])
        if function_name == "entry_count":
            return float(books[book_name]["entry_count"])
        return float(books[book_name]["active_bars"]) / float(max(1, elapsed_bars))
    if function_name == "calibration_exposure":
        book_name = str(arg("book", "")).strip()
        basis = str(arg("basis", "time")).strip().lower()
        if basis != "time":
            raise ValueError("calibration_exposure currently supports basis=time.")
        return float(calibration_stats.get("time_exposure", {}).get(book_name, 0.0))
    if function_name.startswith("order_group_"):
        group_id = str(arg("group", "")).strip()
        if group_id not in groups:
            raise ValueError(f"State function `{function_name}` references unknown group `{group_id}`.")
        group = groups[group_id]
        order_count = len(group["order_ids"])
        filled_count = len(group["filled_ids"])
        if function_name == "order_group_order_count":
            return float(order_count)
        if function_name == "order_group_pending_count":
            return float(max(0, order_count - filled_count))
        if function_name == "order_group_filled_count":
            return float(filled_count)
        if function_name == "order_group_fill_fraction":
            return float(filled_count / order_count) if order_count else 0.0
        if function_name == "order_group_notional_filled":
            return float(group["filled_notional"])
        if function_name == "order_group_average_fill_price":
            return float(np.mean(group["fill_prices"])) if group["fill_prices"] else math.nan
        if function_name == "order_group_complete":
            return 1.0 if order_count > 0 and filled_count == order_count else 0.0
        if function_name == "order_group_age":
            return float(i - group["activation_i"]) if group["activation_i"] is not None else math.nan
        if function_name == "order_group_last_fill_age":
            return float(i - group["last_fill_i"]) if group["last_fill_i"] is not None else math.nan
    if function_name in {"multiply", "linear_transform"}:
        source = resolved("source")
        factor = resolved("factor", arg("multiplier", 1.0))
        offset = resolved("offset", 0.0)
        return float(source * factor + offset)
    if function_name == "clip":
        source = resolved("source")
        minimum = resolved("minimum", arg("min", -math.inf))
        maximum = resolved("maximum", arg("max", math.inf))
        return float(np.clip(source, minimum, maximum))
    raise ValueError(f"Unsupported state function `{function_name}`.")


def _state_conditions_pass(
    definition: Mapping[str, Any],
    state_values: Mapping[str, float],
    row: pd.Series,
) -> bool:
    all_conditions = definition.get("state_if_all", [])
    any_conditions = definition.get("state_if_any", [])
    all_ok = all(_evaluate_state_condition(str(item), state_values, row) for item in all_conditions)
    any_ok = (
        any(_evaluate_state_condition(str(item), state_values, row) for item in any_conditions)
        if any_conditions
        else True
    )
    return bool(all_ok and any_ok)


def _evaluate_state_condition(
    expression: str,
    values: Mapping[str, float],
    row: pd.Series,
) -> bool:
    match = _STATE_CONDITION_RE.fullmatch(expression.strip())
    if not match:
        raise ValueError(
            f"Invalid portfolio state condition `{expression}`. "
            "Use `(state_feature) >= 0.30`."
        )
    left = _resolve_reference(match.group("left"), values, row)
    right = _resolve_value(match.group("right"), values, row)
    if not np.isfinite(left) or not np.isfinite(right):
        return False
    operator = match.group("operator")
    return {
        "==": left == right,
        "<=": left <= right,
        ">=": left >= right,
        "=!": left != right,
        "!=": left != right,
        "<": left < right,
        ">": left > right,
    }[operator]


def _rule_should_fire(
    rule: Mapping[str, Any],
    state: Mapping[str, Any],
    condition: bool,
    i: int,
) -> bool:
    if not condition:
        return False
    trigger = str(rule.get("trigger", "on_true_edge")).lower()
    if trigger == "once":
        return not bool(state["fired"])
    if trigger == "on_true_edge":
        return not bool(state["last_true"])
    if trigger == "every_bar":
        return True
    interval = int(rule["repeat_every_bars"])
    return state["last_fire_i"] is None or i - int(state["last_fire_i"]) >= interval


def _compile_clause_column(
    frame: pd.DataFrame,
    clauses: Any,
    output_column: str,
    eval_actions,
) -> pd.DataFrame:
    if not clauses:
        compiled = frame.copy()
        compiled[output_column] = True
        return compiled
    return eval_actions(
        frame,
        {"entry_if": clauses, "pause_if": [], "exit_if": []},
        out_entry=output_column,
        out_pause=f"{output_column}__pause",
        out_exit=f"{output_column}__exit",
    ).drop(columns=[f"{output_column}__pause", f"{output_column}__exit"])


def _validate_signal_clauses(
    clauses: Any,
    defined_classes: set[str],
    label: str,
) -> None:
    for clause in _flatten_strings(clauses):
        match = _ACTION_CLASS_RE.match(clause.strip())
        if not match:
            raise ValueError(f"Invalid signal clause `{clause}` in {label}.")
        referenced = {
            item.strip() for item in match.group("classes").split(",") if item.strip()
        }
        missing = sorted(referenced - defined_classes)
        if missing:
            raise ValueError(
                f"{label} references undefined class(es) {', '.join(missing)}."
            )


def _validate_state_conditions(
    definition: Mapping[str, Any],
    state_features: Mapping[str, Any],
    label: str,
) -> None:
    for key in ("state_if_all", "state_if_any"):
        value = definition.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"{label} `{key}` must be a list.")
        for expression in value:
            match = _STATE_CONDITION_RE.fullmatch(str(expression).strip())
            if not match:
                raise ValueError(f"Invalid state condition `{expression}` in {label}.")
            left = match.group("left").strip()
            if left not in state_features:
                raise ValueError(f"{label} references unknown state feature `{left}`.")


def _validate_book_reference(book: Any, books: Mapping[str, Any], label: str) -> None:
    book_name = str(book or "").strip()
    if book_name not in books:
        raise ValueError(f"{label} references unknown book `{book_name}`.")


def _validate_size(size: Any, label: str) -> None:
    if not isinstance(size, Mapping):
        raise ValueError(f"{label} requires a size object.")
    size_type = str(size.get("type", "")).lower()
    allowed = {
        "activation_equity_pct", "activation_equity_fraction",
        "portfolio_equity_pct", "portfolio_equity_fraction",
        "state_equity_pct", "state_equity_fraction",
        "fixed_notional", "fixed_qty",
    }
    if size_type not in allowed:
        raise ValueError(f"{label} uses unsupported size type `{size_type}`.")
    if size_type.startswith("state_"):
        if not str(size.get("source", "")).strip():
            raise ValueError(f"{label} state-based size requires `source`.")
    elif "value" not in size:
        raise ValueError(f"{label} size requires `value`.")


def _size_value(size: Mapping[str, Any], state: Mapping[str, float], row: pd.Series) -> float:
    raw = size.get("source") if str(size["type"]).lower().startswith("state_") else size.get("value")
    value = _resolve_value(raw, state, row)
    if not np.isfinite(value) or value < 0:
        raise ValueError("Order size must resolve to a finite non-negative value.")
    return float(value)


def _size_to_fraction(size_type: str, value: float) -> float:
    if size_type in {"portfolio_equity_pct", "state_equity_pct"}:
        return float(value / 100.0)
    if size_type in {"portfolio_equity_fraction", "state_equity_fraction"}:
        return float(value)
    raise ValueError(f"Target positions require an equity percentage/fraction, got `{size_type}`.")


def _size_to_notional(size_type: str, value: float, equity: float) -> float:
    if size_type in {"portfolio_equity_pct", "state_equity_pct"}:
        return float(equity * value / 100.0)
    if size_type in {"portfolio_equity_fraction", "state_equity_fraction"}:
        return float(equity * value)
    if size_type == "fixed_notional":
        return float(value)
    if size_type == "fixed_qty":
        return math.nan
    raise ValueError(f"Unsupported transactional size type `{size_type}`.")


def _resolve_value(raw: Any, values: Mapping[str, float], row: pd.Series) -> float:
    if isinstance(raw, (int, float, np.number)) and not isinstance(raw, bool):
        return float(raw)
    text = str(raw).strip()
    if text.startswith("(") and text.endswith(")"):
        return _resolve_reference(text[1:-1].strip(), values, row)
    try:
        return float(text)
    except ValueError:
        return _resolve_reference(text, values, row)


def _resolve_reference(name: str, values: Mapping[str, float], row: pd.Series) -> float:
    if name in values:
        return float(values[name])
    if name in row.index:
        return float(pd.to_numeric(pd.Series([row[name]]), errors="coerce").iloc[0])
    raise ValueError(f"Unknown portfolio runtime reference `{name}`.")


def _parse_call(expression: str) -> tuple[str, dict[str, Any]]:
    match = _CALL_RE.fullmatch(str(expression).strip())
    if not match:
        raise ValueError(f"Invalid portfolio state expression `{expression}`.")
    arguments: dict[str, Any] = {}
    raw_args = match.group("args").strip()
    if raw_args:
        for part in raw_args.split(";"):
            if not part.strip():
                continue
            if "=" not in part:
                raise ValueError(f"State-function argument `{part}` requires `name=value`.")
            key, value = part.split("=", 1)
            arguments[key.strip()] = value.strip().strip("\"'")
    return match.group("name"), arguments


def _defined_classes(comparisons: Any) -> set[str]:
    classes: set[str] = set()
    if not isinstance(comparisons, list):
        return classes
    for comparison in comparisons:
        if not isinstance(comparison, Mapping):
            continue
        classes.update(
            item.strip()
            for item in str(comparison.get("class", "")).split(",")
            if item.strip()
        )
    return classes


def _flatten_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        out: list[str] = []
        for nested in value.values():
            out.extend(_flatten_strings(nested))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for nested in value:
            out.extend(_flatten_strings(nested))
        return out
    return []


def _price_prefix(price_col: str) -> str:
    if price_col.endswith("_close_kalman"):
        return price_col[:-len("_close_kalman")]
    if price_col.endswith("_close"):
        return price_col[:-len("_close")]
    raise ValueError(f"Unsupported portfolio price column `{price_col}`.")


def _normalized_side(value: Any) -> str:
    side = str(value or "").strip().lower()
    if side in {"buy", "long"}:
        return "buy"
    if side in {"sell", "short"}:
        return "sell"
    raise ValueError(f"Unsupported order side `{value}`.")


def _optional_positive_float(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not np.isfinite(numeric) or numeric <= 0:
        raise ValueError("Protective-exit percentages must be positive.")
    return numeric


def _safe_id(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(value)).strip("_")


def _group_signal_col(group_id: Any) -> str:
    return f"{PORTFOLIO_GROUP_PREFIX}{_safe_id(group_id)}"


def _rule_signal_col(rule_id: Any) -> str:
    return f"{PORTFOLIO_SIGNAL_PREFIX}{_safe_id(rule_id)}"
