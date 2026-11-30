"""LiteScript: human-readable, lossless translation for PocketQuant Quant Script.

LiteScript is deliberately *not* a second backtester.  This module only turns
small, Python-like declarations into the existing deterministic strategy object.
The current feature compiler, comparison compiler, simulator, risk engine and
portfolio engine remain the sole execution path.

Minimal example::

    market = asset(BTCUSD, 1h)
    fast = ema(market, 9)
    slow = ema(market, 21)
    momentum = cross_above(fast, slow)

    entry = momentum
    exit = cross_below(fast, slow)
    direction = long
    execution = close(market)
    stop_loss = 4%
    max_trades_per_setup = 1

Advanced feature calls remain readable and produce ordinary ``features`` rows::

    atr14 = atr(high=high(market), low=low(market), close=close(market), lookback=14)
    lows = pivot_price(source=low(market), direction=low, left_bars=5,
                       right_bars=3, normalizer=atr14)
    higher_lows = trend_points(points=lows, direction=up, min_points=5,
                               min_trend_duration=30, normalizer=atr14)
    support = fit_trendline(points=higher_lows, method=robust_regression,
                            min_points=5, max_points=5, output=price)

Portfolio constructors translate to the existing ``portfolio`` object.  The
``legacy({...})`` escape hatch merges an exact existing DSL fragment last.  It
exists so every current or future JSON field remains representable; using it
does not create a separate execution path.

The parser accepts convenient unquoted durations (``15min``, ``1h``, ``1d``)
and percentages (``0.5%``).  It accepts declarations and expressions only:
imports, loops, function definitions, attribute mutation and arbitrary Python
execution are rejected.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import json
import re
import textwrap
from typing import Any, Iterable, Mapping, Sequence


class QuantScriptError(ValueError):
    """A source-located LiteScript compilation error."""


@dataclass(frozen=True)
class Symbol:
    value: str


@dataclass(frozen=True)
class Asset:
    ticker: str


@dataclass(frozen=True)
class Market:
    asset: Asset
    interval: str
    name: str = ""

    @property
    def prefix(self) -> str:
        return f"{self.interval}_{self.asset.ticker}"


@dataclass(frozen=True)
class Expression:
    text: str
    columns: tuple[str, ...] = ()
    runtime: bool = False
    condition_semantics: str | None = None

    @property
    def column(self) -> str | None:
        if len(self.columns) == 1 and self.text == f"({self.columns[0]})":
            return self.columns[0]
        return None


@dataclass
class Comparison:
    field_a: Any
    operator: str
    field_b: Any
    cross: bool = False
    lookback_tolerance: int | None = None
    sequence: int = 0


@dataclass(frozen=True)
class RuntimeCondition:
    left: Expression
    operator: str
    right: Any


@dataclass(frozen=True)
class Boolean:
    op: str
    values: tuple[Any, ...]
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FeatureCall:
    name: str
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]
    raw: str | None = None


@dataclass(frozen=True)
class StateCall:
    name: str
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]


@dataclass(frozen=True)
class Book:
    market: Market
    name: str = ""


@dataclass(frozen=True)
class Size:
    spec: Mapping[str, Any]


@dataclass(frozen=True)
class Ladder:
    values: Mapping[str, Any]


@dataclass(frozen=True)
class OrderRule:
    values: Mapping[str, Any]


@dataclass(frozen=True)
class Config:
    values: Mapping[str, Any]


@dataclass(frozen=True)
class Legacy:
    values: Mapping[str, Any]


_ASSET_ALIASES = {
    "btc": "BTC-USD",
    "bitcoin": "BTC-USD",
    "btcusd": "BTC-USD",
    "btc_usd": "BTC-USD",
    "eth": "ETH-USD",
    "ethereum": "ETH-USD",
    "ethusd": "ETH-USD",
    "eth_usd": "ETH-USD",
    "gold": "GC=F",
    "xau": "GC=F",
    "xauusd": "GC=F",
    "gc_f": "GC=F",
}

_INTERVALS = {"1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1mo"}
_ENUMS = {
    "long", "short", "buy", "sell", "up", "down", "high", "low",
    "price", "slope", "slope_pct", "total_change_pct", "fit_score",
    "point_count", "age", "state", "upper", "center", "lower", "width",
    "value", "count", "update", "completed", "held", "running", "active",
    "duration", "finite", "positive", "equals", "rising_edge", "enter_state",
    "exit_state", "cross_above", "cross_below", "becomes_finite", "change",
    "mean", "median", "min", "max", "std", "percentile", "floor", "ceil",
    "nearest", "none", "linear", "market", "limit", "once", "on_true_edge",
    "every_bar", "every_n_bars", "open", "add", "reduce", "close", "close_all",
    "target_position", "time", "strict", "robust_regression", "linear_regression",
    "last_two_points", "quantile_regression", "most_recent", "highest", "lowest",
    "strongest", "recent", "closest", "bullish", "bearish", "either", "simple",
    "log", "price_per_bar", "percent_per_bar", "atr_per_bar", "percentage",
}

_OHLCV = {"open", "high", "low", "close", "volume"}
_INDICATORS = {
    "sma": "sma", "ema": "ema", "rsi": "rsi",
    "bollingerupper": "bollingerupper", "bollinger_upper": "bollingerupper",
    "bb_upper": "bollingerupper", "bollingermid": "bollingermid",
    "bollinger_mid": "bollingermid", "bb_mid": "bollingermid",
    "bollingerlower": "bollingerlower", "bollinger_lower": "bollingerlower",
    "bb_lower": "bollingerlower", "bollingerwidth": "bollingerwidth",
    "bollinger_width": "bollingerwidth", "bb_width": "bollingerwidth",
    "macdsignal": "macdsignal", "macd_signal": "macdsignal",
    "macdline": "macdline", "macd_line": "macdline",
    "macdhist": "macdhist", "macd_hist": "macdhist",
}
_LOOKBACK_INDICATORS = {
    "sma", "ema", "rsi", "bollingerupper", "bollingermid",
    "bollingerlower", "bollingerwidth",
}

_STATE_FUNCTIONS = {
    "constant", "portfolio_equity", "cash_available", "gross_exposure_pct",
    "net_exposure_pct", "position_active", "position_qty", "position_weight",
    "average_entry_price", "unrealized_pnl", "realized_pnl", "bars_in_position",
    "entry_count", "book_time_exposure", "calibration_exposure",
    "order_group_order_count", "order_group_pending_count",
    "order_group_filled_count", "order_group_fill_fraction",
    "order_group_notional_filled", "order_group_average_fill_price",
    "order_group_complete", "order_group_age", "order_group_last_fill_age",
    "multiply", "linear_transform", "clip",
}

# Positional names are convenience only; named arguments always preserve the
# complete feature API, including functions added after this module.
_FEATURE_POSITIONAL = {
    "true_range": ("high", "low", "close"), "atr": ("high", "low", "close", "lookback"),
    "formula": ("expression",),
    "linear_transform": ("source",), "observation_statistic": ("source",),
    "rolling_min": ("source", "lookback"), "rolling_max": ("source", "lookback"),
    "rolling_mean": ("source", "lookback"), "rolling_std": ("source", "lookback"),
    "rolling_mad": ("source", "lookback"), "rolling_volatility": ("source", "lookback"),
    "rolling_percentile": ("source", "lookback"), "zscore": ("source", "lookback"),
    "normalized_distance": ("source", "reference", "normalizer"),
    "change": ("source", "bars"), "slope": ("source", "lookback"),
    "acceleration": ("source", "lookback", "acceleration_bars"),
    "path_length": ("source", "lookback"), "movement_efficiency": ("source", "lookback"),
    "direction_changes": ("source", "lookback"), "candle_body": ("open", "close"),
    "candle_range": ("high", "low"), "upper_wick": ("open", "high", "low", "close"),
    "lower_wick": ("open", "high", "low", "close"),
    "body_to_range": ("open", "high", "low", "close"),
    "close_location": ("high", "low", "close"), "candle_overlap": ("high", "low"),
    "gap_size": ("high", "low"), "pivot_price": ("source",),
    "last_pivot_price": ("pivots",), "pivot_age": ("pivots",),
    "pivot_spacing": ("pivots",), "pivot_prominence": ("pivots",),
    "swing_size": ("pivot_highs", "pivot_lows"),
    "swing_duration": ("pivot_highs", "pivot_lows"),
    "swing_direction": ("pivot_highs", "pivot_lows"),
    "filter_points": ("points",), "significant_swing_price": ("points",),
    "select_points": ("points",), "trend_points": ("points",),
    "fit_trendline": ("points",), "fit_curve": ("source", "lookback"),
    "piecewise_trend": ("source", "lookback"), "fit_trend_channel": ("source", "lookback"),
    "channel_position": ("source", "upper", "lower"),
    "channel_width": ("upper", "lower"),
    "trendline_touch_count": ("source", "trendline"),
    "trendline_error": ("source", "reference"), "break_distance": ("source", "reference"),
    "trendline_strength": ("fit_score", "touch_count"),
    "cluster_points": ("points",), "price_cluster_level": ("points",),
    "price_cluster_boundary": ("points",), "support_zone": ("points",),
    "resistance_zone": ("points",), "level_touch_count": ("source", "level"),
    "level_violation_count": ("source", "level"),
    "level_rejection_size": ("source", "level"), "level_age": ("level",),
    "bars_beyond_level": ("source", "reference"),
    "bars_since_cross": ("source", "reference"), "event_pulse": ("source",),
    "event_count": ("event",), "event_window_extreme": ("source", "start_event", "end_event"),
    "event_projection": ("value", "slope", "event"),
    "maximum_excursion": ("source", "reference"),
    "maximum_break_distance": ("source", "reference"),
    "three_bar_gap_size": ("high", "low"), "last_gap_upper": ("high", "low"),
    "last_gap_lower": ("high", "low"), "gap_age": ("high", "low"),
    "gap_fill_percentage": ("source", "upper", "lower"),
    "active_gap_count": ("high", "low"), "range_upper": ("high", "low"),
    "range_lower": ("high", "low"), "range_width": ("upper", "lower"),
    "range_position": ("source", "upper", "lower"), "range_duration": ("upper", "lower"),
    "compression_score": ("volatility", "lookback"),
    "structure_state": ("pivot_highs", "pivot_lows"),
    "structure_run_length": ("structure_state", "target_state"),
    "last_structural_high": ("pivot_highs",), "last_structural_low": ("pivot_lows",),
    "recovery_fraction": ("source", "excursion_reference", "recovery_reference"),
    "select_active_level": ("source",), "select_active_zone": ("source",),
    "select_active_trendline": ("source",),
}

_RUNTIME_NAMES = {
    "rt_equity", "rt_cash", "rt_used_margin", "rt_free_margin", "rt_margin_level",
    "rt_open_trades", "rt_open_pnl", "rt_realized_pnl", "rt_avg_entry_price",
    "rt_bars_since_setup_entry", "rt_setup_active", "rt_setup_entry_index",
}

_RISK_KEYS = {
    "stop_loss": "stop_loss_pct", "sl": "stop_loss_pct",
    "take_profit": "take_profit_pct", "tp": "take_profit_pct",
    "max_drawdown": "max_drawdown_pct", "max_daily_loss": "max_daily_loss_pct",
    "max_weekly_loss": "max_weekly_loss_pct", "max_monthly_loss": "max_monthly_loss_pct",
    "risk_per_trade": "risk_per_trade_pct", "position_risk": "risk_per_trade_pct",
    "max_position_size": "max_position_size_pct", "max_position": "max_position_size_pct",
}


_DEFAULT_MARKET_NAME = "__litescript_default_market__"
_COMPACT_VALUE_FUNCTIONS = tuple(
    sorted(_OHLCV | set(_INDICATORS), key=len, reverse=True)
)


def _split_top_level(text: str, delimiter: str) -> list[str]:
    """Split on a word or character only when it is outside parentheses."""

    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    escaped = False
    lowered = text.casefold()
    index = 0
    word_delimiter = delimiter.replace("_", "").isalpha()
    while index < len(text):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            index += 1
            continue
        if char in "([{":
            depth += 1
            index += 1
            continue
        if char in ")]}":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0:
            if word_delimiter:
                end = index + len(delimiter)
                if (
                    lowered[index:end] == delimiter
                    and (index == 0 or not (text[index - 1].isalnum() or text[index - 1] == "_"))
                    and (end == len(text) or not (text[end].isalnum() or text[end] == "_"))
                ):
                    parts.append(text[start:index].strip())
                    start = end
                    index = end
                    continue
            elif char == delimiter:
                parts.append(text[start:index].strip())
                start = index + 1
        index += 1
    if not parts:
        return [text.strip()]
    parts.append(text[start:].strip())
    return parts


def _has_balanced_outer_parentheses(text: str) -> bool:
    value = text.strip()
    if len(value) < 2 or value[0] != "(" or value[-1] != ")":
        return False
    depth = 0
    quote = ""
    escaped = False
    for index, char in enumerate(value):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and index != len(value) - 1:
                return False
    return depth == 0


def _compact_terminal(expression: str) -> str:
    """Add calls to bare chart values inside compact action expressions."""

    result = expression.strip()
    for name in _COMPACT_VALUE_FUNCTIONS:
        result = re.sub(
            rf"(?<![\w.]){re.escape(name)}\b(?!\s*\()",
            f"{name}()",
            result,
            flags=re.I,
        )
    return result


def _compact_expression(expression: str) -> str:
    """Translate readable infix conditions to the existing expression syntax."""

    value = expression.strip()
    while _has_balanced_outer_parentheses(value):
        value = value[1:-1].strip()

    for delimiter, symbol in (("or", "|"), ("and", "&")):
        parts = _split_top_level(value, delimiter)
        if len(parts) > 1:
            return f" {symbol} ".join(
                f"({_compact_expression(part)})" for part in parts
            )

    if value.casefold().startswith("not "):
        return f"~({_compact_expression(value[4:])})"

    normalized = re.sub(r"\bcross(?:es)?\s+above\b", "crosses_above", value, flags=re.I)
    normalized = re.sub(r"\bcross(?:es)?\s+below\b", "crosses_below", normalized, flags=re.I)
    for operator, function_name in (
        ("crosses_above", "cross_above"),
        ("cross_above", "cross_above"),
        ("crosses_below", "cross_below"),
        ("cross_below", "cross_below"),
    ):
        parts = _split_top_level(normalized, operator)
        if len(parts) == 2 and all(parts):
            return (
                f"{function_name}({_compact_terminal(parts[0])}, "
                f"{_compact_terminal(parts[1])})"
            )
    return _compact_terminal(normalized)


def _risk_statements(body: str, *, line_number: int) -> str:
    statements: list[str] = []
    aliases = {
        "stop": "stop_loss",
        "sl": "stop_loss",
        "stop_loss": "stop_loss",
        "take": "take_profit",
        "tp": "take_profit",
        "take_profit": "take_profit",
        "max_drawdown": "max_drawdown",
        "max_daily_loss": "max_daily_loss",
        "max_weekly_loss": "max_weekly_loss",
        "max_monthly_loss": "max_monthly_loss",
        "risk_per_trade": "risk_per_trade",
        "position_risk": "risk_per_trade",
        "max_position_size": "max_position_size",
        "max_position": "max_position_size",
    }
    for item in _split_top_level(body, ","):
        normalized = item.strip()
        if not normalized:
            continue
        if normalized.casefold() in {"once_per_setup", "once per setup"}:
            statements.append("max_trades_per_setup = 1")
            continue
        match = re.fullmatch(r"([A-Za-z_][\w ]*)\s*=\s*(.+)", normalized)
        if not match:
            raise QuantScriptError(
                f"line {line_number}: Unknown compact risk setting `{normalized}`."
            )
        key = match.group(1).strip().casefold().replace(" ", "_")
        value = match.group(2).strip()
        if key in {"once_per_setup", "max_trades_per_setup"}:
            statements.append(f"max_trades_per_setup = {value}")
            continue
        target = aliases.get(key)
        if target is None:
            raise QuantScriptError(
                f"line {line_number}: Unknown compact risk setting `{key}`."
            )
        statements.append(f"{target} = {value}")
    if not statements:
        raise QuantScriptError(f"line {line_number}: `risk:` requires at least one setting.")
    return "; ".join(statements)


def _split_inline_comment(line: str) -> tuple[str, str]:
    quote = ""
    escaped = False
    for index, char in enumerate(line):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "#":
            return line[:index].rstrip(), line[index:]
    return line.rstrip(), ""


def normalize_litescript_source(source: str) -> str:
    """Expand optional compact LiteScript sugar into the established syntax.

    Existing declaration syntax passes through unchanged.  The normalization is
    deterministic and contains no execution or strategy logic; it only supplies
    a default market and expands compact action/configuration statements.
    """

    source = textwrap.dedent(str(source)).strip()
    output: list[str] = []
    risk_block_indent: int | None = None
    for line_number, original in enumerate(source.splitlines(), start=1):
        code, comment = _split_inline_comment(original)
        stripped = code.strip()
        indent = len(original) - len(original.lstrip())
        if not stripped or stripped.startswith("#"):
            output.append(original)
            continue

        def emit(statement: str) -> None:
            output.append(f"{statement}  {comment}".rstrip() if comment else statement)

        if risk_block_indent is not None and indent > risk_block_indent:
            emit(" " * risk_block_indent + _risk_statements(stripped, line_number=line_number))
            continue
        risk_block_indent = None

        use_match = re.fullmatch(
            r"use\s+(.+?)\s*,\s*([^\s]+)(?:\s+as\s+([A-Za-z_]\w*))?",
            stripped,
            flags=re.I,
        )
        if use_match:
            ticker, interval, alias = use_match.groups()
            market_call = f"asset({ticker.strip()!r}, {interval.strip()})"
            if alias:
                emit(
                    f"{alias} = {market_call}; {_DEFAULT_MARKET_NAME} = {alias}"
                )
            else:
                emit(f"{_DEFAULT_MARKET_NAME} = {market_call}")
            continue

        action_match = re.fullmatch(
            r"(long|short)\s+when\s+(.+)", stripped, flags=re.I
        )
        if action_match:
            direction, condition = action_match.groups()
            emit(
                f"entry = {_compact_expression(condition)}; "
                f"direction = {direction.casefold()}"
            )
            continue

        action_match = re.fullmatch(
            r"(entry|exit|pause)\s+when\s+(.+)", stripped, flags=re.I
        )
        if action_match:
            action, condition = action_match.groups()
            emit(f"{action.casefold()} = {_compact_expression(condition)}")
            continue

        risk_match = re.fullmatch(r"risk\s*:\s*(.*)", stripped, flags=re.I)
        if risk_match:
            body = risk_match.group(1).strip()
            if body:
                emit(_risk_statements(body, line_number=line_number))
            else:
                risk_block_indent = indent
                output.append("")
            continue

        output.append(original)
    return "\n".join(output)


def _rewrite_source(source: str) -> str:
    """Rewrite percent/duration sugar outside quoted strings and comments."""

    # Triple-quoted snippets are the natural way to embed LiteScript in
    # Python tests, notebooks, and the Streamlit editor.  Ignore their common
    # presentation indentation while preserving indentation that is actually
    # part of the language.
    source = textwrap.dedent(str(source)).strip()

    def rewrite(segment: str) -> str:
        segment = re.sub(
            r"(?<![\w.])(\d+(?:\.\d+)?)\s*%(?!\w)",
            lambda m: f"percent({m.group(1)})",
            segment,
        )

        def duration(match: re.Match[str]) -> str:
            amount, unit = match.group(1), match.group(2).lower()
            unit_map = {
                "min": "m", "minute": "m", "minutes": "m", "m": "m",
                "hour": "h", "hours": "h", "h": "h", "day": "d", "days": "d", "d": "d",
                "week": "w", "weeks": "w", "w": "w", "month": "mo", "months": "mo", "mo": "mo",
            }
            return repr(f"{amount}{unit_map[unit]}")

        return re.sub(
            r"(?<![\w.])(\d+)\s*(minutes?|min|hours?|days?|weeks?|months?|mo|m|h|d|w)\b",
            duration,
            segment,
            flags=re.I,
        )

    out: list[str] = []
    for line in source.splitlines():
        chunks: list[str] = []
        plain: list[str] = []
        index = 0
        while index < len(line):
            char = line[index]
            if char == "#":
                chunks.append(rewrite("".join(plain)))
                chunks.append(line[index:])
                plain = []
                index = len(line)
                break
            if char not in {"'", '"'}:
                plain.append(char)
                index += 1
                continue
            chunks.append(rewrite("".join(plain)))
            plain = []
            quote = char
            quoted = [char]
            index += 1
            escaped = False
            while index < len(line):
                current = line[index]
                quoted.append(current)
                index += 1
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == quote:
                    break
            chunks.append("".join(quoted))
        if plain:
            chunks.append(rewrite("".join(plain)))
        out.append("".join(chunks))
    return "\n".join(out)


def _canonical_asset(value: Any) -> Asset:
    if isinstance(value, Asset):
        return value
    if isinstance(value, Market):
        return value.asset
    raw = value.value if isinstance(value, Symbol) else str(value)
    ticker = _ASSET_ALIASES.get(raw.strip().lower(), raw.strip())
    if not ticker:
        raise QuantScriptError("Asset ticker cannot be empty.")
    return Asset(ticker)


def _canonical_interval(value: Any) -> str:
    raw = value.value if isinstance(value, Symbol) else str(value)
    raw = raw.strip().lower().replace("min", "m")
    if raw not in _INTERVALS:
        raise QuantScriptError(f"Unsupported interval `{raw}`.")
    return raw


def _operator(node: ast.cmpop) -> str:
    mapping = {
        ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
        ast.Gt: ">", ast.GtE: ">=",
    }
    for kind, value in mapping.items():
        if isinstance(node, kind):
            return value
    raise QuantScriptError("Only ==, !=, <, <=, > and >= comparisons are supported.")


def _invert_operator(operator: str) -> str:
    return {"==": "!=", "!=": "==", "=!": "==", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}[operator]


def _columns(*values: Any) -> tuple[str, ...]:
    found: list[str] = []
    for value in values:
        if isinstance(value, Expression):
            found.extend(value.columns)
        elif isinstance(value, (list, tuple)):
            found.extend(_columns(*value))
    return tuple(dict.fromkeys(found))


def _expression(value: Any) -> Expression:
    if isinstance(value, Expression):
        return value
    if isinstance(value, bool):
        return Expression("true" if value else "false", runtime=True)
    if isinstance(value, (int, float)):
        return Expression(str(value))
    raise QuantScriptError(f"Expected a numerical expression, got {type(value).__name__}.")


def _field_value(value: Any) -> Any:
    if isinstance(value, Expression):
        return value.text
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    raise QuantScriptError(f"Comparison fields must be numbers or calculated rows, got {value!r}.")


class _Compiler:
    def __init__(self, source: str):
        self.source = source
        self.env: dict[str, Any] = {}
        self.features: dict[str, str] = {}
        self.comparisons: list[Comparison] = []
        self.actions: dict[str, list[Boolean]] = {"entry": [], "pause": [], "exit": []}
        self.active: dict[str, list[Boolean]] = {"buy": [], "exit": []}
        self.risk: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self.legacy: dict[str, Any] = {}
        self.markets: dict[str, Market] = {}
        self.books: dict[str, Book] = {}
        self.state_features: dict[str, str] = {}
        self.order_groups: dict[str, dict[str, Any]] = {}
        self.order_rules: list[dict[str, Any]] = []
        self.constraints: dict[str, Any] = {}
        self.default_market: Market | None = None
        self._inline_feature_counter = 0
        self._sequence = 0

    def error(self, node: ast.AST, message: str) -> QuantScriptError:
        line = getattr(node, "lineno", None)
        column = getattr(node, "col_offset", None)
        location = f"line {line}, column {column + 1}: " if line is not None and column is not None else ""
        return QuantScriptError(location + message)

    def compile(self) -> dict[str, Any]:
        rewritten = _rewrite_source(normalize_litescript_source(self.source))
        try:
            tree = ast.parse(rewritten, mode="exec")
        except SyntaxError as exc:
            raise QuantScriptError(
                f"line {exc.lineno}, column {exc.offset}: {exc.msg}"
            ) from exc
        for statement in tree.body:
            self.statement(statement)
        return self.finish()

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self.assign(node.targets[0].id, node.value, node)
            return
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            self.assign(node.target.id, node.value, node)
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            value = self.evaluate(node.value)
            if isinstance(value, Config):
                self.apply_config(value.values, node)
                return
            if isinstance(value, Legacy):
                self.legacy.update(copy.deepcopy(dict(value.values)))
                return
        raise self.error(node, "Only named declarations and config()/legacy() statements are allowed.")

    def assign(self, name: str, node: ast.AST, owner: ast.AST) -> None:
        value = self.evaluate(node)
        lowered = name.lower()
        if lowered == _DEFAULT_MARKET_NAME:
            if not isinstance(value, Market):
                raise self.error(node, "The compact `use` statement must resolve to one market.")
            self.default_market = value
            return
        if lowered in {"entry", "pause", "exit"}:
            self.actions[lowered].append(self.as_boolean(value, node))
            return
        if lowered in {"active_buy", "scale_in", "buy_more"}:
            self.active["buy"].append(self.as_boolean(value, node))
            return
        if lowered in {"active_exit", "scale_out"}:
            self.active["exit"].append(self.as_boolean(value, node))
            return
        if lowered in {"strategy", "strategy_id", "name"}:
            self.config["strategy_id"] = self.scalar(value)
            return
        if lowered == "direction":
            direction = str(self.scalar(value)).lower()
            if direction not in {"long", "short"}:
                raise self.error(node, "direction must be long or short.")
            self.config["direction"] = direction
            return
        if lowered in {"execution", "execution_price", "price_col"}:
            expression = _expression(value)
            if not expression.column:
                raise self.error(node, "execution must reference one close-price column.")
            self.config["execution_price_col"] = expression.column
            return
        if lowered == "max_trades_per_setup":
            self.config["max_trades_per_setup"] = int(self.scalar(value))
            return
        if lowered in _RISK_KEYS:
            self.risk[_RISK_KEYS[lowered]] = float(self.scalar(value))
            return
        if lowered in {"trailing", "trailing_tp"}:
            if not isinstance(value, Mapping):
                raise self.error(node, "trailing_tp must use trailing(...).")
            self.risk["trailing_tp"] = dict(value)
            return
        if lowered == "config":
            if not isinstance(value, Config):
                raise self.error(node, "config must use config(...).")
            self.apply_config(value.values, node)
            return
        if lowered == "legacy":
            values = value.values if isinstance(value, Legacy) else value
            if not isinstance(values, Mapping):
                raise self.error(node, "legacy must be a dictionary or legacy({...}).")
            self.legacy.update(copy.deepcopy(dict(values)))
            return
        if lowered in {"portfolio_constraints", "constraints"}:
            values = value.values if isinstance(value, Config) else value
            if not isinstance(values, Mapping):
                raise self.error(node, "portfolio constraints must be a mapping.")
            self.constraints.update(self.json_value(values))
            return

        if isinstance(value, Market):
            value = Market(value.asset, value.interval, name)
            self.markets[name] = value
        elif isinstance(value, Book):
            value = Book(value.market, name)
            self.books[name] = value
        elif isinstance(value, FeatureCall):
            value = self.materialize_feature(name, value, node)
        elif isinstance(value, StateCall):
            self.state_features[name] = self.serialize_call(value.name, value.args, value.kwargs, state=True)
            value = Expression(f"({name})", runtime=True)
        elif isinstance(value, Ladder):
            self.order_groups[name] = self.compile_ladder(name, value.values, node)
            # Later state functions refer to the assigned order-group name, not
            # to the constructor object itself.
            value = Symbol(name)
        elif isinstance(value, OrderRule):
            self.order_rules.append(self.compile_order(name, value.values, node))
            value = Symbol(name)
        elif isinstance(value, Config):
            self.apply_config(value.values, node)
            return
        elif isinstance(value, Legacy):
            self.legacy.update(copy.deepcopy(dict(value.values)))
            return
        self.env[name] = value

    def evaluate(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            lowered = node.id.lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
            if lowered in {"none", "null"}:
                return None
            if lowered in _ASSET_ALIASES:
                return Asset(_ASSET_ALIASES[lowered])
            if lowered in _RUNTIME_NAMES:
                return Expression(lowered, runtime=True)
            return Symbol(lowered if lowered in _ENUMS else node.id)
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "rt":
                runtime_name = f"rt_{node.attr}"
                if runtime_name not in _RUNTIME_NAMES:
                    raise self.error(node, f"Unknown runtime field `{runtime_name}`.")
                return Expression(runtime_name, runtime=True)
            raise self.error(node, "Only rt.field runtime attributes are supported.")
        if isinstance(node, ast.List):
            return [self.evaluate(value) for value in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self.evaluate(value) for value in node.elts)
        if isinstance(node, ast.Dict):
            return {
                self.scalar(self.evaluate(key)): self.evaluate(value)
                for key, value in zip(node.keys, node.values)
            }
        if isinstance(node, ast.UnaryOp):
            value = self.evaluate(node.operand)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return Boolean("not", (self.as_boolean(value, node.operand),))
            if isinstance(node.op, ast.USub):
                if isinstance(value, (int, float)):
                    return -value
                expression = _expression(value)
                return Expression(f"[-1 * {expression.text}]", expression.columns, expression.runtime)
            if isinstance(node.op, ast.UAdd):
                return value
            raise self.error(node, "Unsupported unary operator.")
        if isinstance(node, (ast.BinOp, ast.BoolOp)):
            return self.binary(node)
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise self.error(node, "Write chained comparisons as separate named conditions.")
            left = self.evaluate(node.left)
            right = self.evaluate(node.comparators[0])
            operator = _operator(node.ops[0])
            left_expr = self.expression_value(left, node.left)
            right_value = (
                self.expression_value(right, node.comparators[0])
                if isinstance(right, FeatureCall)
                else right
            )
            right_runtime = isinstance(right_value, Expression) and right_value.runtime
            if left_expr.runtime or right_runtime:
                return Boolean("runtime", (RuntimeCondition(left_expr, operator, right_value),))
            return self.comparison(left_expr, operator, right_value, node=node)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise self.error(node, f"Unsupported expression `{type(node).__name__}`.")

    def binary(self, node: ast.AST) -> Any:
        if isinstance(node, ast.BoolOp):
            op = "and" if isinstance(node.op, ast.And) else "or"
            return Boolean(op, tuple(self.as_boolean(self.evaluate(value), value) for value in node.values))
        assert isinstance(node, ast.BinOp)
        left = self.evaluate(node.left)
        right = self.evaluate(node.right)
        if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            op = "and" if isinstance(node.op, ast.BitAnd) else "or"
            return Boolean(op, (self.as_boolean(left, node.left), self.as_boolean(right, node.right)))
        operator = {
            ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
        }
        symbol = next((text for kind, text in operator.items() if isinstance(node.op, kind)), None)
        if symbol is None:
            raise self.error(node, "Numerical expressions support +, -, * and /.")
        left_expr = self.expression_value(left, node.left)
        right_expr = self.expression_value(right, node.right)
        return Expression(
            f"[{left_expr.text} {symbol} {right_expr.text}]",
            _columns(left_expr, right_expr),
            left_expr.runtime or right_expr.runtime,
        )

    def call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise self.error(node, "LiteScript calls must use a plain function name.")
        name = node.func.id.lower()
        args = tuple(self.evaluate(arg) for arg in node.args)
        kwargs = {kw.arg: self.evaluate(kw.value) for kw in node.keywords if kw.arg}
        if len(kwargs) != len(node.keywords):
            raise self.error(node, "**kwargs expansion is not allowed.")

        if name == "percent":
            self.require_arity(node, args, 1)
            return float(self.scalar(args[0]))
        if name in {"asset", "ticker"}:
            if len(args) == 1:
                return _canonical_asset(args[0])
            if len(args) == 2:
                return Market(_canonical_asset(args[0]), _canonical_interval(args[1]))
            raise self.error(node, "asset() accepts a ticker and optional interval.")
        if name in {"market", "instrument"}:
            if len(args) == 1 and isinstance(args[0], Market):
                return args[0]
            if len(args) != 2:
                raise self.error(node, "market/asset requires asset and interval, e.g. asset(BTCUSD, 1h).")
            return Market(_canonical_asset(args[0]), _canonical_interval(args[1]))
        if name in _OHLCV:
            return self.market_column(name, args, node)
        if name in _INDICATORS:
            return self.indicator(_INDICATORS[name], args, kwargs, node)
        if name in {"column", "col"}:
            self.require_arity(node, args, 1)
            column = str(self.scalar(args[0]))
            return Expression(f"({column})", (column,))
        if name in {"field", "legacy_field"}:
            self.require_arity(node, args, 1)
            return Expression(str(self.scalar(args[0])))
        if name == "kalman":
            self.require_arity(node, args, 1)
            expression = _expression(args[0])
            if not expression.column:
                raise self.error(node, "kalman() requires one direct column.")
            column = f"{expression.column}_kalman"
            return Expression(f"({column})", (column,))
        if name in {"cross_above", "crosses_above"}:
            self.require_arity(node, args, 2)
            return self.comparison(args[0], ">", args[1], cross=True, node=node)
        if name in {"cross_below", "crosses_below"}:
            self.require_arity(node, args, 2)
            return self.comparison(args[0], "<", args[1], cross=True, node=node)
        if name in {"all_of", "all"}:
            return Boolean("and", tuple(self.as_boolean(value, node) for value in args))
        if name in {"any_of", "any"}:
            return Boolean("or", tuple(self.as_boolean(value, node) for value in args))
        if name in {"edge", "once_per_cross"}:
            self.require_arity(node, args, 1)
            return Boolean("modifier", (self.as_boolean(args[0], node),), {"cross": True})
        if name == "switch":
            self.require_arity(node, args, 1)
            return Boolean("modifier", (self.as_boolean(args[0], node),), {"switch": True})
        if name in {"recent", "occurred", "count_true"}:
            if not args:
                raise self.error(node, f"{name}() requires a condition.")
            bars = int(self.scalar(kwargs.get("bars", kwargs.get("within", 1))))
            start = int(self.scalar(kwargs.get("start", 0)))
            mode = str(self.scalar(kwargs.get("mode", "min"))).lower()
            count = int(self.scalar(kwargs.get("count", kwargs.get("minimum", kwargs.get("at_least", 1)))))
            return Boolean(
                "modifier",
                (self.as_boolean(args[0], node),),
                {"window": (start, bars, mode, count)},
            )
        if name == "tolerate":
            self.require_arity(node, args, 1)
            boolean = self.as_boolean(args[0], node)
            bars = int(self.scalar(kwargs.get("bars", kwargs.get("within", 1))))
            for comparison in self.boolean_comparisons(boolean):
                comparison.lookback_tolerance = bars
            return boolean
        if name == "lag":
            if not args:
                raise self.error(node, "lag() requires a row.")
            bars = int(self.scalar(args[1] if len(args) > 1 else kwargs.get("bars", 1)))
            expression = _expression(args[0])
            if not expression.column:
                raise self.error(node, "lag() requires a direct dataframe row.")
            return Expression(f"({expression.column})_{bars}-{bars}-ago", expression.columns)
        if name in {"window", "rolling"}:
            if not args:
                raise self.error(node, "window() requires a row.")
            expression = _expression(args[0])
            if not expression.column:
                raise self.error(node, "window() requires a direct dataframe row.")
            start = int(self.scalar(kwargs.get("start", 1)))
            end = int(self.scalar(kwargs.get("end", kwargs.get("bars", args[1] if len(args) > 1 else 1))))
            operation = str(self.scalar(kwargs.get("operation", kwargs.get("op", "mean"))))
            return Expression(f"({expression.column})_{start}-{end}-ago.{operation}", expression.columns)
        if name == "abs":
            self.require_arity(node, args, 1)
            expression = _expression(args[0])
            return Expression(f"{expression.text}.abs", expression.columns, expression.runtime)
        if name == "trailing":
            return {
                "activate_at_pct": float(self.scalar(kwargs.get("activate", kwargs.get("activate_at", args[0] if args else 0)))),
                "lock_in_pct": float(self.scalar(kwargs.get("lock", kwargs.get("lock_in", 0)))),
                **(
                    {"hard_tp_pct": float(self.scalar(kwargs["hard_tp"]))}
                    if "hard_tp" in kwargs else {}
                ),
            }
        if name == "config":
            return Config(kwargs)
        if name == "legacy":
            values = args[0] if args else kwargs
            if not isinstance(values, Mapping):
                raise self.error(node, "legacy() requires one dictionary.")
            return Legacy(values)
        if name == "raw_feature":
            self.require_arity(node, args, 1)
            return FeatureCall("", (), {}, raw=str(self.scalar(args[0])))
        if name == "book":
            self.require_arity(node, args, 1)
            market = self.as_market(args[0], node)
            return Book(market)
        if name == "constraints":
            return Config(kwargs)
        if name == "ladder":
            return Ladder(kwargs)
        if name in {"order", "order_rule"}:
            return OrderRule(kwargs)
        if name in {"activation_equity", "activation_equity_pct"}:
            self.require_arity(node, args, 1)
            return Size({"type": "activation_equity_pct", "value": float(self.scalar(args[0]))})
        if name in {"activation_fraction", "activation_equity_fraction"}:
            self.require_arity(node, args, 1)
            return Size({"type": "activation_equity_fraction", "value": float(self.scalar(args[0]))})
        if name in {"equity", "portfolio_equity_size", "portfolio_equity_pct"}:
            self.require_arity(node, args, 1)
            return Size({"type": "portfolio_equity_pct", "value": float(self.scalar(args[0]))})
        if name in {"equity_fraction", "portfolio_equity_fraction"}:
            self.require_arity(node, args, 1)
            return Size({"type": "portfolio_equity_fraction", "value": float(self.scalar(args[0]))})
        if name == "state_equity_pct":
            self.require_arity(node, args, 1)
            return Size({"type": "state_equity_pct", "source": self.state_name(args[0])})
        if name == "state_equity_fraction":
            self.require_arity(node, args, 1)
            return Size({"type": "state_equity_fraction", "source": self.state_name(args[0])})
        if name == "fixed_notional":
            self.require_arity(node, args, 1)
            return Size({"type": "fixed_notional", "value": float(self.scalar(args[0]))})
        if name == "fixed_qty":
            self.require_arity(node, args, 1)
            return Size({"type": "fixed_qty", "value": float(self.scalar(args[0]))})
        if name in _STATE_FUNCTIONS and self.is_state_call(args, kwargs):
            return StateCall(name, args, kwargs)
        return FeatureCall(name, args, kwargs)

    def market_column(self, name: str, args: tuple[Any, ...], node: ast.AST) -> Expression:
        market = self.market_from_args(args, node)
        column = f"{market.prefix}_{name}"
        return Expression(f"({column})", (column,))

    def indicator(self, name: str, args: tuple[Any, ...], kwargs: Mapping[str, Any], node: ast.AST) -> Expression:
        lookback_value: Any | None = None
        if not args:
            market = self.require_default_market(node, name)
        elif isinstance(args[0], (int, float)):
            lookback_value = args[0]
            if len(args) == 1:
                market = self.require_default_market(node, name)
            elif len(args) == 2 and isinstance(args[1], (Market, Book)):
                market = self.as_market(args[1], node)
            elif len(args) == 3:
                market = Market(_canonical_asset(args[1]), _canonical_interval(args[2]))
            else:
                raise self.error(
                    node,
                    f"{name}() compact form is {name}(lookback, optional_asset, optional_interval).",
                )
        elif isinstance(args[0], (Market, Book)):
            market = self.as_market(args[0], node)
            if len(args) > 1:
                lookback_value = args[1]
        elif len(args) >= 2:
            market = Market(_canonical_asset(args[0]), _canonical_interval(args[1]))
            if len(args) > 2:
                lookback_value = args[2]
        else:
            raise self.error(node, f"{name}() needs a named market or asset plus interval.")
        if name in _LOOKBACK_INDICATORS:
            lookback = int(
                self.scalar(
                    lookback_value
                    if lookback_value is not None
                    else kwargs.get("lookback", 14)
                )
            )
            column = f"{market.prefix}_{name}-{lookback}"
        else:
            column = f"{market.prefix}_{name}"
        return Expression(f"({column})", (column,))

    def market_from_args(self, args: tuple[Any, ...], node: ast.AST) -> Market:
        if not args:
            return self.require_default_market(node, "market row")
        if len(args) == 1:
            return self.as_market(args[0], node)
        if len(args) == 2:
            return Market(_canonical_asset(args[0]), _canonical_interval(args[1]))
        raise self.error(node, "Market rows use close(market) or close(asset, interval).")

    def require_default_market(self, node: ast.AST, caller: str) -> Market:
        market = self.resolved_default_market()
        if market is None:
            raise self.error(
                node,
                f"{caller} needs a market. Add `use BTCUSD, 1h`, pass a named market, "
                "or pass an asset and interval explicitly.",
            )
        return market

    def resolved_default_market(self) -> Market | None:
        """Return the explicit default or the only unambiguous named market."""

        if self.default_market is not None:
            return self.default_market
        unique_markets = {
            market.prefix: market
            for market in self.markets.values()
        }
        if len(unique_markets) == 1:
            return next(iter(unique_markets.values()))
        return None

    def as_market(self, value: Any, node: ast.AST) -> Market:
        if isinstance(value, Market):
            return value
        if isinstance(value, Book):
            return value.market
        raise self.error(node, "Expected a named market created with asset(TICKER, interval).")

    def comparison(
        self,
        left: Any,
        operator: str,
        right: Any,
        *,
        cross: bool = False,
        node: ast.AST | None = None,
    ) -> Boolean:
        owner = node or ast.Constant(value=None)
        left = self.expression_value(left, owner)
        right = self.expression_value(right, owner) if isinstance(right, FeatureCall) else right
        self._sequence += 1
        comparison = Comparison(left, operator, right, cross=cross, sequence=self._sequence)
        self.comparisons.append(comparison)
        return Boolean("comparison", (comparison,))

    def expression_value(self, value: Any, node: ast.AST) -> Expression:
        if isinstance(value, FeatureCall):
            value = self.materialize_inline_feature(value, node)
        return _expression(value)

    def materialize_inline_feature(self, call: FeatureCall, node: ast.AST) -> Expression:
        self._inline_feature_counter += 1
        safe_name = re.sub(r"\W+", "_", call.name).strip("_") or "feature"
        return self.materialize_feature(
            f"inline_{safe_name}_{self._inline_feature_counter}",
            call,
            node,
        )

    def as_boolean(self, value: Any, node: ast.AST) -> Boolean:
        if isinstance(value, FeatureCall):
            value = self.materialize_inline_feature(value, node)
        if isinstance(value, Boolean):
            return value
        if isinstance(value, bool):
            return Boolean("constant", (value,))
        if isinstance(value, Expression) and value.condition_semantics == "positive":
            return self.comparison(value, ">", 0, node=node)
        raise self.error(node, "Expected a comparison or boolean combination.")

    def boolean_comparisons(self, value: Boolean) -> list[Comparison]:
        found: list[Comparison] = []
        if value.op == "comparison":
            found.append(value.values[0])
        for nested in value.values:
            if isinstance(nested, Boolean):
                found.extend(self.boolean_comparisons(nested))
        return found

    def materialize_feature(self, target: str, call: FeatureCall, node: ast.AST) -> Expression:
        call = self.apply_default_market_inputs(call, node)
        call = self.normalize_event_count_boundaries(call, node)
        call = FeatureCall(
            call.name,
            tuple(self.resolve_feature_input(value, node) for value in call.args),
            {
                key: self.resolve_feature_input(value, node)
                for key, value in call.kwargs.items()
            },
            raw=call.raw,
        )
        if call.raw is not None:
            output = self.explicit_output_name(target, call.args, call.kwargs)
            self.features[output] = call.raw
            return Expression(f"({output})", (output,))
        output = self.feature_output_name(target, call.args, call.kwargs, node)
        self.features[output] = self.serialize_call(call.name, call.args, call.kwargs)
        condition_semantics = None
        if call.name == "event_pulse":
            condition_semantics = "positive"
        elif call.name == "event_count":
            output_mode = call.kwargs.get("output", "completed")
            if isinstance(output_mode, Symbol):
                output_mode = output_mode.value
            if str(output_mode).strip().lower() == "active":
                condition_semantics = "positive"
        return Expression(
            f"({output})",
            (output,),
            condition_semantics=condition_semantics,
        )

    def normalize_event_count_boundaries(
        self,
        call: FeatureCall,
        node: ast.AST,
    ) -> FeatureCall:
        """Translate the readable ``start + end`` episode shorthand safely.

        Event pulses are sparse series, so adding them numerically is not a
        reliable event union (``1 + NaN`` is ``NaN``). In ``event_count`` the
        intent is nevertheless unambiguous: the left pulse opens the episode
        and the right pulse closes it. Translate that spelling to the engine's
        native, causal ``start_event``/``end_event`` form.
        """

        if call.name != "event_count" or "boundary_event" not in call.kwargs:
            return call

        kwargs = dict(call.kwargs)
        boundary = kwargs.get("boundary_event")
        if not isinstance(boundary, Expression):
            return call

        match = re.fullmatch(
            r"\[\(([^()]+)\)\s*\+\s*\(([^()]+)\)\]",
            boundary.text.strip(),
        )
        if match is None:
            return call
        if "start_event" in kwargs or "end_event" in kwargs:
            raise self.error(
                node,
                "event_count() cannot combine `boundary_event=start + end` "
                "with explicit start_event/end_event arguments.",
            )
        if "boundary_mode" in kwargs or "boundary_value" in kwargs:
            raise self.error(
                node,
                "`boundary_mode` and `boundary_value` apply only to a single "
                "repeating boundary. With `boundary_event=start + end`, use "
                "start_mode/start_value and end_mode/end_value.",
            )

        start_column, end_column = match.groups()
        kwargs.pop("boundary_event")
        kwargs["start_event"] = Expression(f"({start_column})", (start_column,))
        kwargs["end_event"] = Expression(f"({end_column})", (end_column,))
        return FeatureCall(call.name, call.args, kwargs, raw=call.raw)

    def apply_default_market_inputs(
        self,
        call: FeatureCall,
        node: ast.AST,
    ) -> FeatureCall:
        """Fill only market-derived feature inputs from the compact default.

        Semantic inputs such as points, events, levels, and thresholds are never
        invented.  Generic chart inputs (`source`, OHLCV) can safely inherit the
        selected chart, just as indicators do.
        """

        default_market = self.resolved_default_market()
        if call.raw is not None or default_market is None:
            return call
        positional = _FEATURE_POSITIONAL.get(call.name)
        if not positional:
            return call
        market_inputs = {"source", "open", "high", "low", "close", "volume"}
        supplied: dict[str, Any] = {}
        args = list(call.args)
        shifted = False
        if args and isinstance(args[0], (int, float)) and positional[0] in market_inputs:
            first_semantic = next(
                (index for index, name in enumerate(positional) if name not in market_inputs),
                None,
            )
            if first_semantic is not None and len(args) <= len(positional) - first_semantic:
                supplied.update(
                    zip(positional[first_semantic:first_semantic + len(args)], args)
                )
                shifted = True
        if not shifted:
            supplied.update(zip(positional, args))
        for key, value in call.kwargs.items():
            if key in supplied:
                raise self.error(node, f"{call.name}() repeats `{key}`.")
            supplied[key] = value

        inserted = False
        # Bare OHLCV names are valid compact aliases only when they occupy a
        # market-data parameter.  This preserves enum uses such as
        # ``direction=low`` while translating ``pivot_price(low, ...)`` and
        # ``event_pulse(close, ...)`` to real dataframe columns.
        ohlcv_names = {"open", "high", "low", "close", "volume"}
        for name, value in list(supplied.items()):
            if name not in market_inputs or not isinstance(value, Symbol):
                continue
            field = str(value.value).strip().lower()
            if field not in ohlcv_names:
                continue
            column = f"{default_market.prefix}_{field}"
            supplied[name] = Expression(f"({column})", (column,))
            inserted = True
        for name in positional:
            if name not in supplied and name in market_inputs:
                column_name = "close" if name == "source" else name
                column = f"{default_market.prefix}_{column_name}"
                supplied[name] = Expression(f"({column})", (column,))
                inserted = True
        if not shifted and not inserted:
            return call

        ordered = {
            name: supplied.pop(name)
            for name in positional
            if name in supplied
        }
        ordered.update(supplied)
        return FeatureCall(call.name, (), ordered, raw=call.raw)

    def resolve_feature_input(self, value: Any, node: ast.AST) -> Any:
        if isinstance(value, FeatureCall):
            return self.materialize_inline_feature(value, node)
        if isinstance(value, Expression) and value.column is None:
            if value.runtime:
                raise self.error(
                    node,
                    "Runtime portfolio or position values cannot be used as "
                    "historical dataframe feature inputs.",
                )
            self._inline_feature_counter += 1
            safe_name = f"inline_formula_{self._inline_feature_counter}"
            output_column = None
            if value.columns:
                parts = value.columns[0].split("_", 2)
                if len(parts) == 3 and parts[0] in _INTERVALS:
                    output_column = f"{parts[0]}_{parts[1]}_{safe_name}"
            kwargs: dict[str, Any] = {"expression": value.text}
            if output_column is not None:
                kwargs["output_column"] = output_column
            return self.materialize_feature(
                safe_name,
                FeatureCall("formula", (), kwargs),
                node,
            )
        if isinstance(value, list):
            return [self.resolve_feature_input(item, node) for item in value]
        if isinstance(value, tuple):
            return tuple(self.resolve_feature_input(item, node) for item in value)
        if isinstance(value, Mapping):
            return {
                key: self.resolve_feature_input(item, node)
                for key, item in value.items()
            }
        return value

    def explicit_output_name(self, target: str, args: Sequence[Any], kwargs: Mapping[str, Any]) -> str:
        output = kwargs.get("output_column") if kwargs else None
        return str(self.scalar(output)) if output is not None else target

    def feature_output_name(self, target: str, args: Sequence[Any], kwargs: Mapping[str, Any], node: ast.AST) -> str:
        explicit = kwargs.get("output_column")
        if explicit is not None:
            return str(self.scalar(explicit))
        referenced = _columns(args, tuple(kwargs.values()))
        for column in referenced:
            parts = column.split("_", 2)
            if len(parts) == 3 and parts[0] in _INTERVALS:
                return f"{parts[0]}_{parts[1]}_{target}"
        market_value = kwargs.get("market")
        if isinstance(market_value, Market):
            return f"{market_value.prefix}_{target}"
        default_market = self.resolved_default_market()
        if default_market is not None:
            return f"{default_market.prefix}_{target}"
        raise self.error(
            node,
            f"Cannot infer the market prefix for feature `{target}`. Reference a market row or pass output_column='interval_TICKER_name'.",
        )

    def serialize_call(
        self,
        name: str,
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
        *,
        state: bool = False,
    ) -> str:
        positional = _FEATURE_POSITIONAL.get(name, ())
        if state:
            positional = {
                "constant": ("value",), "multiply": ("source",),
                "linear_transform": ("source",), "clip": ("source",),
            }.get(name, ())
        if len(args) > len(positional):
            raise QuantScriptError(
                f"{name}() accepts named arguments here; positional argument {len(positional) + 1} has no unambiguous legacy name."
            )
        merged = {key: value for key, value in zip(positional, args)}
        for key, value in kwargs.items():
            if key == "output_column":
                continue
            if key in merged:
                raise QuantScriptError(f"{name}() repeats `{key}`.")
            merged[key] = value
        body = "; ".join(f"{key}={self.call_value(value)}" for key, value in merged.items())
        return f"{name}({body})"

    def call_value(self, value: Any) -> str:
        if isinstance(value, Expression):
            return value.text
        if isinstance(value, Symbol):
            return value.value
        if isinstance(value, (Market, Book)):
            return value.name
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return "none"
        if isinstance(value, str):
            return value if re.fullmatch(r"[A-Za-z0-9_.=-]+", value) else json.dumps(value)
        if isinstance(value, (int, float)):
            return str(value)
        raise QuantScriptError(f"Unsupported function argument {value!r}.")

    def is_state_call(self, args: Sequence[Any], kwargs: Mapping[str, Any]) -> bool:
        values = list(args) + list(kwargs.values())
        return not any(isinstance(value, Expression) and value.columns for value in values)

    def compile_ladder(self, name: str, values: Mapping[str, Any], node: ast.AST) -> dict[str, Any]:
        book = values.get("book")
        if not isinstance(book, Book):
            raise self.error(node, "ladder() requires book=<named book>.")
        activate = values.get("activate", values.get("signal", True))
        state = values.get("state")
        upper, lower = values.get("upper"), values.get("lower")
        size = values.get("size", values.get("size_each"))
        if not isinstance(size, Size):
            raise self.error(node, "ladder() requires a size such as activation_equity(2%).")
        state_all, state_any = self.runtime_groups(state) if state is not None else ([], [])
        return {
            "book": book.name,
            "activate_if": self.action_groups(self.as_boolean(activate, node)),
            "state_if_all": state_all,
            "state_if_any": state_any,
            "template": {
                "type": "price_ladder",
                "upper": _field_value(upper),
                "lower": _field_value(lower),
                "orders": int(self.scalar(values.get("orders", 1))),
                "spacing": str(self.scalar(values.get("spacing", "linear"))),
                "side": str(self.scalar(values.get("side", "buy"))),
                "size_each": dict(size.spec),
                **self.order_risk(values),
            },
        }

    def compile_order(self, name: str, values: Mapping[str, Any], node: ast.AST) -> dict[str, Any]:
        book = values.get("book")
        action = str(self.scalar(values.get("action", "open")))
        if action != "close_all" and not isinstance(book, Book):
            raise self.error(node, "order() requires book=<named book> unless action=close_all.")
        signal = values.get("signal")
        state = values.get("state", values.get("when") if signal is None else None)
        signal_if = self.action_groups(self.as_boolean(signal, node)) if signal is not None else []
        state_all, state_any = self.runtime_groups(state) if state is not None else ([], [])
        submit: dict[str, Any] = {
            "action": action,
            "order_type": str(self.scalar(values.get("order_type", "market"))),
        }
        if isinstance(book, Book):
            submit["book"] = book.name
        if action not in {"close", "close_all"}:
            size = values.get("size")
            if not isinstance(size, Size):
                raise self.error(node, "Transactional order() requires a size constructor.")
            submit["size"] = dict(size.spec)
        if "side" in values:
            submit["side"] = str(self.scalar(values["side"]))
        if "limit_price" in values:
            submit["limit_price"] = _field_value(values["limit_price"])
        risk = self.order_risk(values)
        if risk:
            submit["risk"] = risk["risk"]
        rule = {
            "id": name,
            "signal_if": signal_if,
            "state_if_all": state_all,
            "state_if_any": state_any,
            "trigger": str(self.scalar(values.get("trigger", "on_true_edge"))),
            "submit": submit,
        }
        if "repeat_every_bars" in values:
            rule["repeat_every_bars"] = int(self.scalar(values["repeat_every_bars"]))
        return rule

    def order_risk(self, values: Mapping[str, Any]) -> dict[str, Any]:
        risk: dict[str, Any] = {}
        if "sl" in values or "stop_loss" in values:
            risk["stop_loss_pct"] = float(self.scalar(values.get("sl", values.get("stop_loss"))))
        if "tp" in values or "take_profit" in values:
            risk["take_profit_pct"] = float(self.scalar(values.get("tp", values.get("take_profit"))))
        return {"risk": risk} if risk else {}

    def runtime_groups(self, value: Any) -> tuple[list[str], list[list[str]]]:
        boolean = value if isinstance(value, Boolean) else self.as_boolean(value, ast.Constant(None))
        groups = self.runtime_dnf(boolean)
        if len(groups) == 1:
            return groups[0], []
        return [], groups

    def runtime_dnf(self, boolean: Boolean, negate: bool = False) -> list[list[str]]:
        if boolean.op == "not":
            return self.runtime_dnf(boolean.values[0], not negate)
        if boolean.op == "runtime":
            condition: RuntimeCondition = boolean.values[0]
            operator = _invert_operator(condition.operator) if negate else condition.operator
            return [[f"{condition.left.text} {operator} {self.runtime_value(condition.right)}"]]
        if boolean.op == "constant":
            truth = bool(boolean.values[0]) ^ negate
            return [[]] if truth else []
        if boolean.op in {"and", "or"}:
            op = boolean.op
            if negate:
                op = "or" if op == "and" else "and"
            nested = [self.runtime_dnf(value, negate) for value in boolean.values]
            return self.combine_dnf(nested) if op == "and" else [group for groups in nested for group in groups]
        raise QuantScriptError("Active and portfolio-state conditions must compare runtime/state values.")

    def runtime_value(self, value: Any) -> str:
        if isinstance(value, Expression):
            return value.text
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
        raise QuantScriptError(f"Invalid runtime comparison value {value!r}.")

    def action_groups(self, boolean: Boolean) -> list[Any]:
        groups = self.action_dnf(boolean)
        normalized = [[self.action_clause(atom) for atom in group] for group in groups]
        return [group[0] if len(group) == 1 else group for group in normalized]

    def action_dnf(self, boolean: Boolean, negate: bool = False, inherited: Mapping[str, Any] | None = None) -> list[list[dict[str, Any]]]:
        inherited = dict(inherited or {})
        if boolean.op == "modifier":
            merged = {**inherited, **dict(boolean.options)}
            return self.action_dnf(boolean.values[0], negate, merged)
        if boolean.op == "not":
            return self.action_dnf(boolean.values[0], not negate, inherited)
        if boolean.op == "comparison":
            return [[{"comparisons": [boolean.values[0]], "truth": not negate, **inherited}]]
        if boolean.op == "constant":
            truth = bool(boolean.values[0]) ^ negate
            return [[]] if truth else []
        if boolean.op in {"and", "or"}:
            op = boolean.op
            if negate:
                op = "or" if op == "and" else "and"
            nested = [self.action_dnf(value, negate, inherited) for value in boolean.values]
            return self.combine_dnf(nested) if op == "and" else [group for groups in nested for group in groups]
        raise QuantScriptError("Entry, pause and exit rules must use dataframe comparisons.")

    @staticmethod
    def combine_dnf(groups: Sequence[list[list[Any]]]) -> list[list[Any]]:
        combined: list[list[Any]] = [[]]
        for alternatives in groups:
            combined = [left + right for left in combined for right in alternatives]
        return combined

    def action_clause(self, atom: Mapping[str, Any]) -> str:
        classes = [str(self.comparison_index(comparison)) for comparison in atom["comparisons"]]
        clause = f"({', '.join(classes)})_{'true' if atom.get('truth', True) else 'false'}"
        window = atom.get("window")
        if window:
            start, end, mode, count = window
            aliases = {"at_least": "min", "minimum": "min", "at_most": "max", "maximum": "max", "exactly": "exact"}
            clause += f"_{int(start)}-{int(end)}-ago_{aliases.get(str(mode), str(mode))}-{int(count)}"
        if atom.get("cross"):
            clause += "_cross"
        if atom.get("switch"):
            clause += "_switch"
        return clause

    def comparison_index(self, target: Comparison) -> int:
        for index, comparison in enumerate(self.comparisons, start=1):
            if comparison is target:
                return index
        raise QuantScriptError("Internal error: action references an unknown comparison.")

    def state_name(self, value: Any) -> str:
        if isinstance(value, Expression):
            return value.text.strip("()")
        if isinstance(value, Symbol):
            return value.value
        return str(self.scalar(value))

    def apply_config(self, values: Mapping[str, Any], node: ast.AST) -> None:
        for key, value in values.items():
            lowered = str(key).lower()
            if lowered in _RISK_KEYS:
                self.risk[_RISK_KEYS[lowered]] = float(self.scalar(value))
            elif lowered in {"trailing", "trailing_tp"}:
                if not isinstance(value, Mapping):
                    raise self.error(node, "trailing config must be trailing(...).")
                self.risk["trailing_tp"] = dict(value)
            elif lowered in {"name", "strategy_id"}:
                self.config["strategy_id"] = str(self.scalar(value))
            elif lowered == "direction":
                self.config["direction"] = str(self.scalar(value)).lower()
            elif lowered in {"execution", "execution_price", "price_col"}:
                expression = _expression(value)
                if not expression.column:
                    raise self.error(node, "config execution must be a close column.")
                self.config["execution_price_col"] = expression.column
            elif lowered == "max_trades_per_setup":
                self.config["max_trades_per_setup"] = int(self.scalar(value))
            else:
                self.config[str(key)] = self.json_value(value)

    def finish(self) -> dict[str, Any]:
        if not self.actions["entry"] and "entry_if" not in self.legacy:
            raise QuantScriptError("LiteScript requires at least one entry rule.")
        strategy: dict[str, Any] = {
            "strategy_id": str(self.config.get("strategy_id", "quant_script_strategy")),
            "direction": str(self.config.get("direction", "long")),
        }
        if self.features:
            strategy["features"] = dict(self.features)
        strategy["comparisons"] = [
            {
                "id": index,
                "class": str(index),
                "field_a": _field_value(comparison.field_a),
                "operator": comparison.operator,
                "field_b": _field_value(comparison.field_b),
                "cross": bool(comparison.cross),
                **(
                    {"lookback_tolerance": int(comparison.lookback_tolerance)}
                    if comparison.lookback_tolerance is not None else {}
                ),
            }
            for index, comparison in enumerate(self.comparisons, start=1)
        ]
        for action, legacy_key in (("entry", "entry_if"), ("pause", "pause_if"), ("exit", "exit_if")):
            groups: list[Any] = []
            for boolean in self.actions[action]:
                groups.extend(self.action_groups(boolean))
            strategy[legacy_key] = groups
        if self.active["buy"] or self.active["exit"]:
            active_conditions = {"buy_if_all": [], "buy_if_any": [], "exit_if_all": [], "exit_if_any": []}
            for action in ("buy", "exit"):
                combined = Boolean("or", tuple(self.active[action])) if len(self.active[action]) > 1 else (self.active[action][0] if self.active[action] else None)
                if combined is not None:
                    all_clauses, any_groups = self.runtime_groups(combined)
                    active_conditions[f"{action}_if_all"] = all_clauses
                    active_conditions[f"{action}_if_any"] = any_groups
            strategy["active_conditions"] = active_conditions
        if self.risk:
            strategy["risk_management"] = copy.deepcopy(self.risk)
        strategy.update(copy.deepcopy(self.config))
        execution = strategy.get("execution_price_col") or self.infer_execution_column()
        if execution:
            strategy["execution_price_col"] = execution
        if self.books or self.state_features or self.order_groups or self.order_rules:
            strategy["portfolio"] = {
                "markets": {
                    name: {"price_col": f"{market.prefix}_close"}
                    for name, market in self.markets.items()
                },
                "books": {
                    name: {"market": self.market_name(book.market)}
                    for name, book in self.books.items()
                },
                "state_features": dict(self.state_features),
                "order_groups": copy.deepcopy(self.order_groups),
                "order_rules": copy.deepcopy(self.order_rules),
                "constraints": {
                    "max_gross_exposure_pct": 100,
                    "insufficient_equity": "strict",
                    **self.json_value(self.constraints),
                },
            }
        # Exact legacy keys merge last. This is the explicit lossless guarantee
        # for obscure or future DSL fields while the normal syntax stays concise.
        strategy.update(self.json_value(copy.deepcopy(self.legacy)))
        return strategy

    def infer_execution_column(self) -> str | None:
        for comparison in self.comparisons:
            for value in (comparison.field_a, comparison.field_b):
                if isinstance(value, Expression):
                    for column in value.columns:
                        if column.endswith(("_close", "_close_kalman")):
                            return column
                        parts = column.split("_", 2)
                        if len(parts) == 3 and parts[0] in _INTERVALS:
                            return f"{parts[0]}_{parts[1]}_close"
        if self.markets:
            market = next(iter(self.markets.values()))
            return f"{market.prefix}_close"
        default_market = self.resolved_default_market()
        if default_market is not None:
            return f"{default_market.prefix}_close"
        for expression in self.features.values():
            match = re.search(r"\(([^()]+)_close(?:_kalman)?\)", expression)
            if match:
                return match.group(1)
        return None

    def market_name(self, market: Market) -> str:
        for name, candidate in self.markets.items():
            if candidate == market or candidate.prefix == market.prefix:
                return name
        raise QuantScriptError(f"Book market `{market.prefix}` must be assigned to a name first.")

    def scalar(self, value: Any) -> Any:
        if isinstance(value, Symbol):
            return value.value
        if isinstance(value, Asset):
            return value.ticker
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise QuantScriptError(f"Expected a scalar value, got {value!r}.")

    def json_value(self, value: Any) -> Any:
        if isinstance(value, Symbol):
            return value.value
        if isinstance(value, Expression):
            return value.text
        if isinstance(value, Size):
            return dict(value.spec)
        if isinstance(value, Market):
            return value.name
        if isinstance(value, Book):
            return value.name
        if isinstance(value, Mapping):
            return {str(self.scalar(key)): self.json_value(nested) for key, nested in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.json_value(nested) for nested in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise QuantScriptError(f"Cannot serialize {value!r} to the existing DSL.")

    def require_arity(self, node: ast.AST, args: Sequence[Any], count: int) -> None:
        if len(args) != count:
            raise self.error(node, f"Expected {count} positional argument(s), received {len(args)}.")


def compile_quant_script(source: str, *, validate: bool = False) -> dict[str, Any]:
    """Translate LiteScript into the existing PocketQuant strategy dictionary.

    ``validate=True`` forwards a deep copy to the existing backtester contract
    validator.  Translation itself never imports or mutates the backtester.
    """

    strategy = _Compiler(source).compile()
    if validate:
        from backtester_v5 import validate_strategy_contract

        return validate_strategy_contract(copy.deepcopy(strategy))
    return strategy


def translate_quant_script(source: str, *, validate: bool = False) -> dict[str, Any]:
    """Alias chosen for UI/compiler integrations."""

    return compile_quant_script(source, validate=validate)


def quant_script_to_json(source: str, *, validate: bool = False, indent: int = 2) -> str:
    """Return the translated existing DSL as deterministic formatted JSON."""

    return json.dumps(
        compile_quant_script(source, validate=validate),
        indent=indent,
        ensure_ascii=False,
    )


def compile_litescript(source: str, *, validate: bool = False) -> dict[str, Any]:
    """Public product-named alias for :func:`compile_quant_script`."""

    return compile_quant_script(source, validate=validate)


def litescript_to_json(
    source: str,
    *,
    validate: bool = False,
    indent: int = 2,
) -> str:
    """Translate LiteScript and return formatted existing Quant Script JSON."""

    return quant_script_to_json(source, validate=validate, indent=indent)


__all__ = [
    "QuantScriptError",
    "normalize_litescript_source",
    "compile_quant_script",
    "compile_litescript",
    "translate_quant_script",
    "quant_script_to_json",
    "litescript_to_json",
]
