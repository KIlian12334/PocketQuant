"""Extensible, causal feature compiler for PocketQuant.

Feature syntax:
    "features": {
        "15m_BTC-USD_atr":
            "atr(high=(15m_BTC-USD_high); low=(15m_BTC-USD_low); "
            "close=(15m_BTC-USD_close); lookback=14)"
    }

Every public feature materializes one numeric dataframe column. Dependencies are
resolved topologically. Sparse structural observations use NaN; documented state
functions use numeric state codes.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import re
from typing import Any, Callable

import numpy as np
import pandas as pd


_CALL_RE = re.compile(r"^\s*(?P<name>[A-Za-z][A-Za-z0-9_]*)\s*\((?P<body>.*)\)\s*$", re.S)
_COLUMN_RE = re.compile(r"^\((?P<name>[^()]+)\)$")
_COLUMN_ANY_RE = re.compile(r"\(([^()]+)\)")
_VALID_OUTPUT_RE = re.compile(r"^[A-Za-z0-9=._-]+$")


@dataclass(frozen=True)
class FeatureSpec:
    output: str
    function: str
    arguments: dict[str, Any]
    expression: str


@dataclass(frozen=True)
class FeatureFunction:
    function: Callable[[pd.DataFrame, dict[str, Any]], pd.Series]
    description: str


FEATURE_REGISTRY: dict[str, FeatureFunction] = {}
_FEATURE_METADATA_ATTR = "_pocketquant_feature_metadata"


def register_feature(name: str, description: str):
    def decorator(function):
        FEATURE_REGISTRY[name] = FeatureFunction(function=function, description=description)
        return function
    return decorator


def _split_top_level(text: str, delimiter: str = ";") -> list[str]:
    parts, current = [], []
    paren = bracket = 0
    quote = None
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
        elif char == "(":
            paren += 1
            current.append(char)
        elif char == ")":
            paren -= 1
            current.append(char)
        elif char == "[":
            bracket += 1
            current.append(char)
        elif char == "]":
            bracket -= 1
            current.append(char)
        elif char == delimiter and paren == 0 and bracket == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if quote or paren != 0 or bracket != 0:
        raise ValueError("Feature expression contains unbalanced quotes or brackets.")
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_value(text: str) -> Any:
    value = text.strip()
    column_match = _COLUMN_RE.fullmatch(value)
    if column_match:
        return {"column": column_match.group("name").strip()}
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        return float(value) if any(token in value.lower() for token in (".", "e")) else int(value)
    except ValueError:
        return value


def parse_feature_expression(output: str, expression: str) -> FeatureSpec:
    if not isinstance(output, str) or not _VALID_OUTPUT_RE.fullmatch(output.strip()):
        raise ValueError(f"Invalid feature output column `{output}`.")
    if not isinstance(expression, str):
        raise ValueError(f"Feature `{output}` must be a function-expression string.")
    match = _CALL_RE.fullmatch(expression)
    if not match:
        raise ValueError(f"Feature `{output}` is not a valid function call: {expression}")
    arguments: dict[str, Any] = {}
    body = match.group("body").strip()
    for part in _split_top_level(body) if body else []:
        if "=" not in part:
            raise ValueError(f"Feature `{output}` argument `{part}` must use name=value.")
        key, raw_value = part.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key):
            raise ValueError(f"Feature `{output}` has invalid argument name `{key}`.")
        if key in arguments:
            raise ValueError(f"Feature `{output}` repeats argument `{key}`.")
        arguments[key] = _parse_value(raw_value)
    return FeatureSpec(output.strip(), match.group("name"), arguments, expression)


def parse_features(features: Any) -> list[FeatureSpec]:
    if features in (None, {}):
        return []
    if not isinstance(features, dict):
        raise ValueError("Strategy DSL validation failed: `features` must be a JSON object.")
    return [parse_feature_expression(output, expression) for output, expression in features.items()]


def feature_expression_strings(features: Any) -> list[str]:
    if not isinstance(features, dict):
        return []
    return [str(value) for value in features.values() if isinstance(value, str)]


def feature_referenced_columns(features: Any) -> list[str]:
    columns: list[str] = []
    for expression in feature_expression_strings(features):
        columns.extend(match.strip() for match in _COLUMN_ANY_RE.findall(expression))
    return columns


def _dependencies(spec: FeatureSpec, outputs: set[str]) -> set[str]:
    dependencies = {
        value["column"]
        for value in spec.arguments.values()
        if isinstance(value, dict) and "column" in value and value["column"] in outputs
    }
    for value in spec.arguments.values():
        if isinstance(value, str):
            dependencies.update(
                column.strip()
                for column in _COLUMN_ANY_RE.findall(value)
                if column.strip() in outputs
            )
    return dependencies


def order_feature_specs(specs: list[FeatureSpec]) -> list[list[FeatureSpec]]:
    by_output = {spec.output: spec for spec in specs}
    if len(by_output) != len(specs):
        raise ValueError("Feature output names must be unique.")
    outputs = set(by_output)
    remaining, resolved, levels = dict(by_output), set(), []
    while remaining:
        ready = [
            spec for spec in remaining.values()
            if _dependencies(spec, outputs).issubset(resolved)
        ]
        if not ready:
            cycle = ", ".join(sorted(remaining))
            raise ValueError(f"Feature dependency cycle detected among: {cycle}")
        ready.sort(key=lambda spec: spec.output)
        levels.append(ready)
        for spec in ready:
            resolved.add(spec.output)
            remaining.pop(spec.output)
    return levels


def validate_features(features: Any) -> list[FeatureSpec]:
    specs = parse_features(features)
    for spec in specs:
        if spec.function not in FEATURE_REGISTRY:
            available = ", ".join(sorted(FEATURE_REGISTRY))
            raise ValueError(
                f"Unknown feature function `{spec.function}` for `{spec.output}`. "
                f"Available functions: {available}"
            )
    order_feature_specs(specs)
    return specs


def _evaluate_formula_series(df: pd.DataFrame, expression: str) -> pd.Series:
    """Evaluate the DSL's restricted row arithmetic without Python execution."""

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Feature formula must be non-empty text.")

    columns: dict[str, pd.Series] = {}

    def replace_column(match: re.Match[str]) -> str:
        column = match.group(1).strip()
        if column not in df.columns:
            raise KeyError(f"Feature input column not found: {column}")
        placeholder = f"column_{len(columns)}"
        columns[placeholder] = pd.to_numeric(df[column], errors="coerce")
        return placeholder

    normalized = _COLUMN_ANY_RE.sub(replace_column, expression.strip())
    normalized = normalized.replace("[", "(").replace("]", ")")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Feature formula contains invalid arithmetic syntax.") from exc

    binary_operators = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
    }

    def evaluate(node: ast.AST) -> pd.Series | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Name) and node.id in columns:
            return columns[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            operation = next(
                (
                    function
                    for kind, function in binary_operators.items()
                    if isinstance(node.op, kind)
                ),
                None,
            )
            if operation is not None:
                return operation(evaluate(node.left), evaluate(node.right))
        raise ValueError(
            "Feature formulas permit only numerical columns, constants, "
            "parentheses, and +, -, * or /."
        )

    result = evaluate(tree)
    if not isinstance(result, pd.Series):
        result = pd.Series(float(result), index=df.index, dtype=float)
    return pd.to_numeric(result, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _series(df: pd.DataFrame, arguments: dict[str, Any], key: str, *, required: bool = True) -> pd.Series:
    value = arguments.get(key)
    if isinstance(value, dict) and "column" in value:
        column = value["column"]
        if column not in df.columns:
            raise KeyError(f"Feature input column not found: {column}")
        return pd.to_numeric(df[column], errors="coerce")
    if value is not None and isinstance(value, (int, float, bool)):
        return pd.Series(float(value), index=df.index, dtype=float)
    if isinstance(value, str) and _COLUMN_ANY_RE.search(value):
        return _evaluate_formula_series(df, value)
    if required:
        raise ValueError(f"Feature requires numerical input `{key}`.")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _number(arguments: dict[str, Any], key: str, default: float | None = None) -> float:
    value = arguments.get(key, default)
    if value is None or isinstance(value, dict):
        raise ValueError(f"Feature parameter `{key}` must be numerical.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Feature parameter `{key}` must be numerical.") from exc


def _integer(arguments: dict[str, Any], key: str, default: int | None = None, minimum: int = 1) -> int:
    value = int(_number(arguments, key, default))
    if value < minimum:
        raise ValueError(f"Feature parameter `{key}` must be at least {minimum}.")
    return value


def _text(arguments: dict[str, Any], key: str, default: str) -> str:
    value = arguments.get(key, default)
    if isinstance(value, dict):
        raise ValueError(f"Feature parameter `{key}` must be text.")
    return str(value).strip().lower()


def _normalizer(df: pd.DataFrame, arguments: dict[str, Any]) -> pd.Series | None:
    if "normalizer" not in arguments:
        return None
    return _series(df, arguments, "normalizer").replace(0, np.nan)


def _normalize(values: pd.Series, normalizer: pd.Series | None) -> pd.Series:
    return values if normalizer is None else values / normalizer


def _event_mask(source: pd.Series, mode: str, value: float = 1.0) -> pd.Series:
    """Return a causal Boolean mask for a numerical event representation."""
    finite = source.notna() & np.isfinite(source)
    if mode == "finite":
        return finite
    if mode == "positive":
        return finite & (source > value)
    if mode == "equals":
        return finite & np.isclose(source, value)
    if mode == "rising_edge":
        condition = finite & np.isclose(source, value)
        return condition & ~condition.shift(1, fill_value=False)
    raise ValueError(
        "Event mode must be `finite`, `positive`, `equals`, or `rising_edge`."
    )


def _rolling_regression(source: pd.Series, lookback: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    values = source.to_numpy(dtype=float)
    fitted = np.full(len(values), np.nan)
    slopes = np.full(len(values), np.nan)
    scores = np.full(len(values), np.nan)
    x = np.arange(lookback, dtype=float)
    for i in range(lookback - 1, len(values)):
        y = values[i - lookback + 1:i + 1]
        mask = np.isfinite(y)
        if mask.sum() < max(2, lookback // 2):
            continue
        coefficient = np.polyfit(x[mask], y[mask], 1)
        prediction = np.polyval(coefficient, x[mask])
        residual = float(np.sum((y[mask] - prediction) ** 2))
        total = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
        fitted[i] = np.polyval(coefficient, lookback - 1)
        slopes[i] = coefficient[0]
        scores[i] = 1.0 if total == 0 and residual == 0 else (1.0 - residual / total if total else 0.0)
    index = source.index
    return pd.Series(fitted, index=index), pd.Series(slopes, index=index), pd.Series(scores, index=index)


def _fit_line(x: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    if method == "last_two_points":
        x, y = x[-2:], y[-2:]
    if method == "robust_regression" and len(x) >= 3:
        slopes = [
            (y[j] - y[i]) / (x[j] - x[i])
            for i in range(len(x))
            for j in range(i + 1, len(x))
            if x[j] != x[i]
        ]
        slope = float(np.median(slopes))
        intercept = float(np.median(y - slope * x))
        return np.array([slope, intercept])
    # Quantile lines are anchored to the requested residual quantile after an
    # ordinary least-squares slope. This is deterministic and dependency-free.
    coefficient = np.polyfit(x, y, 1)
    return coefficient


@register_feature("true_range", "Current true range.")
def feature_true_range(df, a):
    high, low, close = _series(df, a, "high"), _series(df, a, "low"), _series(df, a, "close")
    return pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)


@register_feature("atr", "Causal rolling average true range.")
def feature_atr(df, a):
    return feature_true_range(df, a).rolling(_integer(a, "lookback", 14), min_periods=_integer(a, "lookback", 14)).mean()


@register_feature(
    "linear_transform",
    "Candle-by-candle linear transformation of another numerical feature, with optional bounds.",
)
def feature_linear_transform(df, a):
    source = _series(df, a, "source")
    multiplier = _number(a, "multiplier", 1.0)
    offset = _number(a, "offset", 0.0)
    out = source * multiplier + offset
    minimum = _number(a, "minimum") if "minimum" in a and a.get("minimum") is not None else None
    maximum = _number(a, "maximum") if "maximum" in a and a.get("maximum") is not None else None
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("Feature parameter `minimum` may not exceed `maximum`.")
    return out.clip(lower=minimum, upper=maximum)


@register_feature(
    "formula",
    "Safe candle-by-candle arithmetic over numerical rows; LiteScript creates this automatically for +, -, * and / inputs.",
)
def feature_formula(df, a):
    expression = a.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Feature parameter `expression` must be non-empty text.")
    return _evaluate_formula_series(df, expression)


@register_feature(
    "observation_statistic",
    "Statistic over the latest finite sparse observations, equally weighted regardless of candle spacing.",
)
def feature_observation_statistic(df, a):
    source = _series(df, a, "source")
    statistic = _text(a, "statistic", "mean")
    if statistic not in {"mean", "median", "min", "max", "std", "percentile"}:
        raise ValueError(
            "observation_statistic statistic must be mean, median, min, max, std, or percentile."
        )
    observations = _integer(a, "observations", 10)
    minimum_observations = _integer(a, "minimum_observations", 1)
    if minimum_observations > observations:
        raise ValueError(
            "observation_statistic minimum_observations may not exceed observations."
        )
    percentile = _number(a, "percentile", 50)
    if not 0 <= percentile <= 100:
        raise ValueError("observation_statistic percentile must be between 0 and 100.")
    rounding = _text(a, "rounding", "none")
    if rounding not in {"none", "floor", "ceil", "nearest"}:
        raise ValueError(
            "observation_statistic rounding must be none, floor, ceil, or nearest."
        )
    output = _text(a, "output", "value")
    if output not in {"value", "count", "update"}:
        raise ValueError("observation_statistic output must be value, count, or update.")
    minimum = _number(a, "minimum") if "minimum" in a and a.get("minimum") is not None else None
    maximum = _number(a, "maximum") if "maximum" in a and a.get("maximum") is not None else None
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("Feature parameter `minimum` may not exceed `maximum`.")

    values: list[float] = []
    held_value = np.nan
    held_count = 0
    value_output = np.full(len(df), np.nan)
    count_output = np.full(len(df), np.nan)
    update_output = np.full(len(df), np.nan)

    for i, raw_value in enumerate(source):
        updated = np.isfinite(raw_value)
        if updated:
            values.append(float(raw_value))
            values = values[-observations:]
            held_count = len(values)
            if held_count >= minimum_observations:
                sample = np.asarray(values, dtype=float)
                if statistic == "mean":
                    held_value = float(np.mean(sample))
                elif statistic == "median":
                    held_value = float(np.median(sample))
                elif statistic == "min":
                    held_value = float(np.min(sample))
                elif statistic == "max":
                    held_value = float(np.max(sample))
                elif statistic == "std":
                    held_value = float(np.std(sample, ddof=0))
                else:
                    held_value = float(np.percentile(sample, percentile))

                if rounding == "floor":
                    held_value = float(np.floor(held_value))
                elif rounding == "ceil":
                    held_value = float(np.ceil(held_value))
                elif rounding == "nearest":
                    held_value = float(np.floor(held_value + 0.5))
                held_value = float(np.clip(held_value, minimum, maximum))
                update_output[i] = held_value

        if np.isfinite(held_value):
            value_output[i] = held_value
        if held_count:
            count_output[i] = float(held_count)

    results = {
        "value": value_output,
        "count": count_output,
        "update": update_output,
    }
    return pd.Series(results[output], index=df.index)


@register_feature("rolling_min", "Rolling minimum.")
def feature_rolling_min(df, a):
    return _series(df, a, "source").rolling(_integer(a, "lookback"), min_periods=_integer(a, "lookback")).min()


@register_feature("rolling_max", "Rolling maximum.")
def feature_rolling_max(df, a):
    return _series(df, a, "source").rolling(_integer(a, "lookback"), min_periods=_integer(a, "lookback")).max()


@register_feature("rolling_mean", "Rolling mean.")
def feature_rolling_mean(df, a):
    return _series(df, a, "source").rolling(_integer(a, "lookback"), min_periods=_integer(a, "lookback")).mean()


@register_feature("rolling_std", "Rolling standard deviation.")
def feature_rolling_std(df, a):
    return _series(df, a, "source").rolling(_integer(a, "lookback"), min_periods=_integer(a, "lookback")).std(ddof=0)


@register_feature("rolling_mad", "Rolling median absolute deviation.")
def feature_rolling_mad(df, a):
    n = _integer(a, "lookback")
    return _series(df, a, "source").rolling(n, min_periods=n).apply(
        lambda x: np.median(np.abs(x - np.median(x))), raw=True
    )


@register_feature("rolling_volatility", "Rolling standard deviation of returns.")
def feature_rolling_volatility(df, a):
    source, n = _series(df, a, "source"), _integer(a, "lookback")
    returns = source.pct_change(fill_method=None)
    return returns.rolling(n, min_periods=n).std(ddof=0) * 100.0


@register_feature("rolling_percentile", "Causal percentile rank inside a rolling window.")
def feature_rolling_percentile(df, a):
    n = _integer(a, "lookback")
    return _series(df, a, "source").rolling(n, min_periods=n).apply(
        lambda x: 100.0 * float(np.sum(x[:-1] <= x[-1])) / max(1, len(x) - 1), raw=True
    )


@register_feature("zscore", "Rolling z-score.")
def feature_zscore(df, a):
    source, n = _series(df, a, "source"), _integer(a, "lookback")
    return (source - source.rolling(n, min_periods=n).mean()) / source.rolling(n, min_periods=n).std(ddof=0).replace(0, np.nan)


@register_feature("normalized_distance", "Signed distance divided by an optional normalizer.")
def feature_normalized_distance(df, a):
    out = _series(df, a, "source") - _series(df, a, "reference")
    if not bool(a.get("signed", True)):
        out = out.abs()
    return _normalize(out, _normalizer(df, a))


@register_feature("change", "Change over a fixed number of completed bars.")
def feature_change(df, a):
    source, bars = _series(df, a, "source"), _integer(a, "bars", 1)
    out = source - source.shift(bars)
    if _text(a, "unit", "price") == "percent":
        out = out / source.shift(bars).replace(0, np.nan) * 100.0
    return _normalize(out, _normalizer(df, a))


@register_feature("slope", "Rolling linear-regression slope.")
def feature_slope(df, a):
    source, n = _series(df, a, "source"), _integer(a, "lookback")
    _, slope, _ = _rolling_regression(source, n)
    unit = _text(a, "unit", "price_per_bar")
    if unit == "percent_per_bar":
        slope = slope / source.shift(n - 1).replace(0, np.nan) * 100.0
    elif unit == "atr_per_bar":
        slope = _normalize(slope, _normalizer(df, a))
    return slope


@register_feature("acceleration", "Change in rolling slope.")
def feature_acceleration(df, a):
    slope = feature_slope(df, a)
    bars = _integer(a, "acceleration_bars", 1)
    return (slope - slope.shift(bars)) / bars


@register_feature("path_length", "Sum of absolute bar-to-bar movement.")
def feature_path_length(df, a):
    n = _integer(a, "lookback")
    return _normalize(_series(df, a, "source").diff().abs().rolling(n, min_periods=n).sum(), _normalizer(df, a))


@register_feature("movement_efficiency", "Net displacement divided by total path length.")
def feature_movement_efficiency(df, a):
    source, n = _series(df, a, "source"), _integer(a, "lookback")
    return (source - source.shift(n)).abs() / source.diff().abs().rolling(n, min_periods=n).sum().replace(0, np.nan)


@register_feature("direction_changes", "Count of meaningful direction changes.")
def feature_direction_changes(df, a):
    source, n = _series(df, a, "source"), _integer(a, "lookback")
    delta = source.diff()
    normalizer = _normalizer(df, a)
    threshold = _number(a, "minimum_change", 0.0)
    if normalizer is not None:
        delta = delta / normalizer
    signs = np.sign(delta.where(delta.abs() >= threshold, 0.0))
    changes = ((signs != 0) & (signs.shift(1) != 0) & (signs != signs.shift(1))).astype(float)
    return changes.rolling(n, min_periods=n).sum()


@register_feature("candle_body", "Signed or absolute candle body.")
def feature_candle_body(df, a):
    out = _series(df, a, "close") - _series(df, a, "open")
    return out if bool(a.get("signed", False)) else out.abs()


@register_feature("candle_range", "Candle high-low range.")
def feature_candle_range(df, a):
    return _series(df, a, "high") - _series(df, a, "low")


@register_feature("upper_wick", "Upper candle wick.")
def feature_upper_wick(df, a):
    return _series(df, a, "high") - pd.concat([_series(df, a, "open"), _series(df, a, "close")], axis=1).max(axis=1)


@register_feature("lower_wick", "Lower candle wick.")
def feature_lower_wick(df, a):
    return pd.concat([_series(df, a, "open"), _series(df, a, "close")], axis=1).min(axis=1) - _series(df, a, "low")


@register_feature("body_to_range", "Absolute body divided by candle range.")
def feature_body_to_range(df, a):
    return feature_candle_body(df, a) / feature_candle_range(df, a).replace(0, np.nan)


@register_feature("close_location", "Close position inside candle range from 0 to 1.")
def feature_close_location(df, a):
    low = _series(df, a, "low")
    return (_series(df, a, "close") - low) / (_series(df, a, "high") - low).replace(0, np.nan)


@register_feature("candle_overlap", "Overlap with the preceding candle as fraction or price.")
def feature_candle_overlap(df, a):
    high, low = _series(df, a, "high"), _series(df, a, "low")
    overlap = (pd.concat([high, high.shift(1)], axis=1).min(axis=1) - pd.concat([low, low.shift(1)], axis=1).max(axis=1)).clip(lower=0)
    return overlap / (high.shift(1) - low.shift(1)).replace(0, np.nan) if _text(a, "output", "percentage") == "percentage" else overlap


@register_feature("gap_size", "Directional gap from the preceding bar.")
def feature_gap_size(df, a):
    high, low = _series(df, a, "high"), _series(df, a, "low")
    return (low - high.shift(1)).clip(lower=0) if _text(a, "direction", "up") in {"up", "bullish"} else (low.shift(1) - high).clip(lower=0)


@register_feature("pivot_price", "Causally confirmed pivot price.")
def feature_pivot_price(df, a):
    source = _series(df, a, "source")
    left, right = _integer(a, "left_bars", 5), _integer(a, "right_bars", 3, minimum=0)
    direction = _text(a, "direction", "high")
    values = source.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    normalizer = _normalizer(df, a)
    norm_values = normalizer.to_numpy(dtype=float) if normalizer is not None else None
    prominence = _number(a, "min_prominence", 0.0)
    separation = _integer(a, "min_separation_bars", 1)
    last_origin = -10**9
    for known_i in range(left + right, len(values)):
        origin = known_i - right
        value = values[origin]
        window = values[origin - left:origin + right + 1]
        if not np.isfinite(value) or not np.isfinite(window).all():
            continue
        is_pivot = value >= np.max(window) if direction == "high" else value <= np.min(window)
        opposing = np.min(window) if direction == "high" else np.max(window)
        magnitude = abs(value - opposing)
        unit = norm_values[origin] if norm_values is not None else 1.0
        if is_pivot and origin - last_origin >= separation and np.isfinite(unit) and magnitude >= prominence * unit:
            out[known_i] = value
            last_origin = origin
    return pd.Series(out, index=df.index)


@register_feature("last_pivot_price", "Most recently confirmed pivot, expiring after max_age.")
def feature_last_pivot_price(df, a):
    source, age = _series(df, a, "pivots"), _integer(a, "max_age", 100)
    held = source.ffill(limit=age)
    return held


@register_feature("pivot_age", "Bars since the latest sparse pivot.")
def feature_pivot_age(df, a):
    source = _series(df, a, "pivots")
    out, age = np.full(len(source), np.nan), math.inf
    for i, value in enumerate(source):
        if np.isfinite(value):
            age = 0
        elif age != math.inf:
            age += 1
        if age != math.inf:
            out[i] = age
    return pd.Series(out, index=df.index)


@register_feature("pivot_spacing", "Bars between confirmed pivots.")
def feature_pivot_spacing(df, a):
    source, out, previous = _series(df, a, "pivots"), np.full(len(df), np.nan), None
    for i, value in enumerate(source):
        if np.isfinite(value):
            if previous is not None:
                out[i] = i - previous
            previous = i
    return pd.Series(out, index=df.index)


@register_feature("pivot_prominence", "Pivot movement relative to the previous pivot.")
def feature_pivot_prominence(df, a):
    points = _series(df, a, "pivots")
    sparse = points.dropna()
    out = pd.Series(np.nan, index=df.index)
    out.loc[sparse.index] = sparse.diff().abs()
    return _normalize(out, _normalizer(df, a))


def _combined_sparse_points(highs: pd.Series, lows: pd.Series) -> list[tuple[int, float, int]]:
    points = []
    for i in range(len(highs)):
        if np.isfinite(highs.iloc[i]):
            points.append((i, float(highs.iloc[i]), 1))
        if np.isfinite(lows.iloc[i]):
            points.append((i, float(lows.iloc[i]), -1))
    return sorted(points)


@register_feature("swing_size", "Size of the latest confirmed alternating-pivot swing.")
def feature_swing_size(df, a):
    highs, lows = _series(df, a, "pivot_highs"), _series(df, a, "pivot_lows")
    out, previous = np.full(len(df), np.nan), None
    normalizer = _normalizer(df, a)
    for i, price, kind in _combined_sparse_points(highs, lows):
        if previous is not None and previous[2] != kind:
            value = abs(price - previous[1])
            if normalizer is not None:
                unit = normalizer.iloc[i]
                value = value / unit if np.isfinite(unit) and unit else np.nan
            out[i] = value
        previous = (i, price, kind)
    return pd.Series(out, index=df.index)


@register_feature("swing_duration", "Bars in the latest confirmed alternating-pivot swing.")
def feature_swing_duration(df, a):
    highs, lows = _series(df, a, "pivot_highs"), _series(df, a, "pivot_lows")
    out, previous = np.full(len(df), np.nan), None
    for i, price, kind in _combined_sparse_points(highs, lows):
        if previous is not None and previous[2] != kind:
            out[i] = i - previous[0]
        previous = (i, price, kind)
    return pd.Series(out, index=df.index)


@register_feature("swing_direction", "Latest confirmed swing direction: +1 up, -1 down.")
def feature_swing_direction(df, a):
    highs, lows = _series(df, a, "pivot_highs"), _series(df, a, "pivot_lows")
    out, previous = np.zeros(len(df)), None
    current = 0.0
    for i, price, kind in _combined_sparse_points(highs, lows):
        if previous is not None and previous[2] != kind:
            current = 1.0 if price > previous[1] else -1.0
        out[i:] = current
        previous = (i, price, kind)
    return pd.Series(out, index=df.index)


@register_feature("filter_points", "Filter sparse points by distance and separation.")
def feature_filter_points(df, a):
    points, out = _series(df, a, "points"), pd.Series(np.nan, index=df.index)
    min_distance, min_sep = _number(a, "min_distance", 0), _integer(a, "min_separation_bars", 1)
    normalizer, last_i, last_value = _normalizer(df, a), None, None
    for i, value in enumerate(points):
        if not np.isfinite(value):
            continue
        unit = float(normalizer.iloc[i]) if normalizer is not None else 1.0
        if not np.isfinite(unit):
            continue
        if last_i is None or (i - last_i >= min_sep and abs(value - last_value) >= min_distance * unit):
            out.iloc[i], last_i, last_value = value, i, value
    return out


FEATURE_REGISTRY["significant_swing_price"] = FeatureFunction(
    feature_filter_points, "Filter sparse swings by normalized distance and separation."
)


@register_feature("select_points", "Select recent, highest, lowest, or prominent sparse points.")
def feature_select_points(df, a):
    points, count = _series(df, a, "points"), _integer(a, "count", 5)
    selection, output = _text(a, "selection", "most_recent"), _text(a, "output", "price")
    max_age = _integer(a, "max_age", 300)
    observed, out = [], np.full(len(df), np.nan)
    for i, value in enumerate(points):
        if np.isfinite(value):
            observed.append((i, float(value)))
        active = [(j, p) for j, p in observed if i - j <= max_age]
        if not active:
            continue
        if selection == "highest":
            chosen = max(active, key=lambda item: item[1])
        elif selection == "lowest":
            chosen = min(active, key=lambda item: item[1])
        else:
            chosen = active[-min(count, len(active))]
        out[i] = chosen[1] if output == "price" else i - chosen[0]
    return pd.Series(out, index=df.index)


@register_feature(
    "trend_points",
    "Filter sparse points into higher/lower structural sequences; direct trendline fitting uses every causally known point in the confirmed current sequence.",
)
def feature_trend_points(df, a):
    points, out = _series(df, a, "points"), pd.Series(np.nan, index=df.index)
    direction = _text(a, "direction", "up")
    min_points, min_duration = _integer(a, "min_points", 3), _integer(a, "min_trend_duration", 1)
    max_duration = _integer(a, "max_trend_duration", 10**9)
    min_move = _number(a, "min_total_movement", 0)
    normalizer, sequence = _normalizer(df, a), []
    accepted = pd.Series(np.nan, index=df.index)
    sequence_ids = pd.Series(np.nan, index=df.index)
    confirmed = pd.Series(0.0, index=df.index)
    sequence_id = 0
    latest_unit = 1.0
    for i, value in enumerate(points):
        if np.isfinite(value):
            continues = (
                not sequence
                or (value > sequence[-1][1] if direction == "up" else value < sequence[-1][1])
            )
            if not continues:
                sequence_id += 1
                sequence = []
            sequence.append((i, float(value)))
            accepted.iloc[i] = float(value)
            unit = float(normalizer.iloc[i]) if normalizer is not None else 1.0
            latest_unit = unit

        if not sequence:
            continue
        sequence_ids.iloc[i] = float(sequence_id)
        duration = sequence[-1][0] - sequence[0][0]
        movement = (
            abs(sequence[-1][1] - sequence[0][1]) / latest_unit
            if np.isfinite(latest_unit) and latest_unit
            else 0
        )
        is_confirmed = (
            len(sequence) >= min_points
            and min_duration <= duration <= max_duration
            and movement >= min_move
        )
        confirmed.iloc[i] = float(is_confirmed)
        if np.isfinite(value) and is_confirmed:
            out.iloc[i] = value

    output_column = str(a.get("__output_column", "")).strip()
    if output_column:
        metadata = df.attrs.setdefault(_FEATURE_METADATA_ATTR, {})
        metadata[output_column] = {
            "kind": "trend_points",
            "accepted_points": accepted,
            "sequence_id": sequence_ids,
            "confirmed": confirmed,
        }
    return out


def _sparse_line(df, a) -> dict[str, pd.Series]:
    points_argument = a.get("points")
    points_column = (
        str(points_argument.get("column", "")).strip()
        if isinstance(points_argument, dict)
        else ""
    )
    metadata = df.attrs.get(_FEATURE_METADATA_ATTR, {}).get(points_column, {})
    uses_trend_sequence = metadata.get("kind") == "trend_points"
    points = (
        pd.to_numeric(metadata["accepted_points"], errors="coerce")
        if uses_trend_sequence
        else _series(df, a, "points")
    )
    sequence_ids = metadata.get("sequence_id") if uses_trend_sequence else None
    confirmed_sequence = metadata.get("confirmed") if uses_trend_sequence else None
    min_points, max_points = _integer(a, "min_points", 2), _integer(a, "max_points", 8)
    max_age = _integer(a, "max_age", 150)
    method, output = _text(a, "method", "linear_regression"), _text(a, "output", "price")
    point_list: list[tuple[int, float]] = []
    active_sequence_id = None
    price = np.full(len(df), np.nan)
    slope = np.full(len(df), np.nan)
    score = np.full(len(df), np.nan)
    count = np.full(len(df), np.nan)
    age = np.full(len(df), np.nan)
    total_change_pct = np.full(len(df), np.nan)
    min_fit_score = _number(a, "min_fit_score", 0.0)
    for i, value in enumerate(points):
        if uses_trend_sequence:
            sequence_id = sequence_ids.iloc[i]
            if np.isfinite(sequence_id) and sequence_id != active_sequence_id:
                point_list = []
                active_sequence_id = float(sequence_id)
        if np.isfinite(value):
            point_list.append((i, float(value)))
            point_list = point_list[-max_points:]
        if uses_trend_sequence and not bool(confirmed_sequence.iloc[i]):
            continue
        active = [(x, y) for x, y in point_list if i - x <= max_age]
        if len(active) < min_points:
            continue
        x, y = np.array([p[0] for p in active], float), np.array([p[1] for p in active], float)
        if method == "last_two_points":
            x, y = x[-2:], y[-2:]
        coefficient = _fit_line(x, y, method)
        if method == "quantile_regression":
            quantile = _number(a, "quantile", 0.5)
            coefficient[1] += float(np.quantile(y - np.polyval(coefficient, x), quantile))
        prediction = np.polyval(coefficient, x)
        residual, total = np.sum((y - prediction) ** 2), np.sum((y - y.mean()) ** 2)
        fitted_price, fitted_slope = np.polyval(coefficient, i), coefficient[0]
        fitted_score = 1.0 if total == 0 and residual == 0 else (1.0 - residual / total if total else 0.0)
        if fitted_score < min_fit_score:
            continue
        price[i], slope[i], score[i] = fitted_price, fitted_slope, fitted_score
        count[i], age[i] = len(active), i - active[-1][0]
        start_price = np.polyval(coefficient, active[0][0])
        total_change_pct[i] = (
            (fitted_price / start_price) - 1.0
        ) * 100.0 if start_price else np.nan
    index = df.index
    result = {
        "price": pd.Series(price, index=index), "value": pd.Series(price, index=index),
        "slope": pd.Series(slope, index=index), "slope_pct": pd.Series(slope, index=index) / pd.Series(price, index=index).replace(0, np.nan) * 100,
        "fit_score": pd.Series(score, index=index), "point_count": pd.Series(count, index=index),
        "total_change_pct": pd.Series(total_change_pct, index=index),
        "age": pd.Series(age, index=index),
        "state": pd.Series(np.where(np.isfinite(price), 2.0, 0.0), index=index),
    }
    return result


@register_feature("fit_trendline", "Fit and causally extend a line through sparse points.")
def feature_fit_trendline(df, a):
    output = _text(a, "output", "price")
    result = _sparse_line(df, a)
    if output not in result:
        raise ValueError(f"fit_trendline does not provide output `{output}`.")
    return result[output]


@register_feature("fit_curve", "Rolling polynomial curve and derivatives.")
def feature_fit_curve(df, a):
    source, n, degree = _series(df, a, "source"), _integer(a, "lookback"), _integer(a, "degree", 2)
    output = _text(a, "output", "value")
    values, out = source.to_numpy(float), np.full(len(df), np.nan)
    x = np.arange(n, dtype=float)
    for i in range(n - 1, len(df)):
        y = values[i - n + 1:i + 1]
        if not np.isfinite(y).all():
            continue
        coefficient = np.polyfit(x, y, degree)
        if output in {"value", "price"}:
            out[i] = np.polyval(coefficient, n - 1)
        elif output == "first_derivative":
            out[i] = np.polyval(np.polyder(coefficient, 1), n - 1)
        elif output == "second_derivative":
            out[i] = np.polyval(np.polyder(coefficient, 2), n - 1)
        elif output == "fit_score":
            pred, total = np.polyval(coefficient, x), np.sum((y - y.mean()) ** 2)
            out[i] = 1 - np.sum((y - pred) ** 2) / total if total else 1
        else:
            raise ValueError(f"fit_curve does not provide output `{output}`.")
    return pd.Series(out, index=df.index)


@register_feature("fit_trend_channel", "Rolling regression channel.")
def feature_fit_trend_channel(df, a):
    source, n = _series(df, a, "source"), _integer(a, "lookback")
    center, slope, score = _rolling_regression(source, n)
    residual = source - center
    width_method = _text(a, "width_method", "std")
    width_value = _number(a, "width_value", 2)
    if width_method == "atr":
        width = _series(df, a, "normalizer") * width_value
    else:
        width = residual.rolling(n, min_periods=n).std(ddof=0) * width_value
    output = _text(a, "output", "center")
    outputs = {
        "upper": center + width, "center": center, "lower": center - width,
        "width": width * 2, "slope": slope, "fit_score": score,
        "state": pd.Series(np.where(center.notna(), 2.0, 0.0), index=df.index),
    }
    if output not in outputs:
        raise ValueError(f"fit_trend_channel does not provide output `{output}`.")
    return outputs[output]


@register_feature("channel_position", "Position relative to lower and upper channel boundaries.")
def feature_channel_position(df, a):
    lower, upper = _series(df, a, "lower"), _series(df, a, "upper")
    return (_series(df, a, "source") - lower) / (upper - lower).replace(0, np.nan)


@register_feature("channel_width", "Channel width with optional normalization.")
def feature_channel_width(df, a):
    return _normalize(_series(df, a, "upper") - _series(df, a, "lower"), _normalizer(df, a))


@register_feature("trendline_touch_count", "Rolling count of separated touches of a line.")
def feature_trendline_touch_count(df, a):
    distance = (_series(df, a, "source") - _series(df, a, "trendline")).abs()
    normalizer, tolerance = _normalizer(df, a), _number(a, "tolerance", 0.5)
    threshold = normalizer * tolerance if normalizer is not None else tolerance
    touch = (distance <= threshold) & (distance.shift(1) > threshold.shift(1) if isinstance(threshold, pd.Series) else distance.shift(1) > threshold)
    separation = _integer(a, "min_separation_bars", 1)
    if separation > 1:
        touch &= ~touch.shift(1).rolling(separation - 1, min_periods=1).max().fillna(False).astype(bool)
    n = _integer(a, "lookback", 150)
    return touch.astype(float).rolling(n, min_periods=1).sum()


@register_feature("trendline_strength", "Documented 0-100 composite line-quality score.")
def feature_trendline_strength(df, a):
    fit = _series(df, a, "fit_score").clip(0, 1)
    touches = _series(df, a, "touch_count").clip(lower=0)
    error = _series(df, a, "average_error", required=False).fillna(0).clip(lower=0)
    violations = _series(df, a, "violation_count", required=False).fillna(0).clip(lower=0)
    return (100 * (0.55 * fit + 0.30 * (1 - np.exp(-touches / 3)) + 0.15 * np.exp(-(error + violations)))).clip(0, 100)


@register_feature("cluster_points", "Causal price cluster selected from sparse points.")
def feature_cluster_points(df, a):
    points, normalizer = _series(df, a, "points"), _normalizer(df, a)
    tolerance, min_points, max_age = _number(a, "tolerance", 0.5), _integer(a, "min_points", 3), _integer(a, "max_age", 300)
    selection, output = _text(a, "selection", "strongest"), _text(a, "output", "price")
    observed: list[tuple[int, float]] = []
    out = np.full(len(df), np.nan)
    for i, value in enumerate(points):
        if np.isfinite(value):
            observed.append((i, float(value)))
        observed = [(j, p) for j, p in observed if i - j <= max_age]
        if not observed:
            continue
        unit = float(normalizer.iloc[i]) if normalizer is not None else 1.0
        if not np.isfinite(unit) or unit <= 0:
            continue
        clusters: list[list[tuple[int, float]]] = []
        for point in observed:
            target = next((cluster for cluster in clusters if abs(np.mean([p for _, p in cluster]) - point[1]) <= tolerance * unit), None)
            (target if target is not None else clusters.append([point]))
            if target is not None:
                target.append(point)
        valid = [cluster for cluster in clusters if len(cluster) >= min_points]
        if not valid:
            continue
        chosen = max(valid, key=len) if selection == "strongest" else max(valid, key=lambda c: c[-1][0])
        prices = [p for _, p in chosen]
        outputs = {"price": np.mean(prices), "upper": max(prices), "lower": min(prices), "touch_count": len(prices), "age": i - chosen[-1][0]}
        if output not in outputs:
            raise ValueError(f"cluster_points does not provide output `{output}`.")
        out[i] = outputs[output]
    return pd.Series(out, index=df.index)


for _alias in ("price_cluster_level", "price_cluster_boundary", "support_zone", "resistance_zone"):
    FEATURE_REGISTRY[_alias] = FeatureFunction(feature_cluster_points, "Causal clustered structural price level or boundary.")


@register_feature("level_touch_count", "Rolling count of level touches.")
def feature_level_touch_count(df, a):
    mapped = dict(a)
    mapped["trendline"] = mapped.pop("level")
    return feature_trendline_touch_count(df, mapped)


@register_feature("level_violation_count", "Rolling count of closes beyond a level.")
def feature_level_violation_count(df, a):
    source, level, n = _series(df, a, "source"), _series(df, a, "level"), _integer(a, "lookback", 300)
    tolerance, normalizer = _number(a, "tolerance", 0), _normalizer(df, a)
    buffer = normalizer * tolerance if normalizer is not None else tolerance
    direction = _text(a, "direction", "below")
    violated = source < level - buffer if direction == "below" else source > level + buffer
    return violated.astype(float).rolling(n, min_periods=1).sum()


@register_feature("level_age", "Bars since a level last changed from unavailable to available.")
def feature_level_age(df, a):
    level, out, age = _series(df, a, "level"), np.full(len(df), np.nan), math.inf
    previous_valid = False
    for i, value in enumerate(level):
        valid = np.isfinite(value)
        if valid and not previous_valid:
            age = 0
        elif valid and age != math.inf:
            age += 1
        else:
            age = math.inf
        if age != math.inf:
            out[i] = age
        previous_valid = valid
    return pd.Series(out, index=df.index)


@register_feature("level_rejection_size", "Causal post-touch rejection measured after observation_bars.")
def feature_level_rejection_size(df, a):
    source, level = _series(df, a, "source"), _series(df, a, "level")
    bars, tolerance = _integer(a, "observation_bars", 3), _number(a, "tolerance", 0.5)
    normalizer, out = _normalizer(df, a), np.full(len(df), np.nan)
    distance = (source - level).abs()
    threshold = normalizer * tolerance if normalizer is not None else pd.Series(tolerance, index=df.index)
    touch = distance <= threshold
    for origin in np.flatnonzero(touch.to_numpy(bool)):
        known = origin + bars
        if known >= len(df):
            continue
        move = abs(source.iloc[known] - level.iloc[origin])
        if normalizer is not None:
            unit = normalizer.iloc[known]
            move = move / unit if np.isfinite(unit) and unit else np.nan
        out[known] = move
    return pd.Series(out, index=df.index)


@register_feature("bars_beyond_level", "Current consecutive bars beyond a dynamic level.")
def feature_bars_beyond_level(df, a):
    source, reference = _series(df, a, "source"), _series(df, a, "reference")
    condition = source > reference if _text(a, "direction", "above") == "above" else source < reference
    groups = (~condition.fillna(False)).cumsum()
    return condition.fillna(False).astype(int).groupby(groups).cumsum().astype(float)


@register_feature("bars_since_cross", "Bars since the latest directional cross.")
def feature_bars_since_cross(df, a):
    source, reference = _series(df, a, "source"), _series(df, a, "reference")
    above = source > reference
    crossed = above & ~above.shift(1).fillna(False) if _text(a, "direction", "above") == "above" else ~above & above.shift(1).fillna(False)
    out, age, max_age = np.full(len(df), np.nan), math.inf, _integer(a, "max_age", 100)
    for i, event in enumerate(crossed):
        if event:
            age = 0
        elif age != math.inf:
            age += 1
        if age <= max_age:
            out[i] = age
    return pd.Series(out, index=df.index)


@register_feature(
    "event_pulse",
    "Emit a one-candle numerical pulse when a causal observation or transition occurs.",
)
def feature_event_pulse(df, a):
    source = _series(df, a, "source")
    mode = _text(a, "mode", "finite")
    mode = {
        "finite_observation": "finite",
        "positive_observation": "positive",
    }.get(mode, mode)
    value = _number(a, "value", 0 if mode == "positive" else 1)
    finite = source.notna() & np.isfinite(source)
    previous_finite = finite.shift(1, fill_value=False)

    if mode in {"finite", "positive", "equals", "rising_edge"}:
        event = _event_mask(source, mode, value)
    elif mode == "enter_state":
        current_state = finite & np.isclose(source, value)
        previous_state = previous_finite & np.isclose(source.shift(1), value)
        event = current_state & previous_finite & ~previous_state
    elif mode == "exit_state":
        current_state = finite & np.isclose(source, value)
        previous_state = previous_finite & np.isclose(source.shift(1), value)
        event = finite & previous_state & ~current_state
    elif mode in {"cross_above", "cross_below"}:
        reference = _series(df, a, "reference")
        valid = finite & reference.notna() & np.isfinite(reference)
        previous_valid = valid.shift(1, fill_value=False)
        if mode == "cross_above":
            event = (
                valid
                & previous_valid
                & (source > reference)
                & (source.shift(1) <= reference.shift(1))
            )
        else:
            event = (
                valid
                & previous_valid
                & (source < reference)
                & (source.shift(1) >= reference.shift(1))
            )
    elif mode == "becomes_finite":
        event = finite & ~previous_finite
    elif mode == "change":
        event = finite & previous_finite & ~np.isclose(source, source.shift(1))
    else:
        raise ValueError(
            "event_pulse mode must be finite, positive, equals, rising_edge, "
            "enter_state, exit_state, cross_above, cross_below, "
            "becomes_finite, or change."
        )

    return pd.Series(np.where(event, 1.0, np.nan), index=df.index)


@register_feature(
    "event_count",
    "Count causal events inside a separately bounded or consecutive-boundary episode.",
)
def feature_event_count(df, a):
    event = _series(df, a, "event")
    event_mode = _text(a, "event_mode", "finite")
    event_value = _number(a, "event_value", 0 if event_mode == "positive" else 1)
    counted = _event_mask(event, event_mode, event_value).to_numpy(dtype=bool)

    has_boundary = "boundary_event" in a
    has_separate_boundary = "start_event" in a or "end_event" in a
    if has_boundary and has_separate_boundary:
        raise ValueError(
            "event_count accepts either `boundary_event` or `start_event` plus "
            "`end_event`, not both forms."
        )
    if not has_boundary and not {"start_event", "end_event"}.issubset(a):
        raise ValueError(
            "event_count requires both `start_event` and `end_event` when "
            "`boundary_event` is not supplied."
        )
    if has_boundary:
        boundary = _series(df, a, "boundary_event")
        boundary_mode = _text(a, "boundary_mode", "finite")
        if boundary_mode == "consecutive":
            boundary_mode = "finite"
        boundary_value = _number(
            a, "boundary_value", 0 if boundary_mode == "positive" else 1
        )
        boundary_hits = _event_mask(
            boundary, boundary_mode, boundary_value
        ).to_numpy(dtype=bool)
        start_hits = end_hits = None
    else:
        start_event = _series(df, a, "start_event")
        end_event = _series(df, a, "end_event")
        start_mode = _text(a, "start_mode", "finite")
        end_mode = _text(a, "end_mode", "finite")
        start_value = _number(a, "start_value", 0 if start_mode == "positive" else 1)
        end_value = _number(a, "end_value", 0 if end_mode == "positive" else 1)
        start_hits = _event_mask(
            start_event, start_mode, start_value
        ).to_numpy(dtype=bool)
        end_hits = _event_mask(
            end_event, end_mode, end_value
        ).to_numpy(dtype=bool)
        boundary_hits = None

    output = _text(a, "output", "completed")
    if output not in {"completed", "held", "running", "active", "duration"}:
        raise ValueError(
            "event_count output must be completed, held, running, active, or duration."
        )
    maximum_duration = (
        _integer(a, "maximum_duration")
        if "maximum_duration" in a and a.get("maximum_duration") is not None
        else None
    )
    include_start = bool(a.get("include_start", False))
    include_end = bool(a.get("include_end", False))
    restart_on_new_start = bool(a.get("restart_on_new_start", True))
    reopen_on_boundary = bool(a.get("reopen_on_boundary", True))

    completed = np.full(len(df), np.nan)
    held = np.full(len(df), np.nan)
    running = np.full(len(df), np.nan)
    active_output = np.zeros(len(df), dtype=float)
    duration = np.full(len(df), np.nan)
    active = False
    count = 0
    elapsed = 0
    last_completed = np.nan

    for i in range(len(df)):
        count_now = bool(counted[i])

        if has_boundary and boundary_hits[i]:
            if active:
                if include_end and count_now:
                    count += 1
                completed[i] = float(count)
                last_completed = float(count)
                active = bool(reopen_on_boundary)
                count = 1 if active and include_start and count_now else 0
                elapsed = 0
            else:
                active = True
                count = 1 if include_start and count_now else 0
                elapsed = 0

            held[i] = last_completed
            running[i] = float(count) if active else np.nan
            active_output[i] = float(active)
            duration[i] = 0.0 if active else np.nan
            continue

        if (
            not has_boundary
            and start_hits[i]
            and (not active or restart_on_new_start)
        ):
            active = True
            count = 1 if include_start and count_now else 0
            elapsed = 0
            held[i] = last_completed
            running[i] = float(count)
            active_output[i] = 1.0
            duration[i] = 0.0
            continue

        if not active:
            held[i] = last_completed
            continue

        elapsed += 1
        if maximum_duration is not None and elapsed > maximum_duration:
            active = False
            count = 0
            elapsed = 0
            held[i] = last_completed
            continue

        if not has_boundary and end_hits[i]:
            if include_end and count_now:
                count += 1
            completed[i] = float(count)
            last_completed = float(count)
            running[i] = float(count)
            held[i] = last_completed
            active = False
            count = 0
            elapsed = 0
            continue

        if count_now:
            count += 1
        running[i] = float(count)
        held[i] = last_completed
        active_output[i] = 1.0
        duration[i] = float(elapsed)

    results = {
        "completed": completed,
        "held": held,
        "running": running,
        "active": active_output,
        "duration": duration,
    }
    return pd.Series(results[output], index=df.index)


@register_feature(
    "event_window_extreme",
    "Freeze the minimum or maximum observed strictly between causal start and end events.",
)
def feature_event_window_extreme(df, a):
    source = _series(df, a, "source")
    start_event = _series(df, a, "start_event")
    end_event = _series(df, a, "end_event")
    operation = _text(a, "operation", "min")
    if operation not in {"min", "max"}:
        raise ValueError("Feature parameter `operation` must be `min` or `max`.")
    maximum_duration = _integer(a, "maximum_duration", 20)
    # event_pulse emits 1.0 on its event candle.  Matching 1 by default makes
    # the two event primitives compose correctly without a redundant override;
    # age/countdown series that mark boundaries with 0 remain available through
    # an explicit event_value=0.
    event_value = _number(a, "event_value", 1)

    out = np.full(len(df), np.nan)
    active = False
    elapsed = 0
    running_extreme = np.nan
    frozen_extreme = np.nan

    for i in range(len(df)):
        start = np.isfinite(start_event.iloc[i]) and start_event.iloc[i] == event_value
        end = np.isfinite(end_event.iloc[i]) and end_event.iloc[i] == event_value

        if start:
            # Exclude the start boundary. Recording begins on the next candle.
            active = True
            elapsed = 0
            running_extreme = np.nan
            frozen_extreme = np.nan
            continue

        if active:
            elapsed += 1
            if end:
                # Exclude the end boundary and freeze only a timely, non-empty window.
                frozen_extreme = (
                    running_extreme
                    if elapsed <= maximum_duration and np.isfinite(running_extreme)
                    else np.nan
                )
                active = False
            elif elapsed <= maximum_duration:
                value = source.iloc[i]
                if np.isfinite(value):
                    if not np.isfinite(running_extreme):
                        running_extreme = float(value)
                    elif operation == "min":
                        running_extreme = min(running_extreme, float(value))
                    else:
                        running_extreme = max(running_extreme, float(value))
            else:
                active = False
                running_extreme = np.nan
                frozen_extreme = np.nan

        out[i] = frozen_extreme

    return pd.Series(out, index=df.index)


@register_feature(
    "event_projection",
    "Freeze a value and per-bar slope at an event, then project that line forward causally.",
)
def feature_event_projection(df, a):
    value = _series(df, a, "value")
    slope = _series(df, a, "slope")
    event = _series(df, a, "event")
    event_value = _number(a, "event_value", 0)
    maximum_duration = _integer(a, "maximum_duration", 10**9)
    out = np.full(len(df), np.nan)
    anchor = frozen_slope = np.nan
    age = 0

    for i in range(len(df)):
        triggered = np.isfinite(event.iloc[i]) and event.iloc[i] == event_value
        if triggered and np.isfinite(value.iloc[i]) and np.isfinite(slope.iloc[i]):
            anchor = float(value.iloc[i])
            frozen_slope = float(slope.iloc[i])
            age = 0
        elif np.isfinite(anchor):
            age += 1

        if np.isfinite(anchor) and age <= maximum_duration:
            out[i] = anchor + frozen_slope * age

    return pd.Series(out, index=df.index)


@register_feature("maximum_excursion", "Rolling maximum directional distance from a reference.")
def feature_maximum_excursion(df, a):
    distance = _series(df, a, "source") - _series(df, a, "reference")
    if _text(a, "direction", "above") == "below":
        distance = -distance
    distance = _normalize(distance, _normalizer(df, a))
    n = _integer(a, "lookback")
    return distance.rolling(n, min_periods=1).max()


FEATURE_REGISTRY["maximum_break_distance"] = FeatureFunction(feature_maximum_excursion, "Rolling maximum break distance.")
FEATURE_REGISTRY["break_distance"] = FeatureFunction(feature_normalized_distance, "Signed break distance.")
FEATURE_REGISTRY["trendline_error"] = FeatureFunction(feature_normalized_distance, "Signed trendline error.")


@register_feature("three_bar_gap_size", "Causal three-bar fair-value-gap size.")
def feature_three_bar_gap_size(df, a):
    high, low, offset = _series(df, a, "high"), _series(df, a, "low"), _integer(a, "offset", 2)
    out = (low - high.shift(offset)).clip(lower=0) if _text(a, "direction", "bullish") == "bullish" else (low.shift(offset) - high).clip(lower=0)
    return _normalize(out, _normalizer(df, a))


def _last_gap(df, a, requested: str) -> pd.Series:
    high, low, offset = _series(df, a, "high"), _series(df, a, "low"), _integer(a, "offset", 2)
    direction, max_age = _text(a, "direction", "bullish"), _integer(a, "maximum_age", 100)
    out, active = np.full(len(df), np.nan), None
    for i in range(offset, len(df)):
        if direction == "bullish" and low.iloc[i] > high.iloc[i - offset]:
            active = {"lower": high.iloc[i - offset], "upper": low.iloc[i], "born": i}
        elif direction == "bearish" and high.iloc[i] < low.iloc[i - offset]:
            active = {"lower": high.iloc[i], "upper": low.iloc[i - offset], "born": i}
        if active:
            filled = low.iloc[i] <= active["lower"] if direction == "bullish" else high.iloc[i] >= active["upper"]
            if filled or i - active["born"] > max_age:
                active = None
            elif requested == "upper":
                out[i] = active["upper"]
            elif requested == "lower":
                out[i] = active["lower"]
            elif requested == "age":
                out[i] = i - active["born"]
    return pd.Series(out, index=df.index)


@register_feature("last_gap_upper", "Upper boundary of latest active three-bar gap.")
def feature_last_gap_upper(df, a):
    return _last_gap(df, a, "upper")


@register_feature("last_gap_lower", "Lower boundary of latest active three-bar gap.")
def feature_last_gap_lower(df, a):
    return _last_gap(df, a, "lower")


@register_feature("gap_age", "Age of latest active three-bar gap.")
def feature_gap_age(df, a):
    return _last_gap(df, a, "age")


@register_feature("gap_fill_percentage", "Percentage penetration through a gap.")
def feature_gap_fill_percentage(df, a):
    source, upper, lower = _series(df, a, "source"), _series(df, a, "upper"), _series(df, a, "lower")
    direction = _text(a, "direction", "bullish")
    return ((upper - source) / (upper - lower).replace(0, np.nan) * 100 if direction == "bullish" else (source - lower) / (upper - lower).replace(0, np.nan) * 100).clip(0, 100)


@register_feature("range_upper", "Rolling range upper boundary subject to width/slope constraints.")
def feature_range_upper(df, a):
    source, n = _series(df, a, "high"), _integer(a, "lookback")
    upper = source.rolling(n, min_periods=n).max()
    lower = _series(df, a, "low").rolling(n, min_periods=n).min()
    normalizer = _normalizer(df, a)
    width = _normalize(upper - lower, normalizer)
    max_width = _number(a, "max_width", math.inf)
    close = _series(df, a, "source", required=False)
    if close.isna().all():
        close = (upper + lower) / 2
    _, slope, _ = _rolling_regression(close, n)
    max_slope = _number(a, "max_slope", math.inf)
    if normalizer is not None:
        slope = slope / normalizer
    return upper.where((width <= max_width) & (slope.abs() <= max_slope))


@register_feature("range_lower", "Rolling range lower boundary subject to width/slope constraints.")
def feature_range_lower(df, a):
    mapped = dict(a)
    upper = feature_range_upper(df, mapped)
    low, n = _series(df, a, "low"), _integer(a, "lookback")
    return low.rolling(n, min_periods=n).min().where(upper.notna())


@register_feature("range_width", "Range width with optional normalization.")
def feature_range_width(df, a):
    return _normalize(_series(df, a, "upper") - _series(df, a, "lower"), _normalizer(df, a))


FEATURE_REGISTRY["range_position"] = FeatureFunction(feature_channel_position, "Position inside a range.")


@register_feature("range_duration", "Consecutive bars for which both range boundaries exist.")
def feature_range_duration(df, a):
    valid = _series(df, a, "upper").notna() & _series(df, a, "lower").notna()
    return valid.astype(int).groupby((~valid).cumsum()).cumsum().astype(float)


@register_feature("compression_score", "0-100 volatility compression score.")
def feature_compression_score(df, a):
    source, n = _series(df, a, "volatility"), _integer(a, "lookback")
    maximum = source.rolling(n, min_periods=n).max()
    minimum = source.rolling(n, min_periods=n).min()
    return (100 * (maximum - source) / (maximum - minimum).replace(0, np.nan)).clip(0, 100)


@register_feature("structure_state", "Numeric HH/HL or LH/LL structural state.")
def feature_structure_state(df, a):
    highs, lows = _series(df, a, "pivot_highs"), _series(df, a, "pivot_lows")
    out = np.zeros(len(df))
    last_high = previous_high = last_low = previous_low = np.nan
    state = 0.0
    for i in range(len(df)):
        if np.isfinite(highs.iloc[i]):
            previous_high, last_high = last_high, float(highs.iloc[i])
        if np.isfinite(lows.iloc[i]):
            previous_low, last_low = last_low, float(lows.iloc[i])
        if all(np.isfinite(value) for value in (last_high, previous_high, last_low, previous_low)):
            if last_high > previous_high and last_low > previous_low:
                state = 1.0
            elif last_high < previous_high and last_low < previous_low:
                state = 2.0
            elif last_high > previous_high and last_low < previous_low:
                state = 3.0
            elif last_high < previous_high and last_low > previous_low:
                state = 4.0
        out[i] = state
    return pd.Series(out, index=df.index)


@register_feature("structure_run_length", "Consecutive bars in a requested structure state.")
def feature_structure_run_length(df, a):
    state, target = _series(df, a, "structure_state"), _number(a, "target_state", 1)
    condition = state == target
    return condition.astype(int).groupby((~condition).cumsum()).cumsum().astype(float)


@register_feature("last_structural_high", "Last confirmed structural high.")
def feature_last_structural_high(df, a):
    return _series(df, a, "pivot_highs").ffill(limit=_integer(a, "max_age", 300))


@register_feature("last_structural_low", "Last confirmed structural low.")
def feature_last_structural_low(df, a):
    return _series(df, a, "pivot_lows").ffill(limit=_integer(a, "max_age", 300))


@register_feature("recovery_fraction", "Recovery toward a reference as a percentage.")
def feature_recovery_fraction(df, a):
    source = _series(df, a, "source")
    excursion = _series(df, a, "excursion_reference")
    recovery = _series(df, a, "recovery_reference")
    return ((source - excursion) / (recovery - excursion).replace(0, np.nan) * 100).clip(0, 100)


@register_feature("piecewise_trend", "Current slope of a causal recent regression segment.")
def feature_piecewise_trend(df, a):
    source = _series(df, a, "source")
    lookback, minimum = _integer(a, "lookback", 200), _integer(a, "min_segment_bars", 20)
    change_window = _integer(a, "change_window", minimum)
    long_slope = feature_slope(df, {"source": a["source"], "lookback": lookback})
    short_slope = feature_slope(df, {"source": a["source"], "lookback": change_window})
    # Prefer the recent segment when its sign differs, representing a detected
    # piecewise regime transition; otherwise retain the more stable long slope.
    return short_slope.where(np.sign(short_slope) != np.sign(long_slope), long_slope)


@register_feature("select_active_level", "Select a usable level from supplied candidates.")
def feature_select_active_level(df, a):
    candidates = []
    for key, value in a.items():
        if key.startswith("level") and isinstance(value, dict):
            candidates.append(_series(df, a, key))
    if not candidates:
        return _series(df, a, "levels")
    source, selection = _series(df, a, "source"), _text(a, "selection", "closest")
    matrix = pd.concat(candidates, axis=1)
    if selection == "highest":
        return matrix.max(axis=1)
    if selection == "lowest":
        return matrix.min(axis=1)
    distances = matrix.sub(source, axis=0).abs()
    return matrix.lookup(matrix.index, distances.idxmin(axis=1)) if hasattr(matrix, "lookup") else pd.Series(
        [row.iloc[int(np.nanargmin(np.abs(row.to_numpy(float) - source.iloc[i])))] if row.notna().any() else np.nan for i, (_, row) in enumerate(matrix.iterrows())],
        index=df.index,
    )


FEATURE_REGISTRY["select_active_zone"] = FeatureFunction(
    feature_select_active_level, "Select an active zone boundary from candidate columns."
)
FEATURE_REGISTRY["select_active_trendline"] = FeatureFunction(
    feature_select_active_level, "Select an active trendline from candidate columns."
)


@register_feature("active_gap_count", "Count active directional gaps using causal state.")
def feature_active_gap_count(df, a):
    high, low, offset, max_age = _series(df, a, "high"), _series(df, a, "low"), _integer(a, "offset", 2), _integer(a, "maximum_age", 100)
    direction, active, out = _text(a, "direction", "either"), [], np.zeros(len(df))
    for i in range(offset, len(df)):
        if direction in {"either", "bullish"} and low.iloc[i] > high.iloc[i - offset]:
            active.append(("bullish", high.iloc[i - offset], low.iloc[i], i))
        if direction in {"either", "bearish"} and high.iloc[i] < low.iloc[i - offset]:
            active.append(("bearish", high.iloc[i], low.iloc[i - offset], i))
        active = [
            gap for gap in active
            if i - gap[3] <= max_age and not (
                (gap[0] == "bullish" and low.iloc[i] <= gap[1])
                or (gap[0] == "bearish" and high.iloc[i] >= gap[2])
            )
        ]
        out[i] = len(active)
    return pd.Series(out, index=df.index)


def compile_features(all_data_df: pd.DataFrame, features: Any) -> pd.DataFrame:
    specs = parse_features(features)
    if not specs:
        return all_data_df
    df = all_data_df.copy()
    protected = set(df.columns)
    collisions = sorted(spec.output for spec in specs if spec.output in protected)
    if collisions:
        raise ValueError(f"Feature outputs cannot overwrite existing columns: {', '.join(collisions)}")
    for spec in specs:
        if spec.function not in FEATURE_REGISTRY:
            raise ValueError(f"Unknown feature function `{spec.function}` for `{spec.output}`.")
    order_feature_specs(specs)
    for level in order_feature_specs(specs):
        for spec in level:
            registered = FEATURE_REGISTRY[spec.function]
            try:
                arguments = dict(spec.arguments)
                arguments["__output_column"] = spec.output
                result = registered.function(df, arguments)
            except Exception as exc:
                raise ValueError(
                    f"Feature `{spec.output}` failed in `{spec.function}`: {exc}"
                ) from exc
            if not isinstance(result, pd.Series):
                result = pd.Series(result, index=df.index)
            if not result.index.equals(df.index):
                result = result.reindex(df.index)
            df[spec.output] = pd.to_numeric(result, errors="coerce")
    return df


def feature_catalog_text() -> str:
    return "\n".join(
        f"- {name}: {registered.description}"
        for name, registered in sorted(FEATURE_REGISTRY.items())
    )
