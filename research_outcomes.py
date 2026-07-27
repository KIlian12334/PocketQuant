"""Forward-looking observations for the standalone PocketQuant research engine.

These functions are intentionally absent from the strategy feature registry.  They
are evaluated only after an event has been fixed, so future information can be
measured but can never become an entry condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from price_action_features import FeatureSpec, parse_feature_expression


@dataclass(frozen=True)
class OutcomeFunction:
    function: Callable[[pd.DataFrame, int, dict[str, Any]], dict[str, Any]]
    description: str


def parse_outcome(name: str, expression: str) -> FeatureSpec:
    return parse_feature_expression(name, expression)


def _column(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, dict) or not value.get("column"):
        raise ValueError(f"Outcome requires column input `{key}`.")
    return str(value["column"])


def _integer(args: dict[str, Any], key: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(args.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Outcome parameter `{key}` must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"Outcome parameter `{key}` must be at least {minimum}.")
    return value


def _text(args: dict[str, Any], key: str, default: str) -> str:
    value = args.get(key, default)
    if isinstance(value, dict):
        raise ValueError(f"Outcome parameter `{key}` must be text.")
    return str(value).strip().lower()


def _float(args: dict[str, Any], key: str, default: float) -> float:
    try:
        value = float(args.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Outcome parameter `{key}` must be numerical.") from exc
    if not np.isfinite(value):
        raise ValueError(f"Outcome parameter `{key}` must be finite.")
    return value


def _future_values(
    df: pd.DataFrame,
    position: int,
    column: str,
    bars: int,
    *,
    include_anchor: bool = False,
) -> tuple[float, np.ndarray, bool]:
    if column not in df.columns:
        raise KeyError(f"Outcome input column not found: {column}")
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    if position >= len(values) or not np.isfinite(values[position]):
        return np.nan, np.array([], dtype=float), False
    start = position if include_anchor else position + 1
    candidate_positions = np.arange(start, len(values))
    match = __import__("re").match(
        r"^(1m|5m|15m|30m|1h|4h|1d|1w|1mo)_(.+)_(open|high|low|close|volume)$",
        column,
    )
    if match:
        availability = f"{match.group(1)}_{match.group(2)}__bar_available"
        if availability in df.columns:
            available = df[availability].fillna(False).astype(bool).to_numpy()
            candidate_positions = candidate_positions[available[start:]]
    future = values[candidate_positions]
    future = future[np.isfinite(future)][:bars]
    return float(values[position]), future, len(future) == bars


def _availability_mask(df: pd.DataFrame, column: str) -> np.ndarray:
    match = __import__("re").match(
        r"^(1m|5m|15m|30m|1h|4h|1d|1w|1mo)_(.+)_(open|high|low|close|volume)$",
        column,
    )
    if match:
        availability = f"{match.group(1)}_{match.group(2)}__bar_available"
        if availability in df.columns:
            return df[availability].fillna(False).astype(bool).to_numpy()
    return np.ones(len(df), dtype=bool)


def _standard(value: float, complete: bool, observed: int, *, censored: bool | None = None):
    return {
        "value": float(value) if np.isfinite(value) else np.nan,
        "horizon_complete": bool(complete),
        "censored": bool(not complete if censored is None else censored),
        "observed_bars": int(observed),
    }


def _fixed_horizon(value: float, complete: bool, observed: int):
    return _standard(value if complete else np.nan, complete, observed, censored=not complete)


def outcome_forward_return(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    anchor, future, complete = _future_values(df, pos, _column(args, "source"), bars)
    if not len(future) or not np.isfinite(anchor) or anchor == 0:
        return _fixed_horizon(np.nan, complete, len(future))
    method = _text(args, "method", "simple")
    value = np.log(future[-1] / anchor) if method == "log" else future[-1] / anchor - 1.0
    return _fixed_horizon(value, complete, len(future))


def outcome_forward_change(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    anchor, future, complete = _future_values(df, pos, _column(args, "source"), bars)
    return _fixed_horizon(future[-1] - anchor if len(future) else np.nan, complete, len(future))


def outcome_forward_volatility(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20, minimum=2)
    _, future, complete = _future_values(df, pos, _column(args, "source"), bars)
    returns = pd.Series(future).pct_change(fill_method=None).dropna()
    value = float(returns.std(ddof=1)) if len(returns) >= 2 else np.nan
    return _fixed_horizon(value, complete, len(future))


def outcome_forward_extreme(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    anchor, future, complete = _future_values(df, pos, _column(args, "source"), bars)
    output = _text(args, "output", "max_return")
    if not len(future) or not np.isfinite(anchor) or anchor == 0:
        return _fixed_horizon(np.nan, complete, len(future))
    returns = future / anchor - 1.0
    values = {
        "max_return": np.nanmax(returns),
        "min_return": np.nanmin(returns),
        "max_value": np.nanmax(future),
        "min_value": np.nanmin(future),
        "range": np.nanmax(future) - np.nanmin(future),
    }
    if output not in values:
        raise ValueError("output must be max_return, min_return, max_value, min_value, or range.")
    return _fixed_horizon(values[output], complete, len(future))


def outcome_forward_drawdown(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    anchor, future, complete = _future_values(df, pos, _column(args, "source"), bars)
    path = np.concatenate(([anchor], future)) if np.isfinite(anchor) else future
    if not len(path):
        return _fixed_horizon(np.nan, complete, len(future))
    peaks = np.maximum.accumulate(path)
    drawdown = path / np.where(peaks == 0, np.nan, peaks) - 1.0
    return _fixed_horizon(float(np.nanmin(drawdown)), complete, len(future))


def outcome_path_efficiency(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    anchor, future, complete = _future_values(df, pos, _column(args, "source"), bars)
    path = np.concatenate(([anchor], future)) if np.isfinite(anchor) else future
    if len(path) < 2:
        return _fixed_horizon(np.nan, complete, len(future))
    distance = np.nansum(np.abs(np.diff(path)))
    value = abs(path[-1] - path[0]) / distance if distance else 0.0
    return _fixed_horizon(value, complete, len(future))


def outcome_event_occurs(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    column = _column(args, "event")
    if column not in df.columns:
        raise KeyError(f"Outcome event column not found: {column}")
    future = df[column].fillna(False).astype(bool).iloc[pos + 1:pos + bars + 1]
    complete = len(future) == bars
    if future.any():
        return _standard(1.0, True, len(future), censored=False)
    if complete:
        return _standard(0.0, True, len(future), censored=False)
    return _standard(np.nan, False, len(future), censored=True)


def outcome_event_count(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20)
    column = _column(args, "event")
    future = df[column].fillna(False).astype(bool).iloc[pos + 1:pos + bars + 1]
    complete = len(future) == bars
    return _fixed_horizon(float(future.sum()), complete, len(future))


def outcome_time_to_event(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    maximum = _integer(args, "maximum_bars", 100)
    column = _column(args, "event")
    future = df[column].fillna(False).astype(bool).iloc[pos + 1:pos + maximum + 1]
    hits = np.flatnonzero(future.to_numpy())
    if len(hits):
        elapsed = int(hits[0] + 1)
        return _standard(float(elapsed), True, elapsed, censored=False)
    observed = len(future)
    return _standard(float(observed), observed == maximum, observed, censored=True)


def outcome_time_to_threshold(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    """First passage time to a path-dependent price threshold."""
    maximum = _integer(args, "maximum_bars", 2000)
    anchor, future, _ = _future_values(
        df,
        pos,
        _column(args, "source"),
        maximum,
    )
    if not np.isfinite(anchor):
        return _standard(np.nan, False, 0, censored=True)

    threshold = _float(args, "threshold", 0.05)
    direction = _text(args, "direction", "down")
    reference_mode = _text(args, "reference", "anchor")
    unit = _text(args, "unit", "fraction")
    if direction not in {"down", "up"}:
        raise ValueError("time_to_threshold direction must be `down` or `up`.")
    if reference_mode not in {"anchor", "running_peak", "running_trough"}:
        raise ValueError(
            "time_to_threshold reference must be `anchor`, `running_peak`, "
            "or `running_trough`."
        )
    if unit not in {"fraction", "percent", "price"}:
        raise ValueError(
            "time_to_threshold unit must be `fraction`, `percent`, or `price`."
        )
    if unit != "price" and threshold <= 0:
        raise ValueError(
            "time_to_threshold threshold must be positive for fraction/percent units."
        )

    running_peak = float(anchor)
    running_trough = float(anchor)
    for elapsed, current in enumerate(future, start=1):
        if not np.isfinite(current):
            continue
        running_peak = max(running_peak, float(current))
        running_trough = min(running_trough, float(current))
        reference = (
            float(anchor)
            if reference_mode == "anchor"
            else running_peak
            if reference_mode == "running_peak"
            else running_trough
        )
        if unit == "price":
            hit = current <= threshold if direction == "down" else current >= threshold
        else:
            scale = threshold / 100.0 if unit == "percent" else threshold
            if reference == 0 or not np.isfinite(reference):
                hit = False
            else:
                change = float(current) / reference - 1.0
                hit = change <= -scale if direction == "down" else change >= scale
        if hit:
            return _standard(float(elapsed), True, elapsed, censored=False)

    observed = len(future)
    return _standard(float(observed), observed == maximum, observed, censored=True)


def outcome_time_to_drawdown(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    """First passage time to a drawdown from the post-anchor running peak."""
    updated = dict(args)
    updated["direction"] = "down"
    updated["reference"] = "running_peak"
    updated.setdefault("unit", "fraction")
    return outcome_time_to_threshold(df, pos, updated)


def _next_event_position(
    df: pd.DataFrame,
    pos: int,
    event_column: str,
    maximum_bars: int,
) -> tuple[int | None, int]:
    if event_column not in df.columns:
        raise KeyError(f"Outcome event column not found: {event_column}")
    stop = min(len(df), pos + maximum_bars + 1)
    future = df[event_column].fillna(False).astype(bool).iloc[pos + 1:stop]
    hits = np.flatnonzero(future.to_numpy())
    if len(hits):
        end_position = int(pos + 1 + hits[0])
        return end_position, end_position - pos
    return None, len(future)


def outcome_return_to_event(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    """Return from the anchor to the first matching end event."""
    maximum = _integer(args, "maximum_bars", 2000)
    event_column = _column(args, "event")
    end_position, observed = _next_event_position(
        df, pos, event_column, maximum
    )
    if end_position is None:
        return _standard(np.nan, observed == maximum, observed, censored=True)
    source_column = _column(args, "source")
    if source_column not in df.columns:
        raise KeyError(f"Outcome input column not found: {source_column}")
    source = pd.to_numeric(df[source_column], errors="coerce")
    start_value = float(source.iloc[pos])
    end_value = float(source.iloc[end_position])
    if not np.isfinite(start_value) or not np.isfinite(end_value) or start_value == 0:
        return _standard(np.nan, True, observed, censored=False)
    method = _text(args, "method", "simple")
    if method == "log":
        value = np.log(end_value / start_value)
    elif method == "simple":
        value = end_value / start_value - 1.0
    else:
        raise ValueError("return_to_event method must be `simple` or `log`.")
    return _standard(float(value), True, observed, censored=False)


def outcome_event_count_to_event(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    """Count event pulses inside the same anchor-to-end episode."""
    maximum = _integer(args, "maximum_bars", 2000)
    end_event = _column(args, "end_event")
    end_position, observed = _next_event_position(
        df, pos, end_event, maximum
    )
    if end_position is None:
        return _standard(np.nan, observed == maximum, observed, censored=True)
    event_column = _column(args, "event")
    if event_column not in df.columns:
        raise KeyError(f"Outcome event column not found: {event_column}")
    include_anchor = bool(args.get("include_anchor", False))
    include_end = bool(args.get("include_end", False))
    start = pos if include_anchor else pos + 1
    stop = end_position + 1 if include_end else end_position
    count = int(
        df[event_column].fillna(False).astype(bool).iloc[start:stop].sum()
    )
    return _standard(float(count), True, observed, censored=False)


def outcome_forward_correlation(df: pd.DataFrame, pos: int, args: dict[str, Any]):
    bars = _integer(args, "bars", 20, minimum=3)
    left_column = _column(args, "source_a")
    right_column = _column(args, "source_b")
    left_all = pd.to_numeric(df[left_column], errors="coerce").to_numpy(dtype=float)
    right_all = pd.to_numeric(df[right_column], errors="coerce").to_numpy(dtype=float)
    positions = np.arange(pos + 1, len(df))
    joint = (
        _availability_mask(df, left_column)[pos + 1:]
        & _availability_mask(df, right_column)[pos + 1:]
        & np.isfinite(left_all[pos + 1:])
        & np.isfinite(right_all[pos + 1:])
    )
    positions = positions[joint][:bars]
    complete = len(positions) == bars
    if not complete or not np.isfinite(left_all[pos]) or not np.isfinite(right_all[pos]):
        return _fixed_horizon(np.nan, complete, len(positions))
    left = np.concatenate(([left_all[pos]], left_all[positions]))
    right = np.concatenate(([right_all[pos]], right_all[positions]))
    method = _text(args, "method", "returns")
    if method == "returns":
        left = np.diff(np.log(np.where(left > 0, left, np.nan)))
        right = np.diff(np.log(np.where(right > 0, right, np.nan)))
    elif method != "levels":
        raise ValueError("method must be `returns` or `levels`.")
    valid = np.isfinite(left) & np.isfinite(right)
    value = np.corrcoef(left[valid], right[valid])[0, 1] if valid.sum() >= 3 else np.nan
    return _fixed_horizon(value, complete, len(positions))


OUTCOME_REGISTRY: dict[str, OutcomeFunction] = {
    "forward_return": OutcomeFunction(outcome_forward_return, "Return from the event value to N later observations."),
    "forward_change": OutcomeFunction(outcome_forward_change, "Absolute change after N observations."),
    "forward_volatility": OutcomeFunction(outcome_forward_volatility, "Realized return volatility after the event."),
    "forward_extreme": OutcomeFunction(outcome_forward_extreme, "Maximum, minimum, or range within the future window."),
    "forward_drawdown": OutcomeFunction(outcome_forward_drawdown, "Worst peak-to-trough drawdown in the future path."),
    "forward_path_efficiency": OutcomeFunction(outcome_path_efficiency, "Direct movement divided by total path length."),
    "event_occurs_within": OutcomeFunction(outcome_event_occurs, "Whether another named event occurs within N rows."),
    "event_count_forward": OutcomeFunction(outcome_event_count, "Number of named event pulses in the future window."),
    "time_to_event": OutcomeFunction(outcome_time_to_event, "Rows until a named event, with right-censoring."),
    "time_to_threshold": OutcomeFunction(
        outcome_time_to_threshold,
        "Bars until price first crosses a path-dependent threshold, with right-censoring.",
    ),
    "time_to_drawdown": OutcomeFunction(
        outcome_time_to_drawdown,
        "Bars until a requested drawdown from the post-event running peak, with right-censoring.",
    ),
    "return_to_event": OutcomeFunction(
        outcome_return_to_event,
        "Return from the anchor price to the first named end event.",
    ),
    "event_count_to_event": OutcomeFunction(
        outcome_event_count_to_event,
        "Number of named event pulses before the first named end event.",
    ),
    "forward_correlation": OutcomeFunction(outcome_forward_correlation, "Correlation between two future paths."),
}

_REQUIRED_COLUMN_ARGUMENTS = {
    "forward_return": ("source",),
    "forward_change": ("source",),
    "forward_volatility": ("source",),
    "forward_extreme": ("source",),
    "forward_drawdown": ("source",),
    "forward_path_efficiency": ("source",),
    "event_occurs_within": ("event",),
    "event_count_forward": ("event",),
    "time_to_event": ("event",),
    "time_to_threshold": ("source",),
    "time_to_drawdown": ("source",),
    "return_to_event": ("source", "event"),
    "event_count_to_event": ("event", "end_event"),
    "forward_correlation": ("source_a", "source_b"),
}


def validate_outcomes(outcomes: Any) -> None:
    if not isinstance(outcomes, dict) or not outcomes:
        raise ValueError("Each study requires a non-empty `outcomes` object.")
    for name, expression in outcomes.items():
        spec = parse_outcome(str(name), expression)
        if spec.function not in OUTCOME_REGISTRY:
            available = ", ".join(sorted(OUTCOME_REGISTRY))
            raise ValueError(f"Unknown outcome `{spec.function}`. Available outcomes: {available}")
        for argument_name in _REQUIRED_COLUMN_ARGUMENTS.get(spec.function, ()):
            value = spec.arguments.get(argument_name)
            if not isinstance(value, dict) or not value.get("column"):
                raise ValueError(
                    f"Outcome `{spec.output}` using `{spec.function}` requires "
                    f"column argument `{argument_name}=(...)`."
                )


def evaluate_outcomes(
    df: pd.DataFrame,
    positions: list[int],
    outcomes: dict[str, str],
) -> pd.DataFrame:
    specs = [parse_outcome(name, expression) for name, expression in outcomes.items()]
    rows: list[dict[str, Any]] = []
    for position in positions:
        base = {"position": int(position), "timestamp": df.index[position]}
        for spec in specs:
            values = OUTCOME_REGISTRY[spec.function].function(df, position, dict(spec.arguments))
            rows.append(
                {
                    **base,
                    "outcome": spec.output,
                    "function": spec.function,
                    **values,
                }
            )
    return pd.DataFrame(rows)


def outcome_catalog_text() -> str:
    return "\n".join(
        f"- {name}: {registered.description}"
        for name, registered in sorted(OUTCOME_REGISTRY.items())
    )
