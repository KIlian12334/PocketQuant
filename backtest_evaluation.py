"""External chronological evaluation helpers for PocketQuant backtests.

These helpers receive a fully compiled dataframe.  Indicator, feature, and
signal columns therefore keep all causal history that existed before the
selected evaluation window.  The helpers never recompute those columns, never
shuffle rows, and run one independent portfolio simulation on one contiguous
window.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd


EVALUATION_PAUSE_COLUMN = "__evaluation_pause"

DEFAULT_CALIBRATION_PERCENT = 30
MIN_CALIBRATION_PERCENT = 1
MAX_CALIBRATION_PERCENT = 90

DEFAULT_TEST_WINDOW = (31, 100)
MIN_TEST_WINDOW_PERCENT = 1
MAX_TEST_WINDOW_PERCENT = 100


def normalize_evaluation_config(
    *,
    calibration_enabled: bool = True,
    calibration_percent: int | float = DEFAULT_CALIBRATION_PERCENT,
    test_window: Sequence[int | float] = DEFAULT_TEST_WINDOW,
) -> dict[str, Any]:
    """Return a validated, JSON-serializable external-evaluation config."""
    if not isinstance(calibration_enabled, bool):
        raise ValueError("Calibration enabled must be true or false.")

    normalized_calibration_percent = _whole_percent(
        calibration_percent,
        label="Calibration percentage",
        minimum=MIN_CALIBRATION_PERCENT,
        maximum=MAX_CALIBRATION_PERCENT,
    )

    if isinstance(test_window, (str, bytes)) or not isinstance(test_window, Sequence):
        raise ValueError("Test window must contain a start and end percentage.")
    if len(test_window) != 2:
        raise ValueError("Test window must contain exactly two percentages.")

    test_start_percent = _whole_percent(
        test_window[0],
        label="Test-window start percentage",
        minimum=MIN_TEST_WINDOW_PERCENT,
        maximum=MAX_TEST_WINDOW_PERCENT,
    )
    test_end_percent = _whole_percent(
        test_window[1],
        label="Test-window end percentage",
        minimum=MIN_TEST_WINDOW_PERCENT,
        maximum=MAX_TEST_WINDOW_PERCENT,
    )
    if test_start_percent > test_end_percent:
        raise ValueError(
            "Test-window start percentage must be less than or equal to its end percentage."
        )

    return {
        "calibration_enabled": calibration_enabled,
        "calibration_percent": normalized_calibration_percent,
        "test_start_percent": test_start_percent,
        "test_end_percent": test_end_percent,
        "method": "external_chronological_window",
    }


def prepare_evaluation_frame(
    frame: pd.DataFrame,
    *,
    calibration_enabled: bool = True,
    calibration_percent: int | float = DEFAULT_CALIBRATION_PERCENT,
    test_window: Sequence[int | float] = DEFAULT_TEST_WINDOW,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mark calibration rows, then select one chronological evaluation window.

    Percentage endpoints are inclusive labels on a 1--100 scale.  The start
    boundary uses ``floor((start - 1) * rows / 100)`` and the exclusive end
    boundary uses ``ceil(end * rows / 100)``.  Consequently, start 1 always
    includes the first row and end 100 always includes the final row.

    The source dataframe is never modified.  Every precompiled column is copied
    exactly; only the reserved ``__evaluation_pause`` audit column is added (or
    deterministically replaced if a prepared frame is supplied again).
    """
    _validate_compiled_frame(frame)
    config = normalize_evaluation_config(
        calibration_enabled=calibration_enabled,
        calibration_percent=calibration_percent,
        test_window=test_window,
    )

    full_rows = len(frame)
    calibration_rows = (
        math.floor(full_rows * config["calibration_percent"] / 100)
        if config["calibration_enabled"]
        else 0
    )
    selected_start_position = math.floor(
        full_rows * (config["test_start_percent"] - 1) / 100
    )
    selected_end_position = math.ceil(
        full_rows * config["test_end_percent"] / 100
    )

    prepared = frame.copy(deep=True)
    pause_values = [False] * full_rows
    if calibration_rows:
        pause_values[:calibration_rows] = [True] * calibration_rows
    prepared[EVALUATION_PAUSE_COLUMN] = pd.Series(
        pause_values,
        index=prepared.index,
        dtype=bool,
    )

    selected = prepared.iloc[selected_start_position:selected_end_position].copy(deep=True)
    if selected.empty:  # Defensive; valid endpoint arithmetic should make this impossible.
        raise ValueError("The selected test window contains no compiled rows.")

    paused_rows_in_window = int(selected[EVALUATION_PAUSE_COLUMN].sum())
    metadata = {
        **config,
        "full_rows": full_rows,
        "full_start": _index_label(frame.index[0]),
        "full_end": _index_label(frame.index[-1]),
        "calibration_rows": calibration_rows,
        "calibration_end": (
            _index_label(frame.index[calibration_rows - 1])
            if calibration_rows
            else None
        ),
        "selected_rows": len(selected),
        "selected_start": _index_label(selected.index[0]),
        "selected_end": _index_label(selected.index[-1]),
        "selected_start_position": selected_start_position,
        "selected_end_position_exclusive": selected_end_position,
        "paused_rows_in_window": paused_rows_in_window,
    }
    return selected, metadata


def evaluate_compiled_frame(
    frame: pd.DataFrame,
    run_period: Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]],
    compute_metrics: Callable[[pd.DataFrame, pd.DataFrame], Mapping[str, Any]],
    *,
    calibration_enabled: bool = True,
    calibration_percent: int | float = DEFAULT_CALIBRATION_PERCENT,
    test_window: Sequence[int | float] = DEFAULT_TEST_WINDOW,
) -> dict[str, Any]:
    """Run exactly one independent simulation on the selected compiled window."""
    selected_frame, metadata = prepare_evaluation_frame(
        frame,
        calibration_enabled=calibration_enabled,
        calibration_percent=calibration_percent,
        test_window=test_window,
    )

    period_result = run_period(selected_frame)
    if not isinstance(period_result, tuple) or len(period_result) != 2:
        raise TypeError("run_period must return (trades_df, curve_df).")
    trades_df, curve_df = period_result

    metrics = compute_metrics(trades_df, curve_df)
    if not isinstance(metrics, Mapping):
        raise TypeError("compute_metrics must return a mapping.")
    headline_metrics = dict(metrics)

    return {
        "all_data_df": selected_frame,
        "trades_df": trades_df,
        "curve_df": curve_df,
        "metrics": headline_metrics,
        "evaluation": {
            **metadata,
            "headline_period": "selected_test_window",
        },
    }


def describe_period(frame: pd.DataFrame) -> dict[str, Any]:
    """Describe a dataframe period without modifying it."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Evaluation period metadata requires a pandas DataFrame.")
    if frame.empty:
        return {"rows": 0, "start": None, "end": None}
    return {
        "rows": len(frame),
        "start": _index_label(frame.index[0]),
        "end": _index_label(frame.index[-1]),
    }


def _validate_compiled_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("External evaluation requires a compiled pandas DataFrame.")
    if len(frame) < 2:
        raise ValueError("External evaluation requires at least two compiled rows.")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Compiled rows must be in chronological order before evaluation.")
    if not frame.index.is_unique:
        raise ValueError("Compiled rows must have a unique chronological index.")


def _whole_percent(
    value: int | float,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a whole number.")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a whole number.") from exc
    if not math.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(f"{label} must be a whole number.")

    normalized = int(numeric_value)
    if not minimum <= normalized <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    return normalized


def _index_label(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)
