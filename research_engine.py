"""Standalone event-study engine for PocketQuant.

This file reuses the proven market-data, indicator, comparison, and Boolean
building blocks.  It does not call the trade simulator and does not alter the
strategy DSL execution path.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable

import numpy as np
import pandas as pd

import backtester_v5 as bt

from research_contract import (
    interval_asset_combinations,
    research_expression_strings,
    validate_research_contract,
)
from research_features import compile_research_features
from research_outcomes import evaluate_outcomes, parse_outcome
from research_statistics import compare_with_baseline, kaplan_meier_table, summarize_observations


@dataclass
class ResearchResult:
    research: dict
    compiled_frame: pd.DataFrame
    studies: list[dict[str, Any]]
    contrasts: list[dict[str, Any]]
    answer: str


def _indicator_inputs(research: dict) -> tuple[list[str], list[dict[str, Any]]]:
    contents = bt.extract_innermost_parentheses_from_strings(
        research_expression_strings(research)
    )
    supported = {
        name
        for group in bt.indicators_with_lookback
        for name in group
    } | set(bt.indicators_without_lookback)
    indicators = [
        indicator
        for indicator in bt.extract_indicators(contents)
        if str(indicator.get("indicator_name", "")).replace("_kalman", "") in supported
    ]
    return contents, indicators


def compile_research_frame(
    payload: dict,
    *,
    market_data: pd.DataFrame | None = None,
    fetcher: Callable[[list[str]], pd.DataFrame] | None = None,
) -> tuple[dict, pd.DataFrame]:
    research = validate_research_contract(payload)
    combinations = interval_asset_combinations(research)
    _, indicators = _indicator_inputs(research)
    if market_data is None:
        fetch = fetcher or bt.fetch_market_data
        frame = fetch(combinations)
    else:
        frame = market_data.copy()
    if frame.empty:
        raise ValueError("No market data is available for this research question.")

    needs_kalman = any("_kalman" in expression for expression in research_expression_strings(research))
    if needs_kalman:
        frame = bt.calc_kalman_price(frame)
    frame = bt.calculate_indicators(frame, indicators)
    requested_without_lookback = sorted(
        {
            indicator["indicator_name"]
            for indicator in indicators
            if indicator.get("lookback") is None
            and indicator.get("indicator_name") in bt.indicators_without_lookback
        }
    )
    if requested_without_lookback:
        frame = bt.calculate_indicators_without_lookback(frame, requested_without_lookback)
    frame = compile_research_features(frame, research.get("features", {}))

    comparisons = bt.strategy_to_results_df({"comparisons": research["comparisons"]})
    frame = bt.append_numeric_fields_to_all_data(frame, comparisons)
    frame = bt.append_comparison_booleans(frame, comparisons)
    frame = bt.append_class_booleans(frame, comparisons)
    for event_name, event in research["events"].items():
        frame = bt.eval_actions(
            frame,
            {
                "entry_if": event["signal_if"],
                "pause_if": [],
                "exit_if": [],
            },
            out_entry=event_name,
            out_pause=f"__research_unused_pause__{event_name}",
            out_exit=f"__research_unused_exit__{event_name}",
        )
        frame.drop(
            columns=[
                f"__research_unused_pause__{event_name}",
                f"__research_unused_exit__{event_name}",
            ],
            inplace=True,
        )
    return research, frame


def _event_positions(frame: pd.DataFrame, event_name: str, cooldown: int) -> list[int]:
    raw = np.flatnonzero(frame[event_name].fillna(False).astype(bool).to_numpy()).tolist()
    if cooldown <= 0:
        return raw
    kept: list[int] = []
    last = -cooldown - 1
    for position in raw:
        if position - last > cooldown:
            kept.append(position)
            last = position
    return kept


def _drop_overlaps(positions: list[int], bars: int) -> list[int]:
    if bars <= 0:
        return positions
    kept: list[int] = []
    boundary = -1
    for position in positions:
        if position > boundary:
            kept.append(position)
            boundary = position + bars
    return kept


def _outcome_horizon(study: dict) -> int:
    maximum = int(study.get("overlap_bars", 0))
    for name, expression in study.get("outcomes", {}).items():
        spec = parse_outcome(name, expression)
        for key in ("bars", "maximum_bars"):
            value = spec.arguments.get(key)
            if isinstance(value, (int, float)):
                maximum = max(maximum, int(value))
    return maximum


def _is_paired_episode_study(study: dict) -> bool:
    """Variable-horizon outcomes terminate at an event/threshold, not a fixed window."""
    return any(
        (
            parse_outcome(name, expression).function.startswith("time_to_")
            or parse_outcome(name, expression).function
            in {"return_to_event", "event_count_to_event"}
        )
        for name, expression in study.get("outcomes", {}).items()
    )


def _candidate_positions(
    frame: pd.DataFrame,
    event_positions: list[int],
    horizon: int,
) -> list[int]:
    if len(frame) <= horizon + 1:
        return []
    excluded = np.zeros(len(frame), dtype=bool)
    for position in event_positions:
        start = max(0, position - horizon)
        stop = min(len(frame), position + horizon + 1)
        excluded[start:stop] = True
    return np.flatnonzero(~excluded[: len(frame) - horizon]).tolist()


def _normalize_match_column(value: str) -> str:
    match = re.fullmatch(r"\(([^()]+)\)", str(value).strip())
    return match.group(1).strip() if match else str(value).strip()


def _baseline_positions(
    frame: pd.DataFrame,
    events: list[int],
    study: dict,
    horizon: int,
) -> list[int]:
    baseline = study.get("baseline", {})
    if baseline.get("type") == "none" or not events:
        return []
    candidates = _candidate_positions(frame, events, horizon)
    if not candidates:
        return []
    samples_per_event = int(baseline.get("samples_per_event", 3))
    target_count = min(len(candidates), len(events) * samples_per_event)
    rng = np.random.default_rng(int(baseline.get("seed", 731)))
    if baseline.get("type") != "matched":
        return sorted(rng.choice(candidates, size=target_count, replace=False).tolist())

    columns = [_normalize_match_column(value) for value in baseline.get("match_on", [])]
    columns = [column for column in columns if column in frame.columns]
    if not columns:
        return sorted(rng.choice(candidates, size=target_count, replace=False).tolist())
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    means = numeric.iloc[candidates].mean()
    scales = numeric.iloc[candidates].std().replace(0, 1.0)
    normalized = (numeric - means) / scales
    available = set(candidates)
    selected: list[int] = []
    for event in events:
        if not available:
            break
        event_values = normalized.iloc[event]
        pool = list(available)
        distances = normalized.iloc[pool].subtract(event_values).pow(2).mean(axis=1)
        # `iloc` preserves the frame's labels (often timestamps). Baseline
        # selection works in integer row positions, so restore those positions
        # before ranking candidates.
        distances.index = pool
        distances = distances.replace([np.inf, -np.inf], np.nan).dropna().sort_values()
        for candidate in distances.index[:samples_per_event]:
            candidate = int(candidate)
            selected.append(candidate)
            available.discard(candidate)
    return sorted(selected)


def _event_context(frame: pd.DataFrame, positions: list[int], research: dict) -> pd.DataFrame:
    feature_columns = [
        column for column in research.get("features", {}) if column in frame.columns
    ]
    market_columns = [
        column for column in frame.columns
        if re.match(r"^(?:1m|5m|15m|30m|1h|4h|1d|1w|1mo)_.+_(?:open|high|low|close|volume)$", str(column))
    ]
    columns = list(dict.fromkeys(feature_columns + market_columns))
    if not positions:
        return pd.DataFrame(columns=["position", "timestamp", *columns])
    context = frame.iloc[positions][columns].copy()
    context.insert(0, "position", positions)
    context.insert(1, "timestamp", context.index)
    return context.reset_index(drop=True)


def run_research(
    payload: dict,
    *,
    market_data: pd.DataFrame | None = None,
    fetcher: Callable[[list[str]], pd.DataFrame] | None = None,
) -> ResearchResult:
    research, frame = compile_research_frame(payload, market_data=market_data, fetcher=fetcher)
    study_results: list[dict[str, Any]] = []
    for study in research["studies"]:
        anchor = study["anchor"]
        cooldown = research["events"][anchor].get("cooldown_bars", 0)
        positions = _event_positions(frame, anchor, cooldown)
        horizon = _outcome_horizon(study)
        if (
            study["overlap_policy"] == "drop_later"
            and not _is_paired_episode_study(study)
        ):
            positions = _drop_overlaps(positions, max(horizon, int(study["overlap_bars"])))
        observations = evaluate_outcomes(frame, positions, study["outcomes"])
        baseline_positions = _baseline_positions(frame, positions, study, horizon)
        baseline_observations = evaluate_outcomes(
            frame, baseline_positions, study["outcomes"]
        ) if baseline_positions else pd.DataFrame()
        event_summary = summarize_observations(
            observations, seed=int(study["baseline"].get("seed", 731))
        )
        baseline_summary = summarize_observations(
            baseline_observations, seed=int(study["baseline"].get("seed", 731))
        )
        summary = compare_with_baseline(event_summary, baseline_summary)
        survival = pd.concat(
            [
                kaplan_meier_table(group).assign(outcome=outcome)
                for outcome, group in observations.groupby("outcome")
            ],
            ignore_index=True,
        ) if not observations.empty else pd.DataFrame()
        study_results.append(
            {
                "id": study["id"],
                "anchor": anchor,
                "event_count": len(positions),
                "baseline_count": len(baseline_positions),
                "horizon": horizon,
                "events": _event_context(frame, positions, research),
                "observations": observations,
                "baseline_observations": baseline_observations,
                "summary": summary,
                "survival": survival,
            }
        )
    contrast_results = _build_study_contrasts(research, study_results)
    answer = format_research_answer(
        research,
        study_results,
        contrast_results,
        len(frame),
    )
    return ResearchResult(
        research,
        frame,
        study_results,
        contrast_results,
        answer,
    )


def _build_study_contrasts(
    research: dict,
    studies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(study["id"]): study for study in studies}
    results: list[dict[str, Any]] = []
    for definition in research.get("contrasts", []):
        left = by_id[str(definition["left_study"])]
        right = by_id[str(definition["right_study"])]
        left_summary = left["summary"]
        right_summary = right["summary"]
        rows: list[dict[str, Any]] = []
        if not left_summary.empty and not right_summary.empty:
            left_by_outcome = left_summary.set_index("outcome", drop=False)
            right_by_outcome = right_summary.set_index("outcome", drop=False)
            for outcome in sorted(
                set(left_by_outcome.index) & set(right_by_outcome.index)
            ):
                left_row = left_by_outcome.loc[outcome]
                right_row = right_by_outcome.loc[outcome]
                function_name = str(left_row.get("function", ""))
                waiting_time = function_name.startswith("time_to_")
                left_mean = float(
                    left_row.get(
                        "restricted_mean" if waiting_time else "mean",
                        np.nan,
                    )
                )
                right_mean = float(
                    right_row.get(
                        "restricted_mean" if waiting_time else "mean",
                        np.nan,
                    )
                )
                left_median = float(
                    left_row.get(
                        "km_median" if waiting_time else "median",
                        np.nan,
                    )
                )
                right_median = float(
                    right_row.get(
                        "km_median" if waiting_time else "median",
                        np.nan,
                    )
                )
                left_values = pd.to_numeric(
                    left["observations"].loc[
                        left["observations"]["outcome"] == outcome,
                        "value",
                    ],
                    errors="coerce",
                ).dropna().to_numpy(dtype=float)
                right_values = pd.to_numeric(
                    right["observations"].loc[
                        right["observations"]["outcome"] == outcome,
                        "value",
                    ],
                    errors="coerce",
                ).dropna().to_numpy(dtype=float)
                difference_ci_low = np.nan
                difference_ci_high = np.nan
                if not waiting_time and len(left_values) and len(right_values):
                    rng = np.random.default_rng(731)
                    bootstrap_difference = (
                        rng.choice(
                            left_values,
                            size=(1000, len(left_values)),
                            replace=True,
                        ).mean(axis=1)
                        - rng.choice(
                            right_values,
                            size=(1000, len(right_values)),
                            replace=True,
                        ).mean(axis=1)
                    )
                    difference_ci_low, difference_ci_high = [
                        float(value)
                        for value in np.quantile(
                            bootstrap_difference,
                            [0.025, 0.975],
                        )
                    ]
                rows.append(
                    {
                        "outcome": str(outcome),
                        "function": function_name,
                        "comparison_statistic": (
                            "restricted_mean_and_km_median"
                            if waiting_time
                            else "arithmetic_mean_and_median"
                        ),
                        "left_mean": left_mean,
                        "right_mean": right_mean,
                        "mean_difference": left_mean - right_mean,
                        "left_median": left_median,
                        "right_median": right_median,
                        "median_difference": left_median - right_median,
                        "mean_difference_ci_low": difference_ci_low,
                        "mean_difference_ci_high": difference_ci_high,
                        "left_positive_rate": float(
                            left_row.get(
                                "completion_rate"
                                if waiting_time
                                else "positive_rate",
                                np.nan,
                            )
                        ),
                        "right_positive_rate": float(
                            right_row.get(
                                "completion_rate"
                                if waiting_time
                                else "positive_rate",
                                np.nan,
                            )
                        ),
                        "left_observations": int(
                            left_row.get("observations", 0)
                        ),
                        "right_observations": int(
                            right_row.get("observations", 0)
                        ),
                    }
                )
        results.append(
            {
                "id": str(definition["id"]),
                "left_study": str(definition["left_study"]),
                "right_study": str(definition["right_study"]),
                "left_event_count": int(left["event_count"]),
                "right_event_count": int(right["event_count"]),
                "summary": pd.DataFrame(rows),
            }
        )
    return results


def _number(value: Any) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(value):
        return "n/a"
    if abs(value) < 0.01 and value != 0:
        return f"{value:.4f}"
    return f"{value:.3f}"


def _outcome_number(value: Any, function_name: str) -> str:
    if function_name in {
        "forward_return",
        "return_to_event",
        "forward_volatility",
        "forward_drawdown",
    }:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "n/a"
        return f"{numeric * 100:.2f}%" if np.isfinite(numeric) else "n/a"
    return _number(value)


def format_research_answer(
    research: dict,
    studies: list[dict[str, Any]],
    contrasts: list[dict[str, Any]],
    rows: int,
) -> str:
    lines = [
        f"**Answer to: {research['question']}**",
        "",
        f"The engine evaluated {rows:,} aligned observations. This is a historical event study, not a trading simulation.",
    ]
    for study in studies:
        lines.extend(
            [
                "",
                f"**{study['id']}** — {study['event_count']:,} retained `{study['anchor']}` events"
                + (
                    f", compared with {study['baseline_count']:,} baseline dates."
                    if study["baseline_count"]
                    else "."
                ),
            ]
        )
        summary = study["summary"]
        if summary.empty:
            lines.append("No complete numerical outcomes were available for this event definition.")
            continue
        for _, row in summary.iterrows():
            function_name = str(row.get("function", ""))
            if function_name.startswith("time_to_") and int(row.get("censored", 0)):
                reached = int(row["observations"]) - int(row["censored"])
                sentence = (
                    f"- `{row['outcome']}`: the event was observed in {reached} of "
                    f"{int(row['observations'])} observations; {int(row['censored'])} were "
                    "right-censored"
                )
                km_median = float(row.get("km_median", np.nan))
                restricted_mean = float(row.get("restricted_mean", np.nan))
                if np.isfinite(km_median):
                    sentence += f"; Kaplan-Meier median {km_median:.2f} bars"
                else:
                    sentence += "; the Kaplan-Meier median was not reached"
                if np.isfinite(restricted_mean):
                    sentence += (
                        f"; restricted mean waiting time {restricted_mean:.2f} bars"
                    )
                lines.append(sentence + ".")
                continue
            sentence = (
                f"- `{row['outcome']}`: median {_outcome_number(row['median'], function_name)}, "
                f"mean {_outcome_number(row['mean'], function_name)}, middle 50% "
                f"{_outcome_number(row['q25'], function_name)} to "
                f"{_outcome_number(row['q75'], function_name)}"
            )
            if np.isfinite(float(row.get("baseline_mean", np.nan))):
                sentence += (
                    f"; baseline mean {_outcome_number(row['baseline_mean'], function_name)}, "
                    f"difference {_outcome_number(row['mean_difference'], function_name)}"
                )
            if int(row.get("censored", 0)):
                sentence += f"; {int(row['censored'])} right-censored observations"
            lines.append(sentence + ".")
    for contrast in contrasts:
        lines.extend(
            [
                "",
                f"**{contrast['id']}** — direct historical contrast of "
                f"`{contrast['left_study']}` minus `{contrast['right_study']}`.",
            ]
        )
        summary = contrast["summary"]
        if summary.empty:
            lines.append(
                "No shared complete numerical outcomes were available for this contrast."
            )
            continue
        for _, row in summary.iterrows():
            function_name = str(row.get("function", ""))
            mean_label = (
                "restricted mean waiting time"
                if function_name.startswith("time_to_")
                else "mean"
            )
            lines.append(
                f"- `{row['outcome']}`: "
                f"{contrast['left_study']} {mean_label} "
                f"{_outcome_number(row['left_mean'], function_name)}, "
                f"{contrast['right_study']} {mean_label} "
                f"{_outcome_number(row['right_mean'], function_name)}, "
                f"direct difference "
                f"{_outcome_number(row['mean_difference'], function_name)}."
            )
    lines.extend(
        [
            "",
            "The DSL below is the exact, deterministic definition used to find events and collect outcomes. "
            "Association in past data does not establish causation or future behavior.",
        ]
    )
    return "\n".join(lines)
