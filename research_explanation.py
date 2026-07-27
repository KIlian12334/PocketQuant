"""One-call, prompt-independent explanation of executed Research DSL and results."""

from __future__ import annotations

import importlib
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

import research_explanation_prompt


REQUIRED_KEYS = {"summary"}


def current_research_explanation_prompt() -> str:
    """Read the latest narration prompt before every explanation request."""
    importlib.invalidate_caches()
    prompt_module = importlib.reload(research_explanation_prompt)
    return str(prompt_module.RESEARCH_EXPLANATION_SYSTEM_PROMPT)


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_value(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(nested) for nested in value]
    return value


def executable_dsl_for_narration(research: dict) -> dict:
    """Remove model-authored prose so the narrator reads executable semantics only."""
    return _json_value(
        {
            "features": research.get("features", {}),
            "comparisons": research.get("comparisons", []),
            "events": research.get("events", {}),
            "studies": research.get("studies", []),
        }
    )


def deterministic_result_for_narration(result) -> dict:
    studies = []
    for study in result.studies:
        events = study.get("events")
        event_timestamps = []
        if isinstance(events, pd.DataFrame) and "timestamp" in events:
            event_timestamps = [
                _json_value(value)
                for value in events["timestamp"].tolist()[:25]
            ]
        summary = study.get("summary")
        summary_rows = (
            [_json_value(row) for row in summary.to_dict(orient="records")]
            if isinstance(summary, pd.DataFrame)
            else []
        )
        survival = study.get("survival")
        survival_rows = (
            [_json_value(row) for row in survival.to_dict(orient="records")]
            if isinstance(survival, pd.DataFrame)
            else []
        )
        studies.append(
            {
                "study_id": study.get("id"),
                "anchor_event": study.get("anchor"),
                "retained_event_count": int(study.get("event_count", 0)),
                "baseline_date_count": int(study.get("baseline_count", 0)),
                "maximum_horizon_bars": int(study.get("horizon", 0)),
                "event_timestamps": event_timestamps,
                "summary": summary_rows,
                "survival": survival_rows,
            }
        )
    contrasts = []
    for contrast in getattr(result, "contrasts", []):
        summary = contrast.get("summary")
        contrasts.append(
            {
                "contrast_id": contrast.get("id"),
                "left_study": contrast.get("left_study"),
                "right_study": contrast.get("right_study"),
                "left_event_count": int(contrast.get("left_event_count", 0)),
                "right_event_count": int(contrast.get("right_event_count", 0)),
                "summary": (
                    [_json_value(row) for row in summary.to_dict(orient="records")]
                    if isinstance(summary, pd.DataFrame)
                    else []
                ),
            }
        )
    return {
        "aligned_observation_rows": int(len(result.compiled_frame)),
        "studies": studies,
        "contrasts": contrasts,
    }


def build_narration_input(result) -> str:
    """Build the only user-message content seen by the narration API call."""
    payload = {
        "executable_research_dsl": executable_dsl_for_narration(result.research),
        "deterministic_engine_result": deterministic_result_for_narration(result),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def validate_narration(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Research narrator must return one JSON object.")
    missing = REQUIRED_KEYS - set(payload)
    extra = set(payload) - REQUIRED_KEYS
    if missing or extra:
        raise ValueError(
            "Research narrator returned an invalid shape. "
            f"Missing: {sorted(missing)}; extra: {sorted(extra)}."
        )
    summary = " ".join(str(payload["summary"]).split())
    if not summary:
        raise ValueError("Research narrator returned an empty summary.")
    if re.search(r"[.!?]\s+\S", summary):
        raise ValueError("Research narrator must return exactly one sentence.")
    if summary[-1] not in ".!?":
        summary += "."
    displayed_text = summary.lower()
    unsafe_patterns = [
        r"\bwill\b",
        r"\b(?:gonna|going\s+to)\b",
        r"\b(?:is|are)\s+(?:likely|expected)\s+to\b",
        r"\bshould\s+(?:buy|sell|short|hold|trade|invest)\b",
        r"\b(?:buy|sell|short)\s+(?:now|signal|recommendation)\b",
        r"\b(?:we|i)\s+recommend\b",
        r"\bprice\s+target\b",
    ]
    if any(re.search(pattern, displayed_text) for pattern in unsafe_patterns):
        raise ValueError(
            "Research narrator produced predictive or advisory language; the "
            "deterministic historical result must be shown instead."
        )
    return {"summary": summary}


def request_research_explanation(
    backtester,
    result,
    *,
    model_name: str = "gpt-5-mini",
    reasoning_effort: str = "minimal",
) -> dict:
    """Make exactly one independent narration call.

    The function intentionally has no original-prompt parameter.
    """
    raw = backtester.request_strategy_from_llm(
        build_narration_input(result),
        current_research_explanation_prompt(),
        model_name=model_name,
        reasoning_effort=reasoning_effort,
    )
    parsed = backtester.parse_strategy_payload(raw)
    return validate_narration(parsed)


def narration_markdown(narration: dict) -> str:
    def compact(value):
        return " ".join(str(value).split())

    if "summary" in narration:
        return compact(narration["summary"])

    # Keep old in-memory chat messages readable as one sentence after hot reload.
    tested = compact(
        narration.get("tested")
        or narration.get("audit_summary")
        or narration.get("event_definition", "")
    ).rstrip(".!?")
    results = narration.get("results") or narration.get("findings") or []
    first_result = compact(results[0]).rstrip(".!?") if results else ""
    if tested and first_result:
        return f"{tested}; {first_result[:1].lower() + first_result[1:]}."
    return f"{first_result or tested or 'Historical summary unavailable'}."
