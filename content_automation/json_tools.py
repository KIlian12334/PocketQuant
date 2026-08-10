from __future__ import annotations

import json
import re
from typing import Any


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse one model-produced JSON object without accepting trailing prose."""
    cleaned = _FENCE_RE.sub("", str(text or "").strip()).strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("The model response must be one JSON object.")
    return value


def finite_number(value: Any, *, name: str) -> float:
    number = float(value)
    if number != number or number in {float("inf"), float("-inf")}:
        raise ValueError(f"{name} must be finite.")
    return number
