"""Single-strategy Natural Language generation for PocketQuant."""

from __future__ import annotations

import json
from typing import Any

from advice_safety import validate_neutral_request, with_anti_advice_system_policy


CAPABILITY_NORMAL = "normal"
CAPABILITY_ADVANCED = "advanced"
CAPABILITY_PORTFOLIO = "portfolio"


def request_strategy(
    backtester,
    prompt_to_send: str,
    model_name: str,
    reasoning_effort: str,
    advanced_features: bool = False,
    *,
    capability_mode: str | None = None,
    safety_text: str | None = None,
) -> dict[str, Any]:
    """Generate one DSL strategy, allowing one correction for invalid DSL.

    This function intentionally has no strategy-count argument and no winner
    selection. One user request produces one model interpretation.
    """
    validate_neutral_request(
        safety_text if safety_text is not None else prompt_to_send,
        mode="strategy",
    )
    request_prompt = prompt_to_send
    strategy_payload = None
    generated_strategy_json = None
    selected_system_prompt = backtester.system_prompt
    selected_capability = normalize_capability_mode(
        capability_mode,
        advanced_features=advanced_features,
    )
    if selected_capability == CAPABILITY_PORTFOLIO:
        from portfolio_system_prompt import portfolio_system_prompt

        selected_system_prompt = portfolio_system_prompt(selected_system_prompt)
    elif selected_capability == CAPABILITY_ADVANCED:
        from feature_system_prompt import advanced_system_prompt

        selected_system_prompt = advanced_system_prompt(selected_system_prompt)
    selected_system_prompt = with_anti_advice_system_policy(selected_system_prompt)

    for attempt in range(2):
        strategy_payload = backtester.request_strategy_from_llm(
            request_prompt,
            selected_system_prompt,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
        )
        generated_strategy_json = backtester.parse_strategy_payload(strategy_payload)
        try:
            generated_strategy_json = backtester.validate_strategy_contract(
                generated_strategy_json
            )
            break
        except (TypeError, ValueError) as exc:
            if attempt >= 1:
                raise
            request_prompt = (
                f"{prompt_to_send}\n\n"
                "Your previous strategy JSON failed PocketQuant DSL validation.\n"
                f"Validation error: {exc}\n\n"
                "Return a corrected full JSON object. Preserve the user's intent, but ensure "
                "every class referenced by entry_if, pause_if, and exit_if is defined in "
                "comparisons.class. Do not confuse comparison IDs with class IDs.\n\n"
                "Invalid JSON:\n"
                f"{json.dumps(generated_strategy_json, ensure_ascii=False)}"
            )

    return {
        "strategy_payload": strategy_payload,
        "generated_strategy_json": generated_strategy_json,
        "raw_response_text": _serialize_payload(strategy_payload),
    }


def normalize_capability_mode(
    value: str | None,
    *,
    advanced_features: bool = False,
) -> str:
    if value is None:
        return CAPABILITY_ADVANCED if advanced_features else CAPABILITY_NORMAL
    normalized = str(value).strip().lower()
    aliases = {
        "normal": CAPABILITY_NORMAL,
        "standard": CAPABILITY_NORMAL,
        "advanced": CAPABILITY_ADVANCED,
        "advanced_functions": CAPABILITY_ADVANCED,
        "portfolio": CAPABILITY_PORTFOLIO,
        "advanced_portfolio": CAPABILITY_PORTFOLIO,
    }
    if normalized not in aliases:
        raise ValueError(
            "Capability mode must be normal, advanced, or portfolio."
        )
    return aliases[normalized]


def _serialize_payload(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, indent=2, ensure_ascii=False)
    except TypeError:
        return str(payload)
