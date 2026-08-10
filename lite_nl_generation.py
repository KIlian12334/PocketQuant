"""Natural language to LiteScript generation without a second execution path."""

from __future__ import annotations

import json
from typing import Any

from advice_safety import raise_if_model_blocked, with_anti_advice_system_policy
from litescript_system_prompt import LITESCRIPT_NL_SYSTEM_PROMPT
from quant_script import compile_litescript


class LiteScriptCompilationError(ValueError):
    """Keep the rejected source available to the chat and audit UI."""

    def __init__(self, source: str, cause: Exception):
        super().__init__(str(cause))
        self.litescript = str(source)


def _parse_response(payload: Any) -> tuple[dict[str, Any], str]:
    if isinstance(payload, str):
        parsed = json.loads(payload)
    elif isinstance(payload, dict):
        parsed = payload
    else:
        raise TypeError("Lite NL returned neither JSON text nor a JSON object.")
    raise_if_model_blocked(parsed)
    source = str(parsed.get("litescript", "")).strip()
    if not source:
        raise ValueError("Lite NL response is missing the `litescript` source.")
    return parsed, source


def request_litescript(
    backtester,
    prompt_to_send: str,
    model_name: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Generate, compiler-check, and once repair one complete LiteScript program."""

    original_prompt = str(prompt_to_send).strip()
    request_prompt = original_prompt
    system_prompt = with_anti_advice_system_policy(LITESCRIPT_NL_SYSTEM_PROMPT)
    raw_payload: Any = None
    source = ""
    compiled: dict[str, Any] | None = None

    for attempt in range(2):
        raw_payload = backtester.request_strategy_from_llm(
            request_prompt,
            system_prompt,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
        )
        _, source = _parse_response(raw_payload)
        try:
            compiled = compile_litescript(source, validate=True)
            break
        except (TypeError, ValueError) as exc:
            if attempt >= 1:
                raise LiteScriptCompilationError(source, exc) from exc
            request_prompt = (
                f"{original_prompt}\n\n"
                "Your previous LiteScript did not compile. Return a corrected complete "
                "JSON object containing the entire LiteScript program. Do not explain it.\n"
                f"Compiler error: {exc}\n\n"
                "Invalid LiteScript:\n"
                f"{source}"
            )

    if compiled is None:
        raise RuntimeError("Lite NL generation did not produce compiled LiteScript.")
    return {
        "litescript": source,
        "generated_strategy_json": compiled,
        "strategy_payload": compiled,
        "raw_response_text": (
            raw_payload if isinstance(raw_payload, str)
            else json.dumps(raw_payload, ensure_ascii=False)
        ),
    }


__all__ = ["LiteScriptCompilationError", "request_litescript"]
