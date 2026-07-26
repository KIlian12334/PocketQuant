"""Conversation context builder for follow-up Research questions."""

from __future__ import annotations

import json
from typing import Any


def _latest(messages: list[dict], role: str) -> dict | None:
    return next(
        (message for message in reversed(messages) if message.get("role") == role),
        None,
    )


def _latest_substantive_user(messages: list[dict]) -> dict | None:
    retry_words = {
        "retry",
        "try again",
        "again",
        "rerun",
        "erneut",
        "nochmal",
        "noch einmal",
    }
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = str(message.get("content", "")).strip().lower()
        if content and content not in retry_words:
            return message
    return _latest(messages, "user")


def build_research_followup_prompt(
    user_message: str,
    messages: list[dict[str, Any]],
) -> str:
    """Carry the prior research request and executable state into a follow-up.

    The visible chat message remains untouched. This expanded text is used only by
    the Research DSL compiler.
    """
    current = str(user_message).strip()
    previous_user = _latest_substantive_user(messages)
    previous_assistant = _latest(messages, "assistant")
    if previous_user is None and previous_assistant is None:
        return current

    sections = [
        "The user is continuing an existing PocketQuant Research conversation.",
    ]
    if previous_user is not None:
        sections.append(
            "Previous user request:\n"
            + str(previous_user.get("content", "")).strip()
        )
    if previous_assistant is not None:
        result_state = previous_assistant.get("research_result")
        previous_dsl = previous_assistant.get("research_dsl")
        if isinstance(result_state, dict):
            previous_dsl = result_state.get("research", previous_dsl)
            answer = str(result_state.get("answer", "")).strip()
            if answer:
                sections.append("Previous deterministic result:\n" + answer)
        if isinstance(previous_dsl, dict):
            sections.append(
                "Previous executable or failed Research DSL:\n"
                + json.dumps(previous_dsl, ensure_ascii=False)
            )
        assistant_text = str(previous_assistant.get("content", "")).strip()
        if assistant_text:
            sections.append("Previous system response:\n" + assistant_text)
    sections.extend(
        [
            "Current user instruction:\n" + current,
            (
                "Return one complete Research DSL object that applies the current "
                "instruction to this context. Preserve every previous feature, comparison, "
                "and event definition exactly unless the user explicitly asks to replace "
                "or redefine it, including a plain-language correction such as `an uptrend "
                "must contain higher lows`; add new IDs and measurements for referential follow-ups "
                "such as `these uptrends`. If the user said retry, repair the previous "
                "failure without changing the original research intent."
            ),
        ]
    )
    return "\n\n".join(section for section in sections if section.strip())
