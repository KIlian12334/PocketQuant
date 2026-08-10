from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import random
from typing import Any

from litescript_system_prompt import LITESCRIPT_NL_SYSTEM_PROMPT

from .openai_gateway import OpenAIGateway


COMPLEXITY_MODES = ("normal", "advanced_features", "portfolio")


@dataclass(frozen=True)
class StrategyDraft:
    title: str
    thesis: str
    complexity: str
    litescript: str


def deterministic_mode(run_date: date) -> str:
    seed = int(hashlib.sha256(run_date.isoformat().encode()).hexdigest()[:16], 16)
    return random.Random(seed).choice(COMPLEXITY_MODES)


def generate_strategy(
    gateway: OpenAIGateway,
    *,
    run_date: date,
    attempt: int,
    forced_mode: str | None = None,
) -> StrategyDraft:
    mode = forced_mode or deterministic_mode(run_date)
    if mode not in COMPLEXITY_MODES:
        raise ValueError(f"Unknown complexity mode: {mode}")

    instructions = (
        LITESCRIPT_NL_SYSTEM_PROMPT
        + "\n\nCONTENT JOB OVERRIDE (THIS SUPERSEDES THE OUTPUT CONTRACT ABOVE)\n"
        + "Return exactly one JSON object with keys title, thesis, complexity, and "
          "litescript. The litescript value must be a complete compilable program. "
          "Do not include Markdown. Do not select a strategy because you expect it to "
          "be profitable; choose a clear, auditable historical hypothesis."
    )
    prompt = f"""
Create the PocketQuant strategy for the daily historical backtest post.
Run date: {run_date.isoformat()}
Attempt: {attempt}
Complexity mode: {mode}

Use BTCUSD or ETHUSD and a supported timeframe. Keep it understandable enough
to explain in four slides. In normal mode use common indicators. In
advanced_features mode use at least one causal structure/event feature. In
portfolio mode use both BTCUSD and ETHUSD with an explicit relationship or
portfolio rule. Include neutral risk controls. Never claim future performance.
""".strip()
    result = gateway.json_response(
        instructions=instructions,
        prompt=prompt,
        reasoning_effort="high",
    )
    draft = StrategyDraft(
        title=str(result.get("title", "")).strip(),
        thesis=str(result.get("thesis", "")).strip(),
        complexity=str(result.get("complexity", mode)).strip(),
        litescript=str(result.get("litescript", "")).strip(),
    )
    if not draft.title or not draft.thesis or not draft.litescript:
        raise ValueError("Strategy response omitted title, thesis, or litescript.")
    return draft
