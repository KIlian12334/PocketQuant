"""Automatic one-shot repair around the standalone Research executor."""

from __future__ import annotations

from typing import Callable

from research_engine import run_research
from research_generation import request_research_repair
from market_data_router import MarketDataAccessError


def run_research_with_repair(
    backtester,
    generated: dict,
    request_context: str,
    model_name: str,
    reasoning_effort: str,
    *,
    runner: Callable = run_research,
):
    """Run once, repair the DSL once on execution failure, then run once more."""
    try:
        return runner(generated["research_dsl"]), generated, False
    except MarketDataAccessError:
        # Entitlement or data-availability failures are deterministic and must
        # never consume a second model call attempting to rewrite valid DSL.
        raise
    except Exception as first_error:
        repaired = request_research_repair(
            backtester,
            request_context,
            generated["research_dsl"],
            first_error,
            model_name,
            reasoning_effort,
        )
        try:
            return runner(repaired["research_dsl"]), repaired, True
        except Exception as second_error:
            raise RuntimeError(
                "Research execution failed, and the automatic DSL repair also failed. "
                f"Initial error: {first_error}. Repair error: {second_error}"
            ) from second_error
