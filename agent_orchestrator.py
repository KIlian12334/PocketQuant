"""Planning and coordination primitives for PocketQuant Agent Mode."""

from __future__ import annotations

import copy
import json
import math
import queue
import re
import signal
import threading
import time
from collections.abc import Mapping
from numbers import Real
from typing import Any, Callable


RESEARCH_COUNT = 5
CANDIDATE_COUNT = 4
MAX_SELECTED_STRATEGIES = 3
DEFAULT_RESEARCH_TIMEOUT_SECONDS = 240.0
DEFAULT_CANDIDATE_TIMEOUT_SECONDS = 360.0
DEFAULT_PORTFOLIO_TIMEOUT_SECONDS = 120.0


class PipelineTaskTimeout(TimeoutError):
    """Raised when one bounded pipeline task does not return before its deadline."""


class _PipelineDeadlineInterrupt(BaseException):
    """Bypass broad runner ``except Exception`` blocks before conversion."""

SUPPORTED_ASSETS = ("BTC-USD", "ETH-USD")
_ASSET_PATTERNS = {
    "BTC-USD": re.compile(r"(?<![a-z0-9])(?:btc(?:-usd)?|bitcoin)(?![a-z0-9])", re.IGNORECASE),
    "ETH-USD": re.compile(r"(?<![a-z0-9])(?:eth(?:-usd)?|ethereum)(?![a-z0-9])", re.IGNORECASE),
}


def _mentioned_assets(value: Any) -> list[str]:
    """Return explicitly named supported assets in their order of appearance."""

    text = str(value or "")
    matches = []
    for asset, pattern in _ASSET_PATTERNS.items():
        match = pattern.search(text)
        if match:
            matches.append((match.start(), asset))
    return [asset for _, asset in sorted(matches)]


def _asset_prefix(asset: str) -> str:
    return str(asset).split("-", 1)[0].lower()


def _asset_name(asset: str) -> str:
    return str(asset).split("-", 1)[0]


def _uses_unrequested_asset(value: Any, requested_assets: list[str]) -> bool:
    return bool(requested_assets) and any(
        asset not in requested_assets for asset in _mentioned_assets(value)
    )


def _fallback_portfolio_plan(prompt: str) -> dict[str, Any]:
    goal = str(prompt).strip() or "Build a momentum-based crypto portfolio."
    requested_assets = _mentioned_assets(prompt)
    assets = requested_assets or list(SUPPORTED_ASSETS)
    primary = assets[0]
    secondary = assets[1] if len(assets) > 1 else None
    primary_name = _asset_name(primary)
    primary_key = _asset_prefix(primary)

    research = [
        {
            "key": f"{primary_key}_trend_persistence",
            "title": f"{primary_name} trend persistence",
            "question": (
                f"Historically, what were {primary} returns 5, 20, and 60 bars after "
                "the 20-period SMA crossed above the 50-period SMA on 4-hour candles?"
            ),
        },
        {
            "key": (
                f"{_asset_prefix(secondary)}_trend_persistence"
                if secondary else f"{primary_key}_multi_horizon_momentum"
            ),
            "title": (
                f"{_asset_name(secondary)} trend persistence"
                if secondary else f"{primary_name} multi-horizon momentum"
            ),
            "question": (
                f"Historically, what were {secondary} returns 5, 20, and 60 bars after "
                "the 20-period SMA crossed above the 50-period SMA on 4-hour candles?"
                if secondary else
                f"Historically, how did {primary} 5, 20, and 60-bar forward returns differ "
                "after its 20-bar and 60-bar returns were both above zero on 4-hour candles?"
            ),
        },
        {
            "key": f"{primary_key}_momentum_regimes",
            "title": f"{primary_name} momentum regimes",
            "question": (
                f"Historically, how did {primary} 20-bar forward return and drawdown differ "
                "after its 20-bar return crossed above zero on 4-hour candles?"
            ),
        },
        {
            "key": f"{primary_key}_volatility_spikes",
            "title": f"{primary_name} volatility spike behavior",
            "question": (
                f"Historically, what happened to {primary} forward return, volatility, and "
                "drawdown 5 and 20 bars after 20-bar realized volatility entered its top decile?"
            ),
        },
        {
            "key": "cross_asset_regime" if secondary else f"{primary_key}_trend_volatility_interaction",
            "title": (
                f"{primary_name} and {_asset_name(secondary)} correlation regimes"
                if secondary else f"{primary_name} trend and volatility interaction"
            ),
            "question": (
                f"Historically, what happened to {primary} and {secondary} 20-bar forward returns "
                "after their 50-bar return correlation crossed above 0.7 on 4-hour candles?"
                if secondary else
                f"Historically, what happened to {primary} 20-bar forward return and drawdown when "
                "price was above its 200-period SMA while 20-bar realized volatility was below its median?"
            ),
        },
    ]
    research_keys = [item["key"] for item in research]
    candidates = [
        {
            "key": f"{primary_key}_sma_core",
            "title": f"{primary_name} core trend",
            "asset": primary,
            "interval": "4h",
            "objective": (
                f"Build a long-only {primary} 20/50 SMA crossover strategy with a 200 SMA "
                "trend filter and conservative volatility-aware risk controls."
            ),
            "research_keys": research_keys,
        },
        {
            "key": (
                f"{_asset_prefix(secondary)}_sma_diversifier"
                if secondary else f"{primary_key}_daily_momentum"
            ),
            "title": (
                f"{_asset_name(secondary)} trend diversifier"
                if secondary else f"{primary_name} daily momentum"
            ),
            "asset": secondary or primary,
            "interval": "4h" if secondary else "1d",
            "objective": (
                f"Build a long-only {secondary} 20/50 SMA crossover strategy with a 200 SMA "
                "trend filter and conservative volatility-aware risk controls."
                if secondary else
                f"Build a long-only {primary} daily momentum strategy using a 20/60 EMA crossover, "
                "a slow trend filter, and conservative volatility-aware risk controls."
            ),
            "research_keys": research_keys,
        },
        {
            "key": f"{primary_key}_fast_momentum",
            "title": f"{primary_name} fast momentum",
            "asset": primary,
            "interval": "1h",
            "objective": (
                f"Build a long-only {primary} 12/36 EMA momentum strategy that pauses during "
                "extreme volatility and exits when trend strength fails."
            ),
            "research_keys": research_keys,
        },
        {
            "key": f"{primary_key}_defensive_trend",
            "title": f"{primary_name} defensive trend",
            "asset": primary,
            "interval": "4h",
            "objective": (
                f"Build a long-only {primary} slow trend strategy using a 50/200 SMA regime "
                "filter, an ATR-based exit, and a volatility pause."
            ),
            "research_keys": research_keys,
        },
    ]
    return {
        "goal": goal,
        "summary": (
            f"Research five momentum hypotheses for {', '.join(assets)} and validate "
            "four executable candidates."
        ),
        "research": research,
        "candidates": candidates,
        "portfolio": {
            "key": "paper_portfolio",
            "title": "Momentum paper portfolio",
            "mode": "paper",
            "maximum_strategies": MAX_SELECTED_STRATEGIES,
        },
    }


def _normalise_plan(plan: Any, prompt: str) -> dict[str, Any]:
    fallback = _fallback_portfolio_plan(prompt)
    requested_assets = _mentioned_assets(prompt)
    if not isinstance(plan, dict):
        return fallback

    research = plan.get("research")
    candidates = plan.get("candidates")
    if not isinstance(research, list) or len(research) != RESEARCH_COUNT:
        research = fallback["research"]
    if not isinstance(candidates, list) or len(candidates) != CANDIDATE_COUNT:
        candidates = fallback["candidates"]

    clean_research = []
    seen = set()
    for index, item in enumerate(research):
        if not isinstance(item, dict):
            item = fallback["research"][index]
        elif _uses_unrequested_asset(
            f"{item.get('key', '')} {item.get('title', '')} {item.get('question', '')}",
            requested_assets,
        ):
            item = fallback["research"][index]
        key = str(item.get("key") or f"research_{index + 1}").strip()
        if not key or key in seen:
            key = f"research_{index + 1}"
        seen.add(key)
        clean_research.append({
            "key": key,
            "title": str(item.get("title") or f"Research {index + 1}").strip(),
            "question": str(item.get("question") or fallback["research"][index]["question"]).strip(),
        })

    research_keys = {item["key"] for item in clean_research}
    clean_candidates = []
    seen.clear()
    for index, item in enumerate(candidates):
        if not isinstance(item, dict):
            item = fallback["candidates"][index]
        else:
            candidate_asset = str(item.get("asset") or "").strip().upper()
            candidate_text = (
                f"{item.get('key', '')} {item.get('title', '')} "
                f"{item.get('objective', '')}"
            )
            if (
                candidate_asset not in SUPPORTED_ASSETS
                or (requested_assets and candidate_asset not in requested_assets)
                or _uses_unrequested_asset(candidate_text, requested_assets)
            ):
                item = fallback["candidates"][index]
        key = str(item.get("key") or f"candidate_{index + 1}").strip()
        if not key or key in seen:
            key = f"candidate_{index + 1}"
        seen.add(key)
        linked = [
            str(value) for value in item.get("research_keys", [])
            if str(value) in research_keys
        ] or sorted(research_keys)
        clean_candidates.append({
            "key": key,
            "title": str(item.get("title") or f"Candidate {index + 1}").strip(),
            "asset": str(item.get("asset") or fallback["candidates"][index]["asset"]).upper(),
            "interval": str(item.get("interval") or fallback["candidates"][index]["interval"]).lower(),
            "objective": str(item.get("objective") or fallback["candidates"][index]["objective"]).strip(),
            "research_keys": linked,
        })

    portfolio = plan.get("portfolio") if isinstance(plan.get("portfolio"), dict) else {}
    goal = str(plan.get("goal") or prompt).strip()
    summary = str(plan.get("summary") or fallback["summary"]).strip()
    portfolio_title = str(portfolio.get("title") or "Research portfolio").strip()
    if _uses_unrequested_asset(goal, requested_assets):
        goal = str(prompt).strip()
    if _uses_unrequested_asset(summary, requested_assets):
        summary = fallback["summary"]
    if _uses_unrequested_asset(portfolio_title, requested_assets):
        portfolio_title = fallback["portfolio"]["title"]
    return {
        "goal": goal,
        "summary": summary,
        "research": clean_research,
        "candidates": clean_candidates,
        "portfolio": {
            "key": "paper_portfolio",
            "title": portfolio_title,
            "mode": "paper",
            "maximum_strategies": MAX_SELECTED_STRATEGIES,
        },
    }


def plan_portfolio_pipeline(
    prompt: str,
    *,
    model: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Plan a bounded, executable research-to-paper portfolio run."""

    from openai import OpenAI
    from backtester_v5 import load_openai_api_key

    instruction = """You coordinate PocketQuant's private quantitative research workspace.
Turn the user's goal into exactly five causal historical Research DSL questions and exactly
four distinct long-only BTC-USD or ETH-USD spot strategy candidates. Each research question
must be a standalone empirical event-study question with explicit asset, interval, event,
outcomes, and horizons. Each candidate must be implementable as one LiteScript program and
must name its asset and interval. Diversify time scales and failure modes; do not create tiny
parameter variations. Research may measure historical performance but must not predict future
returns. The runtime will perform development and chronological out-of-sample simulations,
reject weak candidates, derive capped risk weights, and prepare a paper portfolio. Treat an
explicitly named asset universe as binding: when the user names only BTC, never add ETH, and
when the user names only ETH, never add BTC."""
    schema = {
        "name": "agent_portfolio_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "goal": {"type": "string"},
                "summary": {"type": "string"},
                "research": {
                    "type": "array", "minItems": RESEARCH_COUNT, "maxItems": RESEARCH_COUNT,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "key": {"type": "string"}, "title": {"type": "string"},
                            "question": {"type": "string"},
                        },
                        "required": ["key", "title", "question"],
                    },
                },
                "candidates": {
                    "type": "array", "minItems": CANDIDATE_COUNT, "maxItems": CANDIDATE_COUNT,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "key": {"type": "string"}, "title": {"type": "string"},
                            "asset": {"type": "string", "enum": ["BTC-USD", "ETH-USD"]},
                            "interval": {"type": "string", "enum": ["1h", "4h", "1d"]},
                            "objective": {"type": "string"},
                            "research_keys": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["key", "title", "asset", "interval", "objective", "research_keys"],
                    },
                },
                "portfolio": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            },
            "required": ["goal", "summary", "research", "candidates", "portfolio"],
        },
    }
    try:
        client = OpenAI(api_key=load_openai_api_key(), timeout=90.0, max_retries=1)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": str(prompt)},
            ],
            response_format={"type": "json_schema", "json_schema": schema},
            reasoning_effort=reasoning_effort,
        )
        plan = json.loads(response.choices[0].message.content)
    except Exception:
        plan = _fallback_portfolio_plan(prompt)
    return _normalise_plan(plan, prompt)


def _finite_with_validity(value: Any, default: float = 0.0) -> tuple[float, bool]:
    try:
        fallback = float(default)
    except (TypeError, ValueError, OverflowError):
        fallback = 0.0
    if not math.isfinite(fallback):
        fallback = 0.0
    if isinstance(value, bool):
        return fallback, False
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback, False
    return (number, True) if math.isfinite(number) else (fallback, False)


def _finite(value: Any, default: float = 0.0) -> float:
    return _finite_with_validity(value, default)[0]


def _finite_json(value: Any) -> Any:
    """Replace non-finite numbers recursively so strict JSON encoding remains valid."""

    if isinstance(value, Mapping):
        return {str(key): _finite_json(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _normalise_metrics(
    value: Any,
    defaults: Mapping[str, float],
) -> tuple[dict[str, Any], set[str]]:
    source = dict(value) if isinstance(value, Mapping) else {}
    clean = _finite_json(source)
    invalid = set()
    for key, default in defaults.items():
        number, valid = _finite_with_validity(source.get(key), default)
        clean[key] = int(max(0.0, number)) if key == "total_trades" else number
        if not valid:
            invalid.add(key)
    return clean, invalid


def _normalise_candidate_artifact(artifact: Mapping[str, Any]) -> tuple[dict[str, Any], set[str], set[str]]:
    normalised = dict(artifact)
    development = dict(artifact.get("development") or {}) if isinstance(artifact.get("development"), Mapping) else {}
    out_of_sample = dict(artifact.get("out_of_sample") or {}) if isinstance(artifact.get("out_of_sample"), Mapping) else {}
    development_metrics, invalid_development = _normalise_metrics(
        development.get("metrics"),
        {"total_return_pct": 0.0},
    )
    out_of_sample_metrics, invalid_out_of_sample = _normalise_metrics(
        out_of_sample.get("metrics"),
        {
            "total_trades": 0.0,
            "max_drawdown_pct": 100.0,
            "total_return_pct": -100.0,
            "sharpe": 0.0,
            "equity_volatility_pct": 0.0,
        },
    )
    development["metrics"] = development_metrics
    out_of_sample["metrics"] = out_of_sample_metrics
    normalised["development"] = development
    normalised["out_of_sample"] = out_of_sample
    return normalised, invalid_development, invalid_out_of_sample


def evaluate_candidate(artifact: dict[str, Any]) -> dict[str, Any]:
    """Apply explicit robustness gates and a deterministic ranking score."""

    if not isinstance(artifact, Mapping):
        raise TypeError("Candidate artifact must be a mapping.")
    normalised, invalid_development, invalid_out_of_sample = _normalise_candidate_artifact(artifact)
    development = normalised["development"]["metrics"]
    out_of_sample = normalised["out_of_sample"]["metrics"]
    trades = int(out_of_sample["total_trades"])
    drawdown = abs(float(out_of_sample["max_drawdown_pct"]))
    oos_return = float(out_of_sample["total_return_pct"])
    dev_return = float(development["total_return_pct"])
    sharpe = float(out_of_sample["sharpe"])
    volatility = abs(float(out_of_sample["equity_volatility_pct"]))

    reasons = []
    if invalid_development:
        reasons.append("missing or non-finite development return")
    if invalid_out_of_sample:
        labels = ", ".join(sorted(invalid_out_of_sample))
        reasons.append(f"missing or non-finite out-of-sample metrics: {labels}")
    if trades < 3:
        reasons.append("fewer than 3 out-of-sample trades")
    if drawdown > 35.0:
        reasons.append("out-of-sample drawdown exceeded 35%")
    if volatility <= 0 and trades > 0:
        reasons.append("unusable out-of-sample volatility estimate")
    stability_penalty = abs(dev_return - oos_return) * 0.20
    score = oos_return + (10.0 * sharpe) - (1.25 * drawdown) - stability_penalty
    return {
        **normalised,
        "passed": not reasons,
        "rejection_reasons": reasons,
        "score": round(_finite(score, -1_000_000.0), 6),
    }


def select_candidates(
    artifacts: list[dict[str, Any]],
    *,
    maximum: int = MAX_SELECTED_STRATEGIES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    evaluated = [evaluate_candidate(item) for item in artifacts]
    ranked = sorted(evaluated, key=lambda item: _finite(item.get("score"), -1_000_000.0), reverse=True)
    limit = max(1, int(_finite(maximum, MAX_SELECTED_STRATEGIES)))
    selected = [item for item in ranked if item["passed"]][:limit]
    return selected, ranked


def capped_weights(raw_weights: dict[str, float], cap: float = 0.50) -> dict[str, float]:
    """Normalise non-negative weights while enforcing a per-strategy cap."""

    clean = {str(key): max(0.0, _finite(value)) for key, value in raw_weights.items()}
    if not clean:
        return {}
    if sum(clean.values()) <= 0:
        clean = {key: 1.0 for key in clean}
    cap = max(1.0 / len(clean), min(1.0, _finite(cap, 0.50)))
    remaining = set(clean)
    weights = {key: 0.0 for key in clean}
    remaining_mass = 1.0
    while remaining:
        total = sum(clean[key] for key in remaining)
        provisional = {
            key: remaining_mass * (clean[key] / total if total else 1.0 / len(remaining))
            for key in remaining
        }
        capped = [key for key, value in provisional.items() if value > cap + 1e-12]
        if not capped:
            weights.update(provisional)
            break
        for key in capped:
            weights[key] = cap
            remaining_mass -= cap
            remaining.remove(key)
    percentages = {key: round(value * 100.0, 1) for key, value in weights.items()}
    difference = round(100.0 - sum(percentages.values()), 1)
    if percentages and difference:
        first = max(percentages, key=percentages.get)
        percentages[first] = round(percentages[first] + difference, 1)
    return percentages


def _normalise_portfolio_result(
    value: Any,
    selected: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("Portfolio builder must return a mapping.")
    portfolio = dict(value)
    metrics, invalid_metrics = _normalise_metrics(
        portfolio.get("metrics"),
        {
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "total_trades": 0.0,
            "strategy_count": 0.0,
        },
    )
    selected = selected or []
    if "strategy_count" in invalid_metrics:
        metrics["strategy_count"] = len(selected)
    portfolio["metrics"] = metrics
    selected_keys = [str(item.get("key")) for item in selected if str(item.get("key") or "")]
    supplied = portfolio.get("allocations") if isinstance(portfolio.get("allocations"), Mapping) else {}
    raw_allocations = {
        key: max(0.0, _finite(supplied.get(key), 0.0))
        for key in selected_keys
    }
    if selected_keys and sum(raw_allocations.values()) <= 0:
        raw_allocations = {key: 1.0 for key in selected_keys}
    portfolio["allocations"] = capped_weights(raw_allocations, cap=0.50)
    return portfolio


def build_completion_report(run: dict[str, Any]) -> str:
    completed_research = [
        item for item in run.get("research", [])
        if isinstance(item, Mapping) and item.get("status") == "succeeded"
    ]
    completed_candidates = [
        item for item in run.get("candidates", [])
        if isinstance(item, Mapping) and item.get("status") == "succeeded"
    ]
    portfolio = run.get("portfolio") if isinstance(run.get("portfolio"), Mapping) else {}
    selected = [item for item in portfolio.get("selected", []) if isinstance(item, Mapping)]
    simulations = len(completed_candidates) * 2
    research_label = "research study" if len(completed_research) == 1 else "research studies"
    if portfolio.get("status") == "failed":
        error = str(portfolio.get("error") or "portfolio construction failed").strip()
        return (
            f"I coordinated {len(completed_research)} {research_label} and {simulations} "
            f"chronological simulations, but could not construct the paper portfolio: {error}. "
            "The completed research and backtests remain attached for inspection."
        )
    if not selected:
        return (
            f"I coordinated {len(completed_research)} {research_label} and {simulations} "
            "chronological simulations. No completed candidate was available for portfolio "
            "construction. Open the failed and rejected backtests to inspect the failure modes."
        )
    names = ", ".join(str(item.get("title") or item.get("key")) for item in selected)
    metrics, _ = _normalise_metrics(
        portfolio.get("metrics"),
        {"total_return_pct": 0.0, "max_drawdown_pct": 0.0, "total_trades": 0.0},
    )
    insight = str(run.get("insight") or "").strip()
    insight_sentence = f" {insight}" if insight else ""
    metric_sentence = (
        f"The combined out-of-sample simulation returned {metrics['total_return_pct']:.1f}% "
        f"with {abs(metrics['max_drawdown_pct']):.1f}% maximum drawdown across "
        f"{int(metrics['total_trades'])} trades."
    )
    if bool(portfolio.get("exploratory")):
        return (
            f"I coordinated {len(completed_research)} {research_label} and {simulations} "
            "chronological simulations. None of the completed candidates passed every "
            f"out-of-sample evidence gate, so I assembled an exploratory paper-only portfolio "
            f"from the highest-ranked backtests: {names}.{insight_sentence} {metric_sentence} "
            "It is not validation-passed and is available only for paper observation; the exact "
            "LiteScript, evidence, rejection reasons, and weights are attached to the graph."
        )
    return (
        f"I coordinated {len(completed_research)} {research_label} and {simulations} "
        f"chronological simulations. {len(selected)} candidates survived the out-of-sample "
        f"gates: {names}.{insight_sentence} I combined them with capped, risk-adjusted allocations. "
        f"{metric_sentence} The exact LiteScript, evidence, "
        "rejections, and weights are attached to the graph. Deploy it on paper to open the "
        "live terminal; real execution remains separately armed."
    )


def request_pipeline_insight(
    run: dict[str, Any],
    *,
    model: str,
    reasoning_effort: str,
) -> str:
    """Summarise executed evidence without allowing the model to alter run facts."""

    from openai import OpenAI
    from backtester_v5 import load_openai_api_key

    research = [
        {
            "title": item.get("title"),
            "answer": str(item.get("answer", ""))[:1800],
            "studies": item.get("studies", []),
        }
        for item in run.get("research", [])
        if isinstance(item, Mapping) and item.get("status") == "succeeded"
    ]
    candidates = []
    for item in run.get("candidates", []):
        if not isinstance(item, Mapping) or item.get("status") != "succeeded":
            continue
        normalised, _, _ = _normalise_candidate_artifact(item)
        candidates.append({
            "title": normalised.get("title"),
            "asset": normalised.get("asset"),
            "interval": normalised.get("interval"),
            "development": normalised["development"]["metrics"],
            "out_of_sample": normalised["out_of_sample"]["metrics"],
        })
    if not research:
        return ""
    instruction = """Read executed historical research and backtest measurements. Return one or
two concise sentences explaining the strongest recurring pattern and how the selected strategy
roles differ. Use only facts present in the supplied evidence. Do not restate counts, returns,
drawdowns, allocations, or strategy names because the application adds those deterministically.
Do not predict future results, recommend deployment, or claim that a strategy is profitable,
safe, optimal, or suitable. If the studies conflict, say so plainly."""
    schema = {
        "name": "agent_pipeline_insight",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"insight": {"type": "string"}},
            "required": ["insight"],
        },
    }
    try:
        client = OpenAI(api_key=load_openai_api_key(), timeout=60.0, max_retries=1)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(_finite_json({
                    "research": research,
                    "candidates": candidates,
                    "selected_keys": [
                        item.get("key")
                        for item in (run.get("portfolio") or {}).get("selected", [])
                        if isinstance(item, Mapping)
                    ],
                }), ensure_ascii=False, allow_nan=False)},
            ],
            response_format={"type": "json_schema", "json_schema": schema},
            reasoning_effort=reasoning_effort,
        )
        payload = json.loads(response.choices[0].message.content)
        return str(payload.get("insight") or "").strip()
    except Exception:
        return ""


def _bounded_timeout(value: Any, default: float) -> float:
    return max(0.001, _finite(value, default))


def _run_with_timeout(
    runner: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    timeout_seconds: float,
    stage: str,
    key: str,
    allow_daemon_thread: bool = True,
) -> Any:
    """Run a task with a hard caller-side deadline.

    Cloud Run executes Streamlit on the main Linux thread, where ``SIGALRM`` can
    interrupt the runner without moving Streamlit state into an unsafe worker
    thread. A daemon-thread fallback covers Streamlit script threads and local
    Windows runs; when available, it carries the current Streamlit context only
    until the deadline. The fallback cannot forcibly stop the abandoned
    callable, so timed-out runners must not perform irreversible work.
    """

    seconds = _bounded_timeout(timeout_seconds, 1.0)
    can_interrupt_in_place = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and hasattr(signal, "ITIMER_REAL")
    )
    previous_timer = (0.0, 0.0)
    if can_interrupt_in_place:
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        if previous_timer[0] > 0:
            can_interrupt_in_place = False

    message = f"{stage} task {key} exceeded its {seconds:g}s timeout"
    if can_interrupt_in_place:
        previous_handler = signal.getsignal(signal.SIGALRM)
        started = time.monotonic()

        def raise_timeout(_signum, _frame):
            raise _PipelineDeadlineInterrupt()

        signal.signal(signal.SIGALRM, raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            return runner(*args)
        except _PipelineDeadlineInterrupt:
            raise PipelineTaskTimeout(message) from None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_timer[0] > 0:
                elapsed = max(0.0, time.monotonic() - started)
                signal.setitimer(
                    signal.ITIMER_REAL,
                    max(0.001, previous_timer[0] - elapsed),
                    previous_timer[1],
                )

    if not allow_daemon_thread:
        return runner(*args)

    outcome: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def invoke() -> None:
        try:
            outcome.put(("result", runner(*args)))
        except BaseException as exc:
            outcome.put(("error", exc))

    worker = threading.Thread(
        target=invoke,
        name=f"pocketquant-{stage}-{key}",
        daemon=True,
    )
    streamlit_context_attribute = ""
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            SCRIPT_RUN_CONTEXT_ATTR_NAME,
        )

        script_context = get_script_run_ctx(suppress_warning=True)
        if script_context is not None:
            add_script_run_ctx(worker, script_context)
            streamlit_context_attribute = SCRIPT_RUN_CONTEXT_ATTR_NAME
    except Exception:
        pass
    worker.start()
    try:
        outcome_type, value = outcome.get(timeout=seconds)
    except queue.Empty as exc:
        if streamlit_context_attribute and hasattr(worker, streamlit_context_attribute):
            delattr(worker, streamlit_context_attribute)
        raise PipelineTaskTimeout(message) from exc
    if outcome_type == "error":
        raise value
    return value


def _resume_state_for_plan(
    plan: Mapping[str, Any],
    resume_from: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(resume_from, Mapping):
        return {}
    previous_plan = resume_from.get("plan")
    if isinstance(previous_plan, Mapping) and _finite_json(previous_plan) != _finite_json(plan):
        return {}
    return copy.deepcopy(dict(resume_from))


def _successful_by_key(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list):
        return {}
    return {
        str(item.get("key")): copy.deepcopy(dict(item))
        for item in value
        if isinstance(item, Mapping)
        and item.get("status") == "succeeded"
        and str(item.get("key") or "")
    }


def execute_pipeline(
    plan: dict[str, Any],
    *,
    research_runner: Callable[[dict[str, Any]], dict[str, Any]],
    candidate_runner: Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]],
    portfolio_builder: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    resume_from: Mapping[str, Any] | None = None,
    task_timeout_seconds: float | None = None,
    research_timeout_seconds: float = DEFAULT_RESEARCH_TIMEOUT_SECONDS,
    candidate_timeout_seconds: float = DEFAULT_CANDIDATE_TIMEOUT_SECONDS,
    portfolio_timeout_seconds: float = DEFAULT_PORTFOLIO_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute or resume the DAG, isolating failures behind finite deadlines."""

    if not isinstance(plan, Mapping):
        raise TypeError("Pipeline plan must be a mapping.")
    resume = _resume_state_for_plan(plan, resume_from)
    previous_events = resume.get("events") if isinstance(resume.get("events"), list) else []
    events: list[dict[str, Any]] = [
        copy.deepcopy(dict(item)) for item in previous_events if isinstance(item, Mapping)
    ]
    if task_timeout_seconds is not None:
        research_timeout_seconds = task_timeout_seconds
        candidate_timeout_seconds = task_timeout_seconds
        portfolio_timeout_seconds = task_timeout_seconds
    allow_daemon_thread = True

    def emit(stage: str, key: str, status: str, message: str) -> None:
        event = {"stage": stage, "key": key, "status": status, "message": message}
        events.append(event)
        if on_event is not None:
            on_event(event)

    run: dict[str, Any] = {
        "status": "running", "plan": plan, "events": events,
        "research": [], "candidates": [], "portfolio": {},
    }

    def checkpoint() -> None:
        if on_checkpoint is not None:
            on_checkpoint(copy.deepcopy(run))

    previous_research = _successful_by_key(resume.get("research"))
    previous_candidates = _successful_by_key(resume.get("candidates"))
    previous_research_status = {
        str(item.get("key")): str(item.get("status", ""))
        for item in resume.get("research", [])
        if isinstance(item, Mapping)
    } if isinstance(resume.get("research"), list) else {}
    previous_candidate_status = {
        str(item.get("key")): str(item.get("status", ""))
        for item in resume.get("candidates", [])
        if isinstance(item, Mapping)
    } if isinstance(resume.get("candidates"), list) else {}
    if resume:
        emit("pipeline", "resume", "resumed", "Resuming the saved pipeline from completed artifacts")

    for spec in plan.get("research", []):
        previous = previous_research.get(str(spec["key"]))
        if previous is not None:
            artifact = {**spec, **previous, "status": "succeeded"}
            run["research"].append(artifact)
            emit("research", spec["key"], "resumed", f"Reused completed {spec['title']}")
            checkpoint()
            continue
        if str(spec["key"]) in previous_research_status:
            emit("research", spec["key"], "resumed", f"Retrying incomplete {spec['title']}")
        emit("research", spec["key"], "running", f"Running {spec['title']}")
        try:
            result = _run_with_timeout(
                research_runner,
                (spec,),
                timeout_seconds=research_timeout_seconds,
                stage="research",
                key=str(spec["key"]),
                allow_daemon_thread=allow_daemon_thread,
            )
            if not isinstance(result, Mapping):
                raise TypeError("Research runner must return a mapping.")
            artifact = {**spec, **dict(result), "status": "succeeded"}
        except Exception as exc:
            artifact = {
                **spec,
                "status": "failed",
                "error": str(exc),
                "timed_out": isinstance(exc, PipelineTaskTimeout),
            }
            emit("research", spec["key"], "failed", f"{spec['title']} failed: {exc}")
        else:
            emit("research", spec["key"], "succeeded", f"Completed {spec['title']}")
        run["research"].append(artifact)
        checkpoint()

    successful_research = [item for item in run["research"] if item["status"] == "succeeded"]
    by_research_key = {item["key"]: item for item in successful_research}
    for spec in plan.get("candidates", []):
        previous = previous_candidates.get(str(spec["key"]))
        if previous is not None:
            artifact = {**spec, **previous, "status": "succeeded"}
            run["candidates"].append(artifact)
            emit("candidate", spec["key"], "resumed", f"Reused completed {spec['title']}")
            checkpoint()
            continue
        if str(spec["key"]) in previous_candidate_status:
            emit("candidate", spec["key"], "resumed", f"Retrying incomplete {spec['title']}")
        evidence = [by_research_key[key] for key in spec.get("research_keys", []) if key in by_research_key]
        emit("candidate", spec["key"], "running", f"Compiling and validating {spec['title']}")
        try:
            result = _run_with_timeout(
                candidate_runner,
                (spec, evidence),
                timeout_seconds=candidate_timeout_seconds,
                stage="candidate",
                key=str(spec["key"]),
                allow_daemon_thread=allow_daemon_thread,
            )
            if not isinstance(result, Mapping):
                raise TypeError("Candidate runner must return a mapping.")
            artifact = {**spec, **dict(result), "status": "succeeded"}
        except Exception as exc:
            artifact = {
                **spec,
                "status": "failed",
                "error": str(exc),
                "timed_out": isinstance(exc, PipelineTaskTimeout),
            }
            emit("candidate", spec["key"], "failed", f"{spec['title']} failed: {exc}")
        else:
            emit("candidate", spec["key"], "succeeded", f"Validated {spec['title']} in two windows")
        run["candidates"].append(artifact)
        checkpoint()

    successful_candidates = [item for item in run["candidates"] if item["status"] == "succeeded"]
    portfolio_spec = plan.get("portfolio") if isinstance(plan.get("portfolio"), Mapping) else {}
    selected, ranked = select_candidates(
        successful_candidates,
        maximum=portfolio_spec.get("maximum_strategies", MAX_SELECTED_STRATEGIES),
    )
    ranked_by_key = {str(item.get("key")): item for item in ranked}
    run["candidates"] = [
        ranked_by_key.get(str(item.get("key")), item)
        if item.get("status") == "succeeded" else item
        for item in run["candidates"]
    ]
    maximum = max(
        1,
        int(_finite(
            portfolio_spec.get("maximum_strategies"),
            MAX_SELECTED_STRATEGIES,
        )),
    )
    exploratory = False
    if not selected and ranked:
        selected = ranked[:maximum]
        exploratory = True

    previous_portfolio = resume.get("portfolio") if isinstance(resume.get("portfolio"), Mapping) else {}
    if previous_portfolio.get("status") in {"ready", "deployed"}:
        selected_keys = [
            str(value) for value in previous_portfolio.get("selected_keys", []) if str(value)
        ]
        if not selected_keys:
            selected_keys = [
                str(item.get("key"))
                for item in previous_portfolio.get("selected", [])
                if isinstance(item, Mapping) and str(item.get("key") or "")
            ]
        current_by_key = {str(item.get("key")): item for item in ranked}
        resumed_selected = [current_by_key[key] for key in selected_keys if key in current_by_key]
        if not resumed_selected and not selected_keys:
            resumed_selected = selected
        if resumed_selected:
            portfolio = _normalise_portfolio_result(previous_portfolio, resumed_selected)
            exploratory = bool(previous_portfolio.get("exploratory"))
            run["portfolio"] = {
                **portfolio,
                "status": str(previous_portfolio.get("status")),
                "mode": "paper",
                "selected": resumed_selected,
                "ranked": ranked,
                "exploratory": exploratory,
                "paper_only": bool(previous_portfolio.get("paper_only", exploratory)),
                "validation_passed": bool(
                    previous_portfolio.get("validation_passed", not exploratory)
                ),
            }
            run["status"] = "complete"
            if resume.get("insight"):
                run["insight"] = str(resume.get("insight"))
            run["report"] = (
                str(resume.get("report"))
                if str(resume.get("report") or "").strip()
                else build_completion_report(run)
            )
            emit("portfolio", "paper_portfolio", "resumed", "Reused completed paper portfolio")
            checkpoint()
            return run

    if selected:
        emit(
            "portfolio",
            "paper_portfolio",
            "running",
            (
                "Building an exploratory paper-only portfolio from the highest-ranked completed backtests"
                if exploratory else
                "Optimising allocations and combining out-of-sample curves"
            ),
        )
        try:
            portfolio = _normalise_portfolio_result(
                _run_with_timeout(
                    portfolio_builder,
                    (selected, ranked),
                    timeout_seconds=portfolio_timeout_seconds,
                    stage="portfolio",
                    key="paper_portfolio",
                    allow_daemon_thread=allow_daemon_thread,
                ),
                selected,
            )
        except Exception as exc:
            run["portfolio"] = {
                "status": "failed", "error": str(exc), "selected": selected,
                "ranked": ranked, "exploratory": exploratory,
                "paper_only": exploratory,
                "timed_out": isinstance(exc, PipelineTaskTimeout),
            }
            emit("portfolio", "paper_portfolio", "failed", f"Portfolio construction failed: {exc}")
        else:
            run["portfolio"] = {
                **portfolio,
                "status": "ready",
                "mode": "paper",
                "selected": selected,
                "ranked": ranked,
                "exploratory": exploratory,
                "paper_only": exploratory,
                "validation_passed": not exploratory,
            }
            emit(
                "portfolio",
                "paper_portfolio",
                "succeeded",
                (
                    "Exploratory paper-only portfolio is ready to deploy"
                    if exploratory else "Paper portfolio is ready to deploy"
                ),
            )
    else:
        run["portfolio"] = {"status": "not_ready", "selected": [], "ranked": ranked}
        emit("portfolio", "paper_portfolio", "failed", "No candidate backtest completed successfully")
    run["status"] = "complete" if run["portfolio"].get("status") == "ready" else "partial"
    run["report"] = build_completion_report(run)
    checkpoint()
    return run


__all__ = [
    "CANDIDATE_COUNT", "DEFAULT_CANDIDATE_TIMEOUT_SECONDS",
    "DEFAULT_PORTFOLIO_TIMEOUT_SECONDS", "DEFAULT_RESEARCH_TIMEOUT_SECONDS",
    "MAX_SELECTED_STRATEGIES", "PipelineTaskTimeout", "RESEARCH_COUNT",
    "build_completion_report", "capped_weights", "evaluate_candidate",
    "execute_pipeline", "plan_portfolio_pipeline", "request_pipeline_insight",
    "select_candidates",
]
