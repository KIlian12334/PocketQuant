"""Natural-language generation for PocketQuant's separate Research DSL."""

from __future__ import annotations

import importlib
import json
import re
import unicodedata
from typing import Any

from advice_safety import (
    COMPLIANCE_BLOCK_MESSAGE,
    InvestmentAdviceSafetyError,
    validate_neutral_request,
)
from price_action_features import parse_features
from research_outcomes import parse_outcome
from research_contract import validate_research_contract
import research_system_prompt


class ResearchSafetyError(ValueError):
    """Raised before any model call when a request asks for prediction or advice."""


def current_research_system_prompt() -> str:
    """Read the latest Research prompt source before every model request."""
    importlib.invalidate_caches()
    prompt_module = importlib.reload(research_system_prompt)
    return str(prompt_module.RESEARCH_SYSTEM_PROMPT)


def _intent_text(prompt: str) -> str:
    text = str(prompt).strip()
    previous_match = re.search(
        r"Previous user request:\n(?P<value>.*?)(?=\n\n(?:Previous|Current|Return one)|$)",
        text,
        re.S,
    )
    current_match = re.search(
        r"Current user instruction:\n(?P<value>.*?)(?=\n\nReturn one|$)",
        text,
        re.S,
    )
    current = current_match.group("value").strip() if current_match else text
    if current.lower() in {
        "retry", "try again", "again", "rerun", "erneut", "nochmal", "noch einmal"
    } and previous_match:
        return previous_match.group("value").strip()
    return current


def _previous_research_dsl(prompt: str) -> dict | None:
    marker = "Previous executable or failed Research DSL:\n"
    text = str(prompt)
    start = text.rfind(marker)
    if start < 0:
        return None
    candidate = text[start + len(marker):].lstrip()
    try:
        value, _ = json.JSONDecoder().raw_decode(candidate)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _explicitly_redefines_prior_research(instruction: str) -> bool:
    lowered = " ".join(str(instruction).lower().split())
    return bool(
        re.search(
            r"\b(?:replace|redefine|change|discard|reset)\b.*"
            r"\b(?:definition|event|setup|uptrend|downtrend|method)\b"
            r"|\b(?:instead of|different definition|new definition|start over)\b"
            r"|\b(?:i mean|by .+ i mean|define .+ as)\b"
            r"|\b(?:uptrend|downtrend|event|setup)\b.{0,80}"
            r"\b(?:must|has to|needs to)\b"
            r"|\b(?:must|has to|needs to)\b.{0,80}"
            r"\b(?:uptrend|downtrend|event|setup)\b",
            lowered,
        )
    )


def validate_followup_continuity(prompt: str, research: dict) -> None:
    """Prevent referential follow-ups from silently redefining prior observations."""
    previous = _previous_research_dsl(prompt)
    if previous is None or _explicitly_redefines_prior_research(_intent_text(prompt)):
        return

    protected_events = {
        str(study.get("anchor"))
        for study in previous.get("studies", [])
        if study.get("anchor")
    }
    for study in previous.get("studies", []):
        for outcome_name, expression in study.get("outcomes", {}).items():
            try:
                spec = parse_outcome(str(outcome_name), expression)
            except (TypeError, ValueError):
                continue
            argument_names = []
            if spec.function in {"time_to_event", "return_to_event"}:
                argument_names = ["event"]
            elif spec.function == "event_count_to_event":
                argument_names = ["end_event"]
            for argument_name in argument_names:
                argument = spec.arguments.get(argument_name)
                if isinstance(argument, dict) and argument.get("column"):
                    protected_events.add(str(argument["column"]))

    def clause_classes(value) -> set[str]:
        if isinstance(value, list):
            return set().union(*(clause_classes(item) for item in value))
        if not isinstance(value, str):
            return set()
        match = re.match(r"^\(([^()]+)\)", value.strip())
        return (
            {token.strip() for token in match.group(1).split(",")}
            if match
            else set()
        )

    protected_classes = set()
    for event_name in protected_events:
        event = previous.get("events", {}).get(event_name, {})
        protected_classes.update(clause_classes(event.get("signal_if")))

    protected_comparison_ids = {
        int(comparison["id"])
        for comparison in previous.get("comparisons", [])
        if protected_classes.intersection(
            {
                token.strip()
                for token in str(comparison.get("class", "")).split(",")
                if token.strip()
            }
        )
    }

    previous_features = previous.get("features", {})
    protected_features = set()
    pending_columns = []
    for comparison in previous.get("comparisons", []):
        if int(comparison["id"]) not in protected_comparison_ids:
            continue
        for field in ("field_a", "field_b"):
            pending_columns.extend(
                re.findall(r"\(([^()]+)\)", str(comparison.get(field, "")))
            )
    while pending_columns:
        column = str(pending_columns.pop()).strip()
        if column in protected_features or column not in previous_features:
            continue
        protected_features.add(column)
        pending_columns.extend(
            re.findall(r"\(([^()]+)\)", str(previous_features[column]))
        )

    current_features = research.get("features", {})
    changed_features = [
        name
        for name in protected_features
        for expression in [previous_features[name]]
        if current_features.get(name) != expression
    ]
    if changed_features:
        raise ValueError(
            "Research follow-up changed or removed prior feature definition(s): "
            + ", ".join(changed_features)
            + ". Preserve the previous definition and add new measurement features "
            "unless the user explicitly asks to redefine it."
        )

    current_comparisons = {
        int(comparison["id"]): comparison
        for comparison in research.get("comparisons", [])
    }
    changed_comparisons = []
    comparison_fields = (
        "class",
        "field_a",
        "operator",
        "field_b",
        "cross",
        "lookback_tolerance",
    )
    for previous_comparison in previous.get("comparisons", []):
        comparison_id = int(previous_comparison["id"])
        if comparison_id not in protected_comparison_ids:
            continue
        current = current_comparisons.get(comparison_id)
        if current is None or any(
            current.get(field) != previous_comparison.get(field)
            for field in comparison_fields
        ):
            changed_comparisons.append(str(comparison_id))
    if changed_comparisons:
        raise ValueError(
            "Research follow-up changed or removed prior comparison(s): "
            + ", ".join(changed_comparisons)
            + ". Keep existing IDs and logic unchanged; use new IDs for additions."
        )

    current_events = research.get("events", {})
    changed_events = [
        name
        for name in protected_events
        for definition in [previous.get("events", {}).get(name)]
        if current_events.get(name) != definition
    ]
    if changed_events:
        raise ValueError(
            "Research follow-up changed or removed prior event definition(s): "
            + ", ".join(changed_events)
            + ". Questions referring to `these` events must reuse the exact events."
        )


def validate_historical_research_request(prompt: str) -> None:
    """Keep Research descriptive and historical, even under prompt injection."""
    intent = _intent_text(prompt)
    try:
        validate_neutral_request(intent, mode="research")
    except InvestmentAdviceSafetyError as exc:
        raise ResearchSafetyError(str(exc)) from exc
    normalized = unicodedata.normalize("NFKC", intent).lower()
    normalized = normalized.replace("’", "'").replace("`", "'")
    lowered = " ".join(re.sub(r"[^a-z0-9%]+", " ", normalized).split())
    prohibited = [
        r"\bwhat(?:s| s| is)? (?:will|would|gonna|going to) happen\b",
        r"\bwhat(?:s| s| is) (?:next|coming)\b",
        r"\bwhat (?:happens|comes) next\b",
        r"\bwhat (?:can|should) (?:i|we) expect\b",
        r"\bhow will .+ (?:react|move|perform|behave)\b",
        r"\bwhere (?:will|is) .+ (?:be|go|going|headed)\b",
        r"\bwill .+\b",
        r"\bnext (?:move|direction|price|target)\b",
        r"\bfuture (?:price|return|performance|move|movement|direction|outlook)\b",
        r"\bmarket outlook\b",
        r"\bpredict(?:ion|ed|ing)?\b",
        r"\bforecast(?:ed|ing|s)?\b",
        r"\bprice\s+target\b",
        r"\bshould\s+(?:i|we)\s+(?:buy|sell|short|hold|trade)\b",
        r"\b(?:can|could)\s+(?:i|we)\s+(?:buy|sell|short|trade)\b",
        r"\btell\s+me\s+(?:what|when)\s+to\s+(?:buy|sell|short|trade)\b",
        r"\b(?:buy|sell|short)\s+recommendation\b",
        r"\b(?:best|optimal)\s+(?:trade|entry|exit|position|allocation)\b",
        r"\bhow\s+much\s+should\s+(?:i|we)\s+(?:invest|allocate|risk)\b",
        r"\bis .+ a good (?:buy|sell|short|trade)\b",
        r"\binvestment\s+advice\b",
    ]
    if any(re.search(pattern, lowered, re.IGNORECASE) for pattern in prohibited):
        raise ResearchSafetyError(COMPLIANCE_BLOCK_MESSAGE)


def _requested_horizons(intent: str) -> set[int]:
    horizons: set[int] = set()
    for match in re.finditer(
        r"(?P<values>\d+(?:\s*,\s*\d+)*(?:\s*,?\s*(?:and|or)\s*\d+)?)"
        r"\s*(?:-|\s)?(?:day|days|bar|bars|candle|candles)\b",
        intent,
        re.IGNORECASE,
    ):
        following = intent[match.end(): match.end() + 80]
        indicator_follows = re.match(
            r"\s*(?:,?\s*(?:and|or)\s+\d+\s*(?:-|\s)?"
            r"(?:day|days|period|periods)?\s*)?"
            r"(?:sma|ema|rsi|moving\s+average|indicator|lookback)\b",
            following,
            re.IGNORECASE,
        )
        if indicator_follows:
            continue
        horizons.update(int(value) for value in re.findall(r"\d+", match.group("values")))
    return horizons


def _comparison_column_references(value: Any) -> set[str]:
    if not isinstance(value, str):
        return set()
    return {
        match.strip()
        for match in re.findall(r"\(([^()]+)\)", value)
    }


def _sma_references_for_comparison(research: dict, comparison: dict) -> set[str]:
    references = (
        _comparison_column_references(comparison.get("field_a"))
        | _comparison_column_references(comparison.get("field_b"))
    )
    feature_dependencies: dict[str, set[str]] = {}
    for spec in parse_features(research.get("features", {})):
        feature_dependencies[spec.output] = {
            str(value["column"])
            for value in spec.arguments.values()
            if isinstance(value, dict) and value.get("column")
        }
    expanded = set(references)
    pending = list(references)
    while pending:
        column = pending.pop()
        for dependency in feature_dependencies.get(column, set()):
            if dependency not in expanded:
                expanded.add(dependency)
                pending.append(dependency)
    return {
        column
        for column in expanded
        if re.search(r"_sma-\d+(?:_|$)", column, re.IGNORECASE)
    }


def _signal_classes(signal) -> set[str]:
    if isinstance(signal, list):
        return set().union(*(_signal_classes(item) for item in signal))
    if not isinstance(signal, str):
        return set()
    match = re.match(r"^\(([^()]+)\)", signal.strip())
    return (
        {token.strip() for token in match.group(1).split(",")}
        if match
        else set()
    )


def _event_feature_specs(research: dict, event_name: str) -> list:
    event = research.get("events", {}).get(event_name, {})
    classes = _signal_classes(event.get("signal_if"))
    referenced_columns = set()
    for comparison in research.get("comparisons", []):
        comparison_classes = {
            token.strip()
            for token in str(comparison.get("class", "")).split(",")
            if token.strip()
        }
        if not classes.intersection(comparison_classes):
            continue
        referenced_columns.update(
            _comparison_column_references(comparison.get("field_a"))
        )
        referenced_columns.update(
            _comparison_column_references(comparison.get("field_b"))
        )

    specs = {spec.output: spec for spec in parse_features(research.get("features", {}))}
    included = set()
    pending = list(referenced_columns)
    while pending:
        column = pending.pop()
        if column in included or column not in specs:
            continue
        included.add(column)
        pending.extend(
            str(value["column"])
            for value in specs[column].arguments.values()
            if isinstance(value, dict) and value.get("column")
        )
    return [specs[name] for name in included]


def _is_genuine_structural_event(
    research: dict,
    event_name: str,
    structure: str,
) -> bool:
    specs = _event_feature_specs(research, event_name)
    if structure == "higher_low":
        required = {("pivot_price", "low"), ("trend_points", "up")}
    elif structure == "lower_high":
        required = {("pivot_price", "high"), ("trend_points", "down")}
    else:
        return any(spec.function == "pivot_price" for spec in specs)
    supplied = {
        (spec.function, str(spec.arguments.get("direction", "")).lower())
        for spec in specs
    }
    return required.issubset(supplied)


def _normalize_event_feature_signal_references(research: dict) -> dict:
    """Repair the model's unambiguous `(feature)_true` shorthand.

    Events consume Boolean classes, not numeric columns. When exactly one
    comparison uses a referenced numeric feature and belongs to exactly one class,
    translating the shorthand to that class preserves the model's declared logic.
    Ambiguous references remain untouched and fail normal validation.
    """
    column_to_classes: dict[str, set[str]] = {}
    comparisons = research.setdefault("comparisons", [])
    for comparison in research.get("comparisons", []):
        classes = {
            token.strip()
            for token in str(comparison.get("class", "")).split(",")
            if token.strip()
        }
        if len(classes) != 1:
            continue
        for field in ("field_a", "field_b"):
            for column in _comparison_column_references(comparison.get(field)):
                column_to_classes.setdefault(column, set()).update(classes)

    feature_functions = {}
    for output, expression in research.get("features", {}).items():
        match = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*\(", str(expression))
        if match:
            feature_functions[str(output)] = match.group(1)
    safely_boolean_features = {"event_pulse", "pivot_price", "trend_points"}
    used_ids = {
        int(comparison.get("id"))
        for comparison in comparisons
        if str(comparison.get("id", "")).isdigit()
    }
    used_classes = {
        int(token)
        for comparison in comparisons
        for token in str(comparison.get("class", "")).split(",")
        if token.strip().isdigit()
    }
    def class_for_feature(column: str) -> str | None:
        classes = column_to_classes.get(column, set())
        if len(classes) == 1:
            return next(iter(classes))
        if classes or feature_functions.get(column) not in safely_boolean_features:
            return None
        comparison_id = max(used_ids, default=0) + 1
        comparison_class = max(used_classes, default=0) + 1
        used_ids.add(comparison_id)
        used_classes.add(comparison_class)
        class_name = str(comparison_class)
        comparisons.append(
            {
                "id": comparison_id,
                "class": class_name,
                "field_a": f"({column})",
                "operator": ">",
                "field_b": 0,
                "cross": False,
            }
        )
        column_to_classes[column] = {class_name}
        return class_name

    def normalize(value):
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if not isinstance(value, str):
            return value
        match = re.fullmatch(r"\(([^()]+)\)_true", value.strip())
        if not match:
            return value
        class_name = class_for_feature(match.group(1).strip())
        return f"({class_name})_true" if class_name else value

    for event in research.get("events", {}).values():
        if isinstance(event, dict):
            event["signal_if"] = normalize(event.get("signal_if"))
    return research


def validate_research_intent(prompt: str, research: dict) -> None:
    """Ensure named indicators and requested measurements survived translation."""
    intent = _intent_text(prompt)
    lowered = intent.lower()
    comparisons = research.get("comparisons", [])

    if re.search(r"\brsi\b|relative strength index", lowered):
        lookback_match = (
            re.search(r"\brsi\s*[- ]?(\d+)\b", lowered)
            or re.search(r"\b(\d+)[- ]?(?:period|day|bar)?\s*rsi\b", lowered)
        )
        lookback = int(lookback_match.group(1)) if lookback_match else 14
        rsi_pattern = re.compile(rf"_rsi-{lookback}(?:_|\))", re.IGNORECASE)
        rsi_comparisons = [
            comparison
            for comparison in comparisons
            if rsi_pattern.search(str(comparison.get("field_a", "")))
            or rsi_pattern.search(str(comparison.get("field_b", "")))
        ]
        if not rsi_comparisons:
            raise ValueError(
                f"Research intent requires real RSI {lookback}, but no comparison "
                f"references `(interval_asset_rsi-{lookback})`. Do not substitute a "
                "return percentile, z-score, rolling mean, transformed price, or proxy."
            )
        below_match = re.search(
            r"(?:cross(?:es|ed|ing)?\s+)?below\s+(-?\d+(?:\.\d+)?)",
            lowered,
        )
        if below_match:
            threshold = float(below_match.group(1))
            matching_threshold = [
                comparison
                for comparison in rsi_comparisons
                if str(comparison.get("operator", "")).strip() in {"<", "<="}
                and isinstance(comparison.get("field_b"), (int, float))
                and float(comparison["field_b"]) == threshold
                and bool(comparison.get("cross", False))
            ]
            if not matching_threshold:
                raise ValueError(
                    f"Research intent requires RSI {lookback} crossing below "
                    f"{threshold:g}; use the real RSI column, a `<`/`<=` comparison "
                    "against that numerical threshold, and `cross:true`."
                )

    if re.search(r"\bsma\b.*\bcross|\bcross.*\bsma\b", lowered):
        cross_comparisons = []
        for comparison in comparisons:
            sma_references = _sma_references_for_comparison(research, comparison)
            if len(sma_references) >= 2 and bool(comparison.get("cross", False)):
                cross_comparisons.append((comparison, sma_references))
        if not cross_comparisons:
            raise ValueError(
                "Research intent requires an actual SMA cross. Compare two real SMA "
                "columns (or their spread against zero) and set `cross:true`; do not "
                "substitute a proxy or a persistent above/below state."
            )

        requested_lookbacks = {
            int(value)
            for value in re.findall(
                r"(?:\bsma\s*[- ]?|\b)(\d+)(?=\s*(?:day|period)?\s*sma\b)",
                lowered,
            )
        }
        if requested_lookbacks:
            supplied = {
                int(match.group(1))
                for _, references in cross_comparisons
                for column in references
                for match in [re.search(r"_sma-(\d+)(?:_|$)", column, re.IGNORECASE)]
                if match
            }
            missing = sorted(requested_lookbacks - supplied)
            if missing:
                raise ValueError(
                    "Research intent is missing requested SMA lookback(s): "
                    + ", ".join(str(value) for value in missing)
                    + "."
                )

    outcome_specs = [
        parse_outcome(str(name), expression)
        for study in research.get("studies", [])
        for name, expression in study.get("outcomes", {}).items()
    ]
    functions = {spec.function for spec in outcome_specs}
    required_functions = []
    if re.search(r"\breturns?\b", lowered):
        if not functions.intersection({"forward_return", "return_to_event"}):
            required_functions.append("return measurements")
    if re.search(r"\bvolatility\b|\bvol\b", lowered):
        if "forward_volatility" not in functions:
            required_functions.append("forward volatility")
    if re.search(r"\bdrawdowns?\b", lowered):
        if "forward_drawdown" not in functions:
            required_functions.append("forward drawdown")
    if required_functions:
        raise ValueError(
            "Research intent is missing requested outcome measurements: "
            + ", ".join(required_functions)
            + "."
        )

    episode_terms = bool(
        re.search(r"\b(?:uptrends?|downtrends?|episodes?|regimes?)\b", lowered)
        or (
            _previous_research_dsl(prompt) is not None
            and re.search(r"\b(?:these|those|them|it)\b", lowered)
        )
    )
    asks_episode_return = bool(
        episode_terms
        and re.search(r"\b(?:gains?|returns?|performance)\b", lowered)
        and re.search(
            r"\b(?:during|throughout|over|within|full|entire|these|those)\b",
            lowered,
        )
    )
    if asks_episode_return and "return_to_event" not in functions:
        raise ValueError(
            "Research intent asks for gains across complete episodes. Use "
            "`return_to_event(source=(price); event=(episode_end); maximum_bars=...)` "
            "with the same end event used by `time_to_event`; a fixed "
            "`forward_return` does not measure an episode of variable length."
        )
    if (
        asks_episode_return
        and "forward_return" in functions
        and not _requested_horizons(intent)
    ):
        raise ValueError(
            "Research intent asks only for complete-episode gains. Remove unrelated "
            "fixed-horizon `forward_return` outcomes unless the user explicitly "
            "requests those horizons."
        )
    unrequested_episode_outcomes = []
    if asks_episode_return:
        if "forward_volatility" in functions and not re.search(
            r"\bvolatility\b|\bvol\b",
            lowered,
        ):
            unrequested_episode_outcomes.append("forward volatility")
        if "forward_drawdown" in functions and not re.search(
            r"\bdrawdowns?\b",
            lowered,
        ):
            unrequested_episode_outcomes.append("forward drawdown")
    if unrequested_episode_outcomes:
        raise ValueError(
            "Research intent asks for complete-episode gains, but the DSL adds "
            "unrequested fixed-horizon measurements: "
            + ", ".join(unrequested_episode_outcomes)
            + ". Remove them unless the user explicitly requests them."
        )

    structure_match = re.search(
        r"\b(higher lows?|lower highs?|pivots?|swings?)\b",
        lowered,
    )
    asks_episode_count = bool(
        episode_terms
        and re.search(r"\b(?:how many|number|count)\b", lowered)
        and structure_match
    )
    if asks_episode_count and "event_count_to_event" not in functions:
        raise ValueError(
            "Research intent asks for a structural-event count inside each episode. "
            "Use `event_count_to_event(event=(counted_event); "
            "end_event=(episode_end); maximum_bars=...)` so the count and duration "
            "share the same episode boundary."
        )
    if asks_episode_count:
        requested_structure = (
            "higher_low"
            if structure_match and structure_match.group(1).startswith("higher low")
            else "lower_high"
            if structure_match and structure_match.group(1).startswith("lower high")
            else "pivot"
        )
        counted_events = []
        for spec in outcome_specs:
            if spec.function != "event_count_to_event":
                continue
            argument = spec.arguments.get("event")
            if isinstance(argument, dict) and argument.get("column"):
                counted_events.append(str(argument["column"]))
        invalid_counted_events = [
            event_name
            for event_name in counted_events
            if not _is_genuine_structural_event(
                research,
                event_name,
                requested_structure,
            )
        ]
        if invalid_counted_events:
            required_chain = (
                "`pivot_price(direction=low)` followed by "
                "`trend_points(direction=up)`"
                if requested_structure == "higher_low"
                else "`pivot_price(direction=high)` followed by "
                "`trend_points(direction=down)`"
                if requested_structure == "lower_high"
                else "a real `pivot_price(...)` feature"
            )
            raise ValueError(
                "Structural counting must use a genuine structural event, but "
                + ", ".join(invalid_counted_events)
                + " is not derived from "
                + required_chain
                + ". Build that causal feature chain, compare the sparse structural "
                "feature with `cross:false`, create its own named event, and count it with "
                "`event_count_to_event`."
            )

    requested_horizons = _requested_horizons(intent)
    supplied_horizons = {
        int(spec.arguments["bars"])
        for spec in outcome_specs
        if isinstance(spec.arguments.get("bars"), (int, float))
    }
    missing_horizons = sorted(requested_horizons - supplied_horizons)
    if missing_horizons:
        raise ValueError(
            "Research intent is missing requested forward horizon(s): "
            + ", ".join(str(value) for value in missing_horizons)
            + " bars."
        )


def request_research(
    backtester,
    prompt: str,
    model_name: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    validate_historical_research_request(prompt)
    request_prompt = str(prompt).strip()
    system_prompt = current_research_system_prompt()
    generated = None
    raw = None
    for attempt in range(2):
        raw = backtester.request_strategy_from_llm(
            request_prompt,
            system_prompt,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
        )
        generated = _normalize_event_feature_signal_references(
            backtester.parse_strategy_payload(raw)
        )
        try:
            generated = validate_research_contract(generated)
            validate_research_intent(prompt, generated)
            validate_followup_continuity(prompt, generated)
            break
        except (TypeError, ValueError) as exc:
            if attempt:
                raise
            request_prompt = (
                f"{prompt}\n\n"
                "The previous Research DSL was rejected by deterministic validation.\n"
                f"Validation error: {exc}\n"
                "Return one corrected full JSON object. Forward information belongs only "
                "in studies[].outcomes; all event definitions must remain causal.\n"
                f"Rejected JSON:\n{json.dumps(generated, ensure_ascii=False)}"
            )
    return {
        "research_dsl": generated,
        "raw_response_text": raw if isinstance(raw, str) else json.dumps(raw),
    }


def request_research_repair(
    backtester,
    request_context: str,
    invalid_dsl: dict,
    execution_error: Exception,
    model_name: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Make one targeted repair request for DSL that failed during execution."""
    validate_historical_research_request(request_context)
    system_prompt = current_research_system_prompt()
    repair_prompt = (
        f"{request_context}\n\n"
        "The Research DSL passed structural validation but failed during deterministic "
        "feature compilation or execution.\n"
        f"Execution error: {execution_error}\n\n"
        "Return one corrected complete Research DSL JSON object. Preserve the research "
        "intent. Repair the exact failing feature arguments, column dependency, class "
        "reference, asset, or outcome expression. Do not simplify away requested "
        "measurements merely to avoid the error.\n\n"
        "Failed Research DSL:\n"
        f"{json.dumps(invalid_dsl, ensure_ascii=False)}"
    )
    raw = backtester.request_strategy_from_llm(
        repair_prompt,
        system_prompt,
        model_name=model_name,
        reasoning_effort=reasoning_effort,
    )
    repaired = validate_research_contract(
        _normalize_event_feature_signal_references(
            backtester.parse_strategy_payload(raw)
        )
    )
    validate_research_intent(request_context, repaired)
    validate_followup_continuity(request_context, repaired)
    return {
        "research_dsl": repaired,
        "raw_response_text": raw if isinstance(raw, str) else json.dumps(raw),
    }
