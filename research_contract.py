"""Validation and reference extraction for the standalone Research DSL."""

from __future__ import annotations

import re
from typing import Any

import backtester_v5 as bt

from price_action_features import parse_features
from research_features import validate_research_features
from research_outcomes import parse_outcome, validate_outcomes


_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_COLUMN_RE = re.compile(r"\(([^()]+)\)")

_STANDARD_INDICATOR_REFERENCES = {
    "rsi": re.compile(r"_rsi-\d+(?:_|$)", re.IGNORECASE),
    "sma": re.compile(r"_sma-\d+(?:_|$)", re.IGNORECASE),
    "ema": re.compile(r"_ema-\d+(?:_|$)", re.IGNORECASE),
    "bollinger": re.compile(
        r"_bollinger(?:upper|mid|lower|width)-\d+(?:_|$)",
        re.IGNORECASE,
    ),
    "macd": re.compile(r"_macd(?:line|signal|hist)(?:_|$)", re.IGNORECASE),
}


def _canonical_indicator_column(column: str) -> str:
    """Normalize model-friendly indicator aliases at the Research boundary."""
    interval_pattern = "|".join(re.escape(value) for value in bt.intervals)
    match = re.match(
        rf"^(?P<interval>{interval_pattern})_(?P<asset>[^_]+)_(?P<field>.+)$",
        str(column).strip(),
        re.IGNORECASE,
    )
    if not match:
        return str(column).strip()
    interval = match.group("interval").lower()
    asset = match.group("asset")
    field = match.group("field").strip().lower()

    band = re.fullmatch(
        r"(?:bollinger|boll|bb)[_-]?"
        r"(?P<side>upper|lower|mid|middle|width)"
        r"[-_]?(?P<lookback>\d+)"
        r"(?:[-_](?P<sigma>\d+(?:\.\d+)?))?",
        field,
    )
    if band:
        sigma = band.group("sigma")
        if sigma is None or float(sigma) == float(bt.bollinger_sigma):
            side = "mid" if band.group("side") == "middle" else band.group("side")
            return (
                f"{interval}_{asset}_bollinger{side}-"
                f"{int(band.group('lookback'))}"
            )

    moving = re.fullmatch(
        r"(?P<name>sma|ema|rsi)[-_]?(?P<lookback>\d+)",
        field,
    )
    if moving:
        return (
            f"{interval}_{asset}_{moving.group('name')}-"
            f"{int(moving.group('lookback'))}"
        )

    macd = re.fullmatch(
        r"macd[-_]?(?P<part>line|signal|hist|histogram)",
        field,
    )
    if macd:
        part = "hist" if macd.group("part") == "histogram" else macd.group("part")
        return f"{interval}_{asset}_macd{part}"
    return str(column).strip()


def _rewrite_indicator_columns(expression: str) -> str:
    return _COLUMN_RE.sub(
        lambda match: f"({_canonical_indicator_column(match.group(1))})",
        str(expression),
    )


def _normalize_research_indicator_references(research: dict) -> None:
    for comparison in research.get("comparisons", []):
        if not isinstance(comparison, dict):
            continue
        for field in ("field_a", "field_b"):
            if isinstance(comparison.get(field), str):
                comparison[field] = _rewrite_indicator_columns(
                    comparison[field]
                )
    features = research.get("features", {})
    if isinstance(features, dict):
        for name, expression in list(features.items()):
            if isinstance(expression, str):
                features[name] = _rewrite_indicator_columns(expression)
    for study in research.get("studies", []):
        if not isinstance(study, dict):
            continue
        outcomes = study.get("outcomes", {})
        if isinstance(outcomes, dict):
            for name, expression in list(outcomes.items()):
                if isinstance(expression, str):
                    outcomes[name] = _rewrite_indicator_columns(expression)
        baseline = study.get("baseline", {})
        if isinstance(baseline, dict):
            baseline["match_on"] = [
                _rewrite_indicator_columns(value)
                if isinstance(value, str)
                else value
                for value in baseline.get("match_on", [])
            ]


def _validate_builtin_indicator_references(research: dict) -> None:
    generated = set(research.get("features", {})) | set(research.get("events", {}))
    for column in referenced_columns(research):
        if column in generated:
            continue
        lowered = str(column).lower()
        if re.search(r"_(?:bollinger|boll|bb)", lowered) and not re.search(
            r"_bollinger(?:upper|mid|lower|width)-\d+$",
            lowered,
        ):
            raise ValueError(
                f"Unsupported Bollinger column `{column}`. Research uses "
                "`interval_asset_bollingerupper-lookback`, "
                "`interval_asset_bollingermid-lookback`, and "
                "`interval_asset_bollingerlower-lookback`; the standard deviation "
                f"multiplier is fixed at {bt.bollinger_sigma:g} and is not part of "
                "the column name."
            )


def _normalize_research_classes(research: dict) -> None:
    """Normalize model-friendly class labels and mistaken comparison IDs.

    The established Boolean compiler keeps its original numeric-class grammar.
    Research DSL accepts model-authored labels at its boundary and translates them
    before the shared compiler is called.
    """
    comparisons = research.get("comparisons", [])
    numeric_classes = {
        cls
        for comparison in comparisons
        for cls in bt._parse_classes(comparison.get("class"))
        if str(cls).isdigit()
    }
    next_class = 1
    aliases: dict[str, str] = {}

    def normalize_class(value: str) -> str:
        nonlocal next_class
        value = str(value).strip()
        if value.isdigit():
            return value
        if value in aliases:
            return aliases[value]
        while str(next_class) in numeric_classes:
            next_class += 1
        aliases[value] = str(next_class)
        numeric_classes.add(str(next_class))
        next_class += 1
        return aliases[value]

    id_to_classes: dict[str, list[str]] = {}
    for comparison in comparisons:
        original = bt._parse_classes(comparison.get("class"))
        normalized = [normalize_class(value) for value in original]
        comparison["class"] = ",".join(normalized)
        try:
            id_to_classes[str(int(comparison.get("id")))] = normalized
        except (TypeError, ValueError):
            pass

    defined = {
        cls
        for comparison in comparisons
        for cls in bt._parse_classes(comparison.get("class"))
    }

    def normalize_clause(value):
        if isinstance(value, list):
            return [normalize_clause(item) for item in value]
        if not isinstance(value, str):
            return value
        match = re.match(r"^\((?P<classes>[^()]+)\)(?P<suffix>.*)$", value.strip())
        if not match:
            return value
        normalized_tokens = []
        for token in [part.strip() for part in match.group("classes").split(",")]:
            if token in aliases:
                normalized_tokens.append(aliases[token])
            elif token in defined:
                normalized_tokens.append(token)
            elif token in id_to_classes and len(id_to_classes[token]) == 1:
                normalized_tokens.append(id_to_classes[token][0])
            elif len(defined) == 1:
                normalized_tokens.append(next(iter(defined)))
            else:
                normalized_tokens.append(token)
        return f"({','.join(normalized_tokens)}){match.group('suffix')}"

    for event in research.get("events", {}).values():
        if isinstance(event, dict):
            event["signal_if"] = normalize_clause(event.get("signal_if"))


def _validate_indicator_feature_semantics(features: Any) -> dict[str, str]:
    """Reject feature names that falsely claim to be an ordinary indicator."""
    specs = parse_features(features)
    functions = {spec.output: spec.function for spec in specs}
    for spec in specs:
        lowered_output = spec.output.lower()
        referenced = [
            value["column"]
            for value in spec.arguments.values()
            if isinstance(value, dict) and value.get("column")
        ]
        for indicator, reference_pattern in _STANDARD_INDICATOR_REFERENCES.items():
            output_claims_indicator = re.search(
                rf"(?:^|[_-]){indicator}(?:\d|[_-]|$)",
                lowered_output,
            )
            if not output_claims_indicator:
                continue
            if any(reference_pattern.search(column) for column in referenced):
                continue
            example = (
                "`(1d_GC=F_rsi-14)`"
                if indicator == "rsi"
                else f"`(interval_asset_{indicator}-lookback)`"
            )
            raise ValueError(
                f"Research feature `{spec.output}` is named like {indicator.upper()} "
                f"but does not use a real {indicator.upper()} indicator column. "
                f"Do not reconstruct or rename ordinary indicators; reference {example} "
                "directly in comparisons or as the input to a genuinely derived feature."
            )
    return functions


def _validate_outcome_source_semantics(
    outcome_name: str,
    spec,
    feature_functions: dict[str, str],
) -> None:
    if spec.function != "forward_volatility":
        return
    source = spec.arguments.get("source")
    source_column = source.get("column") if isinstance(source, dict) else None
    if source_column and feature_functions.get(source_column) in {"return", "log_return"}:
        raise ValueError(
            f"Outcome `{outcome_name}` passes return feature `{source_column}` to "
            "`forward_volatility`. This outcome expects a price series and calculates "
            "returns internally; use the relevant OHLCV close column as `source`."
        )


def _validate_comparisons(comparisons: Any) -> tuple[set[int], set[str]]:
    if not isinstance(comparisons, list) or not comparisons:
        raise ValueError("Research DSL validation failed: `comparisons` must be a non-empty list.")
    comparison_ids: set[int] = set()
    classes: set[str] = set()
    for position, comparison in enumerate(comparisons, start=1):
        if not isinstance(comparison, dict):
            raise ValueError(f"Research comparison {position} must be an object.")
        try:
            comparison_id = int(comparison.get("id"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Research comparison {position} has an invalid id.") from exc
        if comparison_id in comparison_ids:
            raise ValueError(f"Duplicate research comparison id `{comparison_id}`.")
        comparison_ids.add(comparison_id)
        comparison_classes = bt._parse_classes(comparison.get("class"))
        if not comparison_classes:
            raise ValueError(f"Research comparison `{comparison_id}` has no class.")
        classes.update(comparison_classes)
        if str(comparison.get("operator", "")).strip() not in bt.CMP_OPS:
            raise ValueError(f"Research comparison `{comparison_id}` has an unsupported operator.")
        if "field_a" not in comparison or "field_b" not in comparison:
            raise ValueError(f"Research comparison `{comparison_id}` needs field_a and field_b.")
    _validate_class_satisfiability(comparisons)
    return comparison_ids, classes


def _normalized_operand(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def _validate_class_satisfiability(comparisons: list[dict]) -> None:
    """Reject simple contradictions before they silently become zero-event studies."""
    by_class: dict[str, list[dict]] = {}
    for comparison in comparisons:
        for class_name in bt._parse_classes(comparison.get("class")):
            by_class.setdefault(class_name, []).append(comparison)

    inverse_operator = {">": "<", "<": ">", ">=": "<=", "<=": ">="}
    impossible_pairs = {
        frozenset({">", "<"}),
        frozenset({">", "<="}),
        frozenset({"<", ">="}),
        frozenset({"==", ">"}),
        frozenset({"==", "<"}),
        frozenset({"==", "=!"}),
    }
    for class_name, members in by_class.items():
        relations: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for comparison in members:
            left = _normalized_operand(comparison.get("field_a"))
            right = _normalized_operand(comparison.get("field_b"))
            operator = str(comparison.get("operator", "")).strip()
            if left > right:
                left, right = right, left
                operator = inverse_operator.get(operator, operator)
            relations.setdefault((left, right), []).append(
                (operator, int(comparison["id"]))
            )
        for (left, right), operators in relations.items():
            for index, (first_operator, first_id) in enumerate(operators):
                for second_operator, second_id in operators[index + 1:]:
                    if frozenset({first_operator, second_operator}) not in impossible_pairs:
                        continue
                    raise ValueError(
                        f"Research class `{class_name}` is impossible: comparisons "
                        f"`{first_id}` and `{second_id}` require `{left}` to be "
                        f"`{first_operator}` and `{second_operator}` `{right}` at the "
                        "same time. Put opposite cross directions in separate classes "
                        "and separate events (or OR the separate classes)."
                    )


def _validate_signal(signal: Any, classes: set[str], event_name: str) -> None:
    groups = bt._normalize_action_groups(signal)
    if not groups:
        raise ValueError(f"Research event `{event_name}` requires at least one signal_if clause.")
    for group in groups:
        for clause in group:
            try:
                referenced, *_ = bt._parse_clause(clause)
            except ValueError as exc:
                raise ValueError(f"Invalid signal in event `{event_name}`: {exc}") from exc
            missing = sorted(set(referenced) - classes)
            if missing:
                raise ValueError(
                    f"Research event `{event_name}` references undefined classes: {', '.join(missing)}."
                )


def validate_research_contract(payload: Any) -> dict:
    if not isinstance(payload, dict):
        payload = bt.parse_strategy_payload(payload)
    if not isinstance(payload, dict):
        raise ValueError("Research DSL must be one JSON object.")
    research = bt.normalize_strategy_asset_aliases(payload)
    _normalize_research_indicator_references(research)
    research_id = str(research.get("research_id", "")).strip()
    if not research_id:
        raise ValueError("Research DSL requires `research_id`.")
    research["title"] = str(research.get("title") or research_id).strip()
    research["question"] = str(research.get("question") or research["title"]).strip()
    validate_research_features(research.get("features", {}))
    feature_functions = _validate_indicator_feature_semantics(
        research.get("features", {})
    )
    _validate_builtin_indicator_references(research)
    _normalize_research_classes(research)
    _, classes = _validate_comparisons(research.get("comparisons"))

    features = research.get("features", {})
    events = research.get("events")
    if not isinstance(events, dict) or not events:
        raise ValueError("Research DSL requires a non-empty `events` object.")
    for name, event in events.items():
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid research event name `{name}`.")
        if name in features:
            raise ValueError(f"Event `{name}` collides with a feature output.")
        if not isinstance(event, dict):
            raise ValueError(f"Research event `{name}` must be an object.")
        _validate_signal(event.get("signal_if"), classes, name)
        cooldown = int(event.get("cooldown_bars", 0))
        if cooldown < 0:
            raise ValueError(f"Event `{name}` cooldown_bars cannot be negative.")
        event["cooldown_bars"] = cooldown

    studies = research.get("studies")
    if not isinstance(studies, list) or not studies:
        raise ValueError("Research DSL requires at least one study.")
    study_ids: set[str] = set()
    for position, study in enumerate(studies, start=1):
        if not isinstance(study, dict):
            raise ValueError(f"Study {position} must be an object.")
        study_id = str(study.get("id", "")).strip()
        if not _NAME_RE.fullmatch(study_id):
            raise ValueError(f"Study {position} has an invalid id.")
        if study_id in study_ids:
            raise ValueError(f"Duplicate study id `{study_id}`.")
        study_ids.add(study_id)
        anchor = str(study.get("anchor", "")).strip()
        if anchor not in events:
            raise ValueError(f"Study `{study_id}` references unknown anchor event `{anchor}`.")
        validate_outcomes(study.get("outcomes"))
        episode_end_events: set[str] = set()
        waiting_end_events: set[str] = set()
        has_paired_episode_outcome = False
        for outcome_name, expression in study["outcomes"].items():
            spec = parse_outcome(str(outcome_name), expression)
            _validate_outcome_source_semantics(
                str(outcome_name),
                spec,
                feature_functions,
            )
            if spec.function in {
                "event_occurs_within",
                "event_count_forward",
                "time_to_event",
                "return_to_event",
            }:
                event_argument = spec.arguments.get("event")
                event_column = (
                    event_argument.get("column")
                    if isinstance(event_argument, dict)
                    else None
                )
                if event_column not in events:
                    raise ValueError(
                        f"Outcome `{outcome_name}` references unknown event `{event_column}`."
                    )
            if spec.function == "event_count_to_event":
                has_paired_episode_outcome = True
                for argument_name in ("event", "end_event"):
                    event_argument = spec.arguments.get(argument_name)
                    event_column = (
                        event_argument.get("column")
                        if isinstance(event_argument, dict)
                        else None
                    )
                    if event_column not in events:
                        raise ValueError(
                            f"Outcome `{outcome_name}` references unknown "
                            f"{argument_name} `{event_column}`."
                        )
                    if argument_name == "end_event":
                        episode_end_events.add(str(event_column))
            if spec.function == "return_to_event":
                has_paired_episode_outcome = True
                episode_end_events.add(
                    str(spec.arguments["event"]["column"])
                )
            if spec.function == "time_to_event":
                waiting_end_events.add(
                    str(spec.arguments["event"]["column"])
                )
        if len(episode_end_events) > 1:
            raise ValueError(
                f"Study `{study_id}` mixes episode end events: "
                + ", ".join(sorted(episode_end_events))
                + ". Duration, return, and event counts must share one end event."
            )
        if episode_end_events and waiting_end_events and (
            episode_end_events != waiting_end_events
        ):
            raise ValueError(
                f"Study `{study_id}` measures duration and episode outcomes against "
                "different end events. Use the same end event for every episode measure."
            )
        overlap = str(study.get("overlap_policy", "drop_later")).strip().lower()
        if overlap not in {"keep", "drop_later"}:
            raise ValueError("overlap_policy must be `keep` or `drop_later`.")
        study["overlap_policy"] = overlap
        study["overlap_bars"] = max(0, int(study.get("overlap_bars", 0)))
        baseline = study.get("baseline", {"type": "unconditional", "samples_per_event": 3})
        if baseline in (None, False):
            baseline = {"type": "none"}
        if not isinstance(baseline, dict):
            raise ValueError(f"Study `{study_id}` baseline must be an object.")
        baseline_type = str(baseline.get("type", "unconditional")).strip().lower()
        if baseline_type not in {"none", "unconditional", "matched"}:
            raise ValueError("baseline.type must be none, unconditional, or matched.")
        baseline["type"] = baseline_type
        if has_paired_episode_outcome and baseline_type != "none":
            raise ValueError(
                f"Study `{study_id}` measures paired start-to-end episodes, so its "
                "baseline.type must be `none`. Random dates do not share the episode "
                "start boundary and are not a valid episode baseline."
            )
        baseline["samples_per_event"] = max(1, int(baseline.get("samples_per_event", 3)))
        baseline["seed"] = int(baseline.get("seed", 731))
        match_on = baseline.get("match_on", [])
        if not isinstance(match_on, list):
            raise ValueError("baseline.match_on must be a list.")
        baseline["match_on"] = [str(value) for value in match_on]
        study["baseline"] = baseline

    contrasts = research.get("contrasts", [])
    if contrasts in (None, False):
        contrasts = []
    if not isinstance(contrasts, list):
        raise ValueError("Research DSL `contrasts` must be a list.")
    contrast_ids: set[str] = set()
    studies_by_id = {
        str(study["id"]): study
        for study in studies
    }
    for position, contrast in enumerate(contrasts, start=1):
        if not isinstance(contrast, dict):
            raise ValueError(f"Research contrast {position} must be an object.")
        contrast_id = str(contrast.get("id", "")).strip()
        if not _NAME_RE.fullmatch(contrast_id):
            raise ValueError(f"Research contrast {position} has an invalid id.")
        if contrast_id in contrast_ids:
            raise ValueError(f"Duplicate research contrast id `{contrast_id}`.")
        contrast_ids.add(contrast_id)
        left = str(contrast.get("left_study", "")).strip()
        right = str(contrast.get("right_study", "")).strip()
        if left not in studies_by_id or right not in studies_by_id:
            raise ValueError(
                f"Contrast `{contrast_id}` references unknown studies. "
                "Both left_study and right_study must name an existing study."
            )
        if left == right:
            raise ValueError(
                f"Contrast `{contrast_id}` must compare two different studies."
            )
        left_outcomes = studies_by_id[left].get("outcomes", {})
        right_outcomes = studies_by_id[right].get("outcomes", {})
        shared = sorted(set(left_outcomes) & set(right_outcomes))
        if not shared:
            raise ValueError(
                f"Contrast `{contrast_id}` has no identically named outcomes in "
                f"`{left}` and `{right}`. Use the same outcome keys for both cohorts."
            )
        incompatible = []
        for name in shared:
            left_spec = parse_outcome(name, left_outcomes[name])
            right_spec = parse_outcome(name, right_outcomes[name])
            left_parameters = {
                key: value
                for key, value in left_spec.arguments.items()
                if not isinstance(value, dict)
            }
            right_parameters = {
                key: value
                for key, value in right_spec.arguments.items()
                if not isinstance(value, dict)
            }
            if (
                left_spec.function != right_spec.function
                or left_parameters != right_parameters
            ):
                incompatible.append(name)
        if incompatible:
            raise ValueError(
                f"Contrast `{contrast_id}` uses different outcome functions or "
                "parameters for: "
                + ", ".join(incompatible)
                + ". Comparable cohorts must use the same function, horizon, "
                "threshold, and method per outcome key."
            )
        contrast["id"] = contrast_id
        contrast["left_study"] = left
        contrast["right_study"] = right
    if contrasts:
        research["contrasts"] = contrasts
    else:
        research.pop("contrasts", None)
    return research


def research_expression_strings(research: dict) -> list[str]:
    expressions: list[str] = []
    for comparison in research.get("comparisons", []):
        for key in ("field_a", "field_b"):
            value = comparison.get(key)
            if isinstance(value, str):
                expressions.append(value)
    expressions.extend(
        value for value in research.get("features", {}).values() if isinstance(value, str)
    )
    for study in research.get("studies", []):
        expressions.extend(
            value for value in study.get("outcomes", {}).values() if isinstance(value, str)
        )
        expressions.extend(study.get("baseline", {}).get("match_on", []))
    return expressions


def referenced_columns(research: dict) -> list[str]:
    columns: list[str] = []
    for expression in research_expression_strings(research):
        columns.extend(value.strip() for value in _COLUMN_RE.findall(expression))
    return sorted(set(columns))


def interval_asset_combinations(research: dict) -> list[str]:
    combinations: set[str] = set()
    generated_columns = set(research.get("features", {})) | set(research.get("events", {}))
    interval_pattern = "|".join(re.escape(interval) for interval in bt.intervals)
    pattern = re.compile(rf"^(?P<interval>{interval_pattern})_(?P<asset>.+?)_[^_]+")
    for column in referenced_columns(research):
        if column in generated_columns:
            continue
        match = pattern.match(column)
        if match:
            combinations.add(f"{match.group('interval')}_{match.group('asset')}")
    if not combinations:
        raise ValueError("Research DSL does not reference any interval/asset market columns.")
    return sorted(combinations)
