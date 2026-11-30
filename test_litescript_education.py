import billing_service
from litescript_education import (
    LITESCRIPT_CHAPTERS,
    LITESCRIPT_REFERENCE_ENTRIES,
    validate_litescript_education,
)
from price_action_features import FEATURE_REGISTRY
from quant_script import (
    _INDICATORS,
    _RUNTIME_NAMES,
    _STATE_FUNCTIONS,
    compile_quant_script,
)


def test_every_litescript_lesson_example_compiles_through_existing_validator():
    for chapter in LITESCRIPT_CHAPTERS:
        example = str(chapter.get("example", "")).strip()
        if example:
            compiled = compile_quant_script(example, validate=True)
            assert compiled["entry_if"], chapter["id"]


def test_litescript_reference_covers_every_extensible_engine_surface():
    validate_litescript_education()
    by_kind = {}
    for entry in LITESCRIPT_REFERENCE_ENTRIES:
        by_kind.setdefault(entry["kind"], set()).add(entry["name"])

    assert set(FEATURE_REGISTRY) <= by_kind["Advanced feature"]
    assert set(_STATE_FUNCTIONS) <= by_kind["Portfolio state"]
    assert set(_INDICATORS.values()) <= by_kind["Indicator"]
    assert {f"rt.{name.removeprefix('rt_')}" for name in _RUNTIME_NAMES} <= by_kind[
        "Runtime field"
    ]


def test_litescript_course_is_bite_sized_grouped_and_navigable():
    assert len(LITESCRIPT_CHAPTERS) >= 30
    assert len({chapter["id"] for chapter in LITESCRIPT_CHAPTERS}) == len(
        LITESCRIPT_CHAPTERS
    )
    assert all(1 <= int(chapter["minutes"]) <= 7 for chapter in LITESCRIPT_CHAPTERS)
    assert all(chapter["section"] for chapter in LITESCRIPT_CHAPTERS)
    assert all(chapter["lesson"] and chapter["takeaway"] for chapter in LITESCRIPT_CHAPTERS)


def test_beginner_path_uses_the_chart_observation_model_and_builds_an_sma_script():
    by_id = {chapter["id"]: chapter for chapter in LITESCRIPT_CHAPTERS}
    assert "Even with no coding experience" in by_id["home"]["lesson"]
    assert "Choose the market and candles" in by_id["home"]["lesson"]
    for chapter_id in (
        "sma_market",
        "sma_tools",
        "sma_condition",
        "sma_actions",
        "sma_complete",
        "sma_blank_build",
    ):
        assert chapter_id in by_id
    assert "cross_above(fast, slow)" in by_id["sma_condition"]["example"]
    assert "entry = trend_started" in by_id["sma_actions"]["example"]
    assert "only requirements as comments" in by_id["sma_blank_build"]["lesson"]
    assert "# 1. Choose BTCUSD" in by_id["sma_blank_build"]["starter"]


def test_course_teaches_only_litescript_not_the_internal_compiled_format():
    assert "compatibility" not in {chapter["id"] for chapter in LITESCRIPT_CHAPTERS}
    assert "legacy" not in {entry["name"] for entry in LITESCRIPT_REFERENCE_ENTRIES}


def test_every_advanced_feature_lookup_explains_its_inputs():
    feature_entries = [
        entry for entry in LITESCRIPT_REFERENCE_ENTRIES
        if entry["kind"] == "Advanced feature"
    ]
    assert feature_entries
    assert all(
        "**Input guide**" in entry["usage"] or "**Inputs:**" in entry["usage"]
        for entry in feature_entries
    )
    support = next(entry for entry in feature_entries if entry["name"] == "support_zone")
    assert support["signature"].startswith("result = support_zone(")
    assert "cluster_points/" not in support["signature"]


def test_every_advanced_feature_is_browsable_by_category_with_an_example():
    feature_entries = [
        entry for entry in LITESCRIPT_REFERENCE_ENTRIES
        if entry["kind"] == "Advanced feature"
    ]
    assert len(feature_entries) == len(FEATURE_REGISTRY)
    assert all(entry["category"] != "Other features" for entry in feature_entries)
    assert all(str(entry.get("example", "")).strip() for entry in feature_entries)


def test_indicator_lookup_explains_calculation_inputs_and_output():
    by_name = {
        entry["name"]: entry for entry in LITESCRIPT_REFERENCE_ENTRIES
        if entry["kind"] == "Indicator"
    }
    for name in ("sma", "ema", "rsi", "bollingerupper", "macdline"):
        assert "**Input" in by_name[name]["usage"]
        assert "**Output:**" in by_name[name]["usage"]


def test_paid_workspaces_expose_both_new_areas_without_expanding_free_access():
    paid = billing_service.workspace_options_for_access_tier(
        billing_service.ACCESS_SUBSCRIBER
    )
    assert "LiteScript" in paid
    assert "LiteScript Academy" in paid
    assert billing_service.workspace_options_for_access_tier(
        billing_service.ACCESS_FREE
    ) == ["LiteScript", "Education", "LiteScript Academy"]
