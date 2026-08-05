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


def test_paid_workspaces_expose_both_new_areas_without_expanding_free_access():
    paid = billing_service.workspace_options_for_access_tier(
        billing_service.ACCESS_SUBSCRIBER
    )
    assert "LiteScript" in paid
    assert "LiteScript Academy" in paid
    assert billing_service.workspace_options_for_access_tier(
        billing_service.ACCESS_FREE
    ) == ["Natural Language"]
