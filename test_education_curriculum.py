import unittest
from pathlib import Path

from education_curriculum import (
    EDUCATION_CHAPTERS,
    PORTFOLIO_STATE_DETAILS,
    PORTFOLIO_STATE_REFERENCE,
    REFERENCE_ENTRIES,
)
from portfolio_engine import STATE_FUNCTIONS
from price_action_features import FEATURE_REGISTRY


class EducationCurriculumTests(unittest.TestCase):
    def test_portfolio_lessons_and_state_lookup_are_available(self):
        chapter_ids = {chapter["id"] for chapter in EDUCATION_CHAPTERS}
        self.assertTrue(
            {
                "portfolio_three_modes",
                "portfolio_books_groups",
                "portfolio_state_functions",
                "portfolio_calibration",
            }.issubset(chapter_ids)
        )
        references = {
            entry["name"]: entry for entry in REFERENCE_ENTRIES
        }
        for function_name in (
            "calibration_exposure",
            "position_weight",
            "order_group_filled_count",
            "order_group_complete",
            "constant",
            "multiply",
            "linear_transform",
            "clip",
        ):
            matching_entries = [
                entry
                for entry in REFERENCE_ENTRIES
                if entry["name"] == function_name
                and entry["kind"] == "Portfolio state"
            ]
            self.assertEqual(len(matching_entries), 1)

    def test_every_portfolio_state_function_has_detailed_lookup_help(self):
        self.assertEqual(set(PORTFOLIO_STATE_REFERENCE), STATE_FUNCTIONS)
        self.assertEqual(set(PORTFOLIO_STATE_DETAILS), STATE_FUNCTIONS)
        portfolio_entries = {
            entry["name"]: entry
            for entry in REFERENCE_ENTRIES
            if entry["kind"] == "Portfolio state"
        }
        self.assertEqual(set(portfolio_entries), STATE_FUNCTIONS)
        for function_name, entry in portfolio_entries.items():
            with self.subTest(function=function_name):
                self.assertIn("**Inputs:**", entry["usage"])
                self.assertIn("**Example:**", entry["usage"])
                self.assertIn("**Output:**", entry["usage"])
                self.assertNotIn("named arguments", entry["signature"])

    def test_fast_start_paths_exist(self):
        by_id = {chapter["id"]: chapter for chapter in EDUCATION_CHAPTERS}
        self.assertEqual(by_id["ai_one_minute"]["path"], "nl_1m")
        self.assertEqual(by_id["dsl_twenty_minutes"]["path"], "dsl_20m")

    def test_every_lesson_has_navigation_metadata_and_exercise(self):
        for chapter in EDUCATION_CHAPTERS:
            self.assertIn(chapter["role"], {"ai", "code", "human"})
            self.assertTrue(chapter["section"])
            self.assertTrue(chapter["title"])
            self.assertGreater(chapter["minutes"], 0)
            self.assertEqual(len(chapter["choices"]), 3)
            self.assertIn(chapter["answer"], range(3))

    def test_every_registered_feature_is_named_in_reference_lessons(self):
        reference_text = "\n".join(
            chapter["lesson"]
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Feature reference"
        )
        for function_name in FEATURE_REGISTRY:
            self.assertIn(function_name, reference_text)

    def test_every_portfolio_state_function_is_in_feature_reference_lessons(self):
        reference_chapters = [
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Feature reference"
        ]
        by_id = {chapter["id"]: chapter for chapter in reference_chapters}
        self.assertTrue(
            {
                "feature_portfolio_totals",
                "feature_portfolio_books",
                "feature_portfolio_order_groups",
            }.issubset(by_id)
        )
        portfolio_reference_text = "\n".join(
            by_id[chapter_id]["lesson"]
            for chapter_id in (
                "feature_portfolio_totals",
                "feature_portfolio_books",
                "feature_portfolio_order_groups",
            )
        )
        for function_name in STATE_FUNCTIONS:
            with self.subTest(function=function_name):
                self.assertIn(f"#### `{function_name}`", portfolio_reference_text)
                self.assertIn(
                    PORTFOLIO_STATE_REFERENCE[function_name][0],
                    portfolio_reference_text,
                )

    def test_all_three_icons_exist(self):
        assets = Path(__file__).resolve().parent / "assets"
        for filename in ("ai-icon.png", "user-icon.png", "code-icon.png"):
            self.assertTrue((assets / filename).exists(), filename)

    def test_adaptive_strategies_are_a_complete_grouped_sequence(self):
        adaptive = [
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Adaptive strategies"
        ]
        self.assertEqual(
            [chapter["id"] for chapter in adaptive],
            [
                "adaptive_strategies",
                "adaptive_event_pulse",
                "adaptive_event_count",
                "adaptive_episode_memory",
                "adaptive_calibration",
                "adaptive_update_order",
                "adaptive_higher_low_quota",
            ],
        )
        course_ids = [chapter["id"] for chapter in EDUCATION_CHAPTERS]
        adaptive_indexes = [course_ids.index(chapter["id"]) for chapter in adaptive]
        self.assertEqual(
            adaptive_indexes,
            list(range(adaptive_indexes[0], adaptive_indexes[0] + len(adaptive))),
        )

        combined_lesson = "\n".join(
            f"{chapter['title']}\n{chapter['lesson']}" for chapter in adaptive
        )
        for required_text in (
            "event_pulse",
            "event_count",
            "maximum_duration",
            "rolling_mean",
            "observation_statistic",
            "no count ceiling",
            "external **calibration period**",
            "first 30 percent of rows",
            "selected from 1 to 100 percent",
            "not model training",
            "Do not let a trend teach itself",
            "XAUUSD",
            "GC=F",
            "long gold bull market",
        ):
            self.assertIn(required_text, combined_lesson)
        self.assertNotIn("BTC-USD", combined_lesson)
        self.assertNotIn("```json", combined_lesson)

        start_end_lesson = next(
            chapter["lesson"]
            for chapter in adaptive
            if chapter["id"] == "adaptive_event_pulse"
        )
        normalized_start_end = " ".join(start_end_lesson.split())
        for required_text in (
            "counter does not discover an uptrend by itself",
            "ordinary feature columns",
            "structure_state",
            "uptrend_start",
            "uptrend_end",
            "nobody types the start or end manually",
        ):
            self.assertIn(required_text, normalized_start_end)

    def test_adaptive_sequence_ends_with_higher_low_quota_use_case(self):
        adaptive = [
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Adaptive strategies"
        ]
        final_chapter = adaptive[-1]
        self.assertEqual(final_chapter["id"], "adaptive_higher_low_quota")
        self.assertEqual(final_chapter["title"], "Gold example: higher lows per uptrend")
        self.assertEqual(
            final_chapter["chapter_links"],
            [("Read next: Avoid overfitting", "human_validation")],
        )
        final_text = f"{final_chapter['title']}\n{final_chapter['lesson']}"
        for required_text in (
            "higher lows per uptrend",
            "latest five completed uptrends",
            "Their mean is exactly 5",
            "rounded quota = 6",
            "uptrend therefore uses 6",
            "Quick reminder: read the avoiding-overfitting section",
            "simply holding gold",
        ):
            self.assertIn(required_text, final_text)

        validation = next(
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["id"] == "human_validation"
        )
        self.assertEqual(
            validation["title"],
            "When a good backtest may be noise",
        )

    def test_overfitting_is_a_dedicated_bite_sized_sequence(self):
        overfitting = [
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Avoiding overfitting"
        ]
        self.assertEqual(
            [chapter["id"] for chapter in overfitting],
            [
                "human_validation",
                "overfitting_selection",
                "overfitting_holdout",
                "overfitting_leakage",
                "overfitting_interpretation",
            ],
        )

        course_ids = [chapter["id"] for chapter in EDUCATION_CHAPTERS]
        indexes = [course_ids.index(chapter["id"]) for chapter in overfitting]
        self.assertEqual(indexes, list(range(indexes[0], indexes[0] + len(indexes))))
        self.assertTrue(all(chapter["minutes"] <= 5 for chapter in overfitting))
        self.assertTrue(all(len(chapter["lesson"].split()) <= 180 for chapter in overfitting))
        self.assertLessEqual(
            sum(len(chapter["lesson"].split()) for chapter in overfitting),
            650,
        )

        testing_honestly_ids = [
            chapter["id"]
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Testing honestly"
        ]
        self.assertEqual(testing_honestly_ids, ["human_costs", "human_risk"])

    def test_overfitting_sequence_teaches_the_full_research_workflow(self):
        overfitting = [
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["section"] == "Avoiding overfitting"
        ]
        combined = "\n".join(
            f"{chapter['title']}\n{chapter['lesson']}" for chapter in overfitting
        )
        normalized = " ".join(combined.split())
        for required_text in (
            "test 100 strategies",
            "overfitting",
            "noise",
            "selection bias",
            "Multiple testing",
            "adaptive conditions to gather past observations",
            "first 30 percent of the data",
            "does not train the language model",
            "walk-forward test window",
            "chronological share from 1 to 100 percent",
            "Freeze the DSL",
            "later period you did not use to design it",
            "development data",
            "Leakage",
            "centered windows or backward filling",
            "what exact timestamp made this value knowable?",
            "Record the rule, data window, costs",
            "forecast, recommendation, or guarantee",
        ):
            self.assertIn(required_text, normalized)

        intro = next(
            chapter for chapter in overfitting if chapter["id"] == "human_validation"
        )
        self.assertTrue(
            intro["lesson"].startswith(
                "PocketQuant makes it easy to test many ideas quickly."
            )
        )

    def test_adaptive_calibration_is_external_causal_warmup(self):
        chapter = next(
            chapter
            for chapter in EDUCATION_CHAPTERS
            if chapter["id"] == "adaptive_calibration"
        )
        normalized = " ".join(chapter["lesson"].split())
        for required_text in (
            "event_count",
            "observation_statistic",
            "fetches the full requested history and compiles the strategy once",
            "first 30 percent of rows are calibration rows",
            "simulated entries are blocked",
            "selected chronological test window",
            "selected from 1 to 100 percent",
            "A row can use only information available on that row or earlier rows",
            "does not train the LLM",
            "modify the strategy DSL",
            "Thirty percent is a default",
        ):
            self.assertIn(required_text, normalized)

        self.assertNotIn("70 percent", normalized)
        self.assertNotIn("dual", normalized.casefold())

    def test_event_functions_have_detailed_lookup_entries(self):
        references = {entry["name"]: entry for entry in REFERENCE_ENTRIES}
        for function_name in ("event_pulse", "event_count"):
            self.assertIn(function_name, references)
            self.assertIn("**Inputs:**", references[function_name]["usage"])
            self.assertIn("**Example:**", references[function_name]["usage"])
            self.assertIn("**Output:**", references[function_name]["usage"])
            self.assertIn("GC=F", references[function_name]["usage"])

        self.assertIn(
            "must already exist",
            references["event_pulse"]["usage"],
        )
        self.assertIn(
            "does not decide what an uptrend is",
            references["event_count"]["description"],
        )
        self.assertIn(
            "GC=F",
            references["observation_statistic"]["usage"],
        )


if __name__ == "__main__":
    unittest.main()
