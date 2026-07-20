import unittest
from pathlib import Path

from education_curriculum import EDUCATION_CHAPTERS
from price_action_features import FEATURE_REGISTRY


class EducationCurriculumTests(unittest.TestCase):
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

    def test_all_three_icons_exist(self):
        assets = Path(__file__).resolve().parent / "assets"
        for filename in ("ai-icon.png", "user-icon.png", "code-icon.png"):
            self.assertTrue((assets / filename).exists(), filename)


if __name__ == "__main__":
    unittest.main()
