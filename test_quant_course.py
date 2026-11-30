import quant_course


def test_course_starts_with_natural_language_hello_trader():
    first = quant_course.EDUCATION_CHAPTERS[0]
    assert first["id"] == "hello_trader"
    assert first["title"] == "Hello, Trader"
    assert "Describe" in first["lesson"]


def test_course_covers_requested_quant_foundations():
    chapter_ids = {chapter["id"] for chapter in quant_course.EDUCATION_CHAPTERS}
    assert {
        "shape",
        "volatility",
        "joint_distributions",
        "zscore",
        "stochastic_processes",
        "overfitting",
        "multiple_testing",
        "research_protocol",
    } <= chapter_ids
    assert len(quant_course.EDUCATION_CHAPTERS) >= 25
    assert sum(chapter["minutes"] for chapter in quant_course.EDUCATION_CHAPTERS) >= 300


def test_course_chapters_have_complete_render_contract():
    required = {"id", "track", "section", "title", "minutes", "role", "lesson", "takeaway"}
    ids = []
    for chapter in quant_course.EDUCATION_CHAPTERS:
        assert required <= chapter.keys()
        assert chapter["lesson"].strip()
        assert chapter["takeaway"].strip()
        ids.append(chapter["id"])
    assert len(ids) == len(set(ids))


def test_every_chapter_teaches_and_tests_understanding():
    for chapter in quant_course.EDUCATION_CHAPTERS:
        assert len(chapter["lesson"].split()) >= 45
        assert len(chapter["objectives"]) >= 3
        assert len(chapter["exercises"]) >= 2
        for exercise in chapter["exercises"]:
            assert exercise["prompt"].strip()
            assert exercise["solution"].strip()


def test_stochastics_track_contains_formal_results_and_proofs():
    by_id = {chapter["id"]: chapter for chapter in quant_course.EDUCATION_CHAPTERS}
    clt = by_id["central_limit_theorem"]
    assert "characteristic functions" in clt["lesson"]
    assert "Levy" in clt["lesson"]
    assert any(exercise["level"] == "Proof detail" for exercise in clt["exercises"])
    assert "Chebyshev" in by_id["law_large_numbers"]["lesson"]
    assert "filtration" in by_id["stochastic_processes"]["lesson"].lower()


def test_market_foundations_build_intuition_before_microstructure_terms():
    chapters = quant_course.EDUCATION_CHAPTERS
    ids = [chapter["id"] for chapter in chapters]
    assert ids.index("order_book_ladder") < ids.index("market_basics")
    assert ids.index("market_basics") < ids.index("stops_and_sweeps")
    assert ids.index("stops_and_sweeps") < ids.index("candles_erase_paths")
    by_id = {chapter["id"]: chapter for chapter in chapters}
    assert "price ladder" in by_id["order_book_ladder"]["lesson"].lower()
    assert "dormant until its trigger" in by_id["stops_and_sweeps"]["lesson"]
    assert "fair value is not directly observable" in by_id["market_basics"]["lesson"]
    assert len(by_id["stops_and_sweeps"]["exercises"]) >= 3


def test_clt_has_a_short_memorization_layer_and_optional_proof():
    clt = next(
        chapter
        for chapter in quant_course.EDUCATION_CHAPTERS
        if chapter["id"] == "central_limit_theorem"
    )
    assert 100 <= len(clt["core_lesson"].split()) <= 220
    assert "\\xrightarrow{d}" in clt["core_lesson"]
    assert "characteristic functions" not in clt["core_lesson"]
    assert "characteristic functions" in clt["lesson"]
