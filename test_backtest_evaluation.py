import json
import unittest

import pandas as pd

from backtest_evaluation import (
    DEFAULT_CALIBRATION_PERCENT,
    DEFAULT_TEST_WINDOW,
    EVALUATION_PAUSE_COLUMN,
    describe_period,
    evaluate_compiled_frame,
    normalize_evaluation_config,
    prepare_evaluation_frame,
)


class BacktestEvaluationTests(unittest.TestCase):
    @staticmethod
    def compiled_frame(rows=100):
        index = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
        return pd.DataFrame(
            {
                "close": range(rows),
                "compiled_feature": [value * 1.5 for value in range(rows)],
                "pause_allowed": [value % 7 == 0 for value in range(rows)],
            },
            index=index,
        )

    def test_default_config_is_serializable_thirty_percent_then_31_to_100(self):
        config = normalize_evaluation_config()

        self.assertEqual(DEFAULT_CALIBRATION_PERCENT, 30)
        self.assertEqual(DEFAULT_TEST_WINDOW, (31, 100))
        self.assertEqual(
            config,
            {
                "calibration_enabled": True,
                "calibration_percent": 30,
                "test_start_percent": 31,
                "test_end_percent": 100,
                "method": "external_chronological_window",
            },
        )
        self.assertIsInstance(json.dumps(config), str)

    def test_config_accepts_custom_calibration_and_window(self):
        config = normalize_evaluation_config(
            calibration_enabled=False,
            calibration_percent=90,
            test_window=[1, 45],
        )

        self.assertFalse(config["calibration_enabled"])
        self.assertEqual(config["calibration_percent"], 90)
        self.assertEqual(config["test_start_percent"], 1)
        self.assertEqual(config["test_end_percent"], 45)

    def test_config_rejects_invalid_calibration_values(self):
        for invalid_enabled in (None, 0, 1, "true"):
            with self.subTest(enabled=invalid_enabled):
                with self.assertRaises(ValueError):
                    normalize_evaluation_config(calibration_enabled=invalid_enabled)

        for invalid_percent in (0, 91, 30.5, True, float("nan"), float("inf"), "x"):
            with self.subTest(percent=invalid_percent):
                with self.assertRaises(ValueError):
                    normalize_evaluation_config(calibration_percent=invalid_percent)

    def test_config_rejects_invalid_test_windows(self):
        invalid_windows = (
            None,
            "31,100",
            (31,),
            (31, 100, 100),
            (0, 100),
            (31, 101),
            (70, 30),
            (31.5, 100),
            (True, 100),
        )
        for invalid_window in invalid_windows:
            with self.subTest(window=invalid_window):
                with self.assertRaises(ValueError):
                    normalize_evaluation_config(test_window=invalid_window)

    def test_default_marks_first_thirty_percent_before_selecting_last_seventy(self):
        frame = self.compiled_frame(100)
        selected, metadata = prepare_evaluation_frame(frame)

        self.assertEqual(selected.index.tolist(), frame.index[30:].tolist())
        self.assertEqual(len(selected), 70)
        self.assertFalse(selected[EVALUATION_PAUSE_COLUMN].any())
        self.assertEqual(metadata["full_rows"], 100)
        self.assertEqual(metadata["calibration_rows"], 30)
        self.assertEqual(metadata["calibration_end"], frame.index[29].isoformat())
        self.assertEqual(metadata["selected_rows"], 70)
        self.assertEqual(metadata["selected_start"], frame.index[30].isoformat())
        self.assertEqual(metadata["selected_end"], frame.index[-1].isoformat())
        self.assertEqual(metadata["paused_rows_in_window"], 0)

    def test_full_window_includes_first_and_last_rows_and_audits_calibration(self):
        frame = self.compiled_frame(10)
        selected, metadata = prepare_evaluation_frame(frame, test_window=(1, 100))

        self.assertEqual(selected.index[0], frame.index[0])
        self.assertEqual(selected.index[-1], frame.index[-1])
        self.assertEqual(selected.index.tolist(), frame.index.tolist())
        self.assertEqual(selected[EVALUATION_PAUSE_COLUMN].tolist(), [True] * 3 + [False] * 7)
        self.assertEqual(metadata["paused_rows_in_window"], 3)

    def test_single_endpoint_windows_include_the_edge_rows(self):
        frame = self.compiled_frame(10)

        first, first_metadata = prepare_evaluation_frame(frame, test_window=(1, 1))
        last, last_metadata = prepare_evaluation_frame(frame, test_window=(100, 100))

        self.assertEqual(first.index.tolist(), [frame.index[0]])
        self.assertEqual(last.index.tolist(), [frame.index[-1]])
        self.assertEqual(first_metadata["selected_start_position"], 0)
        self.assertEqual(last_metadata["selected_end_position_exclusive"], len(frame))

    def test_floor_and_ceil_make_small_custom_window_deterministic(self):
        frame = self.compiled_frame(7)
        selected, metadata = prepare_evaluation_frame(
            frame,
            calibration_percent=30,
            test_window=(31, 60),
        )

        # floor(7 * 30 / 100) = 2; ceil(7 * 60 / 100) = 5.
        self.assertEqual(selected.index.tolist(), frame.index[2:5].tolist())
        self.assertEqual(metadata["calibration_rows"], 2)
        self.assertEqual(metadata["selected_start_position"], 2)
        self.assertEqual(metadata["selected_end_position_exclusive"], 5)
        self.assertEqual(metadata["paused_rows_in_window"], 0)

    def test_custom_window_can_include_only_the_overlapping_calibration_rows(self):
        frame = self.compiled_frame(10)
        selected, metadata = prepare_evaluation_frame(
            frame,
            calibration_percent=50,
            test_window=(31, 70),
        )

        self.assertEqual(selected.index.tolist(), frame.index[3:7].tolist())
        self.assertEqual(selected[EVALUATION_PAUSE_COLUMN].tolist(), [True, True, False, False])
        self.assertEqual(metadata["paused_rows_in_window"], 2)

    def test_disabled_calibration_keeps_the_selected_window_but_pauses_nothing(self):
        frame = self.compiled_frame(10)
        selected, metadata = prepare_evaluation_frame(
            frame,
            calibration_enabled=False,
            calibration_percent=90,
            test_window=(21, 80),
        )

        self.assertEqual(selected.index.tolist(), frame.index[2:8].tolist())
        self.assertFalse(selected[EVALUATION_PAUSE_COLUMN].any())
        self.assertEqual(metadata["calibration_rows"], 0)
        self.assertIsNone(metadata["calibration_end"])
        self.assertEqual(metadata["paused_rows_in_window"], 0)

    def test_preparation_preserves_compiled_values_and_does_not_mutate_source(self):
        frame = self.compiled_frame(10)
        original = frame.copy(deep=True)
        selected, _ = prepare_evaluation_frame(frame, test_window=(1, 100))

        pd.testing.assert_frame_equal(frame, original)
        self.assertNotIn(EVALUATION_PAUSE_COLUMN, frame.columns)
        pd.testing.assert_series_equal(
            selected["compiled_feature"],
            original["compiled_feature"],
            check_names=True,
        )
        pd.testing.assert_series_equal(
            selected["pause_allowed"],
            original["pause_allowed"],
            check_names=True,
        )

        selected.iloc[0, selected.columns.get_loc("compiled_feature")] = -999
        self.assertNotEqual(frame.iloc[0]["compiled_feature"], -999)

    def test_preparation_rejects_non_frames_short_unsorted_and_duplicate_data(self):
        with self.assertRaises(TypeError):
            prepare_evaluation_frame([1, 2, 3])
        with self.assertRaises(ValueError):
            prepare_evaluation_frame(pd.DataFrame({"value": [1]}))
        with self.assertRaises(ValueError):
            prepare_evaluation_frame(
                pd.DataFrame({"value": [1, 2, 3]}, index=[2, 1, 3])
            )
        with self.assertRaises(ValueError):
            prepare_evaluation_frame(
                pd.DataFrame({"value": [1, 2, 3]}, index=[1, 1, 2])
            )

    def test_evaluate_runs_exactly_one_selected_portfolio_simulation(self):
        frame = self.compiled_frame(20)
        run_calls = []
        metric_calls = []

        def run_period(period):
            run_calls.append(period.copy(deep=True))
            trades = pd.DataFrame({"pnl": [12.0]})
            curve = pd.DataFrame(
                {"equity": [10_000.0] * len(period)},
                index=period.index,
            )
            return trades, curve

        def compute_metrics(trades, curve):
            metric_calls.append((trades.copy(), curve.copy()))
            return {"rows_seen": len(curve), "trades": len(trades)}

        result = evaluate_compiled_frame(
            frame,
            run_period,
            compute_metrics,
            calibration_percent=25,
            test_window=(1, 50),
        )

        self.assertEqual(len(run_calls), 1)
        self.assertEqual(len(metric_calls), 1)
        self.assertEqual(run_calls[0].index.tolist(), frame.index[:10].tolist())
        self.assertEqual(run_calls[0][EVALUATION_PAUSE_COLUMN].sum(), 5)
        self.assertEqual(result["all_data_df"].index.tolist(), frame.index[:10].tolist())
        self.assertEqual(result["metrics"], {"rows_seen": 10, "trades": 1})
        self.assertEqual(result["evaluation"]["headline_period"], "selected_test_window")
        self.assertEqual(result["evaluation"]["full_rows"], 20)
        self.assertEqual(result["evaluation"]["calibration_rows"], 5)
        self.assertEqual(result["evaluation"]["paused_rows_in_window"], 5)

    def test_evaluate_validates_callback_results(self):
        frame = self.compiled_frame(10)

        with self.assertRaises(TypeError):
            evaluate_compiled_frame(
                frame,
                lambda _period: pd.DataFrame(),
                lambda _trades, _curve: {},
            )

        with self.assertRaises(TypeError):
            evaluate_compiled_frame(
                frame,
                lambda period: (pd.DataFrame(), pd.DataFrame(index=period.index)),
                lambda _trades, _curve: 5,
            )

    def test_period_description_uses_boundaries(self):
        frame = pd.DataFrame({"value": [1, 2]}, index=[10, 11])
        self.assertEqual(
            describe_period(frame),
            {"rows": 2, "start": "10", "end": "11"},
        )


if __name__ == "__main__":
    unittest.main()
