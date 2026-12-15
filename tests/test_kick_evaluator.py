"""Standard-library tests for annotation validation and event matching."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tests.kick_evaluator import (
    AnnotationSet,
    evaluate_annotations,
    evaluate_detector,
    load_annotations,
    match_events,
)
from tests.test_kick_genres import EventRecord


class TestKickEvaluator(unittest.TestCase):
    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def _annotation_file(self, data: object) -> Path:
        path = Path(self._temporary_directory.name) / "annotations.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()

    def test_perfect_detection(self):
        result = evaluate_detector(
            "v0.3", [0.2, 0.7], [0.2, 0.7], 50, 1.0
        )
        self.assertEqual((result.tp, result.fp, result.fn), (2, 0, 0))
        self.assertEqual(result.precision, 1.0)
        self.assertEqual(result.recall, 1.0)
        self.assertEqual(result.f1_score, 1.0)
        self.assertEqual(result.mean_absolute_error_ms, 0.0)

    def test_duplicate_detections_only_match_one_reference(self):
        result = evaluate_detector(
            "v0.2", [0.5], [0.49, 0.51], 100, 1.0
        )
        self.assertEqual((result.tp, result.fp, result.fn), (1, 1, 0))
        self.assertEqual(result.unmatched_detection_indices, (0,))
        self.assertEqual(len(result.matches), 1)

    def test_missed_kick_is_false_negative(self):
        result = evaluate_detector("v0.2", [0.25], [], 100, 1.0)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 0, 1))
        self.assertIsNone(result.precision)
        self.assertEqual(result.recall, 0.0)
        self.assertIsNone(result.f1_score)

    def test_false_detection_is_false_positive(self):
        result = evaluate_detector("v0.3", [], [0.4], 100, 1.0)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 1, 0))
        self.assertIsNone(result.precision)
        self.assertIsNone(result.recall)
        self.assertIsNone(result.f1_score)

    def test_detection_within_tolerance_is_matched(self):
        result = evaluate_detector("v0.3", [0.5], [0.59], 100, 1.0)
        self.assertEqual(result.tp, 1)
        self.assertAlmostEqual(result.mean_absolute_error_ms, 90.0)

    def test_existing_timed_event_record_is_accepted(self):
        event = EventRecord(0.51, intensity=0.7, confidence=0.6)
        result = evaluate_detector("v0.3", [0.5], [event], 100, 1.0)
        self.assertEqual(result.tp, 1)
        self.assertAlmostEqual(result.mean_absolute_error_ms, 10.0)

    def test_detection_outside_tolerance_is_unmatched(self):
        result = evaluate_detector("v0.3", [0.5], [0.6001], 100, 1.0)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 1, 1))

    def test_neither_references_nor_detections(self):
        result = evaluate_detector("v0.2", [], [], 100, 1.0)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 0, 0))
        self.assertIsNone(result.precision)
        self.assertIsNone(result.recall)
        self.assertIsNone(result.f1_score)
        self.assertIsNone(result.mean_absolute_error_ms)

    def test_references_without_detections(self):
        result = evaluate_detector("v0.2", [0.2, 0.8], [], 100, 1.0)
        self.assertIsNone(result.precision)
        self.assertEqual(result.recall, 0.0)
        self.assertIsNone(result.f1_score)

    def test_detections_without_references(self):
        result = evaluate_detector("v0.2", [], [0.2, 0.8], 100, 1.0)
        self.assertIsNone(result.precision)
        self.assertIsNone(result.recall)
        self.assertIsNone(result.f1_score)
        self.assertEqual(result.fp, 2)

    def test_matching_is_one_to_one_and_maximizes_true_positives(self):
        matches = match_events(
            [0.0, 0.15],
            [0.1, 0.2],
            tolerance_seconds=0.11,
        )
        self.assertEqual(len(matches), 2)
        self.assertEqual(len({reference for reference, _ in matches}), 2)
        self.assertEqual(len({detection for _, detection in matches}), 2)

    def test_matching_tie_minimizes_total_absolute_error(self):
        matches = match_events([0.0], [0.01, 0.04], 0.05)
        self.assertEqual(matches, ((0, 0),))

    def test_unsorted_annotation_timestamps_are_rejected(self):
        path = self._annotation_file(
            {
                "session": "unit",
                "duration": 1.0,
                "tolerance_ms": 100,
                "reference_kicks": [0.7, 0.2],
            }
        )
        with self.assertRaisesRegex(ValueError, "ordered"):
            load_annotations(path)

    def test_invalid_json_is_rejected(self):
        path = Path(self._temporary_directory.name) / "broken.json"
        path.write_text('{"session":', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            load_annotations(path)

    def test_negative_duplicate_and_out_of_range_timestamps_are_rejected(self):
        cases = (
            ([-0.1], "negative"),
            ([0.2, 0.2], "duplicate"),
            ([1.1], "exceeds duration"),
        )
        for timestamps, message in cases:
            with self.subTest(timestamps=timestamps):
                path = self._annotation_file(
                    {
                        "session": "unit",
                        "duration": 1.0,
                        "tolerance_ms": 100,
                        "reference_kicks": timestamps,
                    }
                )
                with self.assertRaisesRegex(ValueError, message):
                    load_annotations(path)

    def test_invalid_tolerances_are_rejected(self):
        for tolerance in (-1, float("inf"), float("nan"), "100"):
            with self.subTest(tolerance=tolerance):
                path = self._annotation_file(
                    {
                        "session": "unit",
                        "duration": 1.0,
                        "tolerance_ms": tolerance,
                        "reference_kicks": [],
                    }
                )
                with self.assertRaises(ValueError):
                    load_annotations(path)
        annotations = AnnotationSet("unit", 1.0, 100.0, (), "manual_annotations")
        with self.assertRaises(ValueError):
            evaluate_annotations(annotations, {"v0.2": []}, tolerance_ms=-1)

    def test_detection_timestamps_must_be_ordered_and_in_range(self):
        for detections in ([0.8, 0.2], [-0.1], [1.1]):
            with self.subTest(detections=detections):
                with self.assertRaises(ValueError):
                    evaluate_detector("v0.2", [], detections, 100, 1.0)


if __name__ == "__main__":
    unittest.main()
