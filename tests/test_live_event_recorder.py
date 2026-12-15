"""Synthetic tests for LIVE event JSON persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np

from audio.capture import AudioCapture
from config import AUDIO
from tests.kick_evaluator import (
    AnnotationSet,
    evaluate_annotations,
    load_detection_events,
)
from tests import test_kick_genres as genre_session
from tests.live_event_recorder import (
    EventExportError,
    build_recording_payload,
    write_recording,
)
from tests.test_kick_genres import EventRecord


class TestLiveEventRecorder(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    @staticmethod
    def _events():
        return {
            "v0.2": [EventRecord(0.25, 0.9, 0.8)],
            "v0.3": [EventRecord(0.238, 0.7, 0.6)],
        }

    def test_writes_valid_evaluator_compatible_json(self):
        output_path = write_recording(
            session="acoustic-drums",
            captured_at=datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc),
            duration_seconds=1.0,
            capture_status="completed",
            events_by_detector=self._events(),
            dropped_blocks=2,
            output_directory=self.temporary_directory.name,
        )

        data = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(data["session"], "acoustic-drums")
        self.assertEqual(data["capture_status"], "completed")
        self.assertEqual(data["dropped_blocks"], 2)
        self.assertEqual(data["detected_events"]["v0.2"], [0.25])
        self.assertEqual(data["detected_events"]["v0.3"], [0.238])
        self.assertEqual(
            data["event_details"]["v0.2"][0],
            {
                "elapsed_seconds": 0.25,
                "intensity": 0.9,
                "confidence": 0.8,
            },
        )
        self.assertEqual(
            data["event_details"]["v0.3"][0]["confidence"],
            0.6,
        )
        self.assertTrue(data["captured_at"].endswith("Z"))
        self.assertEqual(data["stop_status"], "stopped")
        self.assertEqual(data["failure_details"], [])

    def test_evaluator_loads_exported_event_timestamps(self):
        output_path = write_recording(
            session="acoustic-drums",
            captured_at=datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc),
            duration_seconds=1.0,
            capture_status="completed",
            events_by_detector=self._events(),
            output_directory=self.temporary_directory.name,
        )
        session, status, detections = load_detection_events(output_path)
        report = evaluate_annotations(
            AnnotationSet(
                session="acoustic-drums",
                duration_seconds=1.0,
                tolerance_ms=20.0,
                reference_kicks=(0.25,),
                data_status="manual_annotations",
            ),
            detections,
            detection_data_status=status,
        )

        self.assertEqual(session, "acoustic-drums")
        self.assertEqual(report.data_status, "annotated evaluation")
        results = {result.detector: result for result in report.results}
        self.assertEqual(results["v0.2"].tp, 1)
        self.assertEqual(results["v0.3"].tp, 1)
        self.assertAlmostEqual(results["v0.3"].mean_absolute_error_ms, 12.0)

    def test_same_session_and_timestamp_never_overwrites(self):
        arguments = {
            "session": "same-session",
            "captured_at": datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc),
            "duration_seconds": 1.0,
            "capture_status": "completed",
            "events_by_detector": self._events(),
            "output_directory": self.temporary_directory.name,
        }
        first = write_recording(**arguments)
        second = write_recording(**arguments)

        self.assertNotEqual(first, second)
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(len(list(Path(self.temporary_directory.name).glob("*.json"))), 2)

    def test_write_error_is_reported_as_export_error(self):
        output_directory = Path(self.temporary_directory.name) / "not-a-directory"
        output_directory.write_text("block directory creation", encoding="utf-8")

        with self.assertRaises(EventExportError):
            write_recording(
                session="acoustic-drums",
                captured_at=datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc),
                duration_seconds=1.0,
                capture_status="completed",
                events_by_detector=self._events(),
                output_directory=output_directory,
            )

    def test_invalid_timestamps_and_detector_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            build_recording_payload(
                session="invalid",
                captured_at=datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc),
                duration_seconds=1.0,
                capture_status="completed",
                events_by_detector={
                    "v0.2": [EventRecord(1.1, 0.9, 0.8)],
                    "v0.3": [],
                },
            )
        with self.assertRaises(ValueError):
            build_recording_payload(
                session="invalid",
                captured_at=datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc),
                duration_seconds=1.0,
                capture_status="completed",
                events_by_detector={"v0.2": []},
            )

    def test_audio_capture_keeps_legacy_block_api_and_adds_timestamp_api(self):
        capture = AudioCapture()
        block = np.zeros((2, 2), dtype=np.float32)

        capture._publish_block(block, 12.5)
        legacy_block = capture.get_block(timeout=0.0)
        self.assertIs(legacy_block, block)

        capture._publish_block(block, 12.75)
        timed_block = capture.get_block_with_timestamp(timeout=0.0)
        self.assertIsNotNone(timed_block)
        self.assertIs(timed_block[0], block)
        self.assertEqual(timed_block[1], 12.75)

    def test_audio_capture_publishes_finite_blocks(self):
        capture = AudioCapture()
        capture._process = Mock()
        capture._process.poll.return_value = None
        block = np.zeros(
            (AUDIO.block_size, AUDIO.channels),
            dtype="<f4",
        )
        raw_data = block.tobytes()

        def read_block(size):
            self.assertEqual(size, capture._block_bytes)
            capture._stop_event.set()
            return raw_data

        with patch.object(capture, "_read_exact", side_effect=read_block):
            capture._capture_loop()

        timed_block = capture.get_block_with_timestamp(timeout=0.0)
        self.assertIsNotNone(timed_block)
        np.testing.assert_array_equal(timed_block[0], block)
        self.assertEqual(capture.blocks_received, 1)

    def _run_session(
        self,
        *,
        capture,
        duration,
        clock_values,
        process_frame,
        writer=None,
    ):
        writer = writer or Mock(return_value=Path("synthetic-recording.json"))
        with (
            patch.object(genre_session, "AudioCapture", return_value=capture),
            patch.object(genre_session, "AudioAnalyzer", return_value=_FakeAnalyzer()),
            patch.object(
                genre_session,
                "build_detectors",
                return_value=(("Kick Detector v0.2", object()), ("Kick Detector v0.3", object())),
            ),
            patch.object(
                genre_session,
                "record_comparison_frame",
                side_effect=process_frame,
            ),
            patch.object(genre_session, "write_recording", writer),
            patch.object(genre_session.time, "perf_counter", side_effect=clock_values),
            patch.object(genre_session, "logger"),
            redirect_stdout(StringIO()),
        ):
            genre_session.run_live_session(
                genre_session.ReferenceSession(
                    "synthetic-session",
                    "Synthetic reference",
                    "Synthetic test only",
                ),
                duration,
                wait_for_enter=False,
            )
        return writer

    def test_empty_capture_is_exported_with_explicit_empty_status(self):
        capture = _SyntheticCapture([])
        writer = Mock(return_value=Path("synthetic-recording.json"))

        with self.assertRaisesRegex(RuntimeError, "No audio frames"):
            self._run_session(
                capture=capture,
                duration=0.1,
                clock_values=[10.0, 10.02, 10.2, 10.3],
                process_frame=lambda *args: None,
                writer=writer,
            )

        self.assertEqual(capture.stop_calls, 1)
        writer.assert_called_once()
        self.assertEqual(writer.call_args.kwargs["capture_status"], "empty")
        self.assertEqual(writer.call_args.kwargs["events_by_detector"]["v0.2"], [])
        self.assertEqual(writer.call_args.kwargs["events_by_detector"]["v0.3"], [])

    def test_stop_failure_does_not_prevent_export_attempt(self):
        capture = _SyntheticCapture([], stop_error=RuntimeError("stop failed"))
        writer = Mock(return_value=Path("synthetic-recording.json"))
        with (
            patch.object(genre_session, "AudioCapture", return_value=capture),
            patch.object(genre_session, "AudioAnalyzer", return_value=_FakeAnalyzer()),
            patch.object(
                genre_session,
                "build_detectors",
                return_value=(("Kick Detector v0.2", object()), ("Kick Detector v0.3", object())),
            ),
            patch.object(genre_session, "write_recording", writer),
            patch.object(
                genre_session.time,
                "perf_counter",
                side_effect=[10.0, 10.02, 10.2, 10.3],
            ),
            patch.object(genre_session, "logger"),
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop failed"):
                genre_session.run_live_session(
                    genre_session.ReferenceSession(
                        "synthetic-session", "Synthetic", "Test"
                    ),
                    0.1,
                    wait_for_enter=False,
                )

        writer.assert_called_once()
        self.assertEqual(writer.call_args.kwargs["capture_status"], "empty")
        self.assertEqual(writer.call_args.kwargs["stop_status"], "failed")
        self.assertIn("capture.stop: RuntimeError: stop failed", writer.call_args.kwargs["failure_details"])

    def test_processing_exception_exports_events_already_recorded(self):
        capture = _SyntheticCapture([(object(), 20.03)])
        recorded_elapsed = []
        recording_paths = []

        def process_then_fail(frame, elapsed, detectors, metrics):
            recorded_elapsed.append(elapsed)
            metrics["Kick Detector v0.2"].events.append(
                EventRecord(elapsed, 0.9, 0.8)
            )
            raise RuntimeError("synthetic analyzer failure")

        def persist_to_temporary_directory(**recording):
            output_path = write_recording(
                **recording,
                output_directory=self.temporary_directory.name,
            )
            recording_paths.append(output_path)
            return output_path

        with (
            patch.object(genre_session, "AudioCapture", return_value=capture),
            patch.object(genre_session, "AudioAnalyzer", return_value=_FakeAnalyzer()),
            patch.object(
                genre_session,
                "build_detectors",
                return_value=(("Kick Detector v0.2", object()), ("Kick Detector v0.3", object())),
            ),
            patch.object(
                genre_session,
                "record_comparison_frame",
                side_effect=process_then_fail,
            ),
            patch.object(
                genre_session,
                "write_recording",
                side_effect=persist_to_temporary_directory,
            ),
            patch.object(
                genre_session.time,
                "perf_counter",
                side_effect=[20.0, 20.01, 20.2],
            ),
            patch.object(genre_session, "logger"),
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic analyzer failure"):
                genre_session.run_live_session(
                    genre_session.ReferenceSession(
                        "synthetic-session", "Synthetic", "Test"
                    ),
                    1.0,
                    wait_for_enter=False,
                )

        self.assertEqual(len(recorded_elapsed), 1)
        self.assertAlmostEqual(recorded_elapsed[0], 0.03)
        self.assertEqual(len(recording_paths), 1)
        saved = json.loads(recording_paths[0].read_text(encoding="utf-8"))
        self.assertEqual(saved["capture_status"], "failed")
        self.assertEqual(saved["detected_events"]["v0.3"], [])
        self.assertAlmostEqual(saved["detected_events"]["v0.2"][0], 0.03)
        self.assertIn("synthetic analyzer failure", saved["failure_details"][0])

        _, _, detections = load_detection_events(recording_paths[0])
        report = evaluate_annotations(
            AnnotationSet(
                session="synthetic-session",
                duration_seconds=saved["duration"],
                tolerance_ms=1.0,
                reference_kicks=(0.03,),
                data_status="manual_annotations",
            ),
            detections,
            detection_data_status=saved["data_status"],
        )
        results = {result.detector: result for result in report.results}
        self.assertEqual(results["v0.2"].tp, 1)
        self.assertEqual(results["v0.3"].fn, 1)

    def test_block_timestamps_and_duration_share_one_monotonic_origin(self):
        capture = _SyntheticCapture(
            [(object(), 30.02), (object(), 30.15)]
        )
        observed_elapsed = []

        def record_both(frame, elapsed, detectors, metrics):
            observed_elapsed.append(elapsed)
            metrics["Kick Detector v0.2"].events.append(
                EventRecord(elapsed, 0.9, 0.8)
            )
            metrics["Kick Detector v0.3"].events.append(
                EventRecord(elapsed, 0.7, 0.6)
            )

        writer = self._run_session(
            capture=capture,
            duration=0.5,
            clock_values=[30.0, 30.01, 30.2, 30.7, 30.8],
            process_frame=record_both,
        )

        self.assertEqual(len(observed_elapsed), 2)
        self.assertAlmostEqual(observed_elapsed[0], 0.02)
        self.assertAlmostEqual(observed_elapsed[1], 0.15)
        kwargs = writer.call_args.kwargs
        self.assertAlmostEqual(kwargs["duration_seconds"], 0.8)
        self.assertEqual(
            [event.elapsed_seconds for event in kwargs["events_by_detector"]["v0.2"]],
            observed_elapsed,
        )
        self.assertEqual(
            [event.elapsed_seconds for event in kwargs["events_by_detector"]["v0.3"]],
            observed_elapsed,
        )


class _FakeAnalyzer:
    def analyze(self, block):
        return object()


class _SyntheticCapture:
    def __init__(self, blocks, stop_error: BaseException | None = None):
        self.blocks = list(blocks)
        self.stop_error = stop_error
        self.stop_calls = 0
        self.error = None
        self.dropped_blocks = 0

    def start(self):
        pass

    def get_block_with_timestamp(self, timeout=0.1):
        if self.blocks:
            return self.blocks.pop(0)
        return None

    def stop(self):
        self.stop_calls += 1
        if self.stop_error is not None:
            raise self.stop_error


if __name__ == "__main__":
    unittest.main()
