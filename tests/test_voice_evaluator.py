"""Synthetic unit tests for voice annotation and segment evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from config import AUDIO
from tests.evaluate_voice import main as evaluate_voice_main
from tests.voice_evaluator import (
    VoiceBlockPrediction,
    _decode_pcm,
    evaluate_pcm_wav,
    evaluate_voice,
    iter_pcm_wav_blocks,
    load_voice_annotations,
    write_evaluation_report,
)


class TestVoiceEvaluator(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def write_annotations(
        self,
        segments,
        duration,
        *,
        data_status="demonstration_only",
        source=None,
        filename="annotations.json",
    ):
        payload = {
            "schema_version": 1,
            "session": "synthetic-evaluator-test",
            "duration_seconds": duration,
            "data_status": data_status,
            "source": source
            or {
                "audio_path": "synthetic.wav",
                "provenance": "Synthetic test fixture; not a real recording.",
            },
            "segments": [
                {
                    "start_seconds": start,
                    "end_seconds": end,
                    "label": label,
                    "content_type": content_type,
                }
                for start, end, label, content_type in segments
            ],
        }
        path = self.root / filename
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @staticmethod
    def predictions(*items):
        return tuple(
            VoiceBlockPrediction(start, end, active)
            for start, end, active in items
        )

    def test_perfect_block_predictions_have_perfect_classification_and_boundaries(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [
                    (0.0, 1.0, "instrumental", "harmonic_instruments"),
                    (1.0, 2.0, "voice", "singing_with_instruments"),
                    (2.0, 3.0, "silence", "silence"),
                ],
                3.0,
            )
        )
        predictions = self.predictions(
            (0.0, 1.0, False),
            (1.0, 2.0, True),
            (2.0, 3.0, False),
        )

        report = evaluate_voice(annotations, predictions)

        self.assertEqual(report.overall.tp_seconds, 1.0)
        self.assertEqual(report.overall.fp_seconds, 0.0)
        self.assertEqual(report.overall.fn_seconds, 0.0)
        self.assertEqual(report.overall.precision, 1.0)
        self.assertEqual(report.overall.recall, 1.0)
        self.assertEqual(report.overall.f1_score, 1.0)
        self.assertEqual(report.mean_absolute_onset_error_ms, 0.0)
        self.assertEqual(report.mean_absolute_offset_error_ms, 0.0)
        self.assertIn("singing_with_instruments", report.by_content_type)

    def test_false_positive_runs_and_false_positive_seconds_per_minute(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [
                    (0.0, 1.0, "instrumental", "electronic_music"),
                    (1.0, 2.0, "voice", "singing_with_instruments"),
                    (2.0, 4.0, "silence", "silence"),
                ],
                4.0,
            )
        )
        predictions = self.predictions(
            (0.0, 0.5, True),
            (0.5, 1.0, False),
            (1.0, 1.5, True),
            (1.5, 2.0, True),
            (2.0, 2.5, False),
            (2.5, 3.0, True),
            (3.0, 4.0, False),
        )

        report = evaluate_voice(annotations, predictions)

        self.assertEqual(report.overall.tp_seconds, 1.0)
        self.assertEqual(report.overall.fp_seconds, 1.0)
        self.assertEqual(report.false_positive_segment_count, 2)
        self.assertAlmostEqual(report.false_positive_segments_per_minute, 30.0)
        self.assertAlmostEqual(report.false_positive_seconds_per_minute, 15.0)

    def test_missed_voice_segment_counts_as_false_negative(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [
                    (0.0, 1.0, "silence", "silence"),
                    (1.0, 3.0, "voice", "singing_solo"),
                ],
                3.0,
            )
        )
        report = evaluate_voice(
            annotations,
            self.predictions((0.0, 1.0, False), (1.0, 3.0, False)),
        )

        self.assertEqual(report.overall.fn_seconds, 2.0)
        self.assertEqual(report.overall.recall, 0.0)
        self.assertIsNone(report.overall.precision)
        self.assertEqual(report.false_negative_segment_count, 1)

    def test_block_crossing_annotation_boundary_is_split_by_overlap_duration(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [
                    (0.0, 0.25, "voice", "singing_solo"),
                    (0.25, 0.5, "silence", "silence"),
                ],
                0.5,
            )
        )

        report = evaluate_voice(
            annotations,
            self.predictions((0.0, 0.5, True)),
        )

        self.assertAlmostEqual(report.overall.tp_seconds, 0.25)
        self.assertAlmostEqual(report.overall.fp_seconds, 0.25)
        self.assertEqual(report.matched_segment_count, 1)

    def test_segment_boundary_errors_are_separate_from_classification_precision(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [
                    (0.0, 1.0, "instrumental", "acoustic_music"),
                    (1.0, 2.0, "voice", "singing_with_instruments"),
                    (2.0, 3.0, "silence", "silence"),
                ],
                3.0,
            )
        )
        report = evaluate_voice(
            annotations,
            self.predictions(
                (0.0, 1.0, False),
                (1.0, 1.5, False),
                (1.5, 2.0, True),
                (2.0, 2.5, True),
                (2.5, 3.0, False),
            ),
            boundary_tolerance_seconds=0.5,
        )

        self.assertAlmostEqual(report.mean_absolute_onset_error_ms, 500.0)
        self.assertAlmostEqual(report.mean_absolute_offset_error_ms, 500.0)
        self.assertAlmostEqual(report.mean_activation_latency_ms, 500.0)
        self.assertAlmostEqual(report.mean_deactivation_latency_ms, 500.0)
        self.assertLess(report.overall.precision, 1.0)

    def test_duplicate_predicted_segments_match_a_reference_only_once(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [
                    (0.0, 1.0, "instrumental", "harmonic_instruments"),
                    (1.0, 2.0, "voice", "singing_solo"),
                    (2.0, 3.0, "instrumental", "harmonic_instruments"),
                ],
                3.0,
            )
        )
        report = evaluate_voice(
            annotations,
            self.predictions(
                (0.0, 0.5, False),
                (0.5, 1.0, True),
                (1.0, 1.5, False),
                (1.5, 2.0, False),
                (2.0, 2.5, True),
                (2.5, 3.0, False),
            ),
            boundary_tolerance_seconds=0.5,
        )

        self.assertEqual(report.matched_segment_count, 1)
        self.assertEqual(report.false_positive_segment_count, 1)
        self.assertEqual(report.false_negative_segment_count, 0)

    def test_no_voice_reference_has_undefined_recall_and_f1_when_no_activity(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [(0.0, 1.0, "silence", "silence")],
                1.0,
            )
        )
        report = evaluate_voice(
            annotations,
            self.predictions((0.0, 1.0, False)),
        )

        self.assertIsNone(report.overall.precision)
        self.assertIsNone(report.overall.recall)
        self.assertIsNone(report.overall.f1_score)

    def test_predictions_without_voice_reference_are_false_alarms(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [(0.0, 1.0, "instrumental", "electronic_music")],
                1.0,
            )
        )
        report = evaluate_voice(
            annotations,
            self.predictions((0.0, 0.5, True), (0.5, 1.0, False)),
        )

        self.assertEqual(report.overall.fp_seconds, 0.5)
        self.assertEqual(report.overall.precision, 0.0)
        self.assertIsNone(report.overall.recall)
        self.assertEqual(report.overall.f1_score, 0.0)

    def test_annotation_schema_rejects_gaps_overlaps_and_invalid_labels(self):
        invalid_segments = (
            [(0.1, 1.0, "voice", "singing_solo")],
            [
                (0.0, 0.6, "voice", "singing_solo"),
                (0.5, 1.0, "silence", "silence"),
            ],
            [
                (0.0, 0.4, "voice", "singing_solo"),
                (0.5, 1.0, "silence", "silence"),
            ],
            [(0.0, 1.0, "unknown", "music")],
        )
        for segments in invalid_segments:
            with self.subTest(segments=segments):
                path = self.write_annotations(segments, 1.0)
                with self.assertRaises(ValueError):
                    load_voice_annotations(path)

    def test_invalid_json_and_provenance_are_rejected(self):
        invalid_json = self.root / "invalid.json"
        invalid_json.write_text("{", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_voice_annotations(invalid_json)

        no_provenance = self.write_annotations(
            [(0.0, 1.0, "silence", "silence")],
            1.0,
            source={"audio_path": "clip.wav"},
        )
        with self.assertRaises(ValueError):
            load_voice_annotations(no_provenance)

    def test_repository_example_is_marked_demonstration_only(self):
        example_path = (
            Path(__file__).parent
            / "annotations"
            / "voice"
            / "demo_example.json"
        )

        annotations = load_voice_annotations(example_path)

        self.assertEqual(annotations.data_status, "demonstration_only")
        self.assertEqual(len(annotations.segments), 3)

    def test_prediction_blocks_must_cover_the_duration_without_gaps(self):
        annotations = load_voice_annotations(
            self.write_annotations(
                [(0.0, 1.0, "silence", "silence")],
                1.0,
            )
        )
        invalid_predictions = (
            (VoiceBlockPrediction(0.1, 1.0, False),),
            (
                VoiceBlockPrediction(0.0, 0.4, False),
                VoiceBlockPrediction(0.5, 1.0, False),
            ),
            (VoiceBlockPrediction(0.0, 0.9, False),),
        )
        for predictions in invalid_predictions:
            with self.subTest(predictions=predictions):
                with self.assertRaises(ValueError):
                    evaluate_voice(annotations, predictions)

    def test_wav_reader_handles_partial_final_block_and_hashes_file(self):
        wav_path = self.root / "partial.wav"
        frame_count = AUDIO.block_size + 17
        samples = np.zeros((frame_count, AUDIO.channels), dtype="<i2")
        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(AUDIO.channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(AUDIO.sample_rate)
            wav_file.writeframes(samples.tobytes())

        blocks = tuple(iter_pcm_wav_blocks(wav_path))
        annotations = load_voice_annotations(
            self.write_annotations(
                [(0.0, frame_count / AUDIO.sample_rate, "silence", "silence")],
                frame_count / AUDIO.sample_rate,
                source={
                    "audio_path": wav_path.name,
                    "provenance": "Synthetic test WAV; demonstration only.",
                },
            )
        )
        result = evaluate_pcm_wav(annotations)

        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].valid_frame_count, AUDIO.block_size)
        self.assertEqual(blocks[1].valid_frame_count, 17)
        self.assertEqual(blocks[1].samples.shape, (AUDIO.block_size, AUDIO.channels))
        self.assertEqual(result.audio.frame_count, frame_count)
        self.assertEqual(len(result.audio.sha256), 64)
        self.assertEqual(result.report.block_count, 2)
        self.assertGreaterEqual(result.report.evaluation_time_ms, 0.0)
        self.assertGreaterEqual(result.detector_processing_ms, 0.0)
        self.assertGreaterEqual(result.analyzer_processing_ms, 0.0)
        self.assertGreaterEqual(result.audio_read_decode_ms, 0.0)

    def test_pcm_decoder_sign_extends_24_bit_samples(self):
        raw = bytes((0x00, 0x00, 0x80, 0xFF, 0xFF, 0x7F))

        decoded = _decode_pcm(raw, 3)

        self.assertAlmostEqual(float(decoded[0]), -1.0)
        self.assertAlmostEqual(float(decoded[1]), 1.0 - 1.0 / 8388608.0)

    def test_report_writer_preserves_prior_results(self):
        wav_path = self.root / "tiny.wav"
        samples = np.zeros((AUDIO.block_size, AUDIO.channels), dtype="<i2")
        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(AUDIO.channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(AUDIO.sample_rate)
            wav_file.writeframes(samples.tobytes())
        duration = AUDIO.block_size / AUDIO.sample_rate
        annotations = load_voice_annotations(
            self.write_annotations(
                [(0.0, duration, "silence", "silence")],
                duration,
            )
        )
        result = evaluate_pcm_wav(annotations, wav_path)
        report_path = self.root / "report.json"

        write_evaluation_report(report_path, result)
        original = report_path.read_text(encoding="utf-8")
        with self.assertRaises(FileExistsError):
            write_evaluation_report(report_path, result)

        self.assertEqual(report_path.read_text(encoding="utf-8"), original)
        self.assertIn("predictions", json.loads(original))

    def test_cli_runs_reproducible_demo_report_for_synthetic_wav(self):
        wav_path = self.root / "demo.wav"
        samples = np.zeros((AUDIO.block_size, AUDIO.channels), dtype="<i2")
        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(AUDIO.channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(AUDIO.sample_rate)
            wav_file.writeframes(samples.tobytes())
        duration = AUDIO.block_size / AUDIO.sample_rate
        annotations_path = self.write_annotations(
            [(0.0, duration, "silence", "silence")],
            duration,
            source={
                "audio_path": str(wav_path),
                "provenance": "Synthetic test WAV; demonstration only.",
            },
        )
        output_path = self.root / "cli-report.json"

        result_code = evaluate_voice_main(
            [
                "--annotations",
                str(annotations_path),
                "--output",
                str(output_path),
            ]
        )

        self.assertEqual(result_code, 0)
        result = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result["data_status"], "demonstration_only")
        self.assertEqual(result["metrics"]["block_count"], 1)
        self.assertGreaterEqual(result["timings_ms"]["metric_evaluation"], 0.0)
        self.assertGreaterEqual(result["timings_ms"]["voice_detector"], 0.0)
        self.assertGreaterEqual(result["timings_ms"]["analyzer"], 0.0)
        self.assertGreaterEqual(result["timings_ms"]["audio_read_decode"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
