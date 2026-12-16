"""Compatibility and result checks for the production evaluation package."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import unittest

from annotations.kick import AnnotationSet, load_kick_annotations
from annotations.voice import load_voice_annotations
from evaluation import kick as kick_evaluation
from evaluation import voice as voice_evaluation
from tests.kick_evaluator import (
    AnnotationSet as LegacyAnnotationSet,
    evaluate_annotations as legacy_evaluate_annotations,
    evaluate_detector as legacy_evaluate_detector,
    load_annotations as legacy_load_annotations,
    report_to_dict as legacy_kick_report_to_dict,
)
from tests.voice_evaluator import (
    PcmWavMetadata as LegacyPcmWavMetadata,
    VoiceAnnotations as LegacyVoiceAnnotations,
    VoiceAudioEvaluation as LegacyVoiceAudioEvaluation,
    VoiceBlockPrediction as LegacyVoiceBlockPrediction,
    evaluation_to_dict as legacy_voice_evaluation_to_dict,
    evaluate_voice as legacy_evaluate_voice,
    load_voice_annotations as legacy_load_voice_annotations,
)


ROOT = Path(__file__).parent
KICK_FIXTURE = ROOT / "annotations" / "demo_example.json"
VOICE_FIXTURE = ROOT / "annotations" / "voice" / "demo_example.json"


class TestEvaluationExtraction(unittest.TestCase):
    def test_kick_metrics_and_report_match_pre_extraction_baseline(self):
        annotations = load_kick_annotations(KICK_FIXTURE)
        detections = {
            "v0.2": [0.48, 1.03],
            "v0.3": [0.7, 1.0, 1.5],
        }

        report = kick_evaluation.evaluate_annotations(annotations, detections)
        legacy_report = legacy_evaluate_annotations(annotations, detections)
        results = {item.detector: item for item in report.results}

        self.assertIs(AnnotationSet, LegacyAnnotationSet)
        self.assertIs(
            legacy_evaluate_detector,
            kick_evaluation.evaluate_detector,
        )
        self.assertEqual(
            kick_evaluation.report_to_dict(report),
            legacy_kick_report_to_dict(legacy_report),
        )
        self.assertEqual(report.data_status, "demonstration")
        self.assertEqual(
            (results["v0.2"].tp, results["v0.2"].fp, results["v0.2"].fn),
            (2, 0, 1),
        )
        self.assertAlmostEqual(results["v0.2"].precision, 1.0)
        self.assertAlmostEqual(results["v0.2"].recall, 2 / 3)
        self.assertAlmostEqual(results["v0.2"].f1_score, 0.8)
        self.assertAlmostEqual(results["v0.2"].mean_absolute_error_ms, 25.0)
        self.assertEqual(
            (results["v0.3"].tp, results["v0.3"].fp, results["v0.3"].fn),
            (2, 1, 1),
        )

        loaded_through_legacy_api = legacy_load_annotations(KICK_FIXTURE)
        self.assertEqual(loaded_through_legacy_api, annotations)

    def test_voice_metrics_and_serialized_report_match_pre_extraction_baseline(self):
        annotations = load_voice_annotations(VOICE_FIXTURE)
        predictions = (
            voice_evaluation.VoiceBlockPrediction(0.0, 0.5, False),
            voice_evaluation.VoiceBlockPrediction(0.5, 1.0, False),
            voice_evaluation.VoiceBlockPrediction(1.0, 1.5, True),
            voice_evaluation.VoiceBlockPrediction(1.5, 2.0, False),
        )

        report = voice_evaluation.evaluate_voice(annotations, predictions)
        legacy_report = legacy_evaluate_voice(annotations, predictions)
        report_data = asdict(report)
        legacy_report_data = asdict(legacy_report)
        report_data.pop("evaluation_time_ms")
        legacy_report_data.pop("evaluation_time_ms")

        self.assertIs(annotations.__class__, LegacyVoiceAnnotations)
        self.assertIs(
            voice_evaluation.evaluate_voice,
            legacy_evaluate_voice,
        )
        self.assertEqual(report_data, legacy_report_data)
        self.assertEqual(report.overall.tp_seconds, 0.5)
        self.assertEqual(report.overall.fn_seconds, 0.25)
        self.assertEqual(report.overall.tn_seconds, 1.25)
        self.assertAlmostEqual(report.overall.precision, 1.0)
        self.assertAlmostEqual(report.overall.recall, 2 / 3)
        self.assertAlmostEqual(report.overall.f1_score, 0.8)
        self.assertEqual(report.mean_absolute_onset_error_ms, 250.0)
        self.assertEqual(report.matched_segment_count, 1)

        audio = voice_evaluation.PcmWavMetadata(
            path=Path("demo.wav"),
            sha256="0" * 64,
            sample_rate=48_000,
            channels=2,
            sample_width_bytes=2,
            frame_count=96_000,
            duration_seconds=2.0,
        )
        result = voice_evaluation.VoiceAudioEvaluation(
            report=report,
            audio=audio,
            source=annotations.source,
            predictions=predictions,
            audio_read_decode_ms=1.0,
            analyzer_processing_ms=2.0,
            detector_processing_ms=3.0,
            total_processing_ms=6.0,
        )

        serialized = voice_evaluation.evaluation_to_dict(result)
        legacy_serialized = legacy_voice_evaluation_to_dict(result)
        self.assertEqual(serialized, legacy_serialized)
        self.assertEqual(serialized["metrics"]["overall"]["tp_seconds"], 0.5)
        self.assertEqual(serialized["timings_ms"]["total"], 6.0)

        loaded_through_legacy_api = legacy_load_voice_annotations(VOICE_FIXTURE)
        self.assertEqual(loaded_through_legacy_api, annotations)

    def test_legacy_voice_report_types_remain_compatible(self):
        annotations = load_voice_annotations(VOICE_FIXTURE)
        report = voice_evaluation.evaluate_voice(
            annotations,
            (
                voice_evaluation.VoiceBlockPrediction(0.0, 0.5, False),
                voice_evaluation.VoiceBlockPrediction(0.5, 1.0, False),
                voice_evaluation.VoiceBlockPrediction(1.0, 1.5, True),
                voice_evaluation.VoiceBlockPrediction(1.5, 2.0, False),
            ),
        )
        result = voice_evaluation.VoiceAudioEvaluation(
            report=report,
            audio=voice_evaluation.PcmWavMetadata(
                path=Path("demo.wav"),
                sha256="0" * 64,
                sample_rate=48_000,
                channels=2,
                sample_width_bytes=2,
                frame_count=96_000,
                duration_seconds=2.0,
            ),
            source=annotations.source,
            predictions=(),
            audio_read_decode_ms=0.0,
            analyzer_processing_ms=0.0,
            detector_processing_ms=0.0,
            total_processing_ms=0.0,
        )

        self.assertIsInstance(result, LegacyVoiceAudioEvaluation)
        self.assertIsInstance(result.audio, LegacyPcmWavMetadata)
        self.assertIsInstance(result.predictions, tuple)
        self.assertIsInstance(
            voice_evaluation.VoiceBlockPrediction(0.0, 1.0, False),
            LegacyVoiceBlockPrediction,
        )


if __name__ == "__main__":
    unittest.main()
