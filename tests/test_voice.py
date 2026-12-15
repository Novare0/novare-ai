"""Synthetic, non-reference tests for the heuristic voice detector."""

from dataclasses import replace
import unittest

import numpy as np

from config import AUDIO
from detectors.voice import VoiceDetector
from engine.analyzer import AnalysisFrame, AudioAnalyzer


def harmonic_block(
    amplitude: float = 0.5,
    block_index: int = 0,
) -> np.ndarray:
    sample_indices = (
        block_index * AUDIO.block_size
        + np.arange(AUDIO.block_size, dtype=np.float64)
    )
    time_seconds = sample_indices / AUDIO.sample_rate
    harmonics = range(1, 22)
    normalization = sum(1.0 / harmonic for harmonic in harmonics)
    mono = sum(
        np.sin(2.0 * np.pi * 150.0 * harmonic * time_seconds) / harmonic
        for harmonic in harmonics
    )
    mono = (amplitude * mono / normalization).astype(np.float32)
    return np.repeat(mono[:, np.newaxis], AUDIO.channels, axis=1)


def analyze_block(block: np.ndarray) -> AnalysisFrame:
    return AudioAnalyzer().analyze(block)


class TestVoiceDetector(unittest.TestCase):
    def test_silence_stays_inactive_with_zero_output(self):
        detector = VoiceDetector()
        silence = analyze_block(
            np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)
        )

        results = [detector.process(silence) for _ in range(8)]

        self.assertFalse(any(result.active for result in results))
        self.assertTrue(all(result.intensity == 0.0 for result in results))
        self.assertTrue(all(result.confidence == 0.0 for result in results))

    def test_broadband_background_noise_does_not_activate_detector(self):
        detector = VoiceDetector()
        analyzer = AudioAnalyzer()
        random = np.random.default_rng(2026)
        results = []

        for _ in range(12):
            mono = random.normal(0.0, 0.04, AUDIO.block_size).astype(np.float32)
            block = np.repeat(mono[:, np.newaxis], AUDIO.channels, axis=1)
            results.append(detector.process(analyzer.analyze(block)))

        self.assertFalse(any(result.active for result in results))
        self.assertLess(results[-1].confidence, 0.2)

    def test_synthetic_vocal_like_harmonic_signal_activates(self):
        detector = VoiceDetector()
        analyzer = AudioAnalyzer()
        results = []

        for block_index in range(5):
            amplitude = 0.45 + 0.04 * np.sin(block_index * 0.7)
            frame = analyzer.analyze(harmonic_block(amplitude, block_index))
            results.append(detector.process(frame))

        self.assertFalse(results[0].active)
        self.assertTrue(results[-1].active)
        self.assertGreater(results[-1].intensity, 0.25)
        self.assertGreater(results[-1].confidence, 0.0)

    def test_simple_instrumental_tone_does_not_activate(self):
        detector = VoiceDetector()
        analyzer = AudioAnalyzer()
        sample_indices = np.arange(AUDIO.block_size, dtype=np.float64)
        results = []

        for block_index in range(8):
            time_seconds = (
                block_index * AUDIO.block_size + sample_indices
            ) / AUDIO.sample_rate
            mono = (0.4 * np.sin(2.0 * np.pi * 440.0 * time_seconds)).astype(
                np.float32
            )
            block = np.repeat(mono[:, np.newaxis], AUDIO.channels, axis=1)
            results.append(detector.process(analyzer.analyze(block)))

        self.assertFalse(any(result.active for result in results))

    def test_harmonic_structure_supports_vocal_like_activity(self):
        detector = VoiceDetector()
        frame = analyze_block(harmonic_block())

        first = detector.process(frame)
        second = detector.process(frame)

        self.assertFalse(first.active)
        self.assertTrue(second.active)
        self.assertGreater(second.confidence, first.confidence)

    def test_intensity_increases_when_harmonic_signal_level_increases(self):
        detector = VoiceDetector()
        analyzer = AudioAnalyzer()

        low_level_result = None
        for block_index in range(5):
            frame = analyzer.analyze(harmonic_block(0.05, block_index))
            low_level_result = detector.process(frame)

        high_level_result = None
        for block_index in range(5, 11):
            frame = analyzer.analyze(harmonic_block(0.5, block_index))
            high_level_result = detector.process(frame)

        self.assertIsNotNone(low_level_result)
        self.assertIsNotNone(high_level_result)
        self.assertGreater(high_level_result.intensity, low_level_result.intensity)

    def test_detection_requires_persistence_and_releases_after_silence(self):
        detector = VoiceDetector()
        voice_like = analyze_block(harmonic_block())
        silence = analyze_block(
            np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)
        )

        first = detector.process(voice_like)
        second = detector.process(voice_like)
        third = detector.process(voice_like)

        self.assertFalse(first.active)
        self.assertTrue(second.active)
        self.assertTrue(third.active)
        self.assertTrue(detector.process(silence).active)
        self.assertFalse(detector.process(silence).active)

    def test_reset_clears_smoothing_and_detection_history(self):
        detector = VoiceDetector()
        voice_like = analyze_block(harmonic_block())
        detector.process(voice_like)
        self.assertTrue(detector.process(voice_like).active)

        detector.reset()
        after_reset = detector.process(voice_like)

        self.assertFalse(after_reset.active)
        self.assertGreater(after_reset.intensity, 0.0)
        self.assertLess(after_reset.confidence, 0.5)

    def test_non_finite_frame_values_are_rejected(self):
        valid = analyze_block(harmonic_block())
        invalid_frames = (
            replace(valid, rms=float("nan")),
            replace(valid, peak=float("inf")),
            replace(valid, spectral_centroid=float("-inf")),
            replace(valid, spectral_flatness=float("nan")),
            replace(valid, positive_flux=float("inf")),
            replace(valid, flux_ratio=float("nan")),
            replace(valid, transient_indicator=float("inf")),
            replace(valid, processing_time_ms=float("nan")),
            replace(valid, sample_rate=float("inf")),
            replace(valid, band_energy={**valid.band_energy, "low_mid": float("nan")}),
        )

        for frame in invalid_frames:
            with self.subTest(frame=frame):
                with self.assertRaises(ValueError):
                    VoiceDetector().process(frame)

    def test_invalid_inputs_and_timing_are_rejected(self):
        valid = analyze_block(harmonic_block())

        with self.assertRaises(ValueError):
            VoiceDetector().process(None)

        for dt_seconds in (0.0, -0.1, float("nan"), float("inf")):
            with self.subTest(dt_seconds=dt_seconds):
                with self.assertRaises(ValueError):
                    VoiceDetector().process(valid, dt_seconds=dt_seconds)

        invalid_frames = (
            replace(valid, rms=-0.1),
            replace(valid, spectral_flatness=1.1),
            replace(valid, band_energy={**valid.band_energy, "high_mid": -0.1}),
            replace(valid, band_energy={"low_mid": 0.5}),
            replace(valid, sample_rate=0),
        )
        for frame in invalid_frames:
            with self.subTest(frame=frame):
                with self.assertRaises(ValueError):
                    VoiceDetector().process(frame)

    def test_intensity_and_confidence_always_remain_bounded(self):
        detector = VoiceDetector()
        analyzer = AudioAnalyzer()
        levels = (0.0, 0.01, 0.05, 0.2, 0.5, 1.5)

        for block_index, level in enumerate(levels):
            frame = analyzer.analyze(harmonic_block(level, block_index))
            result = detector.process(frame)

            with self.subTest(level=level):
                self.assertTrue(np.isfinite(result.intensity))
                self.assertTrue(np.isfinite(result.confidence))
                self.assertGreaterEqual(result.intensity, 0.0)
                self.assertLessEqual(result.intensity, 1.0)
                self.assertGreaterEqual(result.confidence, 0.0)
                self.assertLessEqual(result.confidence, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
