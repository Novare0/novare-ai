"""Unit tests for audio preprocessing and queue behavior without hardware."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from audio.capture import AudioCapture
from audio.preprocessing import AudioPreprocessor
from config import AUDIO, PROCESSING


class TestAudioPreprocessor(unittest.TestCase):
    def setUp(self):
        self.preprocessor = AudioPreprocessor()
        self.addCleanup(self.preprocessor.reset)

    @staticmethod
    def make_block(samples):
        return np.repeat(
            np.asarray(samples, dtype=np.float32)[:, np.newaxis],
            AUDIO.channels,
            axis=1,
        )

    def test_mono_output_has_configured_block_length(self):
        block = np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)

        features = self.preprocessor.process(block)

        self.assertEqual(features.mono.shape, (AUDIO.block_size,))

    def test_spectrum_length_matches_real_fft(self):
        block = np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)

        features = self.preprocessor.process(block)

        expected_length = np.fft.rfft(np.zeros(AUDIO.block_size)).size
        self.assertEqual(features.spectrum.shape, (expected_length,))

    def test_silence_has_zero_rms_and_peak(self):
        block = np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)

        features = self.preprocessor.process(block)

        self.assertEqual(features.rms, 0.0)
        self.assertEqual(features.peak, 0.0)

    def test_sinusoid_has_positive_rms_and_coherent_centroid(self):
        bin_index = 24
        expected_frequency = bin_index * AUDIO.sample_rate / AUDIO.block_size
        sample_indices = np.arange(AUDIO.block_size, dtype=np.float32)
        signal = 0.5 * np.sin(
            2.0 * np.pi * bin_index * sample_indices / AUDIO.block_size
        )

        features = self.preprocessor.process(self.make_block(signal))

        self.assertGreater(features.rms, 0.0)
        self.assertAlmostEqual(
            features.spectral_centroid,
            expected_frequency,
            delta=AUDIO.sample_rate / AUDIO.block_size,
        )

    def test_first_block_has_zero_positive_flux(self):
        signal = np.ones(AUDIO.block_size, dtype=np.float32)

        features = self.preprocessor.process(self.make_block(signal))

        self.assertEqual(features.positive_flux, 0.0)

    def test_second_block_calculates_positive_spectral_flux(self):
        silence = np.zeros(AUDIO.block_size, dtype=np.float32)
        tone = np.sin(
            2.0
            * np.pi
            * 24
            * np.arange(AUDIO.block_size, dtype=np.float32)
            / AUDIO.block_size
        )

        first = self.preprocessor.process(self.make_block(silence))
        second = self.preprocessor.process(self.make_block(tone))

        self.assertEqual(first.positive_flux, 0.0)
        self.assertGreater(second.positive_flux, 0.0)

    def test_reset_clears_spectral_flux_history(self):
        silence = np.zeros(AUDIO.block_size, dtype=np.float32)
        tone = np.sin(
            2.0
            * np.pi
            * 24
            * np.arange(AUDIO.block_size, dtype=np.float32)
            / AUDIO.block_size
        )
        self.preprocessor.process(self.make_block(silence))
        changed_features = self.preprocessor.process(self.make_block(tone))
        self.assertGreater(changed_features.positive_flux, 0.0)

        self.preprocessor.reset()
        features_after_reset = self.preprocessor.process(self.make_block(tone))

        self.assertEqual(features_after_reset.positive_flux, 0.0)

    def test_invalid_block_dimensions_raise_value_error(self):
        invalid_blocks = (
            np.zeros(AUDIO.block_size, dtype=np.float32),
            np.zeros((AUDIO.block_size - 1, AUDIO.channels), dtype=np.float32),
        )

        for block in invalid_blocks:
            with self.subTest(shape=block.shape):
                with self.assertRaises(ValueError):
                    self.preprocessor.process(block)

    def test_incorrect_channel_count_raises_value_error(self):
        block = np.zeros(
            (AUDIO.block_size, AUDIO.channels + 1),
            dtype=np.float32,
        )

        with self.assertRaises(ValueError):
            self.preprocessor.process(block)

    def test_nan_and_infinite_samples_raise_value_error(self):
        for invalid_value in (np.nan, np.inf, -np.inf):
            block = np.zeros(
                (AUDIO.block_size, AUDIO.channels),
                dtype=np.float32,
            )
            block[0, 0] = invalid_value

            with self.subTest(value=invalid_value):
                with self.assertRaises(ValueError):
                    self.preprocessor.process(block)


class TestAudioCaptureQueue(unittest.TestCase):
    def make_capture(self):
        capture = AudioCapture()
        self.addCleanup(capture.stop)
        return capture

    def test_build_command_uses_current_audio_configuration(self):
        capture = self.make_capture()

        self.assertEqual(
            capture._build_command(),
            [
                "parec",
                f"--device={AUDIO.monitor_source}",
                f"--format={AUDIO.sample_format}",
                f"--rate={AUDIO.sample_rate}",
                f"--channels={AUDIO.channels}",
                f"--latency-msec={AUDIO.latency_ms}",
            ],
        )

    def test_published_block_can_be_retrieved_with_legacy_api(self):
        capture = self.make_capture()
        block = np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)

        capture._publish_block(block, 12.5)

        self.assertIs(capture.get_block(timeout=0.0), block)

    def test_timestamp_api_returns_block_and_original_timestamp(self):
        capture = self.make_capture()
        block = np.ones((AUDIO.block_size, AUDIO.channels), dtype=np.float32)
        timestamp = 123.456

        capture._publish_block(block, timestamp)

        result = capture.get_block_with_timestamp(timeout=0.0)

        self.assertIsNotNone(result)
        self.assertIs(result[0], block)
        self.assertEqual(result[1], timestamp)

    def test_get_block_returns_only_the_numpy_array(self):
        capture = self.make_capture()
        block = np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32)
        capture._publish_block(block, 10.0)

        result = capture.get_block(timeout=0.0)

        self.assertIsInstance(result, np.ndarray)
        self.assertIs(result, block)

    def test_full_queue_discards_oldest_block_and_counts_it(self):
        small_queue_config = replace(PROCESSING, max_audio_queue_blocks=2)
        with patch("audio.capture.PROCESSING", small_queue_config):
            capture = self.make_capture()

        blocks = [
            np.full(
                (AUDIO.block_size, AUDIO.channels),
                value,
                dtype=np.float32,
            )
            for value in (1.0, 2.0, 3.0)
        ]
        for index, block in enumerate(blocks):
            capture._publish_block(block, float(index))

        self.assertEqual(capture.dropped_blocks, 1)
        self.assertIs(capture.get_block(timeout=0.0), blocks[1])
        self.assertIs(capture.get_block(timeout=0.0), blocks[2])

    def test_clear_queue_removes_all_pending_blocks(self):
        capture = self.make_capture()
        for timestamp in (1.0, 2.0):
            capture._publish_block(
                np.zeros((AUDIO.block_size, AUDIO.channels), dtype=np.float32),
                timestamp,
            )

        capture._clear_queue()

        self.assertEqual(capture.queue_size, 0)
        self.assertIsNone(capture.get_block(timeout=0.0))

    def test_empty_queue_returns_none_after_timeout(self):
        capture = self.make_capture()

        self.assertIsNone(capture.get_block(timeout=0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)