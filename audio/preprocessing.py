"""
NOVARE AI 0.1.0
Audio Preprocessing Engine
"""

from dataclasses import dataclass

import numpy as np

from config import AUDIO


@dataclass
class AudioFeatures:
    mono: np.ndarray
    spectrum: np.ndarray
    frequencies: np.ndarray
    rms: float
    peak: float
    spectral_centroid: float
    spectral_flatness: float
    positive_flux: float
    sample_rate: int


class AudioPreprocessor:

    def __init__(self):
        self.sample_rate = AUDIO.sample_rate
        self.block_size = AUDIO.block_size

        self.window = np.hanning(self.block_size).astype(
            np.float32
        )

        self.frequencies = np.fft.rfftfreq(
            self.block_size,
            d=1.0 / self.sample_rate,
        )

        self.previous_spectrum = None
        self.epsilon = 1e-10

    def process(self, block: np.ndarray) -> AudioFeatures:
        """
        Procesa un bloque estéreo.

        Entrada:
            (block_size, channels)

        Salida:
            AudioFeatures
        """

        block = np.asarray(block, dtype=np.float32)

        if block.ndim != 2:
            raise ValueError("Audio block must be two-dimensional.")

        if block.shape[0] != self.block_size:
            raise ValueError("Unexpected audio block size.")

        if block.shape[1] != AUDIO.channels:
            raise ValueError("Unexpected channel count.")

        if not np.isfinite(block).all():
            raise ValueError("Audio block contains invalid values.")

        # Stereo -> mono
        mono = np.mean(block, axis=1, dtype=np.float32)

        # Basic amplitude features
        rms = float(np.sqrt(np.mean(mono ** 2)))
        peak = float(np.max(np.abs(mono)))

        # Hann window reduces spectral leakage
        windowed = mono * self.window

        # Real FFT
        fft_result = np.fft.rfft(windowed)

        magnitude = np.abs(fft_result).astype(
            np.float32
        )

        # Spectral centroid
        magnitude_sum = float(np.sum(magnitude))

        if magnitude_sum > self.epsilon:
            centroid = float(
                np.sum(self.frequencies * magnitude)
                / magnitude_sum
            )
        else:
            centroid = 0.0

        # Spectral flatness
        safe_magnitude = magnitude + self.epsilon

        geometric_mean = np.exp(
            np.mean(np.log(safe_magnitude))
        )

        arithmetic_mean = np.mean(safe_magnitude)

        flatness = float(
            geometric_mean / arithmetic_mean
        )

        # Positive spectral flux
        if self.previous_spectrum is None:
            positive_flux = 0.0
        else:
            difference = magnitude - self.previous_spectrum

            positive_flux = float(
                np.sqrt(
                    np.sum(np.maximum(difference, 0.0) ** 2)
                )
            )

        self.previous_spectrum = magnitude.copy()

        return AudioFeatures(
            mono=mono,
            spectrum=magnitude,
            frequencies=self.frequencies,
            rms=rms,
            peak=peak,
            spectral_centroid=centroid,
            spectral_flatness=flatness,
            positive_flux=positive_flux,
            sample_rate=self.sample_rate,
        )

    def reset(self):
        """Reinicia el historial espectral."""

        self.previous_spectrum = None
