"""
NOVARE AI 0.1.0
Central Audio Analyzer

Combina preprocessing y características espectrales.
No clasifica instrumentos ni controla hardware.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from audio.preprocessing import AudioPreprocessor, AudioFeatures


# Regiones espectrales auxiliares.
# No representan instrumentos ni activan LEDs directamente.

FREQUENCY_REGIONS = {
    "sub_bass": (20, 60),
    "bass": (60, 250),
    "low_mid": (250, 1000),
    "high_mid": (1000, 4000),
    "treble": (4000, 12000),
}


@dataclass
class AnalysisFrame:
    rms: float
    peak: float

    spectral_centroid: float
    spectral_flatness: float
    positive_flux: float
    flux_ratio: float

    band_energy: dict[str, float]

    transient_indicator: float
    processing_time_ms: float

    sample_rate: int


class AudioAnalyzer:
    """Analizador central de bloques de audio."""

    def __init__(self):
        self.preprocessor = AudioPreprocessor()
        self.last_frame = None

    def _calculate_band_energy(
        self,
        features: AudioFeatures,
    ) -> dict[str, float]:
        """
        Calcula la proporción de energía espectral
        correspondiente a cada región de frecuencia.
        """

        spectrum = features.spectrum
        frequencies = features.frequencies

        power = spectrum ** 2
        total_power = float(np.sum(power))

        results = {}

        for name, (low, high) in FREQUENCY_REGIONS.items():

            mask = (
                (frequencies >= low)
                & (frequencies < high)
            )

            region_power = float(np.sum(power[mask]))

            if total_power > 1e-12:
                ratio = region_power / total_power
            else:
                ratio = 0.0

            results[name] = float(
                np.clip(ratio, 0.0, 1.0)
            )

        return results

    def analyze(self, block: np.ndarray) -> AnalysisFrame:
        """
        Analiza un bloque estéreo.

        Devuelve un AnalysisFrame con características
        listas para los detectores.
        """

        start_time = perf_counter()

        features = self.preprocessor.process(block)

        band_energy = self._calculate_band_energy(features)

        # Normalización relativa del cambio espectral.
        # Evita depender únicamente de la amplitud absoluta.
        spectrum_level = float(
            np.linalg.norm(features.spectrum)
        )

        flux_ratio = (
            features.positive_flux / (spectrum_level + 1e-10)
        )

        flux_ratio = float(
            np.clip(flux_ratio, 0.0, 1.0)
        )

        # Indicador continuo, no una clasificación de kick.
        transient_indicator = flux_ratio

        processing_time = (
            perf_counter() - start_time
        ) * 1000.0

        frame = AnalysisFrame(
            rms=features.rms,
            peak=features.peak,

            spectral_centroid=features.spectral_centroid,
            spectral_flatness=features.spectral_flatness,
            positive_flux=features.positive_flux,
            flux_ratio=flux_ratio,

            band_energy=band_energy,

            transient_indicator=transient_indicator,
            processing_time_ms=processing_time,

            sample_rate=features.sample_rate,
        )

        self.last_frame = frame

        return frame

    def reset(self):
        """Reinicia el historial del analizador."""

        self.preprocessor.reset()
        self.last_frame = None
