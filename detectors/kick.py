"""NOVARE AI - Kick detector v0.2."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class KickDetection:
    intensity: float
    confidence: float
    triggered: bool
    low_energy: float
    transient_score: float
    onset_score: float


class KickDetector:
    """
    Lightweight onset-based kick detector.

    Uses low-frequency energy changes and temporal validation.
    This is a heuristic detector, not a trained instrument classifier.
    """

    def __init__(
        self,
        sample_rate: int = 48_000,
        block_size: int = 2048,
        baseline_time_seconds: float = 1.5,
        cooldown_ms: float = 120.0,
        minimum_low_energy: float = 0.10,
        minimum_onset: float = 0.035,
    ) -> None:
        if sample_rate <= 0 or block_size <= 0:
            raise ValueError("Invalid audio configuration.")

        if baseline_time_seconds <= 0 or cooldown_ms < 0:
            raise ValueError("Invalid timing configuration.")

        self.default_dt = block_size / sample_rate
        self.baseline_time_seconds = baseline_time_seconds
        self.cooldown_seconds = cooldown_ms / 1000.0
        self.minimum_low_energy = minimum_low_energy
        self.minimum_onset = minimum_onset

        self._baseline: float | None = None
        self._previous_low_energy: float | None = None
        self._cooldown_remaining = 0.0

    @staticmethod
    def _clip(value: float) -> float:
        return float(np.clip(value, 0.0, 1.0))

    def process(
        self,
        frame,
        dt_seconds: float | None = None,
    ) -> KickDetection:

        dt = self.default_dt if dt_seconds is None else dt_seconds

        if dt <= 0:
            raise ValueError("dt_seconds must be positive.")

        bands = frame.band_energy

        sub_bass = max(0.0, float(bands.get("sub_bass", 0.0)))
        bass = max(0.0, float(bands.get("bass", 0.0)))

        low_energy = (0.65 * sub_bass) + (0.35 * bass)

        if not np.isfinite(low_energy):
            raise ValueError("Invalid low-frequency energy.")

        if self._baseline is None:
            self._baseline = low_energy

        if self._previous_low_energy is None:
            self._previous_low_energy = low_energy

        # Measure only the increase from the previous block.
        low_increase = max(
            0.0,
            low_energy - self._previous_low_energy,
        )

        baseline = max(self._baseline, 0.01)

        # Require a meaningful increase, relative to the recent baseline.
        onset_threshold = max(
            self.minimum_onset,
            baseline * 0.20,
        )

        onset_score = self._clip(
            low_increase / max(onset_threshold * 2.0, 1e-6)
        )

        low_presence = self._clip(
            low_energy / max(self.minimum_low_energy * 2.0, 1e-6)
        )

        # The global spectral flux is only supporting evidence.
        # It is deliberately not treated as a kick classification.
        transient_value = max(
            0.0,
            float(frame.transient_indicator),
        )

        if not np.isfinite(transient_value):
            raise ValueError("Invalid transient indicator.")

        transient_score = self._clip(transient_value)

        # A candidate requires both low-frequency presence and a new onset.
        candidate = (
            low_energy >= self.minimum_low_energy
            and low_increase >= onset_threshold
        )

        # One event per cooldown interval.
        triggered = (
            candidate
            and self._cooldown_remaining <= 0.0
        )

        # Confidence is a heuristic evidence score, not a probability.
        intensity = self._clip(
            0.70 * onset_score
            + 0.30 * low_presence
        )

        if not candidate:
            intensity *= 0.25

        if triggered:
            self._cooldown_remaining = self.cooldown_seconds

        self._cooldown_remaining = max(
            0.0,
            self._cooldown_remaining - dt,
        )

        # Slowly adapt to the changing background.
        alpha = 1.0 - np.exp(
            -dt / self.baseline_time_seconds
        )

        self._baseline += alpha * (
            low_energy - self._baseline
        )

        self._previous_low_energy = low_energy

        return KickDetection(
            intensity=intensity,
            confidence=intensity,
            triggered=triggered,
            low_energy=low_energy,
            transient_score=transient_score,
            onset_score=onset_score,
        )

    def reset(self) -> None:
        self._baseline = None
        self._previous_low_energy = None
        self._cooldown_remaining = 0.0
