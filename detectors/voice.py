"""Heuristic vocal-like activity detector for NOVARE AnalysisFrame objects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from config import AUDIO
from engine.analyzer import AnalysisFrame
from engine.smoothing import AttackReleaseSmoother


_FLOAT32_TOLERANCE = 8.0 * (2.0**-23)
_ENERGY_REFERENCE_RMS = 0.04
_MID_BAND_REFERENCE = 0.25
_ACTIVITY_THRESHOLD = 0.25
_RELEASE_THRESHOLD = 0.12
_REQUIRED_SUPPORT_BLOCKS = 2
_CONFIDENCE_SUPPORT_BLOCKS = 3


@dataclass(frozen=True)
class VoiceDetection:
    """Block-level heuristic output; confidence is not a probability."""

    active: bool
    intensity: float
    confidence: float


@dataclass(frozen=True)
class _FrameEvidence:
    rms: float
    flatness: float
    flux_ratio: float
    low_mid: float
    high_mid: float


class VoiceDetector:
    """
    Estimate sustained, tonal mid-band activity that can be voice-like.

    AnalysisFrame has no waveform, pitch track, harmonicity, or formants.
    Therefore this detector cannot reliably identify singing or distinguish
    it from harmonic instruments. Its output is a lightweight heuristic.
    """

    def __init__(self) -> None:
        self.default_dt = AUDIO.block_size / AUDIO.sample_rate
        self._smoother = AttackReleaseSmoother(
            attack_ms=55.0,
            release_ms=180.0,
            sample_rate=AUDIO.sample_rate,
            block_size=AUDIO.block_size,
        )
        self._support_blocks = 0
        self._release_blocks = 0
        self._active = False

    @staticmethod
    def _finite_value(value: object, name: str) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number.") from exc
        if not math.isfinite(result):
            raise ValueError(f"{name} must be a finite number.")
        return result

    @classmethod
    def _read_evidence(cls, frame: AnalysisFrame) -> _FrameEvidence:
        if not isinstance(frame, AnalysisFrame):
            raise ValueError("frame must be an AnalysisFrame.")

        values = {
            name: cls._finite_value(getattr(frame, name), name)
            for name in (
                "rms",
                "peak",
                "spectral_centroid",
                "spectral_flatness",
                "positive_flux",
                "flux_ratio",
                "transient_indicator",
                "processing_time_ms",
                "sample_rate",
            )
        }

        if values["sample_rate"] <= 0.0:
            raise ValueError("sample_rate must be positive.")
        if values["rms"] < 0.0 or values["peak"] < 0.0:
            raise ValueError("rms and peak must be nonnegative.")
        if values["positive_flux"] < 0.0:
            raise ValueError("positive_flux must be nonnegative.")
        if values["processing_time_ms"] < 0.0:
            raise ValueError("processing_time_ms must be nonnegative.")
        if not 0.0 <= values["spectral_centroid"] <= values["sample_rate"] / 2.0:
            raise ValueError("spectral_centroid is outside the Nyquist range.")
        if not -_FLOAT32_TOLERANCE <= values["spectral_flatness"] <= (
            1.0 + _FLOAT32_TOLERANCE
        ):
            raise ValueError("spectral_flatness must be between zero and one.")
        if not -_FLOAT32_TOLERANCE <= values["flux_ratio"] <= (
            1.0 + _FLOAT32_TOLERANCE
        ):
            raise ValueError("flux_ratio must be between zero and one.")
        if not -_FLOAT32_TOLERANCE <= values["transient_indicator"] <= (
            1.0 + _FLOAT32_TOLERANCE
        ):
            raise ValueError("transient_indicator must be between zero and one.")

        bands = frame.band_energy
        if not isinstance(bands, Mapping):
            raise ValueError("band_energy must be a mapping.")

        checked_bands: dict[str, float] = {}
        for name, value in bands.items():
            ratio = cls._finite_value(value, f"band_energy[{name!r}]")
            if not -_FLOAT32_TOLERANCE <= ratio <= 1.0 + _FLOAT32_TOLERANCE:
                raise ValueError(f"band_energy[{name!r}] must be between zero and one.")
            checked_bands[name] = min(1.0, max(0.0, ratio))

        if "low_mid" not in checked_bands or "high_mid" not in checked_bands:
            raise ValueError("band_energy requires low_mid and high_mid.")

        return _FrameEvidence(
            rms=values["rms"],
            flatness=min(1.0, max(0.0, values["spectral_flatness"])),
            flux_ratio=min(1.0, max(0.0, values["flux_ratio"])),
            low_mid=checked_bands["low_mid"],
            high_mid=checked_bands["high_mid"],
        )

    def process(
        self,
        frame: AnalysisFrame,
        dt_seconds: float | None = None,
    ) -> VoiceDetection:
        """Return smoothed vocal-like intensity, heuristic confidence, and state."""
        evidence = self._read_evidence(frame)
        dt = (
            self.default_dt
            if dt_seconds is None
            else self._finite_value(dt_seconds, "dt_seconds")
        )
        if dt <= 0.0:
            raise ValueError("dt_seconds must be positive.")

        mid_energy = evidence.low_mid + evidence.high_mid
        mid_presence = min(1.0, mid_energy / _MID_BAND_REFERENCE)
        band_balance = (
            2.0
            * math.sqrt(evidence.low_mid * evidence.high_mid)
            / (mid_energy + 1e-12)
        )
        energy_presence = min(1.0, evidence.rms / _ENERGY_REFERENCE_RMS)
        tonal_support = 1.0 - evidence.flatness
        transient_support = 1.0 - 0.5 * min(
            1.0,
            evidence.flux_ratio / 0.5,
        )

        activity_evidence = min(
            1.0,
            max(
                0.0,
                energy_presence
                * mid_presence
                * band_balance
                * tonal_support
                * transient_support,
            ),
        )
        intensity = float(self._smoother.process(activity_evidence, dt))

        if activity_evidence >= _ACTIVITY_THRESHOLD:
            self._support_blocks += 1
        else:
            self._support_blocks = 0

        if self._active:
            if activity_evidence < _RELEASE_THRESHOLD:
                self._release_blocks += 1
                if self._release_blocks >= _REQUIRED_SUPPORT_BLOCKS:
                    self._active = False
                    self._release_blocks = 0
            else:
                self._release_blocks = 0
        elif (
            self._support_blocks >= _REQUIRED_SUPPORT_BLOCKS
            and intensity >= _ACTIVITY_THRESHOLD
        ):
            self._active = True

        persistence = min(
            1.0,
            self._support_blocks / _CONFIDENCE_SUPPORT_BLOCKS,
        )
        feature_agreement = (
            energy_presence
            * math.sqrt(mid_presence * band_balance)
            * tonal_support
            * transient_support
        )
        confidence = min(1.0, max(0.0, feature_agreement * persistence))

        return VoiceDetection(
            active=self._active,
            intensity=min(1.0, max(0.0, intensity)),
            confidence=confidence,
        )

    def reset(self) -> None:
        """Clear smoothed activity and temporal state."""
        self._smoother.reset()
        self._support_blocks = 0
        self._release_blocks = 0
        self._active = False