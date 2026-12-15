"""Lightweight, block-based kick detector (heuristic v0.3)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from engine.analyzer import AnalysisFrame


_FLATNESS_FLOAT32_TOLERANCE = 8.0 * (2.0**-23)


@dataclass(frozen=True)
class KickDetection:
    intensity: float
    confidence: float
    triggered: bool
    low_energy: float
    transient_score: float
    onset_score: float
    candidate: bool
    decay_score: float


@dataclass(frozen=True)
class _FrameInputs:
    rms: float
    peak: float
    centroid: float
    flatness: float
    flux_ratio: float
    sample_rate: float
    sub_bass: float
    bass: float


@dataclass(frozen=True)
class _Evidence:
    low_ratio: float
    low_proxy: float
    onset_score: float
    transient_score: float
    intensity: float
    confidence: float


@dataclass
class _PendingCandidate:
    evidence: _Evidence
    low_proxy: float
    blocks_waited: int = 0


class KickDetector:
    """
    Detect kick-like events from block-level onset, spectrum, and decay cues.

    AnalysisFrame does not contain the waveform or within-block envelopes, so
    attack and decay are estimated only from changes between consecutive
    blocks. Its ``low_energy`` result is a spectral power proportion, not a
    separate low-frequency RMS measurement. Confidence is heuristic, not a
    probability. Default gates (18% low-band share, a 4.5-point/25%-of-
    baseline rise, and a 12% low-envelope fall) are conservative starting
    points for normalized bands and 2048-sample blocks; they require LIVE
    comparison and are not calibrated against annotated ground truth.
    """

    def __init__(
        self,
        sample_rate: int = 48_000,
        block_size: int = 2048,
        baseline_time_seconds: float = 2.5,
        cooldown_ms: float = 120.0,
        minimum_low_energy: float = 0.18,
        minimum_onset: float = 0.045,
    ) -> None:
        values = (
            sample_rate,
            block_size,
            baseline_time_seconds,
            cooldown_ms,
            minimum_low_energy,
            minimum_onset,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Detector configuration must be finite.")
        if sample_rate <= 0 or block_size <= 0:
            raise ValueError("Invalid audio configuration.")
        if (
            baseline_time_seconds <= 0
            or cooldown_ms < 0
            or minimum_low_energy < 0
            or minimum_onset <= 0
        ):
            raise ValueError("Invalid detector thresholds.")

        self.default_dt = block_size / sample_rate
        self.baseline_time_seconds = baseline_time_seconds
        self.cooldown_seconds = cooldown_ms / 1000.0
        self.minimum_low_energy = minimum_low_energy
        self.minimum_onset = minimum_onset

        self._baseline: float | None = None
        self._previous_low_ratio: float | None = None
        self._previous_rms: float | None = None
        self._cooldown_remaining = 0.0
        self._pending: _PendingCandidate | None = None

    @staticmethod
    def _soft_scale(value: float, scale: float) -> float:
        """Map nonnegative evidence into [0, 1) without hard saturation."""
        return value / (value + scale) if value > 0.0 else 0.0

    @staticmethod
    def _read_evidence_inputs(frame: AnalysisFrame) -> _FrameInputs:
        try:
            scalars = (
                float(frame.rms),
                float(frame.peak),
                float(frame.spectral_centroid),
                float(frame.spectral_flatness),
                float(frame.positive_flux),
                float(frame.flux_ratio),
                float(frame.transient_indicator),
                float(frame.sample_rate),
            )
            bands = frame.band_energy
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid analysis frame.") from exc

        if not all(math.isfinite(value) for value in scalars):
            raise ValueError("Analysis frame contains non-finite values.")
        if not isinstance(bands, Mapping):
            raise ValueError("band_energy must be a mapping.")

        band_values: dict[str, float] = {}
        try:
            for name, value in bands.items():
                numeric_value = float(value)
                if (
                    not math.isfinite(numeric_value)
                    or numeric_value < 0.0
                    or numeric_value > 1.0
                ):
                    raise ValueError("Invalid band energy.")
                band_values[str(name)] = numeric_value
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid band energy.") from exc

        rms, peak, centroid, flatness, positive_flux, flux_ratio, transient, rate = scalars
        if not 0.0 <= flatness <= 1.0 + _FLATNESS_FLOAT32_TOLERANCE:
            raise ValueError("AnalysisFrame.spectral_flatness must be in [0, 1].")

        if (
            rms < 0.0
            or peak < 0.0
            or centroid < 0.0
            or positive_flux < 0.0
            or not 0.0 <= flux_ratio <= 1.0
            or not 0.0 <= transient <= 1.0
            or rate <= 0.0
        ):
            raise ValueError("Analysis frame contains out-of-range values.")

        # AudioPreprocessor computes flatness from float32 spectrum values;
        # accept only the measured rounding overshoot, then restore its
        # mathematical [0, 1] range before it is used as evidence.
        flatness = min(flatness, 1.0)

        return _FrameInputs(
            rms=rms,
            peak=peak,
            centroid=centroid,
            flatness=flatness,
            flux_ratio=flux_ratio,
            sample_rate=rate,
            sub_bass=band_values.get("sub_bass", 0.0),
            bass=band_values.get("bass", 0.0),
        )

    def _extract_evidence(
        self,
        inputs: _FrameInputs,
        low_ratio: float,
        low_attack: float,
        low_proxy: float,
        previous_low_proxy: float,
        attack_threshold: float,
        previous_rms: float,
    ) -> _Evidence:
        ratio_onset = self._soft_scale(
            low_attack,
            max(2.0 * attack_threshold, 1e-9),
        )
        proxy_attack = max(
            0.0,
            low_proxy - previous_low_proxy,
        ) / max(previous_low_proxy, 0.01)
        amplitude_onset = self._soft_scale(proxy_attack, 0.75)
        onset_score = 0.65 * ratio_onset + 0.35 * amplitude_onset

        low_support = self._soft_scale(low_ratio, 0.35)
        transient_score = self._soft_scale(inputs.flux_ratio, 0.12)
        centroid_support = max(0.0, 1.0 - inputs.centroid / 1500.0)
        spectral_support = (
            0.55 * low_support
            + 0.30 * centroid_support
            + 0.15 * (1.0 - inputs.flatness)
        )

        crest_factor = inputs.peak / max(inputs.rms, 1e-9)
        crest_support = self._soft_scale(max(0.0, crest_factor - 1.0), 2.0)

        relative_rms_attack = max(
            0.0,
            inputs.rms - previous_rms,
        ) / max(previous_rms, 0.01)
        rms_attack_support = self._soft_scale(relative_rms_attack, 0.75)
        rms_level = self._soft_scale(inputs.rms, 0.1)

        intensity = (
            0.35 * onset_score
            + 0.25 * low_support
            + 0.20 * rms_level
            + 0.20 * rms_attack_support
        )
        confidence = (
            0.25 * onset_score
            + 0.25 * low_support
            + 0.20 * transient_score
            + 0.20 * spectral_support
            + 0.10 * crest_support
        )
        return _Evidence(
            low_ratio=low_ratio,
            low_proxy=low_proxy,
            onset_score=onset_score,
            transient_score=transient_score,
            intensity=intensity,
            confidence=confidence,
        )

    def process(
        self,
        frame: AnalysisFrame,
        dt_seconds: float | None = None,
    ) -> KickDetection:
        dt = self.default_dt if dt_seconds is None else dt_seconds
        try:
            dt = float(dt)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("dt_seconds must be finite and positive.") from exc
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_seconds must be finite and positive.")

        inputs = self._read_evidence_inputs(frame)
        rms = inputs.rms

        # band_energy is a power proportion. Multiplying its square root by
        # broadband RMS gives an approximate low-band amplitude envelope;
        # it is not a separately measured low-frequency RMS.
        low_ratio = min(1.0, inputs.sub_bass + inputs.bass)
        low_proxy = rms * math.sqrt(low_ratio)
        if self._baseline is None:
            self._baseline = low_ratio
        if self._previous_low_ratio is None:
            self._previous_low_ratio = low_ratio
        if self._previous_rms is None:
            self._previous_rms = rms
        previous_low_proxy = (
            self._previous_rms * math.sqrt(self._previous_low_ratio)
        )

        baseline = self._baseline
        low_attack = max(0.0, low_ratio - self._previous_low_ratio)
        attack_threshold = max(
            self.minimum_onset,
            baseline * 0.25,
        )
        evidence = self._extract_evidence(
            inputs,
            low_ratio,
            low_attack,
            low_proxy,
            previous_low_proxy,
            attack_threshold,
            self._previous_rms,
        )
        candidate = (
            low_ratio >= self.minimum_low_energy
            and low_attack >= attack_threshold
            and (
                # Spectral centroid is supporting evidence, not a classifier;
                # broadband flux can support a kick with a higher centroid.
                inputs.centroid <= 500.0
                or evidence.transient_score >= 0.55
            )
        )

        self._cooldown_remaining = max(
            0.0,
            self._cooldown_remaining - dt,
        )

        triggered = False
        decay_score = 0.0
        result_evidence = evidence
        had_pending = self._pending is not None

        if self._pending is not None:
            pending = self._pending
            drop = pending.low_proxy - low_proxy
            required_drop = max(1e-5, pending.low_proxy * 0.12)
            if drop >= required_drop:
                decay_score = self._soft_scale(drop, required_drop)
                result_evidence = pending.evidence
                if self._cooldown_remaining <= 0.0:
                    triggered = True
                    self._cooldown_remaining = self.cooldown_seconds
                self._pending = None
            else:
                pending.blocks_waited += 1
                if pending.blocks_waited >= 3:
                    self._pending = None

        elif candidate and self._cooldown_remaining <= 0.0:
            self._pending = _PendingCandidate(
                evidence=evidence,
                low_proxy=low_proxy,
            )

        # Adapt only on non-candidate, non-pending blocks so transients do not
        # pull the reference level upward.
        if not candidate and not had_pending:
            alpha = 1.0 - math.exp(-dt / self.baseline_time_seconds)
            self._baseline += alpha * (low_ratio - self._baseline)

        self._previous_low_ratio = low_ratio
        self._previous_rms = rms

        is_reportable_candidate = candidate or had_pending
        return KickDetection(
            intensity=result_evidence.intensity if is_reportable_candidate else 0.0,
            confidence=(
                result_evidence.confidence
                if is_reportable_candidate
                else 0.0
            ),
            triggered=triggered,
            low_energy=result_evidence.low_ratio,
            transient_score=result_evidence.transient_score,
            onset_score=result_evidence.onset_score,
            candidate=candidate,
            decay_score=decay_score,
        )

    def reset(self) -> None:
        self._baseline = None
        self._previous_low_ratio = None
        self._previous_rms = None
        self._cooldown_remaining = 0.0
        self._pending = None
