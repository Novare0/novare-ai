import math

import pytest

from detectors.kick_v03 import KickDetector
from engine.analyzer import AnalysisFrame


def make_frame(
    low_ratio=0.04,
    *,
    rms=0.08,
    peak=0.16,
    centroid=120.0,
    flatness=0.08,
    flux=0.0,
):
    return AnalysisFrame(
        rms=rms,
        peak=peak,
        spectral_centroid=centroid,
        spectral_flatness=flatness,
        positive_flux=flux,
        flux_ratio=flux,
        band_energy={
            "sub_bass": low_ratio * 0.55,
            "bass": low_ratio * 0.45,
            "low_mid": (1.0 - low_ratio) * 0.35,
            "high_mid": (1.0 - low_ratio) * 0.40,
            "treble": (1.0 - low_ratio) * 0.25,
        },
        transient_indicator=flux,
        processing_time_ms=1.0,
        sample_rate=48_000,
    )


def warm_detector(detector, frame=None, blocks=8):
    for _ in range(blocks):
        detector.process(frame or make_frame())


def simulate_kick(detector):
    detector.process(
        make_frame(0.68, rms=0.42, peak=0.92, centroid=95, flux=0.8)
    )
    return detector.process(
        make_frame(0.36, rms=0.22, peak=0.42, centroid=105, flux=0.25)
    )


def test_silence_does_not_trigger():
    detector = KickDetector()
    silence = make_frame(0.0, rms=0.0, peak=0.0, centroid=0.0)

    results = [detector.process(silence) for _ in range(20)]

    assert not any(result.triggered for result in results)
    assert all(result.intensity == 0.0 for result in results)


def test_simulated_kick_requires_attack_and_decay():
    detector = KickDetector()
    warm_detector(detector)

    onset = detector.process(
        make_frame(0.68, rms=0.42, peak=0.92, centroid=95, flux=0.8)
    )
    decay = detector.process(
        make_frame(0.36, rms=0.22, peak=0.42, centroid=105, flux=0.25)
    )

    assert onset.candidate
    assert not onset.triggered
    assert decay.triggered
    assert 0.0 < decay.intensity < 1.0
    assert 0.0 < decay.confidence < 1.0
    assert decay.intensity != decay.confidence
    assert decay.decay_score > 0.0


def test_spectral_ratio_fall_without_energy_proxy_decay_is_rejected():
    detector = KickDetector()
    warm_detector(detector)
    onset = detector.process(
        make_frame(0.68, rms=0.42, peak=0.92, centroid=95, flux=0.8)
    )
    assert onset.candidate

    results = [
        detector.process(
            make_frame(0.36, rms=0.60, peak=0.95, centroid=105, flux=0.2)
        )
        for _ in range(3)
    ]

    assert not any(result.triggered for result in results)


def test_sustained_low_energy_does_not_retrigger():
    detector = KickDetector()
    warm_detector(detector, make_frame(0.42, rms=0.18, peak=0.35))

    results = [
        detector.process(make_frame(0.42, rms=0.18, peak=0.35))
        for _ in range(30)
    ]

    assert not any(result.triggered for result in results)


def test_gradual_bass_increase_does_not_create_candidates():
    detector = KickDetector()
    warm_detector(detector)

    results = []
    for index in range(1, 13):
        low_ratio = 0.04 + index * 0.025
        results.append(
            detector.process(
                make_frame(low_ratio, rms=0.08 + index * 0.005, peak=0.18)
            )
        )

    assert not any(result.candidate for result in results)
    assert not any(result.triggered for result in results)


def test_high_frequency_transient_without_bass_is_rejected():
    detector = KickDetector()
    warm_detector(detector)

    result = detector.process(
        make_frame(
            0.04,
            rms=0.42,
            peak=0.95,
            centroid=6200.0,
            flatness=0.75,
            flux=0.95,
        )
    )

    assert not result.candidate
    assert not result.triggered


def test_broad_volume_change_with_unchanged_spectrum_is_rejected():
    detector = KickDetector()
    warm_detector(detector, make_frame(0.38, rms=0.06, peak=0.12))

    result = detector.process(
        make_frame(0.38, rms=0.75, peak=0.99, flux=0.9)
    )

    assert not result.candidate
    assert not result.triggered


def test_cooldown_suppresses_duplicate_and_detector_recovers():
    detector = KickDetector()
    warm_detector(detector)

    first = simulate_kick(detector)
    assert first.triggered

    duplicate = simulate_kick(detector)
    assert not duplicate.triggered

    for _ in range(5):
        detector.process(make_frame())

    recovered = simulate_kick(detector)
    assert recovered.triggered


def test_reset_clears_temporal_state():
    detector = KickDetector()
    warm_detector(detector)
    detector.process(
        make_frame(0.68, rms=0.42, peak=0.92, centroid=95, flux=0.8)
    )

    detector.reset()
    warm_detector(detector)

    assert simulate_kick(detector).triggered


@pytest.mark.parametrize("dt", [0.0, -0.01, math.nan, math.inf, -math.inf])
def test_invalid_dt_is_rejected(dt):
    with pytest.raises(ValueError):
        KickDetector().process(make_frame(), dt_seconds=dt)


@pytest.mark.parametrize(
    "changes",
    [
        {"rms": math.nan},
        {"peak": math.inf},
        {"spectral_centroid": math.inf},
        {"spectral_flatness": math.nan},
        {"positive_flux": math.inf},
        {"flux_ratio": math.nan},
        {"transient_indicator": math.inf},
        {"sample_rate": math.nan},
    ],
)
def test_non_finite_frame_scalars_are_rejected(changes):
    frame = make_frame()
    for name, value in changes.items():
        setattr(frame, name, value)

    with pytest.raises(ValueError):
        KickDetector().process(frame)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_band_energy_is_rejected(value):
    frame = make_frame()
    frame.band_energy["sub_bass"] = value

    with pytest.raises(ValueError):
        KickDetector().process(frame)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_out_of_range_band_energy_is_rejected(value):
    frame = make_frame()
    frame.band_energy["sub_bass"] = value

    with pytest.raises(ValueError):
        KickDetector().process(frame)


def test_float32_spectral_flatness_rounding_is_accepted():
    # AudioAnalyzer produces this value for silence on this float32 path.
    frame = make_frame(flatness=1.0000007152557373)

    result = KickDetector().process(frame)

    assert not result.triggered


@pytest.mark.parametrize("value", [-0.001, 1.00001])
def test_materially_invalid_spectral_flatness_is_still_rejected(value):
    frame = make_frame(flatness=value)

    with pytest.raises(ValueError, match="spectral_flatness"):
        KickDetector().process(frame)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
