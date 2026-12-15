
from engine.analyzer import AnalysisFrame
from detectors.kick import KickDetector


def make_frame(sub_bass, bass, transient=0.0):
    return AnalysisFrame(
        rms=0.2,
        peak=0.5,
        spectral_centroid=120.0,
        spectral_flatness=0.1,
        positive_flux=10.0,
        flux_ratio=transient,
        band_energy={
            "sub_bass": sub_bass,
            "bass": bass,
            "low_mid": 0.05,
            "high_mid": 0.05,
            "treble": 0.02,
        },
        transient_indicator=transient,
        processing_time_ms=1.0,
        sample_rate=48_000,
    )


def test_kick_detector():
    detector = KickDetector()

    # Quiet background.
    quiet = make_frame(0.01, 0.01)

    for _ in range(10):
        detector.process(quiet)

    # First kick-like onset.
    kick = detector.process(
        make_frame(0.45, 0.35, 0.8)
    )

    assert kick.triggered
    assert kick.intensity > 0.0

    # Sustained energy must not generate another event.
    def test_kick_detector():
        detector = KickDetector()

    quiet = make_frame(.01, .01)

    for _ in range(10):
            detector.process(quiet)

    # Primer evento.
    kick = detector.process(make_frame(.45, .35, .8))
    assert kick.triggered
    assert kick.intensity > 0

    # Energía sostenida: no debe producir otro evento.
    sustained = detector.process(make_frame(.45, .35, .8))
    assert not sustained.triggered

    # Prueba independiente del cooldown.
    cooldown_detector = KickDetector()

    for _ in range(10):
        cooldown_detector.process(quiet)

    first = cooldown_detector.process(make_frame(.45, .35, .8))
    assert first.triggered

    cooldown_detector.process(quiet)

    second = cooldown_detector.process(make_frame(.45, .35, .8))
    assert not second.triggered

    # Tras esperar, debe poder detectar otro evento.
    for _ in range(8):
        cooldown_detector.process(quiet)

    next_kick = cooldown_detector.process(make_frame(.45, .35, .8))
    assert next_kick.triggered

    print("KICK DETECTOR V0.2 TEST PASSED")
    print("First event:", kick.triggered)
    print("Sustained energy:", sustained.triggered)
    print("Cooldown suppression:", second.triggered)
    print("Next event:", next_kick.triggered)


if __name__ == "__main__":
    test_kick_detector()
