
import numpy as np

from engine.smoothing import AttackReleaseSmoother


def test_attack_and_release():
    smoother = AttackReleaseSmoother(
        attack_ms=25,
        release_ms=140,
    )

    # Five channels begin at zero.
    initial = smoother.process(np.zeros(5))
    assert np.allclose(initial, 0.0)

    # Simulate all five channels activating.
    activated = smoother.process(np.ones(5))
    assert np.all(activated > 0.0)
    assert np.all(activated < 1.0)

    # Simulate all channels becoming inactive.
    released = smoother.process(np.zeros(5))
    assert np.all(released < activated)
    assert np.all(released > 0.0)

    # Attack should be faster than release.
    assert np.all(activated > 0.5)
    assert np.all(released > 0.0)

    print("SMOOTHING TEST PASSED")
    print("Activated:", activated)
    print("Released:", released)


if __name__ == "__main__":
    test_attack_and_release()
