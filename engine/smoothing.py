"""Temporal smoothing for NOVARE AI detector outputs."""

from __future__ import annotations

import numpy as np


class AttackReleaseSmoother:
    """
    Smooths scalar or vector values using separate attack and release times.

    Faster attack: reacts quickly when a signal increases.
    Slower release: fades more gradually when a signal decreases.
    """

    def __init__(
        self,
        attack_ms: float = 25.0,
        release_ms: float = 140.0,
        sample_rate: int = 48_000,
        block_size: int = 2048,
        value_range: tuple[float, float] | None = (0.0, 1.0),
    ) -> None:
        if attack_ms <= 0 or release_ms <= 0:
            raise ValueError("Attack and release times must be positive.")

        if sample_rate <= 0 or block_size <= 0:
            raise ValueError("Sample rate and block size must be positive.")

        self.attack_seconds = attack_ms / 1000.0
        self.release_seconds = release_ms / 1000.0
        self.default_dt = block_size / sample_rate
        self.value_range = value_range

        self._state: np.ndarray | None = None

    @staticmethod
    def _alpha(dt: float, time_constant: float) -> float:
        return 1.0 - np.exp(-dt / time_constant)

    def process(
        self,
        values: float | np.ndarray,
        dt_seconds: float | None = None,
    ) -> float | np.ndarray:
        """Process a new scalar or vector of detector values."""

        dt = self.default_dt if dt_seconds is None else dt_seconds

        if dt <= 0:
            raise ValueError("dt_seconds must be positive.")

        target = np.asarray(values, dtype=np.float64)

        if not np.all(np.isfinite(target)):
            raise ValueError("Input contains NaN or infinite values.")

        if self.value_range is not None:
            low, high = self.value_range
            if low >= high:
                raise ValueError("Invalid value_range.")
            target = np.clip(target, low, high)

        if self._state is None:
            self._state = target.copy()
        else:
            if self._state.shape != target.shape:
                raise ValueError(
                    "Input shape changed. Call reset() before changing dimensions."
                )

            rising = target > self._state

            attack_alpha = self._alpha(dt, self.attack_seconds)
            release_alpha = self._alpha(dt, self.release_seconds)

            alpha = np.where(rising, attack_alpha, release_alpha)

            self._state += alpha * (target - self._state)

        result = self._state.copy()

        if result.ndim == 0:
            return float(result)

        return result

    def reset(self, value: float | np.ndarray | None = None) -> None:
        """Reset the smoother, optionally setting its initial state."""

        if value is None:
            self._state = None
            return

        initial = np.asarray(value, dtype=np.float64)

        if not np.all(np.isfinite(initial)):
            raise ValueError("Initial value contains NaN or infinite values.")

        if self.value_range is not None:
            low, high = self.value_range
            initial = np.clip(initial, low, high)

        self._state = initial.copy()

    @property
    def state(self) -> float | np.ndarray | None:
        """Return a safe copy of the current smoothed state."""

        if self._state is None:
            return None

        result = self._state.copy()

        if result.ndim == 0:
            return float(result)

        return result
