"""Kick annotation schema and loader."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

from annotations.json_io import read_json


@dataclass(frozen=True)
class AnnotationSet:
    session: str
    duration_seconds: float
    tolerance_ms: float
    reference_kicks: tuple[float, ...]
    data_status: str


KickAnnotations = AnnotationSet


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number.")
    return number


def _validate_tolerance(tolerance_ms: Any) -> float:
    tolerance = _finite_number(tolerance_ms, "tolerance_ms")
    if tolerance < 0:
        raise ValueError("tolerance_ms must be nonnegative.")
    return tolerance


def _validate_timestamps(
    values: Any,
    duration_seconds: float,
    *,
    field: str,
    allow_equal: bool,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{field} must be a JSON array.")

    timestamps: list[float] = []
    previous: float | None = None
    for index, value in enumerate(values):
        timestamp = _finite_number(value, f"{field}[{index}]")
        if timestamp < 0.0:
            raise ValueError(f"{field}[{index}] must not be negative.")
        if timestamp > duration_seconds:
            raise ValueError(
                f"{field}[{index}]={timestamp} exceeds duration "
                f"{duration_seconds}."
            )
        if previous is not None:
            if timestamp < previous:
                raise ValueError(f"{field} timestamps must be ordered.")
            if timestamp == previous and not allow_equal:
                raise ValueError(f"{field} contains duplicate timestamp {timestamp}.")
        timestamps.append(timestamp)
        previous = timestamp
    return tuple(timestamps)


def load_kick_annotations(
    path: str | Path,
    tolerance_ms: float | None = None,
) -> AnnotationSet:
    """Load and validate a manual Kick reference annotation file."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("Annotation JSON root must be an object.")

    session = data.get("session")
    if not isinstance(session, str) or not session.strip():
        raise ValueError("session must be a non-empty string.")
    duration = _finite_number(data.get("duration"), "duration")
    if duration <= 0.0:
        raise ValueError("duration must be positive.")

    file_tolerance = _validate_tolerance(data.get("tolerance_ms"))
    effective_tolerance = (
        file_tolerance
        if tolerance_ms is None
        else _validate_tolerance(tolerance_ms)
    )
    reference_kicks = _validate_timestamps(
        data.get("reference_kicks"),
        duration,
        field="reference_kicks",
        allow_equal=False,
    )
    status = data.get("data_status", "manual_annotations")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("data_status must be a non-empty string.")

    return AnnotationSet(
        session=session.strip(),
        duration_seconds=duration,
        tolerance_ms=effective_tolerance,
        reference_kicks=reference_kicks,
        data_status=status.strip(),
    )


__all__ = ["AnnotationSet", "KickAnnotations", "load_kick_annotations"]
