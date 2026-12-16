"""Voice annotation schema and loader."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any, Mapping

from annotations.json_io import read_json


_TIMESTAMP_TOLERANCE_SECONDS = 1e-9
_VALID_LABELS = {"voice", "instrumental", "silence"}


@dataclass(frozen=True)
class VoiceSegment:
    start_seconds: float
    end_seconds: float
    label: str
    content_type: str


@dataclass(frozen=True)
class VoiceAnnotations:
    session: str
    duration_seconds: float
    source: Mapping[str, Any]
    segments: tuple[VoiceSegment, ...]
    data_status: str
    annotation_path: Path


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number.")
    return number


def load_voice_annotations(path: str | Path) -> VoiceAnnotations:
    """Load a version-1, full-coverage manual segment annotation file."""
    annotation_path = Path(path).resolve()
    data = read_json(annotation_path)
    if not isinstance(data, dict):
        raise ValueError("Annotation JSON root must be an object.")
    schema_version = data.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError("schema_version must be 1.")

    session = data.get("session")
    if not isinstance(session, str) or not session.strip():
        raise ValueError("session must be a non-empty string.")
    duration = _finite_number(data.get("duration_seconds"), "duration_seconds")
    if duration <= 0.0:
        raise ValueError("duration_seconds must be positive.")

    source = data.get("source")
    if not isinstance(source, dict):
        raise ValueError("source must be an object.")
    audio_path = source.get("audio_path")
    provenance = source.get("provenance")
    if not isinstance(audio_path, str) or not audio_path.strip():
        raise ValueError("source.audio_path must be a non-empty string.")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("source.provenance must be a non-empty string.")
    digest = source.get("sha256")
    if digest is not None and (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
    ):
        raise ValueError("source.sha256 must be a 64-character hexadecimal digest.")

    data_status = data.get("data_status", "manual_annotations")
    if not isinstance(data_status, str) or not data_status.strip():
        raise ValueError("data_status must be a non-empty string.")

    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("segments must be a non-empty array.")

    segments: list[VoiceSegment] = []
    previous_end = 0.0
    for index, raw_segment in enumerate(raw_segments):
        if not isinstance(raw_segment, dict):
            raise ValueError(f"segments[{index}] must be an object.")
        start = _finite_number(
            raw_segment.get("start_seconds"),
            f"segments[{index}].start_seconds",
        )
        end = _finite_number(
            raw_segment.get("end_seconds"),
            f"segments[{index}].end_seconds",
        )
        label = raw_segment.get("label")
        content_type = raw_segment.get("content_type")
        if start < 0.0 or end > duration or end <= start:
            raise ValueError(
                f"segments[{index}] must have 0 <= start < end <= duration."
            )
        if index == 0 and not math.isclose(
            start,
            0.0,
            rel_tol=0.0,
            abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
        ):
            raise ValueError("The first segment must start at zero.")
        if index > 0 and not math.isclose(
            start,
            previous_end,
            rel_tol=0.0,
            abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
        ):
            raise ValueError(
                "Segments must be ordered, contiguous, and non-overlapping."
            )
        if not isinstance(label, str) or label not in _VALID_LABELS:
            raise ValueError(
                f"segments[{index}].label must be one of "
                f"{sorted(_VALID_LABELS)}."
            )
        if not isinstance(content_type, str) or not content_type.strip():
            raise ValueError(
                f"segments[{index}].content_type must be a non-empty string."
            )
        segments.append(
            VoiceSegment(
                start_seconds=start,
                end_seconds=end,
                label=label,
                content_type=content_type.strip(),
            )
        )
        previous_end = end

    if not math.isclose(
        previous_end,
        duration,
        rel_tol=0.0,
        abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
    ):
        raise ValueError("The final segment must end at duration_seconds.")

    return VoiceAnnotations(
        session=session.strip(),
        duration_seconds=duration,
        source=dict(source),
        segments=tuple(segments),
        data_status=data_status.strip(),
        annotation_path=annotation_path,
    )


__all__ = ["VoiceAnnotations", "VoiceSegment", "load_voice_annotations"]
