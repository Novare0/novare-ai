"""Compatibility facade for the production Kick evaluation APIs."""

from __future__ import annotations

from pathlib import Path

from annotations.json_io import read_json as _read_json
from annotations.kick import AnnotationSet, load_kick_annotations
from evaluation.kick import (
    DetectorMetrics,
    EvaluationReport,
    EventMatch,
    evaluate_annotations,
    evaluate_detector,
    load_detection_events,
    match_events,
    report_to_dict,
)


def load_annotations(
    path: str | Path,
    tolerance_ms: float | None = None,
) -> AnnotationSet:
    """Keep the original annotation-loader name available to callers."""
    return load_kick_annotations(path, tolerance_ms)


__all__ = [
    "AnnotationSet",
    "DetectorMetrics",
    "EvaluationReport",
    "EventMatch",
    "evaluate_annotations",
    "evaluate_detector",
    "load_annotations",
    "load_detection_events",
    "match_events",
    "report_to_dict",
]
