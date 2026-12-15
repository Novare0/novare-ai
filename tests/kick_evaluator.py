"""Ground-truth evaluation helpers for kick detector event timestamps."""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import json
import math
from numbers import Real
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class AnnotationSet:
    session: str
    duration_seconds: float
    tolerance_ms: float
    reference_kicks: tuple[float, ...]
    data_status: str


@dataclass(frozen=True)
class EventMatch:
    reference_index: int
    detection_index: int
    reference_seconds: float
    detection_seconds: float
    signed_error_seconds: float
    absolute_error_seconds: float


@dataclass(frozen=True)
class DetectorMetrics:
    detector: str
    tp: int
    fp: int
    fn: int
    detection_count: int
    reference_count: int
    precision: float | None
    recall: float | None
    f1_score: float | None
    mean_absolute_error_ms: float | None
    matches: tuple[EventMatch, ...]
    unmatched_detection_indices: tuple[int, ...]
    unmatched_reference_indices: tuple[int, ...]

    @property
    def unmatched_event_count(self) -> int:
        return (
            len(self.unmatched_detection_indices)
            + len(self.unmatched_reference_indices)
        )


@dataclass(frozen=True)
class EvaluationReport:
    session: str
    data_status: str
    duration_seconds: float
    tolerance_ms: float
    reference_count: int
    results: tuple[DetectorMetrics, ...]


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result


def _read_json(path: str | Path) -> Any:
    try:
        text = Path(path).read_text(encoding="utf-8")
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_object,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc.msg}.") from exc
    except OSError as exc:
        raise ValueError(f"Could not read {path}: {exc}.") from exc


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


def load_annotations(
    path: str | Path,
    tolerance_ms: float | None = None,
) -> AnnotationSet:
    """Load and validate a manual annotation JSON file.

    Required JSON fields: session, duration, tolerance_ms, reference_kicks.
    A caller-supplied tolerance overrides the file's tolerance after both
    values have been validated.
    """
    data = _read_json(path)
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


def _event_timestamp(event: Any, field: str, index: int) -> float:
    if isinstance(event, Mapping):
        if "elapsed_seconds" not in event:
            raise ValueError(
                f"{field}[{index}] object must contain elapsed_seconds."
            )
        event = event["elapsed_seconds"]
    elif not isinstance(event, (int, float)) and hasattr(event, "elapsed_seconds"):
        event = event.elapsed_seconds
    return _finite_number(event, f"{field}[{index}]")


def _validated_detection_times(
    values: Sequence[Any],
    duration_seconds: float,
    field: str,
    *,
    allow_equal: bool,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{field} must be a sequence of event timestamps.")
    timestamps: list[float] = []
    previous: float | None = None
    for index, event in enumerate(values):
        timestamp = _event_timestamp(event, field, index)
        if timestamp < 0.0 or timestamp > duration_seconds:
            raise ValueError(
                f"{field}[{index}]={timestamp} is outside [0, "
                f"{duration_seconds}]."
            )
        if previous is not None and timestamp < previous:
            raise ValueError(f"{field} timestamps must be ordered.")
        if previous is not None and timestamp == previous and not allow_equal:
            raise ValueError(f"{field} contains duplicate timestamp {timestamp}.")
        timestamps.append(timestamp)
        previous = timestamp
    return tuple(timestamps)


def match_events(
    reference_times: Sequence[float],
    detection_times: Sequence[float],
    tolerance_seconds: float,
) -> tuple[tuple[int, int], ...]:
    """Return one-to-one matches as (reference index, detection index).

    Dynamic programming on the two chronologically ordered event sequences
    maximizes the number of matches, then minimizes total absolute timing
    error. For points on a time line and an absolute-distance tolerance,
    crossing matches can be uncrossed without losing feasibility; therefore
    an optimal non-crossing sequence matching exists. Complexity is O(R*D)
    time and O(R*D) compact backtrace storage, with only O(D) score storage.
    The quadratic time still makes this best suited to short annotated tracks;
    very long recordings with many thousands of events may need sparse
    matching.
    """
    tolerance = _finite_number(tolerance_seconds, "tolerance_seconds")
    if tolerance < 0.0:
        raise ValueError("tolerance_seconds must be nonnegative.")

    references = _ordered_numeric_times(reference_times, "reference_times")
    detections = _ordered_numeric_times(detection_times, "detection_times")
    row_count = len(references) + 1
    column_count = len(detections) + 1
    actions = array("b", [0]) * (row_count * column_count)
    # Actions: 1=skip reference, 2=skip detection, 3=match.
    for i in range(1, row_count):
        actions[i * column_count] = 1
    for j in range(1, column_count):
        actions[j] = 2

    previous_counts = [0] * column_count
    previous_errors = [0.0] * column_count

    for i in range(1, row_count):
        current_counts = [0] * column_count
        current_errors = [0.0] * column_count
        reference_time = references[i - 1]
        for j in range(1, column_count):
            candidates = [
                (previous_counts[j], previous_errors[j], 1),
                (current_counts[j - 1], current_errors[j - 1], 2),
            ]
            difference = abs(reference_time - detections[j - 1])
            if difference <= tolerance:
                candidates.append(
                    (
                        previous_counts[j - 1] + 1,
                        previous_errors[j - 1] + difference,
                        3,
                    )
                )
            # Maximize TP, minimize total error; action priority makes an
            # exactly tied solution deterministic.
            best = min(candidates, key=lambda score: (-score[0], score[1], -score[2]))
            current_counts[j], current_errors[j] = best[0], best[1]
            actions[i * column_count + j] = best[2]
        previous_counts = current_counts
        previous_errors = current_errors

    pairs: list[tuple[int, int]] = []
    i = len(references)
    j = len(detections)
    while i > 0 or j > 0:
        action = actions[i * column_count + j]
        if action == 3:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif action == 1:
            i -= 1
        elif action == 2:
            j -= 1
        else:
            break
    pairs.reverse()
    return tuple(pairs)


def _ordered_numeric_times(
    values: Sequence[float],
    field: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{field} must be an ordered sequence.")
    normalized: list[float] = []
    previous: float | None = None
    for index, value in enumerate(values):
        timestamp = _finite_number(value, f"{field}[{index}]")
        if timestamp < 0.0:
            raise ValueError(f"{field}[{index}] must not be negative.")
        if previous is not None and timestamp < previous:
            raise ValueError(f"{field} must be ordered.")
        normalized.append(timestamp)
        previous = timestamp
    return tuple(normalized)


def evaluate_detector(
    detector_name: str,
    reference_times: Sequence[float],
    detection_times: Sequence[float],
    tolerance_ms: float,
    duration_seconds: float,
) -> DetectorMetrics:
    tolerance = _validate_tolerance(tolerance_ms)
    duration = _finite_number(duration_seconds, "duration")
    if duration <= 0.0:
        raise ValueError("duration must be positive.")
    references = _validated_detection_times(
        reference_times,
        duration,
        "reference_kicks",
        allow_equal=False,
    )
    detections = _validated_detection_times(
        detection_times,
        duration,
        "detected_events",
        allow_equal=True,
    )
    pair_indices = match_events(references, detections, tolerance / 1000.0)
    matches = tuple(
        EventMatch(
            reference_index=reference_index,
            detection_index=detection_index,
            reference_seconds=references[reference_index],
            detection_seconds=detections[detection_index],
            signed_error_seconds=(
                detections[detection_index] - references[reference_index]
            ),
            absolute_error_seconds=abs(
                detections[detection_index] - references[reference_index]
            ),
        )
        for reference_index, detection_index in pair_indices
    )
    tp = len(matches)
    fp = len(detections) - tp
    fn = len(references) - tp

    # No detections -> precision N/A; no references -> both recall and
    # precision are N/A by explicit evaluation convention.
    precision = tp / len(detections) if detections and references else None
    recall = tp / len(references) if references else None
    f1_score = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0.0
        else None
    )
    mean_error_ms = (
        1000.0 * mean(match.absolute_error_seconds for match in matches)
        if matches
        else None
    )
    matched_reference_indices = {match.reference_index for match in matches}
    matched_detection_indices = {match.detection_index for match in matches}

    return DetectorMetrics(
        detector=detector_name,
        tp=tp,
        fp=fp,
        fn=fn,
        detection_count=len(detections),
        reference_count=len(references),
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        mean_absolute_error_ms=mean_error_ms,
        matches=matches,
        unmatched_detection_indices=tuple(
            index
            for index in range(len(detections))
            if index not in matched_detection_indices
        ),
        unmatched_reference_indices=tuple(
            index
            for index in range(len(references))
            if index not in matched_reference_indices
        ),
    )


def evaluate_annotations(
    annotations: AnnotationSet,
    detections_by_detector: Mapping[str, Sequence[Any]],
    tolerance_ms: float | None = None,
    *,
    detection_data_status: str = "provided_detection_events",
) -> EvaluationReport:
    tolerance = (
        annotations.tolerance_ms
        if tolerance_ms is None
        else _validate_tolerance(tolerance_ms)
    )
    if not detections_by_detector:
        raise ValueError("At least one detector event sequence is required.")
    results = tuple(
        evaluate_detector(
            detector_name,
            annotations.reference_kicks,
            events,
            tolerance,
            annotations.duration_seconds,
        )
        for detector_name, events in detections_by_detector.items()
    )
    status_values = {annotations.data_status, detection_data_status}
    data_status = (
        "demonstration"
        if any("demonstration" in value.lower() for value in status_values)
        else "annotated evaluation"
    )
    return EvaluationReport(
        session=annotations.session,
        data_status=data_status,
        duration_seconds=annotations.duration_seconds,
        tolerance_ms=tolerance,
        reference_count=len(annotations.reference_kicks),
        results=results,
    )


def load_detection_events(
    path: str | Path,
) -> tuple[str, str, dict[str, tuple[float, ...]]]:
    """Load detector event timestamps from a JSON comparison file.

    Expected format:
    {"session": "...", "data_status": "...",
     "detected_events": {"v0.2": [seconds, ...], "v0.3": [seconds, ...]}}
    """
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError("Detection JSON root must be an object.")
    session = data.get("session")
    if not isinstance(session, str) or not session.strip():
        raise ValueError("Detection JSON session must be a non-empty string.")
    raw_events = data.get("detected_events")
    if not isinstance(raw_events, dict) or not raw_events:
        raise ValueError("detected_events must be a non-empty object.")
    normalized: dict[str, tuple[float, ...]] = {}
    for detector_name, values in raw_events.items():
        if not isinstance(detector_name, str) or not detector_name.strip():
            raise ValueError("Detector names must be non-empty strings.")
        if not isinstance(values, list):
            raise ValueError(f"detected_events[{detector_name!r}] must be an array.")
        normalized[detector_name.strip()] = tuple(
            _finite_number(value, f"detected_events[{detector_name!r}]")
            for value in values
        )
    status = data.get("data_status", "captured_detection_events")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("Detection data_status must be a non-empty string.")
    return session.strip(), status.strip(), normalized


def report_to_dict(report: EvaluationReport) -> dict[str, Any]:
    return asdict(report)

