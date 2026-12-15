"""Persistent JSON export for LIVE Kick Detector comparison sessions."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


DETECTOR_KEYS = ("v0.2", "v0.3")
RECORDINGS_DIRECTORY = Path(__file__).resolve().parent / "recordings"


class EventExportError(RuntimeError):
    """Raised when a live event recording cannot be written."""


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number.")
    return number


def _event_value(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


def _event_details(
    detector_key: str,
    events: Sequence[Any],
    duration_seconds: float,
) -> list[dict[str, float | None]]:
    details: list[dict[str, float | None]] = []
    previous_timestamp = -1.0
    for index, event in enumerate(events):
        timestamp = _finite_number(
            _event_value(event, "elapsed_seconds"),
            f"{detector_key}[{index}].elapsed_seconds",
        )
        if timestamp < 0.0 or timestamp > duration_seconds:
            raise ValueError(
                f"{detector_key}[{index}].elapsed_seconds is outside "
                "the session duration."
            )
        if timestamp < previous_timestamp:
            raise ValueError(f"{detector_key} events must be ordered.")
        previous_timestamp = timestamp

        values: dict[str, float | None] = {
            "elapsed_seconds": timestamp,
            "intensity": None,
            "confidence": None,
        }
        for field in ("intensity", "confidence"):
            raw_value = _event_value(event, field)
            if raw_value is not None:
                values[field] = _finite_number(
                    raw_value,
                    f"{detector_key}[{index}].{field}",
                )
        details.append(values)
    return details


def build_recording_payload(
    *,
    session: str,
    captured_at: datetime,
    duration_seconds: float,
    capture_status: str,
    events_by_detector: Mapping[str, Sequence[Any]],
    dropped_blocks: int = 0,
    stop_status: str = "stopped",
    failure_details: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the evaluator-compatible payload without performing I/O."""
    if not isinstance(session, str) or not session.strip():
        raise ValueError("session must be a non-empty string.")
    if not isinstance(capture_status, str) or not capture_status.strip():
        raise ValueError("capture_status must be a non-empty string.")
    if not isinstance(captured_at, datetime) or captured_at.tzinfo is None:
        raise ValueError("captured_at must be a timezone-aware datetime.")
    duration = _finite_number(duration_seconds, "duration_seconds")
    if duration < 0.0:
        raise ValueError("duration_seconds must be nonnegative.")
    if isinstance(dropped_blocks, bool) or not isinstance(dropped_blocks, int):
        raise ValueError("dropped_blocks must be a nonnegative integer.")
    if dropped_blocks < 0:
        raise ValueError("dropped_blocks must be a nonnegative integer.")
    if stop_status not in {"stopped", "failed"}:
        raise ValueError("stop_status must be 'stopped' or 'failed'.")
    if isinstance(failure_details, (str, bytes)) or not isinstance(
        failure_details,
        Sequence,
    ):
        raise ValueError("failure_details must be a sequence of strings.")
    if any(not isinstance(detail, str) or not detail for detail in failure_details):
        raise ValueError("failure_details entries must be non-empty strings.")
    if not isinstance(events_by_detector, Mapping):
        raise ValueError("events_by_detector must be a mapping.")

    missing_detectors = set(DETECTOR_KEYS) - set(events_by_detector)
    if missing_detectors:
        raise ValueError(
            "Missing detector event lists: "
            + ", ".join(sorted(missing_detectors))
        )

    event_details = {
        detector_key: _event_details(
            detector_key,
            events_by_detector[detector_key],
            duration,
        )
        for detector_key in DETECTOR_KEYS
    }
    utc_capture_time = captured_at.astimezone(timezone.utc)
    return {
        "session": session.strip(),
        "captured_at": utc_capture_time.isoformat().replace("+00:00", "Z"),
        "duration": duration,
        "capture_status": capture_status.strip(),
        "stop_status": stop_status,
        "failure_details": list(failure_details),
        "data_status": "captured_detection_events",
        "dropped_blocks": dropped_blocks,
        # The evaluator expects numerical timestamp arrays here.
        "detected_events": {
            detector_key: [
                event["elapsed_seconds"]
                for event in event_details[detector_key]
            ]
            for detector_key in DETECTOR_KEYS
        },
        # Preserve event-level diagnostics without changing that interface.
        "event_details": event_details,
    }


def _filename_component(session: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "-", session.strip()).strip(".-_")
    return component or "session"


def write_recording(
    *,
    session: str,
    captured_at: datetime,
    duration_seconds: float,
    capture_status: str,
    events_by_detector: Mapping[str, Sequence[Any]],
    dropped_blocks: int = 0,
    stop_status: str = "stopped",
    failure_details: Sequence[str] = (),
    output_directory: str | Path = RECORDINGS_DIRECTORY,
) -> Path:
    """Write a unique JSON file; an existing recording is never replaced."""
    payload = build_recording_payload(
        session=session,
        captured_at=captured_at,
        duration_seconds=duration_seconds,
        capture_status=capture_status,
        events_by_detector=events_by_detector,
        dropped_blocks=dropped_blocks,
        stop_status=stop_status,
        failure_details=failure_details,
    )
    directory = Path(output_directory)
    safe_session = _filename_component(session)
    timestamp = captured_at.astimezone(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    base_name = f"{safe_session}-{timestamp}"

    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise EventExportError(
            f"Could not create recording directory {directory}: {exc}"
        ) from exc

    suffix = 0
    while True:
        numbered_suffix = "" if suffix == 0 else f"-{suffix:03d}"
        output_path = directory / f"{base_name}{numbered_suffix}.json"
        created = False
        try:
            with output_path.open("x", encoding="utf-8") as stream:
                created = True
                json.dump(payload, stream, indent=2, allow_nan=False)
                stream.write("\n")
            return output_path
        except FileExistsError:
            suffix += 1
        except (OSError, TypeError, ValueError) as exc:
            if created:
                try:
                    output_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    raise EventExportError(
                        f"Could not write {output_path}: {exc}; "
                        f"could not remove partial file: {cleanup_error}"
                    ) from exc
            raise EventExportError(
                f"Could not write recording {output_path}: {exc}"
            ) from exc
