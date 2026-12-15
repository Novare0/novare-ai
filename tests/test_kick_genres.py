"""Manual LIVE comparison of kick detectors across music reference sessions.

Run one session with:
    python -m tests.test_kick_genres --session get-lucky --duration 20

The user starts the music manually. No playback is automated and no tracks
are downloaded. Synthetic tests can be run with:
    python -m pytest -q tests/test_kick_genres.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
import time
from statistics import mean, median
from typing import Protocol
import unittest

from audio.capture import AudioCapture
from config import AUDIO
from detectors.kick import KickDetector as KickDetectorV02
from detectors.kick_v03 import KickDetector as KickDetectorV03
from engine.analyzer import AnalysisFrame, AudioAnalyzer
from tests.live_event_recorder import EventExportError, write_recording


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReferenceSession:
    key: str
    title: str
    listening_focus: str


REFERENCE_SESSIONS = (
    ReferenceSession(
        "get-lucky",
        "Get Lucky — Daft Punk",
        "Disco/pop; steady kick and bass groove",
    ),
    ReferenceSession(
        "trap-808",
        "Trap track with 808 (user-selected)",
        "Long 808 notes, slides, and kick/808 overlap",
    ),
    ReferenceSession(
        "acoustic-drums",
        "Track with acoustic drums (user-selected)",
        "Acoustic kick transient, drum resonance, and room sound",
    ),
    ReferenceSession(
        "prominent-bass",
        "Track with prominent bass and few kicks (user-selected)",
        "Bass sustain without frequent kick transients",
    ),
)
SESSIONS_BY_KEY = {session.key: session for session in REFERENCE_SESSIONS}


class _DetectionResult(Protocol):
    triggered: bool
    intensity: float
    confidence: float


class _Detector(Protocol):
    def process(
        self,
        frame: AnalysisFrame,
        dt_seconds: float | None = None,
    ) -> _DetectionResult: ...


@dataclass(frozen=True)
class EventRecord:
    elapsed_seconds: float
    intensity: float
    confidence: float


@dataclass(frozen=True)
class DetectorSummary:
    detector_name: str
    event_count: int
    events_per_second: float
    mean_intensity: float | None
    mean_confidence: float | None
    intervals_seconds: tuple[float, ...]
    mean_interval_seconds: float | None
    median_interval_seconds: float | None
    mean_processing_ms: float | None
    max_processing_ms: float | None


@dataclass
class DetectorSessionMetrics:
    detector_name: str
    events: list[EventRecord] = field(default_factory=list)
    processing_times_ms: list[float] = field(default_factory=list)

    def record(
        self,
        result: _DetectionResult,
        elapsed_seconds: float,
        processing_ms: float,
    ) -> None:
        self.processing_times_ms.append(processing_ms)
        if result.triggered:
            self.events.append(
                EventRecord(
                    elapsed_seconds=elapsed_seconds,
                    intensity=result.intensity,
                    confidence=result.confidence,
                )
            )

    def summarize(self, duration_seconds: float) -> DetectorSummary:
        if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
            raise ValueError("Session duration must be finite and positive.")

        intervals = tuple(
            self.events[index].elapsed_seconds
            - self.events[index - 1].elapsed_seconds
            for index in range(1, len(self.events))
        )
        return DetectorSummary(
            detector_name=self.detector_name,
            event_count=len(self.events),
            events_per_second=len(self.events) / duration_seconds,
            mean_intensity=(
                mean(event.intensity for event in self.events)
                if self.events
                else None
            ),
            mean_confidence=(
                mean(event.confidence for event in self.events)
                if self.events
                else None
            ),
            intervals_seconds=intervals,
            mean_interval_seconds=mean(intervals) if intervals else None,
            median_interval_seconds=median(intervals) if intervals else None,
            mean_processing_ms=(
                mean(self.processing_times_ms)
                if self.processing_times_ms
                else None
            ),
            max_processing_ms=(
                max(self.processing_times_ms)
                if self.processing_times_ms
                else None
            ),
        )


def build_detectors() -> tuple[tuple[str, _Detector], ...]:
    """Create fresh detector instances for an independent session."""
    return (
        ("Kick Detector v0.2", KickDetectorV02()),
        ("Kick Detector v0.3", KickDetectorV03()),
    )


def record_comparison_frame(
    frame: AnalysisFrame,
    elapsed_seconds: float,
    detectors: tuple[tuple[str, _Detector], ...],
    metrics: dict[str, DetectorSessionMetrics],
) -> None:
    """Run both detectors on the same frame and store per-detector costs."""
    for detector_name, detector in detectors:
        started = time.perf_counter()
        result = detector.process(frame)
        processing_ms = (time.perf_counter() - started) * 1000.0
        metrics[detector_name].record(
            result,
            elapsed_seconds,
            processing_ms,
        )


def _positive_duration(value: str) -> float:
    try:
        duration = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("duration must be a number") from exc
    if not math.isfinite(duration) or duration <= 0.0:
        raise argparse.ArgumentTypeError("duration must be finite and positive")
    return duration


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Kick Detector v0.2 and v0.3 on manually played "
            "reference music."
        ),
        epilog=(
            "Example: python -m tests.test_kick_genres "
            "--session get-lucky --duration 20"
        ),
    )
    parser.add_argument(
        "--session",
        required=True,
        choices=tuple(SESSIONS_BY_KEY),
        help="Reference session to identify in the independent report.",
    )
    parser.add_argument(
        "--duration",
        type=_positive_duration,
        default=20.0,
        metavar="SECONDS",
        help="Capture duration in seconds (default: 20).",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Start capture immediately instead of waiting for Enter.",
    )
    return parser.parse_args(argv)


def _print_session_report(
    session: ReferenceSession,
    elapsed_seconds: float,
    frame_count: int,
    dropped_blocks: int,
    metrics: dict[str, DetectorSessionMetrics],
) -> None:
    print("\n========== SESSION SUMMARY ==========")
    print(f"Reference: {session.title}")
    print(f"Listening focus: {session.listening_focus}")
    print(f"Elapsed capture: {elapsed_seconds:.2f} s")
    print(f"Frames analyzed: {frame_count}")
    print(f"Dropped audio blocks: {dropped_blocks}")
    print("Dropped blocks are capture-wide and apply to both detectors.")

    for detector_name, detector_metrics in metrics.items():
        summary = detector_metrics.summarize(elapsed_seconds)
        print(f"\n--- {summary.detector_name} ---")
        print(f"Events: {summary.event_count}")
        print(f"Events per second: {summary.events_per_second:.3f}")
        if summary.mean_intensity is None:
            print("Mean event intensity: n/a")
            print("Mean event confidence: n/a")
        else:
            print(f"Mean event intensity: {summary.mean_intensity:.4f}")
            print(f"Mean event confidence: {summary.mean_confidence:.4f}")
        if summary.intervals_seconds:
            print(
                "Intervals (s): "
                + ", ".join(f"{interval:.3f}" for interval in summary.intervals_seconds)
            )
            print(f"Mean interval: {summary.mean_interval_seconds:.3f} s")
            print(f"Median interval: {summary.median_interval_seconds:.3f} s")
        else:
            print("Intervals: n/a")
        if summary.mean_processing_ms is None:
            print("Detector processing time: n/a")
        else:
            print(f"Mean processing time: {summary.mean_processing_ms:.4f} ms/block")
            print(f"Maximum processing time: {summary.max_processing_ms:.4f} ms/block")

        print("Detected events:")
        if detector_metrics.events:
            for index, event in enumerate(detector_metrics.events, start=1):
                interval = (
                    "first"
                    if index == 1
                    else f"{summary.intervals_seconds[index - 2]:.3f} s"
                )
                print(
                    f"  {detector_name} #{index:03d} "
                    f"t={event.elapsed_seconds:.3f} s "
                    f"interval={interval} "
                    f"intensity={event.intensity:.4f} "
                    f"confidence={event.confidence:.4f}"
                )
        else:
            print(f"  {detector_name}: no events")

    print("\nConfidence is a heuristic score, not a probability.")
    print("No precision or recall is reported without manually annotated hits.")
    print("====================================\n")


def run_live_session(
    session: ReferenceSession,
    duration_seconds: float,
    wait_for_enter: bool = True,
) -> None:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
        raise ValueError("Session duration must be finite and positive.")

    print("\nNOVARE AI — LIVE KICK GENRE SESSION")
    print(f"Reference session: {session.title}")
    print(f"Listening focus: {session.listening_focus}")
    print(f"Duration: {duration_seconds:g} seconds")
    print(
        "Block budget: "
        f"{AUDIO.block_size / AUDIO.sample_rate * 1000.0:.3f} ms"
    )
    print("Both detectors will process each same AnalysisFrame.")
    print("Start and control the music manually; this tool does not play audio.")
    if wait_for_enter:
        input("Prepare the selected track, then press Enter to begin capture...")

    capture = AudioCapture()
    analyzer = AudioAnalyzer()
    detectors = build_detectors()
    metrics = {
        detector_name: DetectorSessionMetrics(detector_name)
        for detector_name, _ in detectors
    }
    frame_count = 0
    started_at: float | None = None
    captured_at: datetime | None = None
    capture_status = "not_started"
    capture_error: Exception | None = None
    stop_error: BaseException | None = None
    failure_details: list[str] = []
    stop_status = "stopped"
    elapsed_seconds = 0.0

    try:
        started_at = time.perf_counter()
        captured_at = datetime.now(timezone.utc)
        capture.start()
        capture_status = "running"
        while True:
            remaining = duration_seconds - (time.perf_counter() - started_at)
            if remaining <= 0.0:
                break

            timed_block = capture.get_block_with_timestamp(
                timeout=min(1.0, remaining)
            )
            if timed_block is None:
                if capture.error:
                    raise RuntimeError(f"Audio capture failed: {capture.error}")
                continue

            block, received_at = timed_block
            frame = analyzer.analyze(block)
            elapsed = received_at - started_at
            frame_count += 1
            record_comparison_frame(frame, elapsed, detectors, metrics)
        capture_status = "completed" if frame_count else "empty"
    except KeyboardInterrupt:
        print("\nSession interrupted by user; reporting collected results.")
        capture_status = "interrupted"
    except Exception as exc:
        capture_error = exc
        capture_status = "failed"
        failure_details.append(f"session: {type(exc).__name__}: {exc}")
        logger.exception("LIVE kick session failed.")
    finally:
        if started_at is not None:
            elapsed_seconds = time.perf_counter() - started_at
        try:
            capture.stop()
        except BaseException as exc:
            stop_error = exc
            stop_status = "failed"
            failure_details.append(f"capture.stop: {type(exc).__name__}: {exc}")
            logger.exception("Could not stop LIVE audio capture.")

        if captured_at is not None:
            event_lists = {
                "v0.2": metrics["Kick Detector v0.2"].events,
                "v0.3": metrics["Kick Detector v0.3"].events,
            }
            try:
                recording_path = write_recording(
                    session=session.key,
                    captured_at=captured_at,
                    duration_seconds=elapsed_seconds,
                    capture_status=capture_status,
                    events_by_detector=event_lists,
                    dropped_blocks=capture.dropped_blocks,
                    stop_status=stop_status,
                    failure_details=failure_details,
                )
                print(f"Event recording saved: {recording_path}")
            except (EventExportError, ValueError) as exc:
                logger.exception("Could not persist LIVE event recording.")
                print(
                    "WARNING: Could not persist LIVE event recording; "
                    f"the session results remain available in this report: {exc}"
                )

    if capture_error is not None and stop_error is not None:
        raise BaseExceptionGroup(
            "LIVE session processing and capture shutdown both failed.",
            [capture_error, stop_error],
        )
    if capture_error is not None:
        raise capture_error
    if stop_error is not None:
        raise stop_error
    if started_at is None:
        raise RuntimeError("Audio capture did not start.")
    elapsed = elapsed_seconds
    if frame_count == 0:
        raise RuntimeError("No audio frames were received during the session.")

    _print_session_report(
        session,
        elapsed,
        frame_count,
        capture.dropped_blocks,
        metrics,
    )


def _synthetic_frame(
    low_ratio: float = 0.04,
    rms: float = 0.08,
    centroid: float = 120.0,
    flux: float = 0.0,
) -> AnalysisFrame:
    return AnalysisFrame(
        rms=rms,
        peak=max(rms, rms * 2.0),
        spectral_centroid=centroid,
        spectral_flatness=0.08,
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
        processing_time_ms=0.0,
        sample_rate=48_000,
    )


class TestGenreSessionSynthetic(unittest.TestCase):
    def test_detector_instances_are_independent_and_labeled(self):
        detectors = build_detectors()
        self.assertEqual(
            [name for name, _ in detectors],
            ["Kick Detector v0.2", "Kick Detector v0.3"],
        )
        self.assertIsNot(detectors[0][1], detectors[1][1])

    def test_same_synthetic_frames_are_recorded_per_detector(self):
        detectors = build_detectors()
        metrics = {
            name: DetectorSessionMetrics(name)
            for name, _ in detectors
        }
        frames = [
            *[_synthetic_frame() for _ in range(8)],
            _synthetic_frame(0.68, rms=0.42, flux=0.8),
            _synthetic_frame(0.36, rms=0.22, flux=0.25),
        ]

        for index, frame in enumerate(frames):
            record_comparison_frame(
                frame,
                elapsed_seconds=index * (2048 / 48_000),
                detectors=detectors,
                metrics=metrics,
            )

        v02 = metrics["Kick Detector v0.2"].summarize(1.0)
        v03 = metrics["Kick Detector v0.3"].summarize(1.0)
        self.assertGreater(v02.event_count, 0)
        self.assertGreater(v03.event_count, 0)
        self.assertEqual(
            len(metrics["Kick Detector v0.2"].processing_times_ms),
            len(frames),
        )
        self.assertEqual(
            len(metrics["Kick Detector v0.3"].processing_times_ms),
            len(frames),
        )
        self.assertIsNotNone(v02.mean_confidence)
        self.assertIsNotNone(v03.mean_confidence)

    def test_event_intervals_and_empty_session_summary(self):
        metrics = DetectorSessionMetrics("synthetic detector")
        metrics.events.extend(
            (
                EventRecord(0.25, 0.4, 0.3),
                EventRecord(0.75, 0.6, 0.5),
                EventRecord(1.25, 0.8, 0.7),
            )
        )
        metrics.processing_times_ms.extend((0.1, 0.2))
        summary = metrics.summarize(2.0)

        self.assertEqual(summary.event_count, 3)
        self.assertEqual(summary.events_per_second, 1.5)
        self.assertEqual(summary.intervals_seconds, (0.5, 0.5))
        self.assertEqual(summary.mean_interval_seconds, 0.5)
        self.assertEqual(summary.mean_intensity, 0.6)
        self.assertEqual(summary.mean_confidence, 0.5)
        self.assertAlmostEqual(summary.mean_processing_ms, 0.15)

        empty = DetectorSessionMetrics("empty").summarize(2.0)
        self.assertEqual(empty.event_count, 0)
        self.assertIsNone(empty.mean_intensity)
        self.assertIsNone(empty.mean_confidence)
        self.assertIsNone(empty.mean_interval_seconds)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_live_session(
        SESSIONS_BY_KEY[args.session],
        duration_seconds=args.duration,
        wait_for_enter=not args.no_prompt,
    )


if __name__ == "__main__":
    main()
