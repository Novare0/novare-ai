"""Compare v0.2 and v0.3 on the same LIVE audio blocks."""

import time
from statistics import mean, median

from audio.capture import AudioCapture
from config import AUDIO
from detectors.kick import KickDetector as KickDetectorV02
from detectors.kick_v03 import KickDetector as KickDetectorV03
from engine.analyzer import AudioAnalyzer


DURATION_SECONDS = 20


def _new_metrics():
    return {
        "events": [],
        "intensities": [],
        "confidences": [],
        "processing_times": [],
    }


def _print_metrics(label, metrics, elapsed):
    events = metrics["events"]
    intervals = [
        events[index]["time"] - events[index - 1]["time"]
        for index in range(1, len(events))
    ]
    print(f"\n--- {label} ---")
    print(f"Events: {len(events)}")
    print(f"Events per second: {len(events) / elapsed:.2f}")
    print(
        "Mean event intensity: "
        f"{mean(metrics['intensities']):.4f}"
        if metrics["intensities"]
        else "Mean event intensity: n/a"
    )
    print(
        "Mean event confidence: "
        f"{mean(metrics['confidences']):.4f}"
        if metrics["confidences"]
        else "Mean event confidence: n/a"
    )
    if intervals:
        print(f"Mean event interval: {mean(intervals):.3f} s")
        print(f"Median event interval: {median(intervals):.3f} s")
    else:
        print("Event intervals: n/a")
    print(f"Mean detector time: {mean(metrics['processing_times']):.4f} ms")
    print(f"Maximum detector time: {max(metrics['processing_times']):.4f} ms")


def main():
    capture = AudioCapture()
    analyzer = AudioAnalyzer()
    detectors = (
        ("v0.2", KickDetectorV02()),
        ("v0.3", KickDetectorV03()),
    )
    metrics = {name: _new_metrics() for name, _ in detectors}
    frames = 0
    start = None

    print("\nNOVARE AI - LIVE KICK COMPARISON")
    print("Reference: Get Lucky - Daft Punk")
    print(f"Duration: {DURATION_SECONDS} seconds")
    print("Both detectors process each same analysis frame.\n")
    print(
        "Block processing budget: "
        f"{AUDIO.block_size / AUDIO.sample_rate * 1000.0:.3f} ms"
    )
    print("v0.2 confidence is its legacy intensity alias.")

    try:
        capture.start()
        start = time.perf_counter()
        while time.perf_counter() - start < DURATION_SECONDS:
            block = capture.get_block(timeout=1.0)
            if block is None:
                continue

            frame = analyzer.analyze(block)
            elapsed = time.perf_counter() - start
            frames += 1

            for name, detector in detectors:
                detector_start = time.perf_counter()
                result = detector.process(frame)
                detector_ms = (time.perf_counter() - detector_start) * 1000.0
                current = metrics[name]
                current["processing_times"].append(detector_ms)
                if result.triggered:
                    current["events"].append({"time": elapsed})
                    current["intensities"].append(result.intensity)
                    current["confidences"].append(result.confidence)

    except KeyboardInterrupt:
        print("\nComparison interrupted.")
    finally:
        capture.stop()

    if start is None or frames == 0:
        print("ERROR: No audio frames received.")
        return

    elapsed = time.perf_counter() - start
    print("\n========== RESULTS ==========")
    print(f"Elapsed capture time: {elapsed:.2f} s")
    print(f"Frames analyzed: {frames}")
    print(f"Dropped audio blocks: {capture.dropped_blocks}")
    for name, _ in detectors:
        _print_metrics(name, metrics[name], elapsed)
    print("=============================\n")
    print(
        "Use the same capture device, track segment, playback level, and "
        "duration when comparing runs. No precision/recall is reported "
        "without annotated ground truth."
    )


if __name__ == "__main__":
    main()
