
import time
from statistics import mean, median

from audio.capture import AudioCapture
from engine.analyzer import AudioAnalyzer
from detectors.kick import KickDetector


DURATION_SECONDS = 20
MAX_EVENTS_TO_DISPLAY = 40


def main():
    capture = AudioCapture()
    analyzer = AudioAnalyzer()
    detector = KickDetector()

    frames = 0
    candidates = 0
    accepted_events = 0
    cooldown_rejections = 0

    intensities = []
    onsets = []
    low_energies = []
    processing_times = []
    event_records = []
    event_intervals = []

    print("\nNOVARE AI - KICK DIAGNOSTICS")
    print("Reference: Get Lucky - Daft Punk")
    print(f"Duration: {DURATION_SECONDS} seconds")
    print("Starting analysis...\n")

    start = None

    try:
        capture.start()
        start = time.perf_counter()

        while time.perf_counter() - start < DURATION_SECONDS:
            block = capture.get_block(timeout=1.0)

            if block is None:
                continue

            frame = analyzer.analyze(block)

            bands = frame.band_energy
            low_energy = (
                0.65 * max(0.0, float(bands.get("sub_bass", 0.0)))
                + 0.35 * max(0.0, float(bands.get("bass", 0.0)))
            )

            # Reconstruct the detector's candidate condition
            # before process() updates its internal state.
            baseline = (
                low_energy
                if detector._baseline is None
                else max(detector._baseline, 0.01)
            )

            previous = (
                low_energy
                if detector._previous_low_energy is None
                else detector._previous_low_energy
            )

            low_increase = max(0.0, low_energy - previous)

            onset_threshold = max(
                detector.minimum_onset,
                baseline * 0.20,
            )

            candidate = (
                low_energy >= detector.minimum_low_energy
                and low_increase >= onset_threshold
            )

            result = detector.process(frame)

            frames += 1
            low_energies.append(low_energy)
            intensities.append(result.intensity)
            onsets.append(result.onset_score)
            processing_times.append(frame.processing_time_ms)

            if candidate:
                candidates += 1

            if candidate and not result.triggered:
                cooldown_rejections += 1

            if result.triggered:
                accepted_events += 1

                elapsed = time.perf_counter() - start

                interval = None
                if event_records:
                    interval = elapsed - event_records[-1]["time"]
                    event_intervals.append(interval)

                event_records.append({
                    "time": elapsed,
                    "interval": interval,
                    "low_energy": result.low_energy,
                    "onset": result.onset_score,
                    "intensity": result.intensity,
                    "transient": result.transient_score,
                })

    except KeyboardInterrupt:
        print("\nTest interrupted.")

    finally:
        capture.stop()

    if start is None:
        print("ERROR: Audio capture could not start.")
        return

    elapsed = time.perf_counter() - start

    if frames == 0:
        print("ERROR: No audio frames received.")
        return

    print("\n========== DIAGNOSTICS ==========")
    print(f"Duration: {elapsed:.2f} s")
    print(f"Frames: {frames}")
    print(f"Candidates: {candidates}")
    print(f"Accepted events: {accepted_events}")
    print(f"Cooldown rejections: {cooldown_rejections}")
    print(f"Events per second: {accepted_events / elapsed:.2f}")

    print("\n--- SIGNAL ---")
    print(f"Average low energy: {mean(low_energies):.4f}")
    print(f"Average onset: {mean(onsets):.4f}")
    print(f"Average intensity: {mean(intensities):.4f}")

    print("\n--- EVENT INTERVALS ---")
    if event_intervals:
        print(f"Average interval: {mean(event_intervals):.3f} s")
        print(f"Median interval: {median(event_intervals):.3f} s")
        print(f"Minimum interval: {min(event_intervals):.3f} s")
        print(f"Maximum interval: {max(event_intervals):.3f} s")
    else:
        print("No event intervals available.")

    print("\n--- PROCESSING ---")
    print(f"Average analyzer time: {mean(processing_times):.3f} ms")
    print(f"Maximum analyzer time: {max(processing_times):.3f} ms")
    print(f"Dropped audio blocks: {capture.dropped_blocks}")

    print("\n--- ACCEPTED EVENT LOG ---")

    for index, event in enumerate(
        event_records[:MAX_EVENTS_TO_DISPLAY], start=1
    ):
        interval_text = (
            f"{event['interval']:.3f}s"
            if event["interval"] is not None
            else "first"
        )

        print(
            f"#{index:02d} | "
            f"time={event['time']:6.2f}s | "
            f"interval={interval_text:>7} | "
            f"low={event['low_energy']:.3f} | "
            f"onset={event['onset']:.3f} | "
            f"intensity={event['intensity']:.3f} | "
            f"transient={event['transient']:.3f}"
        )

    if accepted_events > MAX_EVENTS_TO_DISPLAY:
        remaining = accepted_events - MAX_EVENTS_TO_DISPLAY
        print(f"... and {remaining} more events.")

    print("\n=================================\n")


if __name__ == "__main__":
    main()
