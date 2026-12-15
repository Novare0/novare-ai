import time
from statistics import mean

from audio.capture import AudioCapture
from engine.analyzer import AudioAnalyzer
from detectors.kick import KickDetector


DURATION_SECONDS = 20


def main():
    capture = AudioCapture()
    analyzer = AudioAnalyzer()
    detector = KickDetector()

    events = 0
    frames = 0

    intensities = []
    onsets = []
    processing_times = []

    print("\nNOVARE AI - LIVE KICK TEST")
    print("Reference: Get Lucky - Daft Punk")
    print(f"Analyzing for {DURATION_SECONDS} seconds...\n")

    try:
        capture.start()
        start = time.perf_counter()

        while time.perf_counter() - start < DURATION_SECONDS:
            block = capture.get_block(timeout=1.0)

            if block is None:
                continue

            frame = analyzer.analyze(block)
            result = detector.process(frame)

            frames += 1

            if result.triggered:
                events += 1

            intensities.append(result.intensity)
            onsets.append(result.onset_score)
            processing_times.append(frame.processing_time_ms)

    except KeyboardInterrupt:
        print("\nTest interrupted.")

    finally:
        capture.stop()

    elapsed = time.perf_counter() - start

    if frames == 0:
        print("ERROR: No audio frames received.")
        return

    print("\n========== RESULTS ==========")
    print(f"Duration: {elapsed:.2f} seconds")
    print(f"Frames: {frames}")
    print(f"Events detected: {events}")
    print(f"Events per second: {events / elapsed:.2f}")
    print(f"Average intensity: {mean(intensities):.4f}")
    print(f"Average onset: {mean(onsets):.4f}")
    print(f"Average analyzer time: {mean(processing_times):.3f} ms")
    print(f"Maximum analyzer time: {max(processing_times):.3f} ms")
    print("=============================\n")


if __name__ == "__main__":
    main()
