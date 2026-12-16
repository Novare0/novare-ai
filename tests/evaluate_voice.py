"""Command-line runner for offline Voice Detector evaluation on PCM WAV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from annotations.voice import load_voice_annotations
from evaluation.voice import (
    evaluation_to_dict,
    evaluate_pcm_wav,
    write_evaluation_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Voice Detector block activity against manual "
            "voice/instrument/silence segments."
        )
    )
    parser.add_argument(
        "--annotations",
        required=True,
        type=Path,
        help="Version-1 voice segment annotation JSON.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Override source.audio_path from the annotation file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write a JSON report without replacing an existing file.",
    )
    parser.add_argument(
        "--boundary-tolerance-ms",
        type=float,
        help="Segment matching tolerance; defaults to the longest prediction block.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tolerance_seconds = (
        None
        if args.boundary_tolerance_ms is None
        else args.boundary_tolerance_ms / 1000.0
    )

    try:
        annotations = load_voice_annotations(args.annotations)
        result = evaluate_pcm_wav(
            annotations,
            audio_path=args.audio,
            boundary_tolerance_seconds=tolerance_seconds,
        )
        if args.output is not None:
            write_evaluation_report(args.output, result)
            print(f"JSON report written: {args.output}")
        else:
            print(json.dumps(evaluation_to_dict(result), indent=2, allow_nan=False))
        if "demonstration" in result.report.data_status.lower():
            print(
                "DEMONSTRATION ONLY: these results are not measurements from "
                "real manually annotated audio.",
                file=sys.stderr,
            )
        print(
            f"Duration {result.report.duration_seconds:.3f}s | "
            f"TP {result.report.overall.tp_seconds:.3f}s | "
            f"FP {result.report.overall.fp_seconds:.3f}s | "
            f"FN {result.report.overall.fn_seconds:.3f}s | "
            f"F1 {result.report.overall.f1_score}",
            file=sys.stderr,
        )
        print(
            "Evaluation cost: "
            f"{result.report.evaluation_time_ms:.3f} ms; "
            f"detector cost: {result.detector_processing_ms:.3f} ms.",
            file=sys.stderr,
        )
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
