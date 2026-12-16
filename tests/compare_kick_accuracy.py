"""Compare v0.2/v0.3 detections against manually annotated kick timestamps.

No audio is captured or played. Prepare a detection JSON and an annotation
JSON, then run:
    python -m tests.compare_kick_accuracy \
        --annotations tests/annotations/demo_example.json \
        --detections tests/annotations/demo_detections.json

The bundled files are demonstration-only, not measured audio or ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from annotations.kick import load_kick_annotations as load_annotations
from evaluation.kick import (
    EvaluationReport,
    evaluate_annotations,
    load_detection_events,
    report_to_dict,
)


def _format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def print_report(report: EvaluationReport) -> None:
    print("\nNOVARE AI — KICK DETECTOR ACCURACY EVALUATION")
    print(f"Session: {report.session}")
    print(f"Data status: {report.data_status}")
    print(f"Duration: {report.duration_seconds:.3f} s")
    print(f"Tolerance: {report.tolerance_ms:g} ms")
    print(f"Annotated reference kicks: {report.reference_count}")
    print()
    headers = (
        "Detector",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1",
        "Mean abs error (ms)",
    )
    rows = [
        (
            result.detector,
            str(result.tp),
            str(result.fp),
            str(result.fn),
            _format_metric(result.precision),
            _format_metric(result.recall),
            _format_metric(result.f1_score),
            _format_metric(result.mean_absolute_error_ms),
        )
        for result in report.results
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print(" | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(row[index].ljust(widths[index]) for index in range(len(row))))

    for result in report.results:
        print(f"\n{result.detector}:")
        print(f"  Total detections: {result.detection_count}")
        print(f"  Matched events: {result.tp}")
        print(f"  Unmatched detections: {len(result.unmatched_detection_indices)}")
        print(f"  Unmatched references: {len(result.unmatched_reference_indices)}")
        print(f"  Total unmatched events: {result.unmatched_event_count}")
        print(
            "  Confidence values are not interpreted as probabilities."
        )
    if report.data_status == "demonstration":
        print("\nDEMONSTRATION ONLY — these values are not measurements.")
    else:
        print("\nMetrics are valid only for the supplied manual annotations.")
    print("===============================================\n")


def _jsonable(report: EvaluationReport) -> dict[str, Any]:
    return report_to_dict(report)


def export_json(report: EvaluationReport, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(_jsonable(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def export_csv(report: EvaluationReport, path: str | Path) -> None:
    fields = (
        "session",
        "data_status",
        "duration_seconds",
        "tolerance_ms",
        "detector",
        "tp",
        "fp",
        "fn",
        "detection_count",
        "reference_count",
        "precision",
        "recall",
        "f1_score",
        "mean_absolute_error_ms",
        "unmatched_detection_count",
        "unmatched_reference_count",
    )
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in report.results:
            writer.writerow(
                {
                    "session": report.session,
                    "data_status": report.data_status,
                    "duration_seconds": report.duration_seconds,
                    "tolerance_ms": report.tolerance_ms,
                    "detector": result.detector,
                    "tp": result.tp,
                    "fp": result.fp,
                    "fn": result.fn,
                    "detection_count": result.detection_count,
                    "reference_count": result.reference_count,
                    "precision": result.precision,
                    "recall": result.recall,
                    "f1_score": result.f1_score,
                    "mean_absolute_error_ms": result.mean_absolute_error_ms,
                    "unmatched_detection_count": len(
                        result.unmatched_detection_indices
                    ),
                    "unmatched_reference_count": len(
                        result.unmatched_reference_indices
                    ),
                }
            )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate timestamped kick detections against manual annotations."
        )
    )
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--detections", required=True, type=Path)
    parser.add_argument(
        "--tolerance-ms",
        type=float,
        help="Override the temporal tolerance stored in the annotations.",
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="Optional output file with .json or .csv extension.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        annotations = load_annotations(args.annotations, args.tolerance_ms)
        detection_session, detection_status, detections = load_detection_events(
            args.detections
        )
        if annotations.session != detection_session:
            raise ValueError("Annotation and detection session names do not match.")
        report = evaluate_annotations(
            annotations,
            detections,
            detection_data_status=detection_status,
        )
        print_report(report)
        if args.export:
            suffix = args.export.suffix.lower()
            if suffix == ".json":
                export_json(report, args.export)
            elif suffix == ".csv":
                export_csv(report, args.export)
            else:
                raise ValueError("--export path must end in .json or .csv.")
            print(f"Exported report: {args.export}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
if __name__ == "__main__":
    raise SystemExit(main())
