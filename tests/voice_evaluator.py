"""Segment-based evaluation utilities for the isolated Voice Detector."""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
import time
from typing import Any, Iterator, Mapping, Sequence
import wave

import numpy as np

from config import AUDIO
from detectors.voice import VoiceDetector
from engine.analyzer import AudioAnalyzer


_TIMESTAMP_TOLERANCE_SECONDS = 1e-9
_VALID_LABELS = {"voice", "instrumental", "silence"}
_SUPPORTED_PCM_WIDTHS = {1, 2, 3, 4}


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


@dataclass(frozen=True)
class VoiceBlockPrediction:
    start_seconds: float
    end_seconds: float
    active: bool
    intensity: float | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class ClassificationMetrics:
    # Confusion entries are durations in seconds, not counts of blocks.
    tp_seconds: float
    fp_seconds: float
    fn_seconds: float
    tn_seconds: float
    precision: float | None
    recall: float | None
    f1_score: float | None


@dataclass(frozen=True)
class SegmentBoundaryMatch:
    reference_index: int
    prediction_index: int
    onset_error_seconds: float
    offset_error_seconds: float
    absolute_onset_error_seconds: float
    absolute_offset_error_seconds: float


@dataclass(frozen=True)
class VoiceEvaluationReport:
    session: str
    data_status: str
    duration_seconds: float
    block_count: int
    boundary_tolerance_seconds: float
    overall: ClassificationMetrics
    by_content_type: Mapping[str, ClassificationMetrics]
    false_positive_segment_count: int
    false_negative_segment_count: int
    false_positive_segments_per_minute: float
    false_positive_seconds_per_minute: float
    matched_segment_count: int
    mean_absolute_onset_error_ms: float | None
    mean_absolute_offset_error_ms: float | None
    mean_activation_latency_ms: float | None
    mean_deactivation_latency_ms: float | None
    boundary_matches: tuple[SegmentBoundaryMatch, ...]
    evaluation_time_ms: float


@dataclass(frozen=True)
class PcmWavMetadata:
    path: Path
    sha256: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frame_count: int
    duration_seconds: float


@dataclass(frozen=True)
class PcmAudioBlock:
    samples: np.ndarray
    start_seconds: float
    end_seconds: float
    valid_frame_count: int


@dataclass(frozen=True)
class VoiceAudioEvaluation:
    report: VoiceEvaluationReport
    audio: PcmWavMetadata
    source: Mapping[str, Any]
    predictions: tuple[VoiceBlockPrediction, ...]
    audio_read_decode_ms: float
    analyzer_processing_ms: float
    detector_processing_ms: float
    total_processing_ms: float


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
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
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


def load_voice_annotations(path: str | Path) -> VoiceAnnotations:
    """Load a version-1, full-coverage manual segment annotation file."""
    annotation_path = Path(path).resolve()
    data = _read_json(annotation_path)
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
        not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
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
            raise ValueError("Segments must be ordered, contiguous, and non-overlapping.")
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


def _normalize_predictions(
    values: Sequence[VoiceBlockPrediction | Mapping[str, Any]],
    duration_seconds: float,
) -> tuple[VoiceBlockPrediction, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("predictions must be a sequence of block predictions.")
    if not values:
        raise ValueError("predictions must cover the annotated audio duration.")

    normalized: list[VoiceBlockPrediction] = []
    previous_end = 0.0
    for index, raw in enumerate(values):
        if isinstance(raw, VoiceBlockPrediction):
            source = asdict(raw)
        elif isinstance(raw, Mapping):
            source = raw
        else:
            raise ValueError(f"predictions[{index}] must be a block prediction.")

        start = _finite_number(
            source.get("start_seconds"),
            f"predictions[{index}].start_seconds",
        )
        end = _finite_number(
            source.get("end_seconds"),
            f"predictions[{index}].end_seconds",
        )
        active = source.get("active")
        if not isinstance(active, bool):
            raise ValueError(f"predictions[{index}].active must be boolean.")
        if start < 0.0 or end <= start or end > duration_seconds:
            raise ValueError(
                f"predictions[{index}] must have 0 <= start < end <= duration."
            )
        if index == 0 and not math.isclose(
            start,
            0.0,
            rel_tol=0.0,
            abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
        ):
            raise ValueError("The first prediction block must start at zero.")
        if index > 0 and not math.isclose(
            start,
            previous_end,
            rel_tol=0.0,
            abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
        ):
            raise ValueError("Prediction blocks must be ordered and contiguous.")

        diagnostics: dict[str, float | None] = {}
        for field in ("intensity", "confidence"):
            raw_value = source.get(field)
            if raw_value is None:
                diagnostics[field] = None
                continue
            number = _finite_number(raw_value, f"predictions[{index}].{field}")
            if not 0.0 <= number <= 1.0:
                raise ValueError(
                    f"predictions[{index}].{field} must be between zero and one."
                )
            diagnostics[field] = number

        normalized.append(
            VoiceBlockPrediction(
                start_seconds=start,
                end_seconds=end,
                active=active,
                intensity=diagnostics["intensity"],
                confidence=diagnostics["confidence"],
            )
        )
        previous_end = end

    if not math.isclose(
        previous_end,
        duration_seconds,
        rel_tol=0.0,
        abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
    ):
        raise ValueError("Prediction blocks must cover the full duration.")
    return tuple(normalized)


def _confusion_metrics(
    tp_seconds: float,
    fp_seconds: float,
    fn_seconds: float,
    tn_seconds: float,
) -> ClassificationMetrics:
    precision_denominator = tp_seconds + fp_seconds
    recall_denominator = tp_seconds + fn_seconds
    precision = (
        tp_seconds / precision_denominator
        if precision_denominator > 0.0
        else None
    )
    recall = (
        tp_seconds / recall_denominator
        if recall_denominator > 0.0
        else None
    )
    f1_denominator = 2.0 * tp_seconds + fp_seconds + fn_seconds
    f1_score = (
        2.0 * tp_seconds / f1_denominator
        if f1_denominator > 0.0
        else None
    )
    return ClassificationMetrics(
        tp_seconds=tp_seconds,
        fp_seconds=fp_seconds,
        fn_seconds=fn_seconds,
        tn_seconds=tn_seconds,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
    )


def _predicted_voice_segments(
    predictions: Sequence[VoiceBlockPrediction],
) -> tuple[tuple[float, float], ...]:
    result: list[tuple[float, float]] = []
    current_start: float | None = None
    current_end = 0.0
    for prediction in predictions:
        if prediction.active:
            if current_start is None:
                current_start = prediction.start_seconds
            current_end = prediction.end_seconds
        elif current_start is not None:
            result.append((current_start, current_end))
            current_start = None
    if current_start is not None:
        result.append((current_start, current_end))
    return tuple(result)


def _interval_gap(left: tuple[float, float], right: tuple[float, float]) -> float:
    return max(0.0, max(left[0] - right[1], right[0] - left[1]))


def _match_segments(
    references: Sequence[tuple[float, float]],
    predictions: Sequence[tuple[float, float]],
    tolerance_seconds: float,
) -> tuple[tuple[int, int], ...]:
    """Maximize one-to-one segment matches, then minimize boundary error."""
    row_count = len(references) + 1
    column_count = len(predictions) + 1
    actions = array("b", [0]) * (row_count * column_count)
    for i in range(1, row_count):
        actions[i * column_count] = 1
    for j in range(1, column_count):
        actions[j] = 2
    previous_counts = [0] * column_count
    previous_errors = [0.0] * column_count

    for i in range(1, row_count):
        current_counts = [0] * column_count
        current_errors = [0.0] * column_count
        reference = references[i - 1]
        for j in range(1, column_count):
            candidates = [
                (previous_counts[j], previous_errors[j], 1),
                (current_counts[j - 1], current_errors[j - 1], 2),
            ]
            prediction = predictions[j - 1]
            if _interval_gap(reference, prediction) <= tolerance_seconds:
                boundary_error = abs(prediction[0] - reference[0]) + abs(
                    prediction[1] - reference[1]
                )
                candidates.append(
                    (
                        previous_counts[j - 1] + 1,
                        previous_errors[j - 1] + boundary_error,
                        3,
                    )
                )
            best = min(candidates, key=lambda score: (-score[0], score[1], -score[2]))
            current_counts[j], current_errors[j] = best[0], best[1]
            actions[i * column_count + j] = best[2]
        previous_counts = current_counts
        previous_errors = current_errors

    pairs: list[tuple[int, int]] = []
    i = len(references)
    j = len(predictions)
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


def evaluate_voice(
    annotations: VoiceAnnotations,
    predictions: Sequence[VoiceBlockPrediction | Mapping[str, Any]],
    boundary_tolerance_seconds: float | None = None,
) -> VoiceEvaluationReport:
    """Evaluate block activity as duration-weighted confusion and segments.

    Each block prediction is held constant over its [start, end) interval.
    Its overlap with each annotated segment contributes seconds to TP/FP/FN/TN;
    this avoids giving a short final block the same weight as a full block.
    Segment boundary matching is separately one-to-one and maximizes match
    count before minimizing total onset/offset error.
    """
    evaluation_start = time.perf_counter()
    normalized = _normalize_predictions(
        predictions,
        annotations.duration_seconds,
    )
    default_boundary_tolerance = max(
        block.end_seconds - block.start_seconds for block in normalized
    )
    tolerance = (
        default_boundary_tolerance
        if boundary_tolerance_seconds is None
        else _finite_number(
            boundary_tolerance_seconds,
            "boundary_tolerance_seconds",
        )
    )
    if tolerance < 0.0:
        raise ValueError("boundary_tolerance_seconds must be nonnegative.")

    overall = [0.0, 0.0, 0.0, 0.0]  # TP, FP, FN, TN seconds.
    content_counts: dict[str, list[float]] = {}
    segment_index = 0
    for prediction in normalized:
        while (
            segment_index < len(annotations.segments) - 1
            and annotations.segments[segment_index].end_seconds
            <= prediction.start_seconds + _TIMESTAMP_TOLERANCE_SECONDS
        ):
            segment_index += 1

        current_index = segment_index
        while current_index < len(annotations.segments):
            segment = annotations.segments[current_index]
            if segment.start_seconds >= prediction.end_seconds:
                break
            overlap = min(
                prediction.end_seconds,
                segment.end_seconds,
            ) - max(
                prediction.start_seconds,
                segment.start_seconds,
            )
            if overlap > 0.0:
                is_voice = segment.label == "voice"
                if prediction.active and is_voice:
                    metric_index = 0
                elif prediction.active:
                    metric_index = 1
                elif is_voice:
                    metric_index = 2
                else:
                    metric_index = 3
                overall[metric_index] += overlap
                counts = content_counts.setdefault(
                    segment.content_type,
                    [0.0, 0.0, 0.0, 0.0],
                )
                counts[metric_index] += overlap
            current_index += 1

    reference_segments = tuple(
        (segment.start_seconds, segment.end_seconds)
        for segment in annotations.segments
        if segment.label == "voice"
    )
    predicted_segments = _predicted_voice_segments(normalized)
    pairs = _match_segments(
        reference_segments,
        predicted_segments,
        tolerance,
    )
    boundary_matches = tuple(
        SegmentBoundaryMatch(
            reference_index=reference_index,
            prediction_index=prediction_index,
            onset_error_seconds=(
                predicted_segments[prediction_index][0]
                - reference_segments[reference_index][0]
            ),
            offset_error_seconds=(
                predicted_segments[prediction_index][1]
                - reference_segments[reference_index][1]
            ),
            absolute_onset_error_seconds=abs(
                predicted_segments[prediction_index][0]
                - reference_segments[reference_index][0]
            ),
            absolute_offset_error_seconds=abs(
                predicted_segments[prediction_index][1]
                - reference_segments[reference_index][1]
            ),
        )
        for reference_index, prediction_index in pairs
    )

    matched_references = {match.reference_index for match in boundary_matches}
    matched_predictions = {match.prediction_index for match in boundary_matches}
    false_positive_segment_count = len(predicted_segments) - len(matched_predictions)
    false_negative_segment_count = len(reference_segments) - len(matched_references)
    matched_count = len(boundary_matches)
    mean_abs_onset = (
        1000.0
        * sum(match.absolute_onset_error_seconds for match in boundary_matches)
        / matched_count
        if matched_count
        else None
    )
    mean_abs_offset = (
        1000.0
        * sum(match.absolute_offset_error_seconds for match in boundary_matches)
        / matched_count
        if matched_count
        else None
    )
    mean_activation_latency = (
        1000.0
        * sum(match.onset_error_seconds for match in boundary_matches)
        / matched_count
        if matched_count
        else None
    )
    mean_deactivation_latency = (
        1000.0
        * sum(match.offset_error_seconds for match in boundary_matches)
        / matched_count
        if matched_count
        else None
    )
    report = VoiceEvaluationReport(
        session=annotations.session,
        data_status=annotations.data_status,
        duration_seconds=annotations.duration_seconds,
        block_count=len(normalized),
        boundary_tolerance_seconds=tolerance,
        overall=_confusion_metrics(*overall),
        by_content_type={
            name: _confusion_metrics(*values)
            for name, values in sorted(content_counts.items())
        },
        false_positive_segment_count=false_positive_segment_count,
        false_negative_segment_count=false_negative_segment_count,
        false_positive_segments_per_minute=(
            false_positive_segment_count
            / annotations.duration_seconds
            * 60.0
        ),
        false_positive_seconds_per_minute=(
            overall[1] / annotations.duration_seconds * 60.0
        ),
        matched_segment_count=matched_count,
        mean_absolute_onset_error_ms=mean_abs_onset,
        mean_absolute_offset_error_ms=mean_abs_offset,
        mean_activation_latency_ms=mean_activation_latency,
        mean_deactivation_latency_ms=mean_deactivation_latency,
        boundary_matches=boundary_matches,
        evaluation_time_ms=(time.perf_counter() - evaluation_start) * 1000.0,
    )
    return report


def _wav_info(path: str | Path) -> tuple[int, int, int, int, str]:
    try:
        with wave.open(str(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            compression = wav_file.getcomptype()
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError(f"Could not read PCM WAV file {path}: {exc}.") from exc

    if compression != "NONE":
        raise ValueError("Only uncompressed PCM WAV audio is supported.")
    if sample_width not in _SUPPORTED_PCM_WIDTHS:
        raise ValueError(
            f"Unsupported PCM sample width: {sample_width} bytes."
        )
    if sample_rate != AUDIO.sample_rate:
        raise ValueError(
            f"WAV sample rate must be {AUDIO.sample_rate} Hz; got {sample_rate}."
        )
    if channels != AUDIO.channels:
        raise ValueError(
            f"WAV channel count must be {AUDIO.channels}; got {channels}."
        )
    if frame_count <= 0:
        raise ValueError("WAV file contains no audio frames.")
    return channels, sample_rate, sample_width, frame_count, compression


def inspect_pcm_wav(path: str | Path) -> PcmWavMetadata:
    """Inspect supported PCM WAV metadata and compute its reproducibility hash."""
    audio_path = Path(path).resolve()
    channels, sample_rate, sample_width, frame_count, _ = _wav_info(audio_path)
    digest = hashlib.sha256()
    try:
        with audio_path.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"Could not hash WAV file {audio_path}: {exc}.") from exc
    return PcmWavMetadata(
        path=audio_path,
        sha256=digest.hexdigest(),
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        frame_count=frame_count,
        duration_seconds=frame_count / sample_rate,
    )


def _decode_pcm(raw_data: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        samples = np.frombuffer(raw_data, dtype=np.uint8).astype(np.float32)
        return (samples - 128.0) / 128.0
    if sample_width == 2:
        return (
            np.frombuffer(raw_data, dtype="<i2").astype(np.float32)
            / 32768.0
        )
    if sample_width == 3:
        bytes_by_sample = np.frombuffer(raw_data, dtype=np.uint8)
        if bytes_by_sample.size % 3:
            raise ValueError("WAV data ends in a partial 24-bit sample.")
        triples = bytes_by_sample.reshape(-1, 3).astype(np.int32)
        samples = (
            triples[:, 0]
            | (triples[:, 1] << 8)
            | (triples[:, 2] << 16)
        )
        samples = np.where(samples & 0x800000, samples - 0x1000000, samples)
        return samples.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return (
            np.frombuffer(raw_data, dtype="<i4").astype(np.float32)
            / 2147483648.0
        )
    raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes.")


def iter_pcm_wav_blocks(path: str | Path) -> Iterator[PcmAudioBlock]:
    """Yield zero-padded configured-size blocks from a supported PCM WAV."""
    _, sample_rate, sample_width, frame_count, _ = _wav_info(path)
    frame_offset = 0
    try:
        with wave.open(str(path), "rb") as wav_file:
            while frame_offset < frame_count:
                requested_frames = min(AUDIO.block_size, frame_count - frame_offset)
                raw_data = wav_file.readframes(requested_frames)
                samples = _decode_pcm(raw_data, sample_width)
                if samples.size % AUDIO.channels:
                    raise ValueError("WAV block has an incomplete audio frame.")
                frames = samples.reshape(-1, AUDIO.channels)
                valid_frames = frames.shape[0]
                if valid_frames != requested_frames:
                    raise ValueError("WAV ended before its declared frame count.")

                block = np.zeros(
                    (AUDIO.block_size, AUDIO.channels),
                    dtype=np.float32,
                )
                block[:valid_frames] = frames
                start_seconds = frame_offset / sample_rate
                frame_offset += valid_frames
                end_seconds = frame_offset / sample_rate
                yield PcmAudioBlock(
                    samples=block,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    valid_frame_count=valid_frames,
                )
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError(f"Could not decode PCM WAV file {path}: {exc}.") from exc


def evaluate_pcm_wav(
    annotations: VoiceAnnotations,
    audio_path: str | Path | None = None,
    boundary_tolerance_seconds: float | None = None,
) -> VoiceAudioEvaluation:
    """Run AudioAnalyzer and VoiceDetector over a local PCM WAV, then score it."""
    total_start = time.perf_counter()
    chosen_path = (
        Path(audio_path)
        if audio_path is not None
        else Path(str(annotations.source["audio_path"]))
    )
    if not chosen_path.is_absolute() and audio_path is None:
        chosen_path = annotations.annotation_path.parent / chosen_path

    io_start = time.perf_counter()
    metadata = inspect_pcm_wav(chosen_path)
    audio_read_decode_ms = (time.perf_counter() - io_start) * 1000.0
    if not math.isclose(
        metadata.duration_seconds,
        annotations.duration_seconds,
        rel_tol=0.0,
        abs_tol=_TIMESTAMP_TOLERANCE_SECONDS,
    ):
        raise ValueError(
            "Annotation duration does not match the WAV duration within "
            "half a sample."
        )
    expected_hash = annotations.source.get("sha256")
    if expected_hash is not None and expected_hash.lower() != metadata.sha256:
        raise ValueError("source.sha256 does not match the selected WAV file.")

    analyzer = AudioAnalyzer()
    detector = VoiceDetector()
    predictions: list[VoiceBlockPrediction] = []
    analyzer_processing_ms = 0.0
    detector_processing_ms = 0.0
    iterator = iter_pcm_wav_blocks(metadata.path)
    while True:
        io_start = time.perf_counter()
        try:
            audio_block = next(iterator)
        except StopIteration:
            audio_read_decode_ms += (time.perf_counter() - io_start) * 1000.0
            break
        audio_read_decode_ms += (time.perf_counter() - io_start) * 1000.0

        analyzer_start = time.perf_counter()
        frame = analyzer.analyze(audio_block.samples)
        analyzer_processing_ms += (time.perf_counter() - analyzer_start) * 1000.0

        detector_start = time.perf_counter()
        result = detector.process(
            frame,
            dt_seconds=audio_block.end_seconds - audio_block.start_seconds,
        )
        detector_processing_ms += (time.perf_counter() - detector_start) * 1000.0
        predictions.append(
            VoiceBlockPrediction(
                start_seconds=audio_block.start_seconds,
                end_seconds=audio_block.end_seconds,
                active=result.active,
                intensity=result.intensity,
                confidence=result.confidence,
            )
        )

    report = evaluate_voice(
        annotations,
        predictions,
        boundary_tolerance_seconds=boundary_tolerance_seconds,
    )
    return VoiceAudioEvaluation(
        report=report,
        audio=metadata,
        source=dict(annotations.source),
        predictions=tuple(predictions),
        audio_read_decode_ms=audio_read_decode_ms,
        analyzer_processing_ms=analyzer_processing_ms,
        detector_processing_ms=detector_processing_ms,
        total_processing_ms=(time.perf_counter() - total_start) * 1000.0,
    )


def evaluation_to_dict(result: VoiceAudioEvaluation) -> dict[str, Any]:
    """Create a JSON-ready result including predictions and separated timings."""
    return {
        "schema_version": 1,
        "session": result.report.session,
        "data_status": result.report.data_status,
        "duration_seconds": result.report.duration_seconds,
        "source": dict(result.source),
        "audio": {
            "path": str(result.audio.path),
            "sha256": result.audio.sha256,
            "sample_rate": result.audio.sample_rate,
            "channels": result.audio.channels,
            "sample_width_bytes": result.audio.sample_width_bytes,
            "frame_count": result.audio.frame_count,
        },
        "predictions": [asdict(prediction) for prediction in result.predictions],
        "metrics": asdict(result.report),
        "timings_ms": {
            "audio_read_decode": result.audio_read_decode_ms,
            "analyzer": result.analyzer_processing_ms,
            "voice_detector": result.detector_processing_ms,
            "metric_evaluation": result.report.evaluation_time_ms,
            "total": result.total_processing_ms,
        },
    }


def write_evaluation_report(path: str | Path, result: VoiceAudioEvaluation) -> None:
    """Write a report without replacing an earlier result."""
    output_path = Path(path)
    try:
        with output_path.open("x", encoding="utf-8") as output_file:
            json.dump(
                evaluation_to_dict(result),
                output_file,
                indent=2,
                allow_nan=False,
            )
            output_file.write("\n")
    except FileExistsError:
        raise
    except OSError as exc:
        raise ValueError(f"Could not write evaluation report {output_path}: {exc}.") from exc
