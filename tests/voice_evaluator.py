"""Compatibility facade for the production Voice evaluation APIs."""

from annotations.voice import (
    VoiceAnnotations,
    VoiceSegment,
    load_voice_annotations,
)
from evaluation.voice import (
    ClassificationMetrics,
    PcmAudioBlock,
    PcmWavMetadata,
    SegmentBoundaryMatch,
    VoiceAudioEvaluation,
    VoiceBlockPrediction,
    VoiceEvaluationReport,
    _decode_pcm,
    evaluate_pcm_wav,
    evaluate_voice,
    evaluation_to_dict,
    inspect_pcm_wav,
    iter_pcm_wav_blocks,
    write_evaluation_report,
)

__all__ = [
    "ClassificationMetrics",
    "PcmAudioBlock",
    "PcmWavMetadata",
    "SegmentBoundaryMatch",
    "VoiceAnnotations",
    "VoiceAudioEvaluation",
    "VoiceBlockPrediction",
    "VoiceEvaluationReport",
    "evaluate_pcm_wav",
    "evaluate_voice",
    "evaluation_to_dict",
    "inspect_pcm_wav",
    "iter_pcm_wav_blocks",
    "load_voice_annotations",
    "write_evaluation_report",
]
