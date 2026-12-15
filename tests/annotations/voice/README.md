# Voice Detector manual segment annotations

This directory contains schema guidance and a schema-only demonstration. The
demonstration is **not real audio ground truth** and must not be used to claim
detector accuracy.

## Annotation format

Create one JSON file per audio session:

```json
{
  "schema_version": 1,
  "session": "local-track-session-01",
  "data_status": "demonstration_only",
  "duration_seconds": 12.345,
  "source": {
    "audio_path": "track.wav",
    "provenance": "Schema illustration only; replace with real provenance."
  },
  "segments": [
    {
      "start_seconds": 0.0,
      "end_seconds": 3.2,
      "label": "instrumental",
      "content_type": "acoustic_music"
    },
    {
      "start_seconds": 3.2,
      "end_seconds": 8.7,
      "label": "voice",
      "content_type": "singing_with_instruments"
    },
    {
      "start_seconds": 8.7,
      "end_seconds": 12.345,
      "label": "silence",
      "content_type": "silence"
    }
  ]
}
```

The values above illustrate the schema only and are not real annotations.
Replace them with observations from the actual local audio, and change
`data_status` to `manual_annotations` only after a person has labeled that
recording.
`duration_seconds` must equal the WAV frame count divided by its sample rate.
Times are seconds from the beginning of that file. Segments must be sorted,
non-overlapping, gap-free, start at 0, and cover the full duration. Use:

- `label`: `voice`, `instrumental`, or `silence`.
- `content_type`: a descriptive value such as `singing_solo`,
  `singing_with_instruments`, `harmonic_instruments`, `electronic_music`,
  `acoustic_music`, or `silence`.
- `source.audio_path`: a path relative to the annotation JSON, or an absolute
  local path. `--audio` can override it at run time.
- `source.provenance`: where the file came from and who annotated it. Do not
  include copyrighted audio in the repository.
- `source.sha256`: optional, but recommended; when supplied, the evaluator
  checks it against the selected WAV.

Record a new segment whenever the vocal/non-vocal label or the content type
changes. Use `voice` only while singing is audible. Mark instrumental
accompaniment during singing as `voice` with a content type such as
`singing_with_instruments`; the metric is vocal activity, not source
separation.

## Running an evaluation

The project currently has no implementation in `audio/file_loader.py`. The
test-side evaluator therefore reads uncompressed PCM WAV with Python's
standard-library `wave` module, then passes configured-size blocks to the
existing `AudioAnalyzer` and `VoiceDetector`.

Supported input is stereo, 48 kHz PCM WAV with 8-, 16-, 24-, or 32-bit integer
samples. No resampling, channel conversion, audio playback, capture, or
download is performed. Convert a source file outside the evaluator if needed,
and annotate the converted file's exact duration. The source hash identifies
the file actually evaluated.

The final short WAV block, if present, is zero-padded for `AudioAnalyzer`;
its prediction interval and detector `dt_seconds` cover only the original
samples.

```bash
python -m tests.evaluate_voice \
  --annotations tests/annotations/voice/my-session.json \
  --audio /path/to/local-stereo-48k-pcm.wav \
  --output tests/annotations/voice/my-session-results.json
```

If `--audio` is omitted, `source.audio_path` is resolved relative to the
annotation file. The report output is exclusive: an existing report is never
replaced. Omit `--output` to print the JSON report to stdout.

The report stores the WAV hash, metadata, per-block predictions, metrics, and
separate audio read/decode, analyzer, detector, and metric-evaluation times.
The evaluation timing excludes `AudioAnalyzer` and `VoiceDetector` execution.

## Metric definitions

Each detector prediction is treated as constant over its `[start, end)` block
interval. TP, FP, FN, and TN are **seconds of overlap**, not block counts:
each block is intersected with reference segments and its duration is
accumulated by the reference `label`. Precision, recall, and F1 use those
duration totals. This avoids giving a short final padded block the same weight
as a full block.

Consecutive active blocks form a predicted voice segment. Segment boundary
matching is one-to-one, maximizing the number of matches and then minimizing
the total absolute onset-plus-offset error. By default, candidate segments may
be separated by at most the longest prediction block; override this with
`--boundary-tolerance-ms`. Unmatched predicted segments are false-positive
segments; unmatched references are false-negative segments.

- `false_positive_segments_per_minute` is unmatched predicted segments per
  audio minute.
- `false_positive_seconds_per_minute` is false-positive activity duration per
  audio minute.
- Mean absolute onset/offset errors measure boundary accuracy on matched
  segments.
- Activation/deactivation latency is signed predicted boundary minus
  annotated boundary; positive means late, negative means early.
- `by_content_type` applies the same duration-weighted classification metrics
  within each annotated content type.

Classification precision and segment boundary timing are distinct metrics.
Confidence is preserved in predictions for inspection only; it is never
interpreted as a probability or used as a correctness score.

As a timing reference only, metric evaluation over a synthetic 60-second
timeline (1,407 prediction blocks and 16 annotations) took a median 21.20 ms
over 9 runs on Python 3.14.10 / NumPy 2.5.5, x86_64. This excludes audio
decoding, `AudioAnalyzer`, and `VoiceDetector`; it is not a recognition result
or a performance guarantee for the Celeron target.

## Data integrity and first samples

Keep annotated sessions separate and retain provenance. Include sung vocals
alone and with accompaniment, harmonic instrumental passages without voice,
electronic and acoustic music, and true pauses/silence. Use more than one
track per style before drawing conclusions. Do not label an example or a
synthetic waveform as real ground truth.

`demo_example.json` demonstrates the schema only and is marked
`demonstration_only`. Replace its placeholder provenance and segments rather
than treating its labels as measured data. When replacing it with real manual
annotations, set `data_status` to `manual_annotations`.
