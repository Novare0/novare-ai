# Manual kick annotations

Create one JSON file per captured session. Timestamps are seconds from the
start of that capture and must be strictly increasing, unique, finite, and
within `duration`.

```json
{
  "session": "acoustic-drums",
  "duration": 20.05,
  "tolerance_ms": 100,
  "reference_kicks": [0.234, 0.734, 1.234],
  "data_status": "manual_annotations"
}
```

The values above only illustrate the file format; they are not annotations
from a real recording. Mark demonstration data with
`"data_status": "demonstration"` so reports remain visibly labeled.

For each session, create a separate detection JSON with the same `session`:

```json
{
  "session": "acoustic-drums",
  "data_status": "captured_detection_events",
  "detected_events": {
    "v0.2": [0.250, 0.740],
    "v0.3": [0.238, 0.739]
  }
}
```

Detection times are event timestamps in capture-relative seconds, not
confidence scores. Keep both detector outputs from the same capture if they
are being compared. Detection lists must be in chronological order; equal
timestamps are allowed so duplicate detections count as separate events.

Evaluate and optionally export:

```bash
python -m tests.compare_kick_accuracy \
  --annotations tests/annotations/acoustic-drums.json \
  --detections path/to/acoustic-drums-detections.json \
  --export acoustic-drums-results.json
```

Use `--tolerance-ms 80` to override the annotation file's tolerance. A
different annotation file should be used for each track/session. Do not
interpret demonstration values as measured detector performance.
