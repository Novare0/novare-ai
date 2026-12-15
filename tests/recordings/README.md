# LIVE kick event recordings

`test_kick_genres.py` writes one uniquely named JSON file per started capture
session in this directory. `capture_status` is `completed`, `empty`,
`interrupted`, or `failed`; `stop_status` separately records whether capture
shutdown succeeded. An empty capture has no processed audio blocks and is
never marked `completed`. The file contains numeric
`detected_events` arrays compatible with `tests.compare_kick_accuracy` and
parallel `event_details` arrays with per-event intensity and heuristic
confidence. Files are created exclusively; existing recordings are never
replaced.

`elapsed_seconds` is measured from the monotonic session start immediately
before `AudioCapture.start()`. Each event uses the monotonic timestamp taken
when the capture thread finishes reading that block. `duration` uses the same
session origin and ends before capture shutdown; block times describe read
completion, not the audio device's sample-acquisition time.

Recordings are generated locally when a user runs a LIVE session. No audio
capture is performed by the exporter or its unit tests.
