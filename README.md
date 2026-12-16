# NOVARE AI

NOVARE AI is an experimental, local-first project for analyzing music and
exploring component-aware visualization with physical LEDs. It contains
block-based audio analysis, heuristic Voice and Kick detector prototypes, and
local tools for managing and validating evaluation datasets.

The project is under active development. The command-line entry point does
not yet run an end-to-end live analysis or Arduino visualization pipeline.

## Project vision

The long-term goal is to analyze local or live music on modest hardware,
identify components such as voice, melody, kick, drums, and bass/808, and use
those results to drive a physical visualization. The design prioritizes local
processing, low resource use, reusable evaluation data, and explicit
measurement over unsupported accuracy claims.

Local model inference is a future direction, not a current capability. No
trained model is included or loaded by this repository.

## Key features

### Implemented

- Audio capture through the system `parec` executable, with a bounded queue
  and background reader thread.
- Configured 48 kHz stereo blocks and NumPy-based preprocessing, FFT features,
  spectral band proportions, and an `AnalysisFrame` interface.
- Heuristic Kick Detector v0.2 and v0.3 implementations, plus an experimental
  Voice activity detector. Their outputs are not probabilistic classifications.
- A local SQLite Dataset Manager for PCM WAV metadata, SHA-256 identity,
  paths, categories, partitions, interval annotations, and annotation-document
  references.
- Dataset Collection lifecycle/provenance tracking and Dataset Validator
  checks for structural readiness.
- Offline Voice and Kick evaluation utilities that reuse their existing
  annotation formats.

### Experimental and not integrated end-to-end

- Kick v0.3 and the manual LIVE comparison tools require further evaluation on
  independently annotated real audio. Synthetic tests do not establish
  precision or recall.
- The Voice detector is a lightweight vocal-like activity heuristic. Its
  available features cannot reliably distinguish singing from harmonic
  instruments.
- `main.py` currently provides startup diagnostics only. It does not start
  capture, run detectors, or connect to an Arduino.

## Architecture overview

`audio/capture.py` reads system audio via `parec`; `audio/preprocessing.py`
converts configured audio blocks into spectral and amplitude features;
`engine/analyzer.py` packages those features as `AnalysisFrame`. Detectors
consume frames independently. Dataset management and validation live under
`dataset/`; offline evaluator helpers and test fixtures live under `tests/`.

The currently implemented analysis path is not a complete application
orchestrator. The fusion, mapping, user-interface, Arduino transport, and
several detector modules are empty placeholders.

## Current implementation status

| Area | Status |
| --- | --- |
| Audio capture and block analysis | Implemented as separate modules; capture needs a working local PulseAudio-compatible source |
| Kick v0.2 / v0.3 | Heuristic prototypes; v0.3 has a pytest-based unit module |
| Voice detector | Experimental heuristic; not a reliable voice/instrument classifier |
| Dataset Manager / Collection / Validator | Implemented for local PCM WAV and existing Voice/Kick annotation formats |
| Offline Voice / Kick evaluation | Implemented in test-side utilities; requires suitable annotations and audio |
| Bass, drums, melody detectors | Not implemented; source files are empty |
| AI inference and model management | Not implemented; source files are empty and the model manifest is empty |
| Dashboard, library, fusion, mapping, Arduino transport | Not implemented; source files are empty |
| End-to-end live application | Not implemented |

No published evaluation with independently reviewed reference annotations is
provided here. Demo annotations and synthetic test signals are examples or
test fixtures, not real-world accuracy evidence.

## Project structure

```text
audio/       System capture and audio preprocessing; other modules are placeholders
config.py    Audio, processing, model-path, and Arduino configuration
dataset/     SQLite manager, collection workflow, and structural validator
cache/       Empty cache-package placeholders; local runtime data remains ignored
detectors/   Voice and Kick prototypes; bass/drums/melody files are empty
engine/      AnalysisFrame and smoothing; fusion/mapping files are empty
hardware/    Arduino transport placeholder
interface/   Dashboard and library placeholders
ai/          Inference/model-management placeholders
models/      Empty JSON model-version manifest; no model weights
tests/       Unit tests, manual evaluators, schemas, demo fixtures, and recording notes
docs/        Dataset and Voice documentation; architecture/protocol files are empty
main.py      Startup and environment diagnostics
```

Several empty package `__init__.py` files are package markers and can remain
empty. The other empty modules, test files, and documents are pending
placeholders; their presence does not indicate implemented functionality.

## Requirements

- Python 3.11 or newer is accepted by the startup diagnostic. This is not a
  formal support matrix. The current development environment is Python 3.14.10.
- NumPy is the only external dependency imported by the implemented runtime
  audio and detector path.
- `parec` is a system executable required to start live audio capture; its
  availability depends on the local PulseAudio/PipeWire setup.
- PySerial is not required by the audio-analysis or dataset modules. It is
  checked by `main.py --check` as an optional hardware diagnostic. Its absence
  produces a warning and does not fail the core check. The Arduino transport
  is not yet implemented. Install PySerial only if needed for that diagnostic,
  using `requirements-hardware.txt`.
- `pactl` and Tkinter are optional diagnostics. Tkinter is part of Python's
  standard library when provided by the system build.
- `pytest` is used by `tests/test_kick_v03.py`; most other tests use the
  standard-library `unittest` runner.

No SciPy, PyAudio, scikit-learn, PyTorch, TensorFlow, cloud SDK, or model
package is required by the inspected code. Dependency versions are not pinned;
Python 3.14 is exercised in the current development environment, but there is
no published compatibility matrix.

## Installation

```bash
git clone https://github.com/Novare0/novare-ai.git
cd novare-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For development tests, install `requirements-dev.txt` instead (it includes
the runtime requirements). `requirements-hardware.txt` is an optional
diagnostic dependency group. This repository does not automatically install
system audio tools or configure an audio monitor.

## Usage

Show the implemented entry-point options:

```bash
python main.py --help
python main.py --check
```

`python main.py` initializes runtime directories and prints a startup message;
it does not begin audio capture or hardware communication. `--check` reports
separate core, LIVE audio, and hardware results using `PASS`, `WARNING`, and
`FAIL`. On normal completion, it exits non-zero only when a core requirement
(Python 3.11+ or NumPy) fails. Missing optional tools do not block the core
check.

Unlike normal startup, `python main.py --check` does not create directories,
databases, or files. It does not start capture, query or verify the configured
audio source, or open serial ports. `parec` availability is only an executable
check; a passing result does not prove a working audio stream or Arduino
connection.

Inspect the Dataset Validator CLI:

```bash
python -m dataset.validator --help
```

To validate a catalog, first create/populate it through `DatasetManager`, then
pass the existing database path. The validator CLI deliberately does not
create a missing catalog:

```bash
python -m dataset.validator \
  --detector voice \
  --database path/to/existing-catalog.sqlite3 \
  --output voice-validation-report.json
```

Offline evaluation entry points:

```bash
python -m tests.evaluate_voice \
  --annotations path/to/voice-annotations.json \
  --audio path/to/local-stereo-48k-pcm.wav

python -m tests.compare_kick_accuracy \
  --annotations path/to/kick-annotations.json \
  --detections path/to/kick-detections.json
```

A manual LIVE comparison of Kick v0.2 and v0.3 is available separately. It
expects the user to play audio and requires a configured, working `parec`
source; it does not play or download music:

```bash
python -m tests.test_kick_genres --session get-lucky --duration 20
```

The default monitor source in `config.py` is machine-specific and may need to
be changed for the local system.

## Testing

Run the non-LIVE regression suites with `unittest`:

```bash
python -m unittest \
  tests.test_audio \
  tests.test_voice \
  tests.test_kick \
  tests.test_dataset_manager \
  tests.test_dataset_collection \
  tests.test_dataset_validator \
  tests.test_voice_evaluator \
  tests.test_kick_evaluator \
  tests.test_live_event_recorder \
  tests.test_smoothing \
  tests.test_diagnostics
```

Run the pytest-based Kick v0.3 tests separately after installing development
requirements:

```bash
python -m pytest -q tests/test_kick_v03.py
```

Live capture and hardware checks need the relevant local devices/tools and are
not covered by the non-LIVE command above. Tests use synthetic audio and
temporary files; they are not accuracy benchmarks.

## Hardware requirements

Live capture requires a local PulseAudio-compatible input/monitor exposed to
`parec`. The configuration defaults to 48 kHz, stereo, 2048-sample blocks and
contains a machine-specific monitor-source name.

`config.py` defines five LED channel pins (2 through 6), a serial baud rate,
and USB identifiers. `hardware/arduino.py` is empty, the physical connection
is not started by `main.py`, and `docs/PROTOCOL.md` is empty. Treat those
values as configuration placeholders, not as confirmation of a working
Arduino integration or verified protocol.

## Roadmap

Potential next steps, subject to project decisions:

1. Make audio-source selection portable and document supported capture setups.
2. Implement and integrate component detectors, fusion, and output mapping.
3. Implement and test the Arduino transport against the actual firmware and
   protocol.
4. Build a small, rights-cleared, manually reviewed dataset and evaluate
   detectors across separate tracks and partitions.
5. Consider local models only after defining data, resource, and evaluation
   requirements.
6. Add a user interface and model management only when the core workflow is
   validated.

These are proposals, not completed features or release commitments.

## Limitations

- This is a work in progress, not production-ready software.
- Detector outputs are heuristics. The project does not claim classification
  accuracy from synthetic tests or structurally valid datasets.
- The live capture, analysis, detector, and hardware pieces are not connected
  into a complete end-to-end application.
- Dataset audio registration currently supports uncompressed PCM WAV. Dataset
  validation does not measure detector accuracy.
- Kick's legacy annotation format cannot verify audio identity from an audio
  path/hash. Dataset Collection also cannot automatically group different
  excerpts from one original recording for partition separation.
- The default audio monitor is local-machine-specific. The Arduino connection
  and physical hardware have not been tested by the startup diagnostic.
- The model registry contains no model entries or weights.

## License status

No `LICENSE` or `COPYING` file is present in the inspected repository. The
project's license and reuse terms are therefore unspecified; do not assume
that public visibility grants permission to use, modify, or redistribute it.
