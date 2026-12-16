# NOVARE Dataset Validation Workflow v0.2.0

## Purpose and safety

`dataset.validator.DatasetValidator` checks whether the catalog and its
references are structurally usable for an evaluation. It does not run a
detector, calculate detector accuracy, or claim that annotations are correct.
It does not change catalog records, audio, annotation documents, categories,
validation states, or partitions.

The validator uses `DatasetManager` for catalog reads and its
`check_integrity(verify_hashes=True)` implementation for file checks. It uses
the existing Voice and Kick evaluator loaders to validate those legacy
annotation formats. It does not convert common interval annotations into
either evaluator's input format.

## API

```python
from dataset.manager import DatasetManager
from dataset.validator import DatasetValidator

with DatasetManager("cache/database/dataset_manager.sqlite3") as manager:
    validator = DatasetValidator(manager)
    report = validator.validate(
        detector="voice",
        dataset_id="manual-voice-validation",
        require_partition=True,
        strict_source_isolation=True,
    )
    print(report.result)
    print(report.categories_available)
    print(report.categories_missing)
    validator.export_json(report, "voice-validation-report.json")
```

`validate()` examines all samples in the catalog. It accepts `detector="voice"`
or `"kick"`; omitting the detector skips detector-specific compatibility
checks and cannot yield an unqualified `READY` result. `dataset_id` is an
optional caller-provided identifier; by default the database filename stem is
used. `require_partition` defaults to `True`. `required_categories` can
override Voice's recommended categories; Kick has no default category
requirement because its reference-event schema has no content-type field.
`strict_source_isolation` defaults to `False`: normal mode warns for samples
without a valid recording-group membership; strict mode fails in that case.

`ValidationReport` exposes the overall result, file-integrity records,
sample-partition and recording-group-partition distributions, group and
ungrouped-sample counts, validation-state distributions, available/missing
categories, detector annotation coverage, and individual `ValidationIssue`
checks.
`report.problems`, `report.warnings`, and `report.skipped` filter the checks by
status.

## CLI

```bash
python -m dataset.validator --detector voice
python -m dataset.validator --detector voice --strict-source-isolation
python -m dataset.validator \
  --detector kick \
  --database cache/database/dataset_manager.sqlite3 \
  --dataset-id kick-test-set \
  --output kick-validation-report.json
```

The CLI closes the manager in a `finally` block. `--output` is exclusive: an
existing report is not overwritten. The CLI exits `0` for `READY` or
`READY_WITH_WARNINGS`, `1` for `NOT_READY`, and `2` for an operational error.
Before constructing `DatasetManager`, the CLI requires the selected catalog
database file to already exist. This matters because the manager constructor
creates parent directories and initializes SQLite schema for a missing path.
The CLI reports the missing catalog without creating it.
Without `--detector`, it reports detector compatibility as skipped. The
optional `--allow-unpartitioned` flag downgrades missing partitions from a
failure to a warning; it does not assign partitions.

Operational failures while listing samples, annotations, annotation documents,
or checking integrity raise `DatasetValidationError`; validation does not
return a partial report. The CLI reports that error and still closes an
already-opened manager.

## Check statuses and overall result

Each check is `PASS`, `WARNING`, `FAIL`, or `SKIPPED`.

- `FAIL` makes the overall result `NOT_READY`.
- A `SKIPPED` check marked `required_for_readiness` also makes the result
  `NOT_READY`.
- If there are no failures but one or more warnings or skipped checks, the
  result is `READY_WITH_WARNINGS`.
- `READY` means all checks that were run passed and no warnings or skipped
  checks remain.

A skipped check remains unverified; it is never counted as a pass. Skips are
non-blocking only where the report explicitly marks them as not required for
the requested evaluation.

## Checks performed

### Catalog, files, and partitions

- An empty catalog is not ready.
- SQLite `integrity_check` must report `ok`.
- Every registered audio and annotation-document path is checked for
  existence and readability. WAV metadata and SHA-256 are compared with the
  stored values. A hash mismatch and metadata mismatch are reported
  independently. No stored values are silently updated.
- Multiple paths for one SHA-256 are reported as duplicate-content aliases;
  every registered path is still checked. Multiple sample records with the
  same hash are also checked defensively, including whether they cross
  partitions.
- Partitions must be one of `development`, `validation`, or `test`. Missing
  assignments fail by default when preparing an evaluation. No split is
  inferred or assigned.
- Recording-group membership is checked independently of exact-file SHA-256.
  Missing/invalid memberships warn in normal mode and fail in strict source
  isolation mode. A group partition mismatch or cross-partition membership
  fails validation in either mode.
- The report keeps `partition_distribution` as sample counts and separately
  reports `recording_group_partition_distribution` as group counts.
- Sample validation state `invalid` fails; `unvalidated` warns. These states
  are reported, not changed.

### Shared interval annotations

The validator checks shared intervals for allowed components, finite positive
duration, and bounds within the registered audio. Overlap between components
is valid. It counts `draft`, `reviewed`, `validated`, and `rejected` statuses;
non-`validated` annotations produce a warning rather than being silently
promoted or removed.

The common interval schema is not itself a compatible Voice or Kick evaluator
input. A structurally valid interval therefore does not prove detector
annotation coverage.

### Voice preparation

For each sample, the validator looks for an associated annotation document
whose declared format is `voice_evaluator_v1` and passes it through the real
Voice Evaluator loader. This verifies version-1 structure, supported labels,
ordered contiguous non-overlapping segments, and full-duration coverage. The
annotation duration must match the sample; `source.audio_path` must resolve to
a registered path for that sample, and an optional `source.sha256` must match.

Documents marked `demonstration_only` (or otherwise containing
`demonstration`) fail as ground truth. A non-demonstration `data_status` other
than `manual_annotations` warns; the validator does not infer that the labels
were reviewed by a person.

Available categories combine sample tags with `content_type` values from
valid Voice documents. By default, the recommended categories documented in
`tests/annotations/voice/README.md` are required for category reporting:
`singing_solo`, `singing_with_instruments`, `harmonic_instruments`,
`electronic_music`, `acoustic_music`, and `silence`. Missing categories warn;
they do not by themselves make a dataset unusable for a narrower evaluation.
They can be replaced with `required_categories`.

### Kick preparation

For each sample, a linked `kick_evaluator_v1` document must pass the real Kick
Evaluator loader, contain valid point-event timestamps, and have a duration
matching the sample. `data_status` marked as demonstration fails.

The legacy Kick annotation format does not store an audio path or audio hash.
The report therefore warns that source binding can only be checked through the
catalog document association and matching duration. If only common `kick`
intervals exist, those intervals are not treated as reference timestamps:
coverage fails and the unsupported conversion is reported as `SKIPPED`.
Nothing is converted automatically.

The validator checks reference annotations, not predicted events. Detector
outputs are generated and evaluated separately by the existing Kick Evaluator.

## JSON report

The report includes validator version, UTC generation time, dataset ID,
detector target and compatibility state, total samples, partition and
validation-state distributions, annotation-status counts, per-file integrity
results, available and missing categories, annotation coverage, individual
checks, warnings, failures, skipped checks, and overall result.

The timestamp means two reports are not byte-identical even when the catalog
state is unchanged. Check ordering and the data represented by the report are
deterministic for an unchanged catalog and filesystem. Export does not create
parent directories and uses exclusive file creation to avoid accidental
replacement.

## Validation is not accuracy evaluation

A `READY` report means the requested inputs passed the checks implemented
here. It does **not** establish that the labels are correct, that the audio is
representative, or that a detector has good precision, recall, or F1. Those
claims require running the corresponding evaluator on real audio with
independently reviewed annotations. Temporary/synthetic test fixtures used by
the unit tests are not real ground truth and are not evaluation evidence.

## Limitations

- The validator uses the manager's exact SHA-256 identity; acoustically
  equivalent files with different bytes remain distinct.
- Relative paths were already resolved by Dataset Manager at registration.
  The validator does not relocate or reinterpret them.
- Voice category completeness is a warning, not a claim that the dataset
  covers every musical style.
- Kick source binding is weaker than Voice because the legacy Kick reference
  schema lacks source path/hash fields.
- This workflow does not assign partitions, revise annotation statuses,
  convert annotations, load audio into a detector, or generate predictions.
- A successful validation does not measure recognition accuracy.

Run the isolated tests with:

```bash
python -m tests.test_dataset_validator
```
