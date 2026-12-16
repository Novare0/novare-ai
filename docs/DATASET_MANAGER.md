# NOVARE local dataset manager

## Architecture

The manager uses Python's built-in `sqlite3` and stores its catalog by default
at:

```text
cache/database/dataset_manager.sqlite3
```

The catalog schema is currently version 4. Additive migrations add collection
provenance/state metadata and annotation-origin fields, then recording groups
and their member table. Existing annotation rows receive
`origin="unclassified"`; existing samples remain ungrouped and retain their
partition values.

The existing `cache/database.py`, `cache/hashing.py`, and `cache/manager.py`
are empty, so this implementation does not duplicate an existing database or
hashing service. Tests and tools may pass a separate database path. The
manager stores metadata and annotations only: it never copies, rewrites,
normalizes, or deletes audio files.

Audio registration accepts existing uncompressed PCM WAV files, with 8-, 16-,
24-, or 32-bit integer samples. It records duration, sample rate, channel
count, bit depth, PCM encoding, and SHA-256. WAV files are inspected with
Python's standard-library `wave`; hashes are computed incrementally.

## Data model

- **Sample**: one unique audio content hash, metadata, optional dataset
  partition, validation status, categories, and one or more local paths.
- **File location**: a path attached to a content-identified sample. Registering
  a byte-identical copy attaches another path to that same sample.
- **Category**: free-form tags such as `acoustic`, `trap`, `808`, or
  `singing_with_instruments`.
- **Interval annotation**: `start`, `end`, `component`, `label`, `annotator`,
  `annotation_status`, and `origin`. Supported components are `voice`,
  `melody`, `kick`, `drums`, and `bass`. Overlaps are allowed, including
  multiple components active at the same time. Origins are `human_reference`,
  `detector_output`, and `unclassified`; legacy records default to
  `unclassified`.
- **Annotation document**: an optional reference to an existing annotation
  file, with its path, SHA-256, declared format, and origin. The document is
  not rewritten or converted.
- **Collection record**: optional per-sample provenance, lifecycle state, and
  the detector for which structural validation was recorded. See
  [Dataset Collection](DATASET_COLLECTION.md) for accepted values and
  transitions.
- **Recording group**: an explicit source-level grouping that can exist without
  storing the original WAV. Each sample has at most one membership, with role
  `original` or `derived`. A missing membership means lineage is unknown; no
  legacy associations are inferred.
- **Partition**: optional `development`, `validation`, or `test`; it is never
  assigned automatically. For grouped samples, the group's partition is
  authoritative and `samples.partition` is synchronized as a compatibility
  mirror. Ungrouped samples continue to use their sample partition. Grouped
  samples cannot be reassigned individually.
- **Validation state**: sample status `unvalidated`, `valid`, or `invalid`;
  interval annotation status `draft`, `reviewed`, `validated`, or `rejected`.

The database enforces interval validity and component membership. An
annotation must satisfy `0 <= start < end <= sample duration`. Labels and
annotator names are required. No cross-component exclusivity or overlap rule
is imposed.

An annotation is considered an accidental duplicate when the same sample,
exact start/end values, component, label, and annotator are submitted again.
The origin must also match. `add_annotation()` returns the existing record and
does not change its `annotation_status`. Different annotators or origins
remain separate records, including when all interval and label values match.
The status is workflow metadata, not part of annotation identity. Existing
duplicate rows from older catalog versions are not deleted or deduplicated; a
retry returns the lowest-id matching record with the requested origin.
Deduplication is enforced by the manager API's serialized transaction, not by
a unique database constraint; direct SQL writes can bypass it.

## Legacy evaluator compatibility

The existing kick evaluator uses point timestamps, while the voice evaluator
uses its own full-coverage segment JSON format. A point timestamp has no
duration, so the dataset manager deliberately does not convert it to an
interval. Attach either legacy JSON as an annotation document and continue
using its existing evaluator. The kick and voice evaluator code and schemas
remain unchanged.

Common component intervals are a separate shared annotation layer. This
preserves the original evaluator inputs and allows future tools to add
cross-detector labels without assuming components are mutually exclusive.

## Python API

```python
from dataset.manager import DatasetManager

catalog = DatasetManager()
registration = catalog.add_sample(
    "/local/audio/acoustic-session.wav",
    categories=("acoustic", "drums"),
    # No partition is assigned unless explicitly requested.
)
sample = registration.sample
print(sample.sha256, sample.duration_seconds, registration.duplicate_content)

catalog.set_partition(sample.id, "development")
catalog.set_validation_status(sample.id, "valid")
group = catalog.create_recording_group(partition="development")
catalog.associate_sample_with_recording_group(
    sample.id, group.id, role="original"
)

catalog.add_annotation(
    sample.id,
    start=1.20,
    end=1.68,
    component="voice",
    label="sung-vocal",
    annotator="reviewer-01",
    annotation_status="reviewed",
)
catalog.add_annotation(
    sample.id,
    start=1.35,
    end=1.50,
    component="kick",
    label="kick-hit",
    annotator="reviewer-01",
    annotation_status="draft",
)

voice_intervals = catalog.list_annotations(sample.id, component="voice")
development_samples = catalog.list_samples(
    category="acoustic",
    partition="development",
)
integrity = catalog.check_integrity()
inventory = catalog.export_inventory("dataset-inventory.json")
```

Register existing evaluator data without changing it:

```python
catalog.add_annotation_document(
    sample.id,
    "tests/annotations/acoustic-session.json",
    format="kick_evaluator_v1",
)
catalog.add_annotation_document(
    sample.id,
    "tests/annotations/voice/acoustic-session.json",
    format="voice_evaluator_v1",
)
```

`add_sample()` returns `RegistrationResult`:

- `sample`: the sample record after registration.
- `duplicate_content`: true if that SHA-256 was already cataloged.
- `new_file_location`: true if the path was newly attached.

The manager merges categories for duplicate content. A conflicting explicit
partition assignment raises `ValueError`. If the same registered path has
changed to new audio content, that path is associated with its newly computed
content hash; the original sample metadata and annotations remain in the
catalog.

`add_sample(..., collection_provenance=...)` is the persistence hook used by
Dataset Collection. When this argument is provided, the supplied categories
must use the collection's allowed category identifiers, and provenance and
initial collection state are stored in the same transaction. Generic
Dataset Manager registrations that omit it retain free-form categories.

`DatasetManager.close()` marks the manager closed; each SQLite connection is
scoped to one operation and is explicitly closed on success or error. A closed
manager cannot be reused. It can be used as a context manager:

```python
with DatasetManager("catalog.sqlite3") as catalog:
    samples = catalog.list_samples()
```

`create_recording_group()`, `get_recording_group()`,
`list_recording_groups()`, `associate_sample_with_recording_group()`,
`get_recording_group_member()`, and `list_recording_group_members()` are the
public recording-lineage APIs. `set_recording_group_partition()` changes a
group and all of its members in one `BEGIN IMMEDIATE` transaction. It rejects
inconsistent member data and refuses a changed partition if any member is
already `validated` or `ready`.

`set_partition()` explicitly moves an ungrouped content record from its
current partition to another partition or to `None`. Duplicates continue to
share that one record. For grouped samples, it accepts only the group's current
partition; use `set_recording_group_partition()` to move the group. The manager
never assigns partitions automatically.
When associating a sample whose partition is already set, first explicitly set
the group's partition to the same value. An unassigned sample linked to an
already-partitioned group inherits that explicit group partition.

SQLite triggers also reject changing a group's partition when a member is
`validated` or `ready`, reject deleting a group that still has members, and
remove membership rows when a sample is deleted. Manager connections enable
foreign-key enforcement. Any external SQLite connection must also execute
`PRAGMA foreign_keys=ON`; the triggers defensively preserve recording-group
membership behavior even when that pragma is omitted.

Likewise, `set_validation_status()` cannot downgrade a collection item in
`validated` or `ready` state to `unvalidated` or `invalid`. These guards do not
apply to ordinary samples that have no collection record.

`find_missing_files()` reports missing audio and annotation-document paths.
`check_integrity()` additionally checks SQLite integrity, stored audio
metadata, and hashes by default. `verify_hashes=False` skips file hashing but
does not claim hash verification; in that mode `IntegrityReport.ok` remains
false when file hashes are unverified.

`export_inventory()` returns JSON-compatible data and can also write it to a
path. Inventory exports are replaceable outputs; source audio and annotation
documents are never touched. Choose a separate output path if prior inventory
snapshots must be retained. **The inventory is not a restorable backup**: it
does not embed audio or external annotation-document contents and there is no
inventory importer. It records references and hashes so those external files
can be checked separately. The current schema-version-1 inventory contains
sample, interval-annotation, and annotation-document data, including annotation
origins, but does not include Dataset Collection provenance, lifecycle state,
or `validated_for` metadata.

Relative `audio_path` and `annotation_path` arguments are interpreted relative
to the process's current working directory, then stored as absolute resolved
paths. A relative `output_path` is also written relative to the current
working directory. Inventory paths therefore are not automatically portable
to another machine or directory layout. The manager does not reinterpret
relative paths inside legacy annotation JSON.

## Testing

Run synthetic tests with:

```bash
python -m tests.test_dataset_manager
```

Tests create temporary PCM WAV files and a temporary SQLite database. They do
not use real audio, devices, downloads, or detector integrations.

## Limitations and next steps

- Only uncompressed PCM WAV is supported. There is no resampling,
  channel conversion, compressed audio decoder, or audio fingerprinting
  beyond exact-file SHA-256.
- Content is considered duplicate only when file bytes and therefore SHA-256
  match. Equivalent audio encoded with different metadata or sample formats
  will not deduplicate.
- Common annotations are intervals; point-event annotations remain attached
  as legacy documents and are not represented as fabricated intervals.
- Files are referenced by absolute resolved path. Moving a file makes its
  saved location stale until it is registered again. The caller must pass a
  relative path from the same working directory or an updated absolute path.
- The default SQLite catalog is local and is not currently surfaced through a
  GUI or connected to LIVE detector execution.
- A `valid` sample state is user-set metadata, not an automatic claim that
  labels or detector outputs are correct.

The next step should be a small, manually reviewed set of local clips across
the five components, registered with explicit provenance and partitions.
After the schema is exercised on those examples, a separate annotation UI or
import/export adapter can be designed without changing the existing evaluator
formats.
