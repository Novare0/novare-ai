# Dataset Collection v0.1

Dataset Collection is a local collection workflow layered on the existing
SQLite-backed `DatasetManager`. It imports/registers local PCM WAV files,
tracks allowed categories, provenance, partition assignment, annotation origin,
and lifecycle state. It does not train models, classify audio, produce
ground-truth annotations, download data, or alter detector behavior.

## Architecture and persistence

- `DatasetCollection` orchestrates imports, categories, annotation tracking,
  state transitions, and Dataset Validator integration.
- `DatasetManager` remains the only persistence layer. Sample hashes, WAV
  metadata, paths, categories, partitions, common intervals, and annotation
  documents stay in the existing catalog.
- Additive SQLite migrations add a `collection_records` table and an `origin`
  field to common annotations and annotation-document records, then add
  recording groups, member relationships, and lineage-integrity triggers. The
  catalog schema advances to version 4. Existing annotation records receive
  `origin="unclassified"`; existing samples are not assigned to recording
  groups.
- Provenance is stored once per unique content record, matching the manager's
  SHA-256 deduplication behavior. Registering identical content with conflicting
  provenance is rejected.
- `DatasetCollection` borrows its `DatasetManager`; it does not own or close it.
  Use the manager as a context manager or close it explicitly. SQLite
  connections used by individual operations are closed by `DatasetManager`.

## Public API

```python
from dataset.collection import DatasetCollection
from dataset.manager import DatasetManager

with DatasetManager("catalog.sqlite3") as manager:
    collection = DatasetCollection(manager)
    item = collection.import_audio(
        "audio/track.wav",
        provenance="licensed_source",
        categories=("voice", "acoustic"),
        partition="development",
    )
    print(item.sample.sha256, item.state)
    print(collection.summary())
```

Additional operations:

- `stage_import(path, provenance=...)` verifies a readable, regular `.wav` and
  returns a transient `ImportCandidate` in the `imported` state. It does not
  create a database record.
- `register(candidate, categories=(), partition=None)` persists the candidate
  through `DatasetManager.add_sample()`. It can also receive
  `recording_group_id` and `lineage_role="original"|"derived"`; the association
  is part of the same transaction as the import.
- `create_recording_group(partition=None)` creates a group even when the
  original WAV is not stored. `associate_sample_with_recording_group(...)`
  links an existing collection item. A sample can have only one group; a
  conflicting association is rejected.
- `assign_recording_group_partition(group_id, partition)` explicitly changes
  the partition for the whole group. A grouped sample cannot be reassigned
  independently through `assign_partition`.
- `get(sample_id)` and `get_by_hash(sha256)` retrieve collection-managed items.
- `add_categories(sample_id, categories)` adds allowed labels; removal is not
  offered in v0.1.
- `assign_partition(sample_id, partition)` explicitly assigns one of
  `development`, `validation`, or `test`; `None` clears an assignment before
  validation.
- `add_common_annotation(...)` records a shared interval and its origin. These
  intervals are not automatically converted to evaluator-specific formats.
- `attach_annotation_document(..., detector="voice"|"kick")` reuses the
  evaluator loaders for human references. Detector outputs are stored with
  distinct non-reference format identifiers and do not count as ground truth.
- `validate(sample_id, detector=...)` delegates to `DatasetValidator`. Because
  that validator evaluates the complete catalog, failures in another catalog
  sample also prevent this item from advancing.
  Pass `strict_source_isolation=True` to require known recording-group
  membership for every sample.
- `mark_ready(sample_id)` succeeds only after validation and required collection
  metadata checks. `reject(sample_id)` is terminal.

Operational, file, SQLite, loader, and invalid-input errors are raised rather
than converted to partial-success results. A failed operation does not silently
create a successful collection state. Multi-record writes are performed through
Dataset Manager transactions.

## Lifecycle

`imported` is transient: it describes a staged `ImportCandidate`, not a
persisted record.

Persisted transitions:

1. `registered`: sample, provenance, and file registration exist.
2. `categorized`: at least one collection category has been assigned.
3. `annotated`: a human-reference annotation or document has been attached.
   This state does not by itself mean that common intervals passed review.
4. `validated`: Dataset Validator completed for the selected detector, found
   compatible annotations for the sample, and returned a result other than
   `NOT_READY`. `READY_WITH_WARNINGS` is accepted; `validate()` returns its
   report and warnings to the caller, but the complete report is not persisted
   in the catalog.
5. `ready`: the item is validated, has an explicit partition, has a component
   category, and has an attached human reference. The sample's Dataset Manager
   validation state is also valid.
6. `rejected`: terminal state for an item excluded from collection use.

The lifecycle does not imply detector accuracy. `ready` is a structural and
workflow gate, not evidence of precision, recall, or annotation quality.
Partitions cannot be changed through the collection API after `validated` or
`ready`; earlier explicit reassignment emits a warning because it can
invalidate a previously used evaluation split.

## Categories

Categories are non-exclusive. Component categories are `voice`, `melody`,
`kick`, `drums`, and `bass`. Descriptive categories are `acoustic`,
`electronic`, `mixed`, and `silence`. Genre names are not substitutes for these
component identifiers. Invalid categories are rejected.

## Provenance and annotation origin

Accepted provenance values are `original_recording`, `licensed_source`,
`public_domain`, `synthetic`, and `unknown`. A successful technical import does
not establish legal permission to use or redistribute a source. `unknown`
records that provenance is not established.

Annotation origin is kept separate from annotation workflow status:

- `human_reference`: manually supplied reference material. Common intervals
  still need a `reviewed` or `validated` status to count as human-reviewed.
- `detector_output`: output from a detector; never treated as ground truth.
- `unclassified`: legacy or unverified origin.

The item-level annotation summary distinguishes unannotated, pending-review,
human-reviewed, detector-only, mixed, and unclassified cases. An attached
evaluator document with origin `human_reference` is loader-checked before
attachment.

## Voice and Kick compatibility

- Voice references use the existing `voice_evaluator_v1` format and
  `load_voice_annotations()` loader. The full-duration segment schema and
  source-audio association are checked by Dataset Validator.
- Kick references use the existing `kick_evaluator_v1` format and
  `load_annotations()` loader. The legacy format carries no audio path or hash;
  Dataset Validator can check its schema and duration but reports that exact
  source binding cannot be verified.
- Shared interval annotations are useful collection metadata, but they are not
  interchangeable with Voice full-coverage segments or Kick event timestamps.
  No automatic conversion is performed.

## Partitions and recording lineage

Partition assignment is explicit; there is no random or automatic assignment.
The manager deduplicates byte-identical content by SHA-256 and therefore keeps
all identical paths in one sample record and one partition. Collection
operations reject assigning that same content to conflicting partitions.

`recording_groups` stores the canonical partition for related samples, while
`recording_group_members` associates each sample with at most one group and a
role (`original` or `derived`). `samples.partition` remains synchronized as a
compatibility mirror for grouped samples; assigning a partition to one member
is rejected, and explicit group reassignment updates all members atomically.
The database guards grouped-sample partition writes.
SQLite also blocks changing the partition of a group containing validated or
ready items. Deleting a group with members is rejected; deleting a sample
removes its membership, preserving the existing `ON DELETE` policy.
Connections opened outside Dataset Manager should enable
`PRAGMA foreign_keys=ON`.

Samples without a membership have unknown lineage. Schema migration does not
infer groups from paths, names, provenance categories, or fragment hashes.
Normal validation reports unknown lineage as a warning; strict source
isolation fails until every sample has a valid group. Groups may exist without
the original WAV being stored. If a sample already has a partition, its group
must be assigned that same partition explicitly before association; an
unassigned sample linked to an assigned group inherits the group's partition.

## Validation and known limitations

Collection validation delegates to the existing read-only
`DatasetValidator`. On success, the collection workflow updates only the
collection lifecycle and Dataset Manager validation-status metadata; it does
not modify audio, annotation contents, categories, or partitions. On failure,
it does not advance the item. Validation covers the full catalog, not an
individual row in isolation; a failure or required skipped check anywhere in
that catalog prevents a collection item from becoming `validated`.

Known limitations:

- `imported` is a transient candidate state, not durable import history.
- Provenance is immutable after registration; conflicting duplicate provenance
  must be resolved outside the current API.
- Categories can be added before annotation, but cannot be removed or edited
  after annotation begins.
- A group records source identity only after an explicit association; the
  system does not determine whether user-supplied lineage is factually correct.
- A valid structure does not prove legal rights, annotation correctness, or
  detector performance.
- A `ready` state records successful validation at the time of its transition;
  it does not continuously monitor external edits to audio or annotation files.
- Kick's legacy annotation schema cannot prove that the linked document belongs
  to the exact audio content.
