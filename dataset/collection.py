"""Local-first collection workflow layered on Dataset Manager."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
import warnings

from dataset.collection_models import (
    CollectionItem,
    CollectionSummary,
    ImportCandidate,
)
from dataset.collection_rules import (
    ANNOTATION_SUMMARY_STATES,
    COLLECTION_CATEGORIES,
    validate_origin,
    validate_provenance,
)
from dataset.manager import (
    DATASET_PARTITIONS,
    Annotation,
    AnnotationDocument,
    DatasetManager,
    RecordingGroup,
)
from dataset.validator import (
    DatasetValidationError,
    DatasetValidator,
    ValidationReport,
)
from tests.kick_evaluator import load_annotations as load_kick_annotations
from tests.voice_evaluator import load_voice_annotations


class CollectionReadinessError(RuntimeError):
    """Raised when an item cannot advance because validation is incomplete."""

    def __init__(self, message: str, report: ValidationReport | None = None) -> None:
        super().__init__(message)
        self.report = report


class DatasetCollection:
    """Manage collection metadata while delegating persistence to DatasetManager.

    This object does not own or close the supplied manager. The caller retains
    its lifecycle and should use ``with DatasetManager(...)`` where practical.
    """

    def __init__(
        self,
        manager: DatasetManager,
        validator: DatasetValidator | None = None,
    ) -> None:
        if not isinstance(manager, DatasetManager):
            raise TypeError("manager must be a DatasetManager.")
        if validator is not None and (
            not isinstance(validator, DatasetValidator)
            or validator.manager is not manager
        ):
            raise ValueError("validator must use the same DatasetManager instance.")
        self.manager = manager
        self.validator = validator or DatasetValidator(manager)

    @staticmethod
    def stage_import(
        audio_path: str | Path,
        *,
        provenance: str = "unknown",
    ) -> ImportCandidate:
        """Check that a local WAV path exists and can be opened for reading."""
        provenance_value = validate_provenance(provenance)
        path = Path(audio_path).expanduser()
        try:
            resolved_path = path.resolve(strict=True)
        except OSError as exc:
            raise FileNotFoundError(f"Audio file does not exist: {path}") from exc
        if not resolved_path.is_file():
            raise ValueError(f"Audio source must be a regular file: {resolved_path}")
        if resolved_path.suffix.casefold() != ".wav":
            raise ValueError("Only .wav audio files are supported.")
        try:
            with resolved_path.open("rb") as source:
                source.read(1)
        except OSError as exc:
            raise PermissionError(
                f"Audio file is not readable: {resolved_path}: {exc}"
            ) from exc
        return ImportCandidate(path=resolved_path, provenance=provenance_value)

    def register(
        self,
        candidate: ImportCandidate,
        *,
        categories: Iterable[str] | str = (),
        partition: str | None = None,
        recording_group_id: int | None = None,
        lineage_role: str | None = None,
    ) -> CollectionItem:
        """Persist a staged WAV and its provenance in one manager transaction."""
        if not isinstance(candidate, ImportCandidate):
            raise TypeError("candidate must be returned by stage_import().")
        result = self.manager.add_sample(
            candidate.path,
            categories=categories,
            partition=partition,
            collection_provenance=candidate.provenance,
            recording_group_id=recording_group_id,
            lineage_role=lineage_role,
        )
        return self._item(
            result.sample.id,
            duplicate_content=result.duplicate_content,
            new_file_location=result.new_file_location,
        )

    def import_audio(
        self,
        audio_path: str | Path,
        *,
        provenance: str = "unknown",
        categories: Iterable[str] | str = (),
        partition: str | None = None,
        recording_group_id: int | None = None,
        lineage_role: str | None = None,
    ) -> CollectionItem:
        """Stage and register a local audio file."""
        candidate = self.stage_import(audio_path, provenance=provenance)
        return self.register(
            candidate,
            categories=categories,
            partition=partition,
            recording_group_id=recording_group_id,
            lineage_role=lineage_role,
        )

    def get(self, sample_id: int) -> CollectionItem | None:
        metadata = self.manager.get_collection_metadata(sample_id)
        return None if metadata is None else self._item(sample_id)

    def get_by_hash(self, sha256: str) -> CollectionItem | None:
        sample = self.manager.get_sample_by_hash(sha256)
        if sample is None or self.manager.get_collection_metadata(sample.id) is None:
            return None
        return self._item(sample.id)

    def create_recording_group(
        self,
        *,
        partition: str | None = None,
    ) -> RecordingGroup:
        return self.manager.create_recording_group(partition=partition)

    def assign_recording_group_partition(
        self,
        recording_group_id: int,
        partition: str | None,
    ) -> RecordingGroup:
        return self.manager.set_recording_group_partition(
            recording_group_id,
            partition,
        )

    def associate_sample_with_recording_group(
        self,
        sample_id: int,
        recording_group_id: int,
        *,
        role: str,
    ) -> CollectionItem:
        self._require_collection_item(sample_id)
        self.manager.associate_sample_with_recording_group(
            sample_id,
            recording_group_id,
            role=role,
        )
        return self._item(sample_id)

    def add_categories(
        self,
        sample_id: int,
        categories: Iterable[str] | str,
    ) -> CollectionItem:
        self._require_collection_item(sample_id)
        sample = self.manager.add_collection_categories(sample_id, categories)
        return self._item(sample.id)

    def assign_partition(
        self,
        sample_id: int,
        partition: str | None,
    ) -> CollectionItem:
        if partition is not None and (
            not isinstance(partition, str) or partition not in DATASET_PARTITIONS
        ):
            raise ValueError(
                "partition must be development, validation, test, or None."
            )
        item = self._require_collection_item(sample_id)
        if (
            item.recording_group_id is not None
            and partition != item.sample.partition
        ):
            raise ValueError(
                "A grouped sample's partition is controlled by its recording "
                "group; use assign_recording_group_partition()."
            )
        if item.state in {"validated", "ready"}:
            current = item.sample.partition
            if partition != current:
                raise ValueError(
                    "A validated or ready item's partition cannot be reassigned; "
                    "reject and recreate the collection item to invalidate it."
                )
        if (
            item.sample.partition is not None
            and item.sample.partition != partition
        ):
            warnings.warn(
                "Changing a partition after using it in an evaluation can "
                "invalidate the previous separation.",
                UserWarning,
                stacklevel=2,
            )
        self.manager.set_partition(sample_id, partition)
        return self._item(sample_id)

    def add_common_annotation(
        self,
        sample_id: int,
        *,
        start: float,
        end: float,
        component: str,
        label: str,
        annotator: str,
        annotation_status: str = "draft",
        origin: str = "human_reference",
    ) -> Annotation:
        """Add a shared interval without converting detector-specific schemas."""
        item = self._require_collection_item(sample_id)
        origin_value = validate_origin(origin)
        if item.state in {"validated", "ready", "rejected"}:
            raise ValueError(
                "Annotations cannot be changed after validation or rejection."
            )
        if origin_value == "human_reference" and item.state not in {
            "categorized",
            "annotated",
        }:
            raise CollectionReadinessError(
                "Assign at least one collection category before annotating."
            )
        return self.manager.add_annotation(
            sample_id,
            start=start,
            end=end,
            component=component,
            label=label,
            annotator=annotator,
            annotation_status=annotation_status,
            origin=origin_value,
            collection_state=(
                "annotated" if origin_value == "human_reference" else None
            ),
        )

    def attach_annotation_document(
        self,
        sample_id: int,
        annotation_path: str | Path,
        *,
        detector: str,
        origin: str = "human_reference",
    ) -> AnnotationDocument:
        """Attach an existing Voice/Kick reference or detector-output document."""
        item = self._require_collection_item(sample_id)
        detector = self._normalize_detector(detector)
        origin_value = validate_origin(origin)
        if item.state in {"validated", "ready", "rejected"}:
            raise ValueError(
                "Annotation documents cannot be changed after validation or rejection."
            )
        if origin_value == "human_reference" and item.state not in {
            "categorized",
            "annotated",
        }:
            raise CollectionReadinessError(
                "Assign at least one collection category before annotating."
            )
        path = Path(annotation_path).expanduser().resolve()
        if origin_value == "human_reference":
            format_value = (
                "voice_evaluator_v1"
                if detector == "voice"
                else "kick_evaluator_v1"
            )
        else:
            format_value = f"{detector}_{origin_value}"
        if origin_value == "human_reference":
            if detector == "voice":
                annotation = load_voice_annotations(path)
                self._validate_duration(
                    sample_id,
                    item.sample.duration_seconds,
                    annotation.duration_seconds,
                )
            else:
                annotation = load_kick_annotations(path)
                self._validate_duration(
                    sample_id,
                    item.sample.duration_seconds,
                    annotation.duration_seconds,
                )
        return self.manager.add_annotation_document(
            sample_id,
            path,
            format=format_value,
            origin=origin_value,
            collection_state=(
                "annotated" if origin_value == "human_reference" else None
            ),
        )

    @staticmethod
    def _validate_duration(
        sample_id: int,
        sample_duration: float,
        annotation_duration: float,
    ) -> None:
        if abs(sample_duration - annotation_duration) > 1e-9:
            raise ValueError(
                f"Annotation duration does not match sample {sample_id}."
            )

    def annotation_status(self, sample_id: int) -> str:
        self._require_collection_item(sample_id)
        return self._annotation_status(sample_id)

    def _annotation_status(self, sample_id: int) -> str:
        annotations = self.manager.list_annotations(sample_id)
        documents = self.manager.list_annotation_documents(sample_id)
        human_annotations = [
            item for item in annotations if item.origin == "human_reference"
        ]
        human_documents = [
            item for item in documents if item.origin == "human_reference"
        ]
        detector_outputs = [
            item
            for item in (*annotations, *documents)
            if item.origin == "detector_output"
        ]
        unclassified = [
            item
            for item in (*annotations, *documents)
            if item.origin == "unclassified"
        ]
        reviewed_document = any(
            self._document_is_reviewed(document)
            for document in human_documents
        )
        human_reviewed = reviewed_document or any(
            item.annotation_status in {"reviewed", "validated"}
            for item in human_annotations
        )
        human_pending = (
            bool(human_annotations) or bool(human_documents)
        ) and not human_reviewed
        if human_reviewed and detector_outputs:
            state = "human_and_detector"
        elif human_reviewed:
            state = "human_reviewed"
        elif human_pending:
            state = "pending_review"
        elif detector_outputs:
            state = "detector_output_only"
        elif unclassified:
            state = "unclassified"
        else:
            state = "unannotated"
        if state not in ANNOTATION_SUMMARY_STATES:
            raise RuntimeError(f"Unexpected annotation summary state: {state}.")
        return state

    @staticmethod
    def _document_is_reviewed(document: AnnotationDocument) -> bool:
        if document.format == "voice_evaluator_v1":
            annotation = load_voice_annotations(document.path)
        elif document.format == "kick_evaluator_v1":
            annotation = load_kick_annotations(document.path)
        else:
            return False
        return annotation.data_status == "manual_annotations"

    def validate(
        self,
        sample_id: int,
        *,
        detector: str,
        strict_source_isolation: bool = False,
    ) -> ValidationReport:
        """Validate the shared catalog, then advance this item if compatible."""
        item = self._require_collection_item(sample_id)
        detector = self._normalize_detector(detector)
        if item.state not in {"annotated", "validated"}:
            raise CollectionReadinessError(
                "The collection item must have a human reference before validation."
            )
        report = self._validated_report(
            sample_id,
            detector,
            strict_source_isolation=strict_source_isolation,
        )
        self.manager.transition_collection_state(
            sample_id,
            "validated",
            validated_for=detector,
        )
        return report

    def _validated_report(
        self,
        sample_id: int,
        detector: str,
        *,
        strict_source_isolation: bool = False,
    ) -> ValidationReport:
        try:
            report = self.validator.validate(
                detector=detector,
                strict_source_isolation=strict_source_isolation,
            )
        except DatasetValidationError as exc:
            raise CollectionReadinessError(
                f"Dataset validation could not complete: {exc}"
            ) from exc
        sample_failures = tuple(
            issue
            for issue in report.checks
            if issue.sample_id == sample_id and issue.status == "FAIL"
        )
        has_detector_coverage = any(
            issue.sample_id == sample_id
            and issue.status == "PASS"
            and issue.code
            in {"voice_sample_coverage", "kick_sample_coverage"}
            for issue in report.checks
        )
        if (
            report.result == "NOT_READY"
            or report.detector_compatibility != "compatible"
            or sample_failures
            or not has_detector_coverage
        ):
            raise CollectionReadinessError(
                "Dataset validation did not establish readiness for this detector.",
                report,
            )
        return report

    def mark_ready(self, sample_id: int) -> CollectionItem:
        item = self._require_collection_item(sample_id)
        if item.state != "validated" or item.validated_for is None:
            raise CollectionReadinessError(
                "Only a structurally validated item can become ready."
            )
        self._validated_report(sample_id, item.validated_for)
        self.manager.transition_collection_state(sample_id, "ready")
        return self._item(sample_id)

    def reject(self, sample_id: int) -> CollectionItem:
        self._require_collection_item(sample_id)
        self.manager.transition_collection_state(sample_id, "rejected")
        return self._item(sample_id)

    def summary(self) -> CollectionSummary:
        metadata = self.manager.list_collection_metadata()
        states: Counter[str] = Counter()
        provenance: Counter[str] = Counter()
        annotation_statuses: Counter[str] = Counter()
        partitions: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        for record in metadata:
            sample = self.manager.get_sample(record.sample_id)
            if sample is None:
                raise RuntimeError(
                    f"Collection record {record.sample_id} has no sample."
                )
            states[record.state] += 1
            provenance[record.provenance] += 1
            annotation_statuses[self.annotation_status(record.sample_id)] += 1
            partitions[sample.partition or "unassigned"] += 1
            categories.update(
                category
                for category in sample.categories
                if category in COLLECTION_CATEGORIES
            )
        return CollectionSummary(
            sample_count=len(metadata),
            state_counts=dict(sorted(states.items())),
            provenance_counts=dict(sorted(provenance.items())),
            annotation_status_counts=dict(sorted(annotation_statuses.items())),
            partition_counts=dict(sorted(partitions.items())),
            category_counts=dict(sorted(categories.items())),
        )

    def _require_collection_item(self, sample_id: int) -> CollectionItem:
        item = self.get(sample_id)
        if item is None:
            raise KeyError(f"Unknown collection sample id: {sample_id}.")
        return item

    @staticmethod
    def _normalize_detector(detector: str) -> str:
        if not isinstance(detector, str) or detector.casefold() not in {
            "voice",
            "kick",
        }:
            raise ValueError("detector must be 'voice' or 'kick'.")
        return detector.casefold()

    def _item(
        self,
        sample_id: int,
        *,
        duplicate_content: bool = False,
        new_file_location: bool = False,
    ) -> CollectionItem:
        sample = self.manager.get_sample(sample_id)
        metadata = self.manager.get_collection_metadata(sample_id)
        if sample is None or metadata is None:
            raise RuntimeError(
                f"Collection sample {sample_id} could not be reloaded."
            )
        member = self.manager.get_recording_group_member(sample_id)
        return CollectionItem(
            sample=sample,
            provenance=metadata.provenance,
            state=metadata.state,
            validated_for=metadata.validated_for,
            annotation_status=self._annotation_status(sample_id),
            duplicate_content=duplicate_content,
            new_file_location=new_file_location,
            recording_group_id=(
                None if member is None else member.recording_group_id
            ),
            recording_group_role=member.role if member is not None else None,
        )
