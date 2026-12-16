"""Read-only validation of local datasets before detector evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

from dataset.manager import (
    ANNOTATION_STATUSES,
    DATASET_COMPONENTS,
    DATASET_DATABASE,
    DATASET_PARTITIONS,
    SAMPLE_VALIDATION_STATUSES,
    Annotation,
    AnnotationDocument,
    DatasetManager,
    FileIntegrity,
    IntegrityReport,
    RecordingGroup,
    RecordingGroupMember,
    Sample,
)
from tests.kick_evaluator import load_annotations as load_kick_annotations
from tests.voice_evaluator import load_voice_annotations


VALIDATOR_VERSION = "0.2.0"
OVERALL_STATUSES = frozenset({"READY", "READY_WITH_WARNINGS", "NOT_READY"})
CHECK_STATUSES = frozenset({"PASS", "WARNING", "FAIL", "SKIPPED"})
DETECTORS = frozenset({"voice", "kick"})
VOICE_CATEGORIES = (
    "singing_solo",
    "singing_with_instruments",
    "harmonic_instruments",
    "electronic_music",
    "acoustic_music",
    "silence",
)
_DURATION_ABS_TOLERANCE_SECONDS = 1e-9


class DatasetValidationError(RuntimeError):
    """Raised when a catalog operation prevents a complete validation."""


@dataclass(frozen=True)
class ValidationIssue:
    status: str
    code: str
    message: str
    required_for_readiness: bool = True
    sample_id: int | None = None
    path: str | None = None
    details: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.status not in CHECK_STATUSES:
            raise ValueError(f"Unknown validation check status: {self.status}.")
        if not isinstance(self.required_for_readiness, bool):
            raise ValueError("required_for_readiness must be boolean.")


@dataclass(frozen=True)
class ValidationReport:
    validator_version: str
    generated_at: str
    dataset_id: str
    detector: str | None
    detector_compatibility: str
    result: str
    total_samples: int
    partition_distribution: Mapping[str, int]
    recording_group_count: int
    recording_group_partition_distribution: Mapping[str, int]
    ungrouped_sample_count: int
    sample_validation_status_counts: Mapping[str, int]
    annotation_status_counts: Mapping[str, int]
    file_integrity: tuple[Mapping[str, Any], ...]
    categories_available: tuple[str, ...]
    categories_missing: tuple[str, ...]
    detector_annotation_coverage: Mapping[str, int]
    checks: tuple[ValidationIssue, ...]

    def __post_init__(self) -> None:
        if self.result not in OVERALL_STATUSES:
            raise ValueError(f"Unknown overall validation status: {self.result}.")

    @property
    def problems(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.checks if issue.status == "FAIL")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.checks if issue.status == "WARNING")

    @property
    def skipped(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.checks if issue.status == "SKIPPED")

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator_version": self.validator_version,
            "generated_at": self.generated_at,
            "dataset_id": self.dataset_id,
            "detector": self.detector,
            "detector_compatibility": self.detector_compatibility,
            "result": self.result,
            "total_samples": self.total_samples,
            "partition_distribution": dict(self.partition_distribution),
            "recording_group_count": self.recording_group_count,
            "recording_group_partition_distribution": dict(
                self.recording_group_partition_distribution
            ),
            "ungrouped_sample_count": self.ungrouped_sample_count,
            "sample_validation_status_counts": dict(
                self.sample_validation_status_counts
            ),
            "annotation_status_counts": dict(self.annotation_status_counts),
            "file_integrity": [dict(item) for item in self.file_integrity],
            "categories_available": list(self.categories_available),
            "categories_missing": list(self.categories_missing),
            "detector_annotation_coverage": dict(
                self.detector_annotation_coverage
            ),
            "checks": [asdict(issue) for issue in self.checks],
            "problems": [asdict(issue) for issue in self.problems],
            "warnings": [asdict(issue) for issue in self.warnings],
            "skipped": [asdict(issue) for issue in self.skipped],
        }


class DatasetValidator:
    """Assess dataset readiness without modifying manager or source records."""

    def __init__(self, manager: DatasetManager) -> None:
        if not isinstance(manager, DatasetManager):
            raise TypeError("manager must be a DatasetManager.")
        self.manager = manager

    def _catalog_call(
        self,
        operation: str,
        callback: Callable[[], Any],
    ) -> Any:
        try:
            return callback()
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            raise DatasetValidationError(
                f"Dataset Manager operation {operation} failed: {exc}"
            ) from exc

    def _list_samples(self) -> tuple[Sample, ...]:
        return self._catalog_call("list_samples", self.manager.list_samples)

    def _list_annotations(
        self,
        sample_id: int,
        *,
        component: str | None = None,
    ) -> tuple[Annotation, ...]:
        return self._catalog_call(
            f"list_annotations(sample_id={sample_id})",
            lambda: self.manager.list_annotations(
                sample_id,
                component=component,
            ),
        )

    def _list_annotation_documents(
        self,
        sample_id: int,
    ) -> tuple[AnnotationDocument, ...]:
        return self._catalog_call(
            f"list_annotation_documents(sample_id={sample_id})",
            lambda: self.manager.list_annotation_documents(sample_id),
        )

    def _check_integrity(self) -> IntegrityReport:
        return self._catalog_call(
            "check_integrity",
            lambda: self.manager.check_integrity(verify_hashes=True),
        )

    def validate(
        self,
        detector: str | None = None,
        *,
        dataset_id: str | None = None,
        require_partition: bool = True,
        strict_source_isolation: bool = False,
        required_categories: Iterable[str] | None = None,
    ) -> ValidationReport:
        """Validate all catalog samples for a detector evaluation.

        ``required_categories`` overrides the recommended Voice category set.
        For Kick, the default is no category gate because its reference JSON
        schema has timestamps but no content-type/category field.
        """
        detector_name = self._normalize_detector(detector)
        if not isinstance(require_partition, bool):
            raise ValueError("require_partition must be boolean.")
        if not isinstance(strict_source_isolation, bool):
            raise ValueError("strict_source_isolation must be boolean.")
        categories_required = self._normalize_categories(
            detector_name,
            required_categories,
        )
        resolved_dataset_id = (
            self._nonempty(dataset_id, "dataset_id")
            if dataset_id is not None
            else self.manager.database_path.stem
        )

        checks: list[ValidationIssue] = []
        integrity_results: tuple[Mapping[str, Any], ...] = ()
        partition_distribution: dict[str, int] = {}
        sample_status_counts = {
            status: 0 for status in sorted(SAMPLE_VALIDATION_STATUSES)
        }
        annotation_status_counts = {
            status: 0 for status in sorted(ANNOTATION_STATUSES)
        }
        categories_available: set[str] = set()
        detector_coverage = {"covered_samples": 0, "uncovered_samples": 0}
        detector_compatibility = "not_requested"

        samples = self._list_samples()
        recording_groups = self._catalog_call(
            "list_recording_groups",
            self.manager.list_recording_groups,
        )
        recording_group_members = self._catalog_call(
            "list_recording_group_members",
            self.manager.list_recording_group_members,
        )

        if not samples:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "dataset_empty",
                    "The catalog contains no registered samples.",
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "dataset_nonempty",
                    f"Found {len(samples)} registered sample(s).",
                    details={"total_samples": len(samples)},
                )
            )

        partition_distribution = self._validate_samples(
            samples,
            checks,
            require_partition=require_partition,
            sample_status_counts=sample_status_counts,
            categories_available=categories_available,
        )
        (
            recording_group_partition_distribution,
            recording_group_count,
            ungrouped_sample_count,
        ) = self._validate_recording_lineage(
            samples,
            recording_groups,
            recording_group_members,
            checks,
            require_partition=require_partition,
            strict_source_isolation=strict_source_isolation,
        )
        integrity_results = self._validate_files(samples, checks)
        annotation_status_counts = self._validate_common_annotations(
            samples,
            checks,
        )

        if detector_name == "voice":
            detector_compatibility, coverage = self._validate_voice(
                samples,
                checks,
                categories_available,
            )
            detector_coverage = coverage
        elif detector_name == "kick":
            detector_compatibility, detector_coverage = self._validate_kick(
                samples,
                checks,
            )
            categories_available.update(
                category for sample in samples for category in sample.categories
            )
        else:
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "detector_not_selected",
                    "Detector-specific annotation compatibility was not checked.",
                    required_for_readiness=False,
                )
            )
            categories_available.update(
                category for sample in samples for category in sample.categories
            )

        categories_missing = tuple(
            category
            for category in categories_required
            if category not in categories_available
        )
        if categories_missing:
            checks.append(
                ValidationIssue(
                    "WARNING",
                    "categories_missing",
                    "One or more requested dataset categories are absent.",
                    required_for_readiness=False,
                    details={
                        "required": list(categories_required),
                        "missing": list(categories_missing),
                    },
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "categories_present",
                    "All requested dataset categories are represented.",
                    required_for_readiness=False,
                    details={"required": list(categories_required)},
                )
            )

        return self._build_report(
            dataset_id=resolved_dataset_id,
            detector=detector_name,
            detector_compatibility=detector_compatibility,
            samples=samples,
            partition_distribution=partition_distribution,
            recording_group_count=recording_group_count,
            recording_group_partition_distribution=(
                recording_group_partition_distribution
            ),
            ungrouped_sample_count=ungrouped_sample_count,
            sample_status_counts=sample_status_counts,
            annotation_status_counts=annotation_status_counts,
            integrity_results=integrity_results,
            categories_available=tuple(sorted(categories_available)),
            categories_missing=categories_missing,
            detector_coverage=detector_coverage,
            checks=checks,
        )

    @staticmethod
    def _validate_recording_lineage(
        samples: Sequence[Sample],
        recording_groups: Sequence[RecordingGroup],
        members: Sequence[RecordingGroupMember],
        checks: list[ValidationIssue],
        *,
        require_partition: bool,
        strict_source_isolation: bool,
    ) -> tuple[dict[str, int], int, int]:
        group_distribution = {
            partition: 0 for partition in sorted(DATASET_PARTITIONS)
        }
        group_distribution["unassigned"] = 0
        group_distribution["invalid"] = 0
        sample_by_id = {sample.id: sample for sample in samples}
        group_by_id = {group.id: group for group in recording_groups}
        members_by_group: dict[int, list[RecordingGroupMember]] = {}
        members_by_sample: dict[int, list[RecordingGroupMember]] = {}
        invalid_members: list[dict[str, Any]] = []

        for group in recording_groups:
            if group.partition is None:
                group_distribution["unassigned"] += 1
            elif group.partition in DATASET_PARTITIONS:
                group_distribution[group.partition] += 1
            else:
                group_distribution["invalid"] += 1

        for member in members:
            members_by_group.setdefault(
                member.recording_group_id,
                [],
            ).append(member)
            members_by_sample.setdefault(member.sample_id, []).append(member)
            if member.sample_id not in sample_by_id:
                invalid_members.append(
                    {
                        "sample_id": member.sample_id,
                        "recording_group_id": member.recording_group_id,
                        "reason": "sample_missing",
                    }
                )
            elif member.recording_group_id not in group_by_id:
                invalid_members.append(
                    {
                        "sample_id": member.sample_id,
                        "recording_group_id": member.recording_group_id,
                        "reason": "recording_group_missing",
                    }
                )
            if member.role not in {"original", "derived"}:
                invalid_members.append(
                    {
                        "sample_id": member.sample_id,
                        "recording_group_id": member.recording_group_id,
                        "reason": "role_invalid",
                        "role": member.role,
                    }
                )

        duplicate_memberships = [
            {
                "sample_id": sample_id,
                "recording_group_ids": [
                    member.recording_group_id for member in sample_members
                ],
            }
            for sample_id, sample_members in members_by_sample.items()
            if len(sample_members) > 1
        ]
        if duplicate_memberships:
            invalid_members.extend(
                {
                    **item,
                    "reason": "sample_has_multiple_groups",
                }
                for item in duplicate_memberships
            )
        if invalid_members:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "recording_group_membership_invalid",
                    "Recording-group memberships reference missing records, "
                    "use invalid roles, or associate a sample more than once.",
                    details={"memberships": invalid_members},
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "recording_group_membership_valid",
                    "Recording-group memberships are structurally valid.",
                    details={"member_count": len(members)},
                )
            )

        known_sample_ids = {
            member.sample_id
            for member in members
            if member.sample_id in sample_by_id
            and member.recording_group_id in group_by_id
            and member.role in {"original", "derived"}
            and len(members_by_sample[member.sample_id]) == 1
        }
        ungrouped_sample_ids = sorted(
            set(sample_by_id) - known_sample_ids
        )
        if ungrouped_sample_ids:
            checks.append(
                ValidationIssue(
                    "FAIL" if strict_source_isolation else "WARNING",
                    "recording_lineage_unknown",
                    "Some samples have no valid, known recording-group membership.",
                    required_for_readiness=strict_source_isolation,
                    details={"sample_ids": ungrouped_sample_ids},
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "recording_lineage_known",
                    "Every sample has exactly one valid recording-group membership.",
                    details={"sample_count": len(samples)},
                )
            )

        groups_without_partition: list[int] = []
        unassigned_groups_with_members: list[int] = []
        empty_unassigned_groups: list[int] = []
        groups_with_partition_mismatch: list[dict[str, Any]] = []
        groups_with_partition_contamination: list[dict[str, Any]] = []
        for group in recording_groups:
            group_members = [
                member
                for member in members_by_group.get(group.id, ())
                if (
                    member.sample_id in sample_by_id
                    and member.role in {"original", "derived"}
                )
            ]
            if group.partition is None:
                groups_without_partition.append(group.id)
                if group_members:
                    unassigned_groups_with_members.append(group.id)
                else:
                    empty_unassigned_groups.append(group.id)
            elif group.partition not in DATASET_PARTITIONS:
                continue

            partitions = {
                sample_by_id[member.sample_id].partition
                for member in group_members
            }
            mismatched_members = [
                {
                    "sample_id": member.sample_id,
                    "sample_partition": sample_by_id[member.sample_id].partition,
                }
                for member in group_members
                if (
                    sample_by_id[member.sample_id].partition is None
                    or sample_by_id[member.sample_id].partition != group.partition
                )
            ]
            if mismatched_members:
                groups_with_partition_mismatch.append(
                    {
                        "recording_group_id": group.id,
                        "group_partition": group.partition,
                        "members": mismatched_members,
                    }
                )
            valid_member_partitions = partitions & DATASET_PARTITIONS
            if len(valid_member_partitions) > 1:
                groups_with_partition_contamination.append(
                    {
                        "recording_group_id": group.id,
                        "partitions": sorted(
                            valid_member_partitions
                        ),
                        "sample_ids": sorted(
                            member.sample_id for member in group_members
                        ),
                    }
                )

        if unassigned_groups_with_members:
            required = require_partition or strict_source_isolation
            checks.append(
                ValidationIssue(
                    "FAIL" if required else "WARNING",
                    "recording_group_partition_unassigned",
                    "Recording groups with members need an explicit partition.",
                    required_for_readiness=required,
                    details={
                        "recording_group_ids": unassigned_groups_with_members
                    },
                )
            )
        elif not groups_without_partition:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "recording_group_partition_assignment",
                    "All recording groups have an explicit partition.",
                    details={"distribution": group_distribution},
                )
            )
        if empty_unassigned_groups:
            checks.append(
                ValidationIssue(
                    "WARNING",
                    "recording_group_partition_unassigned",
                    "Empty recording groups have no partition yet.",
                    required_for_readiness=False,
                    details={"recording_group_ids": empty_unassigned_groups},
                )
            )

        if groups_with_partition_mismatch:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "recording_group_partition_inconsistent",
                    "A sample partition differs from its recording group's "
                    "canonical partition.",
                    details={"groups": groups_with_partition_mismatch},
                )
            )
        if groups_with_partition_contamination:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "recording_group_partition_contamination",
                    "Samples from the same recording group appear in multiple "
                    "partitions.",
                    details={"groups": groups_with_partition_contamination},
                )
            )

        invalid_group_partitions = [
            group.id
            for group in recording_groups
            if group.partition is not None
            and group.partition not in DATASET_PARTITIONS
        ]
        if invalid_group_partitions:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "recording_group_partition_invalid",
                    "Recording groups contain unsupported partition values.",
                    details={"recording_group_ids": invalid_group_partitions},
                )
            )

        return (
            group_distribution,
            len(recording_groups),
            len(ungrouped_sample_ids),
        )

    @staticmethod
    def _normalize_detector(detector: str | None) -> str | None:
        if detector is None:
            return None
        if not isinstance(detector, str) or detector.casefold() not in DETECTORS:
            raise ValueError("detector must be 'voice', 'kick', or None.")
        return detector.casefold()

    @staticmethod
    def _nonempty(value: object, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")
        return value.strip()

    @classmethod
    def _normalize_categories(
        cls,
        detector: str | None,
        categories: Iterable[str] | None,
    ) -> tuple[str, ...]:
        if categories is None:
            values: Iterable[str] = VOICE_CATEGORIES if detector == "voice" else ()
        elif isinstance(categories, str):
            values = (categories,)
        else:
            values = categories
        normalized = {
            cls._nonempty(category, "required category") for category in values
        }
        return tuple(sorted(normalized))

    def _validate_samples(
        self,
        samples: Sequence[Sample],
        checks: list[ValidationIssue],
        *,
        require_partition: bool,
        sample_status_counts: dict[str, int],
        categories_available: set[str],
    ) -> dict[str, int]:
        partition_distribution = {
            partition: 0 for partition in sorted(DATASET_PARTITIONS)
        }
        partition_distribution["unassigned"] = 0
        partition_distribution["invalid"] = 0
        invalid_partition_samples: list[int] = []
        unassigned_samples: list[int] = []
        invalid_status_samples: list[int] = []
        unvalidated_samples: list[int] = []
        digest_groups: dict[str, list[Sample]] = {}
        multi_path_samples: list[dict[str, Any]] = []

        for sample in samples:
            digest_groups.setdefault(sample.sha256, []).append(sample)
            categories_available.update(sample.categories)
            if sample.partition is None:
                partition_distribution["unassigned"] += 1
                unassigned_samples.append(sample.id)
            elif sample.partition in DATASET_PARTITIONS:
                partition_distribution[sample.partition] += 1
            else:
                invalid_partition_samples.append(sample.id)
                partition_distribution["invalid"] += 1

            if sample.validation_status in sample_status_counts:
                sample_status_counts[sample.validation_status] += 1
            else:
                invalid_status_samples.append(sample.id)
            if sample.validation_status == "invalid":
                invalid_status_samples.append(sample.id)
            elif sample.validation_status == "unvalidated":
                unvalidated_samples.append(sample.id)

            if len(sample.paths) > 1:
                multi_path_samples.append(
                    {
                        "sample_id": sample.id,
                        "sha256": sample.sha256,
                        "paths": list(sample.paths),
                    }
                )

        if invalid_partition_samples:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "partition_value_invalid",
                    "Samples contain partition values not accepted by Dataset Manager.",
                    details={"sample_ids": sorted(set(invalid_partition_samples))},
                )
            )
        elif unassigned_samples and require_partition:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "partition_unassigned",
                    "Every sample needs an explicit partition for this evaluation.",
                    details={"sample_ids": sorted(unassigned_samples)},
                )
            )
        elif unassigned_samples:
            checks.append(
                ValidationIssue(
                    "WARNING",
                    "partition_unassigned",
                    "Some samples are unassigned; partition separation was not required.",
                    required_for_readiness=False,
                    details={"sample_ids": sorted(unassigned_samples)},
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "partition_assignment",
                    "All samples have an accepted explicit partition.",
                    details={"distribution": partition_distribution},
                )
            )

        duplicate_groups = [
            group for group in digest_groups.values() if len(group) > 1
        ]
        if duplicate_groups:
            conflicting = [
                group
                for group in duplicate_groups
                if len({sample.partition for sample in group}) > 1
            ]
            checks.append(
                ValidationIssue(
                    "FAIL" if conflicting else "WARNING",
                    "duplicate_content_records",
                    (
                        "Identical content appears as multiple sample records."
                        if conflicting
                        else "Identical content appears as multiple sample records in the same partition."
                    ),
                    details={
                        "groups": [
                            {
                                "sha256": group[0].sha256,
                                "sample_ids": [sample.id for sample in group],
                                "partitions": [sample.partition for sample in group],
                            }
                            for group in duplicate_groups
                        ]
                    },
                )
            )
        else:
            if multi_path_samples:
                checks.append(
                    ValidationIssue(
                        "WARNING",
                        "duplicate_content_paths",
                        "Some samples have multiple file paths for the same SHA-256.",
                        required_for_readiness=False,
                        details={"samples": multi_path_samples},
                    )
                )
            else:
                checks.append(
                    ValidationIssue(
                        "PASS",
                        "duplicate_content_check",
                        "No duplicate sample records or multiple-path aliases were found.",
                        required_for_readiness=False,
                    )
                )

        if duplicate_groups and multi_path_samples:
            checks.append(
                ValidationIssue(
                    "WARNING",
                    "duplicate_content_paths",
                    "Some samples with duplicate content records also have multiple file paths.",
                    required_for_readiness=False,
                    details={"samples": multi_path_samples},
                )
            )

        if invalid_status_samples:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "sample_validation_invalid",
                    "One or more samples have invalid or unsupported validation state.",
                    details={"sample_ids": sorted(set(invalid_status_samples))},
                )
            )
        elif unvalidated_samples:
            checks.append(
                ValidationIssue(
                    "WARNING",
                    "sample_validation_unvalidated",
                    "Some samples have not been marked valid in the catalog.",
                    details={"sample_ids": sorted(unvalidated_samples)},
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "sample_validation_state",
                    "All samples are marked valid in the catalog.",
                )
            )
        return partition_distribution

    def _validate_files(
        self,
        samples: Sequence[Sample],
        checks: list[ValidationIssue],
    ) -> tuple[Mapping[str, Any], ...]:
        integrity = self._check_integrity()

        if integrity.database_ok:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "sqlite_integrity",
                    "SQLite integrity_check returned ok.",
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "sqlite_integrity",
                    "SQLite integrity_check reported database corruption.",
                )
            )

        results: list[Mapping[str, Any]] = []
        known_sample_ids = {sample.id for sample in samples}
        for file_result in integrity.files:
            results.append(asdict(file_result))
            self._add_file_issue(file_result, checks)
            if file_result.sample_id not in known_sample_ids:
                checks.append(
                    ValidationIssue(
                        "WARNING",
                        "orphan_file_reference",
                        "An integrity result references a sample outside the current catalog listing.",
                        sample_id=file_result.sample_id,
                        path=file_result.path,
                        required_for_readiness=False,
                    )
                )

        referenced_paths = {
            item["path"]
            for item in results
            if item.get("path")
        }
        expected_paths = {
            path
            for sample in samples
            for path in sample.paths
        } | {
            document.path
            for sample in samples
            for document in self._list_annotation_documents(sample.id)
        }
        for path in sorted(expected_paths - referenced_paths):
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "file_integrity_unavailable",
                    "A registered file was not included in the integrity report.",
                    path=path,
                )
            )

        if not integrity.files and samples:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "registered_files_missing",
                    "Registered samples have no file entries in the integrity report.",
                )
            )
        return tuple(results)

    @staticmethod
    def _add_file_issue(
        result: FileIntegrity,
        checks: list[ValidationIssue],
    ) -> None:
        if not result.exists:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "file_missing",
                    result.error or "Registered file does not exist.",
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )
            return
        if result.error is not None:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "file_unreadable_or_invalid",
                    result.error,
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )
            return

        found_failure = False
        if result.hash_matches is False:
            found_failure = True
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "file_hash_mismatch",
                    "Stored SHA-256 does not match the current file.",
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )
        if result.metadata_matches is False:
            found_failure = True
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "wav_metadata_mismatch",
                    "Current WAV metadata does not match the registered metadata.",
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )
        if result.hash_matches is None:
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "file_hash_verification_skipped",
                    "SHA-256 verification is unavailable for this file.",
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )
        if result.metadata_matches is None:
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "file_metadata_verification_skipped",
                    "WAV metadata verification is unavailable for this file.",
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )
        if (
            not found_failure
            and result.hash_matches is True
            and result.metadata_matches is True
        ):
            checks.append(
                ValidationIssue(
                    "PASS",
                    "file_integrity",
                    "File exists, is readable, and matches stored hash/metadata.",
                    sample_id=result.sample_id,
                    path=result.path,
                )
            )

    def _validate_common_annotations(
        self,
        samples: Sequence[Sample],
        checks: list[ValidationIssue],
    ) -> dict[str, int]:
        counts = {status: 0 for status in sorted(ANNOTATION_STATUSES)}
        invalid: list[dict[str, Any]] = []
        nonfinal: list[dict[str, Any]] = []
        annotations_seen = 0
        for sample in samples:
            annotations = self._list_annotations(sample.id)
            for annotation in annotations:
                annotations_seen += 1
                if annotation.annotation_status in counts:
                    counts[annotation.annotation_status] += 1
                if (
                    not self._valid_annotation(annotation, sample)
                    or annotation.annotation_status not in ANNOTATION_STATUSES
                ):
                    invalid.append(
                        {
                            "annotation_id": annotation.id,
                            "sample_id": sample.id,
                        }
                    )
                elif annotation.annotation_status != "validated":
                    nonfinal.append(
                        {
                            "annotation_id": annotation.id,
                            "sample_id": sample.id,
                            "annotation_status": annotation.annotation_status,
                        }
                    )

        if invalid:
            checks.append(
                ValidationIssue(
                    "FAIL",
                    "annotation_interval_invalid",
                    "One or more intervals violate the shared annotation schema or sample duration.",
                    details={"annotations": invalid},
                )
            )
        else:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "annotation_interval_integrity",
                    "Shared interval annotations have valid components and bounds.",
                    details={"annotation_count": annotations_seen},
                )
            )
        if nonfinal:
            checks.append(
                ValidationIssue(
                    "WARNING",
                    "annotation_review_incomplete",
                    "Some shared annotations are not in validated status.",
                    details={"annotations": nonfinal},
                )
            )
        elif annotations_seen:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "annotation_review_status",
                    "All shared annotations are marked validated.",
                    details={"annotation_count": annotations_seen},
                )
            )
        return counts

    @staticmethod
    def _valid_annotation(annotation: Annotation, sample: Sample) -> bool:
        return (
            annotation.component in DATASET_COMPONENTS
            and math.isfinite(annotation.start)
            and math.isfinite(annotation.end)
            and 0.0 <= annotation.start < annotation.end
            and annotation.end <= sample.duration_seconds
        )

    def _validate_voice(
        self,
        samples: Sequence[Sample],
        checks: list[ValidationIssue],
        categories_available: set[str],
    ) -> tuple[str, dict[str, int]]:
        covered_samples = 0
        uncovered_samples = 0
        for sample in samples:
            documents = tuple(
                document
                for document in self._list_annotation_documents(sample.id)
                if document.format == "voice_evaluator_v1"
            )
            valid_documents = 0
            if len(documents) > 1:
                checks.append(
                    ValidationIssue(
                        "WARNING",
                        "multiple_voice_annotation_documents",
                        "Multiple Voice Evaluator documents are linked; choose one explicitly for evaluation.",
                        sample_id=sample.id,
                        details={"paths": [document.path for document in documents]},
                    )
                )
            for document in documents:
                try:
                    annotation = load_voice_annotations(document.path)
                except (OSError, ValueError) as exc:
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "voice_annotation_incompatible",
                            f"Document does not satisfy the Voice Evaluator schema: {exc}",
                            sample_id=sample.id,
                            path=document.path,
                        )
                    )
                    continue

                document_valid = True
                if not math.isclose(
                    annotation.duration_seconds,
                    sample.duration_seconds,
                    rel_tol=0.0,
                    abs_tol=_DURATION_ABS_TOLERANCE_SECONDS,
                ):
                    document_valid = False
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "voice_annotation_duration_mismatch",
                            "Voice annotation duration differs from registered audio duration.",
                            sample_id=sample.id,
                            path=document.path,
                            details={
                                "annotation_duration": annotation.duration_seconds,
                                "audio_duration": sample.duration_seconds,
                            },
                        )
                    )

                if "demonstration" in annotation.data_status.casefold():
                    document_valid = False
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "voice_demonstration_data",
                            "Demonstration annotations are not valid ground truth.",
                            sample_id=sample.id,
                            path=document.path,
                        )
                    )
                elif annotation.data_status != "manual_annotations":
                    checks.append(
                        ValidationIssue(
                            "WARNING",
                            "voice_annotation_provenance_unconfirmed",
                            "Voice annotation data_status is not manual_annotations.",
                            sample_id=sample.id,
                            path=document.path,
                            required_for_readiness=False,
                            details={"data_status": annotation.data_status},
                        )
                    )

                if not self._voice_source_matches(annotation, document.path, sample):
                    document_valid = False
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "voice_annotation_source_mismatch",
                            "Voice annotation source path or optional SHA-256 does not identify this registered sample.",
                            sample_id=sample.id,
                            path=document.path,
                        )
                    )

                if document_valid:
                    valid_documents += 1
                    categories_available.update(
                        segment.content_type for segment in annotation.segments
                    )
                    checks.append(
                        ValidationIssue(
                            "PASS",
                            "voice_annotation_schema",
                            "Document passes the Voice Evaluator loader and covers the full duration.",
                            sample_id=sample.id,
                            path=document.path,
                            details={
                                "segment_count": len(annotation.segments),
                                "data_status": annotation.data_status,
                            },
                        )
                    )

            if valid_documents:
                covered_samples += 1
                checks.append(
                    ValidationIssue(
                        "PASS",
                        "voice_sample_coverage",
                        "Sample has compatible full-duration Voice annotations.",
                        sample_id=sample.id,
                    )
                )
            else:
                uncovered_samples += 1
                shared_voice_annotations = self._list_annotations(
                    sample.id,
                    component="voice",
                )
                message = (
                    "Shared intervals are not automatically convertible to the Voice Evaluator schema."
                    if shared_voice_annotations
                    else "No compatible Voice Evaluator annotation document is linked."
                )
                checks.append(
                    ValidationIssue(
                        "FAIL",
                        "voice_sample_coverage_missing",
                        message,
                        sample_id=sample.id,
                    )
                )

        if samples and uncovered_samples == 0:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "voice_annotation_coverage",
                    "Every sample has a compatible full-duration Voice annotation.",
                    details={"covered_samples": covered_samples},
                )
            )
            return "compatible", {
                "covered_samples": covered_samples,
                "uncovered_samples": uncovered_samples,
            }
        if not samples:
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "voice_annotation_coverage",
                    "Voice annotation coverage cannot be assessed for an empty dataset.",
                )
            )
        return "pending", {
            "covered_samples": covered_samples,
            "uncovered_samples": uncovered_samples,
        }

    @staticmethod
    def _voice_source_matches(annotation: Any, document_path: str, sample: Sample) -> bool:
        source = annotation.source
        audio_path_value = source.get("audio_path")
        if not isinstance(audio_path_value, str) or not audio_path_value.strip():
            return False
        audio_path = Path(audio_path_value).expanduser()
        if not audio_path.is_absolute():
            audio_path = Path(document_path).parent / audio_path
        resolved_audio_path = str(audio_path.resolve())
        if resolved_audio_path not in sample.paths:
            return False
        source_hash = source.get("sha256")
        return source_hash is None or (
            isinstance(source_hash, str)
            and source_hash.casefold() == sample.sha256.casefold()
        )

    def _validate_kick(
        self,
        samples: Sequence[Sample],
        checks: list[ValidationIssue],
    ) -> tuple[str, dict[str, int]]:
        covered_samples = 0
        uncovered_samples = 0
        has_shared_kick_intervals = False
        for sample in samples:
            documents = tuple(
                document
                for document in self._list_annotation_documents(sample.id)
                if document.format == "kick_evaluator_v1"
            )
            if len(documents) > 1:
                checks.append(
                    ValidationIssue(
                        "WARNING",
                        "multiple_kick_annotation_documents",
                        "Multiple Kick Evaluator documents are linked; choose one explicitly for evaluation.",
                        sample_id=sample.id,
                        details={"paths": [document.path for document in documents]},
                    )
                )
            valid_documents: list[AnnotationDocument] = []
            for document in documents:
                try:
                    annotation = load_kick_annotations(document.path)
                except (OSError, ValueError) as exc:
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "kick_annotation_incompatible",
                            f"Document does not satisfy the Kick Evaluator schema: {exc}",
                            sample_id=sample.id,
                            path=document.path,
                        )
                    )
                    continue
                document_valid = True
                if not math.isclose(
                    annotation.duration_seconds,
                    sample.duration_seconds,
                    rel_tol=0.0,
                    abs_tol=_DURATION_ABS_TOLERANCE_SECONDS,
                ):
                    document_valid = False
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "kick_annotation_duration_mismatch",
                            "Kick annotation duration differs from registered audio duration.",
                            sample_id=sample.id,
                            path=document.path,
                            details={
                                "annotation_duration": annotation.duration_seconds,
                                "audio_duration": sample.duration_seconds,
                            },
                        )
                    )
                if "demonstration" in annotation.data_status.casefold():
                    document_valid = False
                    checks.append(
                        ValidationIssue(
                            "FAIL",
                            "kick_demonstration_data",
                            "Demonstration timestamps are not valid ground truth.",
                            sample_id=sample.id,
                            path=document.path,
                        )
                    )
                elif annotation.data_status != "manual_annotations":
                    checks.append(
                        ValidationIssue(
                            "WARNING",
                            "kick_annotation_provenance_unconfirmed",
                            "Kick annotation data_status is not manual_annotations.",
                            sample_id=sample.id,
                            path=document.path,
                            required_for_readiness=False,
                            details={"data_status": annotation.data_status},
                        )
                    )
                if document_valid:
                    valid_documents.append(document)
                    checks.append(
                        ValidationIssue(
                            "PASS",
                            "kick_annotation_schema",
                            "Document passes the Kick Evaluator event-timestamp annotation loader.",
                            sample_id=sample.id,
                            path=document.path,
                            details={
                                "reference_event_count": len(annotation.reference_kicks),
                                "tolerance_ms": annotation.tolerance_ms,
                            },
                        )
                    )

            shared_kick_annotations = self._list_annotations(
                sample.id,
                component="kick",
            )
            has_shared_kick_intervals = (
                has_shared_kick_intervals or bool(shared_kick_annotations)
            )
            if valid_documents:
                covered_samples += 1
                checks.append(
                    ValidationIssue(
                        "PASS",
                        "kick_sample_coverage",
                        "Sample has a compatible Kick Evaluator reference-event document.",
                        sample_id=sample.id,
                    )
                )
                for document in valid_documents:
                    checks.append(
                        ValidationIssue(
                            "WARNING",
                            "kick_source_binding_unverifiable",
                            "The legacy Kick annotation schema has no audio path or audio hash; association relies on the catalog link and matching duration.",
                            sample_id=sample.id,
                            path=document.path,
                            required_for_readiness=False,
                        )
                    )
            else:
                uncovered_samples += 1
                checks.append(
                    ValidationIssue(
                        "FAIL",
                        "kick_sample_coverage_missing",
                        "No compatible Kick Evaluator event-timestamp annotation is linked.",
                        sample_id=sample.id,
                    )
                )

        if has_shared_kick_intervals and uncovered_samples:
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "kick_interval_conversion_pending",
                    "Shared kick intervals are not Kick event timestamps and are not converted automatically.",
                )
            )

        if samples and uncovered_samples == 0:
            checks.append(
                ValidationIssue(
                    "PASS",
                    "kick_annotation_coverage",
                    "Every sample has a compatible Kick reference-event annotation.",
                    details={"covered_samples": covered_samples},
                )
            )
            return "compatible", {
                "covered_samples": covered_samples,
                "uncovered_samples": uncovered_samples,
            }
        if not samples:
            checks.append(
                ValidationIssue(
                    "SKIPPED",
                    "kick_annotation_coverage",
                    "Kick annotation coverage cannot be assessed for an empty dataset.",
                )
            )
        return "pending", {
            "covered_samples": covered_samples,
            "uncovered_samples": uncovered_samples,
        }

    @staticmethod
    def _build_report(
        *,
        dataset_id: str,
        detector: str | None,
        detector_compatibility: str,
        samples: Sequence[Sample],
        partition_distribution: Mapping[str, int],
        recording_group_count: int,
        recording_group_partition_distribution: Mapping[str, int],
        ungrouped_sample_count: int,
        sample_status_counts: Mapping[str, int],
        annotation_status_counts: Mapping[str, int],
        integrity_results: Sequence[Mapping[str, Any]],
        categories_available: Iterable[str],
        categories_missing: Iterable[str],
        detector_coverage: Mapping[str, int],
        checks: list[ValidationIssue],
    ) -> ValidationReport:
        if any(issue.status == "FAIL" for issue in checks) or any(
            issue.status == "SKIPPED" and issue.required_for_readiness
            for issue in checks
        ):
            result = "NOT_READY"
        elif any(
            issue.status in {"WARNING", "SKIPPED"}
            for issue in checks
        ):
            result = "READY_WITH_WARNINGS"
        else:
            result = "READY"
        return ValidationReport(
            validator_version=VALIDATOR_VERSION,
            generated_at=datetime.now(timezone.utc).isoformat(),
            dataset_id=dataset_id,
            detector=detector,
            detector_compatibility=detector_compatibility,
            result=result,
            total_samples=len(samples),
            partition_distribution=dict(partition_distribution),
            recording_group_count=recording_group_count,
            recording_group_partition_distribution=dict(
                recording_group_partition_distribution
            ),
            ungrouped_sample_count=ungrouped_sample_count,
            sample_validation_status_counts=dict(sample_status_counts),
            annotation_status_counts=dict(annotation_status_counts),
            file_integrity=tuple(dict(item) for item in integrity_results),
            categories_available=tuple(sorted(set(categories_available))),
            categories_missing=tuple(sorted(set(categories_missing))),
            detector_annotation_coverage=dict(detector_coverage),
            checks=tuple(checks),
        )

    def export_json(
        self,
        report: ValidationReport,
        output_path: str | Path,
    ) -> Path:
        """Write a report exclusively; an existing report is never replaced."""
        if not isinstance(report, ValidationReport):
            raise TypeError("report must be a ValidationReport.")
        path = Path(output_path)
        try:
            with path.open("x", encoding="utf-8") as output_file:
                json.dump(
                    report.to_dict(),
                    output_file,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                output_file.write("\n")
        except FileExistsError:
            raise
        except OSError as exc:
            raise ValueError(f"Could not write validation report {path}: {exc}") from exc
        return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a local NOVARE dataset without modifying it."
    )
    parser.add_argument("--detector", choices=("voice", "kick"))
    parser.add_argument("--dataset-id")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--allow-unpartitioned",
        action="store_true",
        help="Report unassigned samples as warnings instead of failures.",
    )
    parser.add_argument(
        "--strict-source-isolation",
        action="store_true",
        help="Fail validation when samples lack known recording-group lineage.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    manager: DatasetManager | None = None
    try:
        database_path = Path(
            DATASET_DATABASE if args.database is None else args.database
        ).expanduser().resolve()
        if not database_path.is_file():
            raise FileNotFoundError(
                f"Dataset catalog database does not exist: {database_path}"
            )
        manager = DatasetManager(database_path)
        validator = DatasetValidator(manager)
        report = validator.validate(
            detector=args.detector,
            dataset_id=args.dataset_id,
            require_partition=not args.allow_unpartitioned,
            strict_source_isolation=args.strict_source_isolation,
        )
        if args.output is not None:
            path = validator.export_json(report, args.output)
            print(f"Validation report written: {path}")
        else:
            print(
                json.dumps(
                    report.to_dict(),
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
        return 0 if report.result != "NOT_READY" else 1
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if manager is not None:
            manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
