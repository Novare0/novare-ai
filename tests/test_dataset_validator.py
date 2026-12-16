"""Tests for read-only validation of temporary synthetic dataset fixtures."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import wave
from unittest.mock import patch

from dataset.manager import DatasetManager
from dataset.validator import DatasetValidationError, DatasetValidator, main


VOICE_CATEGORIES = (
    "singing_solo",
    "singing_with_instruments",
    "harmonic_instruments",
    "electronic_music",
    "acoustic_music",
    "silence",
)


class TestDatasetValidator(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.manager = DatasetManager(self.root / "catalog.sqlite3")
        self.addCleanup(self.manager.close)
        self.validator = DatasetValidator(self.manager)

    def write_wav(self, path: Path, *, sample_rate: int = 48000) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame_count = sample_rate
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(b"\x00\x00\x00\x00" * frame_count)
        return path

    def add_sample(
        self,
        *,
        voice_categories: tuple[str, ...] = VOICE_CATEGORIES,
        voice_status: str = "manual_annotations",
        partition: str | None = "development",
        validation_status: str = "valid",
        add_voice_document: bool = True,
    ):
        audio_path = self.write_wav(self.root / "audio" / "sample.wav")
        sample = self.manager.add_sample(audio_path).sample
        if partition is not None:
            self.manager.set_partition(sample.id, partition)
        self.manager.set_validation_status(sample.id, validation_status)
        if add_voice_document:
            annotation_path = self.root / "annotations" / "voice.json"
            duration = sample.duration_seconds
            segment_duration = duration / len(voice_categories)
            segments = []
            for index, content_type in enumerate(voice_categories):
                start = index * segment_duration
                end = duration if index == len(voice_categories) - 1 else (
                    index + 1
                ) * segment_duration
                label = (
                    "voice"
                    if content_type in {
                        "singing_solo",
                        "singing_with_instruments",
                    }
                    else "silence"
                    if content_type == "silence"
                    else "instrumental"
                )
                segments.append(
                    {
                        "start_seconds": start,
                        "end_seconds": end,
                        "label": label,
                        "content_type": content_type,
                    }
                )
            annotation_path.parent.mkdir(parents=True, exist_ok=True)
            annotation_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "session": "temporary-validator-fixture",
                        "data_status": voice_status,
                        "duration_seconds": duration,
                        "source": {
                            "audio_path": str(audio_path.resolve()),
                            "provenance": (
                                "Temporary synthetic validator test fixture; "
                                "not real annotated audio."
                            ),
                            "sha256": sample.sha256,
                        },
                        "segments": segments,
                    }
                ),
                encoding="utf-8",
            )
            self.manager.add_annotation_document(
                sample.id,
                annotation_path,
                format="voice_evaluator_v1",
            )
        return sample, audio_path

    def add_kick_document(self, sample_id: int, duration: float) -> Path:
        annotation_path = self.root / "annotations" / "kick.json"
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_path.write_text(
            json.dumps(
                {
                    "session": "temporary-silent-kick-fixture",
                    "duration": duration,
                    "tolerance_ms": 80,
                    "reference_kicks": [],
                    "data_status": "manual_annotations",
                }
            ),
            encoding="utf-8",
        )
        self.manager.add_annotation_document(
            sample_id,
            annotation_path,
            format="kick_evaluator_v1",
        )
        return annotation_path

    def issue_codes(self, report):
        return {issue.code for issue in report.checks}

    def test_completely_valid_voice_dataset_passes(self):
        sample, _ = self.add_sample()
        group = self.manager.create_recording_group(partition="development")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )
        stored_sample = self.manager.get_sample(sample.id)

        report = self.validator.validate("voice", dataset_id="voice-fixture")

        self.assertEqual(report.result, "READY")
        self.assertEqual(report.detector_compatibility, "compatible")
        self.assertEqual(report.total_samples, 1)
        self.assertEqual(report.dataset_id, "voice-fixture")
        self.assertEqual(report.categories_missing, ())
        self.assertEqual(report.detector_annotation_coverage["covered_samples"], 1)
        self.assertIn("voice_annotation_coverage", self.issue_codes(report))
        self.assertEqual(report.partition_distribution["development"], 1)
        self.assertEqual(report.recording_group_count, 1)
        self.assertEqual(report.ungrouped_sample_count, 0)
        self.assertEqual(self.manager.get_sample(sample.id), stored_sample)

    def test_missing_audio_file_fails_integrity(self):
        _, audio_path = self.add_sample()
        audio_path.unlink()

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("file_missing", self.issue_codes(report))

    def test_multiple_paths_for_same_content_are_reported(self):
        sample, audio_path = self.add_sample()
        duplicate_path = self.root / "audio" / "duplicate.wav"
        duplicate_path.write_bytes(audio_path.read_bytes())
        duplicate = self.manager.add_sample(duplicate_path)

        report = self.validator.validate("voice")

        self.assertEqual(duplicate.sample.id, sample.id)
        self.assertEqual(report.result, "READY_WITH_WARNINGS")
        self.assertIn("duplicate_content_paths", self.issue_codes(report))
        self.assertEqual(report.total_samples, 1)

    def test_modified_audio_hash_fails_integrity(self):
        _, audio_path = self.add_sample()
        audio_path.write_bytes(audio_path.read_bytes() + b"changed")

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("file_hash_mismatch", self.issue_codes(report))

    def test_changed_wav_metadata_is_reported(self):
        _, audio_path = self.add_sample()
        self.write_wav(audio_path, sample_rate=24000)

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("wav_metadata_mismatch", self.issue_codes(report))
        self.assertIn("file_hash_mismatch", self.issue_codes(report))

    def test_invalid_partition_value_is_reported(self):
        sample, _ = self.add_sample()
        connection = sqlite3.connect(self.manager.database_path)
        try:
            connection.execute("PRAGMA ignore_check_constraints = ON")
            connection.execute(
                "UPDATE samples SET partition = ? WHERE id = ?",
                ("invalid-partition", sample.id),
            )
            connection.commit()
        finally:
            connection.close()

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("partition_value_invalid", self.issue_codes(report))
        self.assertEqual(report.partition_distribution["invalid"], 1)

    def test_sample_without_partition_is_rejected_by_default(self):
        self.add_sample(partition=None)

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("partition_unassigned", self.issue_codes(report))
        self.assertEqual(report.partition_distribution["unassigned"], 1)

    def test_out_of_duration_shared_annotation_is_rejected(self):
        sample, _ = self.add_sample()
        connection = sqlite3.connect(self.manager.database_path)
        try:
            connection.execute(
                """
                INSERT INTO annotations (
                    sample_id, start_seconds, end_seconds, component, label,
                    annotator, annotation_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample.id,
                    0.1,
                    sample.duration_seconds + 0.1,
                    "voice",
                    "invalid-fixture",
                    "test",
                    "validated",
                    "temporary",
                ),
            )
            connection.commit()
        finally:
            connection.close()

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("annotation_interval_invalid", self.issue_codes(report))

    def test_overlapping_components_are_valid(self):
        sample, _ = self.add_sample()
        self.manager.add_annotation(
            sample.id,
            start=0.1,
            end=0.4,
            component="voice",
            label="sung-vocal",
            annotator="reviewer",
            annotation_status="validated",
        )
        self.manager.add_annotation(
            sample.id,
            start=0.1,
            end=0.4,
            component="kick",
            label="kick-hit",
            annotator="reviewer",
            annotation_status="validated",
        )

        report = self.validator.validate("voice")

        self.assertNotIn("annotation_interval_invalid", self.issue_codes(report))
        self.assertEqual(report.annotation_status_counts["validated"], 2)

    def test_incomplete_voice_categories_warn_without_claiming_missing_labels(self):
        self.add_sample(voice_categories=("singing_solo",))

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "READY_WITH_WARNINGS")
        self.assertEqual(
            report.categories_missing,
            tuple(sorted(set(VOICE_CATEGORIES) - {"singing_solo"})),
        )
        self.assertIn("categories_missing", self.issue_codes(report))

    def test_missing_legacy_annotation_document_is_reported(self):
        sample, _ = self.add_sample()
        document = self.manager.list_annotation_documents(sample.id)[0]
        Path(document.path).unlink()

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("file_missing", self.issue_codes(report))
        self.assertIn("voice_sample_coverage_missing", self.issue_codes(report))

    def test_unvalidated_sample_is_a_warning(self):
        self.add_sample(validation_status="unvalidated")

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "READY_WITH_WARNINGS")
        self.assertIn("sample_validation_unvalidated", self.issue_codes(report))
        self.assertEqual(report.sample_validation_status_counts["unvalidated"], 1)

    def test_invalid_sample_state_makes_dataset_not_ready(self):
        self.add_sample(validation_status="invalid")

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("sample_validation_invalid", self.issue_codes(report))

    def test_detector_not_selected_is_explicitly_skipped(self):
        self.add_sample()

        report = self.validator.validate()

        self.assertEqual(report.result, "READY_WITH_WARNINGS")
        self.assertIn("detector_not_selected", self.issue_codes(report))
        self.assertEqual(report.detector_compatibility, "not_requested")

    def test_json_export_is_complete_and_does_not_overwrite(self):
        self.add_sample()
        report = self.validator.validate("voice")
        output_path = self.root / "report.json"

        self.validator.export_json(report, output_path)
        exported = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exported["result"], "READY_WITH_WARNINGS")
        self.assertEqual(exported["validator_version"], "0.2.0")
        self.assertIn("file_integrity", exported)
        self.assertIn("partition_distribution", exported)
        self.assertIn("recording_group_partition_distribution", exported)
        self.assertEqual(exported["ungrouped_sample_count"], 1)
        with self.assertRaises(FileExistsError):
            self.validator.export_json(report, output_path)

    def test_empty_dataset_is_not_ready(self):
        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertEqual(report.total_samples, 0)
        self.assertIn("dataset_empty", self.issue_codes(report))
        self.assertIn("voice_annotation_coverage", self.issue_codes(report))

    def test_voice_detector_uses_its_full_coverage_schema(self):
        sample, _ = self.add_sample()

        report = self.validator.validate("voice")

        self.assertEqual(report.detector, "voice")
        self.assertEqual(report.detector_compatibility, "compatible")
        self.assertIn("voice_annotation_schema", self.issue_codes(report))
        self.assertEqual(
            self.manager.list_annotation_documents(sample.id)[0].format,
            "voice_evaluator_v1",
        )

    def test_kick_interval_only_dataset_is_pending_and_not_ready(self):
        sample, _ = self.add_sample(add_voice_document=False)
        self.manager.add_annotation(
            sample.id,
            start=0.1,
            end=0.2,
            component="kick",
            label="kick-hit",
            annotator="reviewer",
            annotation_status="validated",
        )

        report = self.validator.validate("kick")

        self.assertEqual(report.detector_compatibility, "pending")
        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("kick_sample_coverage_missing", self.issue_codes(report))
        self.assertIn("kick_interval_conversion_pending", self.issue_codes(report))

    def test_kick_legacy_reference_schema_is_supported_with_provenance_warning(self):
        sample, _ = self.add_sample(add_voice_document=False)
        self.add_kick_document(sample.id, sample.duration_seconds)

        report = self.validator.validate("kick")

        self.assertEqual(report.detector_compatibility, "compatible")
        self.assertEqual(report.result, "READY_WITH_WARNINGS")
        self.assertIn("kick_annotation_schema", self.issue_codes(report))
        self.assertIn("kick_source_binding_unverifiable", self.issue_codes(report))

    def test_kick_source_warning_points_to_valid_document_not_invalid_first_document(self):
        sample, _ = self.add_sample(add_voice_document=False)
        invalid_path = self.root / "annotations" / "a-kick-invalid.json"
        invalid_path.parent.mkdir(parents=True, exist_ok=True)
        invalid_path.write_text('{"not":"a kick annotation"}', encoding="utf-8")
        self.manager.add_annotation_document(
            sample.id,
            invalid_path,
            format="kick_evaluator_v1",
        )
        valid_path = self.add_kick_document(sample.id, sample.duration_seconds)

        report = self.validator.validate("kick")

        binding_warnings = [
            issue
            for issue in report.warnings
            if issue.code == "kick_source_binding_unverifiable"
        ]
        self.assertIn("kick_annotation_incompatible", self.issue_codes(report))
        self.assertEqual(len(binding_warnings), 1)
        self.assertEqual(binding_warnings[0].path, str(valid_path.resolve()))
        self.assertNotEqual(binding_warnings[0].path, str(invalid_path.resolve()))

    def test_voice_demonstration_document_is_not_ground_truth(self):
        self.add_sample(voice_status="demonstration_only")

        report = self.validator.validate("voice")

        self.assertEqual(report.result, "NOT_READY")
        self.assertIn("voice_demonstration_data", self.issue_codes(report))

    def test_cli_closes_manager_when_validation_raises(self):
        with (
            patch.object(DatasetManager, "close", autospec=True) as close,
            patch.object(
                DatasetManager,
                "list_samples",
                side_effect=sqlite3.OperationalError("catalog locked"),
            ),
            redirect_stderr(io.StringIO()),
        ):
            result = main(
                [
                    "--detector",
                    "voice",
                    "--database",
                    str(self.manager.database_path),
                ]
            )

        self.assertEqual(result, 2)
        close.assert_called_once()

    def test_cli_does_not_create_a_missing_catalog(self):
        missing_path = self.root / "missing-parent" / "new-catalog.sqlite3"

        with redirect_stderr(io.StringIO()):
            result = main(["--database", str(missing_path)])

        self.assertEqual(result, 2)
        self.assertFalse(missing_path.exists())
        self.assertFalse(missing_path.parent.exists())

    def test_cli_runs_validation_and_exports_report(self):
        self.add_sample()
        output_path = self.root / "cli-report.json"

        with redirect_stdout(io.StringIO()):
            result = main(
                [
                    "--detector",
                    "voice",
                    "--database",
                    str(self.manager.database_path),
                    "--output",
                    str(output_path),
                ]
            )

        exported = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(exported["result"], "READY_WITH_WARNINGS")
        self.assertEqual(exported["detector"], "voice")

    def test_validation_does_not_change_catalog_records(self):
        sample, _ = self.add_sample()
        self.manager.add_sample(
            sample.paths[0],
            categories=("read-only-fixture-category",),
        )
        annotation = self.manager.add_annotation(
            sample.id,
            start=0.1,
            end=0.2,
            component="bass",
            label="low-frequency",
            annotator="reviewer",
            annotation_status="validated",
        )
        before_samples = self.manager.list_samples()
        before_inventory = self.manager.export_inventory()
        before_files = {
            path: Path(path).read_bytes()
            for catalog_sample in before_samples
            for path in (
                *catalog_sample.paths,
                *(
                    document.path
                    for document in self.manager.list_annotation_documents(
                        catalog_sample.id
                    )
                ),
            )
        }

        self.validator.validate("voice")

        after_samples = self.manager.list_samples()
        after_inventory = self.manager.export_inventory()
        after_files = {
            path: Path(path).read_bytes()
            for catalog_sample in after_samples
            for path in (
                *catalog_sample.paths,
                *(
                    document.path
                    for document in self.manager.list_annotation_documents(
                        catalog_sample.id
                    )
                ),
            )
        }
        self.assertEqual(after_samples, before_samples)
        self.assertEqual(after_inventory, before_inventory)
        self.assertEqual(after_files, before_files)
        self.assertIn(annotation, self.manager.list_annotations(sample.id))
        self.assertEqual(after_samples[0].partition, before_samples[0].partition)
        self.assertEqual(after_samples[0].categories, before_samples[0].categories)

    def test_catalog_operation_failures_raise_instead_of_returning_partial_reports(self):
        self.add_sample()
        failing_operations = (
            "list_samples",
            "check_integrity",
            "list_annotations",
            "list_annotation_documents",
        )
        for operation in failing_operations:
            with self.subTest(operation=operation):
                with patch.object(
                    self.manager,
                    operation,
                    side_effect=sqlite3.OperationalError("catalog unavailable"),
                ):
                    with self.assertRaisesRegex(
                        DatasetValidationError,
                        operation,
                    ):
                        self.validator.validate("voice")


if __name__ == "__main__":
    unittest.main()
