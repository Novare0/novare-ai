"""Tests for local dataset collection and its Dataset Manager integration."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
import wave
from unittest.mock import patch

from dataset.collection import (
    CollectionReadinessError,
    DatasetCollection,
)
from dataset.manager import DatasetManager


class TestDatasetCollection(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.manager = DatasetManager(self.root / "collection.sqlite3")
        self.addCleanup(self.manager.close)
        self.collection = DatasetCollection(self.manager)

    def write_wav(self, path: Path, *, frames: int = 4800) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(48000)
            audio.writeframes(b"\x00\x00" * frames)
        return path

    def voice_document(self, path: Path, audio_path: Path) -> Path:
        document = {
            "schema_version": 1,
            "session": "collection-test",
            "duration_seconds": 0.1,
            "source": {
                "audio_path": str(audio_path.resolve()),
                "provenance": "synthetic",
            },
            "segments": [
                {
                    "start_seconds": 0.0,
                    "end_seconds": 0.1,
                    "label": "silence",
                    "content_type": "silence",
                }
            ],
            "data_status": "manual_annotations",
        }
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def kick_document(self, path: Path) -> Path:
        path.write_text(
            json.dumps(
                {
                    "session": "collection-test",
                    "duration": 0.1,
                    "tolerance_ms": 50,
                    "reference_kicks": [0.05],
                    "data_status": "manual_annotations",
                }
            ),
            encoding="utf-8",
        )
        return path

    def ready_voice_item(self):
        audio = self.write_wav(self.root / "ready.wav")
        item = self.collection.import_audio(
            audio,
            provenance="synthetic",
            categories=("voice",),
            partition="development",
        )
        document = self.voice_document(
            self.root / "ready.voice.json",
            audio,
        )
        self.collection.attach_annotation_document(
            item.sample.id,
            document,
            detector="voice",
        )
        report = self.collection.validate(item.sample.id, detector="voice")
        return self.collection.mark_ready(item.sample.id), report

    def test_import_registers_audio_and_tracks_metadata(self):
        audio = self.write_wav(self.root / "import.wav")
        staged = self.collection.stage_import(
            audio,
            provenance="licensed_source",
        )
        self.assertEqual(staged.state, "imported")
        item = self.collection.register(
            staged,
            categories=("voice", "acoustic"),
            partition="development",
        )

        self.assertEqual(item.state, "categorized")
        self.assertEqual(item.provenance, "licensed_source")
        self.assertEqual(item.component_categories, ("voice",))
        self.assertEqual(item.descriptive_categories, ("acoustic",))
        self.assertTrue(item.sample.paths[0].endswith("import.wav"))
        found = self.collection.get_by_hash(item.sample.sha256)
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.sample.id, item.sample.id)

    def test_missing_and_unreadable_audio_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            self.collection.stage_import(self.root / "missing.wav")

        audio = self.write_wav(self.root / "unreadable.wav")
        with patch.object(Path, "open", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.collection.stage_import(audio)

    def test_invalid_audio_is_rejected_by_existing_wav_registration(self):
        invalid = self.root / "invalid.wav"
        invalid.write_bytes(b"not a wav file")
        candidate = self.collection.stage_import(invalid)

        with self.assertRaisesRegex(ValueError, "Could not read WAV"):
            self.collection.register(candidate)
        self.assertEqual(self.manager.list_samples(), ())

    def test_duplicate_content_uses_one_record_and_rejects_provenance_conflict(self):
        first_path = self.write_wav(self.root / "first.wav")
        duplicate_path = self.root / "copy.wav"
        duplicate_path.write_bytes(first_path.read_bytes())
        first = self.collection.import_audio(
            first_path,
            provenance="synthetic",
            partition="development",
        )
        duplicate = self.collection.import_audio(
            duplicate_path,
            provenance="synthetic",
        )

        self.assertEqual(first.sample.id, duplicate.sample.id)
        self.assertTrue(duplicate.duplicate_content)
        self.assertTrue(duplicate.new_file_location)
        self.assertEqual(len(duplicate.sample.paths), 2)
        with self.assertRaisesRegex(ValueError, "different collection provenance"):
            self.collection.import_audio(
                duplicate_path,
                provenance="public_domain",
            )
        self.assertEqual(len(self.manager.list_samples()), 1)

    def test_category_assignment_and_invalid_categories(self):
        audio = self.write_wav(self.root / "category.wav")
        item = self.collection.import_audio(audio)
        updated = self.collection.add_categories(
            item.sample.id,
            ("kick", "drums", "electronic"),
        )

        self.assertEqual(updated.state, "categorized")
        self.assertEqual(updated.component_categories, ("drums", "kick"))
        self.assertEqual(updated.descriptive_categories, ("electronic",))
        with self.assertRaisesRegex(ValueError, "category must be one of"):
            self.collection.add_categories(item.sample.id, "hip_hop")

    def test_provenance_and_partition_values_are_explicit(self):
        audio = self.write_wav(self.root / "partition.wav")
        with self.assertRaisesRegex(ValueError, "provenance must be one of"):
            self.collection.stage_import(audio, provenance="unknown-rights")
        item = self.collection.import_audio(audio)
        with self.assertRaisesRegex(ValueError, "partition must be"):
            self.collection.assign_partition(item.sample.id, "train")
        assigned = self.collection.assign_partition(
            item.sample.id,
            "validation",
        )
        self.assertEqual(assigned.sample.partition, "validation")

    def test_state_transitions_require_annotation_and_validation(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "states.wav"),
            categories=("kick",),
        )
        with self.assertRaisesRegex(ValueError, "human-reference annotation"):
            self.manager.transition_collection_state(item.sample.id, "annotated")
        with self.assertRaisesRegex(
            ValueError,
            "Invalid collection state transition",
        ):
            self.manager.transition_collection_state(item.sample.id, "ready")

        annotation = self.collection.add_common_annotation(
            item.sample.id,
            start=0.01,
            end=0.03,
            component="kick",
            label="kick",
            annotator="reviewer",
            annotation_status="reviewed",
        )
        self.assertEqual(annotation.origin, "human_reference")
        self.assertEqual(
            self.collection.get(item.sample.id).state,
            "annotated",
        )
        with self.assertRaisesRegex(ValueError, "detector must be specified"):
            self.manager.transition_collection_state(item.sample.id, "validated")

    def test_public_state_transition_persists_and_rejects_invalid_edges(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "public-transition.wav"),
            categories=("kick",),
        )

        transitioned = self.manager.transition_collection_state(
            item.sample.id,
            "rejected",
        )
        self.assertEqual(transitioned.state, "rejected")
        self.assertEqual(
            self.manager.get_sample(item.sample.id).validation_status,
            "invalid",
        )
        with self.assertRaisesRegex(
            ValueError,
            "Invalid collection state transition",
        ):
            self.manager.transition_collection_state(item.sample.id, "categorized")
        with self.assertRaisesRegex(ValueError, "state must be one of"):
            self.manager.transition_collection_state(item.sample.id, "pending_review")
        self.assertEqual(
            self.manager.get_collection_metadata(item.sample.id).state,
            "rejected",
        )

        self.manager.close()
        reopened = DatasetManager(self.root / "collection.sqlite3")
        self.addCleanup(reopened.close)
        self.assertEqual(
            reopened.get_collection_metadata(item.sample.id).state,
            "rejected",
        )
        self.assertEqual(
            reopened.get_sample(item.sample.id).validation_status,
            "invalid",
        )

    def test_public_state_transition_rolls_back_partial_updates(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "transition-rollback.wav"),
            categories=("kick",),
        )
        with self.manager._connection() as connection:
            connection.execute(
                """
                CREATE TRIGGER fail_collection_state_update
                BEFORE UPDATE ON collection_records
                WHEN OLD.state = 'categorized' AND NEW.state = 'rejected'
                BEGIN
                    SELECT RAISE(ABORT, 'forced state update failure');
                END
                """
            )

        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "forced state update failure",
        ):
            self.manager.transition_collection_state(item.sample.id, "rejected")

        metadata = self.manager.get_collection_metadata(item.sample.id)
        sample = self.manager.get_sample(item.sample.id)
        self.assertEqual(metadata.state, "categorized")
        self.assertIsNone(metadata.validated_for)
        self.assertEqual(sample.validation_status, "unvalidated")

    def test_collection_rejection_uses_manager_transition_api(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "collection-reject.wav"),
        )

        rejected = self.collection.reject(item.sample.id)

        self.assertEqual(rejected.state, "rejected")
        self.assertEqual(
            self.manager.get_sample(item.sample.id).validation_status,
            "invalid",
        )

    def test_partition_changes_warn_and_do_not_split_duplicate_content(self):
        first_path = self.write_wav(self.root / "partition-a.wav")
        copy_path = self.root / "partition-b.wav"
        copy_path.write_bytes(first_path.read_bytes())
        first = self.collection.import_audio(
            first_path,
            categories=("bass",),
            partition="development",
        )
        duplicate = self.collection.import_audio(
            copy_path,
            provenance="unknown",
        )

        with self.assertWarnsRegex(UserWarning, "invalidate the previous separation"):
            updated = self.collection.assign_partition(
                first.sample.id,
                "test",
            )
        self.assertEqual(updated.sample.id, duplicate.sample.id)
        self.assertEqual(updated.sample.partition, "test")
        with self.assertRaisesRegex(ValueError, "already belongs to partition"):
            self.collection.import_audio(
                copy_path,
                provenance="unknown",
                partition="development",
            )

    def test_validator_blocks_ready_when_required_metadata_is_missing(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "not-ready.wav"),
            categories=("voice",),
            partition="development",
        )
        with self.assertRaises(CollectionReadinessError):
            self.collection.validate(item.sample.id, detector="voice")
        with self.assertRaises(CollectionReadinessError):
            self.collection.mark_ready(item.sample.id)
        self.assertEqual(self.collection.get(item.sample.id).state, "categorized")

    def test_voice_loader_integration_validation_and_ready_transition(self):
        item, report = self.ready_voice_item()

        self.assertEqual(report.detector_compatibility, "compatible")
        self.assertIn(report.result, {"READY", "READY_WITH_WARNINGS"})
        self.assertEqual(item.state, "ready")
        self.assertEqual(item.validated_for, "voice")
        self.assertEqual(item.annotation_status, "human_reviewed")
        with self.assertRaisesRegex(ValueError, "partition cannot be reassigned"):
            self.manager.set_partition(item.sample.id, "test")
        with self.assertRaisesRegex(ValueError, "validation state cannot be changed"):
            self.manager.set_validation_status(item.sample.id, "unvalidated")

    def test_ready_transition_rechecks_integrity_after_validation(self):
        audio = self.write_wav(self.root / "changed-after-validation.wav")
        item = self.collection.import_audio(
            audio,
            provenance="synthetic",
            categories=("voice",),
            partition="development",
        )
        self.collection.attach_annotation_document(
            item.sample.id,
            self.voice_document(self.root / "changed.voice.json", audio),
            detector="voice",
        )
        self.collection.validate(item.sample.id, detector="voice")
        changed = bytearray(audio.read_bytes())
        changed[-1] = 1
        audio.write_bytes(changed)

        with self.assertRaises(CollectionReadinessError):
            self.collection.mark_ready(item.sample.id)
        self.assertEqual(
            self.collection.get(item.sample.id).state,
            "validated",
        )

    def test_kick_loader_integration_preserves_legacy_binding_warning(self):
        audio = self.write_wav(self.root / "kick.wav")
        item = self.collection.import_audio(
            audio,
            provenance="synthetic",
            categories=("kick",),
            partition="test",
        )
        document = self.kick_document(self.root / "kick.json")
        self.collection.attach_annotation_document(
            item.sample.id,
            document,
            detector="kick",
        )
        report = self.collection.validate(item.sample.id, detector="kick")
        ready = self.collection.mark_ready(item.sample.id)

        self.assertEqual(report.detector_compatibility, "compatible")
        self.assertTrue(
            any(
                issue.code == "kick_source_binding_unverifiable"
                for issue in report.warnings
            )
        )
        self.assertEqual(ready.state, "ready")

    def test_detector_output_is_not_accepted_as_ground_truth(self):
        audio = self.write_wav(self.root / "detector-output.wav")
        item = self.collection.import_audio(
            audio,
            categories=("voice",),
            partition="development",
        )
        document = self.voice_document(
            self.root / "prediction.json",
            audio,
        )
        attached = self.collection.attach_annotation_document(
            item.sample.id,
            document,
            detector="voice",
            origin="detector_output",
        )

        self.assertEqual(attached.origin, "detector_output")
        self.assertEqual(self.collection.get(item.sample.id).state, "categorized")
        with self.assertRaises(CollectionReadinessError):
            self.collection.validate(item.sample.id, detector="voice")

    def test_persistence_survives_manager_close_and_reopen(self):
        audio = self.write_wav(self.root / "persist.wav")
        item = self.collection.import_audio(
            audio,
            provenance="public_domain",
            categories=("melody",),
            partition="validation",
        )
        document = self.voice_document(
            self.root / "persist.voice.json",
            audio,
        )
        self.collection.attach_annotation_document(
            item.sample.id,
            document,
            detector="voice",
        )
        self.manager.close()

        reopened = DatasetManager(self.root / "collection.sqlite3")
        self.addCleanup(reopened.close)
        collection = DatasetCollection(reopened)
        restored = collection.get(item.sample.id)

        self.assertIsNotNone(restored)
        self.assertEqual(restored.provenance, "public_domain")
        self.assertEqual(restored.state, "annotated")
        self.assertEqual(restored.sample.partition, "validation")
        self.assertEqual(restored.component_categories, ("melody",))
        self.assertEqual(restored.annotation_status, "human_reviewed")
        self.assertEqual(len(reopened.list_annotation_documents(item.sample.id)), 1)

    def test_annotation_origins_and_statuses_remain_distinct(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "origins.wav"),
            categories=("drums",),
        )
        self.collection.add_common_annotation(
            item.sample.id,
            start=0.0,
            end=0.02,
            component="drums",
            label="hit",
            annotator="human",
        )
        self.assertEqual(
            self.collection.annotation_status(item.sample.id),
            "pending_review",
        )
        self.collection.add_common_annotation(
            item.sample.id,
            start=0.03,
            end=0.05,
            component="drums",
            label="detected-hit",
            annotator="detector-v1",
            origin="detector_output",
        )
        self.assertEqual(
            self.collection.annotation_status(item.sample.id),
            "pending_review",
        )

    def test_collection_summary_counts_states_categories_and_partitions(self):
        self.collection.import_audio(
            self.write_wav(self.root / "summary.wav"),
            provenance="synthetic",
            categories=("bass", "electronic"),
            partition="development",
        )
        summary = self.collection.summary()

        self.assertEqual(summary.sample_count, 1)
        self.assertEqual(summary.state_counts, {"categorized": 1})
        self.assertEqual(summary.provenance_counts, {"synthetic": 1})
        self.assertEqual(summary.partition_counts, {"development": 1})
        self.assertEqual(summary.category_counts, {"bass": 1, "electronic": 1})
        self.assertEqual(summary.annotation_status_counts, {"unannotated": 1})

    def test_operational_errors_are_not_silently_reported_as_success(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "closed.wav"),
        )
        self.manager.close()

        with self.assertRaisesRegex(RuntimeError, "DatasetManager is closed"):
            self.collection.get(item.sample.id)

    def test_legacy_schema_migrates_additively(self):
        legacy_path = self.root / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as connection:
            with connection:
                connection.executescript(
                    """
                    CREATE TABLE samples (id INTEGER PRIMARY KEY);
                    CREATE TABLE annotations (
                        id INTEGER PRIMARY KEY,
                        sample_id INTEGER NOT NULL,
                        start_seconds REAL NOT NULL,
                        end_seconds REAL NOT NULL,
                        component TEXT NOT NULL,
                        label TEXT NOT NULL,
                        annotator TEXT NOT NULL,
                        annotation_status TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE annotation_documents (
                        id INTEGER PRIMARY KEY,
                        sample_id INTEGER NOT NULL,
                        path TEXT NOT NULL UNIQUE,
                        sha256 TEXT NOT NULL,
                        format TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE dataset_schema (version INTEGER NOT NULL);
                    INSERT INTO dataset_schema(version) VALUES (1);
                    INSERT INTO samples(id) VALUES (1);
                    INSERT INTO annotations(
                        id, sample_id, start_seconds, end_seconds, component,
                        label, annotator, annotation_status, created_at
                    ) VALUES (
                        1, 1, 0.0, 0.02, 'kick', 'hit', 'legacy', 'reviewed',
                        '2025-01-01T00:00:00+00:00'
                    );
                    """
                )

        migrated = DatasetManager(legacy_path)
        self.addCleanup(migrated.close)
        with closing(sqlite3.connect(legacy_path)) as connection:
            version = connection.execute(
                "SELECT version FROM dataset_schema"
            ).fetchone()[0]
            annotation_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(annotations)")
            }
            document_columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(annotation_documents)"
                )
            }
            preserved = connection.execute(
                "SELECT origin, annotator FROM annotations WHERE id = 1"
            ).fetchone()

        self.assertEqual(version, 4)
        self.assertIn("origin", annotation_columns)
        self.assertIn("origin", document_columns)
        self.assertEqual(preserved, ("unclassified", "legacy"))
        self.assertIsNone(migrated.get_collection_metadata(1))
        self.assertEqual(migrated.list_recording_groups(), ())
        self.assertIsNone(migrated.get_recording_group_member(1))
        with closing(sqlite3.connect(legacy_path)) as connection:
            trigger_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            }
        self.assertIn("recording_group_partition_state_guard", trigger_names)
        self.assertIn("recording_group_delete_guard", trigger_names)
        self.assertIn("recording_group_member_sample_cascade", trigger_names)

    def test_collection_resource_lifecycle_does_not_close_borrowed_manager(self):
        item = self.collection.import_audio(
            self.write_wav(self.root / "lifecycle.wav"),
        )

        self.assertIsNotNone(self.collection.get(item.sample.id))
        self.assertIsNotNone(self.manager.get_sample(item.sample.id))


if __name__ == "__main__":
    unittest.main()
