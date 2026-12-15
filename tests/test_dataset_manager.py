"""Synthetic tests for the local audio dataset catalog."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Barrier
import unittest
import wave
from unittest.mock import patch

import numpy as np

from dataset.manager import DatasetManager


class TestDatasetManager(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.manager = DatasetManager(self.root / "catalog.sqlite3")

    def write_wav(
        self,
        path: Path,
        *,
        sample_rate: int = 48000,
        channels: int = 2,
        sample_width: int = 2,
        frame_count: int = 4800,
        sample_value: int = 0,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if sample_width == 1:
            samples = np.full(
                (frame_count, channels),
                sample_value + 128,
                dtype=np.uint8,
            )
        elif sample_width == 2:
            samples = np.full(
                (frame_count, channels),
                sample_value,
                dtype="<i2",
            )
        elif sample_width == 3:
            value = sample_value & 0xFFFFFF
            packed = bytes(
                (
                    value & 0xFF,
                    (value >> 8) & 0xFF,
                    (value >> 16) & 0xFF,
                )
            )
            samples = np.frombuffer(
                packed * (frame_count * channels),
                dtype=np.uint8,
            )
        elif sample_width == 4:
            samples = np.full(
                (frame_count, channels),
                sample_value,
                dtype="<i4",
            )
        else:
            raise ValueError("Unsupported test sample width.")

        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(samples.tobytes())
        return path

    def add_sample(self, **kwargs):
        path = self.write_wav(self.root / "track.wav", **kwargs)
        return self.manager.add_sample(path)

    def test_registers_pcm_wav_with_expected_metadata_and_hash(self):
        path = self.write_wav(
            self.root / "metadata.wav",
            sample_rate=24000,
            channels=1,
            sample_width=2,
            frame_count=6000,
        )
        original_bytes = path.read_bytes()

        result = self.manager.add_sample(
            path,
            categories=("acoustic", "vocals"),
        )

        self.assertFalse(result.duplicate_content)
        self.assertTrue(result.new_file_location)
        self.assertEqual(result.sample.duration_seconds, 0.25)
        self.assertEqual(result.sample.sample_rate, 24000)
        self.assertEqual(result.sample.channels, 1)
        self.assertEqual(result.sample.bit_depth, 16)
        self.assertEqual(result.sample.encoding, "pcm")
        self.assertEqual(
            result.sample.sha256,
            hashlib.sha256(original_bytes).hexdigest(),
        )
        self.assertEqual(result.sample.categories, ("acoustic", "vocals"))
        self.assertEqual(path.read_bytes(), original_bytes)

    def test_detects_duplicate_content_and_records_both_locations(self):
        first_path = self.write_wav(self.root / "first.wav")
        second_path = self.root / "copy.wav"
        second_path.write_bytes(first_path.read_bytes())

        first = self.manager.add_sample(first_path, partition="development")
        second = self.manager.add_sample(second_path)

        self.assertTrue(second.duplicate_content)
        self.assertTrue(second.new_file_location)
        self.assertEqual(first.sample.id, second.sample.id)
        self.assertEqual(len(second.sample.paths), 2)
        self.assertEqual(second.sample.partition, "development")
        self.assertEqual(len(self.manager.list_samples()), 1)

    def test_duplicate_content_cannot_be_assigned_to_a_second_partition(self):
        first_path = self.write_wav(self.root / "first.wav")
        duplicate_path = self.root / "duplicate.wav"
        duplicate_path.write_bytes(first_path.read_bytes())
        self.manager.add_sample(first_path, partition="development")

        with self.assertRaisesRegex(ValueError, "already belongs"):
            self.manager.add_sample(duplicate_path, partition="test")

        self.assertEqual(len(self.manager.list_samples()), 1)
        self.assertEqual(len(self.manager.list_samples()[0].paths), 1)

    def test_samples_are_unassigned_until_partition_is_explicit(self):
        sample = self.add_sample().sample

        self.assertIsNone(sample.partition)
        self.assertEqual(
            self.manager.list_samples(partition="validation"),
            (),
        )
        updated = self.manager.set_partition(sample.id, "validation")
        self.assertEqual(updated.partition, "validation")
        self.assertEqual(
            self.manager.list_samples(partition="validation")[0].id,
            sample.id,
        )

    def test_explicit_partition_reassignment_moves_the_unique_content_record(self):
        first_path = self.write_wav(self.root / "partition-a.wav")
        duplicate_path = self.root / "partition-b.wav"
        duplicate_path.write_bytes(first_path.read_bytes())
        first = self.manager.add_sample(
            first_path,
            partition="development",
        ).sample
        duplicate = self.manager.add_sample(duplicate_path).sample

        updated = self.manager.set_partition(first.id, "test")

        self.assertEqual(updated.partition, "test")
        self.assertEqual(updated.id, duplicate.id)
        self.assertEqual(len(updated.paths), 2)
        self.assertEqual(self.manager.list_samples(partition="development"), ())
        self.assertEqual(
            [sample.id for sample in self.manager.list_samples(partition="test")],
            [updated.id],
        )

    def test_categories_and_validation_state_can_be_queried_and_updated(self):
        sample = self.manager.add_sample(
            self.write_wav(self.root / "categorized.wav"),
            categories=("trap", "808"),
        ).sample

        self.assertEqual(
            self.manager.list_samples(category="trap")[0].id,
            sample.id,
        )
        self.assertEqual(
            self.manager.list_samples(validation_status="unvalidated")[0].id,
            sample.id,
        )
        updated = self.manager.set_validation_status(sample.id, "valid")
        self.assertEqual(updated.validation_status, "valid")
        self.assertEqual(
            self.manager.list_samples(validation_status="valid")[0].id,
            sample.id,
        )

    def test_registers_annotations_for_all_components_with_overlaps(self):
        sample = self.add_sample().sample
        voice = self.manager.add_annotation(
            sample.id,
            start=0.02,
            end=0.08,
            component="voice",
            label="singing",
            annotator="annotator-a",
            annotation_status="reviewed",
        )
        kick = self.manager.add_annotation(
            sample.id,
            start=0.03,
            end=0.05,
            component="kick",
            label="kick-hit",
            annotator="annotator-b",
        )
        for component in ("melody", "drums", "bass"):
            self.manager.add_annotation(
                sample.id,
                start=0.02,
                end=0.08,
                component=component,
                label=f"{component}-activity",
                annotator="annotator-a",
            )

        annotations = self.manager.list_annotations(sample.id)

        self.assertEqual(len(annotations), 5)
        self.assertEqual(voice.annotation_status, "reviewed")
        self.assertEqual(kick.start, 0.03)
        self.assertEqual(
            len(self.manager.list_annotations(sample.id, component="voice")),
            1,
        )
        self.assertEqual(
            len(
                self.manager.list_annotations(
                    sample.id,
                    annotation_status="draft",
                )
            ),
            4,
        )

    def test_identical_annotation_retry_is_idempotent_but_other_annotators_are_kept(self):
        sample = self.add_sample().sample
        original = self.manager.add_annotation(
            sample.id,
            start=0.01,
            end=0.04,
            component="voice",
            label="singing",
            annotator="reviewer-a",
            annotation_status="draft",
        )
        retry = self.manager.add_annotation(
            sample.id,
            start=0.01,
            end=0.04,
            component="voice",
            label="singing",
            annotator="reviewer-a",
            annotation_status="validated",
        )
        independent = self.manager.add_annotation(
            sample.id,
            start=0.01,
            end=0.04,
            component="voice",
            label="singing",
            annotator="reviewer-b",
            annotation_status="reviewed",
        )

        annotations = self.manager.list_annotations(sample.id)

        self.assertEqual(retry.id, original.id)
        self.assertEqual(retry.annotation_status, "draft")
        self.assertNotEqual(independent.id, original.id)
        self.assertEqual(len(annotations), 2)
        self.assertEqual(
            {annotation.annotator for annotation in annotations},
            {"reviewer-a", "reviewer-b"},
        )

    def test_add_annotation_does_not_depend_on_a_post_commit_read(self):
        sample = self.add_sample().sample

        with patch.object(
            self.manager,
            "get_annotation",
            side_effect=AssertionError("Post-commit lookup must not be used."),
        ):
            annotation = self.manager.add_annotation(
                sample.id,
                start=0.01,
                end=0.04,
                component="kick",
                label="kick-hit",
                annotator="reviewer",
            )

        self.assertEqual(annotation.id, self.manager.list_annotations(sample.id)[0].id)

    def test_concurrent_identical_annotation_retries_create_one_record(self):
        sample = self.add_sample().sample
        start_together = Barrier(2)

        def add_same_annotation():
            start_together.wait()
            return self.manager.add_annotation(
                sample.id,
                start=0.01,
                end=0.04,
                component="bass",
                label="bass-activity",
                annotator="reviewer",
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = tuple(executor.map(lambda _: add_same_annotation(), range(2)))

        self.assertEqual(results[0].id, results[1].id)
        self.assertEqual(len(self.manager.list_annotations(sample.id)), 1)

    def test_sqlite_connections_close_after_success_and_exception(self):
        sample = self.add_sample().sample
        successful_connection = self.manager._connect()
        with patch.object(self.manager, "_connect", return_value=successful_connection):
            self.manager.get_sample(sample.id)
        with self.assertRaises(sqlite3.ProgrammingError):
            successful_connection.execute("SELECT 1")

        failing_connection = self.manager._connect()
        with (
            patch.object(self.manager, "_connect", return_value=failing_connection),
            patch.object(
                self.manager,
                "_sample_from_row",
                side_effect=RuntimeError("Synthetic read failure."),
            ),
            self.assertRaisesRegex(RuntimeError, "Synthetic read failure"),
        ):
            self.manager.get_sample(sample.id)
        with self.assertRaises(sqlite3.ProgrammingError):
            failing_connection.execute("SELECT 1")

    def test_rejects_invalid_annotation_intervals_and_fields(self):
        sample = self.add_sample().sample
        invalid = (
            {"start": -0.1, "end": 0.1, "component": "voice", "label": "singing"},
            {"start": 0.2, "end": 0.1, "component": "voice", "label": "singing"},
            {"start": 0.0, "end": 0.2, "component": "guitar", "label": "music"},
            {"start": 0.0, "end": 0.2, "component": "voice", "label": ""},
            {"start": 0.0, "end": 2.0, "component": "voice", "label": "singing"},
            {"start": float("nan"), "end": 0.1, "component": "voice", "label": "singing"},
        )
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.manager.add_annotation(
                        sample.id,
                        **values,
                        annotator="reviewer",
                    )

        with self.assertRaises(ValueError):
            self.manager.add_annotation(
                sample.id,
                start=0.0,
                end=0.1,
                component="voice",
                label="singing",
                annotator="reviewer",
                annotation_status="unknown",
            )

    def test_annotation_document_association_preserves_legacy_json(self):
        sample = self.add_sample().sample
        legacy_path = self.root / "kick-annotations.json"
        legacy_payload = {
            "session": "legacy-kick-session",
            "duration": sample.duration_seconds,
            "tolerance_ms": 80,
            "reference_kicks": [0.02],
            "data_status": "manual_annotations",
        }
        original = json.dumps(legacy_payload).encode("utf-8")
        legacy_path.write_bytes(original)

        document = self.manager.add_annotation_document(
            sample.id,
            legacy_path,
            format="kick_evaluator_v1",
        )

        self.assertEqual(document.format, "kick_evaluator_v1")
        self.assertEqual(document.sha256, hashlib.sha256(original).hexdigest())
        self.assertEqual(legacy_path.read_bytes(), original)
        self.assertEqual(
            self.manager.list_annotation_documents(sample.id),
            (document,),
        )

    def test_reports_audio_and_annotation_files_that_were_removed(self):
        audio_path = self.write_wav(self.root / "missing.wav")
        sample = self.manager.add_sample(audio_path).sample
        annotation_path = self.root / "annotations.json"
        annotation_path.write_text("{}", encoding="utf-8")
        self.manager.add_annotation_document(
            sample.id,
            annotation_path,
            format="legacy_json",
        )

        audio_path.unlink()
        annotation_path.unlink()
        missing = self.manager.find_missing_files()
        report = self.manager.check_integrity()

        self.assertEqual(len(missing), 2)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.missing_files), 2)
        self.assertEqual(self.manager.list_samples(include_missing=False), ())
        self.assertEqual({Path(item.path).name for item in missing}, {
            "missing.wav",
            "annotations.json",
        })

    def test_missing_duplicate_location_is_reported_while_other_copy_remains_usable(self):
        first_path = self.write_wav(self.root / "retained-copy.wav")
        missing_path = self.root / "removed-copy.wav"
        missing_path.write_bytes(first_path.read_bytes())
        sample = self.manager.add_sample(first_path).sample
        duplicate = self.manager.add_sample(missing_path).sample
        missing_path.unlink()

        report = self.manager.check_integrity()
        missing = self.manager.find_missing_files()
        visible_samples = self.manager.list_samples(include_missing=False)

        self.assertEqual(sample.id, duplicate.id)
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0].path, str(missing_path.resolve()))
        self.assertEqual([item.id for item in visible_samples], [sample.id])
        self.assertFalse(report.ok)
        self.assertEqual(
            sum(item.hash_matches is True for item in report.files),
            1,
        )

    def test_re_registering_a_changed_path_updates_its_content_record(self):
        changed_path = self.write_wav(
            self.root / "rewritten.wav",
            sample_value=0,
        )
        original = self.manager.add_sample(changed_path).sample
        replacement = self.write_wav(
            self.root / "new-content.wav",
            sample_value=100,
        )
        changed_path.write_bytes(replacement.read_bytes())

        updated = self.manager.add_sample(changed_path).sample

        self.assertNotEqual(updated.id, original.id)
        self.assertNotEqual(updated.sha256, original.sha256)
        self.assertEqual(updated.paths, (str(changed_path.resolve()),))
        self.assertEqual(self.manager.list_samples(include_missing=False), (updated,))
        self.assertFalse(self.manager.check_integrity().ok)

    def test_integrity_detects_modified_audio_and_database_integrity_is_ok(self):
        path = self.write_wav(self.root / "integrity.wav")
        registered = self.manager.add_sample(path).sample

        initial = self.manager.check_integrity()
        self.assertTrue(initial.ok)
        self.assertTrue(initial.database_ok)

        replacement = self.write_wav(
            self.root / "replacement.wav",
            sample_value=25,
        )
        path.write_bytes(replacement.read_bytes())
        report = self.manager.check_integrity()

        self.assertTrue(report.database_ok)
        self.assertFalse(report.ok)
        self.assertEqual(report.invalid_files[0].sample_id, registered.id)
        self.assertFalse(report.invalid_files[0].hash_matches)

    def test_modified_duplicate_path_does_not_rewrite_stored_metadata(self):
        original_path = self.write_wav(self.root / "unchanged.wav")
        modified_path = self.root / "modified.wav"
        modified_path.write_bytes(original_path.read_bytes())
        sample = self.manager.add_sample(original_path).sample
        self.manager.add_sample(modified_path)
        changed_content = self.write_wav(
            self.root / "different.wav",
            sample_rate=24000,
            channels=1,
            sample_width=1,
            frame_count=2400,
            sample_value=0,
        )
        modified_path.write_bytes(changed_content.read_bytes())

        report = self.manager.check_integrity()
        stored = self.manager.get_sample(sample.id)

        self.assertEqual(stored.sample_rate, 48000)
        self.assertEqual(stored.channels, 2)
        self.assertEqual(stored.bit_depth, 16)
        changed_status = next(
            item for item in report.files if item.path == str(modified_path.resolve())
        )
        unchanged_status = next(
            item for item in report.files if item.path == str(original_path.resolve())
        )
        self.assertFalse(changed_status.metadata_matches)
        self.assertTrue(unchanged_status.metadata_matches)
        self.assertFalse(report.ok)

    def test_missing_legacy_document_is_reported_while_audio_remains_present(self):
        audio_path = self.write_wav(self.root / "audio-present.wav")
        sample = self.manager.add_sample(audio_path).sample
        annotation_path = self.root / "legacy.json"
        annotation_path.write_text('{"session":"legacy"}', encoding="utf-8")
        self.manager.add_annotation_document(
            sample.id,
            annotation_path,
            format="legacy_json",
        )
        annotation_path.unlink()

        report = self.manager.check_integrity()
        missing = self.manager.find_missing_files()

        self.assertTrue(audio_path.is_file())
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0].path, str(annotation_path.resolve()))
        self.assertFalse(report.ok)
        self.assertEqual(len(report.missing_files), 1)

    def test_verify_hashes_false_skips_audio_and_legacy_document_hashing(self):
        audio_path = self.write_wav(self.root / "no-hash.wav")
        sample = self.manager.add_sample(audio_path).sample
        document_path = self.root / "no-hash-annotations.json"
        document_path.write_text("{}", encoding="utf-8")
        self.manager.add_annotation_document(
            sample.id,
            document_path,
            format="legacy_json",
        )

        with patch.object(
            self.manager,
            "_sha256_file",
            side_effect=AssertionError("Hashing should be skipped."),
        ):
            report = self.manager.check_integrity(verify_hashes=False)

        self.assertTrue(report.database_ok)
        self.assertTrue(all(item.exists for item in report.files))
        self.assertTrue(all(item.metadata_matches is True for item in report.files))
        self.assertTrue(all(item.hash_matches is None for item in report.files))
        self.assertFalse(report.ok)

    def test_inventory_export_contains_catalog_annotations_and_missing_state(self):
        audio_path = self.write_wav(self.root / "inventory.wav")
        sample = self.manager.add_sample(
            audio_path,
            categories="disco",
        ).sample
        self.manager.add_annotation(
            sample.id,
            start=0.0,
            end=0.05,
            component="bass",
            label="bass-activity",
            annotator="reviewer",
        )
        output_path = self.root / "inventory.json"

        inventory = self.manager.export_inventory(output_path)
        exported = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(inventory["schema_version"], 1)
        self.assertEqual(exported["samples"][0]["categories"], ["disco"])
        self.assertEqual(
            exported["samples"][0]["annotations"][0]["component"],
            "bass",
        )
        self.assertEqual(exported["samples"][0]["missing_paths"], [])

    def test_accepts_pcm_bit_depths_without_mutating_sources(self):
        for sample_width in (1, 2, 3, 4):
            with self.subTest(sample_width=sample_width):
                path = self.write_wav(
                    self.root / f"pcm-{sample_width * 8}.wav",
                    sample_width=sample_width,
                    sample_value=0,
                )
                original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                result = self.manager.add_sample(path)
                self.assertEqual(result.sample.bit_depth, sample_width * 8)
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    original_hash,
                )

    def test_rejects_non_wav_or_missing_audio(self):
        non_wav = self.root / "not-audio.mp3"
        non_wav.write_bytes(b"not audio")
        missing = self.root / "missing.wav"
        for path in (non_wav, missing):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    self.manager.add_sample(path)

    def test_rejects_invalid_partition_and_validation_state(self):
        with self.assertRaises(ValueError):
            self.manager.add_sample(
                self.write_wav(self.root / "bad-partition.wav"),
                partition="holdout",
            )
        sample = self.manager.add_sample(
            self.write_wav(self.root / "bad-state.wav")
        ).sample
        with self.assertRaises(ValueError):
            self.manager.set_partition(sample.id, "holdout")
        with self.assertRaises(ValueError):
            self.manager.set_validation_status(sample.id, "maybe")

    def test_catalog_persists_samples_paths_partitions_and_annotations_after_reopen(self):
        database_path = self.root / "persistent.sqlite3"
        audio_path = self.write_wav(self.root / "persistent.wav")
        first_manager = DatasetManager(database_path)
        registration = first_manager.add_sample(
            audio_path,
            categories=("acoustic", "vocals"),
            partition="validation",
        )
        duplicate_path = self.root / "persistent-copy.wav"
        duplicate_path.write_bytes(audio_path.read_bytes())
        first_manager.add_sample(duplicate_path)
        annotation = first_manager.add_annotation(
            registration.sample.id,
            start=0.01,
            end=0.08,
            component="voice",
            label="singing",
            annotator="reviewer",
            annotation_status="validated",
        )
        first_manager.close()

        second_manager = DatasetManager(database_path)
        self.addCleanup(second_manager.close)
        persisted = second_manager.get_sample(registration.sample.id)
        annotations = second_manager.list_annotations(registration.sample.id)

        self.assertEqual(persisted.sha256, registration.sample.sha256)
        self.assertEqual(
            persisted.paths,
            tuple(sorted((str(audio_path.resolve()), str(duplicate_path.resolve())))),
        )
        self.assertEqual(persisted.partition, "validation")
        self.assertEqual(persisted.categories, ("acoustic", "vocals"))
        self.assertEqual(annotations, (annotation,))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first_manager.get_sample(registration.sample.id)

    def test_initializing_missing_database_path_creates_schema(self):
        database_path = self.root / "new-catalog" / "dataset.sqlite3"
        self.assertFalse(database_path.exists())
        self.assertFalse(database_path.parent.exists())

        manager = DatasetManager(database_path)
        try:
            self.assertTrue(database_path.is_file())
            self.assertTrue(database_path.parent.is_dir())
            self.assertEqual(manager.list_samples(), ())
        finally:
            manager.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
