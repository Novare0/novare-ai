"""Recording-group persistence, partition safety, and validation tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
import io
from pathlib import Path
import sqlite3
import struct
import tempfile
from threading import Barrier
import unittest
import wave
from unittest.mock import patch

from dataset.collection import DatasetCollection
from dataset.manager import DatasetManager
from dataset.validator import DatasetValidator, main


class TestRecordingLineage(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.database_path = self.root / "catalog.sqlite3"
        self.manager = DatasetManager(self.database_path)
        self.addCleanup(self.manager.close)
        self.collection = DatasetCollection(self.manager)
        self.validator = DatasetValidator(self.manager)
        self.next_value = 1

    def write_wav(self, name: str, *, value: int | None = None) -> Path:
        if value is None:
            value = self.next_value
            self.next_value += 1
        path = self.root / name
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(48000)
            audio.writeframes(struct.pack("<h", value) * 4800)
        return path

    def add_sample(self, name: str, *, partition: str | None = None):
        return self.manager.add_sample(
            self.write_wav(name),
            partition=partition,
        ).sample

    def issue_by_code(self, report, code: str):
        return next(issue for issue in report.checks if issue.code == code)

    def test_creates_and_queries_empty_recording_groups(self):
        group = self.manager.create_recording_group()

        self.assertEqual(self.manager.get_recording_group(group.id), group)
        self.assertEqual(self.manager.list_recording_groups(), (group,))
        self.assertEqual(self.manager.list_recording_group_members(), ())
        self.assertIsNone(group.partition)

    def test_membership_is_unique_and_roles_are_preserved(self):
        sample = self.add_sample("member.wav")
        first_group = self.manager.create_recording_group()
        second_group = self.manager.create_recording_group()

        member = self.manager.associate_sample_with_recording_group(
            sample.id,
            first_group.id,
            role="original",
        )

        self.assertEqual(member.role, "original")
        self.assertEqual(
            self.manager.associate_sample_with_recording_group(
                sample.id,
                first_group.id,
                role="original",
            ),
            member,
        )
        self.assertEqual(
            self.manager.get_recording_group_member(sample.id),
            member,
        )
        with self.assertRaisesRegex(ValueError, "only one recording group"):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                second_group.id,
                role="derived",
            )
        with self.assertRaises(sqlite3.IntegrityError):
            with self.manager._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO recording_group_members(
                        sample_id, recording_group_id, role
                    ) VALUES (?, ?, ?)
                    """,
                    (sample.id, second_group.id, "derived"),
                )
        self.assertEqual(
            self.manager.list_recording_group_members(first_group.id),
            (member,),
        )

    def test_add_sample_association_is_atomic_and_rejects_bad_roles(self):
        group = self.manager.create_recording_group(partition="development")

        result = self.manager.add_sample(
            self.write_wav("derived.wav"),
            recording_group_id=group.id,
            lineage_role="derived",
        )

        self.assertEqual(result.sample.partition, "development")
        self.assertEqual(
            self.manager.get_recording_group_member(result.sample.id).role,
            "derived",
        )
        with self.assertRaisesRegex(ValueError, "role must"):
            self.manager.add_sample(
                self.write_wav("invalid-role.wav"),
                recording_group_id=group.id,
                lineage_role="source",
            )
        self.assertEqual(len(self.manager.list_samples()), 1)

    def test_duplicate_content_cannot_be_associated_with_another_group(self):
        first_path = self.write_wav("grouped-original.wav")
        duplicate_path = self.root / "grouped-copy.wav"
        duplicate_path.write_bytes(first_path.read_bytes())
        first_group = self.manager.create_recording_group(
            partition="development"
        )
        second_group = self.manager.create_recording_group(
            partition="development"
        )
        first = self.manager.add_sample(
            first_path,
            recording_group_id=first_group.id,
            lineage_role="original",
        )

        with self.assertRaisesRegex(ValueError, "only one recording group"):
            self.manager.add_sample(
                duplicate_path,
                recording_group_id=second_group.id,
                lineage_role="derived",
            )

        stored = self.manager.get_sample(first.sample.id)
        self.assertEqual(len(stored.paths), 1)
        self.assertEqual(len(self.manager.list_samples()), 1)

    def test_association_rejects_partition_conflicts_without_partial_writes(self):
        sample = self.add_sample("validation.wav", partition="validation")
        group = self.manager.create_recording_group(partition="development")

        with self.assertRaisesRegex(ValueError, "partition conflicts"):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                group.id,
                role="derived",
            )

        self.assertIsNone(self.manager.get_recording_group_member(sample.id))
        self.assertEqual(self.manager.get_recording_group(group.id), group)
        self.assertEqual(self.manager.get_sample(sample.id).partition, "validation")

    def test_association_does_not_assign_group_partition_implicitly(self):
        sample = self.add_sample("explicit-partition.wav", partition="development")
        group = self.manager.create_recording_group()

        with self.assertRaisesRegex(ValueError, "Assign a partition"):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                group.id,
                role="original",
            )

        self.assertIsNone(self.manager.get_recording_group(group.id).partition)
        self.assertIsNone(self.manager.get_recording_group_member(sample.id))
        self.manager.set_recording_group_partition(group.id, "development")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )

    def test_group_partition_is_shared_and_sample_reassignment_is_rejected(self):
        group = self.manager.create_recording_group()
        original = self.add_sample("original.wav")
        derived = self.add_sample("derived-two.wav")
        self.manager.associate_sample_with_recording_group(
            original.id,
            group.id,
            role="original",
        )
        self.manager.associate_sample_with_recording_group(
            derived.id,
            group.id,
            role="derived",
        )

        assigned = self.manager.set_recording_group_partition(
            group.id,
            "development",
        )
        self.assertEqual(assigned.partition, "development")
        self.assertEqual(self.manager.get_sample(original.id).partition, "development")
        self.assertEqual(self.manager.get_sample(derived.id).partition, "development")
        with self.assertRaisesRegex(ValueError, "controlled by its recording group"):
            self.manager.set_partition(original.id, "test")
        with self.manager._connection() as connection:
            with self.assertRaisesRegex(
                sqlite3.IntegrityError,
                "controlled by its recording group",
            ):
                connection.execute(
                    "UPDATE samples SET partition = 'test' WHERE id = ?",
                    (original.id,),
                )
        self.assertEqual(
            self.manager.set_recording_group_partition(group.id, "test").partition,
            "test",
        )
        self.assertEqual(self.manager.get_sample(original.id).partition, "test")
        self.assertEqual(self.manager.get_sample(derived.id).partition, "test")

    def test_group_partition_reassignment_rolls_back_on_member_failure(self):
        group = self.manager.create_recording_group(partition="development")
        sample = self.add_sample("rollback.wav")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )
        with self.manager._connection() as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_test_partition
                BEFORE UPDATE OF partition ON samples
                WHEN NEW.partition = 'test'
                BEGIN
                    SELECT RAISE(ABORT, 'forced member update failure');
                END
                """
            )

        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "forced member update failure",
        ):
            self.manager.set_recording_group_partition(group.id, "test")

        self.assertEqual(
            self.manager.get_recording_group(group.id).partition,
            "development",
        )
        self.assertEqual(self.manager.get_sample(sample.id).partition, "development")

    def test_group_partition_cannot_reassign_validated_members(self):
        sample = self.manager.add_sample(
            self.write_wav("validated-member.wav"),
            partition="development",
            collection_provenance="synthetic",
        ).sample
        group = self.manager.create_recording_group(partition="development")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )
        with self.manager._connection() as connection:
            connection.execute(
                """
                UPDATE collection_records
                SET state = 'validated', validated_for = 'voice'
                WHERE sample_id = ?
                """,
                (sample.id,),
            )

        with self.assertRaisesRegex(ValueError, "validated or ready"):
            self.manager.set_recording_group_partition(group.id, "test")

        self.assertEqual(
            self.manager.get_recording_group(group.id).partition,
            "development",
        )
        self.assertEqual(self.manager.get_sample(sample.id).partition, "development")

    def test_direct_sql_cannot_reassign_group_with_validated_member(self):
        sample = self.manager.add_sample(
            self.write_wav("direct-validated.wav"),
            partition="development",
            collection_provenance="synthetic",
        ).sample
        group = self.manager.create_recording_group(partition="development")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )
        with self.manager._connection() as connection:
            connection.execute(
                """
                UPDATE collection_records
                SET state = 'validated', validated_for = 'voice'
                WHERE sample_id = ?
                """,
                (sample.id,),
            )

        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "validated or ready members",
        ):
            with closing(sqlite3.connect(self.database_path)) as connection:
                connection.execute("PRAGMA recursive_triggers=ON")
                with connection:
                    connection.execute(
                        "UPDATE recording_groups SET partition='test' WHERE id=?",
                        (group.id,),
                    )

        self.assertEqual(
            self.manager.get_recording_group(group.id).partition,
            "development",
        )
        self.assertEqual(
            self.manager.get_sample(sample.id).partition,
            "development",
        )

    def test_direct_sql_cannot_reassign_group_with_ready_member(self):
        sample = self.manager.add_sample(
            self.write_wav("direct-ready.wav"),
            partition="development",
            collection_provenance="synthetic",
        ).sample
        group = self.manager.create_recording_group(partition="development")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )
        with self.manager._connection() as connection:
            connection.execute(
                """
                UPDATE collection_records
                SET state = 'ready', validated_for = 'voice'
                WHERE sample_id = ?
                """,
                (sample.id,),
            )

        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "validated or ready members",
        ):
            with closing(sqlite3.connect(self.database_path)) as connection:
                connection.execute("PRAGMA recursive_triggers=ON")
                with connection:
                    connection.execute(
                        "UPDATE recording_groups SET partition='test' WHERE id=?",
                        (group.id,),
                    )

        self.assertEqual(
            self.manager.get_recording_group(group.id).partition,
            "development",
        )
        self.assertEqual(
            self.manager.get_sample(sample.id).partition,
            "development",
        )

    def test_direct_sql_can_reassign_group_without_protected_members(self):
        sample = self.add_sample("direct-unprotected.wav")
        group = self.manager.create_recording_group()
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )

        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute("PRAGMA recursive_triggers=ON")
            with connection:
                connection.execute(
                    "UPDATE recording_groups SET partition='test' WHERE id=?",
                    (group.id,),
                )

        self.assertEqual(
            self.manager.get_recording_group(group.id).partition,
            "test",
        )
        self.assertEqual(self.manager.get_sample(sample.id).partition, "test")

    def test_concurrent_associations_cannot_split_a_recording_group(self):
        group = self.manager.create_recording_group(partition="development")
        samples = (
            self.add_sample("race-development.wav", partition="development"),
            self.add_sample("race-test.wav", partition="test"),
        )
        barrier = Barrier(2)

        def associate(sample_id: int) -> str:
            barrier.wait(timeout=5)
            try:
                self.manager.associate_sample_with_recording_group(
                    sample_id,
                    group.id,
                    role="derived",
                )
            except ValueError:
                return "conflict"
            return "associated"

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = tuple(
                executor.map(associate, (sample.id for sample in samples))
            )

        self.assertCountEqual(results, ("associated", "conflict"))
        stored_group = self.manager.get_recording_group(group.id)
        members = self.manager.list_recording_group_members(group.id)
        self.assertEqual(len(members), 1)
        self.assertEqual(
            self.manager.get_sample(members[0].sample_id).partition,
            stored_group.partition,
        )

    def test_collection_import_association_and_group_partition_api(self):
        group = self.collection.create_recording_group(partition="development")
        item = self.collection.import_audio(
            self.write_wav("collection-derived.wav"),
            provenance="synthetic",
            recording_group_id=group.id,
            lineage_role="derived",
        )

        self.assertEqual(item.recording_group_id, group.id)
        self.assertEqual(item.recording_group_role, "derived")
        with self.assertRaisesRegex(ValueError, "controlled by its recording group"):
            self.collection.assign_partition(item.sample.id, "validation")
        self.collection.assign_recording_group_partition(group.id, "validation")
        self.assertEqual(
            self.collection.get(item.sample.id).sample.partition,
            "validation",
        )

    def test_validator_reports_sample_and_group_statistics(self):
        group = self.manager.create_recording_group(partition="development")
        original = self.add_sample("stats-original.wav")
        derived = self.add_sample("stats-derived.wav")
        self.manager.associate_sample_with_recording_group(
            original.id,
            group.id,
            role="original",
        )
        self.manager.associate_sample_with_recording_group(
            derived.id,
            group.id,
            role="derived",
        )

        report = self.validator.validate(strict_source_isolation=True)

        self.assertEqual(report.partition_distribution["development"], 2)
        self.assertEqual(report.recording_group_count, 1)
        self.assertEqual(
            report.recording_group_partition_distribution["development"],
            1,
        )
        self.assertEqual(report.ungrouped_sample_count, 0)
        self.assertNotIn("recording_lineage_unknown", {
            issue.code for issue in report.checks
        })

    def test_validator_checks_group_partition_in_normal_and_strict_modes(self):
        group = self.manager.create_recording_group()
        sample = self.add_sample("group-unassigned.wav")
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )

        normal_report = self.validator.validate(require_partition=False)
        strict_report = self.validator.validate(
            require_partition=False,
            strict_source_isolation=True,
        )

        self.assertEqual(
            self.issue_by_code(
                normal_report,
                "recording_group_partition_unassigned",
            ).status,
            "WARNING",
        )
        self.assertEqual(strict_report.result, "NOT_READY")
        self.assertEqual(
            self.issue_by_code(
                strict_report,
                "recording_group_partition_unassigned",
            ).status,
            "FAIL",
        )

    def test_legacy_samples_warn_normally_and_fail_strict_isolation(self):
        self.add_sample("legacy.wav", partition="development")

        normal_report = self.validator.validate()
        strict_report = self.validator.validate(strict_source_isolation=True)

        self.assertEqual(
            self.issue_by_code(normal_report, "recording_lineage_unknown").status,
            "WARNING",
        )
        self.assertEqual(normal_report.ungrouped_sample_count, 1)
        self.assertEqual(strict_report.result, "NOT_READY")
        self.assertEqual(
            self.issue_by_code(strict_report, "recording_lineage_unknown").status,
            "FAIL",
        )

    def test_validator_cli_exposes_strict_source_isolation(self):
        self.add_sample("cli-legacy.wav")

        with redirect_stdout(io.StringIO()):
            result = main(
                [
                    "--database",
                    str(self.database_path),
                    "--allow-unpartitioned",
                    "--strict-source-isolation",
                ]
            )

        self.assertEqual(result, 1)

    def test_validator_detects_partition_contamination(self):
        group = self.manager.create_recording_group(partition="development")
        samples = (
            self.add_sample("contam-a.wav"),
            self.add_sample("contam-b.wav"),
        )
        for sample, role in zip(samples, ("original", "derived")):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                group.id,
                role=role,
            )
        with self.manager._connection() as connection:
            connection.execute("DROP TRIGGER grouped_sample_partition_guard")
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute(
                    "UPDATE samples SET partition = 'test' WHERE id = ?",
                    (samples[1].id,),
                )

        report = self.validator.validate()
        issue_codes = {issue.code for issue in report.checks}

        self.assertIn("recording_group_partition_inconsistent", issue_codes)
        self.assertIn("recording_group_partition_contamination", issue_codes)
        contamination = self.issue_by_code(
            report,
            "recording_group_partition_contamination",
        )
        self.assertEqual(
            contamination.details["groups"][0]["partitions"],
            ["development", "test"],
        )
        self.assertEqual(report.result, "NOT_READY")

    def test_null_partition_is_inconsistent_but_not_confirmed_contamination(self):
        group = self.manager.create_recording_group(partition="development")
        samples = (
            self.add_sample("null-partition-a.wav"),
            self.add_sample("null-partition-b.wav"),
        )
        for sample, role in zip(samples, ("original", "derived")):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                group.id,
                role=role,
            )
        with self.manager._connection() as connection:
            connection.execute("DROP TRIGGER grouped_sample_partition_guard")
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute(
                    "UPDATE samples SET partition=NULL WHERE id=?",
                    (samples[1].id,),
                )

        report = self.validator.validate(require_partition=False)
        issue_codes = {issue.code for issue in report.checks}

        self.assertIn("recording_group_partition_inconsistent", issue_codes)
        self.assertNotIn("recording_group_partition_contamination", issue_codes)

    def test_all_unpartitioned_group_members_are_inconsistent(self):
        group = self.manager.create_recording_group()
        samples = (
            self.add_sample("unassigned-member-a.wav"),
            self.add_sample("unassigned-member-b.wav"),
        )
        for sample, role in zip(samples, ("original", "derived")):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                group.id,
                role=role,
            )

        report = self.validator.validate(require_partition=False)
        issue_codes = {issue.code for issue in report.checks}

        self.assertIn("recording_group_partition_unassigned", issue_codes)
        self.assertIn("recording_group_partition_inconsistent", issue_codes)
        self.assertNotIn("recording_group_partition_contamination", issue_codes)

    def test_direct_deletes_preserve_lineage_without_foreign_keys(self):
        sample = self.add_sample("direct-delete.wav")
        group = self.manager.create_recording_group()
        self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="original",
        )

        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute("PRAGMA recursive_triggers=ON")
            self.assertEqual(
                connection.execute("PRAGMA foreign_keys").fetchone()[0],
                0,
            )
            with self.assertRaisesRegex(
                sqlite3.IntegrityError,
                "with members cannot be deleted",
            ):
                with connection:
                    connection.execute(
                        "DELETE FROM recording_groups WHERE id=?",
                        (group.id,),
                    )
            connection.rollback()
            with connection:
                connection.execute(
                    "DELETE FROM samples WHERE id=?",
                    (sample.id,),
                )
            member_count = connection.execute(
                "SELECT count(*) FROM recording_group_members"
            ).fetchone()[0]
            group_count = connection.execute(
                "SELECT count(*) FROM recording_groups WHERE id=?",
                (group.id,),
            ).fetchone()[0]

        self.assertEqual(member_count, 0)
        self.assertEqual(group_count, 1)

    def test_validator_logical_result_is_stable_when_sample_order_is_reversed(self):
        group = self.manager.create_recording_group(partition="development")
        samples = (
            self.add_sample("ordered-a.wav"),
            self.add_sample("ordered-b.wav"),
        )
        for sample, role in zip(samples, ("original", "derived")):
            self.manager.associate_sample_with_recording_group(
                sample.id,
                group.id,
                role=role,
            )

        forward = self.validator.validate()
        with patch.object(
            self.validator,
            "_list_samples",
            return_value=tuple(reversed(self.manager.list_samples())),
        ):
            reversed_report = self.validator.validate()

        self.assertEqual(reversed_report.result, forward.result)
        self.assertEqual(
            reversed_report.partition_distribution,
            forward.partition_distribution,
        )
        self.assertEqual(
            reversed_report.recording_group_partition_distribution,
            forward.recording_group_partition_distribution,
        )
        self.assertEqual(
            reversed_report.ungrouped_sample_count,
            forward.ungrouped_sample_count,
        )
        self.assertEqual(
            sorted(
                (issue.code, issue.status, issue.sample_id)
                for issue in reversed_report.checks
            ),
            sorted(
                (issue.code, issue.status, issue.sample_id)
                for issue in forward.checks
            ),
        )

    def test_validator_reports_invalid_memberships(self):
        sample = self.add_sample("orphaned-membership.wav")
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute("PRAGMA foreign_keys = OFF")
                connection.execute(
                    """
                    INSERT INTO recording_group_members(
                        sample_id, recording_group_id, role
                    ) VALUES (?, ?, ?)
                    """,
                    (sample.id, 999, "derived"),
                )

        report = self.validator.validate()

        self.assertIn(
            "recording_group_membership_invalid",
            {issue.code for issue in report.checks},
        )

    def test_v2_migration_preserves_partitions_and_leaves_samples_unknown(self):
        sample = self.add_sample("v2-sample.wav", partition="validation")
        self.manager.close()
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute(
                    "DROP TRIGGER recording_group_partition_sync"
                )
                connection.execute(
                    "DROP TRIGGER recording_group_member_partition_guard"
                )
                connection.execute(
                    "DROP TRIGGER recording_group_member_update_guard"
                )
                connection.execute(
                    "DROP TRIGGER grouped_sample_partition_guard"
                )
                connection.execute(
                    "DROP TRIGGER recording_group_partition_state_guard"
                )
                connection.execute("DROP TRIGGER recording_group_delete_guard")
                connection.execute(
                    "DROP TRIGGER recording_group_member_sample_cascade"
                )
                connection.execute("DROP TABLE recording_group_members")
                connection.execute("DROP TABLE recording_groups")
                connection.execute(
                    "UPDATE dataset_schema SET version = 2"
                )

        migrated = DatasetManager(self.database_path)
        self.addCleanup(migrated.close)

        with closing(sqlite3.connect(self.database_path)) as connection:
            version = connection.execute(
                "SELECT version FROM dataset_schema"
            ).fetchone()[0]
        self.assertEqual(version, 4)
        self.assertEqual(
            migrated.get_sample(sample.id).partition,
            "validation",
        )
        self.assertEqual(migrated.list_recording_groups(), ())
        self.assertIsNone(migrated.get_recording_group_member(sample.id))
        with closing(sqlite3.connect(self.database_path)) as connection:
            trigger_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            }
        self.assertTrue(
            {
                "recording_group_partition_state_guard",
                "recording_group_delete_guard",
                "recording_group_member_sample_cascade",
            }.issubset(trigger_names)
        )

    def test_v3_migration_installs_integrity_triggers_without_changing_lineage(self):
        sample = self.add_sample("v3-sample.wav", partition="test")
        group = self.manager.create_recording_group(partition="test")
        member = self.manager.associate_sample_with_recording_group(
            sample.id,
            group.id,
            role="derived",
        )
        self.manager.close()
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                for trigger in (
                    "recording_group_partition_state_guard",
                    "recording_group_delete_guard",
                    "recording_group_member_sample_cascade",
                ):
                    connection.execute(f"DROP TRIGGER {trigger}")
                connection.execute("UPDATE dataset_schema SET version = 3")

        migrated = DatasetManager(self.database_path)
        self.addCleanup(migrated.close)

        self.assertEqual(
            migrated.get_recording_group_member(sample.id),
            member,
        )
        self.assertEqual(
            migrated.get_recording_group(group.id).partition,
            "test",
        )
        with closing(sqlite3.connect(self.database_path)) as connection:
            version = connection.execute(
                "SELECT version FROM dataset_schema"
            ).fetchone()[0]
            trigger_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            }
        self.assertEqual(version, 4)
        self.assertTrue(
            {
                "recording_group_partition_state_guard",
                "recording_group_delete_guard",
                "recording_group_member_sample_cascade",
            }.issubset(trigger_names)
        )


if __name__ == "__main__":
    unittest.main()
