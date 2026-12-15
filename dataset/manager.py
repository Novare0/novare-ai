"""SQLite-backed local audio sample catalog and shared interval annotations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sqlite3
import wave
from typing import Any, Iterable, Iterator, Mapping

from config import CACHE_PATHS
from dataset.collection_rules import (
    normalize_categories as normalize_collection_categories,
    validate_collection_state,
    validate_origin,
    validate_provenance,
    validate_transition,
)


DATASET_DATABASE = CACHE_PATHS["database"] / "dataset_manager.sqlite3"
DATASET_COMPONENTS = frozenset({"voice", "melody", "kick", "drums", "bass"})
DATASET_PARTITIONS = frozenset({"development", "validation", "test"})
SAMPLE_VALIDATION_STATUSES = frozenset({"unvalidated", "valid", "invalid"})
ANNOTATION_STATUSES = frozenset({"draft", "reviewed", "validated", "rejected"})
_HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Sample:
    id: int
    sha256: str
    duration_seconds: float
    sample_rate: int
    channels: int
    bit_depth: int
    encoding: str
    partition: str | None
    validation_status: str
    categories: tuple[str, ...]
    paths: tuple[str, ...]


@dataclass(frozen=True)
class RegistrationResult:
    sample: Sample
    duplicate_content: bool
    new_file_location: bool


@dataclass(frozen=True)
class Annotation:
    id: int
    sample_id: int
    start: float
    end: float
    component: str
    label: str
    annotator: str
    annotation_status: str
    origin: str = "unclassified"


@dataclass(frozen=True)
class AnnotationDocument:
    id: int
    sample_id: int
    path: str
    sha256: str
    format: str
    origin: str = "unclassified"


@dataclass(frozen=True)
class CollectionMetadata:
    sample_id: int
    provenance: str
    state: str
    validated_for: str | None
    updated_at: str


@dataclass(frozen=True)
class FileIntegrity:
    sample_id: int
    path: str
    exists: bool
    hash_matches: bool | None
    metadata_matches: bool | None
    error: str | None


@dataclass(frozen=True)
class IntegrityReport:
    database_ok: bool
    files: tuple[FileIntegrity, ...]

    @property
    def ok(self) -> bool:
        return self.database_ok and all(
            item.exists
            and item.hash_matches is True
            and item.metadata_matches is True
            and item.error is None
            for item in self.files
        )

    @property
    def missing_files(self) -> tuple[FileIntegrity, ...]:
        return tuple(item for item in self.files if not item.exists)

    @property
    def invalid_files(self) -> tuple[FileIntegrity, ...]:
        return tuple(
            item
            for item in self.files
            if item.exists
            and (
                item.hash_matches is not True
                or item.metadata_matches is not True
                or item.error is not None
            )
        )


class DatasetManager:
    """Manage metadata and annotations without modifying source audio.

    Audio is deduplicated by content hash. Each unique audio content has at
    most one partition, while multiple filesystem paths may point to it.
    """

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.database_path = Path(
            DATASET_DATABASE if database_path is None else database_path
        ).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("DatasetManager is closed.")
        connection = sqlite3.connect(
            self.database_path,
            timeout=10.0,
            isolation_level="IMMEDIATE",
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def close(self) -> None:
        """Close the manager; all operation-scoped SQLite connections are closed."""
        self._closed = True

    def __enter__(self) -> DatasetManager:
        if self._closed:
            raise RuntimeError("DatasetManager is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False

    def _initialize_schema(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id INTEGER PRIMARY KEY,
                    sha256 TEXT NOT NULL UNIQUE
                        CHECK(length(sha256) = 64),
                    duration_seconds REAL NOT NULL
                        CHECK(duration_seconds > 0),
                    sample_rate INTEGER NOT NULL
                        CHECK(sample_rate > 0),
                    channels INTEGER NOT NULL
                        CHECK(channels > 0),
                    bit_depth INTEGER NOT NULL
                        CHECK(bit_depth IN (8, 16, 24, 32)),
                    encoding TEXT NOT NULL CHECK(encoding = 'pcm'),
                    partition TEXT
                        CHECK(partition IS NULL OR partition IN
                            ('development', 'validation', 'test')),
                    validation_status TEXT NOT NULL DEFAULT 'unvalidated'
                        CHECK(validation_status IN
                            ('unvalidated', 'valid', 'invalid')),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sample_files (
                    path TEXT PRIMARY KEY,
                    sample_id INTEGER NOT NULL
                        REFERENCES samples(id) ON DELETE CASCADE,
                    registered_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sample_files_sample
                    ON sample_files(sample_id);

                CREATE TABLE IF NOT EXISTS sample_categories (
                    sample_id INTEGER NOT NULL
                        REFERENCES samples(id) ON DELETE CASCADE,
                    category TEXT NOT NULL CHECK(length(trim(category)) > 0),
                    PRIMARY KEY(sample_id, category)
                );

                CREATE INDEX IF NOT EXISTS idx_categories_category
                    ON sample_categories(category);

                CREATE TABLE IF NOT EXISTS annotations (
                    id INTEGER PRIMARY KEY,
                    sample_id INTEGER NOT NULL
                        REFERENCES samples(id) ON DELETE CASCADE,
                    start_seconds REAL NOT NULL CHECK(start_seconds >= 0),
                    end_seconds REAL NOT NULL CHECK(end_seconds > start_seconds),
                    component TEXT NOT NULL CHECK(component IN
                        ('voice', 'melody', 'kick', 'drums', 'bass')),
                    label TEXT NOT NULL CHECK(length(trim(label)) > 0),
                    annotator TEXT NOT NULL CHECK(length(trim(annotator)) > 0),
                    annotation_status TEXT NOT NULL CHECK(annotation_status IN
                        ('draft', 'reviewed', 'validated', 'rejected')),
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_annotations_sample_time
                    ON annotations(sample_id, start_seconds, end_seconds);
                CREATE INDEX IF NOT EXISTS idx_annotations_component_status
                    ON annotations(component, annotation_status);

                CREATE INDEX IF NOT EXISTS idx_annotation_identity
                    ON annotations(
                        sample_id, start_seconds, end_seconds, component,
                        label, annotator, id
                    );

                CREATE TABLE IF NOT EXISTS annotation_documents (
                    id INTEGER PRIMARY KEY,
                    sample_id INTEGER NOT NULL
                        REFERENCES samples(id) ON DELETE CASCADE,
                    path TEXT NOT NULL UNIQUE,
                    sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
                    format TEXT NOT NULL CHECK(length(trim(format)) > 0),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dataset_schema (
                    version INTEGER NOT NULL
                );
                """
            )
            existing_version = connection.execute(
                "SELECT version FROM dataset_schema LIMIT 1"
            ).fetchone()
            if existing_version is None:
                self._migrate_collection_schema(connection)
                connection.execute(
                    "INSERT INTO dataset_schema(version) VALUES (2)"
                )
            elif existing_version["version"] == 1:
                self._migrate_collection_schema(connection)
                connection.execute(
                    "UPDATE dataset_schema SET version = 2 WHERE version = 1"
                )
            elif existing_version["version"] != 2:
                raise RuntimeError(
                    "Unsupported dataset database schema version "
                    f"{existing_version['version']}."
                )

    @staticmethod
    def _migrate_collection_schema(connection: sqlite3.Connection) -> None:
        for table_name in ("annotations", "annotation_documents"):
            columns = {
                row["name"]
                for row in connection.execute(
                    f"PRAGMA table_info({table_name})"
                )
            }
            if "origin" not in columns:
                connection.execute(
                    f"""
                    ALTER TABLE {table_name}
                    ADD COLUMN origin TEXT NOT NULL DEFAULT 'unclassified'
                    CHECK(origin IN (
                        'human_reference', 'detector_output', 'unclassified'
                    ))
                    """
                )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS collection_records (
                sample_id INTEGER PRIMARY KEY
                    REFERENCES samples(id) ON DELETE CASCADE,
                provenance TEXT NOT NULL CHECK(provenance IN (
                    'original_recording', 'licensed_source',
                    'public_domain', 'synthetic', 'unknown'
                )),
                state TEXT NOT NULL CHECK(state IN (
                    'registered', 'categorized', 'annotated', 'validated',
                    'ready', 'rejected'
                )),
                validated_for TEXT CHECK(
                    validated_for IS NULL OR validated_for IN ('voice', 'kick')
                ),
                updated_at TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _validate_nonempty_string(value: object, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _normalize_categories(categories: str | Iterable[str]) -> tuple[str, ...]:
        values = (categories,) if isinstance(categories, str) else categories
        if isinstance(values, (bytes, Mapping)):
            raise ValueError("categories must be a string or iterable of strings.")
        try:
            normalized = {
                DatasetManager._validate_nonempty_string(item, "category")
                for item in values
            }
        except TypeError as exc:
            raise ValueError(
                "categories must be a string or iterable of strings."
            ) from exc
        return tuple(sorted(normalized))

    @staticmethod
    def _validate_partition(partition: str | None) -> str | None:
        if partition is None:
            return None
        value = DatasetManager._validate_nonempty_string(partition, "partition")
        if value not in DATASET_PARTITIONS:
            raise ValueError(
                "partition must be development, validation, test, or None."
            )
        return value

    @staticmethod
    def _validate_sample_status(status: str) -> str:
        value = DatasetManager._validate_nonempty_string(
            status,
            "validation_status",
        )
        if value not in SAMPLE_VALIDATION_STATUSES:
            raise ValueError(
                "validation_status must be unvalidated, valid, or invalid."
            )
        return value

    @staticmethod
    def _wav_metadata(path: Path) -> tuple[float, int, int, int, str]:
        if path.suffix.casefold() != ".wav":
            raise ValueError(f"Audio sample must have a .wav extension: {path}")
        try:
            with wave.open(str(path), "rb") as wav_file:
                channels = wav_file.getnchannels()
                sample_rate = wav_file.getframerate()
                sample_width = wav_file.getsampwidth()
                frame_count = wav_file.getnframes()
                compression = wav_file.getcomptype()
        except (OSError, EOFError, wave.Error) as exc:
            raise ValueError(f"Could not read WAV file {path}: {exc}") from exc

        if compression != "NONE":
            raise ValueError("Only uncompressed PCM WAV files are supported.")
        if sample_width not in (1, 2, 3, 4):
            raise ValueError(
                f"Unsupported PCM sample width: {sample_width} bytes."
            )
        if sample_rate <= 0 or channels <= 0 or frame_count <= 0:
            raise ValueError("WAV metadata must describe non-empty audio.")
        return (
            frame_count / sample_rate,
            sample_rate,
            channels,
            sample_width * 8,
            "pcm",
        )

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        try:
            with path.open("rb") as audio_file:
                for chunk in iter(
                    lambda: audio_file.read(_HASH_CHUNK_BYTES),
                    b"",
                ):
                    digest.update(chunk)
        except OSError as exc:
            raise ValueError(f"Could not hash file {path}: {exc}") from exc
        return digest.hexdigest()

    @staticmethod
    def _metadata_for_existing_path(path: Path) -> tuple[float, int, int, int, str]:
        if not path.is_file():
            raise ValueError(f"WAV file does not exist: {path}")
        before = path.stat()
        metadata = DatasetManager._wav_metadata(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"WAV file changed while reading metadata: {path}")
        return metadata

    def add_sample(
        self,
        audio_path: str | Path,
        *,
        categories: str | Iterable[str] = (),
        partition: str | None = None,
        validation_status: str = "unvalidated",
        collection_provenance: str | None = None,
    ) -> RegistrationResult:
        """Register a PCM WAV path, or associate it with identical content."""
        path = Path(audio_path).expanduser().resolve()
        metadata = self._metadata_for_existing_path(path)
        digest = self._sha256_file(path)
        normalized_categories = (
            normalize_collection_categories(categories)
            if collection_provenance is not None
            else self._normalize_categories(categories)
        )
        normalized_partition = self._validate_partition(partition)
        normalized_status = self._validate_sample_status(validation_status)
        normalized_provenance = (
            None
            if collection_provenance is None
            else validate_provenance(collection_provenance)
        )

        with self._connection() as connection:
            existing_path = connection.execute(
                "SELECT sample_id FROM sample_files WHERE path = ?",
                (str(path),),
            ).fetchone()
            sample_row = connection.execute(
                "SELECT * FROM samples WHERE sha256 = ?",
                (digest,),
            ).fetchone()
            duplicate_content = sample_row is not None

            if sample_row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO samples (
                        sha256, duration_seconds, sample_rate, channels,
                        bit_depth, encoding, partition, validation_status,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        digest,
                        *metadata,
                        normalized_partition,
                        normalized_status,
                        self._utc_now(),
                    ),
                )
                sample_id = int(cursor.lastrowid)
            else:
                sample_id = int(sample_row["id"])
                stored_metadata = (
                    float(sample_row["duration_seconds"]),
                    int(sample_row["sample_rate"]),
                    int(sample_row["channels"]),
                    int(sample_row["bit_depth"]),
                    str(sample_row["encoding"]),
                )
                if stored_metadata != metadata:
                    raise ValueError(
                        "A matching SHA-256 has inconsistent stored WAV metadata."
                    )
                stored_partition = sample_row["partition"]
                if normalized_partition is not None:
                    if (
                        stored_partition is not None
                        and stored_partition != normalized_partition
                    ):
                        raise ValueError(
                            "Duplicate audio content already belongs to "
                            f"partition {stored_partition!r}."
                        )
                    if stored_partition is None:
                        connection.execute(
                            "UPDATE samples SET partition = ? WHERE id = ?",
                            (normalized_partition, sample_id),
                        )

            collection_row = connection.execute(
                "SELECT provenance, state FROM collection_records WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if collection_row is not None and normalized_provenance is None:
                normalized_categories = normalize_collection_categories(
                    normalized_categories
                )
            if normalized_provenance is not None:
                if collection_row is None:
                    initial_state = (
                        "categorized" if normalized_categories else "registered"
                    )
                    connection.execute(
                        """
                        INSERT INTO collection_records (
                            sample_id, provenance, state, validated_for, updated_at
                        ) VALUES (?, ?, ?, NULL, ?)
                        """,
                        (
                            sample_id,
                            normalized_provenance,
                            initial_state,
                            self._utc_now(),
                        ),
                    )
                    collection_row = connection.execute(
                        """
                        SELECT provenance, state FROM collection_records
                        WHERE sample_id = ?
                        """,
                        (sample_id,),
                    ).fetchone()
                elif collection_row["provenance"] != normalized_provenance:
                    raise ValueError(
                        "Duplicate audio content already has different collection provenance."
                    )

            if collection_row is not None and normalized_categories:
                existing_categories = {
                    row["category"]
                    for row in connection.execute(
                        """
                        SELECT category FROM sample_categories
                        WHERE sample_id = ?
                        """,
                        (sample_id,),
                    )
                }
                new_categories = set(normalized_categories) - existing_categories
                if (
                    new_categories
                    and collection_row["state"] not in {"registered", "categorized"}
                ):
                    raise ValueError(
                        "Collection categories cannot be changed after annotation."
                    )

            new_file_location = existing_path is None
            if existing_path is None:
                connection.execute(
                    """
                    INSERT INTO sample_files(path, sample_id, registered_at)
                    VALUES (?, ?, ?)
                    """,
                    (str(path), sample_id, self._utc_now()),
                )
            elif int(existing_path["sample_id"]) != sample_id:
                connection.execute(
                    """
                    UPDATE sample_files
                    SET sample_id = ?, registered_at = ?
                    WHERE path = ?
                    """,
                    (sample_id, self._utc_now(), str(path)),
                )
                new_file_location = False

            for category in normalized_categories:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO sample_categories(sample_id, category)
                    VALUES (?, ?)
                    """,
                    (sample_id, category),
                )

            if collection_row is not None and normalized_categories:
                current_state = collection_row["state"]
                if current_state == "registered":
                    self._transition_collection_state(
                        connection,
                        sample_id,
                        "categorized",
                    )

        sample = self.get_sample(sample_id)
        if sample is None:
            raise RuntimeError("Registered audio sample could not be reloaded.")
        return RegistrationResult(
            sample=sample,
            duplicate_content=duplicate_content,
            new_file_location=new_file_location,
        )

    def get_sample(self, sample_id: int) -> Sample | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM samples WHERE id = ?",
                (sample_id,),
            ).fetchone()
            return None if row is None else self._sample_from_row(connection, row)

    def get_sample_by_hash(self, sha256: str) -> Sample | None:
        digest = self._validate_nonempty_string(sha256, "sha256").lower()
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError("sha256 must be a 64-character hexadecimal digest.")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM samples WHERE sha256 = ?",
                (digest,),
            ).fetchone()
            return None if row is None else self._sample_from_row(connection, row)

    @staticmethod
    def _sample_from_row(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> Sample:
        sample_id = int(row["id"])
        categories = tuple(
            item["category"]
            for item in connection.execute(
                """
                SELECT category FROM sample_categories
                WHERE sample_id = ? ORDER BY category
                """,
                (sample_id,),
            )
        )
        paths = tuple(
            item["path"]
            for item in connection.execute(
                "SELECT path FROM sample_files WHERE sample_id = ? ORDER BY path",
                (sample_id,),
            )
        )
        return Sample(
            id=sample_id,
            sha256=row["sha256"],
            duration_seconds=float(row["duration_seconds"]),
            sample_rate=int(row["sample_rate"]),
            channels=int(row["channels"]),
            bit_depth=int(row["bit_depth"]),
            encoding=row["encoding"],
            partition=row["partition"],
            validation_status=row["validation_status"],
            categories=categories,
            paths=paths,
        )

    def list_samples(
        self,
        *,
        category: str | None = None,
        partition: str | None = None,
        validation_status: str | None = None,
        include_missing: bool = True,
    ) -> tuple[Sample, ...]:
        normalized_partition = self._validate_partition(partition)
        if validation_status is not None:
            validation_status = self._validate_sample_status(validation_status)
        if not isinstance(include_missing, bool):
            raise ValueError("include_missing must be boolean.")
        query = "SELECT DISTINCT s.* FROM samples AS s"
        conditions: list[str] = []
        parameters: list[object] = []
        if category is not None:
            normalized_category = self._validate_nonempty_string(
                category,
                "category",
            )
            query += (
                " JOIN sample_categories AS c ON c.sample_id = s.id"
            )
            conditions.append("c.category = ?")
            parameters.append(normalized_category)
        if normalized_partition is not None:
            conditions.append("s.partition = ?")
            parameters.append(normalized_partition)
        if validation_status is not None:
            conditions.append("s.validation_status = ?")
            parameters.append(validation_status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY s.id"
        with self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
            samples = tuple(
                self._sample_from_row(connection, row) for row in rows
            )
        if not include_missing:
            samples = tuple(
                sample
                for sample in samples
                if any(Path(path).is_file() for path in sample.paths)
            )
        return samples

    def set_partition(self, sample_id: int, partition: str | None) -> Sample:
        normalized_partition = self._validate_partition(partition)
        with self._connection() as connection:
            current = connection.execute(
                """
                SELECT s.partition, c.state
                FROM samples s
                LEFT JOIN collection_records c ON c.sample_id = s.id
                WHERE s.id = ?
                """,
                (sample_id,),
            ).fetchone()
            if current is None:
                raise KeyError(f"Unknown sample id: {sample_id}.")
            if (
                current["state"] in {"validated", "ready"}
                and normalized_partition != current["partition"]
            ):
                raise ValueError(
                    "A validated or ready collection item's partition cannot be reassigned."
                )
            cursor = connection.execute(
                "UPDATE samples SET partition = ? WHERE id = ?",
                (normalized_partition, sample_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown sample id: {sample_id}.")
        sample = self.get_sample(sample_id)
        if sample is None:
            raise RuntimeError("Updated sample could not be reloaded.")
        return sample

    @staticmethod
    def _transition_collection_state(
        connection: sqlite3.Connection,
        sample_id: int,
        target_state: str,
        *,
        validated_for: str | None = None,
    ) -> CollectionMetadata:
        target = validate_collection_state(target_state)
        if validated_for is not None:
            validated_for = DatasetManager._validate_nonempty_string(
                validated_for,
                "validated_for",
            )
            if validated_for not in {"voice", "kick"}:
                raise ValueError("validated_for must be voice, kick, or None.")

        row = connection.execute(
            """
            SELECT provenance, state, validated_for
            FROM collection_records WHERE sample_id = ?
            """,
            (sample_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Sample {sample_id} is not registered in a collection.")
        current_state = row["state"]
        validate_transition(current_state, target)

        if target == "validated" and validated_for is None:
            validated_for = row["validated_for"]
            if validated_for is None:
                raise ValueError("A detector must be specified when validating.")
        if target == "ready" and validated_for is None:
            validated_for = row["validated_for"]
        if target == "ready":
            sample = connection.execute(
                """
                SELECT s.partition, s.validation_status,
                       EXISTS (
                           SELECT 1 FROM sample_categories c
                           WHERE c.sample_id = s.id
                             AND c.category IN ('voice', 'melody', 'kick', 'drums', 'bass')
                       ) AS has_component_category
                FROM samples s WHERE s.id = ?
                """,
                (sample_id,),
            ).fetchone()
            has_human_reference = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM annotations
                    WHERE sample_id = ? AND origin = 'human_reference'
                      AND annotation_status IN ('reviewed', 'validated')
                    UNION ALL
                    SELECT 1 FROM annotation_documents
                    WHERE sample_id = ? AND origin = 'human_reference'
                )
                """,
                (sample_id, sample_id),
            ).fetchone()[0]
            if (
                current_state != "validated"
                or row["validated_for"] is None
                or sample is None
                or sample["partition"] is None
                or sample["validation_status"] != "valid"
                or not sample["has_component_category"]
                or not has_human_reference
            ):
                raise ValueError(
                    "A collection item must be annotated, structurally validated, "
                    "partitioned, categorized, and human-referenced before ready."
                )
        if target == "annotated":
            has_human_reference = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM annotations
                    WHERE sample_id = ? AND origin = 'human_reference'
                    UNION ALL
                    SELECT 1 FROM annotation_documents
                    WHERE sample_id = ? AND origin = 'human_reference'
                )
                """,
                (sample_id, sample_id),
            ).fetchone()[0]
            if not has_human_reference:
                raise ValueError(
                    "The annotated state requires a human-reference annotation."
                )

        validation_status = (
            "valid" if target in {"validated", "ready"} else None
        )
        if target == "rejected":
            validation_status = "invalid"
        if validation_status is not None:
            connection.execute(
                "UPDATE samples SET validation_status = ? WHERE id = ?",
                (validation_status, sample_id),
            )
        connection.execute(
            """
            UPDATE collection_records
            SET state = ?, validated_for = ?, updated_at = ?
            WHERE sample_id = ?
            """,
            (
                target,
                validated_for if target in {"validated", "ready"} else None,
                DatasetManager._utc_now(),
                sample_id,
            ),
        )
        return DatasetManager._collection_metadata_from_row(
            connection.execute(
                """
                SELECT sample_id, provenance, state, validated_for, updated_at
                FROM collection_records WHERE sample_id = ?
                """,
                (sample_id,),
            ).fetchone()
        )

    @staticmethod
    def _collection_metadata_from_row(row: sqlite3.Row) -> CollectionMetadata:
        return CollectionMetadata(
            sample_id=int(row["sample_id"]),
            provenance=row["provenance"],
            state=row["state"],
            validated_for=row["validated_for"],
            updated_at=row["updated_at"],
        )

    def get_collection_metadata(self, sample_id: int) -> CollectionMetadata | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT sample_id, provenance, state, validated_for, updated_at
                FROM collection_records WHERE sample_id = ?
                """,
                (sample_id,),
            ).fetchone()
        return (
            None
            if row is None
            else self._collection_metadata_from_row(row)
        )

    def list_collection_metadata(self) -> tuple[CollectionMetadata, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT sample_id, provenance, state, validated_for, updated_at
                FROM collection_records ORDER BY sample_id
                """
            ).fetchall()
        return tuple(self._collection_metadata_from_row(row) for row in rows)

    def _set_collection_state(
        self,
        sample_id: int,
        state: str,
        *,
        validated_for: str | None = None,
    ) -> CollectionMetadata:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            return self._transition_collection_state(
                connection,
                sample_id,
                state,
                validated_for=validated_for,
            )

    def add_collection_categories(
        self,
        sample_id: int,
        categories: str | Iterable[str],
    ) -> Sample:
        normalized = normalize_collection_categories(categories)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            record = connection.execute(
                "SELECT state FROM collection_records WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if record is None:
                raise KeyError(f"Sample {sample_id} is not registered in a collection.")
            if record["state"] not in {"registered", "categorized"}:
                raise ValueError(
                    "Collection categories cannot be changed after annotation."
                )
            for category in normalized:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO sample_categories(sample_id, category)
                    VALUES (?, ?)
                    """,
                    (sample_id, category),
                )
            if normalized:
                self._transition_collection_state(
                    connection,
                    sample_id,
                    "categorized",
                )
        sample = self.get_sample(sample_id)
        if sample is None:
            raise RuntimeError("Categorized sample could not be reloaded.")
        return sample

    def set_validation_status(self, sample_id: int, status: str) -> Sample:
        normalized_status = self._validate_sample_status(status)
        with self._connection() as connection:
            collection_record = connection.execute(
                "SELECT state FROM collection_records WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
            if (
                collection_record is not None
                and collection_record["state"] in {"validated", "ready"}
                and normalized_status != "valid"
            ):
                raise ValueError(
                    "A validated or ready collection item's validation state "
                    "cannot be changed to non-valid."
                )
            cursor = connection.execute(
                "UPDATE samples SET validation_status = ? WHERE id = ?",
                (normalized_status, sample_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown sample id: {sample_id}.")
        sample = self.get_sample(sample_id)
        if sample is None:
            raise RuntimeError("Updated sample could not be reloaded.")
        return sample

    def add_annotation(
        self,
        sample_id: int,
        *,
        start: float,
        end: float,
        component: str,
        label: str,
        annotator: str,
        annotation_status: str = "draft",
        origin: str = "unclassified",
        collection_state: str | None = None,
    ) -> Annotation:
        """Insert one interval, idempotent for the same annotator and content.

        ``annotation_status`` is workflow metadata, not part of annotation
        identity. A retry returns the existing record without changing status.
        Different annotators may independently record the same interval.
        """
        start_value = self._finite_number(start, "start")
        end_value = self._finite_number(end, "end")
        if start_value < 0.0 or end_value <= start_value:
            raise ValueError("Annotation must satisfy 0 <= start < end.")
        component_value = self._validate_nonempty_string(component, "component")
        if component_value not in DATASET_COMPONENTS:
            raise ValueError(
                "component must be one of "
                + ", ".join(sorted(DATASET_COMPONENTS))
                + "."
            )
        label_value = self._validate_nonempty_string(label, "label")
        annotator_value = self._validate_nonempty_string(annotator, "annotator")
        status_value = self._validate_nonempty_string(
            annotation_status,
            "annotation_status",
        )
        if status_value not in ANNOTATION_STATUSES:
            raise ValueError(
                "annotation_status must be draft, reviewed, validated, or rejected."
            )
        origin_value = validate_origin(origin)
        if collection_state is not None:
            collection_state = validate_collection_state(collection_state)
            if collection_state != "annotated" or origin_value != "human_reference":
                raise ValueError(
                    "Only a human reference can advance a collection item to annotated."
                )

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            sample = connection.execute(
                "SELECT duration_seconds FROM samples WHERE id = ?",
                (sample_id,),
            ).fetchone()
            if sample is None:
                raise KeyError(f"Unknown sample id: {sample_id}.")
            if end_value > float(sample["duration_seconds"]):
                raise ValueError("Annotation end exceeds sample duration.")
            existing = connection.execute(
                """
                SELECT * FROM annotations
                WHERE sample_id = ?
                  AND start_seconds = ?
                  AND end_seconds = ?
                  AND component = ?
                  AND label = ?
                  AND annotator = ?
                  AND origin = ?
                ORDER BY id
                LIMIT 1
                """,
                (
                    sample_id,
                    start_value,
                    end_value,
                    component_value,
                    label_value,
                    annotator_value,
                    origin_value,
                ),
            ).fetchone()
            if existing is not None:
                if collection_state is not None:
                    self._transition_collection_state(
                        connection,
                        sample_id,
                        collection_state,
                    )
                return self._annotation_from_row(existing)
            cursor = connection.execute(
                """
                INSERT INTO annotations (
                    sample_id, start_seconds, end_seconds, component, label,
                    annotator, annotation_status, origin, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample_id,
                    start_value,
                    end_value,
                    component_value,
                    label_value,
                    annotator_value,
                    status_value,
                    origin_value,
                    self._utc_now(),
                ),
            )
            annotation_id = int(cursor.lastrowid)
            if collection_state is not None:
                self._transition_collection_state(
                    connection,
                    sample_id,
                    collection_state,
                )
            return Annotation(
                id=annotation_id,
                sample_id=sample_id,
                start=start_value,
                end=end_value,
                component=component_value,
                label=label_value,
                annotator=annotator_value,
                annotation_status=status_value,
                origin=origin_value,
            )

    @staticmethod
    def _finite_number(value: object, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{field} must be a finite number.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{field} must be a finite number.")
        return number

    @staticmethod
    def _annotation_from_row(row: sqlite3.Row) -> Annotation:
        return Annotation(
            id=int(row["id"]),
            sample_id=int(row["sample_id"]),
            start=float(row["start_seconds"]),
            end=float(row["end_seconds"]),
            component=row["component"],
            label=row["label"],
            annotator=row["annotator"],
            annotation_status=row["annotation_status"],
            origin=row["origin"],
        )

    def get_annotation(self, annotation_id: int) -> Annotation | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM annotations WHERE id = ?",
                (annotation_id,),
            ).fetchone()
        return None if row is None else self._annotation_from_row(row)

    def list_annotations(
        self,
        sample_id: int,
        *,
        component: str | None = None,
        annotation_status: str | None = None,
    ) -> tuple[Annotation, ...]:
        conditions = ["sample_id = ?"]
        parameters: list[object] = [sample_id]
        if component is not None:
            component_value = self._validate_nonempty_string(component, "component")
            if component_value not in DATASET_COMPONENTS:
                raise ValueError("Unknown annotation component.")
            conditions.append("component = ?")
            parameters.append(component_value)
        if annotation_status is not None:
            status_value = self._validate_nonempty_string(
                annotation_status,
                "annotation_status",
            )
            if status_value not in ANNOTATION_STATUSES:
                raise ValueError("Unknown annotation status.")
            conditions.append("annotation_status = ?")
            parameters.append(status_value)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM annotations WHERE "
                + " AND ".join(conditions)
                + " ORDER BY start_seconds, end_seconds, id",
                parameters,
            ).fetchall()
        return tuple(self._annotation_from_row(row) for row in rows)

    def add_annotation_document(
        self,
        sample_id: int,
        annotation_path: str | Path,
        *,
        format: str,
        origin: str = "unclassified",
        collection_state: str | None = None,
    ) -> AnnotationDocument:
        """Associate an existing annotation JSON without changing its schema."""
        path = Path(annotation_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Annotation document does not exist: {path}")
        format_value = self._validate_nonempty_string(format, "format")
        origin_value = validate_origin(origin)
        if collection_state is not None:
            collection_state = validate_collection_state(collection_state)
            if collection_state != "annotated" or origin_value != "human_reference":
                raise ValueError(
                    "Only a human reference can advance a collection item to annotated."
                )
        digest = self._sha256_file(path)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM samples WHERE id = ?",
                (sample_id,),
            ).fetchone() is None:
                raise KeyError(f"Unknown sample id: {sample_id}.")
            existing = connection.execute(
                "SELECT * FROM annotation_documents WHERE path = ?",
                (str(path),),
            ).fetchone()
            if existing is not None:
                if (
                    int(existing["sample_id"]) != sample_id
                    or existing["sha256"] != digest
                    or existing["format"] != format_value
                ):
                    raise ValueError(
                        "Annotation document path is already associated with "
                        "different content or sample."
                    )
                document_id = int(existing["id"])
                stored_origin = existing["origin"]
                if origin_value != "unclassified" and stored_origin not in {
                    "unclassified",
                    origin_value,
                }:
                    raise ValueError(
                        "Annotation document already has a different origin."
                    )
                if origin_value != "unclassified" and stored_origin == "unclassified":
                    connection.execute(
                        "UPDATE annotation_documents SET origin = ? WHERE id = ?",
                        (origin_value, document_id),
                    )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO annotation_documents (
                        sample_id, path, sha256, format, origin, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample_id,
                        str(path),
                        digest,
                        format_value,
                        origin_value,
                        self._utc_now(),
                    ),
                )
                document_id = int(cursor.lastrowid)
            if collection_state is not None:
                self._transition_collection_state(
                    connection,
                    sample_id,
                    collection_state,
                )
        document = self.get_annotation_document(document_id)
        if document is None:
            raise RuntimeError("Annotation document could not be reloaded.")
        return document

    @staticmethod
    def _document_from_row(row: sqlite3.Row) -> AnnotationDocument:
        return AnnotationDocument(
            id=int(row["id"]),
            sample_id=int(row["sample_id"]),
            path=row["path"],
            sha256=row["sha256"],
            format=row["format"],
            origin=row["origin"],
        )

    def get_annotation_document(
        self,
        document_id: int,
    ) -> AnnotationDocument | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM annotation_documents WHERE id = ?",
                (document_id,),
            ).fetchone()
        return None if row is None else self._document_from_row(row)

    def list_annotation_documents(
        self,
        sample_id: int,
    ) -> tuple[AnnotationDocument, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM annotation_documents
                WHERE sample_id = ? ORDER BY path
                """,
                (sample_id,),
            ).fetchall()
        return tuple(self._document_from_row(row) for row in rows)

    def find_missing_files(self) -> tuple[FileIntegrity, ...]:
        """Return missing audio and associated annotation document paths."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT sample_id, path, 'audio' AS file_kind
                FROM sample_files
                UNION ALL
                SELECT sample_id, path, 'annotation' AS file_kind
                FROM annotation_documents
                ORDER BY path
                """
            ).fetchall()
        return tuple(
            FileIntegrity(
                sample_id=int(row["sample_id"]),
                path=row["path"],
                exists=Path(row["path"]).is_file(),
                hash_matches=None,
                metadata_matches=None,
                error=None if Path(row["path"]).is_file() else "File is missing.",
            )
            for row in rows
            if not Path(row["path"]).is_file()
        )

    def check_integrity(self, *, verify_hashes: bool = True) -> IntegrityReport:
        if not isinstance(verify_hashes, bool):
            raise ValueError("verify_hashes must be boolean.")
        with self._connection() as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            audio_rows = connection.execute(
                """
                SELECT f.sample_id, f.path, s.sha256, s.duration_seconds,
                       s.sample_rate, s.channels, s.bit_depth, s.encoding
                FROM sample_files AS f
                JOIN samples AS s ON s.id = f.sample_id
                ORDER BY f.path
                """
            ).fetchall()
            document_rows = connection.execute(
                """
                SELECT sample_id, path, sha256
                FROM annotation_documents
                ORDER BY path
                """
            ).fetchall()
            orphaned_samples = connection.execute(
                """
                SELECT id FROM samples AS s
                WHERE NOT EXISTS (
                    SELECT 1 FROM sample_files AS f
                    WHERE f.sample_id = s.id
                )
                ORDER BY id
                """
            ).fetchall()

        statuses: list[FileIntegrity] = []
        statuses.extend(
            FileIntegrity(
                sample_id=int(row["id"]),
                path="",
                exists=False,
                hash_matches=None,
                metadata_matches=None,
                error="Sample has no registered audio file path.",
            )
            for row in orphaned_samples
        )
        for row in audio_rows:
            path = Path(row["path"])
            if not path.is_file():
                statuses.append(
                    FileIntegrity(
                        int(row["sample_id"]),
                        str(path),
                        False,
                        None,
                        None,
                        "Audio file is missing.",
                    )
                )
                continue
            try:
                metadata = self._wav_metadata(path)
                metadata_expected = (
                    float(row["duration_seconds"]),
                    int(row["sample_rate"]),
                    int(row["channels"]),
                    int(row["bit_depth"]),
                    str(row["encoding"]),
                )
                metadata_matches = metadata == metadata_expected
                hash_matches = (
                    self._sha256_file(path) == row["sha256"]
                    if verify_hashes
                    else None
                )
                statuses.append(
                    FileIntegrity(
                        int(row["sample_id"]),
                        str(path),
                        True,
                        hash_matches,
                        metadata_matches,
                        None,
                    )
                )
            except (OSError, ValueError) as exc:
                statuses.append(
                    FileIntegrity(
                        int(row["sample_id"]),
                        str(path),
                        True,
                        False if verify_hashes else None,
                        False,
                        str(exc),
                    )
                )
        for row in document_rows:
            path = Path(row["path"])
            if not path.is_file():
                statuses.append(
                    FileIntegrity(
                        int(row["sample_id"]),
                        str(path),
                        False,
                        None,
                        None,
                        "Annotation document is missing.",
                    )
                )
                continue
            try:
                hash_matches = (
                    self._sha256_file(path) == row["sha256"]
                    if verify_hashes
                    else None
                )
                statuses.append(
                    FileIntegrity(
                        int(row["sample_id"]),
                        str(path),
                        True,
                        hash_matches,
                        True,
                        None,
                    )
                )
            except OSError as exc:
                statuses.append(
                    FileIntegrity(
                        int(row["sample_id"]),
                        str(path),
                        True,
                        False if verify_hashes else None,
                        True,
                        str(exc),
                    )
                )
        return IntegrityReport(
            database_ok=integrity == "ok",
            files=tuple(statuses),
        )

    def export_inventory(self, output_path: str | Path | None = None) -> dict[str, Any]:
        """Build a JSON-compatible complete catalog inventory."""
        samples = []
        for sample in self.list_samples():
            annotations = self.list_annotations(sample.id)
            documents = self.list_annotation_documents(sample.id)
            samples.append(
                {
                    **asdict(sample),
                    "annotations": [asdict(item) for item in annotations],
                    "annotation_documents": [
                        asdict(item) for item in documents
                    ],
                    "missing_paths": [
                        path
                        for path in sample.paths
                        if not Path(path).is_file()
                    ],
                }
            )
        inventory: dict[str, Any] = {
            "schema_version": 1,
            "samples": samples,
        }
        if output_path is not None:
            path = Path(output_path)
            try:
                with path.open("w", encoding="utf-8") as output_file:
                    json.dump(
                        inventory,
                        output_file,
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    output_file.write("\n")
            except OSError as exc:
                raise ValueError(
                    f"Could not export dataset inventory to {path}: {exc}"
                ) from exc
        return inventory
