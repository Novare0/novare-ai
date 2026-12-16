"""Tests for shared Voice and Kick annotation contracts."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from annotations.json_io import read_json
from annotations.kick import (
    AnnotationSet as KickAnnotationSet,
    KickAnnotations,
    load_kick_annotations,
)
from annotations.voice import (
    VoiceAnnotations,
    VoiceSegment,
    load_voice_annotations,
)
from tests.kick_evaluator import (
    AnnotationSet as LegacyKickAnnotationSet,
    load_annotations as load_legacy_kick_annotations,
)
from tests.voice_evaluator import (
    VoiceAnnotations as LegacyVoiceAnnotations,
    VoiceSegment as LegacyVoiceSegment,
    load_voice_annotations as load_legacy_voice_annotations,
)


ROOT = Path(__file__).parent
KICK_FIXTURE = ROOT / "annotations" / "demo_example.json"
VOICE_FIXTURE = ROOT / "annotations" / "voice" / "demo_example.json"


class TestAnnotationContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def write_json(self, filename: str, text: str) -> Path:
        path = self.root / filename
        path.write_text(text, encoding="utf-8")
        return path

    def write_document(self, filename: str, document: object) -> Path:
        return self.write_json(filename, json.dumps(document))

    @staticmethod
    def kick_document(**updates: object) -> dict[str, object]:
        document: dict[str, object] = {
            "session": "contract-test",
            "duration": 1.0,
            "tolerance_ms": 80,
            "reference_kicks": [0.25, 0.75],
        }
        document.update(updates)
        return document

    @staticmethod
    def voice_document(**updates: object) -> dict[str, object]:
        document: dict[str, object] = {
            "schema_version": 1,
            "session": "contract-test",
            "duration_seconds": 1.0,
            "source": {
                "audio_path": "clip.wav",
                "provenance": "Synthetic unit-test document.",
            },
            "segments": [
                {
                    "start_seconds": 0.0,
                    "end_seconds": 1.0,
                    "label": "silence",
                    "content_type": "silence",
                }
            ],
        }
        document.update(updates)
        return document

    def test_existing_kick_fixture_matches_legacy_contract(self):
        current = load_kick_annotations(KICK_FIXTURE)
        legacy = load_legacy_kick_annotations(KICK_FIXTURE)

        self.assertEqual(current, legacy)
        self.assertIsInstance(current, KickAnnotationSet)
        self.assertIs(KickAnnotations, LegacyKickAnnotationSet)
        self.assertEqual(current.session, "demo-session")
        self.assertEqual(current.reference_kicks, (0.5, 1.0, 1.5))
        self.assertEqual(current.data_status, "demonstration")

    def test_existing_voice_fixture_matches_legacy_contract(self):
        current = load_voice_annotations(VOICE_FIXTURE)
        legacy = load_legacy_voice_annotations(VOICE_FIXTURE)

        self.assertEqual(current, legacy)
        self.assertIsInstance(current, VoiceAnnotations)
        self.assertIs(VoiceAnnotations, LegacyVoiceAnnotations)
        self.assertIs(VoiceSegment, LegacyVoiceSegment)
        self.assertEqual(current.data_status, "demonstration_only")
        self.assertEqual(current.annotation_path, VOICE_FIXTURE.resolve())

    def test_missing_status_uses_existing_defaults(self):
        kick_path = self.write_document(
            "kick-defaults.json",
            self.kick_document(),
        )
        voice_path = self.write_document(
            "voice-defaults.json",
            self.voice_document(),
        )

        self.assertEqual(
            load_kick_annotations(kick_path).data_status,
            "manual_annotations",
        )
        voice = load_voice_annotations(voice_path)
        self.assertEqual(voice.data_status, "manual_annotations")
        self.assertNotIn("sha256", voice.source)

    def test_legacy_kick_tolerance_override_matches_new_loader(self):
        path = self.write_document(
            "kick-override.json",
            self.kick_document(),
        )

        self.assertEqual(
            load_legacy_kick_annotations(path, tolerance_ms=35),
            load_kick_annotations(path, tolerance_ms=35),
        )
        self.assertEqual(load_kick_annotations(path, 35).tolerance_ms, 35.0)

    def test_strict_json_reader_rejects_duplicate_keys(self):
        path = self.write_json("duplicate.json", '{"outer":{"value":1,"value":2}}')

        with self.assertRaisesRegex(ValueError, "Duplicate JSON object key"):
            read_json(path)

        kick_path = self.write_json(
            "duplicate-kick.json",
            '{"session":"first","session":"second","duration":1,'
            '"tolerance_ms":80,"reference_kicks":[]}',
        )
        voice_path = self.write_json(
            "duplicate-voice.json",
            '{"schema_version":1,"schema_version":1}',
        )
        for loader, duplicate_path in (
            (load_kick_annotations, kick_path),
            (load_legacy_kick_annotations, kick_path),
            (load_voice_annotations, voice_path),
            (load_legacy_voice_annotations, voice_path),
        ):
            with self.subTest(loader=loader.__module__):
                with self.assertRaisesRegex(
                    ValueError,
                    "Duplicate JSON object key",
                ):
                    loader(duplicate_path)

    def test_strict_json_reader_rejects_non_finite_constants(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value):
                path = self.write_json("non-finite.json", f'{{"value":{value}}}')
                with self.assertRaisesRegex(ValueError, "Invalid JSON numeric constant"):
                    read_json(path)

    def test_loaders_reject_non_finite_numeric_fields(self):
        kick_path = self.write_json(
            "kick-infinite-duration.json",
            '{"session":"x","duration":1e999,"tolerance_ms":1,'
            '"reference_kicks":[]}',
        )
        voice_path = self.write_json(
            "voice-nan-duration.json",
            '{"schema_version":1,"session":"x","duration_seconds":NaN,'
            '"source":{"audio_path":"clip.wav","provenance":"test"},'
            '"segments":[{"start_seconds":0,"end_seconds":1,'
            '"label":"silence","content_type":"silence"}]}',
        )

        with self.assertRaisesRegex(ValueError, "duration must be a finite number"):
            load_kick_annotations(kick_path)
        with self.assertRaisesRegex(
            ValueError,
            "Invalid JSON numeric constant: NaN",
        ):
            load_voice_annotations(voice_path)

    def test_invalid_documents_and_missing_required_fields_are_rejected(self):
        invalid_kick = (
            self.kick_document(session=" "),
            self.kick_document(tolerance_ms=None),
            self.kick_document(reference_kicks=[0.8, 0.2]),
        )
        for index, document in enumerate(invalid_kick):
            with self.subTest(kind="kick", index=index):
                path = self.write_document(f"invalid-kick-{index}.json", document)
                with self.assertRaises(ValueError):
                    load_kick_annotations(path)

        invalid_voice = (
            self.voice_document(schema_version=True),
            self.voice_document(source={"audio_path": "clip.wav"}),
            self.voice_document(segments=[]),
        )
        for index, document in enumerate(invalid_voice):
            with self.subTest(kind="voice", index=index):
                path = self.write_document(f"invalid-voice-{index}.json", document)
                with self.assertRaises(ValueError):
                    load_voice_annotations(path)

    def test_invalid_document_errors_match_legacy_imports(self):
        kick_path = self.write_document(
            "invalid-kick-legacy.json",
            self.kick_document(session=" "),
        )
        voice_path = self.write_document(
            "invalid-voice-legacy.json",
            self.voice_document(source={"audio_path": "clip.wav"}),
        )

        for current_loader, legacy_loader, path in (
            (
                load_kick_annotations,
                load_legacy_kick_annotations,
                kick_path,
            ),
            (
                load_voice_annotations,
                load_legacy_voice_annotations,
                voice_path,
            ),
        ):
            with self.subTest(loader=legacy_loader.__module__):
                with self.assertRaises(ValueError) as current_error:
                    current_loader(path)
                with self.assertRaises(ValueError) as legacy_error:
                    legacy_loader(path)
                self.assertEqual(
                    str(current_error.exception),
                    str(legacy_error.exception),
                )

    def test_non_object_documents_and_malformed_json_are_rejected(self):
        root_path = self.write_json("root-array.json", "[]")
        malformed_path = self.write_json("malformed.json", '{"session":')

        with self.assertRaisesRegex(ValueError, "root must be an object"):
            load_kick_annotations(root_path)
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            load_voice_annotations(malformed_path)


if __name__ == "__main__":
    unittest.main()
