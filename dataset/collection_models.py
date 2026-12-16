"""Public immutable data models for the local dataset collection API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dataset.collection_rules import (
    COMPONENT_CATEGORIES,
    DESCRIPTIVE_CATEGORIES,
)
from dataset.manager import Sample


@dataclass(frozen=True)
class ImportCandidate:
    path: Path
    provenance: str

    @property
    def state(self) -> Literal["imported"]:
        return "imported"


@dataclass(frozen=True)
class CollectionItem:
    sample: Sample
    provenance: str
    state: str
    validated_for: str | None
    annotation_status: str
    duplicate_content: bool = False
    new_file_location: bool = False
    recording_group_id: int | None = None
    recording_group_role: str | None = None

    @property
    def component_categories(self) -> tuple[str, ...]:
        return tuple(
            category
            for category in self.sample.categories
            if category in COMPONENT_CATEGORIES
        )

    @property
    def descriptive_categories(self) -> tuple[str, ...]:
        return tuple(
            category
            for category in self.sample.categories
            if category in DESCRIPTIVE_CATEGORIES
        )


@dataclass(frozen=True)
class CollectionSummary:
    sample_count: int
    state_counts: dict[str, int]
    provenance_counts: dict[str, int]
    annotation_status_counts: dict[str, int]
    partition_counts: dict[str, int]
    category_counts: dict[str, int]
