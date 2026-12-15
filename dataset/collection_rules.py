"""Allowed values and lifecycle rules for dataset collection records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


COMPONENT_CATEGORIES = frozenset({"voice", "melody", "kick", "drums", "bass"})
DESCRIPTIVE_CATEGORIES = frozenset(
    {"acoustic", "electronic", "mixed", "silence"}
)
COLLECTION_CATEGORIES = COMPONENT_CATEGORIES | DESCRIPTIVE_CATEGORIES

PROVENANCE_VALUES = frozenset(
    {
        "original_recording",
        "licensed_source",
        "public_domain",
        "synthetic",
        "unknown",
    }
)

COLLECTION_STATES = frozenset(
    {
        "registered",
        "categorized",
        "annotated",
        "validated",
        "ready",
        "rejected",
    }
)

ANNOTATION_ORIGINS = frozenset(
    {"human_reference", "detector_output", "unclassified"}
)

ANNOTATION_SUMMARY_STATES = frozenset(
    {
        "unannotated",
        "pending_review",
        "human_reviewed",
        "detector_output_only",
        "human_and_detector",
        "unclassified",
    }
)

_TRANSITIONS = {
    "registered": frozenset({"categorized", "rejected"}),
    "categorized": frozenset({"categorized", "annotated", "rejected"}),
    "annotated": frozenset({"annotated", "validated", "rejected"}),
    "validated": frozenset({"validated", "ready", "rejected"}),
    "ready": frozenset({"ready", "rejected"}),
    "rejected": frozenset({"rejected"}),
}


def normalize_categories(categories: str | Iterable[str]) -> tuple[str, ...]:
    values = (categories,) if isinstance(categories, str) else categories
    if isinstance(values, (bytes, Mapping)):
        raise ValueError("categories must be a category string or iterable of strings.")
    try:
        normalized = {
            _validate_category(value)
            for value in values
        }
    except TypeError as exc:
        raise ValueError(
            "categories must be a category string or iterable of strings."
        ) from exc
    return tuple(sorted(normalized))


def _validate_category(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Each category must be a non-empty string.")
    category = value.strip()
    if category not in COLLECTION_CATEGORIES:
        raise ValueError(
            "category must be one of "
            + ", ".join(sorted(COLLECTION_CATEGORIES))
            + "."
        )
    return category


def validate_provenance(provenance: object) -> str:
    if not isinstance(provenance, str) or provenance not in PROVENANCE_VALUES:
        raise ValueError(
            "provenance must be one of "
            + ", ".join(sorted(PROVENANCE_VALUES))
            + "."
        )
    return provenance


def validate_origin(origin: object) -> str:
    if not isinstance(origin, str) or origin not in ANNOTATION_ORIGINS:
        raise ValueError(
            "origin must be human_reference, detector_output, or unclassified."
        )
    return origin


def validate_collection_state(state: object) -> str:
    if not isinstance(state, str) or state not in COLLECTION_STATES:
        raise ValueError(
            "state must be one of " + ", ".join(sorted(COLLECTION_STATES)) + "."
        )
    return state


def validate_transition(current: str, target: str) -> None:
    validate_collection_state(current)
    validate_collection_state(target)
    if target not in _TRANSITIONS[current]:
        raise ValueError(
            f"Invalid collection state transition: {current!r} -> {target!r}."
        )
