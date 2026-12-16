"""Strict JSON reading helpers for annotation documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result


def read_json(path: str | Path) -> Any:
    """Read JSON while rejecting duplicate keys and non-standard constants."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_object,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc.msg}.") from exc
    except OSError as exc:
        raise ValueError(f"Could not read {path}: {exc}.") from exc


__all__ = ["read_json"]
