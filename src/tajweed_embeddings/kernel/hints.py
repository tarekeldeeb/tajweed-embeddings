"""Typed per-ayah hints (``tajweed-v3-hints-1``) — schema, validation, helpers.

Hints are build-time facts carried alongside effective text; they are *data*.
The kernel only validates/remaps them and converts inline markers at build
time; no hint-to-effect rule logic lives here.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..dsl.schema import HINTS_SCHEMA_VERSION, HINTS_VERSION

KNOWN_HINT_KINDS = (
    "two_hamza",
    "hamza_ibdal",
    "naql",
    "imala",
    "taqlil",
    "ishmam",
    "idgham_kabeer_restore",
    "small_seen",
    "sakt",
    "fixed_flags",
    "fix",
)

# Inline Hafs/Uthmani markers and their build-time hint kind (architecture §5.2).
MARKER_HINT_KINDS: Dict[str, str] = {
    "۬": "tas_heel",   # small high rounded zero (41:44)
    "۪": "imala",      # small low meem (11:41)
    "۫": "ishmam",     # small high noon (12:11)
    "ۣ": "small_seen",  # small low seen (52:37)
    "ۢ": "iqlab",      # small high meem / iqlab marker
    "ۭ": "iqlab",      # small low meem
}
INLINE_MARKERS = set(MARKER_HINT_KINDS.keys())
PAUSE_GLYPHS = set("ۖۗۘۚۛۜۙ")


@dataclass(frozen=True)
class HintsDoc:
    version: str = HINTS_VERSION
    records: tuple = ()

    def __post_init__(self) -> None:
        # Normalise records to a tuple of plain dicts.
        recs = tuple(dict(r) for r in (self.records or ()))
        object.__setattr__(self, "records", recs)

    @classmethod
    def empty(cls) -> "HintsDoc":
        return cls(version=HINTS_VERSION, records=())

    @classmethod
    def from_dict(cls, data: Any) -> "HintsDoc":
        if isinstance(data, HintsDoc):
            return data
        if data is None or data == {} or data == []:
            return cls.empty()
        if isinstance(data, list):
            return cls(version=HINTS_VERSION, records=tuple(dict(r) for r in data))
        if isinstance(data, Mapping):
            version = str(data.get("version", HINTS_VERSION))
            records = data.get("records")
            if records is None:
                # Legacy dict-of-lists shape: {kind: [records...]}.
                legacy: List[dict] = []
                for kind, entries in data.items():
                    if kind in ("version", "schema"):
                        continue
                    if not isinstance(entries, list):
                        continue
                    for entry in entries:
                        if isinstance(entry, Mapping):
                            rec = dict(entry)
                            rec.setdefault("kind", kind)
                            legacy.append(rec)
                records = legacy
            return cls(version=version, records=tuple(dict(r) for r in (records or [])))
        raise TypeError(f"unsupported hints document type {type(data).__name__}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "records": [copy.deepcopy(dict(r)) for r in self.records],
        }

    def __bool__(self) -> bool:
        return bool(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def by_kind(self, kind: str) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.records if r.get("kind") == kind]

    def at(self, letter_index: int) -> List[Dict[str, Any]]:
        return [
            dict(r)
            for r in self.records
            if r.get("letter_index") == letter_index
        ]

    def matching(self, letter_index: int, spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """Return hint records at ``letter_index`` matching a predicate spec."""
        kind = spec.get("kind")
        field_name = spec.get("field")
        expected = spec.get("eq")
        has_field = spec.get("has")
        # Extra keys other than control keys are direct field equality matches.
        direct = {
            k: v
            for k, v in spec.items()
            if k not in ("kind", "field", "eq", "has")
        }
        out: List[Dict[str, Any]] = []
        for rec in self.records:
            if rec.get("letter_index") != letter_index:
                continue
            if kind is not None and rec.get("kind") != kind:
                continue
            if field_name is not None and rec.get(field_name) != expected:
                continue
            if has_field is not None:
                val = rec.get(has_field)
                if val is None or val is False:
                    continue
            ok = True
            for k, v in direct.items():
                if rec.get(k) != v:
                    ok = False
                    break
            if ok:
                out.append(dict(rec))
        return out


def validate_hints(
    doc: Any,
    *,
    n_letters: Optional[int] = None,
    layout=None,
) -> List[str]:
    """Validate a hints document; return list of error strings."""
    errors: List[str] = []
    try:
        hd = HintsDoc.from_dict(doc)
    except Exception as exc:  # pragma: no cover - defensive
        return [f"hints: cannot parse hints document: {exc}"]
    if hd.version != HINTS_VERSION:
        errors.append(f"hints: version {hd.version!r} != {HINTS_VERSION!r}")
    for i, rec in enumerate(hd.records):
        if not isinstance(rec, dict):
            errors.append(f"hints.records[{i}]: record must be a mapping")
            continue
        kind = rec.get("kind")
        if kind not in KNOWN_HINT_KINDS:
            errors.append(f"hints.records[{i}]: unknown hint kind {kind!r}")
        li = rec.get("letter_index")
        if not isinstance(li, int) or isinstance(li, bool) or li < 0:
            errors.append(f"hints.records[{i}]: letter_index must be a non-negative integer")
        elif n_letters is not None and li >= n_letters:
            errors.append(
                f"hints.records[{i}]: letter_index {li} out of range (n_letters={n_letters})"
            )
        if rec.get("kind") == "fixed_flags":
            flags = rec.get("flags") or {}
            if not isinstance(flags, Mapping) or not flags:
                errors.append(f"hints.records[{i}]: fixed_flags requires a non-empty `flags` map")
            elif layout is not None:
                valid = set(getattr(layout, "rule_names", ()))
                for flag in flags:
                    if flag not in valid:
                        errors.append(
                            f"hints.records[{i}]: fixed_flags references unknown rule {flag!r}"
                        )
            source = rec.get("source")
            if not isinstance(source, str) or not source.strip():
                errors.append(f"hints.records[{i}]: fixed_flags requires non-empty `source`")
        if kind == "sakt":
            if not isinstance(rec.get("letter"), str):
                errors.append(f"hints.records[{i}]: sakt hint requires `letter`")
        if kind == "small_seen":
            if not isinstance(rec.get("letter"), str):
                errors.append(f"hints.records[{i}]: small_seen hint requires `letter`")
        if kind == "two_hamza":
            if "face" not in rec:
                errors.append(f"hints.records[{i}]: two_hamza hint requires `face`")
    return errors


def remap_hints(hints: Any, index_map: Mapping[int, int]) -> HintsDoc:
    """Remap hint ``letter_index`` values through ``index_map`` (old→new)."""
    hd = HintsDoc.from_dict(hints)
    out: List[dict] = []
    for rec in hd.records:
        li = rec.get("letter_index")
        if li in index_map:
            nr = dict(rec)
            nr["letter_index"] = int(index_map[li])
            out.append(nr)
    return HintsDoc(version=hd.version, records=tuple(out))


def slice_hints(hints: Any, start: int, end: int) -> HintsDoc:
    """Return hints for original indices in ``[start, end)`` remapped to 0.."""
    hd = HintsDoc.from_dict(hints)
    out: List[dict] = []
    for rec in hd.records:
        li = rec.get("letter_index")
        if isinstance(li, int) and start <= li < end:
            nr = dict(rec)
            nr["letter_index"] = li - start
            out.append(nr)
    return HintsDoc(version=hd.version, records=tuple(out))


def filter_hints(hints: Any, predicate) -> HintsDoc:
    hd = HintsDoc.from_dict(hints)
    return HintsDoc(
        version=hd.version,
        records=tuple(dict(r) for r in hd.records if predicate(r)),
    )


def marker_hints_for_text(text: str) -> List[Dict[str, Any]]:
    """Build-side helper: list marker occurrences in raw text.

    Returns ``[{marker, kind, char_index, letter_index?}]`` — the caller maps
    raw character offsets to filtered letter indices and constructs typed
    hints (e.g. ``isfarq``/``small_seen`` records); this helper does not guess
    semantics beyond the marker→kind table.
    """
    out: List[Dict[str, Any]] = []
    for i, ch in enumerate(text or ""):
        kind = MARKER_HINT_KINDS.get(ch)
        if kind is not None:
            out.append({"marker": ch, "kind": kind, "char_index": i})
    return out


def strip_markers(text: str) -> str:
    return "".join(ch for ch in (text or "") if ch not in INLINE_MARKERS)


__all__ = [
    "HintsDoc",
    "HINTS_VERSION",
    "HINTS_SCHEMA_VERSION",
    "KNOWN_HINT_KINDS",
    "MARKER_HINT_KINDS",
    "INLINE_MARKERS",
    "PAUSE_GLYPHS",
    "validate_hints",
    "remap_hints",
    "slice_hints",
    "filter_hints",
    "marker_hints_for_text",
    "strip_markers",
]
