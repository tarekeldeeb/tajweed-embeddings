"""Kernel core data types (architecture §4.1)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .hints import HintsDoc

HarakaState = Optional[str]


@dataclass(frozen=True)
class Token:
    idx: int
    letter: str
    haraka: HarakaState
    base_haraka: HarakaState
    shadda: bool
    tanwin: bool
    sakin: bool
    word_idx: int
    pos_in_word: int
    word_len: int
    raw: str
    pause_category: int
    is_tanwin_seat: bool
    is_silent_seat: bool
    is_silent_circle: bool
    is_hamzat_wasl: bool
    is_hamza_qat: bool
    carrier_role: Optional[str]
    # Additive: distinguishes an explicit pause glyph (incl. ۙ category 0) from
    # the default word-boundary/ayah-end categories.
    pause_explicit: bool = False


@dataclass(frozen=True)
class Word:
    idx: int
    first: int
    last: int
    text: str
    lex_key: str
    loose_key: str


@dataclass(frozen=True)
class EffectiveAyah:
    sura: int
    ayah: int
    riwayah: str
    text: str
    tokens: Tuple[Token, ...]
    words: Tuple[Word, ...]
    hints: HintsDoc
    pause_categories: Tuple[int, ...]
    source: str
    hafs_ayahs: Tuple[int, ...]
    normalization_version: str
    # Additive data layers (overlay stage / optional-face catalog).
    rule_ops: Tuple[Dict[str, Any], ...] = ()
    optional_faces_ops: Tuple[Dict[str, Any], ...] = ()
    overlay_id: Optional[str] = None


@dataclass(frozen=True)
class CrossAyahCarry:
    next_cross_start: frozenset = field(default_factory=frozenset)
    next_haraka_overrides: Mapping[int, HarakaState] = field(default_factory=dict)
    source: Tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class AyahContext:
    sura: int
    ayah: int
    prev_text: Optional[str]
    next_text: Optional[str]
    has_prev: bool
    has_next: bool
    carry: Optional[CrossAyahCarry] = None


@dataclass(frozen=True)
class EngineInfo:
    engine_version: str
    rule_set_version: str
    schema_version: str
    profile_version: int
    layout_version: str
    profile_id: str
    hints_version: str
    normalization_version: str
    rulepack_sha256: str
    data_sha256: str


@dataclass
class TraceEvent:
    stage: str
    order: int
    rule_id: str
    vector_rule: Optional[str]
    token_idx: int
    letter: str
    matched: bool = True
    predicates: Dict[str, Any] = field(default_factory=dict)
    effects: List[Dict[str, Any]] = field(default_factory=list)
    suppressed_by: Optional[str] = None
    priority: int = 0
    provenance_ref: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "order": self.order,
            "rule_id": self.rule_id,
            "vector_rule": self.vector_rule,
            "token_idx": self.token_idx,
            "letter": self.letter,
            "matched": self.matched,
            "predicates": copy.deepcopy(self.predicates),
            "effects": copy.deepcopy(self.effects),
            "suppressed_by": self.suppressed_by,
            "priority": self.priority,
            "provenance_ref": self.provenance_ref,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TraceEvent":
        return cls(
            stage=data.get("stage", ""),
            order=int(data.get("order", 0)),
            rule_id=data.get("rule_id", ""),
            vector_rule=data.get("vector_rule"),
            token_idx=int(data.get("token_idx", 0)),
            letter=data.get("letter", ""),
            matched=bool(data.get("matched", True)),
            predicates=copy.deepcopy(dict(data.get("predicates") or {})),
            effects=copy.deepcopy(list(data.get("effects") or [])),
            suppressed_by=data.get("suppressed_by"),
            priority=int(data.get("priority", 0)),
            provenance_ref=data.get("provenance_ref", ""),
        )


@dataclass
class TraceDocument:
    schema: str
    engine_info: Dict[str, Any]
    sura: int
    ayah: int
    level: str
    tokens: List[Dict[str, Any]]
    events: List[Any]
    result: Dict[str, Any]
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        evs = [
            e.to_dict() if isinstance(e, TraceEvent) else copy.deepcopy(e)
            for e in self.events
        ]
        return {
            "schema": self.schema,
            "engine_info": copy.deepcopy(self.engine_info),
            "sura": int(self.sura),
            "ayah": int(self.ayah),
            "level": self.level,
            "tokens": copy.deepcopy(self.tokens),
            "events": evs,
            "result": copy.deepcopy(self.result),
            "summary": copy.deepcopy(self.summary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TraceDocument":
        return cls(
            schema=str(data.get("schema", "tajweed-trace/1")),
            engine_info=copy.deepcopy(dict(data.get("engine_info") or {})),
            sura=int(data.get("sura", 0)),
            ayah=int(data.get("ayah", 0)),
            level=str(data.get("level", "matched")),
            tokens=copy.deepcopy(list(data.get("tokens") or [])),
            events=[TraceEvent.from_dict(e) for e in (data.get("events") or [])],
            result=copy.deepcopy(dict(data.get("result") or {})),
            summary=copy.deepcopy(dict(data.get("summary") or {})),
        )


@dataclass
class OptionalFace:
    locator: Dict[str, Any] = field(default_factory=dict)
    rule: str = ""
    faces: List[Dict[str, Any]] = field(default_factory=list)
    default_face: Optional[str] = None
    confidence: Optional[str] = None
    source: Optional[str] = None
    layer: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptionalFace":
        if isinstance(data, OptionalFace):
            return data
        raw = copy.deepcopy(dict(data))
        return cls(
            locator=copy.deepcopy(dict(data.get("locator") or {})),
            rule=str(data.get("rule", "")),
            faces=copy.deepcopy(list(data.get("faces") or [])),
            default_face=data.get("default_face"),
            confidence=data.get("confidence"),
            source=data.get("source"),
            layer=data.get("layer"),
            metadata=copy.deepcopy(dict(data.get("metadata") or {})),
            raw=raw,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "locator": copy.deepcopy(self.locator),
            "rule": self.rule,
            "faces": copy.deepcopy(self.faces),
        }
        for key in ("default_face", "confidence", "source", "layer"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.metadata:
            out["metadata"] = copy.deepcopy(self.metadata)
        return out


@dataclass
class RuleCatalogEntry:
    rule: str
    index: int
    category: str = ""
    description: str = ""
    allowed_metadata_keys: Tuple[str, ...] = ()
    emitted_by: Tuple[str, ...] = ()
    never_emitted_by_design: bool = False
    metadata_key_types: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "index": self.index,
            "category": self.category,
            "description": self.description,
            "allowed_metadata_keys": list(self.allowed_metadata_keys),
            "emitted_by": list(self.emitted_by),
            "never_emitted_by_design": self.never_emitted_by_design,
            "metadata_key_types": dict(self.metadata_key_types),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RuleCatalogEntry":
        return cls(
            rule=str(data.get("rule", "")),
            index=int(data.get("index", 0)),
            category=str(data.get("category", "")),
            description=str(data.get("description", "")),
            allowed_metadata_keys=tuple(data.get("allowed_metadata_keys") or ()),
            emitted_by=tuple(data.get("emitted_by") or ()),
            never_emitted_by_design=bool(data.get("never_emitted_by_design", False)),
            metadata_key_types=dict(data.get("metadata_key_types") or {}),
        )


@dataclass
class RuleResult:
    flags: List[np.ndarray]
    haraka_overrides: Dict[int, HarakaState] = field(default_factory=dict)
    cross_stop: Dict[int, frozenset] = field(default_factory=dict)
    cross_start: Dict[int, frozenset] = field(default_factory=dict)
    stop_restore_haraka: Dict[int, str] = field(default_factory=dict)
    start_restore_haraka: Dict[int, str] = field(default_factory=dict)
    optional_faces: Dict[int, List[dict]] = field(default_factory=dict)
    rule_metadata: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    letter_identity: List[str] = field(default_factory=list)
    next_cross_start: frozenset = field(default_factory=frozenset)
    next_haraka_overrides: Dict[int, HarakaState] = field(default_factory=dict)
    trace: Optional[TraceDocument] = None
    engine_info: Optional[EngineInfo] = None
    # Additive: per-token sifat bit overrides (only isti'la mutable) and the
    # compiled on_stop/on_start action tables for the secondary engine.
    sifat_bits: Dict[int, Dict[str, int]] = field(default_factory=dict)
    action_tables: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "HarakaState",
    "Token",
    "Word",
    "EffectiveAyah",
    "CrossAyahCarry",
    "AyahContext",
    "EngineInfo",
    "TraceEvent",
    "TraceDocument",
    "OptionalFace",
    "RuleCatalogEntry",
    "RuleResult",
]
