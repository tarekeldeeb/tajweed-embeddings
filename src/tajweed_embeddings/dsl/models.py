"""Typed models for the v3 rule DSL documents and compiled artefacts.

Every model carries a ``raw``/``to_dict()`` canonical dict representation so
compilation, hashing and trace output stay deterministic and round-trippable.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from .schema import (
    FIXTURE_SCHEMA_VERSION,
    PROFILE_COMPILED_SCHEMA_VERSION,
    RULEPACK_SCHEMA_VERSION,
    SCHEMA_VERSION,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
TARGET_NAMES = {"source", "next_pronounced", "prev_pronounced", "span"}
VALUE_EXPR_KEYS = {
    "from_hint",
    "from_profile",
    "from_token",
    "from_next_pronounced",
    "from_prev_pronounced",
}


def _is_target_like(value: Any) -> bool:
    if isinstance(value, str):
        return value in TARGET_NAMES
    if isinstance(value, Mapping):
        return set(value) <= {"offset", "stream"} and bool(value)
    return False


def _deep(value: Any) -> Any:
    return copy.deepcopy(value)


class _MappingMixin:
    """Read-only mapping access over the model's raw dict."""

    raw: Dict[str, Any]

    def _raw(self) -> Dict[str, Any]:
        return self.raw

    def __getitem__(self, key: str) -> Any:
        return self._raw()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._raw().get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._raw()

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw())

    def keys(self):
        return self._raw().keys()

    def items(self):
        return self._raw().items()

    def values(self):
        return self._raw().values()

    def __len__(self) -> int:
        return len(self._raw())


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReviewStatus:
    status: str = "unreviewed"
    reviewer: Optional[str] = None
    date: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Any) -> "ReviewStatus":
        if isinstance(data, ReviewStatus):
            return data
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            status=str(data.get("status", "unreviewed")),
            reviewer=data.get("reviewer"),
            date=data.get("date"),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"status": self.status}
        if self.reviewer is not None:
            out["reviewer"] = self.reviewer
        if self.date is not None:
            out["date"] = self.date
        return out


@dataclass(frozen=True)
class Provenance:
    citations: List[str] = field(default_factory=list)
    confidence: str = "low"
    review: ReviewStatus = field(default_factory=ReviewStatus)
    source_data: List[str] = field(default_factory=list)
    layer: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Any) -> "Provenance":
        if isinstance(data, Provenance):
            return data
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            citations=list(data.get("citations") or []),
            confidence=str(data.get("confidence", "low")),
            review=ReviewStatus.from_dict(data.get("review")),
            source_data=list(data.get("source_data") or []),
            layer=data.get("layer"),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "citations": list(self.citations),
            "confidence": self.confidence,
            "review": self.review.to_dict(),
        }
        if self.source_data:
            out["source_data"] = list(self.source_data)
        if self.layer is not None:
            out["layer"] = self.layer
        return out


# ---------------------------------------------------------------------------
# Predicate AST
# ---------------------------------------------------------------------------
COMBINATORS = ("all", "any", "not", "one_of")


@dataclass(frozen=True)
class PredicateNode:
    """A node of the predicate AST: combinator or leaf ``{name: arg}``."""

    raw: Mapping[str, Any]

    @classmethod
    def from_dict(cls, data: Any) -> "PredicateNode":
        if isinstance(data, PredicateNode):
            return data
        if data is None:
            return cls(raw={})
        if not isinstance(data, Mapping):
            raise TypeError(f"predicate node must be a mapping, got {type(data).__name__}")
        return cls(raw=_deep(dict(data)))

    @classmethod
    def leaf(cls, name: str, arg: Any = True) -> "PredicateNode":
        return cls(raw={name: _deep(arg)})

    @property
    def kind(self) -> str:
        if not self.raw:
            return "leaf"
        key = next(iter(self.raw))
        if key in COMBINATORS:
            return key
        return "leaf"

    @property
    def name(self) -> Optional[str]:
        if self.kind != "leaf" or not self.raw:
            return None
        return next(iter(self.raw))

    @property
    def arg(self) -> Any:
        if self.kind != "leaf" or not self.raw:
            return None
        return self.raw[next(iter(self.raw))]

    @property
    def children(self) -> Tuple["PredicateNode", ...]:
        kind = self.kind
        if kind in ("all", "any", "one_of"):
            val = self.raw.get(kind)
            if not isinstance(val, list):
                return ()
            return tuple(PredicateNode.from_dict(x) for x in val)
        if kind == "not":
            val = self.raw.get("not")
            if not isinstance(val, Mapping):
                return ()
            return (PredicateNode.from_dict(val),)
        return ()

    def iter_leaves(self) -> Iterator[Tuple[str, Any]]:
        if self.kind == "leaf":
            if self.raw:
                name = next(iter(self.raw))
                yield name, self.raw[name]
            return
        for child in self.children:
            yield from child.iter_leaves()

    def to_dict(self) -> Dict[str, Any]:
        return _deep(dict(self.raw))


# ---------------------------------------------------------------------------
# Effect
# ---------------------------------------------------------------------------
_FLAG_OPS = {
    "set_flag",
    "clear_flag",
    "cross_stop",
    "cross_start",
    "next_cross_start",
}
_VALUE_OPS = {
    "stop_restore_haraka",
    "start_restore_haraka",
    "next_haraka_override",
    "haraka_override",
}


@dataclass(frozen=True)
class Effect:
    op: str
    arg: Any = None
    target: Any = "source"

    @classmethod
    def from_dict(cls, data: Any) -> "Effect":
        if isinstance(data, Effect):
            return data
        if not isinstance(data, Mapping) or not data:
            raise ValueError(f"effect must be a non-empty mapping, got {data!r}")
        if "op" in data:
            op = str(data["op"])
            target = data.get("target", "source")
            if "arg" in data:
                return cls(op=op, arg=_deep(data.get("arg")), target=_deep(target))
            payload = {
                k: v for k, v in data.items() if k not in ("op", "target")
            }
            arg = _payload_to_arg(op, payload)
            return cls(op=op, arg=_deep(arg), target=_deep(target))
        if len(data) != 1:
            raise ValueError(f"effect shorthand must be a single-key mapping: {data!r}")
        op, raw_arg = next(iter(data.items()))
        op = str(op)
        target: Any = "source"
        arg: Any = raw_arg
        if op in ("on_stop", "on_start"):
            arg = _deep(raw_arg)
        elif op in _FLAG_OPS or op in ("flag_scope", "set_letter"):
            arg = _deep(raw_arg)
        elif op == "haraka_override":
            if isinstance(raw_arg, Mapping):
                if "value" in raw_arg:
                    arg = _deep(raw_arg.get("value"))
                    target = raw_arg.get("target", "source")
                elif set(raw_arg) <= VALUE_EXPR_KEYS and raw_arg:
                    arg = _deep(dict(raw_arg))
                elif "target" in raw_arg and _is_target_like(raw_arg.get("target")):
                    arg = None
                    target = raw_arg.get("target")
                else:
                    arg = _deep(dict(raw_arg))
            else:
                arg = raw_arg
        elif op == "add_shadda":
            if isinstance(raw_arg, Mapping):
                target = raw_arg.get("target", "next_pronounced")
                arg = None
            else:
                target = raw_arg or "next_pronounced"
                arg = None
        elif op == "set_sifat_bit":
            if isinstance(raw_arg, Mapping):
                target = raw_arg.get("target", "source")
                arg = {"bit": raw_arg.get("bit"), "value": raw_arg.get("value")}
            else:
                arg = raw_arg
        elif op == "metadata":
            if isinstance(raw_arg, Mapping):
                arg = _deep(dict(raw_arg))
                if "target" in raw_arg and _is_target_like(raw_arg.get("target")):
                    target = arg.pop("target")
            else:
                arg = _deep(raw_arg)
        elif op == "add_optional_face":
            arg = _deep(raw_arg)
            if isinstance(raw_arg, Mapping) and "target" in raw_arg and _is_target_like(raw_arg.get("target")):
                target = raw_arg.get("target")
        elif op == "suppress":
            if isinstance(raw_arg, Mapping):
                target = raw_arg.get("target", "source")
                arg = {
                    "rule_id": raw_arg.get("rule_id"),
                    "mode": raw_arg.get("mode", "block"),
                }
            else:
                arg = {"rule_id": raw_arg, "mode": "block"}
        elif op in _VALUE_OPS:
            if isinstance(raw_arg, Mapping) and "value" in raw_arg:
                arg = _deep(raw_arg.get("value"))
                target = raw_arg.get("target", "source")
            else:
                arg = _deep(raw_arg)
        else:
            arg = _deep(raw_arg)
        return cls(op=op, arg=arg, target=target)

    def to_dict(self) -> Dict[str, Any]:
        return {"op": self.op, "arg": _deep(self.arg), "target": _deep(self.target)}


def _payload_to_arg(op: str, payload: Mapping[str, Any]) -> Any:
    if op in _FLAG_OPS:
        return payload.get("rule", payload.get("flag"))
    if op == "flag_scope":
        return payload.get("scope", payload.get("flag_scope"))
    if op == "haraka_override":
        return payload.get("value", payload.get("haraka_override"))
    if op == "add_shadda":
        return None
    if op == "set_sifat_bit":
        return {"bit": payload.get("bit"), "value": payload.get("value")}
    if op == "metadata":
        if "metadata" in payload and isinstance(payload["metadata"], Mapping):
            return _deep(dict(payload["metadata"]))
        return _deep(dict(payload))
    if op == "add_optional_face":
        return _deep(payload.get("face", payload))
    if op == "suppress":
        return {"rule_id": payload.get("rule_id"), "mode": payload.get("mode", "block")}
    if op in _VALUE_OPS:
        return payload.get("value", payload.get("state", payload.get("haraka")))
    if op in ("on_stop", "on_start"):
        if "actions" in payload:
            return _deep(payload.get("actions"))
        return _deep(dict(payload))
    if op == "set_letter":
        return payload.get("letter", payload.get("glyph"))
    return _deep(dict(payload)) if payload else None


# ---------------------------------------------------------------------------
# Rule document
# ---------------------------------------------------------------------------
@dataclass
class RuleDoc(_MappingMixin):
    schema: str
    rule_set_version: str
    id: str
    stage: str
    rule: Optional[str]
    when: PredicateNode
    effects: Tuple[Effect, ...]
    provenance: Provenance
    priority: int = 0
    exclusive_group: Optional[str] = None
    overrides: Tuple[str, ...] = ()
    flag_scope: Optional[str] = None
    build_only: bool = False
    on_stop: Optional[Dict[str, Any]] = None
    on_start: Optional[Dict[str, Any]] = None
    fixtures: Optional[Dict[str, Any]] = None
    deprecated_in: Optional[str] = None
    replaced_by: Optional[str] = None
    notes: Optional[str] = None
    source_path: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, source_path: Optional[str] = None) -> "RuleDoc":
        if isinstance(data, RuleDoc):
            return data
        if not isinstance(data, Mapping):
            raise TypeError("rule document must be a mapping")
        when = PredicateNode.from_dict(data.get("when", {}))
        effects = tuple(Effect.from_dict(e) for e in (data.get("effects") or ()))
        prov = Provenance.from_dict(data.get("provenance"))
        doc = cls(
            schema=str(data.get("schema", SCHEMA_VERSION)),
            rule_set_version=str(data.get("rule_set_version", "")),
            id=str(data.get("id", "")),
            stage=str(data.get("stage", "")),
            rule=data.get("rule"),
            when=when,
            effects=effects,
            provenance=prov,
            priority=int(data.get("priority", 0) or 0),
            exclusive_group=data.get("exclusive_group"),
            overrides=tuple(data.get("overrides") or ()),
            flag_scope=data.get("flag_scope"),
            build_only=bool(data.get("build_only", False)),
            on_stop=_deep(dict(data["on_stop"])) if isinstance(data.get("on_stop"), Mapping) else None,
            on_start=_deep(dict(data["on_start"])) if isinstance(data.get("on_start"), Mapping) else None,
            fixtures=_deep(dict(data["fixtures"])) if isinstance(data.get("fixtures"), Mapping) else None,
            deprecated_in=data.get("deprecated_in"),
            replaced_by=data.get("replaced_by"),
            notes=data.get("notes"),
            source_path=source_path,
        )
        doc.raw = doc.to_dict()
        return doc

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "rule_set_version": self.rule_set_version,
            "id": self.id,
            "stage": self.stage,
            "rule": self.rule,
            "priority": self.priority,
            "exclusive_group": self.exclusive_group,
            "overrides": list(self.overrides),
            "flag_scope": self.flag_scope,
            "build_only": self.build_only,
            "when": self.when.to_dict(),
            "effects": [e.to_dict() for e in self.effects],
            "on_stop": _deep(self.on_stop) if self.on_stop is not None else None,
            "on_start": _deep(self.on_start) if self.on_start is not None else None,
            "provenance": self.provenance.to_dict(),
            "fixtures": _deep(self.fixtures) if self.fixtures is not None else None,
            "deprecated_in": self.deprecated_in,
            "replaced_by": self.replaced_by,
            "notes": self.notes,
        }

    # -- convenience --------------------------------------------------------
    @property
    def provenance_ref(self) -> str:
        if self.source_path:
            rel = self.source_path.replace("\\", "/")
            marker = "rules/"
            idx = rel.rfind(marker)
            if idx >= 0:
                rel = rel[idx:]
            return f"{rel}#{self.id}"
        return f"#rules#{self.id}"

    def emitted_flags(self) -> List[str]:
        flags: List[str] = []
        for eff in self.effects:
            if eff.op == "set_flag" and isinstance(eff.arg, str):
                flags.append(eff.arg)
            elif eff.op in ("on_stop", "on_start") and isinstance(eff.arg, Mapping):
                for r in eff.arg.get("set_flag", []) or []:
                    if isinstance(r, str):
                        flags.append(r)
        for mapping in (self.on_stop, self.on_start):
            if isinstance(mapping, Mapping):
                for r in mapping.get("set_flag", []) or []:
                    if isinstance(r, str):
                        flags.append(r)
        # preserve order, unique
        seen = set()
        out = []
        for f in flags:
            if f not in seen:
                seen.add(f)
                out.append(f)
        return out

    def action_map(self, action: str) -> Dict[str, Any]:
        """Return the effective on_stop/on_start action dict for this rule."""
        merged: Dict[str, Any] = {}
        for mapping in (self.on_stop, self.on_start):
            pass
        top = self.on_stop if action == "on_stop" else self.on_start
        if isinstance(top, Mapping):
            merged.update(_deep(dict(top)))
        for eff in self.effects:
            if eff.op == action and isinstance(eff.arg, Mapping):
                for k, v in eff.arg.items():
                    if k in ("clear_flag", "clear_metadata") and isinstance(v, list):
                        dest = merged.setdefault(k, [])
                        for item in v:
                            if item not in dest:
                                dest.append(item)
                    elif k == "metadata" and isinstance(v, Mapping):
                        dest = merged.setdefault("metadata", {})
                        dest.update(_deep(dict(v)))
                    else:
                        merged[k] = _deep(v)
        return merged

    def has_flag_scope_effect(self) -> bool:
        return any(e.op == "flag_scope" for e in self.effects)

    def flag_scope_effect_value(self) -> Optional[str]:
        for eff in self.effects:
            if eff.op == "flag_scope" and isinstance(eff.arg, str):
                return eff.arg
        return None


# ---------------------------------------------------------------------------
# Profile documents
# ---------------------------------------------------------------------------
_PROFILE_FIELDS = (
    "schema",
    "profile_version",
    "rule_set_version",
    "layout_version",
    "id",
    "metadata",
    "madd_policy",
    "features",
    "rule_enablement",
    "tables",
    "optional_faces",
    "overlay",
    "supported_rules",
    "rule_confidence",
    "rule_citations",
    "conflicts",
    "deferred_rules",
    "provenance",
    "farsh_overlay_coverage",
)


@dataclass
class ProfileDoc(_MappingMixin):
    schema: str
    profile_version: int
    rule_set_version: str
    layout_version: str
    id: str
    metadata: Dict[str, Any]
    madd_policy: Dict[str, Any]
    features: Dict[str, Any]
    tables: List[str]
    rule_enablement: Optional[Dict[str, Any]] = None
    optional_faces: List[dict] = field(default_factory=list)
    overlay: Optional[str] = None
    supported_rules: Optional[List[str]] = None
    rule_confidence: Dict[str, Any] = field(default_factory=dict)
    rule_citations: Dict[str, Any] = field(default_factory=dict)
    conflicts: List[Any] = field(default_factory=list)
    deferred_rules: List[Any] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    farsh_overlay_coverage: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProfileDoc":
        if isinstance(data, ProfileDoc):
            return data
        raw = _deep(dict(data))
        doc = cls(
            schema=str(data.get("schema", "")),
            profile_version=int(data.get("profile_version", 2) or 2),
            rule_set_version=str(data.get("rule_set_version", "")),
            layout_version=str(data.get("layout_version", "")),
            id=str(data.get("id", "")),
            metadata=dict(data.get("metadata") or {}),
            madd_policy=dict(data.get("madd_policy") or {}),
            features=dict(data.get("features") or {}),
            tables=list(data.get("tables") or []),
            rule_enablement=(
                _deep(dict(data["rule_enablement"]))
                if isinstance(data.get("rule_enablement"), Mapping)
                else None
            ),
            optional_faces=[_deep(x) for x in (data.get("optional_faces") or [])],
            overlay=data.get("overlay"),
            supported_rules=(
                list(data["supported_rules"])
                if isinstance(data.get("supported_rules"), list)
                else None
            ),
            rule_confidence=dict(data.get("rule_confidence") or {}),
            rule_citations=dict(data.get("rule_citations") or {}),
            conflicts=_deep(list(data.get("conflicts") or [])),
            deferred_rules=_deep(list(data.get("deferred_rules") or [])),
            provenance=dict(data.get("provenance") or {}),
            farsh_overlay_coverage=dict(data.get("farsh_overlay_coverage") or {}),
        )
        doc.raw = raw
        return doc

    def to_dict(self) -> Dict[str, Any]:
        return _deep(self.raw) if self.raw else _deep({
            k: getattr(self, k) for k in _PROFILE_FIELDS if hasattr(self, k)
        })


@dataclass
class CompiledProfile(_MappingMixin):
    schema: str
    profile_version: int
    rule_set_version: str
    layout_version: str
    id: str
    metadata: Dict[str, Any]
    madd_policy: Dict[str, Any]
    features: Dict[str, Any]
    tables: List[str]
    enabled_rule_ids: List[str]
    supported_rules: List[str]
    resolved_tables: Dict[str, Any]
    hash: str
    rule_enablement: Optional[Dict[str, Any]] = None
    optional_faces: List[dict] = field(default_factory=list)
    overlay: Optional[str] = None
    overlay_ref: Optional[str] = None
    overlay_hash: Optional[str] = None
    rule_confidence: Dict[str, Any] = field(default_factory=dict)
    rule_citations: Dict[str, Any] = field(default_factory=dict)
    conflicts: List[Any] = field(default_factory=list)
    deferred_rules: List[Any] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    farsh_overlay_coverage: Dict[str, Any] = field(default_factory=dict)
    source_hash: Optional[str] = None
    notes: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompiledProfile":
        if isinstance(data, CompiledProfile):
            return data
        raw = _deep(dict(data))
        doc = cls(
            schema=str(data.get("schema", PROFILE_COMPILED_SCHEMA_VERSION)),
            profile_version=int(data.get("profile_version", 2) or 2),
            rule_set_version=str(data.get("rule_set_version", "")),
            layout_version=str(data.get("layout_version", "")),
            id=str(data.get("id", "")),
            metadata=dict(data.get("metadata") or {}),
            madd_policy=dict(data.get("madd_policy") or {}),
            features=dict(data.get("features") or {}),
            tables=list(data.get("tables") or []),
            enabled_rule_ids=list(data.get("enabled_rule_ids") or []),
            supported_rules=list(data.get("supported_rules") or []),
            resolved_tables=dict(data.get("resolved_tables") or {}),
            hash=str(data.get("hash", "")),
            rule_enablement=(
                _deep(dict(data["rule_enablement"]))
                if isinstance(data.get("rule_enablement"), Mapping)
                else None
            ),
            optional_faces=[_deep(x) for x in (data.get("optional_faces") or [])],
            overlay=data.get("overlay"),
            overlay_ref=data.get("overlay_ref"),
            overlay_hash=data.get("overlay_hash"),
            rule_confidence=dict(data.get("rule_confidence") or {}),
            rule_citations=dict(data.get("rule_citations") or {}),
            conflicts=_deep(list(data.get("conflicts") or [])),
            deferred_rules=_deep(list(data.get("deferred_rules") or [])),
            provenance=dict(data.get("provenance") or {}),
            farsh_overlay_coverage=dict(data.get("farsh_overlay_coverage") or {}),
            source_hash=data.get("source_hash"),
            notes=data.get("notes"),
        )
        doc.raw = raw
        return doc

    def to_dict(self) -> Dict[str, Any]:
        return _deep(self.raw) if self.raw else {
            "schema": self.schema,
            "profile_version": self.profile_version,
            "rule_set_version": self.rule_set_version,
            "layout_version": self.layout_version,
            "id": self.id,
            "metadata": _deep(self.metadata),
            "madd_policy": _deep(self.madd_policy),
            "features": _deep(self.features),
            "tables": list(self.tables),
            "resolved_tables": _deep(self.resolved_tables),
            "enabled_rule_ids": list(self.enabled_rule_ids),
            "supported_rules": list(self.supported_rules),
            "optional_faces": _deep(self.optional_faces),
            "overlay": self.overlay,
            "hash": self.hash,
        }


# ---------------------------------------------------------------------------
# Tables / overlays / fixtures
# ---------------------------------------------------------------------------
@dataclass
class TableDoc(_MappingMixin):
    schema: str
    id: str
    kind: str
    data: Dict[str, Any]
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TableDoc":
        if isinstance(data, TableDoc):
            return data
        raw = _deep(dict(data))
        data_part = {
            k: _deep(v)
            for k, v in data.items()
            if k not in ("schema", "id", "kind")
        }
        doc = cls(
            schema=str(data.get("schema", "")),
            id=str(data.get("id", "")),
            kind=str(data.get("kind", "")),
            data=data_part,
        )
        doc.raw = raw
        return doc

    @property
    def body(self) -> Dict[str, Any]:
        return self.data

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema": self.schema,
            "id": self.id,
            "kind": self.kind,
        }
        out.update(_deep(self.data))
        return out


@dataclass
class OverlayDoc(_MappingMixin):
    schema: str
    id: str
    base: str
    profile_ref: Optional[str] = None
    word_ops: List[dict] = field(default_factory=list)
    delete_tokens: List[dict] = field(default_factory=list)
    rule_ops: List[dict] = field(default_factory=list)
    optional_faces: List[dict] = field(default_factory=list)
    conflicts: List[Any] = field(default_factory=list)
    limitations: List[Any] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OverlayDoc":
        if isinstance(data, OverlayDoc):
            return data
        raw = _deep(dict(data))
        doc = cls(
            schema=str(data.get("schema", "")),
            id=str(data.get("id", "")),
            base=str(data.get("base", "")),
            profile_ref=data.get("profile_ref"),
            word_ops=_deep(list(data.get("word_ops") or [])),
            delete_tokens=_deep(list(data.get("delete_tokens") or [])),
            rule_ops=_deep(list(data.get("rule_ops") or [])),
            optional_faces=_deep(list(data.get("optional_faces") or [])),
            conflicts=_deep(list(data.get("conflicts") or [])),
            limitations=_deep(list(data.get("limitations") or [])),
        )
        doc.raw = raw
        return doc

    def to_dict(self) -> Dict[str, Any]:
        return _deep(self.raw) if self.raw else {
            "schema": self.schema,
            "id": self.id,
            "base": self.base,
            "profile_ref": self.profile_ref,
            "word_ops": _deep(self.word_ops),
            "delete_tokens": _deep(self.delete_tokens),
            "rule_ops": _deep(self.rule_ops),
            "optional_faces": _deep(self.optional_faces),
            "conflicts": _deep(self.conflicts),
            "limitations": _deep(self.limitations),
        }


FIXTURE_LOCATOR_KEYS = (
    "sura",
    "ayah",
    "word_index",
    "word_key",
    "word_occurrence",
    "last_word",
    "letter_offset",
    "letter",
    "last_letter",
    "letter_index",
    "text",
)
FLAT_EXPECT_MAP = {
    "expect_flags": "flags",
    "expect_no_flags": "no_flags",
    "expect_haraka": "haraka",
    "expect_metadata": "metadata",
    "expect_cross_stop": "cross_stop",
    "expect_cross_start": "cross_start",
    "expect_cross_start_map": "cross_start_map",
    "expect_faces": "faces",
    "expect_letter": "letter",
    "expect_stop_restore_haraka": "stop_restore_haraka",
    "expect_start_restore_haraka": "start_restore_haraka",
}


def normalize_fixture_dict(
    raw: Mapping[str, Any],
    *,
    default_rule_id: Optional[str] = None,
    default_id: Optional[str] = None,
    source_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize a nested (arch §3.11) or flat (arch §3.2 inline) fixture."""
    data = dict(raw)
    rule_id = data.get("rule_id") or default_rule_id
    fid = data.get("id") or default_id or ""
    locator: Dict[str, Any] = _deep(dict(data.get("locator") or {}))
    for key in FIXTURE_LOCATOR_KEYS:
        if key in data and key not in locator:
            locator[key] = _deep(data[key])
    expect: Dict[str, Any] = _deep(dict(data.get("expect") or {}))
    for flat_key, exp_key in FLAT_EXPECT_MAP.items():
        if flat_key in data and exp_key not in expect:
            expect[exp_key] = _deep(data[flat_key])
    if isinstance(locator.get("word_key"), str):
        from ..kernel.keys import lex_key as _lk

        locator["word_key"] = _lk(locator["word_key"])
    expect_disabled = data.get("expect_disabled", expect.get("disabled", False))
    out = {
        "schema": FIXTURE_SCHEMA_VERSION,
        "id": str(fid),
        "rule_id": str(rule_id) if rule_id is not None else "",
        "riwayat": _deep(data.get("riwayat", "all")),
        "locator": locator,
        "expect": expect,
        "expect_disabled": bool(expect_disabled),
    }
    if data.get("description") is not None:
        out["description"] = data["description"]
    if data.get("source") is not None:
        out["source"] = data["source"]
    if source_path is not None:
        out["_source_path"] = source_path
    return out


@dataclass
class FixtureDoc(_MappingMixin):
    schema: str
    id: str
    rule_id: str
    riwayat: Any
    locator: Dict[str, Any]
    expect: Dict[str, Any]
    expect_disabled: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        default_rule_id: Optional[str] = None,
        default_id: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> "FixtureDoc":
        if isinstance(data, FixtureDoc):
            return data
        norm = normalize_fixture_dict(
            data,
            default_rule_id=default_rule_id,
            default_id=default_id,
            source_path=source_path,
        )
        doc = cls(
            schema=norm["schema"],
            id=norm["id"],
            rule_id=norm["rule_id"],
            riwayat=norm["riwayat"],
            locator=norm["locator"],
            expect=norm["expect"],
            expect_disabled=norm["expect_disabled"],
            raw=norm,
        )
        return doc

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": self.schema,
            "id": self.id,
            "rule_id": self.rule_id,
            "riwayat": _deep(self.riwayat),
            "locator": _deep(self.locator),
            "expect": _deep(self.expect),
            "expect_disabled": self.expect_disabled,
        }
        for extra in ("description", "source"):
            if extra in self.raw:
                out[extra] = _deep(self.raw[extra])
        return out


# ---------------------------------------------------------------------------
# Compiled rulepack
# ---------------------------------------------------------------------------
@dataclass
class CompiledRulePack(_MappingMixin):
    schema: str
    rule_set_version: str
    schema_version: str
    engine_version: str
    compiler_version: str
    layout_version: str
    stages: List[Dict[str, Any]]
    exclusive_groups: Dict[str, Any]
    rules: List[RuleDoc]
    predicate_index: Dict[str, Any]
    rule_index: Dict[str, int]
    catalog: Dict[str, Any]
    action_tables: Dict[str, Any]
    sha256: str
    provenance_digest: str = ""
    source_hashes: Dict[str, Any] = field(default_factory=dict)
    provenance_refs: Dict[str, str] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)
    _by_id: Optional[Dict[str, RuleDoc]] = field(default=None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompiledRulePack":
        if isinstance(data, CompiledRulePack):
            return data
        raw = _deep(dict(data))
        rules = [RuleDoc.from_dict(r) for r in (data.get("rules") or [])]
        pack = cls(
            schema=str(data.get("schema", RULEPACK_SCHEMA_VERSION)),
            rule_set_version=str(data.get("rule_set_version", "")),
            schema_version=str(data.get("schema_version", "")),
            engine_version=str(data.get("engine_version", "")),
            compiler_version=str(data.get("compiler_version", "")),
            layout_version=str(data.get("layout_version", "")),
            stages=_deep(list(data.get("stages") or [])),
            exclusive_groups=_deep(dict(data.get("exclusive_groups") or {})),
            rules=rules,
            predicate_index=_deep(dict(data.get("predicate_index") or {})),
            rule_index={str(k): int(v) for k, v in (data.get("rule_index") or {}).items()},
            catalog=_deep(dict(data.get("catalog") or {})),
            action_tables=_deep(dict(data.get("action_tables") or {})),
            sha256=str(data.get("sha256", "")),
            provenance_digest=str(data.get("provenance_digest", "")),
            source_hashes=_deep(dict(data.get("source_hashes") or {})),
            provenance_refs=dict(data.get("provenance_refs") or {}),
        )
        pack.raw = raw
        return pack

    # -- convenience --------------------------------------------------------
    @property
    def by_id(self) -> Dict[str, RuleDoc]:
        if self._by_id is None:
            self._by_id = {r.id: r for r in self.rules}
        return self._by_id

    def rule(self, rule_id: str) -> RuleDoc:
        return self.by_id[rule_id]

    @property
    def stage_order(self) -> Dict[str, int]:
        return {str(s.get("id")): int(s.get("order", i)) for i, s in enumerate(self.stages)}

    @property
    def stage_by_id(self) -> Dict[str, Dict[str, Any]]:
        return {str(s.get("id")): s for s in self.stages}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "rule_set_version": self.rule_set_version,
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "compiler_version": self.compiler_version,
            "layout_version": self.layout_version,
            "stages": _deep(self.stages),
            "exclusive_groups": _deep(self.exclusive_groups),
            "rules": [r.to_dict() for r in self.rules],
            "predicate_index": _deep(self.predicate_index),
            "rule_index": dict(self.rule_index),
            "catalog": _deep(self.catalog),
            "action_tables": _deep(self.action_tables),
            "provenance_digest": self.provenance_digest,
            "source_hashes": _deep(self.source_hashes),
            "provenance_refs": dict(self.provenance_refs),
            "sha256": self.sha256,
        }


__all__ = [
    "ReviewStatus",
    "Provenance",
    "PredicateNode",
    "Effect",
    "RuleDoc",
    "ProfileDoc",
    "CompiledProfile",
    "TableDoc",
    "OverlayDoc",
    "FixtureDoc",
    "CompiledRulePack",
    "normalize_fixture_dict",
    "FIXTURE_LOCATOR_KEYS",
    "FLAT_EXPECT_MAP",
    "COMBINATORS",
    "VALUE_EXPR_KEYS",
]
