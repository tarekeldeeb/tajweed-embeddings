"""Trace collection, serialization and validation (``tajweed-trace/1``)."""
from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .types import TraceDocument, TraceEvent

TRACE_LEVELS = ("summary", "matched", "full")


def normalize_trace_level(trace: Any) -> Optional[str]:
    """Normalize the public ``trace`` argument to a level or ``None``."""
    if trace is None or trace is False:
        return None
    if trace is True:
        return "matched"
    if isinstance(trace, str):
        val = trace.strip().lower()
        if val in ("", "false", "none", "off"):
            return None
        if val in ("true", "on", "matched", "summary", "full"):
            return "matched" if val in ("true", "on") else val
        raise ValueError(f"unknown trace level {trace!r} (expected matched/full/summary)")
    raise ValueError(f"invalid trace argument {trace!r}")


class TraceCollector:
    """Records TraceEvents during a RuleEngine.apply call."""

    def __init__(
        self,
        level: Any = None,
        *,
        stage_order: Optional[Mapping[str, int]] = None,
        engine_info: Optional[Mapping[str, Any]] = None,
    ):
        self.level = normalize_trace_level(level)
        self.stage_order: Dict[str, int] = dict(stage_order or {})
        self.engine_info: Dict[str, Any] = dict(engine_info or {})
        self.events: List[TraceEvent] = []
        self.rules_evaluated = 0
        self.matched_count = 0
        self.suppressed_count = 0
        self.tokens: List[Dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return self.level is not None

    @property
    def full(self) -> bool:
        return self.level == "full"

    def record(self, event: TraceEvent) -> None:
        if not self.enabled:
            return
        if self.level in ("matched", "summary") and not event.matched and not event.suppressed_by:
            # matched/summary levels only record matched or suppressed events
            return
        self.events.append(event)
        if event.suppressed_by:
            self.suppressed_count += 1
        elif event.matched:
            self.matched_count += 1

    def note_evaluated(self, n: int = 1) -> None:
        self.rules_evaluated += int(n)

    def set_tokens(self, token_dicts: Iterable[Mapping[str, Any]]) -> None:
        self.tokens = [dict(t) for t in token_dicts]

    def _sorted_events(self) -> List[TraceEvent]:
        return sorted(
            self.events,
            key=lambda e: (
                int(self.stage_order.get(e.stage, e.order)),
                int(e.token_idx),
                str(e.rule_id),
            ),
        )

    def document(
        self,
        *,
        sura: int,
        ayah: int,
        result_dict: Mapping[str, Any],
        engine_info: Optional[Mapping[str, Any]] = None,
        n_tokens: int = 0,
    ) -> TraceDocument:
        events = self._sorted_events()
        if self.level == "full":
            # full level retains failed candidate evaluations too
            pass
        summary = {
            "tokens": int(n_tokens),
            "rules_evaluated": int(self.rules_evaluated),
            "matched": sum(1 for e in events if e.matched and not e.suppressed_by),
            "suppressed": sum(1 for e in events if e.suppressed_by),
        }
        return TraceDocument(
            schema="tajweed-trace/1",
            engine_info=copy.deepcopy(dict(engine_info or self.engine_info)),
            sura=int(sura),
            ayah=int(ayah),
            level=self.level or "matched",
            tokens=[dict(t) for t in self.tokens],
            events=events,
            result=copy.deepcopy(dict(result_dict)),
            summary=summary,
        )


def trace_to_dict(doc: Any) -> Dict[str, Any]:
    if isinstance(doc, TraceDocument):
        return doc.to_dict()
    if isinstance(doc, Mapping):
        return copy.deepcopy(dict(doc))
    raise TypeError(f"unsupported trace document type {type(doc).__name__}")


def validate_trace(doc: Any) -> List[str]:
    """Validate a trace document; return error strings (empty = valid)."""
    data = trace_to_dict(doc) if not isinstance(doc, Mapping) else copy.deepcopy(dict(doc))
    errors: List[str] = []
    try:
        from ..dsl.schema import validate_document

        schema_errors = validate_document(data, "tajweed-trace/1")
        # If the JSON schema files are unavailable (installed wheel without
        # rules/), fall back to the structural checks below.
        if schema_errors and "no rules/schema loaded" not in schema_errors[0]:
            errors.extend(schema_errors)
    except Exception:
        pass
    if data.get("schema") != "tajweed-trace/1":
        errors.append("trace: schema must be 'tajweed-trace/1'")
    if data.get("level") not in TRACE_LEVELS:
        errors.append(f"trace: invalid level {data.get('level')!r}")
    for key in ("engine_info", "sura", "ayah", "tokens", "events", "result", "summary"):
        if key not in data:
            errors.append(f"trace: missing {key!r}")
    events = data.get("events") or []
    if not isinstance(events, list):
        errors.append("trace: events must be a list")
    else:
        order = data.get("engine_info", {})
        prev_key = None
        for i, ev in enumerate(events):
            if not isinstance(ev, Mapping):
                errors.append(f"trace.events[{i}]: must be a mapping")
                continue
            for req in ("stage", "order", "rule_id", "token_idx", "matched"):
                if req not in ev:
                    errors.append(f"trace.events[{i}]: missing {req!r}")
            key = (int(ev.get("order", 0)), int(ev.get("token_idx", 0)), str(ev.get("rule_id", "")))
            if prev_key is not None and key < prev_key:
                errors.append("trace.events: events are not sorted by (stage order, token_idx, rule_id)")
            prev_key = key
    return errors


__all__ = [
    "TRACE_LEVELS",
    "normalize_trace_level",
    "TraceCollector",
    "trace_to_dict",
    "validate_trace",
]
