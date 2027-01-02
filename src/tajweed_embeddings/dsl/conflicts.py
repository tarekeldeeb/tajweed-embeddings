"""Exclusive-group / priority / override resolution (architecture §3.6)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class ExclusiveGroupSpec:
    name: str
    priority_order: Tuple[str, ...] = ()
    priorities: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SuppressedMatch:
    rule_id: str
    suppressed_by: str
    reason: str = "exclusive_group"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "suppressed_by": self.suppressed_by,
            "reason": self.reason,
        }


@dataclass
class Resolution:
    winners: List[Any] = field(default_factory=list)
    suppressed: List[SuppressedMatch] = field(default_factory=list)


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _sort_key(candidate: Any) -> Tuple[int, str]:
    return (-int(_attr(candidate, "priority", 0) or 0), str(_attr(candidate, "id", "")))


def _overrides(candidate: Any) -> Set[str]:
    vals = _attr(candidate, "overrides", ()) or ()
    return {str(v) for v in vals}


def _group_specs_from_stage(stage_spec: Any) -> Dict[str, ExclusiveGroupSpec]:
    if stage_spec is None:
        return {}
    raw_groups = None
    if isinstance(stage_spec, Mapping):
        raw_groups = stage_spec.get("exclusive_group_specs") or stage_spec.get("groups")
        if raw_groups is None:
            raw = stage_spec.get("exclusive_groups")
            if isinstance(raw, Mapping):
                raw_groups = raw
            else:
                raw_groups = {}
    groups: Dict[str, ExclusiveGroupSpec] = {}
    if isinstance(raw_groups, Mapping):
        for name, spec in raw_groups.items():
            if isinstance(spec, ExclusiveGroupSpec):
                groups[str(name)] = spec
            elif isinstance(spec, Mapping):
                groups[str(name)] = ExclusiveGroupSpec(
                    name=str(name),
                    priority_order=tuple(spec.get("priority_order") or ()),
                    priorities=dict(spec.get("priorities") or {}),
                )
            else:
                groups[str(name)] = ExclusiveGroupSpec(name=str(name))
    return groups


def resolve_stage(
    candidates: Sequence[Any],
    stage_spec: Any = None,
) -> Resolution:
    """Resolve matched candidates into winners + suppressed conflicts.

    * Within an exclusive group the highest ``priority`` wins; equal-priority
      ties are broken only when a tied rule declares ``overrides`` for the
      other (compile-time L-09 enforces this).
    * ``overrides`` also suppresses matched rules across groups in the stage.
    * Deterministic application order: ``(priority desc, id asc)``.
    """
    cands = list(candidates or [])
    if not cands:
        return Resolution([], [])

    groups = _group_specs_from_stage(stage_spec)
    suppressed: List[SuppressedMatch] = []
    winners: List[Any] = []

    grouped: Dict[str, List[Any]] = {}
    ungrouped: List[Any] = []
    for c in cands:
        g = _attr(c, "exclusive_group", None)
        if g:
            grouped.setdefault(str(g), []).append(c)
        else:
            ungrouped.append(c)

    for gname, members in sorted(grouped.items()):
        ordered = sorted(members, key=_sort_key)
        top = ordered[0]
        top_prio = int(_attr(top, "priority", 0) or 0)
        tied = [c for c in ordered if int(_attr(c, "priority", 0) or 0) == top_prio]
        if len(tied) > 1:
            # A rule in the tie that declares overrides for the other wins.
            for c in sorted(tied, key=lambda x: str(_attr(x, "id", ""))):
                others = {str(_attr(o, "id", "")) for o in tied if o is not c}
                if others and others <= _overrides(c):
                    top = c
                    break
            else:
                top = sorted(tied, key=lambda x: str(_attr(x, "id", "")))[0]
        winners.append(top)
        winner_id = str(_attr(top, "id", ""))
        for c in ordered:
            if c is top:
                continue
            suppressed.append(
                SuppressedMatch(
                    rule_id=str(_attr(c, "id", "")),
                    suppressed_by=winner_id,
                    reason="exclusive_group",
                )
            )
    winners.extend(ungrouped)

    # Cross-group / same-stage declared `overrides` suppression.
    winners_sorted = sorted(winners, key=_sort_key)
    active: Dict[str, Any] = {str(_attr(c, "id", "")): c for c in winners_sorted}
    removed: Dict[str, SuppressedMatch] = {}
    for c in winners_sorted:
        cid = str(_attr(c, "id", ""))
        if cid in removed:
            continue
        for rid in sorted(_overrides(c)):
            if rid == cid or rid not in active or rid in removed:
                continue
            removed[rid] = SuppressedMatch(rule_id=rid, suppressed_by=cid, reason="overrides")

    final_winners = [c for c in winners_sorted if str(_attr(c, "id", "")) not in removed]
    suppressed.extend(removed.values())
    suppressed.sort(key=lambda s: (s.rule_id, s.suppressed_by))
    return Resolution(winners=final_winners, suppressed=suppressed)


__all__ = ["ExclusiveGroupSpec", "SuppressedMatch", "Resolution", "resolve_stage"]
