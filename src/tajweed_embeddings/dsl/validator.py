"""Structural + semantic validation and lint rules L-01..L-22."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..kernel.keys import lex_key
from ..kernel.layout import EXTENDED_RULE_NAMES, LAYOUT_V3, LAYOUT_VERSION_V3, LayoutSpec
from .effects import (
    GLOBAL_METADATA_KEYS,
    HARAKA_STATES,
    validate_action_map,
    validate_effect_shape,
)
from .models import (
    CompiledProfile,
    CompiledRulePack,
    Effect,
    FixtureDoc,
    OverlayDoc,
    ProfileDoc,
    RuleDoc,
    TableDoc,
)
from .predicates import (
    PREDICATES,
    SELECTOR_KEYS,
    SELECTOR_PREDICATES,
    validate_when,
)
from .rule_catalog import (
    VECTOR_RULES,
    allowed_metadata_keys,
    default_catalog,
    load_catalog,
    metadata_key_types,
)
from .schema import (
    FIXTURE_SCHEMA_VERSION,
    HINTS_VERSION,
    LAYOUT_VERSION_V3 as _LAYOUT_VERSION_V3,
    MANIFEST_SCHEMA_VERSION,
    OVERLAY_COMPILED_SCHEMA_VERSION,
    OVERLAY_SOURCE_SCHEMA_VERSION,
    PROFILE_COMPILED_SCHEMA_VERSION,
    PROFILE_SCHEMA_VERSION,
    RULE_SET_VERSION,
    RULEPACK_SCHEMA_VERSION,
    SCHEMA_VERSION,
    STAGES_SCHEMA_VERSION,
    TABLE_SCHEMA_VERSION,
    validate_document,
)

FROZEN_STAGE_IDS = (
    "hints",
    "hamza_transforms",
    "muqattaat",
    "madd_classification",
    "core_consonants",
    "idgham_detectors",
    "profile_usul",
    "overlay_ops",
    "optional_faces",
    "secondary_stop",
    "secondary_start",
)

_SKIP_FROM_CATALOG_METADATA = {
    "carrier", "r_imala", "two_hamza_face", "two_word_hamza", "ibdal_kind",
    "silat_kind", "small_seen", "rawm_ishmam", "qalqalah_kind", "madd_kind",
    "naql_role", "ha_sakt", "ghunnah_kind", "farsh_rule", "waqf_hamza",
    "stop_imala_ha_tanith", "sakt_kind", "ishmam_kind", "ha_kinaya_kind",
    "idkhal_count", "ikhfa_target", "iqlab_target", "idgham_target",
    "imala_kind",
}


@dataclass(frozen=True)
class Issue:
    level: str  # "error" | "warning"
    code: str  # "L-01" .. "L-22" (or structural "V-xx")
    message: str
    path: str = ""

    @property
    def is_error(self) -> bool:
        return self.level == "error"

    def __str__(self) -> str:
        loc = f" [{self.path}]" if self.path else ""
        return f"{self.level.upper()} {self.code}{loc}: {self.message}"

    def to_dict(self) -> Dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "path": self.path,
        }


@lru_cache(maxsize=1)
def _default_stages() -> Dict[str, Any]:
    try:
        from .loader import load_stages

        return load_stages()
    except Exception:
        return {
            "schema": STAGES_SCHEMA_VERSION,
            "rule_set_version": RULE_SET_VERSION,
            "stages": [
                {"id": sid, "order": i}
                for i, sid in enumerate(FROZEN_STAGE_IDS)
            ],
            "exclusive_groups": {
                "madd_class": {
                    "priority_order": ["madd_6", "madd_muttasil", "madd_munfasil", "madd_badal", "madd_2"],
                    "priorities": {"madd_6": 100, "madd_muttasil": 90, "madd_munfasil": 80, "madd_badal": 70, "madd_2": 10},
                },
                "nun_tanwin_target": {},
                "mim_sakin_target": {},
            },
            "kernel_defaults": {"on_stop": [], "on_start": []},
        }


def _as_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raw = getattr(obj, "raw", None)
    if isinstance(raw, Mapping):
        return dict(raw)
    return {}


def _to_rule_doc(doc: Any) -> RuleDoc:
    if isinstance(doc, RuleDoc):
        return doc
    return RuleDoc.from_dict(doc)


def _to_profile_doc(doc: Any) -> Any:
    if isinstance(doc, (ProfileDoc, CompiledProfile)):
        return doc
    d = _as_dict(doc)
    if d.get("schema") == PROFILE_COMPILED_SCHEMA_VERSION or "enabled_rule_ids" in d:
        return CompiledProfile.from_dict(d)
    return ProfileDoc.from_dict(d)


def _to_table_doc(doc: Any) -> TableDoc:
    if isinstance(doc, TableDoc):
        return doc
    return TableDoc.from_dict(doc)


def _schema_issues(doc: Any, schema_name: str, code: str = "L-01", path: str = "$") -> List[Issue]:
    return [
        Issue("error", code, err, path)
        for err in validate_document(doc, schema_name)
    ]


# ---------------------------------------------------------------------------
# Rule document validation
# ---------------------------------------------------------------------------
def _rule_metadata_context(catalog: Optional[Mapping[str, Any]], rule_doc: RuleDoc):
    cat = catalog if catalog is not None else load_catalog()
    allowed = allowed_metadata_keys(cat, rule_doc.rule)
    types = metadata_key_types(cat)
    return cat, allowed, types


def _flag_scope_of(rule_doc: RuleDoc) -> Optional[str]:
    if rule_doc.flag_scope:
        return rule_doc.flag_scope
    return rule_doc.flag_scope_effect_value()


def _has_set_flag(rule_doc: RuleDoc) -> bool:
    return bool(rule_doc.emitted_flags())


def validate_rule_doc(
    doc: Any,
    *,
    stages: Optional[Mapping[str, Any]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
    layout: LayoutSpec = LAYOUT_V3,
) -> List[Issue]:
    """Validate one rule document; return error/warning issues."""
    rd = _to_rule_doc(doc)
    st = dict(stages) if stages is not None else _default_stages()
    cat, allowed_meta, meta_types = _rule_metadata_context(catalog, rd)
    issues: List[Issue] = []
    raw = rd.to_dict()
    base_path = rd.source_path or f"rules/{rd.id}"
    issues.extend(_schema_issues(raw, SCHEMA_VERSION, "L-01", base_path))
    if issues:
        # Schema errors are authoritative; still run the SDK-level checks that
        # do not depend on malformed fields.
        pass

    # L-20 version header
    if rd.rule_set_version != RULE_SET_VERSION:
        issues.append(
            Issue("error", "L-20", f"rule_set_version {rd.rule_set_version!r} != {RULE_SET_VERSION!r}", base_path)
        )
    if str(st.get("rule_set_version", RULE_SET_VERSION)) != RULE_SET_VERSION:
        issues.append(Issue("error", "L-20", "stages rule_set_version mismatch", "rules/stages.yaml"))

    # L-07 stage + set_letter gating
    stage_ids = {str(s.get("id")) for s in st.get("stages", [])}
    is_build_doc = rd.build_only or rd.stage == "normalize"
    if rd.stage == "normalize":
        pass
    elif rd.stage not in stage_ids:
        issues.append(Issue("error", "L-07", f"unknown stage {rd.stage!r}", rd.id))

    # L-03 rule + emitted flags exist in layout
    layout_rules = set(layout.rule_names)
    if rd.rule is not None and rd.rule not in layout_rules:
        issues.append(Issue("error", "L-03", f"rule {rd.rule!r} not in layout rule_names", rd.id))
    emitted = rd.emitted_flags()
    for flag in emitted:
        if flag not in layout_rules:
            issues.append(Issue("error", "L-03", f"effect flag {flag!r} not in layout rule_names", rd.id))
    if rd.rule is not None and emitted and rd.rule not in emitted:
        issues.append(
            Issue(
                "error",
                "L-03",
                f"declared rule {rd.rule!r} is not among emitted flags {emitted}",
                rd.id,
            )
        )

    # L-04 provenance
    prov = rd.provenance
    if not prov.citations or not all(isinstance(c, str) and c.strip() for c in prov.citations):
        issues.append(Issue("error", "L-04", "at least one non-empty citation is required", rd.id))
    if prov.confidence not in ("high", "medium", "low"):
        issues.append(Issue("error", "L-04", f"invalid confidence {prov.confidence!r}", rd.id))
    review = prov.review
    if review.status not in ("unreviewed", "ai_drafted", "scholar_reviewed"):
        issues.append(Issue("error", "L-04", f"invalid review status {review.status!r}", rd.id))
    if review.status == "scholar_reviewed":
        if not (review.reviewer and str(review.reviewer).strip()):
            issues.append(Issue("error", "L-04", "scholar_reviewed requires a reviewer", rd.id))
        if not (review.date and str(review.date).strip()):
            issues.append(Issue("error", "L-04", "scholar_reviewed requires a date", rd.id))

    # L-06 / L-07 / L-21 predicates
    for err in validate_when(rd.when.to_dict() if hasattr(rd.when, "to_dict") else rd.when):
        code = (
            "L-21" if "L-21" in err
            else ("L-12" if "L-12" in err else ("L-07" if "set_letter" in err else "L-06"))
        )
        issues.append(Issue("error", code, err, rd.id))

    # Effects
    if not rd.effects:
        issues.append(Issue("error", "L-06", "rule must declare at least one effect", rd.id))
    for i, eff in enumerate(rd.effects):
        for err in validate_effect_shape(eff, allowed_metadata=allowed_meta, metadata_types=meta_types):
            code = "L-11" if "span" in err or "flag_scope" in err else (
                "L-10" if "L-10" in err or "metadata" in err else "L-06"
            )
            issues.append(Issue("error", code, f"effects[{i}]: {err}", rd.id))
        if eff.op == "set_letter" and not is_build_doc:
            issues.append(
                Issue("error", "L-07", "set_letter is only allowed in normalize-stage/build docs", rd.id)
            )
        if eff.op == "flag_scope" and eff.arg == "span":
            issues.append(Issue("error", "L-11", "flag_scope 'span' is not accepted by the v3 rulepack", rd.id))

    # Top-level on_stop / on_start action maps
    for action in ("on_stop", "on_start"):
        top = rd.on_stop if action == "on_stop" else rd.on_start
        if isinstance(top, Mapping):
            for err in validate_action_map(top, action=action, allowed_metadata=allowed_meta):
                code = "L-10" if "L-10" in err or "metadata" in err else "L-06"
                issues.append(Issue("error", code, err, rd.id))

    # L-11 flag_scope required on any rule emitting set_flag
    scope = _flag_scope_of(rd)
    if _has_set_flag(rd):
        if scope is None:
            issues.append(
                Issue("error", "L-11", "flag_scope is required when any set_flag is declared", rd.id)
            )
        elif scope != "source":
            issues.append(
                Issue("error", "L-11", f"v3 rulepack accepts only flag_scope 'source' (got {scope!r})", rd.id)
            )
    elif scope is not None and scope != "source":
        issues.append(Issue("error", "L-11", f"invalid flag_scope {scope!r}", rd.id))
    if rd.flag_scope and rd.flag_scope_effect_value() and rd.flag_scope != rd.flag_scope_effect_value():
        issues.append(Issue("error", "L-11", "conflicting flag_scope values", rd.id))

    # L-09 exclusive group declared
    group = rd.exclusive_group
    if group:
        groups = st.get("exclusive_groups") or {}
        if group not in groups:
            issues.append(Issue("error", "L-09", f"exclusive_group {group!r} not declared in stages.yaml", rd.id))

    # L-18 cross_stop / cross_start require on_stop / on_start actions
    defaults = st.get("kernel_defaults") or {}
    cross_stop_rules = {e.arg for e in rd.effects if e.op == "cross_stop" and isinstance(e.arg, str)}
    cross_start_rules = {e.arg for e in rd.effects if e.op == "cross_start" and isinstance(e.arg, str)}
    if cross_stop_rules:
        act = rd.action_map("on_stop")
        cleared = set(act.get("clear_flag") or [])
        defaults_stop = set(defaults.get("on_stop") or [])
        for r in sorted(cross_stop_rules):
            if r not in cleared and r not in defaults_stop:
                issues.append(
                    Issue("error", "L-18", f"cross_stop {r!r} requires on_stop clear_flag or kernel default", rd.id)
                )
    if cross_start_rules:
        act = rd.action_map("on_start")
        cleared = set(act.get("clear_flag") or [])
        defaults_start = set(defaults.get("on_start") or [])
        for r in sorted(cross_start_rules):
            if r not in cleared and r not in defaults_start:
                issues.append(
                    Issue("error", "L-18", f"cross_start {r!r} requires on_start clear_flag or kernel default", rd.id)
                )

    # Inline fixture structure (presence checked in lint_rulepack)
    if isinstance(rd.fixtures, Mapping):
        for side in ("positive", "negative"):
            entries = rd.fixtures.get(side)
            if entries is None:
                continue
            if not isinstance(entries, list):
                issues.append(Issue("error", "L-05", f"fixtures.{side} must be a list", rd.id))
                continue
            for j, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    issues.append(Issue("error", "L-05", f"fixtures.{side}[{j}] must be a mapping", rd.id))
                    continue
                fdoc = FixtureDoc.from_dict(
                    entry, default_rule_id=rd.id, default_id=f"{rd.id}.{side}.{j}"
                )
                issues.extend(
                    validate_fixture_doc(fdoc, layout=layout, catalog=cat, path_prefix=rd.id)
                )
    return issues


def validate_profile_doc(doc: Any, *, layout: LayoutSpec = LAYOUT_V3) -> List[Issue]:
    pd = _to_profile_doc(doc)
    raw = _as_dict(doc)
    issues: List[Issue] = []
    schema = pd.schema
    base = f"profiles/{getattr(pd, 'id', '?')}"
    if schema == PROFILE_COMPILED_SCHEMA_VERSION:
        issues.extend(_schema_issues(raw, PROFILE_COMPILED_SCHEMA_VERSION, "L-01", base))
    else:
        issues.extend(_schema_issues(raw, PROFILE_SCHEMA_VERSION, "L-01", base))
        if "supported_rules" in raw and raw.get("supported_rules") is not None:
            issues.append(
                Issue(
                    "error",
                    "L-08",
                    "supported_rules is derived at compile and must not be hand-written in the source",
                    base,
                )
            )
    if getattr(pd, "profile_version", 2) != 2:
        issues.append(Issue("error", "L-20", f"profile_version must be 2", base))
    if getattr(pd, "rule_set_version", "") != RULE_SET_VERSION:
        issues.append(Issue("error", "L-20", "profile rule_set_version mismatch", base))
    if getattr(pd, "layout_version", "") != LAYOUT_VERSION_V3:
        issues.append(
            Issue("error", "L-20", f"profile layout_version must be {LAYOUT_VERSION_V3!r}", base)
        )
    madd = getattr(pd, "madd_policy", {}) or {}
    if not isinstance(madd, Mapping):
        issues.append(Issue("error", "L-01", "madd_policy must be a mapping", base))
    else:
        for key, spec in madd.items():
            if not isinstance(spec, Mapping):
                issues.append(Issue("error", "L-01", f"madd_policy.{key} must be a mapping", base))
                continue
            counts = spec.get("counts")
            default = spec.get("default")
            if not isinstance(counts, list) or not all(isinstance(c, int) for c in counts):
                issues.append(Issue("error", "L-01", f"madd_policy.{key}.counts must be a list of ints", base))
            elif default not in counts:
                issues.append(
                    Issue("error", "L-01", f"madd_policy.{key}.default {default!r} not in counts {counts}", base)
                )
    tables = getattr(pd, "tables", []) or []
    if not isinstance(tables, list) or not all(isinstance(t, str) for t in tables):
        issues.append(Issue("error", "L-01", "tables must be a list of table ids", base))
    elif len(set(tables)) != len(tables):
        issues.append(Issue("error", "L-08", "duplicate table ids in profile.tables", base))
    en = getattr(pd, "rule_enablement", None)
    if en is not None and not isinstance(en, Mapping):
        issues.append(Issue("error", "L-01", "rule_enablement must be a mapping", base))
    elif isinstance(en, Mapping):
        if set(en) - {"default", "enable", "disable", "table_overrides"}:
            issues.append(Issue("error", "L-06", f"unknown rule_enablement keys: {sorted(set(en) - {'default', 'enable', 'disable', 'table_overrides'})}", base))
        for key in ("enable", "disable"):
            if key in en and (
                not isinstance(en[key], list) or not all(isinstance(x, str) for x in en[key])
            ):
                issues.append(Issue("error", "L-01", f"rule_enablement.{key} must be a list of rule ids", base))
    faces = getattr(pd, "optional_faces", []) or []
    for i, entry in enumerate(faces):
        issues.extend(
            validate_optional_face_entry(entry, layout=layout, path=f"{base}.optional_faces[{i}]")
        )
    return issues


def validate_table_doc(
    doc: Any,
    *,
    layout: LayoutSpec = LAYOUT_V3,
    catalog: Optional[Mapping[str, Any]] = None,
) -> List[Issue]:
    td = _to_table_doc(doc)
    raw = td.raw
    issues: List[Issue] = []
    base = f"tables/{td.id or '?'}"
    issues.extend(_schema_issues(raw, TABLE_SCHEMA_VERSION, "L-01", base))
    if td.id and not isinstance(td.id, str):
        issues.append(Issue("error", "L-01", "table id must be a string", base))
    if not td.kind:
        issues.append(Issue("error", "L-01", "table kind is required", base))
    if td.kind in ("lexical_set", "exception_list"):
        values = td.data.get("values")
        if values is None:
            values = td.data.get("words")
        if values is None and td.kind == "exception_list":
            values = td.data.get("entries")
        for val in values or []:
            if isinstance(val, str):
                if val != lex_key(val):
                    issues.append(
                        Issue("error", "L-12", f"lexical table value {val!r} is not normalized through lex_key (expected {lex_key(val)!r})", base)
                    )
            elif isinstance(val, Mapping):
                w = val.get("word") or val.get("key") or val.get("value")
                if isinstance(w, str) and w != lex_key(w):
                    issues.append(
                        Issue("error", "L-12", f"lexical table entry {w!r} is not normalized through lex_key (expected {lex_key(w)!r})", base)
                    )
    if td.kind in ("locator_set", "sakt_positions", "fixed_positions") or (
        td.kind not in ("lexical_set", "exception_list") and "entries" in td.data
    ):
        entries = td.data.get("entries")
        if entries is not None and not isinstance(entries, list):
            issues.append(Issue("error", "L-13", "locator entries must be a list", base))
        for i, row in enumerate(entries or []):
            if not isinstance(row, Mapping):
                issues.append(Issue("error", "L-13", f"entries[{i}] must be a mapping", base))
                continue
            for req in ("sura", "ayah"):
                if not isinstance(row.get(req), int):
                    issues.append(Issue("error", "L-13", f"entries[{i}].{req} must be an integer", base))
            wk = row.get("word_key")
            if wk is not None and isinstance(wk, str) and wk != lex_key(wk):
                issues.append(
                    Issue("error", "L-12", f"entries[{i}].word_key {wk!r} is not a strict lex_key", base)
                )
            lo = row.get("letter_offset", row.get("letter"))
            if lo is None and row.get("word_index") is None and row.get("word") is None:
                issues.append(Issue("error", "L-13", f"entries[{i}] requires word_key/word + letter_offset/letter", base))
            letter = row.get("letter")
            if letter is not None and (not isinstance(letter, str) or len(letter) != 1):
                issues.append(Issue("error", "L-13", f"entries[{i}].letter must be a single glyph", base))
    if td.kind == "letter_set":
        vals = td.data.get("values", td.data.get("letters"))
        if vals is None:
            issues.append(Issue("error", "L-01", "letter_set requires `values`", base))
    if td.kind == "letter_classes":
        classes = td.data.get("classes")
        if not isinstance(classes, Mapping):
            issues.append(Issue("error", "L-01", "letter_classes requires `classes` mapping", base))
        else:
            for cname, glyphs in classes.items():
                if not isinstance(glyphs, list):
                    issues.append(Issue("error", "L-01", f"classes.{cname} must be a list", base))
    if "profiles" in td.data:
        profs = td.data.get("profiles")
        if not isinstance(profs, list) or not all(isinstance(p, str) for p in profs):
            issues.append(Issue("error", "L-01", "table profiles restriction must be a list of ids", base))
    return issues


def validate_face_entry(entry: Any, *, layout: LayoutSpec = LAYOUT_V3, path: str = "") -> List[Issue]:
    issues: List[Issue] = []
    if not isinstance(entry, Mapping):
        return [Issue("error", "L-19", "face entry must be a mapping", path)]
    if not isinstance(entry.get("name"), str) or not entry.get("name"):
        issues.append(Issue("error", "L-19", "face requires a name", path))
    flags = entry.get("flags", {})
    if flags is None:
        flags = {}
    if not isinstance(flags, Mapping):
        issues.append(Issue("error", "L-19", "face flags must be a mapping", path))
    else:
        valid = set(layout.rule_names)
        for flag, val in flags.items():
            if flag not in valid:
                issues.append(Issue("error", "L-19", f"face flag {flag!r} not in layout", path))
            if val not in (0, 1, True, False):
                issues.append(Issue("error", "L-19", f"face flag {flag!r} must be 0 or 1", path))
    haraka = entry.get("haraka")
    if haraka is not None and haraka not in HARAKA_STATES:
        issues.append(Issue("error", "L-19", f"face haraka {haraka!r} invalid", path))
    madd = entry.get("madd")
    if madd is not None and (not isinstance(madd, int) or isinstance(madd, bool)):
        issues.append(Issue("error", "L-19", "face madd must be an integer", path))
    if entry.get("text") is not None and not isinstance(entry.get("text"), str):
        issues.append(Issue("error", "L-19", "face text must be a string or null", path))
    meta = entry.get("metadata")
    if meta is not None:
        if not isinstance(meta, Mapping):
            issues.append(Issue("error", "L-19", "face metadata must be a mapping", path))
        else:
            for key, val in meta.items():
                if not isinstance(key, str) or not key:
                    issues.append(Issue("error", "L-19", "face metadata keys must be non-empty strings", path))
    return issues


def validate_optional_face_entry(
    entry: Any,
    *,
    layout: LayoutSpec = LAYOUT_V3,
    path: str = "",
) -> List[Issue]:
    issues: List[Issue] = []
    if not isinstance(entry, Mapping):
        return [Issue("error", "L-19", "optional face entry must be a mapping", path)]
    rule = entry.get("rule")
    if not isinstance(rule, str) or not rule:
        issues.append(Issue("error", "L-19", "optional face entry requires `rule`", path))
    faces = entry.get("faces")
    if not isinstance(faces, list) or not faces:
        issues.append(Issue("error", "L-19", "optional face entry requires non-empty `faces`", path))
        faces = []
    names: List[str] = []
    for i, face in enumerate(faces):
        issues.extend(validate_face_entry(face, layout=layout, path=f"{path}.faces[{i}]"))
        if isinstance(face, Mapping):
            names.append(str(face.get("name", "")))
    if len(names) != len(set(names)):
        issues.append(Issue("error", "L-19", "duplicate face names", path))
    default_face = entry.get("default_face")
    if default_face is not None:
        if default_face not in names:
            issues.append(Issue("error", "L-19", f"default_face {default_face!r} not among faces", path))
    elif faces:
        issues.append(Issue("warning", "L-19", "default_face not specified", path))
    if entry.get("confidence") not in ("high", "medium", "low"):
        issues.append(Issue("error", "L-19", "optional face entry requires confidence high/medium/low", path))
    src = entry.get("source")
    if not isinstance(src, str) or not src.strip():
        issues.append(Issue("error", "L-19", "optional face entry requires non-empty source", path))
    loc = entry.get("locator")
    if loc is not None:
        if not isinstance(loc, Mapping):
            issues.append(Issue("error", "L-13", "face locator must be a mapping", path))
        else:
            if not isinstance(loc.get("sura"), int) or not isinstance(loc.get("ayah"), int):
                issues.append(Issue("error", "L-13", "face locator requires integer sura/ayah", path))
            if not any(k in loc for k in ("word", "word_key", "word_index", "token_idx")):
                issues.append(Issue("error", "L-13", "face locator requires word/word_key/word_index/token_idx", path))
            if loc.get("word_key") is not None and loc["word_key"] != lex_key(str(loc["word_key"])):
                issues.append(Issue("error", "L-12", "face locator word_key must be strict lex_key", path))
    return issues


def validate_overlay_doc(
    doc: Any,
    *,
    layout: LayoutSpec = LAYOUT_V3,
    catalog: Optional[Mapping[str, Any]] = None,
) -> List[Issue]:
    od = doc if isinstance(doc, OverlayDoc) else OverlayDoc.from_dict(_as_dict(doc))
    raw = od.raw
    base = f"overlays/{od.id or '?'}"
    issues: List[Issue] = []
    issues.extend(_schema_issues(raw, od.schema or OVERLAY_SOURCE_SCHEMA_VERSION, "L-01", base))
    if not od.id:
        issues.append(Issue("error", "L-01", "overlay id required", base))
    if not od.base:
        issues.append(Issue("error", "L-01", "overlay base required", base))
    cat = catalog if catalog is not None else load_catalog()
    valid_rules = set(layout.rule_names)
    seen_modes: Dict[Tuple[Any, str], str] = {}
    for i, op in enumerate(od.rule_ops):
        if not isinstance(op, Mapping):
            issues.append(Issue("error", "L-13", f"rule_ops[{i}] must be a mapping", base))
            continue
        loc = op.get("locator")
        if not isinstance(loc, Mapping) or not isinstance(loc.get("sura"), int) or not isinstance(loc.get("ayah"), int):
            issues.append(Issue("error", "L-13", f"rule_ops[{i}] requires locator with sura/ayah", base))
            loc = {}
        if not any(k in loc for k in ("word", "word_key", "word_index", "token_idx")):
            issues.append(Issue("error", "L-13", f"rule_ops[{i}].locator requires word/word_key/word_index/token_idx", base))
        if loc.get("word_key") is not None and loc["word_key"] != lex_key(str(loc["word_key"])):
            issues.append(Issue("error", "L-12", f"rule_ops[{i}].locator.word_key must be strict lex_key", base))
        rule = op.get("rule")
        if rule is not None and rule not in valid_rules:
            issues.append(Issue("error", "L-03", f"rule_ops[{i}].rule {rule!r} not in layout", base))
        mode = op.get("mode")
        if mode not in ("set", "clear", "override_haraka"):
            issues.append(Issue("error", "L-13", f"rule_ops[{i}].mode must be set/clear/override_haraka", base))
        if mode == "override_haraka":
            val = op.get("haraka", op.get("value"))
            if val is not None and val not in HARAKA_STATES:
                issues.append(Issue("error", "L-13", f"rule_ops[{i}] invalid haraka {val!r}", base))
        meta = op.get("metadata")
        if meta is not None:
            if not isinstance(meta, Mapping):
                issues.append(Issue("error", "L-10", f"rule_ops[{i}].metadata must be a mapping", base))
            else:
                allowed = set(allowed_metadata_keys(cat, rule)) if rule else set(GLOBAL_METADATA_KEYS)
                for key in meta:
                    if key not in allowed:
                        issues.append(Issue("error", "L-10", f"rule_ops[{i}].metadata key {key!r} not allowed", base))
        if op.get("confidence") not in ("high", "medium", "low"):
            issues.append(Issue("error", "L-13", f"rule_ops[{i}] requires confidence", base))
        if not isinstance(op.get("source"), str) or not str(op.get("source")).strip():
            issues.append(Issue("error", "L-13", f"rule_ops[{i}] requires source", base))
        key = (repr(sorted(loc.items())), str(rule))
        if key in seen_modes and seen_modes[key] == mode:
            issues.append(
                Issue("error", "L-13", f"rule_ops[{i}] overlaps earlier op on same locator+rule without overrides", base)
            )
        seen_modes[key] = str(mode)
    for i, face in enumerate(od.optional_faces):
        issues.extend(validate_optional_face_entry(face, layout=layout, path=f"{base}.optional_faces[{i}]"))
    for i, op in enumerate(od.word_ops):
        if not isinstance(op, Mapping):
            issues.append(Issue("error", "L-13", f"word_ops[{i}] must be a mapping", base))
            continue
        if "old_tokens" not in op or "new_tokens" not in op:
            issues.append(Issue("error", "L-13", f"word_ops[{i}] requires old_tokens/new_tokens", base))
        prov = op.get("provenance") or {}
        if isinstance(prov, Mapping):
            if prov.get("confidence") not in (None, "high", "medium", "low"):
                issues.append(Issue("error", "L-13", f"word_ops[{i}].provenance.confidence invalid", base))
            if not prov.get("source"):
                issues.append(Issue("error", "L-13", f"word_ops[{i}].provenance.source required", base))
    for i, op in enumerate(od.delete_tokens):
        if not isinstance(op, Mapping):
            issues.append(Issue("error", "L-13", f"delete_tokens[{i}] must be a mapping", base))
            continue
        if not op.get("source"):
            issues.append(Issue("error", "L-13", f"delete_tokens[{i}] requires source", base))
    return issues


def validate_fixture_doc(
    doc: Any,
    *,
    layout: LayoutSpec = LAYOUT_V3,
    catalog: Optional[Mapping[str, Any]] = None,
    path_prefix: str = "",
) -> List[Issue]:
    fdoc = doc if isinstance(doc, FixtureDoc) else FixtureDoc.from_dict(_as_dict(doc))
    issues: List[Issue] = []
    base = path_prefix or fdoc.id or fdoc.rule_id or "fixture"
    raw = fdoc.to_dict()
    issues.extend(_schema_issues(raw, FIXTURE_SCHEMA_VERSION, "L-01", base))
    loc = fdoc.locator or {}
    if not any(k in loc for k in ("text", "letter_index")):
        has_word = any(k in loc for k in ("word_index", "word_key", "last_word"))
        has_letter = any(k in loc for k in ("letter_offset", "letter", "last_letter"))
        if not has_word:
            issues.append(Issue("error", "L-05", "fixture locator requires word_index, word_key or last_word", base))
        if not has_letter:
            issues.append(Issue("error", "L-05", "fixture locator requires letter_offset, letter or last_letter", base))
        if "letter" in loc and ("letter_offset" in loc or "last_word" in loc or "word_key" in loc):
            pass  # agreement validated at resolution time (needs text)
        if "letter" in loc and not (isinstance(loc["letter"], str) and len(loc["letter"]) == 1):
            issues.append(Issue("error", "L-05", "fixture locator letter must be a single glyph", base))
    if "letter_index" in loc and (not isinstance(loc["letter_index"], int) or loc["letter_index"] < 0):
        issues.append(Issue("error", "L-05", "fixture letter_index must be a non-negative integer", base))
    exp = fdoc.expect or {}
    valid_rules = set(layout.rule_names)
    for key in ("flags", "no_flags", "cross_stop", "cross_start"):
        for flag in exp.get(key) or []:
            if flag not in valid_rules:
                issues.append(Issue("error", "L-05", f"fixture expect.{key} uses unknown rule {flag!r}", base))
    if "haraka" in exp and exp["haraka"] is not None and exp["haraka"] not in HARAKA_STATES:
        issues.append(Issue("error", "L-05", f"fixture expect.haraka invalid state {exp['haraka']!r}", base))
    meta = exp.get("metadata")
    if isinstance(meta, Mapping):
        for key in meta:
            if key not in GLOBAL_METADATA_KEYS:
                issues.append(Issue("error", "L-10", f"fixture expect.metadata key {key!r} not allowed", base))
    elif meta is not None:
        issues.append(Issue("error", "L-05", "fixture expect.metadata must be a mapping", base))
    riw = fdoc.riwayat
    if riw != "all":
        if isinstance(riw, str):
            riw_list = [riw]
        elif isinstance(riw, list):
            riw_list = riw
        else:
            riw_list = []
            issues.append(Issue("error", "L-05", "fixture riwayat must be 'all' or list", base))
        if not riw_list or not all(isinstance(r, str) and r for r in riw_list):
            issues.append(Issue("error", "L-05", "fixture riwayat list must contain non-empty ids", base))
    return issues


# ---------------------------------------------------------------------------
# Rulepack lints
# ---------------------------------------------------------------------------
def _normalize_rules(pack: Any) -> List[RuleDoc]:
    if isinstance(pack, CompiledRulePack):
        return list(pack.rules)
    if isinstance(pack, Mapping):
        if "rules" in pack:
            rules = pack.get("rules") or []
        else:
            rules = list(pack.values())
        out = []
        for r in rules:
            if isinstance(r, RuleDoc):
                out.append(r)
            elif isinstance(r, Mapping):
                out.append(RuleDoc.from_dict(r))
        return out
    return []


def _normalize_profiles(profiles: Any) -> List[Any]:
    if profiles is None:
        return []
    if isinstance(profiles, Mapping):
        items = []
        for key, val in profiles.items():
            if isinstance(val, (ProfileDoc, CompiledProfile)):
                items.append(val)
            elif isinstance(val, Mapping):
                d = dict(val)
                d.setdefault("id", key)
                items.append(_to_profile_doc(d))
        return items
    out = []
    for p in profiles:
        out.append(_to_profile_doc(p))
    return out


def _table_body(table: Any) -> Dict[str, Any]:
    if isinstance(table, TableDoc):
        out = {"schema": table.schema, "id": table.id, "kind": table.kind}
        out.update(table.data)
        return out
    if isinstance(table, Mapping):
        raw = dict(table)
        if isinstance(raw.get("data"), Mapping) and "kind" in raw and not (
            set(raw) - {"id", "kind", "schema", "data", "digest", "hash", "source_hash", "profiles"}
        ):
            merged = {"id": raw.get("id"), "kind": raw.get("kind"), "schema": raw.get("schema", TABLE_SCHEMA_VERSION)}
            merged.update(raw["data"])
            return merged
        return raw
    return _as_dict(table)


def _normalize_tables(tables: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if tables is None:
        return out
    if isinstance(tables, Mapping):
        for key, val in tables.items():
            if isinstance(val, TableDoc):
                out[val.id or str(key)] = val
            elif isinstance(val, Mapping):
                d = dict(val)
                d.setdefault("id", key)
                out[d.get("id", str(key))] = d
        return out
    for t in tables:
        if isinstance(t, TableDoc):
            out[t.id] = t
        elif isinstance(t, Mapping):
            out[str(t.get("id"))] = t
    return out


def _all_predicate_leaves(node: Any) -> List[Tuple[str, Any]]:
    """Recursively collect every leaf ``(name, arg)`` incl. selector contents."""
    out: List[Tuple[str, Any]] = []
    if not isinstance(node, Mapping) or not node:
        return out
    if len(node) > 1:
        for k, v in node.items():
            if k in ("all", "any", "one_of", "not"):
                out.extend(_all_predicate_leaves({k: v}))
            else:
                out.append((str(k), v))
        return out
    key, val = next(iter(node.items()))
    if key in ("all", "any", "one_of") and isinstance(val, list):
        for child in val:
            out.extend(_all_predicate_leaves(child))
        return out
    if key == "not":
        return _all_predicate_leaves(val)
    out.append((str(key), val))
    if key in SELECTOR_PREDICATES and isinstance(val, Mapping):
        content = {k: v for k, v in val.items() if k not in SELECTOR_KEYS}
        out.extend(_all_predicate_leaves(content))
    return out


def _table_refs_from_when(node: Any) -> Set[str]:
    refs: Set[str] = set()
    for name, arg in _all_predicate_leaves(node):
        if name in ("letter_in_table", "word_in_table", "next_letter_in_table") and isinstance(arg, str):
            refs.add(arg)
        elif name in ("profile_table", "exception_match") and isinstance(arg, Mapping):
            refs.add(str(arg.get("table", "")))
        elif name == "locator_in_table":
            if isinstance(arg, Mapping):
                refs.add(str(arg.get("table", "")))
            elif isinstance(arg, str):
                refs.add(arg)
        elif name == "word_matches_affixed" and isinstance(arg, Mapping):
            for k in ("prefix_table", "suffix_table"):
                if arg.get(k):
                    refs.add(str(arg[k]))
    return {r for r in refs if r}


def _table_references(rules: Sequence[RuleDoc]) -> Set[str]:
    refs: Set[str] = set()
    for rd in rules:
        raw_when = rd.when.to_dict() if hasattr(rd.when, "to_dict") else rd.when
        refs.update(_table_refs_from_when(raw_when))
    # Kernel-consumed tables.
    refs.update({
        "base/pause_precedence", "base/wasl", "base/sifat_policy.base",
        "base/allah_words", "base/muqattaat", "base/farq_positions",
        "base/idgham_pairs", "base/carrier",
    })
    return refs


def _is_lexical_rule(rd: RuleDoc) -> bool:
    lexical = {
        "word_matches", "word_matches_affixed", "word_in_table", "locator",
        "locator_in_table", "exception_match", "is_farq_word", "is_allah_word",
        "muqattaat_word",
    }
    return any(name in lexical for name, _ in rd.when.iter_leaves())


def _fixture_key(f: FixtureDoc) -> str:
    return str(f.rule_id or "")


def lint_rulepack(
    pack: Any,
    profiles: Any = None,
    tables: Any = None,
    *,
    fixture_docs: Optional[Sequence[Any]] = None,
    lock: Optional[Mapping[str, Any]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
    stages: Optional[Mapping[str, Any]] = None,
    layout: LayoutSpec = LAYOUT_V3,
    rules_dir: Optional[str | Path] = None,
    store: Any = None,
    fixture_report: Any = None,
    require_fixtures: bool = True,
) -> List[Issue]:
    """Run the L-01..L-22 lint suite over a compiled rulepack/profile/tables set."""
    st = dict(stages) if stages is not None else _default_stages()
    cat = catalog if catalog is not None else load_catalog(rules_dir)
    rules = _normalize_rules(pack)
    profs = _normalize_profiles(profiles)
    tbl_map = _normalize_tables(tables)
    issues: List[Issue] = []

    # Compiled rulepack schema (L-01) if a dict/CompiledRulePack is available
    raw_pack = None
    if isinstance(pack, CompiledRulePack):
        raw_pack = pack.to_dict()
    elif isinstance(pack, Mapping) and "rules" in pack and "schema" in pack:
        raw_pack = dict(pack)
    if raw_pack is not None:
        issues.extend(_schema_issues(raw_pack, RULEPACK_SCHEMA_VERSION, "L-01", "rulepack"))
        if raw_pack.get("rule_set_version") != RULE_SET_VERSION:
            issues.append(Issue("error", "L-20", "rulepack rule_set_version mismatch", "rulepack"))

    # Tables structural lint (L-01/L-12/L-13)
    for tid, tbl in tbl_map.items():
        if isinstance(tbl, TableDoc):
            tdoc = tbl
        else:
            body = _table_body(tbl)
            tdoc = TableDoc.from_dict(body)
        table_issues = validate_table_doc(tdoc, layout=layout, catalog=cat)
        for iss in table_issues:
            if iss.code in ("L-01", "L-12", "L-13") and "schema" in (iss.message or "").lower():
                # compiled artifacts may omit schema on inlined table bodies
                continue
            issues.append(Issue(iss.level, iss.code, iss.message, f"tables/{tid}"))

    # Profiles
    profile_ids = set()
    for prof in profs:
        pid = str(getattr(prof, "id", ""))
        profile_ids.add(pid)
        issues.extend(validate_profile_doc(prof, layout=layout))
        # normalize expected supported rules
        enabled_ids = list(getattr(prof, "enabled_rule_ids", []) or [])
        rules_by_id = {r.id: r for r in rules}
        if enabled_ids:
            valid_layout_rules = set(layout.rule_names)
            for rid in enabled_ids:
                if rid not in rules_by_id and rid not in valid_layout_rules:
                    issues.append(Issue("error", "L-08", f"profile enables unknown rule id {rid!r}", f"profiles/{pid}"))
        emitted_supported = {
            rules_by_id[rid].rule
            for rid in enabled_ids
            if rid in rules_by_id and rules_by_id[rid].rule
        }
        declared_supported = set(getattr(prof, "rule_confidence", {}) or {}) | set(
            getattr(prof, "rule_citations", {}) or {}
        )
        expected_supported = sorted(declared_supported) if declared_supported else sorted(emitted_supported)
        prof_supported = getattr(prof, "supported_rules", None)
        if prof_supported is not None and enabled_ids and sorted(prof_supported) != expected_supported:
            issues.append(
                Issue("error", "L-08", f"supported_rules mismatch: declared {sorted(prof_supported)} != derived {expected_supported}", f"profiles/{pid}")
            )
        # table refs
        for tid in getattr(prof, "tables", []) or []:
            if tid not in tbl_map and tid not in (getattr(prof, "resolved_tables", {}) or {}):
                issues.append(Issue("error", "L-08", f"profile references missing table {tid!r}", f"profiles/{pid}"))
        en = getattr(prof, "rule_enablement", None)
        if isinstance(en, Mapping):
            for rid in list(en.get("enable") or []) + list(en.get("disable") or []):
                if rules_by_id and rid not in rules_by_id:
                    issues.append(Issue("error", "L-08", f"rule_enablement references unknown rule id {rid!r}", f"profiles/{pid}"))
            for rid, overrides in (en.get("table_overrides") or {}).items():
                if rules_by_id and rid not in rules_by_id:
                    issues.append(Issue("error", "L-08", f"table_overrides references unknown rule id {rid!r}", f"profiles/{pid}"))
                if isinstance(overrides, Mapping):
                    for ov in overrides.values():
                        if isinstance(ov, str) and ov not in tbl_map:
                            issues.append(Issue("error", "L-08", f"table override {ov!r} missing", f"profiles/{pid}"))
        # unused tables (warning)
        if rules:
            referenced = _table_references([r for r in rules if not enabled_ids or r.id in enabled_ids])
            for tid in getattr(prof, "tables", []) or []:
                if tid in tbl_map and tid not in referenced:
                    issues.append(Issue("warning", "L-08", f"table {tid!r} included but not referenced", f"profiles/{pid}"))
        # inline optional faces duplicate (idx, rule) determinism check
        seen_face_keys: Set[Tuple[str, str]] = set()
        for entry in getattr(prof, "optional_faces", []) or []:
            if not isinstance(entry, Mapping):
                continue
            loc = entry.get("locator") or {}
            key = (repr(sorted(loc.items())), str(entry.get("rule")))
            if key in seen_face_keys:
                issues.append(Issue("error", "L-19", "duplicate optional face (locator, rule)", f"profiles/{pid}"))
            seen_face_keys.add(key)

    # Per-rule checks
    seen_ids: Set[str] = set()
    rules_by_id = {r.id: r for r in rules}
    emitted_by_rule: Dict[str, List[str]] = {}
    fixtures: List[FixtureDoc] = []
    if fixture_docs:
        for f in fixture_docs:
            fixtures.append(f if isinstance(f, FixtureDoc) else FixtureDoc.from_dict(_as_dict(f)))
    for rd in rules:
        if rd.id in seen_ids:
            issues.append(Issue("error", "L-02", f"duplicate rule id {rd.id!r}", rd.id))
        seen_ids.add(rd.id)
        issues.extend(validate_rule_doc(rd, stages=st, catalog=cat, layout=layout))
        if rd.rule:
            emitted_by_rule.setdefault(rd.rule, []).append(rd.id)
        if isinstance(rd.fixtures, Mapping):
            from .loader import fixtures_from_rule_docs

            fixtures.extend(fixtures_from_rule_docs([rd]))
        # L-08 referenced tables must exist
        if tbl_map:
            for tid in sorted(_table_refs_from_when(rd.when.to_dict() if hasattr(rd.when, "to_dict") else rd.when)):
                if tid not in tbl_map:
                    issues.append(Issue("error", "L-08", f"rule predicate references missing table {tid!r}", rd.id))
        # L-11 runtime rulepack must not contain set_letter or span
        if not rd.build_only:
            for eff in rd.effects:
                if eff.op == "set_letter":
                    issues.append(Issue("error", "L-07", "set_letter present in runtime rulepack", rd.id))
                if eff.op == "flag_scope" and eff.arg == "span":
                    issues.append(Issue("error", "L-11", "flag_scope span present in runtime rulepack", rd.id))
            if rd.flag_scope and rd.flag_scope != "source":
                issues.append(Issue("error", "L-11", f"v3 rulepack accepts only flag_scope source (got {rd.flag_scope!r})", rd.id))

    # L-02 lock stability
    if isinstance(lock, Mapping):
        lock_ids = lock.get("rule_ids")
        lock_rules = lock.get("rules")
        prev_ids: Set[str] = set()
        if isinstance(lock_ids, list):
            prev_ids = {str(x) for x in lock_ids}
        elif isinstance(lock_rules, Mapping):
            prev_ids = {str(x) for x in lock_rules}
        elif isinstance(lock_rules, list):
            for item in lock_rules:
                if isinstance(item, Mapping) and item.get("id"):
                    prev_ids.add(str(item["id"]))
        removed = prev_ids - seen_ids
        for rid in sorted(removed):
            entry = None
            if isinstance(lock_rules, Mapping):
                entry = lock_rules.get(rid)
            elif isinstance(lock_rules, list):
                for item in lock_rules:
                    if isinstance(item, Mapping) and item.get("id") == rid:
                        entry = item
                        break
            deprecated = isinstance(entry, Mapping) and (
                entry.get("deprecated_in") or entry.get("replaced_by")
            )
            if not deprecated:
                issues.append(
                    Issue("error", "L-02", f"rule id {rid!r} removed/renamed without deprecation entry", rid)
                )
        for rid in sorted(seen_ids & prev_ids):
            entry = None
            if isinstance(lock_rules, Mapping):
                entry = lock_rules.get(rid)
            elif isinstance(lock_rules, list):
                for item in lock_rules:
                    if isinstance(item, Mapping) and item.get("id") == rid:
                        entry = item
                        break
            if isinstance(entry, Mapping) and entry.get("hash"):
                # hash comparison handled by compiler; lock stable ids only here
                pass

    # L-09 exclusive group ties / priority order
    groups = st.get("exclusive_groups") or {}
    by_group: Dict[str, List[RuleDoc]] = {}
    for rd in rules:
        if rd.exclusive_group:
            by_group.setdefault(rd.exclusive_group, []).append(rd)
    for gname, members in by_group.items():
        spec = groups.get(gname) or {}
        order = list(spec.get("priority_order") or [])
        priorities = dict(spec.get("priorities") or {})
        for rd in members:
            if rd.rule in priorities and rd.priority != int(priorities[rd.rule]):
                issues.append(
                    Issue("error", "L-09", f"priority {rd.priority} for {rd.rule!r} must be {priorities[rd.rule]} in group {gname!r}", rd.id)
                )
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if a.priority == b.priority:
                    a_over = b.id in a.overrides
                    b_over = a.id in b.overrides
                    if not (a_over ^ b_over):
                        issues.append(
                            Issue(
                                "error",
                                "L-09",
                                f"equal-priority conflict in group {gname!r} between {a.id!r} and {b.id!r} requires overrides",
                                a.id,
                            )
                        )
                if order and a.rule in order and b.rule in order:
                    ra, rb = order.index(a.rule), order.index(b.rule)
                    if (ra < rb and a.priority <= b.priority) or (rb < ra and b.priority <= a.priority):
                        issues.append(
                            Issue(
                                "error",
                                "L-09",
                                f"priority order inconsistent with madd chain in group {gname!r}: {a.id} ({a.priority}) vs {b.id} ({b.priority})",
                                a.id,
                            )
                        )
    # overrides referencing unknown rule ids
    for rd in rules:
        for oid in rd.overrides:
            if oid not in rules_by_id:
                issues.append(Issue("error", "L-09", f"overrides references unknown rule id {oid!r}", rd.id))

    # L-05 / L-15 fixtures per rule
    fixtures_by_rule: Dict[str, List[FixtureDoc]] = {}
    for f in fixtures:
        fixtures_by_rule.setdefault(_fixture_key(f), []).append(f)
        if f.rule_id and rules_by_id and f.rule_id not in rules_by_id:
            issues.append(Issue("error", "L-05", f"fixture references unknown rule id {f.rule_id!r}", f.id))
        issues.extend(validate_fixture_doc(f, layout=layout, catalog=cat))
    for rd in rules:
        fs = fixtures_by_rule.get(rd.id, [])
        positives = [f for f in fs if _fixture_expects_positive(f)]
        negatives = [f for f in fs if not _fixture_expects_positive(f)]
        if require_fixtures:
            if not fs:
                issues.append(Issue("error", "L-05", "rule has no fixtures (requires >=1 positive and >=1 negative)", rd.id))
            else:
                if not positives:
                    issues.append(Issue("error", "L-05", "rule has no positive fixture", rd.id))
                if not negatives:
                    issues.append(Issue("error", "L-05", "rule has no negative fixture", rd.id))
        if require_fixtures and _is_lexical_rule(rd) and fs:
            control_words = ("هارون", "سواء", "سوءا", "سبلا", "بلؤا", "سترا", "لجى", "سجى", "وجيء", "تراءت")
            blob = " ".join(
                str(f.locator.get("word_key", "")) + " " + str(f.rule_id)
                for f in fs
            )
            if not any(c in blob for c in control_words) and len(fs) < 2:
                issues.append(
                    Issue("warning", "L-05", "lexical rule lacks explicit false-positive control fixtures", rd.id)
                )

    # L-17 reachability
    if profs:
        enabled_union: Set[str] = set()
        for prof in profs:
            enabled_union.update(getattr(prof, "enabled_rule_ids", []) or [])
        for rd in rules:
            if rd.build_only or rd.deprecated_in:
                continue
            if rd.id not in enabled_union:
                issues.append(Issue("error", "L-17", f"rule {rd.id!r} is not enabled in any profile", rd.id))
        if require_fixtures:
            for rid in sorted(enabled_union):
                rd = rules_by_id.get(rid)
                if rd is None:
                    continue
                if not any(_fixture_expects_positive(f) for f in fixtures_by_rule.get(rid, [])):
                    issues.append(Issue("error", "L-17", f"enabled rule {rid!r} has no positive fixture", rid))

    # L-22 catalog coverage (every vector rule has doc + positive fixture)
    never = set()
    cat_rules = cat.get("rules") if isinstance(cat, Mapping) else {}
    if isinstance(cat_rules, Mapping):
        for rname, entry in cat_rules.items():
            if isinstance(entry, Mapping) and entry.get("never_emitted_by_design"):
                never.add(str(rname))
    for rule_name in (VECTOR_RULES if rules else ()):
        docs = emitted_by_rule.get(rule_name, [])
        if not docs and rule_name not in never:
            issues.append(Issue("error", "L-22", f"no rule document emits vector rule {rule_name!r}", rule_name))
        elif docs and require_fixtures:
            has_pos = any(
                _fixture_expects_positive(f)
                for d in docs
                for f in fixtures_by_rule.get(d, [])
            )
            if not has_pos and rule_name not in never:
                issues.append(Issue("error", "L-22", f"vector rule {rule_name!r} has no positive fixture", rule_name))

    # L-15 fixture report (when supplied)
    if fixture_report is not None:
        for failure in getattr(fixture_report, "failures", []) or []:
            msg = getattr(failure, "message", None) or str(failure)
            issues.append(Issue("error", "L-15", f"fixture failed: {msg}", getattr(failure, "id", "")))
    return issues


def _fixture_expects_positive(f: FixtureDoc) -> bool:
    exp = f.expect or {}
    return bool(exp.get("flags") or exp.get("metadata") or exp.get("faces") or exp.get("cross_stop") or exp.get("cross_start"))


# ---------------------------------------------------------------------------
# Lint helper for hints packs (L-14)
# ---------------------------------------------------------------------------
def validate_hints_doc(doc: Any, *, n_letters: Optional[int] = None, layout: LayoutSpec = LAYOUT_V3) -> List[Issue]:
    from ..kernel.hints import validate_hints

    return [
        Issue("error", "L-14", msg, "hints")
        for msg in validate_hints(doc, n_letters=n_letters, layout=layout)
    ]


__all__ = [
    "Issue",
    "validate_rule_doc",
    "validate_profile_doc",
    "validate_table_doc",
    "validate_overlay_doc",
    "validate_fixture_doc",
    "validate_face_entry",
    "validate_optional_face_entry",
    "validate_hints_doc",
    "lint_rulepack",
    "FROZEN_STAGE_IDS",
]
