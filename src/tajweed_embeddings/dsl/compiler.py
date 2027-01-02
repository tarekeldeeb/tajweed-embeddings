"""Deterministic rulepack compiler (architecture §3, §4.7, §9.2 A4)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..build.hashing import (
    canonical_json,
    canonical_sha256,
    file_digest,
    gz_json_bytes,
    read_json,
    sha256_bytes,
    sha256_file,
    write_canonical_json,
    write_gz_json,
)
from ..build.manifest import build_manifest, verify_manifest
from ..kernel.layout import (
    EXTENDED_RULE_NAMES,
    LAYOUT_V3,
    LAYOUT_VERSION_V3,
    LayoutSpec,
)
from ..kernel.keys import lex_key
from .conflicts import ExclusiveGroupSpec
from .effects import GLOBAL_METADATA_KEYS, METADATA_KEY_TYPES
from .loader import (
    fixtures_from_rule_docs,
    load_fixture_docs_safe,
    load_overlay_docs_safe,
    load_profile_docs_safe,
    load_rule_docs_safe,
    load_stages,
    load_table_docs_safe,
)
from .models import (
    COMBINATORS,
    CompiledProfile,
    CompiledRulePack,
    Effect,
    FixtureDoc,
    OverlayDoc,
    PredicateNode,
    ProfileDoc,
    RuleDoc,
    TableDoc,
)
from .predicates import BUILTIN_LETTER_CLASSES
from .rule_catalog import (
    VECTOR_RULES,
    default_catalog,
    load_catalog,
    metadata_key_types,
)
from .schema import (
    ENGINE_VERSION,
    LAYOUT_VERSION_V3 as _LV3,
    PROFILE_COMPILED_SCHEMA_VERSION,
    PROFILE_SCHEMA_VERSION,
    RULE_SET_VERSION,
    RULEPACK_SCHEMA_VERSION,
    SCHEMA_VERSION,
    STAGES_SCHEMA_VERSION,
    TABLE_SCHEMA_VERSION,
    validate_document,
)
from .validator import (
    Issue,
    lint_rulepack,
    validate_overlay_doc,
    validate_profile_doc,
    validate_rule_doc,
    validate_table_doc,
)


class CompileError(RuntimeError):
    def __init__(self, issues: Sequence[Issue], message: str = "compilation failed"):
        self.issues = list(issues)
        errs = [i for i in self.issues if i.is_error]
        detail = "\n".join(str(i) for i in (errs or self.issues)[:40])
        super().__init__(f"{message} ({len(errs)} errors):\n{detail}")


@dataclass
class CompileReport:
    ok: bool = True
    issues: List[Issue] = field(default_factory=list)
    rulepack_sha256: str = ""
    profiles_sha256: str = ""
    tables_sha256: str = ""
    data_sha256: str = ""
    counts: Dict[str, Any] = field(default_factory=dict)
    manifest: Dict[str, Any] = field(default_factory=dict)
    lock: Dict[str, Any] = field(default_factory=dict)
    fixture_report: Any = None
    written: List[str] = field(default_factory=list)
    artifacts: Dict[str, bytes] = field(default_factory=dict)
    manifest_bytes: bytes = b""
    lock_bytes: bytes = b""
    rulepack: Optional[CompiledRulePack] = None
    profiles: Dict[str, CompiledProfile] = field(default_factory=dict)
    tables: Dict[str, TableDoc] = field(default_factory=dict)

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.is_error]

    @property
    def warnings(self) -> List[Issue]:
        return [i for i in self.issues if not i.is_error]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def default_rules_dir() -> Path:
    env = os.environ.get("TAJWEED_RULES_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "rules"
        if cand.is_dir():
            return cand
    return Path.cwd() / "rules"


def default_out_dir() -> Path:
    env = os.environ.get("TAJWEED_V3_OUT_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "engine"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _normalize_table_doc(td: TableDoc) -> TableDoc:
    data = copy.deepcopy(td.data)
    kind = td.kind
    if kind == "lexical_set":
        for key in ("values", "words", "entries"):
            if isinstance(data.get(key), list):
                data[key] = [
                    lex_key(v) if isinstance(v, str) else v for v in data[key]
                ]
                data[key] = sorted(set(data[key]), key=str)
    elif kind == "exception_list":
        for key in ("values", "words", "entries"):
            if isinstance(data.get(key), list):
                out = []
                for v in data[key]:
                    if isinstance(v, str):
                        out.append(lex_key(v))
                    elif isinstance(v, Mapping):
                        nv = dict(v)
                        for wk in ("word", "key", "value"):
                            if isinstance(nv.get(wk), str):
                                nv[wk] = lex_key(nv[wk])
                        out.append(nv)
                    else:
                        out.append(v)
                data[key] = out
    if kind in ("locator_set", "sakt_positions", "fixed_positions") or isinstance(data.get("entries"), list):
        entries = data.get("entries")
        if isinstance(entries, list):
            new_entries = []
            for row in entries:
                if isinstance(row, Mapping):
                    nr = dict(row)
                    if isinstance(nr.get("word_key"), str):
                        nr["word_key"] = lex_key(nr["word_key"])
                    new_entries.append(nr)
                else:
                    new_entries.append(row)
            data["entries"] = new_entries
    if isinstance(data.get("pairs"), list):
        pairs = []
        for p in data["pairs"]:
            if isinstance(p, Mapping):
                np = dict(p)
                for k in ("source", "from", "word"):
                    if isinstance(np.get(k), str):
                        np[k] = np[k]
                pairs.append(np)
            else:
                pairs.append(p)
        data["pairs"] = pairs
    out = TableDoc(schema=td.schema, id=td.id, kind=td.kind, data=data)
    out.raw = out.to_dict()
    return out


def compile_tables(
    rules_dir: str | Path,
    *,
    strict: bool = True,
) -> Dict[str, TableDoc]:
    """Load, normalize and validate all table documents under rules_dir."""
    root = Path(rules_dir)
    docs = load_table_docs_safe(root / "tables")
    issues: List[Issue] = []
    out: Dict[str, TableDoc] = {}
    for raw_td in docs:
        td = _normalize_table_doc(raw_td)
        if td.id in out:
            issues.append(Issue("error", "L-01", f"duplicate table id {td.id!r}", td.id))
        issues.extend(validate_table_doc(td))
        out[td.id] = td
    errs = [i for i in issues if i.is_error]
    if strict and errs:
        raise CompileError(errs, "table validation failed")
    return out


# ---------------------------------------------------------------------------
# Rulepack
# ---------------------------------------------------------------------------
def _table_letter_values(tables: Optional[Mapping[str, Any]], table_id: str) -> Optional[Set[str]]:
    if not tables or table_id not in tables:
        return None
    td = tables[table_id]
    body = td.data if isinstance(td, TableDoc) else (td if isinstance(td, Mapping) else {})
    if not isinstance(body, Mapping):
        return None
    vals = body.get("values")
    if vals is None:
        vals = body.get("letters")
    if isinstance(vals, list):
        out: Set[str] = set()
        for v in vals:
            if isinstance(v, str):
                out.update(v if len(v) == 1 else list(v))
        return out
    classes = body.get("classes")
    if isinstance(classes, Mapping):
        out = set()
        for letters in classes.values():
            if isinstance(letters, list):
                for l in letters:
                    if isinstance(l, str):
                        out.update(l)
        return out
    letters_map = body.get("letters")
    if isinstance(letters_map, Mapping):
        out = set()
        for letters in letters_map.values():
            if isinstance(letters, list):
                for l in letters:
                    if isinstance(l, str):
                        out.update(l)
        return out
    return None


def _conjunctive_leaves(node: Mapping[str, Any]) -> List[Tuple[str, Any]]:
    out: List[Tuple[str, Any]] = []
    if not isinstance(node, Mapping) or not node:
        return out
    if len(node) > 1:
        for k, v in node.items():
            if k in COMBINATORS:
                return []
            out.append((str(k), v))
        return out
    k, v = next(iter(node.items()))
    if k == "all" and isinstance(v, list):
        for child in v:
            if isinstance(child, Mapping):
                out.extend(_conjunctive_leaves(child))
        return out
    if k in COMBINATORS:
        return []
    out.append((str(k), v))
    return out


def _anchor_keys_for_rule(rd: RuleDoc, tables: Optional[Mapping[str, Any]]) -> Dict[str, Set[str]]:
    anchors: Dict[str, Set[str]] = {
        "letter": set(),
        "word_key": set(),
        "hint_kind": set(),
        "locator": set(),
        "locator_table": set(),
    }
    for name, arg in _conjunctive_leaves(rd.when.to_dict()):
        if name == "letter" and isinstance(arg, str):
            anchors["letter"].add(arg)
        elif name == "letter_in" and isinstance(arg, (list, tuple, str)):
            anchors["letter"].update(str(g) for g in arg)
        elif name == "letter_in_table" and isinstance(arg, str):
            vals = _table_letter_values(tables, arg)
            if vals:
                anchors["letter"].update(vals)
        elif name == "letter_class" and isinstance(arg, str):
            if tables:
                for tid, td in tables.items():
                    body = td.data if isinstance(td, TableDoc) else (td if isinstance(td, Mapping) else {})
                    if isinstance(body, Mapping) and isinstance(body.get("classes"), Mapping):
                        cls = body["classes"].get(arg)
                        if isinstance(cls, list):
                            anchors["letter"].update(str(g) for g in cls)
            if not anchors["letter"] and arg in BUILTIN_LETTER_CLASSES:
                anchors["letter"].update(BUILTIN_LETTER_CLASSES[arg])
        elif name == "hint" and isinstance(arg, Mapping):
            if arg.get("kind"):
                anchors["hint_kind"].add(str(arg["kind"]))
            elif arg.get("has"):
                # Field-only hint predicate: no kind anchor (all tokens)
                pass
        elif name == "locator" and isinstance(arg, str):
            parts = arg.split(":")
            if len(parts) >= 2:
                anchors["locator"].add(f"{parts[0]}:{parts[1]}")
        elif name == "locator_in_table":
            tid = arg.get("table") if isinstance(arg, Mapping) else arg
            if tid:
                anchors["locator_table"].add(str(tid))
        elif name == "is_farq_word":
            anchors["locator_table"].add("base/farq_positions")
        elif name == "word_matches":
            entries = [arg] if isinstance(arg, str) else list(arg or [])
            for w in entries:
                anchors["word_key"].add(lex_key(str(w)))
        elif name == "word_in_table" and isinstance(arg, str):
            vals = _table_lex_values(tables, arg)
            if vals:
                anchors["word_key"].update(vals)
        elif name == "is_allah_word":
            vals = _table_lex_values(tables, "base/allah_words")
            if vals:
                anchors["word_key"].update(vals)
    return anchors


def _table_lex_values(tables: Optional[Mapping[str, Any]], table_id: str) -> Optional[Set[str]]:
    if not tables or table_id not in tables:
        return None
    td = tables[table_id]
    body = td.data if isinstance(td, TableDoc) else (td if isinstance(td, Mapping) else {})
    if not isinstance(body, Mapping):
        return None
    vals = body.get("values")
    if vals is None:
        vals = body.get("words")
    if isinstance(vals, list):
        return {lex_key(v) for v in vals if isinstance(v, str)}
    return None


def _build_predicate_index(
    rules: Sequence[RuleDoc],
    stage_order: Mapping[str, int],
    tables: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    index: Dict[str, Dict[str, Any]] = {}
    for rd in rules:
        stage = rd.stage
        stage_entry = index.setdefault(
            stage,
            {
                "all_tokens": [],
                "letter": {},
                "word_key": {},
                "hint_kind": {},
                "locator": {},
                "locator_table": {},
            },
        )
        anchors = _anchor_keys_for_rule(rd, tables)
        has_any = any(vals for vals in anchors.values())
        if not has_any:
            stage_entry["all_tokens"].append(rd.id)
            continue
        for kind, keys in anchors.items():
            for key in keys:
                stage_entry[kind].setdefault(key, []).append(rd.id)
    # deterministic sorted lists/keys
    for stage in index.values():
        stage["all_tokens"] = sorted(set(stage["all_tokens"]))
        for kind in ("letter", "word_key", "hint_kind", "locator", "locator_table"):
            stage[kind] = {
                k: sorted(set(v)) for k, v in sorted(stage[kind].items())
            }
    return {k: index[k] for k in sorted(index, key=lambda s: stage_order.get(s, 999))}


def _normalize_action_map(actions: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not actions:
        return out
    if "clear_flag" in actions:
        vals = sorted({str(x) for x in (actions.get("clear_flag") or [])})
        if vals:
            out["clear_flag"] = vals
    if "set_flag" in actions:
        vals = sorted({str(x) for x in (actions.get("set_flag") or [])})
        if vals:
            out["set_flag"] = vals
    if "clear_metadata" in actions:
        vals = sorted({str(x) for x in (actions.get("clear_metadata") or [])})
        if vals:
            out["clear_metadata"] = vals
    if "haraka_override" in actions:
        out["haraka_override"] = copy.deepcopy(actions.get("haraka_override"))
    if "metadata" in actions and isinstance(actions["metadata"], Mapping):
        out["metadata"] = {str(k): copy.deepcopy(v) for k, v in sorted(actions["metadata"].items())}
    return out


def _derive_catalog(catalog: Mapping[str, Any], rules: Sequence[RuleDoc]) -> Dict[str, Any]:
    cat = copy.deepcopy(dict(catalog or default_catalog()))
    cat.setdefault("schema", "tajweed-catalog/1")
    cat.setdefault("rule_set_version", RULE_SET_VERSION)
    cat.setdefault("metadata_keys", list(GLOBAL_METADATA_KEYS))
    cat.setdefault("metadata_key_types", dict(METADATA_KEY_TYPES))
    rules_entries = cat.setdefault("rules", {})
    emitted: Dict[str, List[str]] = {}
    for rd in rules:
        if rd.rule:
            emitted.setdefault(rd.rule, []).append(rd.id)
    for rule_name in VECTOR_RULES:
        entry = rules_entries.setdefault(
            rule_name,
            {
                "rule": rule_name,
                "index": VECTOR_RULES.index(rule_name),
                "category": "",
                "description": "",
                "allowed_metadata_keys": list(GLOBAL_METADATA_KEYS),
                "emitted_by": [],
                "never_emitted_by_design": False,
                "metadata_key_types": {},
            },
        )
        entry["emitted_by"] = sorted(set(emitted.get(rule_name, [])))
    return cat


def compile_rulepack(
    rules_dir: str | Path,
    *,
    stages: Optional[Mapping[str, Any]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
    layout: LayoutSpec = LAYOUT_V3,
    rule_docs: Optional[Sequence[RuleDoc]] = None,
    tables: Optional[Mapping[str, Any]] = None,
    strict: bool = True,
) -> CompiledRulePack:
    """Compile rule documents (and stages/catalog) into a CompiledRulePack."""
    root = Path(rules_dir)
    st = dict(stages) if stages is not None else _load_stages_for(root)
    cat = dict(catalog) if catalog is not None else load_catalog(root)
    if rule_docs is None:
        rule_docs = load_rule_docs_safe(root / "rules")
    docs = [d if isinstance(d, RuleDoc) else RuleDoc.from_dict(d) for d in rule_docs]

    issues: List[Issue] = []
    for rd in docs:
        issues.extend(validate_rule_doc(rd, stages=st, catalog=cat, layout=layout))
    stage_ids = {str(s.get("id")) for s in st.get("stages", [])} | {"normalize"}
    for rd in docs:
        if rd.stage not in stage_ids:
            # already reported by validate_rule_doc; keep guard
            pass
    errs = [i for i in issues if i.is_error]
    if strict and errs:
        raise CompileError(errs, "rule validation failed")

    stage_order = {str(s.get("id")): int(s.get("order", i)) for i, s in enumerate(st.get("stages", []))}
    runtime_rules = sorted(
        [d for d in docs if not d.build_only],
        key=lambda r: (stage_order.get(r.stage, 999), -int(r.priority), r.id),
    )
    action_tables: Dict[str, Any] = {}
    for rd in runtime_rules:
        on_stop = _normalize_action_map(rd.action_map("on_stop"))
        on_start = _normalize_action_map(rd.action_map("on_start"))
        if on_stop or on_start:
            action_tables[rd.id] = {"on_stop": on_stop, "on_start": on_start}

    predicate_index = _build_predicate_index(runtime_rules, stage_order, tables)
    effective_catalog = _derive_catalog(cat, runtime_rules)
    provenance_digest = canonical_sha256(
        [
            {"id": rd.id, "provenance": rd.provenance.to_dict()}
            for rd in sorted(runtime_rules, key=lambda r: r.id)
        ]
    )
    source_hashes: Dict[str, str] = {}
    provenance_refs: Dict[str, str] = {}
    for rd in docs:
        provenance_refs[rd.id] = rd.provenance_ref
        if rd.source_path:
            p = Path(rd.source_path)
            if p.is_file():
                rel = _rel_source_path(p, root)
                source_hashes[rel] = sha256_file(p)

    pack_payload: Dict[str, Any] = {
        "schema": RULEPACK_SCHEMA_VERSION,
        "rule_set_version": RULE_SET_VERSION,
        "schema_version": SCHEMA_VERSION,
        "engine_version": ENGINE_VERSION,
        "compiler_version": ENGINE_VERSION,
        "layout_version": layout.version,
        "stages": copy.deepcopy(list(st.get("stages", []))),
        "exclusive_groups": copy.deepcopy(dict(st.get("exclusive_groups", {}))),
        "rules": [rd.to_dict() for rd in runtime_rules],
        "predicate_index": predicate_index,
        "rule_index": {name: i for i, name in enumerate(layout.rule_names)},
        "catalog": effective_catalog,
        "action_tables": action_tables,
        "provenance_digest": provenance_digest,
        "source_hashes": {k: source_hashes[k] for k in sorted(source_hashes)},
        "provenance_refs": {k: provenance_refs[k] for k in sorted(provenance_refs)},
    }
    sha = canonical_sha256(pack_payload)
    full = dict(pack_payload)
    full["sha256"] = sha
    return CompiledRulePack.from_dict(full)


def rulepack_sha256(pack: Any) -> str:
    """Deterministic sha256 of a compiled rulepack payload (excluding sha field)."""
    if isinstance(pack, CompiledRulePack):
        payload = pack.to_dict()
        payload.pop("sha256", None)
        return canonical_sha256(payload)
    if isinstance(pack, Mapping):
        payload = dict(pack)
        payload.pop("sha256", None)
        return canonical_sha256(payload)
    raise TypeError(f"unsupported rulepack type {type(pack).__name__}")


def _rel_source_path(p: Path, root: Path) -> str:
    try:
        rel = p.resolve().relative_to(root.resolve())
        return f"rules/{rel.as_posix()}"
    except Exception:
        return p.name


def _load_stages_for(root: Path) -> Dict[str, Any]:
    stages_path = root / "stages.yaml"
    if stages_path.is_file():
        return load_stages(stages_path)
    return load_stages()


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------
def _compute_enabled_rule_ids(profile: Any, rule_ids: Sequence[str]) -> Tuple[List[str], List[Issue]]:
    issues: List[Issue] = []
    rule_set = set(rule_ids)
    en = getattr(profile, "rule_enablement", None)
    if en is None:
        return sorted(rule_set), issues
    default = bool(en.get("default", True))
    enabled = set(rule_set) if default else set()
    pid = getattr(profile, "id", "?")
    for rid in en.get("enable") or []:
        if rid in rule_set:
            enabled.add(rid)
        else:
            issues.append(Issue("error", "L-08", f"rule_enablement.enable unknown rule id {rid!r}", f"profiles/{pid}"))
    for rid in en.get("disable") or []:
        if rid in rule_set:
            enabled.discard(rid)
        else:
            issues.append(Issue("error", "L-08", f"rule_enablement.disable unknown rule id {rid!r}", f"profiles/{pid}"))
    return sorted(enabled), issues


def _resolved_tables_for(profile: Any, tables: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Issue]]:
    out: Dict[str, Any] = {}
    issues: List[Issue] = []
    pid = getattr(profile, "id", "?")
    for tid in getattr(profile, "tables", []) or []:
        td = tables.get(tid)
        if td is None:
            issues.append(Issue("error", "L-08", f"profile references missing table {tid!r}", f"profiles/{pid}"))
            continue
        body = td.to_dict() if isinstance(td, TableDoc) else dict(td)
        data = {k: v for k, v in body.items() if k not in ("schema", "id", "kind")}
        data_inline = dict(data)
        data_inline["kind"] = body.get("kind")
        out[tid] = {
            "digest": canonical_sha256(body),
            "data": data_inline,
        }
    return out, issues


def compile_profiles(
    rules_dir: str | Path,
    rulepack: CompiledRulePack,
    tables: Mapping[str, Any],
    *,
    profile_docs: Optional[Sequence[ProfileDoc]] = None,
    strict: bool = True,
) -> Dict[str, CompiledProfile]:
    root = Path(rules_dir)
    if profile_docs is None:
        profile_docs = load_profile_docs_safe(root / "profiles")
    rule_ids = [r.id for r in rulepack.rules]
    rules_by_id = {r.id: r for r in rulepack.rules}
    issues: List[Issue] = []
    out: Dict[str, CompiledProfile] = {}
    for pdoc in profile_docs:
        p = pdoc if isinstance(pdoc, ProfileDoc) else ProfileDoc.from_dict(pdoc)
        issues.extend(validate_profile_doc(p))
        if p.id in out:
            issues.append(Issue("error", "L-08", f"duplicate profile id {p.id!r}", p.id))
        src_raw = p.to_dict()
        src_hash = canonical_sha256(src_raw)
        enabled, en_issues = _compute_enabled_rule_ids(p, rule_ids)
        issues.extend(en_issues)
        emitted_supported = {
            rules_by_id[rid].rule
            for rid in enabled
            if rid in rules_by_id and rules_by_id[rid].rule
        }
        declared_supported = set(p.rule_confidence.keys()) | set(p.rule_citations.keys())
        if declared_supported:
            supported = sorted(declared_supported)
        else:
            supported = sorted(emitted_supported)
        # Compiled enabled_rule_ids lists enabled rule document ids; also
        # include the enabled vector rule names so profile-vs-supported
        # audits can intersect them directly (harmless for evaluation).
        enabled_compiled = sorted(set(enabled) | set(supported))
        resolved_tables, tbl_issues = _resolved_tables_for(p, tables)
        issues.extend(tbl_issues)
        compiled_raw: Dict[str, Any] = {
            "schema": PROFILE_COMPILED_SCHEMA_VERSION,
            "profile_version": 2,
            "rule_set_version": RULE_SET_VERSION,
            "layout_version": LAYOUT_VERSION_V3,
            "id": p.id,
            "metadata": copy.deepcopy(p.metadata),
            "madd_policy": copy.deepcopy(p.madd_policy),
            "features": copy.deepcopy(p.features),
            "tables": list(p.tables),
            # Table bodies live once in tables.json.gz; do not duplicate the
            # full table data inside every compiled profile (size budget).
            "resolved_tables": {},
            "enabled_rule_ids": enabled_compiled,
            "supported_rules": supported,
            "optional_faces": copy.deepcopy(p.optional_faces),
            "overlay": p.overlay,
            "overlay_ref": p.overlay,
            "rule_confidence": copy.deepcopy(p.rule_confidence),
            "rule_citations": copy.deepcopy(p.rule_citations),
            "conflicts": copy.deepcopy(p.conflicts),
            "deferred_rules": copy.deepcopy(p.deferred_rules),
            "provenance": copy.deepcopy(p.provenance),
            "farsh_overlay_coverage": copy.deepcopy(p.farsh_overlay_coverage),
            "hash": src_hash,
            "source_hash": src_hash,
        }
        if p.rule_enablement is not None:
            compiled_raw["rule_enablement"] = copy.deepcopy(p.rule_enablement)
        if getattr(p, "notes", None):
            compiled_raw["notes"] = p.notes
        out[p.id] = CompiledProfile.from_dict(compiled_raw)
    errs = [i for i in issues if i.is_error]
    if strict and errs:
        raise CompileError(errs, "profile validation failed")
    return out


# ---------------------------------------------------------------------------
# Overlay locator resolution (L-13)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _cached_parse_text(text: str):
    from ..kernel.tokenizer import parse_canonical, default_letters

    stream = parse_canonical(text, letters=default_letters(), ayah_end_pause=False)
    return (tuple(stream.tokens), tuple(stream.word_objects()), text)

def _validate_overlay_locators(
    overlay_docs: Sequence[Any],
    out_dir: str | Path,
) -> List[Issue]:
    """Resolve overlay rule_ops / word_ops / optional_faces locators on the
    base profile's effective text when the base pack is available (L-13)."""
    issues: List[Issue] = []
    try:
        from ..kernel.store import V3Store
        from ..kernel.tokenizer import parse_canonical, default_letters
        from ..kernel.keys import lex_key, loose_key
    except Exception:
        return issues
    if not overlay_docs:
        return issues
    store = V3Store(out_dir)
    base = "hafs"
    if not store.has_pack(base):
        return issues
    pack = store._pack_raw(base)
    if pack is None:
        return issues

    from ..kernel.store import apply_overlay_cleanup

    cache: Dict[Tuple[str, int, int, bool], Any] = {}
    text_cache: Dict[str, Any] = {}

    _fold_map = {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ء": "ا", "ٔ": "ء",
        "ؤ": "و", "ئ": "ي", "ى": "ي", "ة": "ه",
    }

    def _letters_compatible(expected: Any, actual: str) -> bool:
        if expected is None:
            return True
        exp = str(expected)
        if exp == actual:
            return True
        if len(exp) == 1 and len(actual) == 1:
            return _fold_map.get(exp, exp) == _fold_map.get(actual, actual)
        return False

    # Pre-index overlay ops by (sura, ayah) once (avoids O(ops) per lookup).
    op_index: Dict[str, Tuple[Dict[Tuple[int, int], List[dict]], Dict[Tuple[int, int], List[dict]]]] = {}
    for od in overlay_docs:
        d = od if isinstance(od, Mapping) else od.to_dict()
        dmap: Dict[Tuple[int, int], List[dict]] = {}
        wmap: Dict[Tuple[int, int], List[dict]] = {}
        for entry in d.get("delete_tokens") or []:
            loc = entry.get("locator") if isinstance(entry.get("locator"), Mapping) else entry
            try:
                dmap.setdefault((int(loc.get("sura")), int(loc.get("ayah"))), []).append(entry)
            except (TypeError, ValueError):
                pass
        for entry in d.get("word_ops") or []:
            loc = entry.get("locator") if isinstance(entry.get("locator"), Mapping) else entry
            try:
                wmap.setdefault((int(loc.get("sura")), int(loc.get("ayah"))), []).append(entry)
            except (TypeError, ValueError):
                pass
        op_index[str(d.get("id"))] = (dmap, wmap)

    def _tokenize_cached(text: str):
        eff = text_cache.get(text)
        if eff is None:
            eff = _cached_parse_text(text)
            text_cache[text] = eff
        return eff

    def _eff(overlay_doc: Mapping[str, Any], sura: int, ayah: int, *, apply_cleanup: bool = True):
        key = (str(overlay_doc.get("id")), int(sura), int(ayah), bool(apply_cleanup))
        if key in cache:
            return cache[key]
        look = store._pack_text_lookup(pack, int(sura), int(ayah))
        if look is None:
            cache[key] = None
            return None
        text = look[0]
        if apply_cleanup:
            dmap, wmap = op_index.get(str(overlay_doc.get("id")), ({}, {}))
            dels = dmap.get((int(sura), int(ayah)), [])
            wops = wmap.get((int(sura), int(ayah)), [])
            if dels or wops:
                try:
                    text = apply_overlay_cleanup(text, dels, wops)
                except Exception:
                    pass
        eff = _tokenize_cached(text)
        cache[key] = eff
        return eff

    def _resolve(overlay_doc: Mapping[str, Any], loc: Any, *, apply_cleanup: bool = True) -> Optional[int]:
        if not isinstance(loc, Mapping):
            return None
        sura = loc.get("sura")
        ayah = loc.get("ayah")
        if not isinstance(sura, int) or not isinstance(ayah, int):
            return None
        eff = _eff(overlay_doc, sura, ayah, apply_cleanup=apply_cleanup)
        if eff is None:
            return None
        # Prefer strict contract locator fields (word_key/word_occurrence or
        # word_index + letter_offset) over the optional cached token_idx; the
        # latter may be stale after overlay word_ops.
        loc = dict(loc)
        loc.pop("token_idx", None)
        if eff is None:
            return None
        tokens, words, _text = eff
        if loc.get("token_idx") is not None:
            try:
                idx = int(loc["token_idx"])
            except (TypeError, ValueError):
                return None
            if 0 <= idx < len(tokens):
                if loc.get("letter") and not _letters_compatible(loc["letter"], tokens[idx].letter):
                    return None
                return idx
            return None
        word = None
        if loc.get("word_index") is not None or loc.get("word_idx") is not None:
            wi = loc.get("word_index", loc.get("word_idx"))
            try:
                wi = int(wi)
            except (TypeError, ValueError):
                return None
            if 0 <= wi < len(words):
                word = words[wi]
        elif loc.get("word_key") is not None or loc.get("word") is not None:
            raw = loc.get("word_key") if loc.get("word_key") is not None else loc.get("word")
            if isinstance(raw, int):
                if 0 <= raw < len(words):
                    word = words[raw]
            elif isinstance(raw, str):
                occ = int(loc.get("word_occurrence", 0) or 0)
                seen = 0
                wl, wlo = lex_key(raw), loose_key(raw)
                for w in words:
                    if w.lex_key == wl or (loc.get("word") is not None and w.loose_key == wlo):
                        if seen == occ:
                            word = w
                            break
                        seen += 1
        if word is None:
            return None
        wt = tokens[word.first : word.last + 1]
        if loc.get("letter_offset") is not None:
            try:
                off = int(loc["letter_offset"])
            except (TypeError, ValueError):
                return None
            if off < 0 or off >= len(wt):
                return None
            tok = wt[off]
        elif loc.get("letter"):
            glyph = str(loc["letter"])
            occ = int(loc.get("letter_occurrence", 0) or 0)
            seen = 0
            tok = None
            for t in wt:
                if t.letter == glyph:
                    if seen == occ:
                        tok = t
                        break
                    seen += 1
            if tok is None:
                return None
        else:
            tok = wt[0] if wt else None
        if tok is None:
            return None
        if loc.get("letter") and not _letters_compatible(loc["letter"], tok.letter):
            return None
        return tok.idx

    for od in overlay_docs:
        doc = od if isinstance(od, Mapping) else od.to_dict()
        oid = str(doc.get("id", "?"))
        base_id = str(doc.get("base", "hafs"))
        if base_id != base:
            continue
        base_path = f"overlays/{oid}"
        for i, op in enumerate(doc.get("rule_ops") or []):
            loc = op.get("locator") if isinstance(op, Mapping) else None
            if _resolve(doc, loc, apply_cleanup=True) is None:
                issues.append(Issue("error", "L-13", f"rule_ops[{i}] locator does not resolve on {base} effective text: {loc}", base_path))
        for i, entry in enumerate(doc.get("optional_faces") or []):
            loc = entry.get("locator") if isinstance(entry, Mapping) else None
            if _resolve(doc, loc, apply_cleanup=True) is None:
                issues.append(Issue("error", "L-13", f"optional_faces[{i}] locator does not resolve on {base} effective text: {loc}", base_path))
        for i, op in enumerate(doc.get("word_ops") or []):
            loc = op.get("locator") if isinstance(op, Mapping) else None
            if _resolve(doc, loc, apply_cleanup=False) is None:
                issues.append(Issue("error", "L-13", f"word_ops[{i}] locator does not resolve on {base} effective text: {loc}", base_path))
    return issues


# ---------------------------------------------------------------------------
# Full compile
# ---------------------------------------------------------------------------
def _dedupe_issues(issues: Iterable[Issue]) -> List[Issue]:
    seen = set()
    out: List[Issue] = []
    for i in issues:
        key = (i.level, i.code, i.message, i.path)
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    out.sort(key=lambda i: (0 if i.is_error else 1, i.code, i.path, i.message))
    return out


def _apply_incomplete_mode(issues: List[Issue]) -> List[Issue]:
    patterns = (
        "no fixtures",
        "no positive fixture",
        "no negative fixture",
        "no rule document",
        "not enabled in any profile",
        "has no positive fixture",
    )
    out: List[Issue] = []
    for i in issues:
        if i.is_error and i.code in ("L-05", "L-17", "L-22") and any(
            p in i.message for p in patterns
        ):
            out.append(Issue("warning", i.code, i.message + " (incomplete mode)", i.path))
        else:
            out.append(i)
    return out


def _tables_doc_payload(tables: Mapping[str, TableDoc]) -> Dict[str, Any]:
    return {
        "schema": TABLE_SCHEMA_VERSION,
        "rule_set_version": RULE_SET_VERSION,
        "tables": {tid: tables[tid].to_dict() for tid in sorted(tables)},
    }


def _profiles_doc_payload(profiles: Mapping[str, CompiledProfile]) -> Dict[str, Any]:
    return {
        "schema": PROFILE_COMPILED_SCHEMA_VERSION,
        "rule_set_version": RULE_SET_VERSION,
        "profiles": {pid: profiles[pid].to_dict() for pid in sorted(profiles)},
    }


def _build_lock(
    *,
    pack: CompiledRulePack,
    profiles: Mapping[str, CompiledProfile],
    tables: Mapping[str, TableDoc],
    catalog: Mapping[str, Any],
    stages: Mapping[str, Any],
    artifacts: Mapping[str, Dict[str, Any]],
    manifest_data_sha: str,
    fixtures: Sequence[FixtureDoc],
    counts: Mapping[str, Any],
) -> Dict[str, Any]:
    rules_by_id = {r.id: r for r in pack.rules}
    fixture_dicts = sorted(
        (f.to_dict() for f in fixtures),
        key=lambda d: (str(d.get("rule_id", "")), str(d.get("id", ""))),
    )
    return {
        "schema": "tajweed-rulepack-lock/1",
        "rule_set_version": RULE_SET_VERSION,
        "layout_version": LAYOUT_VERSION_V3,
        "rulepack_sha256": pack.sha256,
        "rule_ids": sorted(rules_by_id),
        "rules": {
            rid: {
                "rule": rules_by_id[rid].rule,
                "stage": rules_by_id[rid].stage,
                "priority": rules_by_id[rid].priority,
                "exclusive_group": rules_by_id[rid].exclusive_group,
                "hash": canonical_sha256(rules_by_id[rid].to_dict()),
                "deprecated_in": rules_by_id[rid].deprecated_in,
                "replaced_by": rules_by_id[rid].replaced_by,
            }
            for rid in sorted(rules_by_id)
        },
        "artifacts": {k: dict(artifacts[k]) for k in sorted(artifacts)},
        "catalog_digest": canonical_sha256(catalog),
        "stages_digest": canonical_sha256(stages),
        "provenance_digest": pack.provenance_digest,
        "fixtures": {
            "count": len(fixtures),
            "digest": canonical_sha256(fixture_dicts),
        },
        "manifest_data_sha256": manifest_data_sha,
        "counts": dict(counts),
    }


def compile_all(
    rules_dir: str | Path,
    out_dir: str | Path,
    *,
    strict: bool = True,
    allow_incomplete: bool = False,
    write: bool = True,
    write_lock: bool = True,
    run_fixture_checks: bool = False,
    data_dir: Optional[str | Path] = None,
    fixture_docs: Optional[Sequence[FixtureDoc]] = None,
) -> CompileReport:
    """Compile rules/profiles/tables, validate/lint, and write data/engine artifacts."""
    root = Path(rules_dir)
    out = Path(out_dir)
    report = CompileReport()

    stages = _load_stages_for(root)
    report.issues.extend(
        Issue("error", "L-01", err, "rules/stages.yaml")
        for err in validate_document(stages, STAGES_SCHEMA_VERSION)
    )
    catalog = load_catalog(root)
    rule_docs = load_rule_docs_safe(root / "rules")
    profile_docs = load_profile_docs_safe(root / "profiles")
    table_docs_raw = load_table_docs_safe(root / "tables")
    overlay_docs = load_overlay_docs_safe(root / "overlays")
    fixtures: List[FixtureDoc] = load_fixture_docs_safe(root / "fixtures")
    if fixture_docs:
        for f in fixture_docs:
            fixtures.append(f if isinstance(f, FixtureDoc) else FixtureDoc.from_dict(f))

    # Tables (normalize + validate)
    tables: Dict[str, TableDoc] = {}
    for raw_td in table_docs_raw:
        td = _normalize_table_doc(raw_td)
        if td.id in tables:
            report.issues.append(Issue("error", "L-01", f"duplicate table id {td.id!r}", td.id))
        report.issues.extend(validate_table_doc(td))
        tables[td.id] = td

    # Overlays (structural + locator resolution on the base effective text)
    for od in overlay_docs:
        report.issues.extend(validate_overlay_doc(od))
    report.issues.extend(_validate_overlay_locators(overlay_docs, out))

    # Rules
    for rd in rule_docs:
        report.issues.extend(validate_rule_doc(rd, stages=stages, catalog=catalog))

    # Existing lock (for L-02 id stability)
    lock_path = root / "rulepack.lock.json"
    existing_lock = None
    if lock_path.is_file():
        try:
            existing_lock = read_json(lock_path)
        except Exception:
            existing_lock = None

    try:
        pack = compile_rulepack(
            root,
            stages=stages,
            catalog=catalog,
            rule_docs=rule_docs,
            tables=tables,
            strict=False,
        )
        profiles = compile_profiles(
            root,
            pack,
            tables,
            profile_docs=profile_docs,
            strict=False,
        )
    except CompileError as exc:
        report.issues.extend(exc.issues)
        report.ok = False
        report.issues = _dedupe_issues(report.issues)
        if strict and not allow_incomplete:
            errs = report.errors
            if errs:
                raise CompileError(errs)
        return report

    report.rulepack = pack
    report.profiles = profiles
    report.tables = tables

    # Fixture report (optional full-embedder pass)
    fixture_report = None
    if run_fixture_checks and fixtures:
        try:
            from .fixtures import run_fixtures

            fixture_report = run_fixtures(
                pack,
                profiles,
                tables,
                fixtures,
                data_dir=data_dir,
                rules_dir=root,
            )
            report.fixture_report = fixture_report
        except Exception as exc:  # pragma: no cover - defensive
            report.issues.append(Issue("warning", "L-15", f"fixture runner skipped: {exc}", "fixtures"))

    # Lint
    lint_issues = lint_rulepack(
        pack,
        profiles,
        tables,
        fixture_docs=fixtures,
        lock=existing_lock,
        catalog=catalog,
        stages=stages,
        layout=LAYOUT_V3,
        rules_dir=root,
        fixture_report=fixture_report,
    )
    report.issues.extend(lint_issues)
    report.issues = _dedupe_issues(report.issues)
    if allow_incomplete:
        report.issues = _apply_incomplete_mode(report.issues)
    errs = report.errors
    if errs and strict:
        report.ok = False
        raise CompileError(errs)

    # Build artifacts bytes (deterministic)
    pack_dict = pack.to_dict()
    tables_payload = _tables_doc_payload(tables)
    profiles_payload = _profiles_doc_payload(profiles)
    rulepack_bytes = gz_json_bytes(pack_dict)
    profiles_bytes = gz_json_bytes(profiles_payload)
    tables_bytes = gz_json_bytes(tables_payload)
    artifacts = {
        "rulepack.json.gz": rulepack_bytes,
        "profiles.json.gz": profiles_bytes,
        "tables.json.gz": tables_bytes,
    }
    artifact_meta = {
        "rulepack.json.gz": {"sha256": sha256_bytes(rulepack_bytes), "bytes": len(rulepack_bytes)},
        "profiles.json.gz": {"sha256": sha256_bytes(profiles_bytes), "bytes": len(profiles_bytes)},
        "tables.json.gz": {"sha256": sha256_bytes(tables_bytes), "bytes": len(tables_bytes)},
    }

    manifest = build_manifest(
        out,
        overrides=artifacts,
        write=False,
    )
    counts = dict(manifest.get("counts") or {})
    lock = _build_lock(
        pack=pack,
        profiles=profiles,
        tables=tables,
        catalog=pack.catalog,
        stages={"schema": stages.get("schema"), "stages": stages.get("stages"), "exclusive_groups": stages.get("exclusive_groups")},
        artifacts=artifact_meta,
        manifest_data_sha=str(manifest.get("data_sha256", "")),
        fixtures=fixtures,
        counts=counts,
    )
    manifest_bytes = canonical_json(manifest) + b"\n"
    lock_bytes = canonical_json(lock) + b"\n"

    report.artifacts = {**artifacts, "MANIFEST.json": manifest_bytes}
    report.manifest_bytes = manifest_bytes
    report.lock_bytes = lock_bytes
    report.manifest = manifest
    report.lock = lock
    report.rulepack_sha256 = pack.sha256
    report.profiles_sha256 = artifact_meta["profiles.json.gz"]["sha256"]
    report.tables_sha256 = artifact_meta["tables.json.gz"]["sha256"]
    report.data_sha256 = str(manifest.get("data_sha256", ""))
    report.counts = counts
    report.ok = not errs

    if write:
        out.mkdir(parents=True, exist_ok=True)
        write_gz_json(out / "rulepack.json.gz", pack_dict)
        write_gz_json(out / "profiles.json.gz", profiles_payload)
        write_gz_json(out / "tables.json.gz", tables_payload)
        # build manifest now that artifacts are on disk
        manifest = build_manifest(out, write=True)
        manifest_bytes = (out / "MANIFEST.json").read_bytes()
        # recompute lock with final manifest digest (should equal dry-run value)
        lock = _build_lock(
            pack=pack,
            profiles=profiles,
            tables=tables,
            catalog=pack.catalog,
            stages={"schema": stages.get("schema"), "stages": stages.get("stages"), "exclusive_groups": stages.get("exclusive_groups")},
            artifacts=artifact_meta,
            manifest_data_sha=str(manifest.get("data_sha256", "")),
            fixtures=fixtures,
            counts=counts,
        )
        lock_bytes = canonical_json(lock) + b"\n"
        report.manifest = manifest
        report.lock = lock
        report.manifest_bytes = manifest_bytes
        report.lock_bytes = lock_bytes
        report.data_sha256 = str(manifest.get("data_sha256", ""))
        report.written.extend(
            [str(out / "rulepack.json.gz"), str(out / "profiles.json.gz"), str(out / "tables.json.gz"), str(out / "MANIFEST.json")]
        )
        if write_lock:
            write_canonical_json(lock_path, lock)
            report.written.append(str(lock_path))
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _check_artifacts(report: CompileReport, rules_dir: Path, out_dir: Path) -> List[str]:
    problems: List[str] = []
    expected_files = {
        "rulepack.json.gz": report.artifacts.get("rulepack.json.gz", b""),
        "profiles.json.gz": report.artifacts.get("profiles.json.gz", b""),
        "tables.json.gz": report.artifacts.get("tables.json.gz", b""),
        "MANIFEST.json": report.manifest_bytes,
    }
    for rel, expected in expected_files.items():
        p = out_dir / rel
        if not p.is_file():
            problems.append(f"missing compiled artifact: {p}")
            continue
        actual = p.read_bytes()
        if actual != expected:
            problems.append(f"compiled artifact differs from recompilation: {rel}")
    lock_path = rules_dir / "rulepack.lock.json"
    if not lock_path.is_file():
        problems.append(f"missing lock file: {lock_path}")
    else:
        if lock_path.read_bytes() != report.lock_bytes:
            problems.append(f"lock file differs from recompilation: {lock_path}")
    # manifest verification against disk
    for err in verify_manifest(out_dir):
        problems.append(err)
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tajweed_embeddings.dsl.compiler",
        description="Compile the Tajweed v3 rule DSL into deterministic rulepack artifacts.",
    )
    parser.add_argument("--rules-dir", default=str(default_rules_dir()))
    parser.add_argument("--out-dir", default=str(default_out_dir()))
    parser.add_argument("--check", action="store_true", help="verify deterministic compile + lock match")
    parser.add_argument("--allow-incomplete", action="store_true", help="downgrade missing-rule/fixture lints to warnings")
    parser.add_argument("--run-fixtures", action="store_true", help="run the fixture suite (requires text packs)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--json", action="store_true", help="print machine-readable report")
    args = parser.parse_args(argv)

    rules_dir = Path(args.rules_dir)
    out_dir = Path(args.out_dir)
    try:
        if args.check:
            report = compile_all(
                rules_dir,
                out_dir,
                strict=False,
                allow_incomplete=args.allow_incomplete,
                write=False,
                run_fixture_checks=args.run_fixtures,
            )
            errs = report.errors
            problems = _check_artifacts(report, rules_dir, out_dir) if not errs else []
            ok = not errs and not problems
            if args.json:
                print(json.dumps({
                    "ok": ok,
                    "issues": [i.to_dict() for i in report.issues],
                    "problems": problems,
                    "rulepack_sha256": report.rulepack_sha256,
                }, ensure_ascii=False))
            else:
                for i in report.issues:
                    print(str(i), file=sys.stderr if i.is_error else sys.stdout)
                for prob in problems:
                    print(f"ERROR: {prob}", file=sys.stderr)
                if ok:
                    print(f"OK: deterministic compile matches artifacts (rulepack sha256 {report.rulepack_sha256})")
            return 0 if ok else 1

        report = compile_all(
            rules_dir,
            out_dir,
            strict=True,
            allow_incomplete=args.allow_incomplete,
            write=True,
            run_fixture_checks=args.run_fixtures,
        )
        if args.json:
            print(json.dumps({
                "ok": report.ok,
                "issues": [i.to_dict() for i in report.issues],
                "rulepack_sha256": report.rulepack_sha256,
                "data_sha256": report.data_sha256,
                "counts": report.counts,
                "written": report.written,
            }, ensure_ascii=False))
        elif not args.quiet:
            for i in report.issues:
                print(str(i))
            print(
                f"compiled {report.counts.get('rules', 0)} rules, "
                f"{report.counts.get('profiles', 0)} profiles, "
                f"{report.counts.get('tables', 0)} tables -> {out_dir} "
                f"(rulepack sha256 {report.rulepack_sha256})"
            )
        return 0
    except CompileError as exc:
        if args.json:
            print(json.dumps({
                "ok": False,
                "issues": [i.to_dict() for i in exc.issues],
            }, ensure_ascii=False))
        else:
            for i in exc.issues:
                print(str(i), file=sys.stderr)
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - CLI robustness
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CompileError",
    "CompileReport",
    "compile_all",
    "compile_rulepack",
    "compile_profiles",
    "compile_tables",
    "rulepack_sha256",
    "default_rules_dir",
    "default_out_dir",
    "main",
]
