"""Profile / table / overlay / optional-face / supported-rules tests
(architecture §3.8-§3.10, §5.1, §6, §8.1).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import helpers as H


# v2.3 madd counts reference (research/acceptance tests); values unchanged in v3
# except documented items. Order: munfasil, muttasil, badal, madd_6, madd_246, silat.
MADD_COUNTS_V2 = {
    "hafs": ([4, 5], [4, 5], [2], [6], [2, 4, 6], [0]),
    "shubah": ([4, 5], [4, 5], [2], [6], [2, 4, 6], [0]),
    "warsh": ([6], [6], [2, 4, 6], [6], [2, 4, 6], [6]),
    "qalun": ([2, 4], [4], [2], [6], [2, 4, 6], [0, 2, 4]),
    "bazzi": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "qunbul": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "duri_abu_amr": ([2, 4], [4], [2], [6], [2, 4, 6], [0]),
    "susi": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "hisham": ([2, 4], [4], [2], [6], [2, 4, 6], [0]),
    "ibn_dhakwan": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "khalaf_an_hamza": ([6], [6], [2], [6], [2, 4, 6], [0]),
    "khallad": ([6], [6], [2], [6], [2, 4, 6], [0]),
    "abu_al_harith": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "duri_kisai": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "ibn_wardan": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "ibn_jammaz": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "ruways": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "rawh": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "ishaq": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "idris": ([4], [4], [2], [6], [2, 4, 6], [0]),
}
MADD_KEYS = ("madd_munfasil", "madd_muttasil", "madd_badal", "madd_6", "madd_246", "silat")


def _profiles_source() -> dict:
    H.require_profiles()
    out = {}
    for path in H.iter_profile_yaml_files():
        doc = H.load_yaml_one(path)
        assert isinstance(doc, dict)
        out[doc.get("id")] = (doc, path)
    return out


def _compiled_profiles() -> dict:
    H.require_compiled_data()
    data = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")
    raw = data.get("profiles", data) if isinstance(data, dict) else data
    if isinstance(raw, dict):
        return raw
    return {p.get("id"): p for p in raw if isinstance(p, dict)}


def _table_docs():
    H.require_tables()
    docs = {}
    for path in H.iter_table_yaml_files():
        for doc in H.load_yaml_docs(path):
            if isinstance(doc, dict) and doc.get("id"):
                docs[doc["id"]] = (doc, path)
    return docs


def _v2_profiles():
    p = H.DATA_DIR / "riwayat" / "profiles.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("profiles", data)


# ---------------------------------------------------------------------------
# Profile coverage / madd policy / table references
# ---------------------------------------------------------------------------
def test_profiles_source_and_compiled_cover_all_20():
    src = _profiles_source()
    assert set(src) == set(H.PROFILES_20), (
        f"source profiles mismatch: missing={set(H.PROFILES_20) - set(src)} extra={set(src) - set(H.PROFILES_20)}"
    )
    comp = _compiled_profiles()
    assert set(comp) == set(H.PROFILES_20)
    for rid in H.PROFILES_20:
        doc, _path = src[rid]
        assert doc.get("id") == rid
        assert doc.get("layout_version") == H.LAYOUT_VERSION_V3


def test_madd_policy_unchanged_vs_v2_reference():
    src = _profiles_source()
    comp = _compiled_profiles()
    v2 = _v2_profiles()
    problems = []
    for rid, row in MADD_COUNTS_V2.items():
        for target_name, target in (("source", src[rid][0]), ("compiled", comp[rid])):
            pol = target.get("madd_policy") or {}
            for key, expected in zip(MADD_KEYS, row):
                entry = pol.get(key) or {}
                counts = entry.get("counts")
                if list(counts or []) != list(expected):
                    problems.append((rid, target_name, key, "counts", counts, expected))
                default = entry.get("default")
                if default not in expected:
                    problems.append((rid, target_name, key, "default", default, expected))
                if v2 and rid in v2:
                    ref = (v2[rid].get("madd_policy") or {}).get(key) or {}
                    if ref.get("default") is not None and default != ref.get("default"):
                        problems.append((rid, target_name, key, "default!=v2", default, ref.get("default")))
    assert not problems, f"madd_policy mismatches: {problems[:10]}"


def test_profile_table_references_resolve_in_authored_tables():
    src = _profiles_source()
    tables = _table_docs()
    table_ids = set(tables)
    missing = []
    for rid, (doc, _path) in src.items():
        refs = doc.get("tables")
        if not isinstance(refs, list) or not refs:
            missing.append((rid, "no tables list"))
            continue
        for ref in refs:
            tid = ref.get("id") if isinstance(ref, dict) else ref
            if tid not in table_ids:
                missing.append((rid, tid))
    assert not missing, f"profile table references unresolved: {missing[:15]}"


# ---------------------------------------------------------------------------
# Table schemas and strict lexical normalization
# ---------------------------------------------------------------------------
def _iter_strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _iter_strings(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _iter_strings(v)


def test_tables_validate_and_lexical_entries_are_strict_keys():
    tables = _table_docs()
    assert tables, "no table documents"
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    layout = H.require_layout_v3()
    problems = []
    for tid, (doc, path) in tables.items():
        assert doc.get("schema") == H.TABLE_SCHEMA, tid
        assert doc.get("kind") in H.TABLE_KINDS, (tid, doc.get("kind"))
        fn = getattr(validator, "validate_table_doc", None)
        if fn is not None:
            issues = fn(doc, layout=layout)
            errs = H.error_issues(issues)
            if errs:
                problems.append((tid, [str(e) for e in errs[:3]]))
        # lexical word entries must already be strict lex_keys
        kind = doc.get("kind")
        candidates = []
        if kind == "lexical_set":
            for key in ("values", "entries", "words"):
                val = doc.get(key)
                if isinstance(val, list):
                    candidates.extend(x for x in val if isinstance(x, str))
        elif kind in ("word_rule_list", "exception_list"):
            for key in ("entries", "rules", "words", "values"):
                val = doc.get(key)
                if not isinstance(val, list):
                    continue
                for item in val:
                    if isinstance(item, str):
                        candidates.append(item)
                    elif isinstance(item, dict):
                        for wk in ("word", "lex_key"):
                            if isinstance(item.get(wk), str):
                                candidates.append(item[wk])
        for item in candidates:
            if not item or " " in item or len(item) < 2:
                continue
            if any(ch in item for ch in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ"):
                problems.append((tid, f"unnormalized diacritics in word entry {item!r}"))
            elif H.key(item) != item:
                problems.append((tid, f"entry {item!r} is not strict lex_key ({H.key(item)!r})"))
    assert not problems, f"table validation problems: {problems[:12]}"


def test_required_hafs_tables_have_expected_kinds():
    tables = _table_docs()
    expected = {
        "base/qalqalah_letters": {"letter_set", "letter_classes"},
        "base/ikhfa_letters": {"letter_set", "letter_classes"},
        "base/idgham_ghunnah_letters": {"letter_set", "letter_classes"},
        "base/idgham_no_ghunnah_letters": {"letter_set", "letter_classes"},
        "base/heavy_letters": {"letter_set", "letter_classes"},
        "base/allah_words": {"lexical_set", "word_rule_list"},
        "base/muqattaat": {"madd_table"},
        "base/farq_positions": {"locator_set", "fixed_positions"},
        "base/pause_precedence": {"pause_precedence"},
        "base/wasl": {"wasl_tables", "letter_classes", "lexical_set"},
        "hafs/sakt_positions": {"locator_set", "sakt_positions"},
        "hafs/small_seen": {"locator_set", "small_seen", "optional_face_catalog"},
        "hafs/imala_11_41": {"locator_set", "word_rule_list", "small_seen", "exception_list"},
        "hafs/ishmam_12_11": {"locator_set", "word_rule_list", "small_seen", "exception_list"},
        "hafs/tas_heel_41_44": {"locator_set", "word_rule_list", "small_seen", "exception_list"},
    }
    for tid, kinds in expected.items():
        assert tid in tables, f"missing table {tid}"
        doc = tables[tid][0]
        assert doc.get("kind") in kinds, (tid, doc.get("kind"), sorted(kinds))


def _locator_rows(doc: dict):
    for key in ("entries", "rows", "locators", "positions", "values"):
        val = doc.get(key)
        if isinstance(val, list):
            return [r for r in val if isinstance(r, dict)]
        if isinstance(val, dict):
            rows = []
            for k, v in val.items():
                if isinstance(v, dict):
                    row = dict(v)
                    row.setdefault("word_key", k)
                    rows.append(row)
            return rows
    return []


def test_locator_tables_resolve_on_hafs_effective_text():
    H.require_compiled_data()
    H.require_effective_builder("hafs")
    src = _profiles_source()
    hafs_tables = src["hafs"][0].get("tables") or []
    hafs_ids = [t.get("id") if isinstance(t, dict) else t for t in hafs_tables]
    tables = _table_docs()
    checked = 0
    problems = []
    for tid in hafs_ids:
        if tid not in tables:
            continue
        doc, _path = tables[tid]
        if doc.get("kind") not in ("locator_set", "sakt_positions", "small_seen", "fixed_positions"):
            continue
        rows = _locator_rows(doc)
        for row in rows:
            if "sura" not in row or "ayah" not in row:
                continue
            sura, ayah_no = int(row["sura"]), int(row["ayah"])
            try:
                ayah = H.build_effective("hafs", sura, ayah_no)
                word = H.resolve_word(
                    ayah,
                    word_key=row.get("word_key"),
                    word_occurrence=int(row.get("word_occurrence", 0) or 0),
                )
                off = row.get("letter_offset")
                if off is not None:
                    toks = H.word_tokens(ayah, word)
                    tok = toks[int(off)]
                    if row.get("letter") is not None and tok.letter != row["letter"]:
                        problems.append((tid, f"{sura}:{ayah_no}", row, f"letter {tok.letter!r}"))
                checked += 1
            except Exception as exc:
                problems.append((tid, f"{sura}:{ayah_no}", row, repr(exc)))
    assert checked > 0, "no hafs locator rows resolved"
    assert not problems, f"locator resolution failures: {problems[:10]}"


# ---------------------------------------------------------------------------
# Compiled overlays and optional faces
# ---------------------------------------------------------------------------
def _overlay_docs():
    H.require_compiled_data()
    out = {}
    for rid in H.OVERLAY_PROFILES:
        p = H.DATA_ENGINE_DIR / "overlays" / f"{rid}.json.gz"
        assert p.exists(), f"missing compiled overlay {p}"
        out[rid] = H.load_gz_json(p)
    return out


def test_compiled_overlays_schema_and_ops_valid():
    H.require_full_compiled_data()
    overlays = _overlay_docs()
    layout = H.require_layout_v3()
    problems = []
    for rid, doc in overlays.items():
        if doc.get("schema") != H.OVERLAY_COMPILED_SCHEMA:
            problems.append((rid, "schema", doc.get("schema")))
        if doc.get("id") != rid:
            problems.append((rid, "id", doc.get("id")))
        if doc.get("base") != "hafs":
            problems.append((rid, "base", doc.get("base")))
        if doc.get("profile_ref") != rid:
            problems.append((rid, "profile_ref", doc.get("profile_ref")))
        for i, op in enumerate(doc.get("rule_ops") or []):
            if op.get("mode") not in ("set", "clear", "override_haraka"):
                problems.append((rid, f"rule_ops[{i}].mode", op.get("mode")))
            if op.get("rule") not in layout.rule_names:
                problems.append((rid, f"rule_ops[{i}].rule", op.get("rule")))
            loc = op.get("locator") or {}
            if "sura" not in loc or "ayah" not in loc:
                problems.append((rid, f"rule_ops[{i}].locator", loc))
        for i, wop in enumerate(doc.get("word_ops") or []):
            loc = wop.get("locator") or {}
            if "sura" not in loc or "ayah" not in loc:
                problems.append((rid, f"word_ops[{i}].locator", loc))
            prov = wop.get("provenance") or {}
            if not prov.get("source") or not prov.get("confidence"):
                problems.append((rid, f"word_ops[{i}].provenance", prov))
            if not (wop.get("old_tokens") is not None and wop.get("new_tokens") is not None):
                problems.append((rid, f"word_ops[{i}] tokens missing"))
        for key in ("conflicts", "limitations"):
            assert isinstance(doc.get(key), (list, type(None))), (rid, key)
        for i, entry in enumerate(doc.get("optional_faces") or []):
            problems.extend(_face_entry_problems(rid, entry, layout, f"optional_faces[{i}]"))
    assert not problems, f"compiled overlay problems: {problems[:12]}"


def _face_entry_problems(owner, entry, layout, ctx=""):
    problems = []
    if not isinstance(entry, dict):
        return [(owner, ctx, "not a mapping")]
    rule = entry.get("rule")
    if not rule:
        problems.append((owner, ctx, "missing rule"))
    faces = entry.get("faces")
    if not isinstance(faces, list) or not faces:
        problems.append((owner, ctx, "faces missing/empty"))
        return problems
    names = [f.get("name") for f in faces if isinstance(f, dict)]
    default = entry.get("default_face")
    if default not in names:
        problems.append((owner, ctx, f"default_face {default!r} not in {names}"))
    if entry.get("confidence") not in ("high", "medium", "low"):
        problems.append((owner, ctx, f"confidence {entry.get('confidence')!r}"))
    if not entry.get("source"):
        problems.append((owner, ctx, "source missing"))
    loc = entry.get("locator") or {}
    for k in ("sura", "ayah", "word_key"):
        if k not in loc:
            problems.append((owner, ctx, f"locator missing {k}"))
    for f in faces:
        if not isinstance(f, dict):
            problems.append((owner, ctx, "face not mapping"))
            continue
        flags = f.get("flags") or {}
        if not isinstance(flags, dict):
            problems.append((owner, ctx, "flags not mapping"))
            continue
        for k, v in flags.items():
            if k not in layout.rule_names:
                problems.append((owner, ctx, f"invalid face flag {k!r}"))
            if v not in (0, 1):
                problems.append((owner, ctx, f"face flag {k} value {v!r}"))
    return problems


def test_optional_face_catalogs_in_profiles_and_overlays_valid_undeduped():
    H.require_full_compiled_data()
    layout = H.require_layout_v3()
    comp = _compiled_profiles()
    problems = []
    total = 0
    for rid, prof in comp.items():
        faces = prof.get("optional_faces") or []
        seen = set()
        for i, entry in enumerate(faces):
            probs = _face_entry_problems(rid, entry, layout, f"profile[{i}]")
            problems.extend(probs)
            loc = entry.get("locator") or {} if isinstance(entry, dict) else {}
            key = (
                loc.get("sura"),
                loc.get("ayah"),
                loc.get("word_key"),
                loc.get("letter_offset"),
                entry.get("rule") if isinstance(entry, dict) else None,
            )
            if key in seen:
                problems.append((rid, f"duplicate face entry {key}"))
            seen.add(key)
            total += 1
    for rid, doc in _overlay_docs().items():
        seen = set()
        for i, entry in enumerate(doc.get("optional_faces") or []):
            problems.extend(_face_entry_problems(rid, entry, layout, f"overlay[{i}]"))
            loc = entry.get("locator") or {} if isinstance(entry, dict) else {}
            key = (
                loc.get("sura"),
                loc.get("ayah"),
                loc.get("word_key"),
                loc.get("letter_offset"),
                entry.get("rule") if isinstance(entry, dict) else None,
            )
            if key in seen:
                problems.append((rid, f"duplicate overlay face entry {key}"))
            seen.add(key)
            total += 1
    assert total > 0, "no optional face catalog entries found anywhere"
    assert not problems, f"optional face catalog problems: {problems[:12]}"


# ---------------------------------------------------------------------------
# supported_rules / provenance honesty / emitted-rule audit sample
# ---------------------------------------------------------------------------
def test_supported_rules_computed_and_honest():
    H.require_full_compiled_data()
    comp = _compiled_profiles()
    v2 = _v2_profiles()
    hafs = comp["hafs"]
    assert set(hafs["supported_rules"]) == set(H.HAFS_SUPPORTED_RULES)
    assert not (set(hafs["supported_rules"]) & set(H.HAFS_DISABLED_RULES))
    problems = []
    for rid in H.PROFILES_20:
        p = comp[rid]
        supported = set(p.get("supported_rules") or [])
        if not supported:
            problems.append((rid, "empty supported_rules"))
        if v2 and rid in v2:
            baseline = set(v2[rid].get("supported_rules") or [])
            # D-24: Hafs unifies lam→rā idghām under idghaam_no_ghunnah, so
            # idghaam_mutaqaribayn is intentionally dropped from Hafs v3.
            allowed_dropped = {"idghaam_mutaqaribayn"} if rid == "hafs" else set()
            dropped = baseline - supported - allowed_dropped
            if dropped:
                problems.append((rid, f"dropped vs v2: {sorted(dropped)}"))
            extras = supported - baseline
            if rid != "hafs" and extras - {"optional_seen"}:
                problems.append((rid, f"new vs v2: {sorted(extras)}"))
        conf = p.get("rule_confidence") or {}
        cites = p.get("rule_citations") or {}
        if conf and not (supported <= set(conf)):
            problems.append((rid, f"rule_confidence missing {sorted(supported - set(conf))[:5]}"))
        if cites and not (supported <= set(cites)):
            problems.append((rid, f"rule_citations missing {sorted(supported - set(cites))[:5]}"))
        if not conf:
            problems.append((rid, "rule_confidence empty"))
        if not cites:
            problems.append((rid, "rule_citations empty"))
    assert not problems, f"supported_rules honesty problems: {problems[:12]}"


def test_profile_metadata_support_levels_and_honesty_fields():
    src = _profiles_source()
    for rid in H.PROFILES_20:
        doc = src[rid][0]
        meta = doc.get("metadata") or {}
        expected_level = "full" if rid in H.FULL_PACK_PROFILES else "overlay"
        assert meta.get("support_level") == expected_level, (rid, meta.get("support_level"))
        assert isinstance(meta.get("conflicts"), list), rid
        assert isinstance(meta.get("limitations"), (list, str)), rid
        assert meta.get("citations"), rid
        assert doc.get("overlay") is not None or rid in H.FULL_PACK_PROFILES, rid
        # 12 overlay profiles must reference an overlay file; full packs none.
        if rid in H.OVERLAY_PROFILES:
            assert doc.get("overlay"), f"{rid}: overlay ref missing"
        # conflicts/deferred_rules honesty fields exist in compiled profile
    comp = _compiled_profiles()
    for rid in H.PROFILES_20:
        p = comp[rid]
        assert "deferred_rules" in p, rid
        assert "conflicts" in p, rid
        assert isinstance(p.get("conflicts"), list), rid
        assert isinstance(p.get("deferred_rules"), list), rid
        # no rule claims scholar_reviewed in compiled provenance unless reviewer+date
        prov = p.get("provenance")
        if isinstance(prov, dict):
            rev = prov.get("review") if isinstance(prov.get("review"), dict) else None
            if rev and rev.get("status") == "scholar_reviewed":
                assert rev.get("reviewer") and rev.get("date"), rid


def test_sample_emitted_rules_subset_of_supported_rules():
    H.require_full_compiled_data()
    H.require_compiled_data()
    comp = _compiled_profiles()
    layout = H.require_layout_v3()
    sample = [(1, 1), (2, 2), (112, 1), (112, 3)]
    problems = []
    for rid in H.PROFILES_20:
        emb = H.require_v3_embedder(rid)
        supported = set(comp[rid].get("supported_rules") or [])
        emitted = set()
        for sura, hafs_ayah in sample:
            local = H.local_ayahs_for_hafs(rid, sura, hafs_ayah)[0]
            out = emb.text_to_embedding(sura, local)
            for vec in out:
                emitted |= H.flags_of(vec, layout, emb)
        extra = emitted - supported
        # madd_246 is stop-only; it must never appear in primary vectors
        if "madd_246" in emitted:
            problems.append((rid, "madd_246 in primary vectors"))
            emitted.discard("madd_246")
            extra = emitted - supported
        if extra:
            problems.append((rid, f"emitted rules not in supported_rules: {sorted(extra)}"))
    assert not problems, problems
