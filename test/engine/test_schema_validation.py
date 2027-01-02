"""Rules-schema, document validation and lint L-01..L-22 tests (architecture §3.14, §8.1).

All tests are gated: if ``rules/`` or the DSL modules do not exist yet they
skip with an explicit ``blocked:`` reason rather than failing collection.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import re
from pathlib import Path

import pytest

import helpers as H


# ---------------------------------------------------------------------------
# Helpers local to schema/lint tests
# ---------------------------------------------------------------------------
def _assert_code(codes: set[str], expected: str, *, exc=None, report=None) -> None:
    if expected in codes:
        return
    detail = ""
    if exc is not None:
        detail += f"; raised={exc!r}"
    if report is not None:
        detail += f"; report={report!r}"
    pytest.fail(
        f"expected lint code {expected}; collected codes={sorted(codes)}{detail}"
    )


def _stage_ids(doc: dict):
    stages = doc.get("stages")
    if isinstance(stages, list):
        ids = []
        for s in stages:
            if isinstance(s, str):
                ids.append(s)
            elif isinstance(s, dict):
                ids.append(s.get("id") or s.get("name") or s.get("stage"))
        if all(isinstance(s, dict) and "order" in s for s in stages):
            ordered = sorted(stages, key=lambda s: s["order"])
            return [s.get("id") or s.get("name") or s.get("stage") for s in ordered]
        return ids
    if isinstance(stages, dict):
        items = list(stages.items())
        if items and all(isinstance(v, dict) and "order" in v for _, v in items):
            items.sort(key=lambda kv: kv[1]["order"])
        return [k for k, _ in items]
    return None


def _rule_docs_with_paths(rules_dir: Path):
    out = []
    for path in sorted((rules_dir / "rules").rglob("*.yaml")):
        docs = H.load_yaml_docs(path)
        for idx, doc in enumerate(docs):
            if isinstance(doc, dict) and "id" in doc and "when" in doc:
                out.append((path, idx, doc))
    return out


def _write_back_docs(by_path: dict[Path, list]):
    for path, docs in by_path.items():
        H.write_yaml_docs(path, docs)


def _collect_rule_paths(rules_dir: Path) -> dict[Path, list]:
    out: dict[Path, list] = {}
    for path in sorted((rules_dir / "rules").rglob("*.yaml")):
        out[path] = H.load_yaml_docs(path)
    return out


# ---------------------------------------------------------------------------
# Schema files / stages
# ---------------------------------------------------------------------------
def test_schema_files_present_and_valid_json():
    schema_dir = H.require_schema_dir()
    missing = [f for f in H.EXPECTED_SCHEMA_FILES if not (schema_dir / f).exists()]
    assert not missing, f"missing schema files: {missing}"
    for name in H.EXPECTED_SCHEMA_FILES:
        doc = json.loads((schema_dir / name).read_text(encoding="utf-8"))
        assert isinstance(doc, dict), name
        assert ("$schema" in doc) or ("type" in doc), f"{name}: not a JSON Schema"
        assert "properties" in doc or "$ref" in doc or "oneOf" in doc or "anyOf" in doc, (
            f"{name}: schema has no properties/refs"
        )


def test_stages_yaml_frozen_stage_order():
    H.require_rules_tree()
    stages_path = H.RULES_DIR / "stages.yaml"
    assert stages_path.exists(), "rules/stages.yaml missing"
    doc = H.load_yaml_one(stages_path)
    assert isinstance(doc, dict)
    assert doc.get("schema") == H.STAGES_SCHEMA, doc.get("schema")
    assert doc.get("rule_set_version") == H.RULE_SET_VERSION
    ids = _stage_ids(doc)
    assert ids == list(H.STAGE_ORDER), f"stage order mismatch: {ids}"
    raw = stages_path.read_text(encoding="utf-8")
    for group in ("madd_class", "nun_tanwin_target", "mim_sakin_target"):
        assert group in raw, f"exclusive group {group!r} missing from stages.yaml"


# ---------------------------------------------------------------------------
# Rule documents
# ---------------------------------------------------------------------------
def test_rule_docs_validate_against_schema():
    H.require_rule_docs()
    files = H.iter_rule_yaml_files()
    assert files, "no rule YAML files under rules/rules/"
    count = 0
    for path in files:
        for doc in H.load_yaml_docs(path):
            if not isinstance(doc, dict):
                continue
            count += 1
            assert doc.get("schema") == H.SCHEMA_VERSION, f"{path}: schema={doc.get('schema')}"
            H.schema_assert_ok(
                doc,
                ("rule", "rule.schema.json", H.SCHEMA_VERSION),
                context=str(path),
            )
            issues = H.validate_doc_flex("rule", doc, path=path)
            H.assert_clean(issues, context=str(path))
    assert count > 0


def test_rule_doc_required_fields_and_vocabulary():
    H.require_rule_docs()
    for path in H.iter_rule_yaml_files():
        for doc in H.load_yaml_docs(path):
            if not isinstance(doc, dict) or "id" not in doc:
                continue
            ctx = f"{path}#{doc.get('id')}"
            for field in ("schema", "rule_set_version", "id", "stage", "when", "effects", "provenance"):
                assert field in doc, f"{ctx}: missing required field {field!r}"
            assert doc["rule_set_version"] == H.RULE_SET_VERSION, ctx
            assert doc["stage"] in H.STAGE_ORDER, f"{ctx}: unknown stage {doc['stage']!r}"
            assert "." in str(doc["id"]), f"{ctx}: rule id should be <family>.<variant>"
            rule_name = doc.get("rule")
            assert rule_name is None or rule_name in H.EXTENDED_RULE_NAMES, (
                f"{ctx}: unknown vector rule {rule_name!r}"
            )
            assert isinstance(doc["effects"], list) and doc["effects"], (
                f"{ctx}: effects must be a non-empty list"
            )
            prov = doc["provenance"]
            assert isinstance(prov, dict)
            assert prov.get("citations"), f"{ctx}: provenance.citations empty"
            assert prov.get("confidence") in ("high", "medium", "low"), ctx
            review = prov.get("review")
            assert isinstance(review, dict), f"{ctx}: provenance.review missing"
            assert review.get("status") in ("unreviewed", "ai_drafted", "scholar_reviewed"), ctx
            if review.get("status") == "scholar_reviewed":
                assert review.get("reviewer") and review.get("date"), (
                    f"{ctx}: scholar_reviewed requires reviewer+date"
                )


def test_rule_ids_unique_and_deprecation_paired():
    H.require_rule_docs()
    seen: dict[str, str] = {}
    for path in H.iter_rule_yaml_files():
        for doc in H.load_yaml_docs(path):
            if not isinstance(doc, dict) or "id" not in doc:
                continue
            rid = doc["id"]
            assert rid not in seen, f"duplicate rule id {rid!r} in {path} and {seen[rid]}"
            seen[rid] = str(path)
            if doc.get("deprecated_in"):
                assert doc.get("replaced_by"), (
                    f"{path}#{rid}: deprecated_in requires replaced_by"
                )
    assert seen, "no rule docs found"


# ---------------------------------------------------------------------------
# Profiles / tables / overlays / fixtures
# ---------------------------------------------------------------------------
def test_profiles_validate_and_cover_20_riwayat():
    H.require_profiles()
    files = H.iter_profile_yaml_files()
    ids = set()
    for path in files:
        docs = H.load_yaml_docs(path)
        assert len(docs) == 1, f"{path}: expected one profile doc"
        doc = docs[0]
        assert isinstance(doc, dict)
        ids.add(doc.get("id"))
        ctx = str(path)
        assert doc.get("schema") == H.PROFILE_SCHEMA, ctx
        assert doc.get("profile_version") == 2, ctx
        assert doc.get("rule_set_version") == H.RULE_SET_VERSION, ctx
        assert doc.get("layout_version") == H.LAYOUT_VERSION_V3, ctx
        assert "supported_rules" not in doc, (
            f"{ctx}: hand-written supported_rules in source is forbidden (L-08)"
        )
        meta = doc.get("metadata")
        assert isinstance(meta, dict), ctx
        for field in (
            "qiraah",
            "support_level",
            "ayah_count",
            "text_source",
            "license",
            "citations",
            "confidence",
            "limitations",
            "conflicts",
            "source_version",
            "text_sha256",
        ):
            assert field in meta, f"{ctx}: metadata.{field} missing"
        pol = doc.get("madd_policy")
        assert isinstance(pol, dict), ctx
        for key in ("madd_munfasil", "madd_muttasil", "madd_badal", "madd_6", "madd_246", "silat"):
            assert key in pol, f"{ctx}: madd_policy.{key} missing"
            entry = pol[key]
            counts = entry.get("counts") if isinstance(entry, dict) else None
            assert isinstance(counts, list) and counts, f"{ctx}: madd_policy.{key}.counts"
            assert entry.get("default") in counts, f"{ctx}: madd_policy.{key}.default"
        features = doc.get("features")
        assert isinstance(features, dict), ctx
        for key in (
            "two_hamza",
            "badal",
            "naql",
            "ibdal",
            "sakt",
            "ishmam",
            "idgham",
            "silat_mim",
            "ha_kinaya",
            "imala",
            "lam_taghliz",
            "ra_tarqiq",
            "small_seen",
            "muqattaat",
            "farq",
        ):
            assert key in features, f"{ctx}: features.{key} missing"
        tables = doc.get("tables")
        assert isinstance(tables, list) and tables, f"{ctx}: tables must be non-empty"
        re_cfg = doc.get("rule_enablement")
        assert isinstance(re_cfg, dict) and isinstance(re_cfg.get("default"), bool), (
            f"{ctx}: rule_enablement.default must be bool"
        )
        issues = H.validate_doc_flex("profile", doc, path=path)
        H.assert_clean(issues, context=ctx)
    assert ids == set(H.PROFILES_20), f"profile ids mismatch: missing={set(H.PROFILES_20) - ids} extra={ids - set(H.PROFILES_20)}"


def test_tables_validate_and_cover_base_hafs_tables():
    H.require_tables()
    files = H.iter_table_yaml_files()
    assert files, "no table YAML files under rules/tables/"
    table_ids: set[str] = set()
    for path in files:
        for doc in H.load_yaml_docs(path):
            if not isinstance(doc, dict):
                continue
            ctx = f"{path}#{doc.get('id')}"
            assert doc.get("schema") == H.TABLE_SCHEMA, ctx
            assert doc.get("kind") in H.TABLE_KINDS, f"{ctx}: unknown table kind {doc.get('kind')!r}"
            tid = doc.get("id")
            assert tid, f"{path}: table missing id"
            assert tid not in table_ids, f"duplicate table id {tid!r}"
            table_ids.add(tid)
            issues = H.validate_doc_flex("table", doc, path=path)
            H.assert_clean(issues, context=ctx)
    expected_hafs = {
        "base/qalqalah_letters",
        "base/ikhfa_letters",
        "base/idgham_ghunnah_letters",
        "base/idgham_no_ghunnah_letters",
        "base/heavy_letters",
        "base/allah_words",
        "base/muqattaat",
        "base/farq_positions",
        "base/pause_precedence",
        "base/wasl",
        "hafs/sakt_positions",
        "hafs/small_seen",
        "hafs/imala_11_41",
        "hafs/ishmam_12_11",
        "hafs/tas_heel_41_44",
    }
    missing = expected_hafs - table_ids
    assert not missing, f"missing key Hafs/base tables: {sorted(missing)}"


def test_overlays_validate_and_match_overlay_profiles():
    H.require_overlays()
    files = H.iter_overlay_yaml_files()
    ids = set()
    for path in files:
        docs = H.load_yaml_docs(path)
        assert len(docs) == 1, f"{path}: expected one overlay doc"
        doc = docs[0]
        assert isinstance(doc, dict)
        ctx = str(path)
        assert doc.get("schema") == H.OVERLAY_SOURCE_SCHEMA, ctx
        assert doc.get("base") == "hafs", ctx
        oid = doc.get("id")
        assert oid, ctx
        ids.add(oid)
        assert doc.get("profile_ref") == oid, f"{ctx}: profile_ref should equal id"
        for op in doc.get("rule_ops") or []:
            assert op.get("mode") in ("set", "clear", "override_haraka"), (
                f"{ctx}: bad rule_op mode {op.get('mode')!r}"
            )
            assert op.get("rule") in H.EXTENDED_RULE_NAMES, (
                f"{ctx}: unknown rule in rule_ops {op.get('rule')!r}"
            )
        for face in doc.get("optional_faces") or []:
            assert face.get("source") and face.get("confidence"), (
                f"{ctx}: optional face missing source/confidence"
            )
        issues = H.validate_doc_flex("overlay", doc, path=path)
        H.assert_clean(issues, context=ctx)
    assert ids == set(H.OVERLAY_PROFILES), (
        f"overlay ids mismatch: missing={set(H.OVERLAY_PROFILES) - ids} extra={ids - set(H.OVERLAY_PROFILES)}"
    )


def test_fixture_sidecars_validate():
    H.require_rule_docs()
    docs = H.load_sidecar_fixture_docs()
    if not docs:
        pytest.skip("blocked: no fixture sidecar docs authored yet (inline fixtures only)")
    for doc in docs:
        ctx = doc.get("id") or doc.get("rule_id")
        assert doc.get("schema") == H.FIXTURE_SCHEMA, ctx
        assert doc.get("rule_id") or doc.get("rule"), f"{ctx}: fixture missing rule_id"
        assert doc.get("locator"), f"{ctx}: fixture missing locator"
        assert doc.get("expect") is not None, f"{ctx}: fixture missing expect"
        H.schema_assert_ok(
            doc,
            ("fixture", "fixture.schema.json", H.FIXTURE_SCHEMA),
            context=str(ctx),
        )


# ---------------------------------------------------------------------------
# Version headers / lock
# ---------------------------------------------------------------------------
def test_version_headers_consistent():
    H.require_authored_tree()
    versions = set()
    for path in list(H.iter_rule_yaml_files()) + list(H.iter_profile_yaml_files()) + list(
        H.iter_table_yaml_files()
    ):
        for doc in H.load_yaml_docs(path):
            if isinstance(doc, dict) and "rule_set_version" in doc:
                versions.add((str(path), doc["rule_set_version"]))
    wrong = [(p, v) for p, v in versions if v != H.RULE_SET_VERSION]
    assert not wrong, f"rule_set_version mismatches: {wrong[:10]}"
    stages_doc = H.load_yaml_one(H.RULES_DIR / "stages.yaml")
    assert stages_doc.get("rule_set_version") == H.RULE_SET_VERSION


def test_rulepack_lock_exists_and_matches_compiled_artifact():
    H.require_authored_tree()
    lock_path = H.RULES_DIR / "rulepack.lock.json"
    assert lock_path.exists(), "rules/rulepack.lock.json missing"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock.get("rule_set_version") == H.RULE_SET_VERSION, lock.get("rule_set_version")
    H.require_compiled_data()
    art = H.DATA_ENGINE_DIR / "rulepack.json.gz"
    raw_sha = hashlib.sha256(art.read_bytes()).hexdigest()
    candidates = {raw_sha}
    if H.module_available("tajweed_embeddings.dsl.loader"):
        loader = H.require_module("tajweed_embeddings.dsl.loader")
        fn = getattr(loader, "load_compiled_rulepack", None)
        if fn is not None:
            pack = fn()
            compiler = H.require_module("tajweed_embeddings.dsl.compiler")
            sha_fn = getattr(compiler, "rulepack_sha256", None)
            if sha_fn is not None:
                candidates.add(sha_fn(pack))
    lock_text = json.dumps(lock, sort_keys=True)
    assert any(sha in lock_text for sha in candidates), (
        "rulepack.lock.json does not match the compiled rulepack hash "
        f"(candidates={sorted(candidates)})"
    )


def test_lint_rulepack_clean_on_compiled_data():
    H.require_authored_tree()
    H.require_full_compiled_data()
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    lint = getattr(validator, "lint_rulepack", None)
    if lint is None:
        pytest.skip("blocked: validator.lint_rulepack not implemented")
    pack = loader.load_compiled_rulepack()
    pdata = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")
    tdata = H.load_gz_json(H.DATA_ENGINE_DIR / "tables.json.gz")
    profiles = pdata.get("profiles", pdata)
    tables = tdata.get("tables", tdata)
    rule_docs = loader.load_rule_docs(H.RULES_DIR / "rules")
    fixtures = list(loader.fixtures_from_rule_docs(rule_docs))
    if (H.RULES_DIR / "fixtures").is_dir():
        fixtures.extend(loader.load_fixtures(H.RULES_DIR / "fixtures"))
    lock_path = H.RULES_DIR / "rulepack.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None
    issues = lint(
        pack,
        profiles,
        tables,
        fixture_docs=fixtures,
        lock=lock,
        rules_dir=H.RULES_DIR,
    )
    H.assert_clean(issues, context="clean compiled rulepack")


# ---------------------------------------------------------------------------
# Negative schema / vocabulary tests (L-01..L-12 etc.)
# ---------------------------------------------------------------------------
def test_unknown_top_level_key_rejected():
    codes = H.rule_mutation_codes(
        lambda d: d.__setitem__("zz_unknown_top_key", 1), expected_code="L-01"
    )
    _assert_code(codes, "L-01")


def test_unknown_predicate_rejected():
    def mut(d):
        d["when"] = {"all": [{"zz_unknown_predicate": True}]}

    codes = H.rule_mutation_codes(mut, expected_code="L-06")
    _assert_code(codes, "L-06")


def test_unknown_effect_rejected():
    def mut(d):
        d["effects"] = [{"zz_unknown_effect": "x"}]

    codes = H.rule_mutation_codes(mut, expected_code="L-06")
    _assert_code(codes, "L-06")


def test_unknown_metadata_key_rejected():
    def mut(d):
        d.setdefault("effects", []).append({"metadata": {"zz_unknown_metadata_key": 1}})

    codes = H.rule_mutation_codes(mut, expected_code="L-10")
    _assert_code(codes, "L-10")


def test_schema_version_mismatch_rejected():
    def mut_rule_set(d):
        d["rule_set_version"] = "9.9.9"

    codes = H.rule_mutation_codes(mut_rule_set, expected_code="L-20")
    _assert_code(codes, "L-20")

    def mut_schema(d):
        d["schema"] = "tajweed-rule/2"

    codes2 = H.rule_mutation_codes(mut_schema)
    assert codes2 & {"L-01", "L-20"}, f"schema mismatch not rejected: {codes2}"


# ---------------------------------------------------------------------------
# Lint L-01..L-22 negative tests (one per code)
# ---------------------------------------------------------------------------
def test_lint_L01_schema_validation():
    codes = H.rule_mutation_codes(
        lambda d: d.__setitem__("zz_extra", {"bad": True}), expected_code="L-01"
    )
    _assert_code(codes, "L-01")


def test_lint_L02_duplicate_rule_id(tmp_path):
    H.require_compiled_data()
    raw_pack, profs, tables = H.load_compiled_bundle()
    pack = copy.deepcopy(raw_pack)
    pack["rules"].append(copy.deepcopy(pack["rules"][0]))
    codes = H.fast_lint(pack, profs, tables)
    _assert_code(codes, "L-02")
    # lock stability: a removed rule id without deprecation entry is rejected
    codes2 = H.fast_lint(
        raw_pack, profs, tables, lock={"rule_ids": ["zz.removed.rule.without_deprecation"]}
    )
    _assert_code(codes2, "L-02")


def test_lint_L03_unknown_rule_name():
    def mut(d):
        d["effects"] = [{"set_flag": "zz_not_a_layout_rule"}]

    codes = H.rule_mutation_codes(mut, expected_code="L-03")
    _assert_code(codes, "L-03")


def test_lint_L04_provenance_required():
    def mut_empty_citations(d):
        d["provenance"] = dict(d.get("provenance") or {})
        d["provenance"]["citations"] = []

    codes = H.rule_mutation_codes(mut_empty_citations, expected_code="L-04")
    _assert_code(codes, "L-04")

    def mut_scholar(d):
        p = copy.deepcopy(d.get("provenance") or {})
        p["review"] = {"status": "scholar_reviewed", "reviewer": None, "date": None}
        d["provenance"] = p

    codes2 = H.rule_mutation_codes(mut_scholar, expected_code="L-04")
    _assert_code(codes2, "L-04")


def test_lint_L05_fixtures_required():
    H.require_compiled_data()
    raw_pack, profs, tables = H.load_compiled_bundle()
    # Remove inline fixtures from rule docs + supply no sidecar fixtures.
    pack = copy.deepcopy(raw_pack)
    for r in pack["rules"]:
        r.pop("fixtures", None)
    codes = H.fast_lint(pack, profs, tables, fixture_docs=[], require_fixtures=True)
    _assert_code(codes, "L-05")
    # A single rule doc without fixtures is also flagged (remove from one rule).
    pack2 = copy.deepcopy(raw_pack)
    victim = pack2["rules"][0]["id"]
    for r in pack2["rules"]:
        if r.get("id") == victim:
            r.pop("fixtures", None)
    # drop sidecar fixtures for that rule id
    _rds, fixtures = H.load_all_fixture_docs()
    kept = [f for f in fixtures if H.fget(f, "rule_id") != victim]
    issues = H.require_module("tajweed_embeddings.dsl.validator").lint_rulepack(
        pack2, profs, tables, fixture_docs=kept, require_fixtures=True,
        rules_dir=H.RULES_DIR, catalog=raw_pack.get("catalog"),
    )
    assert any(i.code == "L-05" and str(i.path) == victim for i in issues), (
        "expected L-05 for the fixture-less rule"
    )


def test_lint_L06_closed_predicate_effect_vocab():
    def mut(d):
        d["when"] = {"all": [{"zz_unknown_predicate": True}]}

    codes = H.rule_mutation_codes(mut, expected_code="L-06")
    _assert_code(codes, "L-06")


def test_lint_L07_stage_declared_and_set_letter_runtime():
    def mut_stage(d):
        d["stage"] = "zz_not_a_stage"

    codes = H.rule_mutation_codes(mut_stage, expected_code="L-07")
    _assert_code(codes, "L-07")

    def mut_set_letter(d):
        d["effects"] = [{"set_flag": d.get("rule") or "qalqalah"}, {"set_letter": "س"}]

    codes2 = H.rule_mutation_codes(mut_set_letter)
    assert codes2 & {"L-07"}, f"set_letter should be rejected at runtime: {codes2}"


def test_lint_L08_profile_references_resolve(tmp_path):
    H.require_compiled_data()
    raw_pack, profs, tables = H.load_compiled_bundle()
    pack = copy.deepcopy(raw_pack)
    pack["rules"][0]["when"] = {"all": [{"letter_in_table": "base/zz_missing_table_l08"}]}
    codes = H.fast_lint(pack, profs, tables)
    _assert_code(codes, "L-08")
    # profile referencing a missing table
    prof_copy = copy.deepcopy(profs)
    prof_copy["hafs"]["tables"] = list(prof_copy["hafs"].get("tables") or []) + ["base/zz_missing_table_l08"]
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    issues = validator.validate_profile_doc(prof_copy["hafs"])
    assert "L-08" in H.collect_codes(issues) or "L-08" in H.fast_lint(raw_pack, prof_copy, tables)


def test_lint_L09_equal_priority_conflict_requires_overrides(tmp_path):
    H.require_compiled_data()
    raw_pack, profs, tables = H.load_compiled_bundle()
    pack = copy.deepcopy(raw_pack)
    madd = [r for r in pack["rules"] if r.get("exclusive_group") == "madd_class"]
    assert len(madd) >= 2
    a, b = madd[0], madd[1]
    b["priority"] = a["priority"]
    a.pop("overrides", None)
    b.pop("overrides", None)
    codes = H.fast_lint(pack, profs, tables)
    _assert_code(codes, "L-09")


def test_lint_L10_metadata_keys_closed():
    def mut(d):
        d.setdefault("effects", []).append({"metadata": {"zz_not_in_catalog_key": 1}})

    codes = H.rule_mutation_codes(mut, expected_code="L-10")
    _assert_code(codes, "L-10")


def test_lint_L11_flag_scope_required_and_source_only():
    base = H.find_rule_doc(
        lambda d: d.get("flag_scope") == "source"
        or any(isinstance(e, dict) and "set_flag" in e for e in d.get("effects") or [])
    )

    def mut_span(d):
        d["flag_scope"] = "span"

    codes = H.rule_mutation_codes(mut_span, expected_code="L-11", base_doc=base)
    _assert_code(codes, "L-11")

    def mut_missing(d):
        d.pop("flag_scope", None)
        # Ensure a set_flag effect is present so flag_scope is mandatory.
        effects = d.get("effects") or []
        if not any(isinstance(e, dict) and "set_flag" in e for e in effects):
            effects = [{"set_flag": d.get("rule") or "qalqalah"}] + list(effects)
        d["effects"] = effects

    codes2 = H.rule_mutation_codes(mut_missing, expected_code="L-11", base_doc=base)
    _assert_code(codes2, "L-11")


def test_lint_L12_lexical_predicates_strict_no_wildcards():
    def mut(d):
        d["when"] = {"all": [{"word_matches": ["*هارون*"]}]}

    codes = H.rule_mutation_codes(mut, expected_code="L-12")
    _assert_code(codes, "L-12")


def test_lint_L13_overlay_locators_resolve(tmp_path):
    H.require_compiled_data()
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    _raw_pack, _profs, tables = H.load_compiled_bundle()
    target = None
    for tid, tb in tables.items():
        if isinstance(tb, dict) and tb.get("kind") in (
            "locator_set", "small_seen", "fixed_positions", "sakt_positions"
        ) and tb.get("entries"):
            target = (tid, tb)
            break
    assert target is not None, "no locator table found in compiled tables"
    tid, tb = target
    bad = copy.deepcopy(tb)
    bad["entries"][0]["sura"] = "not-an-int"
    issues = validator.validate_table_doc(bad)
    codes = H.collect_codes(issues)
    _assert_code(codes, "L-13")


def test_lint_L14_hints_validation_in_range():
    hints_mod = H.require_module("tajweed_embeddings.kernel.hints")
    fn = getattr(hints_mod, "validate_hints", None)
    if fn is None:
        pytest.skip("blocked: kernel.hints.validate_hints not implemented")
    bad_doc = {
        "version": H.HINTS_VERSION,
        "records": [
            {
                "kind": "imala",
                "letter_index": 999999,
                "letter": "ا",
            }
        ],
    }
    errors = fn(bad_doc, n_letters=10)
    assert errors, "out-of-range hint letter_index was not rejected"
    assert any(
        "letter_index" in str(e) or "range" in str(e).lower() for e in errors
    ), errors

    bad_kind = {
        "version": H.HINTS_VERSION,
        "records": [{"kind": "zz_unknown_kind", "letter_index": 0}],
    }
    errors_kind = fn(bad_kind, n_letters=10)
    assert errors_kind and any("kind" in str(e) for e in errors_kind), errors_kind

    good = {
        "version": H.HINTS_VERSION,
        "records": [{"kind": "sakt", "letter_index": 0, "letter": "ا"}],
    }
    assert fn(good, n_letters=10) == [], fn(good, n_letters=10)

    layout = H.require_layout_v3()
    bad_fixed = {
        "version": H.HINTS_VERSION,
        "records": [
            {
                "kind": "fixed_flags",
                "letter_index": 0,
                "flags": {"zz_not_a_rule": 1},
                "source": "unit-test",
            }
        ],
    }
    errors_fixed = fn(bad_fixed, n_letters=10, layout=layout)
    assert errors_fixed, "fixed_flags with unknown rule was not rejected"

    # Lint-table wrapper must report the L-14 code.
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    vfn = getattr(validator, "validate_hints_doc", None)
    if vfn is not None:
        issues = vfn(bad_doc, n_letters=10, layout=layout)
        codes = H.collect_codes(issues)
        assert "L-14" in codes, f"expected L-14 from validate_hints_doc, got {codes}"


def test_lint_L15_failing_fixture_detected(tmp_path):
    H.require_compiled_data()
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    fx_mod = H.require_module("tajweed_embeddings.dsl.fixtures")
    models = H.require_module("tajweed_embeddings.dsl.models")
    raw_pack, profs, tables = H.load_compiled_bundle()
    pack = loader.load_compiled_rulepack()
    compiled_profs = {
        rid: models.CompiledProfile.from_dict(p) for rid, p in profs.items()
    }
    compiled_tables = tables
    enabled = set(profs["hafs"].get("enabled_rule_ids") or [])
    _rds, fixtures = H.load_all_fixture_docs()
    target = None
    for f in fixtures:
        exp = H.fget(f, "expect") or {}
        if not H.fixture_is_positive(f):
            continue
        if H.fget(f, "rule_id") not in enabled and f.rule_id not in enabled:
            continue
        riw = H.fget(f, "riwayat")
        if not (riw == "all" or (isinstance(riw, list) and "hafs" in riw) or riw == "hafs"):
            continue
        target = f
        break
    assert target is not None, "no hafs-enabled positive fixture available"
    raw = target.to_dict() if hasattr(target, "to_dict") else dict(target)
    exp = dict(raw.get("expect") or {})
    flags = list(exp.get("flags") or [])
    assert flags, raw
    exp["flags"] = []
    exp["no_flags"] = sorted(set(exp.get("no_flags") or []) | set(flags))
    raw["expect"] = exp
    raw.setdefault("riwayat", ["hafs"])
    broken = models.FixtureDoc.from_dict(raw)
    report = fx_mod.run_fixtures(
        pack, compiled_profs, compiled_tables, [broken], profiles_filter=["hafs"]
    )
    assert getattr(report, "failed", None), "broken fixture did not fail"
    codes = H.fast_lint(raw_pack, profs, tables, fixture_report=report)
    _assert_code(codes, "L-15")


def test_lint_L16_deterministic_compile_and_lock(tmp_path):
    """L-16: canonical JSON/gzip determinism + lock/manifest match.

    Full two-build byte determinism of compile_all is exercised by the
    compiler --check CLI (test_rulepack_compiler) and scripts/verify_v3.py.
    """
    H.require_compiled_data()
    for name in ("rulepack.json.gz", "profiles.json.gz", "tables.json.gz"):
        data = (H.DATA_ENGINE_DIR / name).read_bytes()
        assert data[4:8] == b"\x00\x00\x00\x00", f"{name}: gzip mtime must be 0"
        raw = gzip.decompress(data)
        doc = json.loads(raw)
        assert isinstance(doc, dict)
    # canonical sha helper is deterministic regardless of key insertion order
    compiler = H.require_module("tajweed_embeddings.dsl.compiler")
    from tajweed_embeddings.dsl.models import CompiledRulePack
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    pack = loader.load_compiled_rulepack()
    sha1 = compiler.rulepack_sha256(pack)
    d = pack.to_dict()
    reordered = {k: d[k] for k in reversed(list(d))}
    sha2 = compiler.rulepack_sha256(CompiledRulePack.from_dict(reordered))
    assert sha1 == sha2
    manifest = json.loads((H.DATA_ENGINE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest.get("rulepack_sha256") == sha1


def test_lint_L16_tampered_output_detected(tmp_path):
    """Manifest/artifact hash mismatch is detectable without a full compile."""
    H.require_compiled_data()
    manifest = json.loads((H.DATA_ENGINE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        pytest.skip("blocked: MANIFEST.json has no per-file hash table")
    # verify current artifacts match manifest hashes
    import hashlib as _hl
    checked = 0
    for rel, info in files.items():
        p = H.DATA_ENGINE_DIR / rel
        if not p.exists() or not isinstance(info, dict) or "sha256" not in info:
            continue
        assert _hl.sha256(p.read_bytes()).hexdigest() == info["sha256"], rel
        checked += 1
    assert checked > 0
    # a tampered copy no longer matches the manifest entry
    tampered = tmp_path / "rulepack.json.gz"
    data = bytearray((H.DATA_ENGINE_DIR / "rulepack.json.gz").read_bytes())
    data.extend(b"tamper")
    tampered.write_bytes(bytes(data))
    info = files.get("rulepack.json.gz") or {}
    assert _hl.sha256(tampered.read_bytes()).hexdigest() != info.get("sha256")


def test_lint_L17_rule_reachability(tmp_path):
    H.require_compiled_data()
    raw_pack, profs, tables = H.load_compiled_bundle()
    rid = raw_pack["rules"][0]["id"]
    prof_copy = copy.deepcopy(profs)
    for pf in prof_copy.values():
        if isinstance(pf, dict) and isinstance(pf.get("enabled_rule_ids"), list):
            if rid in pf["enabled_rule_ids"]:
                pf["enabled_rule_ids"].remove(rid)
    codes = H.fast_lint(raw_pack, prof_copy, tables)
    _assert_code(codes, "L-17")


def test_lint_L18_cross_stop_requires_on_stop():
    def mut(d):
        d["effects"] = [
            {"set_flag": d.get("rule") or "qalqalah"},
            {"cross_stop": "qalqalah"},
        ]
        d.pop("on_stop", None)
        d.pop("on_start", None)
        d["flag_scope"] = "source"

    codes = H.rule_mutation_codes(mut, expected_code="L-18")
    _assert_code(codes, "L-18")


def test_lint_L19_optional_faces_valid(tmp_path):
    H.require_compiled_data()
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    _raw_pack, profs, _tables = H.load_compiled_bundle()
    target = None
    for rid, pf in profs.items():
        faces = pf.get("optional_faces") if isinstance(pf, dict) else None
        if isinstance(faces, list) and faces:
            target = (rid, pf)
            break
    assert target is not None, "no profile optional_faces entries found"
    rid, pf = target
    bad = copy.deepcopy(pf)
    bad["optional_faces"][0]["default_face"] = "zz_missing_default_face"
    issues = validator.validate_profile_doc(bad)
    codes = H.collect_codes(issues)
    _assert_code(codes, "L-19")


def test_lint_L20_version_headers_consistent():
    def mut(d):
        d["rule_set_version"] = "9.9.9"

    codes = H.rule_mutation_codes(mut, expected_code="L-20")
    _assert_code(codes, "L-20")


def test_lint_L21_no_riwayah_in_predicate():
    def mut(d):
        d["when"] = {"all": [{"riwayah_in": ["hafs"]}]}

    codes = H.rule_mutation_codes(mut, expected_code="L-21")
    _assert_code(codes, "L-21")


def test_lint_L22_vector_rule_catalog_coverage(tmp_path):
    H.require_compiled_data()
    raw_pack, profs, tables = H.load_compiled_bundle()
    pack = copy.deepcopy(raw_pack)
    before = len(pack["rules"])
    pack["rules"] = [r for r in pack["rules"] if r.get("rule") != "qalqalah"]
    assert len(pack["rules"]) < before, "no qalqalah rule docs found in compiled pack"
    codes = H.fast_lint(pack, profs, tables)
    _assert_code(codes, "L-22")


