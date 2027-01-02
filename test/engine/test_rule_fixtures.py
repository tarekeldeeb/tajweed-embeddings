"""Per-rule fixture runner, fixture schema and coverage tests (architecture
§3.11, L-05/L-15/L-22, §8.1).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import helpers as H


def _fixtures():
    H.require_rule_docs()
    rule_docs, fixtures = H.load_all_fixture_docs()
    return rule_docs, fixtures


def test_fixture_runner_and_schema_module_surface():
    mod = H.require_module("tajweed_embeddings.dsl.fixtures")
    assert callable(getattr(mod, "run_fixtures", None)), "dsl.fixtures.run_fixtures missing"
    assert callable(getattr(mod, "main", None)), "dsl.fixtures.main missing"
    H.require_schema_dir()
    assert (H.SCHEMA_DIR / "fixture.schema.json").exists()


def test_every_rule_has_positive_and_negative_fixture():
    rule_docs, fixtures = _fixtures()
    assert len(rule_docs) >= 34, f"expected >=34 rule docs (one per vector rule), got {len(rule_docs)}"
    by_rule: dict[str, list] = {}
    for f in fixtures:
        by_rule.setdefault(H.fget(f, "rule_id"), []).append(f)
    missing = []
    for rd in rule_docs:
        rid = H.fget(rd, "id")
        fs = by_rule.get(rid, [])
        pos = [f for f in fs if H.fixture_is_positive(f)]
        neg = [f for f in fs if not H.fixture_is_positive(f)]
        if not pos or not neg:
            missing.append((rid, len(pos), len(neg)))
    assert not missing, (
        "rules missing required positive/negative fixtures (rule_id, pos, neg): "
        f"{missing[:20]}"
    )
    total = len(fixtures)
    assert total >= 68, f"fixture minimum 34x2 not met: {total}"
    # Every vector rule must have at least one rule doc emitting it and a
    # positive fixture on one of those docs (L-22 contract check).
    emitted: dict[str, list[str]] = {}
    for rd in rule_docs:
        rule_name = H.fget(rd, "rule")
        if rule_name:
            emitted.setdefault(rule_name, []).append(H.fget(rd, "id"))
    problems = []
    for rule_name in H.EXTENDED_RULE_NAMES:
        rids = emitted.get(rule_name, [])
        if not rids:
            problems.append((rule_name, "no rule doc"))
            continue
        if not any(H.fixture_is_positive(f) for rid in rids for f in by_rule.get(rid, [])):
            problems.append((rule_name, "no positive fixture"))
    assert not problems, f"vector rule coverage gaps: {problems}"


def test_fixture_docs_validate_against_fixture_schema():
    H.require_rule_docs()
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "validate_fixture_doc", None)
    if fn is None:
        pytest.skip("blocked: validator.validate_fixture_doc not implemented")
    layout = H.require_layout_v3()
    _, fixtures = _fixtures()
    assert fixtures, "no fixtures loaded"
    problems = []
    for f in fixtures:
        fid = H.fget(f, "id") or H.fget(f, "rule_id")
        issues = fn(f, layout=layout)
        errs = H.error_issues(issues)
        if errs:
            problems.append((fid, [str(i) for i in errs[:3]]))
        # structural expectations vocabulary
        exp = H.fget(f, "expect") or {}
        for key in ("flags", "no_flags", "cross_stop", "cross_start"):
            vals = exp.get(key) or []
            bad = [v for v in vals if v not in H.EXTENDED_RULE_NAMES]
            if bad:
                problems.append((fid, f"invalid rules in {key}: {bad}"))
        haraka = exp.get("haraka")
        if haraka is not None:
            from tajweed_embeddings.embedder.harakat_embedder import HarakatEmbedder

            valid_states = set(HarakatEmbedder().harakat_states) | {None}
            if haraka not in valid_states:
                problems.append((fid, f"invalid haraka {haraka!r}"))
        md = exp.get("metadata") or {}
        if isinstance(md, dict):
            bad_md = [k for k in md if k not in H.METADATA_KEYS]
            if bad_md:
                problems.append((fid, f"invalid metadata keys: {bad_md}"))
    assert not problems, f"invalid fixture documents: {problems[:10]}"


def test_fixture_locator_structure():
    _, fixtures = _fixtures()
    problems = []
    for f in fixtures:
        fid = H.fget(f, "id") or H.fget(f, "rule_id")
        loc = H.fget(f, "locator") or {}
        if not isinstance(loc, dict):
            problems.append((fid, "locator not a mapping"))
            continue
        if "text" in loc:
            continue
        has_word = any(loc.get(k) is not None for k in ("word_index", "word_key", "last_word"))
        has_letter = any(
            loc.get(k) is not None for k in ("letter_offset", "letter", "last_letter")
        )
        if not has_word or not has_letter:
            # letter_index is legacy-accepted for compatibility (§3.11)
            if loc.get("letter_index") is None:
                problems.append((fid, f"incomplete locator: {loc}"))
        if "word_key" in loc:
            wk = loc["word_key"]
            if not isinstance(wk, str) or not wk:
                problems.append((fid, "word_key must be a non-empty string"))
        if "letter_offset" in loc and not isinstance(loc["letter_offset"], int):
            problems.append((fid, "letter_offset must be int"))
    assert not problems, f"fixture locator problems: {problems[:10]}"


def test_lexical_controls_present_in_fixtures():
    H.require_rule_docs()
    # Fold every rule- and fixture-related YAML document text.
    chunks = []
    for path in H.iter_rule_yaml_files() + H.iter_fixture_yaml_files():
        chunks.append(path.read_text(encoding="utf-8"))
    blob = H.fold_ar(" ".join(chunks))
    missing = [w for w in H.LEXICAL_FALSE_POSITIVE_CLASS if H.fold_ar(w) not in blob]
    assert not missing, f"lexical false-positive controls missing from fixtures: {missing}"

    _, fixtures = _fixtures()
    entries = []
    for f in fixtures:
        loc = H.fget(f, "locator") or {}
        s, a = loc.get("sura"), loc.get("ayah")
        if s is None or a is None:
            continue
        riw = H.fget(f, "riwayat")
        if riw is None or riw == "all":
            profs = set(H.PROFILES_20)
        elif isinstance(riw, str):
            profs = {riw}
        else:
            profs = set(riw)
        entries.append((int(s), int(a), profs))
    pairs = {(s, a) for s, a, _ in entries}

    def has_fixture(sura, ayah, profiles):
        for s, a, profs in entries:
            if s == sura and a == ayah and (profs & set(profiles)):
                return True
        return False

    controls = [
        ("Ibn Dhakwan", [(10, 13), (10, 47), (3, 184), (4, 62), (39, 71), (19, 43)], {"ibn_dhakwan"}),
        ("Warsh", [(2, 2), (11, 41), (17, 72), (9, 109)], {"warsh"}),
        ("Hafs 83:14", [(83, 14)], {"hafs"}),
        (
            "Kisai qaf ishmam",
            [(11, 77), (29, 33), (39, 69), (89, 23)],
            {"abu_al_harith", "duri_kisai"},
        ),
        ("Khalaf 7:143", [(7, 143)], {"khalaf_an_hamza", "khallad"}),
    ]
    missing_locators = []
    for label, locs, profs in controls:
        for sura, ayah in locs:
            if (sura, ayah) not in pairs:
                missing_locators.append((label, f"{sura}:{ayah}", "no fixture"))
            elif not has_fixture(sura, ayah, profs):
                # tolerate fixtures marked riwayat=all or a superset profile
                missing_locators.append((label, f"{sura}:{ayah}", "no fixture for profile"))
    assert not missing_locators, f"missing fixture controls: {missing_locators}"


def _compiled_profiles_list():
    data = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")
    models = H.require_module("tajweed_embeddings.dsl.models")
    raw = data.get("profiles", data) if isinstance(data, dict) else data
    if isinstance(raw, dict):
        items = list(raw.values())
    else:
        items = list(raw)
    return [models.CompiledProfile.from_dict(p) for p in items]


def _compiled_tables():
    data = H.load_gz_json(H.DATA_ENGINE_DIR / "tables.json.gz")
    return data


def _failure_count(report):
    failures = getattr(report, "failures", None)
    if failures is None and isinstance(report, dict):
        failures = report.get("failures")
    if failures:
        return len(failures), [str(x) for x in list(failures)[:10]]
    for attr in ("failed", "n_failed", "failure_count"):
        v = getattr(report, attr, None)
        if isinstance(v, int) and v > 0:
            return v, []
    errs = getattr(report, "errors", None)
    if errs:
        return len(errs), [str(x) for x in list(errs)[:10]]
    return 0, []


def test_fixture_runner_runs_all_with_zero_failures():
    H.require_compiled_data()
    H.require_rule_docs()
    fixtures_mod = H.require_module("tajweed_embeddings.dsl.fixtures")
    runner = getattr(fixtures_mod, "run_fixtures", None)
    if runner is None:
        pytest.skip("blocked: dsl.fixtures.run_fixtures not implemented")
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    rule_docs, fixtures = H.load_all_fixture_docs()
    pack = loader.load_compiled_rulepack()
    profiles = _compiled_profiles_list()
    tables = _compiled_tables()
    report = runner(pack, profiles, tables, fixtures)
    n_fail, details = _failure_count(report)
    assert n_fail == 0, f"{n_fail} fixture failure(s): {details}"
    # report exposes some summary/passed info
    total = getattr(report, "total", None)
    if isinstance(total, int):
        assert total > 0


def test_fixture_runner_cli_single_rule():
    H.require_compiled_data()
    H.require_rule_docs()
    H.require_module("tajweed_embeddings.dsl.fixtures")
    rule_docs, fixtures = H.load_all_fixture_docs()
    by_rule = {H.fget(f, "rule_id") for f in fixtures}
    rule_id = next((r for r in by_rule if r), None)
    if rule_id is None:
        pytest.skip("blocked: no fixtures loaded")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(H.SRC_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("HF_HUB_OFFLINE", "1")
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "tajweed_embeddings.dsl.fixtures",
            "--check",
            "--profiles",
            "all",
            "--rule",
            rule_id,
        ],
        cwd=str(H.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (
        f"fixtures CLI failed for {rule_id}:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
    )


def test_disabled_profile_does_not_emit_rules():
    for sura, ayah_no in ((1, 1), (2, 2), (2, 6), (23, 1), (11, 41)):
        emb = H.require_v3_embedder("hafs")
        layout = H.require_layout_v3()
        out = emb.text_to_embedding(sura, ayah_no)
        emitted = set()
        for vec in out:
            emitted |= H.flags_of(vec, layout)
        bad = emitted & set(H.HAFS_DISABLED_RULES)
        assert not bad, f"Hafs emitted disabled rule(s) {bad} at {sura}:{ayah_no}"
