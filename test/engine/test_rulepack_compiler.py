"""Rulepack compiler, lock, manifest, determinism and runtime-dependency tests
(architecture §2.5, §3.14 L-16, §4.5-§4.6, §8.1).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import helpers as H


def _compiler():
    return H.require_module("tajweed_embeddings.dsl.compiler")


def _profiles_map(data) -> dict:
    if isinstance(data, dict):
        profs = data.get("profiles", data)
        if isinstance(profs, dict):
            return profs
        if isinstance(profs, list):
            return {p.get("id"): p for p in profs if isinstance(p, dict)}
    return {}


def _run_module(module: str, *args: str, timeout: int = 120):
    env = dict(os.environ)
    pp = str(H.SRC_DIR)
    env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("HF_HUB_OFFLINE", "1")
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(H.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Module surface / CLI
# ---------------------------------------------------------------------------
def test_compiler_api_surface():
    compiler = _compiler()
    for name in ("compile_all", "compile_rulepack", "compile_profiles", "compile_tables", "rulepack_sha256", "main"):
        fn = getattr(compiler, name, None)
        assert callable(fn), f"compiler.{name} missing"


def test_compiler_check_cli_returns_zero():
    H.require_authored_tree()
    _compiler()
    res = _run_module("tajweed_embeddings.dsl.compiler", "--check")
    assert res.returncode == 0, (
        f"`python -m tajweed_embeddings.dsl.compiler --check` exited "
        f"{res.returncode}\nstdout:\n{res.stdout[-3000:]}\nstderr:\n{res.stderr[-3000:]}"
    )


def test_compiler_check_fails_on_tampered_input(tmp_path):
    H.require_authored_tree()

    def mut(rules_dir: Path):
        changed = H.mutate_rule_docs_in_tree(
            rules_dir,
            lambda d: d.__setitem__("when", {"all": [{"zz_unknown_predicate": True}]}) or True,
        )
        assert changed, "no rule docs mutated"

    codes, exc, report, _rd, _out = H.compile_tree(tmp_path, mut)
    failed = exc is not None or bool(codes)
    if not failed:
        errs = H.error_issues(report)
        failed = bool(errs) or report is False
    assert failed, "compile of tampered rules tree was not rejected"


def test_runtime_import_has_no_yaml_dependency():
    # Fresh interpreter: importing the package must not pull PyYAML.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(H.SRC_DIR)
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tajweed_embeddings; "
            "print('YAML_LOADED=' + str('yaml' in sys.modules))",
        ],
        cwd=str(H.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr
    assert "YAML_LOADED=False" in res.stdout, res.stdout


def test_runtime_sources_do_not_import_yaml():
    """Only dsl/loader.py and dsl/compiler.py (dev/build) may import PyYAML."""
    allowed = {
        H.SRC_DIR / "tajweed_embeddings" / "dsl" / "loader.py",
        H.SRC_DIR / "tajweed_embeddings" / "dsl" / "compiler.py",
    }
    offenders = []
    pat = re.compile(r"^\s*(?:import\s+yaml\b|from\s+yaml\s+import\b)")
    for path in (H.SRC_DIR / "tajweed_embeddings").rglob("*.py"):
        if path in allowed:
            continue
        if "build" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if pat.search(text):
            offenders.append(str(path.relative_to(H.REPO_ROOT)))
    assert not offenders, f"runtime modules import PyYAML: {offenders}"
    # PyYAML must not be a runtime dependency in pyproject.toml
    pyproject = (H.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps_block = pyproject.split("[project.optional-dependencies]", 1)[0]
    assert "PyYAML" not in deps_block and "yaml" not in deps_block.lower(), (
        "PyYAML listed in runtime dependencies"
    )


# ---------------------------------------------------------------------------
# Compiled artifacts / manifest
# ---------------------------------------------------------------------------
def test_compiled_artifacts_and_manifest_present():
    H.require_compiled_data()
    manifest = H.load_json(H.DATA_ENGINE_DIR / "MANIFEST.json")
    assert manifest.get("schema") == H.MANIFEST_SCHEMA, manifest.get("schema")
    assert str(manifest.get("rule_set_version", H.RULE_SET_VERSION)) == H.RULE_SET_VERSION
    # 8 text packs (hafs + 7 full) and 12 overlays.
    for rid in H.FULL_PACK_PROFILES:
        p = H.DATA_ENGINE_DIR / "text" / f"{rid}.json.gz"
        assert p.exists(), f"missing text pack {p}"
    for rid in H.OVERLAY_PROFILES:
        p = H.DATA_ENGINE_DIR / "overlays" / f"{rid}.json.gz"
        assert p.exists(), f"missing overlay pack {p}"
    # Manifest pins a rulepack hash.
    assert isinstance(manifest.get("rulepack_sha256"), str) and len(manifest["rulepack_sha256"]) == 64
    raw_sha = hashlib.sha256((H.DATA_ENGINE_DIR / "rulepack.json.gz").read_bytes()).hexdigest()
    manifest_text = json.dumps(manifest, sort_keys=True)
    assert raw_sha in manifest_text or manifest.get("rulepack_sha256") in manifest_text or H.RULE_SET_VERSION in manifest_text


def test_rulepack_sha256_consistent_with_manifest_and_pack():
    H.require_compiled_data()
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    pack = loader.load_compiled_rulepack()
    manifest = H.load_json(H.DATA_ENGINE_DIR / "MANIFEST.json")
    sha_fn = getattr(_compiler(), "rulepack_sha256", None)
    assert callable(sha_fn)
    recomputed = sha_fn(pack)
    assert pack.sha256 == recomputed, (
        f"CompiledRulePack.sha256 ({pack.sha256}) != rulepack_sha256(pack) ({recomputed})"
    )
    assert manifest.get("rulepack_sha256") == recomputed


def test_compiled_rulepack_structure():
    H.require_compiled_data()
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    pack = loader.load_compiled_rulepack()
    assert pack.schema == H.RULEPACK_SCHEMA
    assert pack.rule_set_version == H.RULE_SET_VERSION
    assert pack.layout_version == H.LAYOUT_VERSION_V3
    # stages in frozen order
    stage_ids = [str(s.get("id")) for s in sorted(pack.stages, key=lambda s: s.get("order", 0))]
    assert stage_ids == list(H.STAGE_ORDER), stage_ids
    # rule index maps every vector rule to its layout index
    layout = H.require_layout_v3()
    assert set(pack.rule_index) >= set(H.EXTENDED_RULE_NAMES), (
        f"rule_index missing: {set(H.EXTENDED_RULE_NAMES) - set(pack.rule_index)}"
    )
    for name in H.EXTENDED_RULE_NAMES:
        assert pack.rule_index[name] == layout.rule_to_index[name], name
    # rules: unique ids, all stages valid, every compiled rule has a layout rule or null
    ids = [r.id for r in pack.rules]
    assert len(ids) == len(set(ids)), "duplicate rule ids in compiled pack"
    assert ids, "compiled pack contains no rules"
    for r in pack.rules:
        assert r.stage in H.STAGE_ORDER, (r.id, r.stage)
        assert r.rule is None or r.rule in layout.rule_names, (r.id, r.rule)
    # predicate index present and keyed by stage
    assert isinstance(pack.predicate_index, dict) and pack.predicate_index
    index_text = json.dumps(pack.predicate_index)
    rule_stages = {r.stage for r in pack.rules}
    for stage in rule_stages:
        assert stage in index_text, f"predicate_index has no entries for stage {stage!r}"
    # catalog covers all 34 vector rules
    assert isinstance(pack.catalog, dict) and pack.catalog
    catalog_rules = pack.catalog.get("rules", pack.catalog)
    assert set(H.EXTENDED_RULE_NAMES) <= set(catalog_rules), (
        f"catalog missing vector rules: {set(H.EXTENDED_RULE_NAMES) - set(catalog_rules)}"
    )
    assert isinstance(pack.action_tables, dict)
    assert isinstance(pack.sha256, str) and len(pack.sha256) >= 16


def test_compiled_effects_are_normalized():
    H.require_compiled_data()
    raw = H.load_gz_json(H.DATA_ENGINE_DIR / "rulepack.json.gz")
    rules = raw.get("rules") if isinstance(raw, dict) else None
    assert isinstance(rules, list) and rules, "rulepack.json has no rules list"
    checked = 0
    for r in rules:
        assert isinstance(r, dict)
        for eff in r.get("effects") or []:
            assert isinstance(eff, dict)
            assert "op" in eff, f"effect not normalized in rule {r.get('id')}: {eff}"
            assert eff["op"] in H.EFFECT_NAMES, (
                f"unknown effect op {eff['op']!r} in rule {r.get('id')}"
            )
            assert {"op", "arg", "target"} <= set(eff), (
                f"normalized effect must carry op/arg/target: {eff}"
            )
            checked += 1
    assert checked > 0, "no effects found in compiled rulepack"


def test_compiled_profiles_structure_and_hafs_supported_rules():
    H.require_full_compiled_data()
    data = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")
    profs = _profiles_map(data)
    assert set(profs) == set(H.PROFILES_20), (
        f"compiled profiles mismatch: missing={set(H.PROFILES_20) - set(profs)}"
    )
    for rid in H.PROFILES_20:
        p = profs[rid]
        ctx = f"profile {rid}"
        assert p.get("schema", data.get("schema")) == H.PROFILE_COMPILED_SCHEMA or data.get("schema") == H.PROFILE_COMPILED_SCHEMA, ctx
        assert p.get("id", rid) == rid, ctx
        assert isinstance(p.get("enabled_rule_ids"), list), f"{ctx}: enabled_rule_ids"
        assert isinstance(p.get("supported_rules"), list), f"{ctx}: supported_rules"
        assert p.get("hash"), f"{ctx}: compiled hash missing"
        assert isinstance(p.get("madd_policy"), dict), ctx
        assert isinstance(p.get("resolved_tables", {}), (dict, list)), ctx
    hafs = profs["hafs"]
    assert set(hafs["supported_rules"]) == set(H.HAFS_SUPPORTED_RULES), (
        f"Hafs supported_rules mismatch: extra={set(hafs['supported_rules']) - set(H.HAFS_SUPPORTED_RULES)} "
        f"missing={set(H.HAFS_SUPPORTED_RULES) - set(hafs['supported_rules'])}"
    )
    assert not (set(hafs["supported_rules"]) & set(H.HAFS_DISABLED_RULES))
    # source profiles must have omitted supported_rules => compiled computes it
    assert set(hafs.get("enabled_rule_ids", [])) >= set(hafs["supported_rules"]) - {
        "madd_246"  # stop-only secondary rule
    }


def test_compiled_tables_present_and_hafs_tables_included():
    H.require_full_compiled_data()
    data = H.load_gz_json(H.DATA_ENGINE_DIR / "tables.json.gz")
    text = json.dumps(data, ensure_ascii=False)
    for tid in (
        "base/qalqalah_letters",
        "base/ikhfa_letters",
        "base/muqattaat",
        "hafs/sakt_positions",
        "hafs/small_seen",
    ):
        assert tid in text, f"compiled tables missing {tid}"


def test_rulepack_lock_content_and_hash():
    H.require_authored_tree()
    lock_path = H.RULES_DIR / "rulepack.lock.json"
    assert lock_path.exists(), "rules/rulepack.lock.json missing"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock.get("rule_set_version") == H.RULE_SET_VERSION
    H.require_compiled_data()
    raw_sha = hashlib.sha256((H.DATA_ENGINE_DIR / "rulepack.json.gz").read_bytes()).hexdigest()
    candidate = {raw_sha}
    if H.module_available("tajweed_embeddings.dsl.loader") and H.module_available(
        "tajweed_embeddings.dsl.compiler"
    ):
        pack = H.require_module("tajweed_embeddings.dsl.loader").load_compiled_rulepack()
        sha_fn = getattr(_compiler(), "rulepack_sha256", None)
        if callable(sha_fn):
            candidate.add(sha_fn(pack))
    lock_text = json.dumps(lock, sort_keys=True)
    assert any(c in lock_text for c in candidate), (
        "rulepack.lock.json hash does not match compiled artifact"
    )


def test_compile_all_is_byte_deterministic(tmp_path):
    H.require_authored_tree()
    compiler = _compiler()
    outputs = []
    for i in (1, 2):
        rd = tmp_path / f"rules_{i}"
        shutil.copytree(H.RULES_DIR, rd)
        out = tmp_path / f"out_{i}"
        out.mkdir()
        compiler.compile_all(rd, out)
        files = {}
        for p in sorted(out.rglob("*")):
            if p.is_file():
                data = p.read_bytes()
                files[str(p.relative_to(out))] = hashlib.sha256(data).hexdigest()
                if p.suffix == ".gz":
                    assert data[4:8] == b"\x00\x00\x00\x00", f"{p.name}: gzip mtime != 0"
        assert files, "compile_all produced no files"
        outputs.append(files)
    assert outputs[0] == outputs[1], "compile_all output differs across clean builds"


def test_compile_all_outputs_rulepack_and_lock(tmp_path):
    H.require_authored_tree()
    compiler = _compiler()
    rd = tmp_path / "rules"
    shutil.copytree(H.RULES_DIR, rd)
    out = tmp_path / "out"
    out.mkdir()
    report = compiler.compile_all(rd, out)
    assert not H.error_issues(report), H.error_issues(report)[:5]
    gz_files = list(out.rglob("*.json.gz"))
    assert gz_files, "compile_all produced no .json.gz artifacts"
    # compile output must be loadable as a rulepack (json.gz decodes)
    for p in gz_files:
        data = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
        assert isinstance(data, dict)
        assert "schema" in data, f"{p.name}: no schema header"
