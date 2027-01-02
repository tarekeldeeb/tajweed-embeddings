#!/usr/bin/env python3
"""Offline verification audit for tajweed-embeddings v3.

Contract: docs/architecture.md §8.2 (determinism/offline/read-only,
emitted-rule audit, size budget, package/API), §8.3 (AC-1, AC-2, AC-5, AC-6,
AC-8), §4.6/§4.7, §9.1.

Checks
------
* package/dependency hygiene: numpy-only runtime deps, PyYAML only in dev
  extra, package-data globs limited to data/sifat.json + data/engine/**
* runtime imports no YAML (subprocess probe + AST scan)
* AC-1 static audit: no riwayah branching / RiwayahRuleEngine / rules_gen
  imports in runtime paths; legacy modules retired
* engine_info completeness + identical rulepack sha across all 20 profiles
* deterministic build/check commands (compiler, fixtures, pack/overlay builds)
* rulepack lock + MANIFEST file hash verification
* size budgets (data/engine <= 12 MB, total <= 25 MB, per-artifact limits)
* rules docs/schema/rule coverage/provenance audit (34 vector rules,
  citations/confidence/review honesty, fixture counts)
* profile provenance/conflict/citation honesty (AC-8)
* offline + read-only constructor/embedding for all 20 profiles
* emitted-rule audit (20/20 exact) and anti-cosmetic 20x20 signatures
  (bounded canary audit by default; full via --sweep-report or --full-audit)
* trace golden validation + live stability when goldens exist

Exit codes
----------
0  all available checks pass
1  one or more checks fail
2  usage error
3  v3 surface unavailable (no data/engine / kernel / dsl / v3 layout yet)
   (--allow-unavailable maps 3 -> 0)
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import sweep_v3 as sv  # noqa: E402

PKG_DIR = ROOT / "src" / "tajweed_embeddings"
DATA_ENGINE_DIR = PKG_DIR / "data" / "engine"
RULES_DIR = ROOT / "rules"
PYPROJECT = ROOT / "pyproject.toml"

EXPECTED_SCHEMA_FILES = (
    "rule.schema.json", "stages.schema.json", "profile.schema.json",
    "profile-compiled.schema.json", "table.schema.json", "fixture.schema.json",
    "overlay.schema.json", "pack.schema.json", "hints.schema.json",
    "rulepack.schema.json", "trace.schema.json", "engine-info.schema.json",
    "manifest.schema.json",
)
EXPECTED_FULL_PACKS = (
    "qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah",
)
EXPECTED_OVERLAYS = (
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "abu_al_harith",
    "duri_kisai", "ibn_wardan", "ibn_jammaz", "ruways", "rawh", "ishaq",
    "idris",
)
BUILD_COMMANDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("compiler", ("-m", "tajweed_embeddings.dsl.compiler", "--check")),
    ("fixtures", ("-m", "tajweed_embeddings.dsl.fixtures", "--check", "--profiles", "all")),
    ("build_rulepack", ("scripts/build_rulepack.py", "--check")),
    ("build_v3_hafs_pack", ("scripts/build_v3_hafs_pack.py", "--check")),
    ("build_v3_packs", ("scripts/build_v3_packs.py", "--check")),
    ("build_v3_overlays", ("scripts/build_v3_overlays.py", "--check")),
)
SIZE_LIMITS = {
    "data_v3_mb": 12.0,
    "total_package_data_mb": 25.0,
    "rulepack_mb": 2.0,
    "profiles_mb": 0.5,
    "tables_mb": 2.0,
}
ANTI_COSMETIC_REFS: Tuple[Tuple[int, int], ...] = (
    (1, 1), (1, 4), (1, 7), (2, 2), (2, 6), (2, 13), (2, 125), (2, 255),
    (3, 75), (3, 81), (4, 35), (7, 44), (7, 138), (9, 109), (10, 1),
    (11, 41), (17, 72), (18, 1), (19, 1), (20, 1), (20, 75), (24, 52),
    (25, 69), (27, 36), (33, 53), (36, 1), (39, 7), (41, 44), (43, 68),
    (52, 37), (67, 3), (68, 1), (75, 27), (83, 14), (90, 7), (99, 7), (114, 1),
)


def _check(name: str, status: str, detail: str = "", **extra: Any) -> Dict[str, Any]:
    out = {"name": name, "status": status, "detail": detail}
    out.update(extra)
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    if root.is_file():
        h.update(root.name.encode())
        h.update(_sha256_file(root).encode())
        return h.hexdigest()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        if p.is_file():
            h.update(_sha256_file(p).encode("ascii"))
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _load_gz_json(path: Path) -> Any:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


# ---------------------------------------------------------------------------
# Static / source audits
# ---------------------------------------------------------------------------


def check_package_hygiene(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("package_hygiene", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    info: Dict[str, Any] = {}
    try:
        py = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    except Exception as exc:
        return _check("package_hygiene", "FAIL", f"cannot parse pyproject.toml: {exc!r}")
    deps = py.get("project", {}).get("dependencies", [])
    bad_deps = [d for d in deps if not str(d).lower().startswith("numpy")]
    if bad_deps:
        problems.append(f"runtime dependencies must be numpy only, found {bad_deps}")
    info["dependencies"] = deps
    opt = py.get("project", {}).get("optional-dependencies", {})
    info["optional_dependencies"] = opt
    yaml_extra = [k for k, vals in opt.items() if any("pyyaml" in str(v).lower() for v in vals)]
    if yaml_extra and "dev" not in yaml_extra:
        problems.append(
            f"PyYAML must live in the dev extra only; found in {yaml_extra}"
        )
    if not yaml_extra:
        problems.append("PyYAML not declared in [project.optional-dependencies].dev")
    globs = (
        py.get("tool", {})
        .get("setuptools", {})
        .get("package-data", {})
        .get("tajweed_embeddings", [])
    )
    info["package_data_globs"] = globs
    if not globs:
        problems.append("no package-data globs found in pyproject.toml")
    forbidden_substrings = ("data/riwayat", "data/hafs", "rules_gen", "rule_trees", "spans")
    for g in globs:
        gs = str(g)
        if any(f in gs for f in forbidden_substrings):
            problems.append(f"package-data glob includes legacy/unpackaged path: {gs}")
    has_sifat = any(str(g) == "data/sifat.json" for g in globs)
    has_v3 = any(str(g).startswith("data/engine/") for g in globs)
    if not has_sifat:
        problems.append("package-data must include data/sifat.json")
    if not has_v3:
        problems.append("package-data must include data/engine/**")
    # Expand globs and verify contents / size.
    expanded: Set[Path] = set()
    for g in globs:
        for p in PKG_DIR.glob(str(g)):
            if p.is_file():
                expanded.add(p.resolve())
    info["expanded_files"] = sorted(
        p.relative_to(PKG_DIR).as_posix() for p in expanded
    )
    unexpected = [
        p.relative_to(PKG_DIR).as_posix()
        for p in expanded
        if p.relative_to(PKG_DIR).as_posix() != "data/sifat.json"
        and not p.relative_to(PKG_DIR).as_posix().startswith("data/engine/")
    ]
    if unexpected:
        problems.append(f"package-data expands outside sifat.json + data/engine: {unexpected[:10]}")
    total_bytes = sum(p.stat().st_size for p in expanded)
    info["total_package_data_bytes"] = total_bytes
    if total_bytes > SIZE_LIMITS["total_package_data_mb"] * 1024 * 1024:
        problems.append(
            f"total package-data {total_bytes/1e6:.2f} MB exceeds "
            f"{SIZE_LIMITS['total_package_data_mb']} MB budget"
        )
    return _check(
        "package_hygiene",
        "PASS" if not problems else "FAIL",
        "; ".join(problems) if problems else "numpy-only deps, dev-only PyYAML, v3-only package-data",
        problems=problems,
        info=info,
    )


def _iter_runtime_py_files() -> List[Path]:
    files: List[Path] = []
    for sub in ("dsl", "kernel", "embedder"):
        d = PKG_DIR / sub
        if d.exists():
            files.extend(sorted(d.rglob("*.py")))
    te = PKG_DIR / "embedder" / "tajweed_embedder.py"
    if te.exists() and te not in files:
        files.append(te)
    init = PKG_DIR / "__init__.py"
    if init.exists():
        files.append(init)
    return files


def check_runtime_imports_no_yaml(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("runtime_imports_no_yaml", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    info: Dict[str, Any] = {}

    # 1) Subprocess probe: importing the package + constructing an embedder
    #    must not load PyYAML.
    code = (
        "import sys; import tajweed_embeddings; "
        "from tajweed_embeddings import TajweedEmbedder; "
        "e = TajweedEmbedder('hafs'); e.text_to_embedding(1, 1); "
        "bad = sorted(m for m in sys.modules if m == 'yaml' or m.startswith('yaml.') or m.startswith('ruamel')); "
        "print('YAML_MODULES=' + repr(bad))"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(ROOT), env=env,
            capture_output=True, text=True, timeout=120,
        )
        out = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        info["probe_rc"] = proc.returncode
        info["probe_out"] = out
        if proc.returncode != 0:
            problems.append(f"runtime probe failed rc={proc.returncode}: {proc.stderr[-300:]}")
        elif out != "YAML_MODULES=[]":
            problems.append(f"PyYAML loaded at runtime: {out}")
    except Exception as exc:
        problems.append(f"runtime probe error: {exc!r}")

    # 2) AST scan: third-party imports in runtime modules must be numpy only;
    #    yaml import allowed only in dsl/loader.py / dsl/compiler.py (build).
    allowed_yaml = {"dsl/loader.py", "dsl/compiler.py"}
    stdlib = set(sys.stdlib_module_names)
    for path in _iter_runtime_py_files():
        rel = path.relative_to(PKG_DIR).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except Exception as exc:
            problems.append(f"cannot parse {rel}: {exc!r}")
            continue

        def walk(node: ast.AST, inside_func: bool = False) -> Iterable[Tuple[ast.AST, bool]]:
            for child in ast.iter_child_nodes(node):
                is_func = inside_func or isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef)
                )
                yield child, is_func
                yield from walk(child, is_func)

        for node, inside_func in walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top == "yaml" or top.startswith("ruamel"):
                        if rel not in allowed_yaml:
                            problems.append(f"{rel}:{node.lineno}: imports yaml in runtime module")
                        elif not inside_func and rel == "dsl/loader.py":
                            problems.append(
                                f"{rel}:{node.lineno}: top-level yaml import (must be lazy)"
                            )
                    elif (
                        top not in stdlib
                        and top not in ("numpy", "tajweed_embeddings")
                        and top != "__future__"
                    ):
                        problems.append(f"{rel}:{node.lineno}: unexpected third-party import {top!r}")
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    # relative import inside the package (internal)
                    continue
                mod = node.module or ""
                top = mod.split(".", 1)[0]
                if top == "yaml" or top.startswith("ruamel"):
                    if rel not in allowed_yaml:
                        problems.append(f"{rel}:{node.lineno}: imports yaml in runtime module")
                    elif not inside_func and rel == "dsl/loader.py":
                        problems.append(f"{rel}:{node.lineno}: top-level yaml import (must be lazy)")
                elif (
                    top
                    and top not in stdlib
                    and top not in ("numpy", "tajweed_embeddings")
                    and top != "__future__"
                ):
                    problems.append(f"{rel}:{node.lineno}: unexpected third-party import {top!r}")
    return _check(
        "runtime_imports_no_yaml",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:6]) if problems else "runtime imports stdlib+numpy only; no YAML",
        problems=problems,
        info=info,
    )


def check_rule_branch_audit(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("rule_branch_audit", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    targets: List[Path] = []
    for sub in ("dsl", "kernel"):
        d = PKG_DIR / sub
        if d.exists():
            targets.extend(sorted(d.rglob("*.py")))
    te = PKG_DIR / "embedder" / "tajweed_embedder.py"
    if te.exists():
        targets.append(te)
    if not targets:
        return _check("rule_branch_audit", "UNAVAILABLE", "dsl/kernel modules missing")
    riwayah_branches: List[str] = []
    # Layout/catalog definitions are explicitly allowed to map riwayah ids
    # (contract non-negotiable #1: "outside layout/catalog definitions").
    layout_exempt = {"kernel/layout.py", "kernel/catalog.py"}
    for path in targets:
        rel = path.relative_to(PKG_DIR).as_posix()
        src = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(path))
        except Exception as exc:
            problems.append(f"cannot parse {rel}: {exc!r}")
            continue
        for node in ast.walk(tree):
            if rel in layout_exempt:
                # still forbid legacy engine/rules_gen imports below
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod = (
                        node.module
                        if isinstance(node, ast.ImportFrom)
                        else ",".join(a.name for a in node.names)
                    ) or ""
                    if "RiwayahRuleEngine" in (mod + str(ast.dump(node))):
                        riwayah_branches.append(f"{rel}:{node.lineno}: imports RiwayahRuleEngine")
                    if "rules_gen" in mod:
                        riwayah_branches.append(f"{rel}:{node.lineno}: imports rules_gen")
                continue
            if isinstance(node, ast.Compare):
                parts = [node.left] + list(node.comparators)
                has_riwayah = any(
                    (isinstance(p, ast.Name) and p.id in ("riwayah", "riwayah_id"))
                    or (isinstance(p, ast.Attribute) and p.attr == "riwayah")
                    for p in parts
                )
                has_str = any(isinstance(p, ast.Constant) and isinstance(p.value, str) for p in parts)
                if has_riwayah and has_str:
                    riwayah_branches.append(f"{rel}:{node.lineno}: riwayah string comparison")
            if isinstance(node, ast.Name) and node.id == "_is_legacy_hafs":
                riwayah_branches.append(f"{rel}:{node.lineno}: _is_legacy_hafs")
            if isinstance(node, ast.If):
                test = node.test
                names = {
                    n.id for n in ast.walk(test) if isinstance(n, ast.Name)
                }
                if "riwayah" in names or "riwayah_id" in names:
                    riwayah_branches.append(f"{rel}:{node.lineno}: if-branch on riwayah")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = (
                    node.module
                    if isinstance(node, ast.ImportFrom)
                    else ",".join(a.name for a in node.names)
                ) or ""
                if "RiwayahRuleEngine" in (mod + str(ast.dump(node))):
                    riwayah_branches.append(f"{rel}:{node.lineno}: imports RiwayahRuleEngine")
                if "rules_gen" in mod:
                    riwayah_branches.append(f"{rel}:{node.lineno}: imports rules_gen")
            if isinstance(node, ast.Name) and node.id == "RiwayahRuleEngine":
                riwayah_branches.append(f"{rel}:{node.lineno}: references RiwayahRuleEngine")
    # Also scan runtime source text for the contract grep pattern.
    for path in targets:
        rel = path.relative_to(PKG_DIR).as_posix()
        if rel in layout_exempt:
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if re.search(r"\briwayah\s*==|==\s*riwayah\b|\bis_legacy_hafs\b", line):
                tag = f"{rel}:{i}: {stripped[:120]}"
                if not any(tag.split(":")[0] == b.split(":")[0] and tag.split(":")[1] == b.split(":")[1] for b in riwayah_branches):
                    riwayah_branches.append(tag)
    # Legacy retirement: RiwayahRuleEngine / rules_gen must not be importable
    # from the runtime package.
    retired_hits: List[str] = []
    for mod in (
        "tajweed_embeddings.riwayat.engine",
        "tajweed_embeddings.riwayat.normalize",
        "tajweed_embeddings.riwayat.secondary",
        "tajweed_embeddings.riwayat.sifat",
        "tajweed_embeddings.rules_gen",
    ):
        try:
            spec = importlib.util.find_spec(mod)
        except Exception:
            spec = None
        if spec is not None:
            retired_hits.append(f"importable legacy module: {mod}")
    if riwayah_branches:
        problems.append(
            f"riwayah/rule branches found ({len(riwayah_branches)}): "
            + "; ".join(riwayah_branches[:8])
        )
    return _check(
        "rule_branch_audit",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:4]) if problems else "no riwayah branches / legacy engine in runtime paths",
        problems=problems,
        branches=riwayah_branches[:30],
        retired_modules=retired_hits,
        retired_note=(
            "legacy modules still importable (expected until legacy retirement lands)"
            if retired_hits
            else ""
        ),
    )


def check_legacy_retirement(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("legacy_retirement", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    present = [
        f"riwayat/{name}.py"
        for name in ("engine", "normalize", "secondary", "sifat")
        if (PKG_DIR / "riwayat" / f"{name}.py").exists()
    ]
    if present:
        problems.append(f"retired modules still present: {present}")
    if (PKG_DIR / "rules_gen").exists():
        problems.append("src/tajweed_embeddings/rules_gen still present (must move to archive/rules_gen)")
    archive = ROOT / "archive" / "rules_gen"
    return _check(
        "legacy_retirement",
        "PASS" if not problems else "FAIL",
        "; ".join(problems) if problems else "legacy modules retired; rules_gen archived",
        problems=problems,
        archive_present=archive.is_dir(),
    )


def check_engine_info(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("engine_info", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    shas: Dict[str, str] = {}
    required = {
        "engine_version", "rule_set_version", "schema_version", "profile_version",
        "layout_version", "profile_id", "hints_version", "normalization_version",
        "rulepack_sha256", "data_sha256",
    }
    try:
        from tajweed_embeddings import TajweedEmbedder, available_riwayat

        for rid in available_riwayat():
            emb = TajweedEmbedder(rid)
            info = getattr(emb, "engine_info", None)
            if not isinstance(info, dict):
                problems.append(f"{rid}: missing engine_info dict")
                continue
            missing = sorted(required - set(info))
            if missing:
                problems.append(f"{rid}: engine_info missing {missing}")
            if info.get("layout_version") != sv.LAYOUT_VERSION_V3:
                problems.append(f"{rid}: layout_version={info.get('layout_version')!r}")
            if info.get("profile_id") != rid:
                problems.append(f"{rid}: profile_id={info.get('profile_id')!r}")
            if str(info.get("engine_version")) != "3.0.0":
                problems.append(f"{rid}: engine_version={info.get('engine_version')!r}")
            if str(info.get("rule_set_version")) != "3.0.0":
                problems.append(f"{rid}: rule_set_version={info.get('rule_set_version')!r}")
            if info.get("schema_version") != "tajweed-rule/1":
                problems.append(f"{rid}: schema_version={info.get('schema_version')!r}")
            if str(info.get("profile_version")) not in ("2", "2.0"):
                problems.append(f"{rid}: profile_version={info.get('profile_version')!r}")
            if str(info.get("hints_version")) != "v3-hints-1":
                problems.append(f"{rid}: hints_version={info.get('hints_version')!r}")
            if str(info.get("normalization_version")) != "v3-norm-1":
                problems.append(f"{rid}: normalization_version={info.get('normalization_version')!r}")
            if getattr(emb, "layout_version", None) != sv.LAYOUT_VERSION_V3:
                problems.append(f"{rid}: embedder.layout_version={getattr(emb, 'layout_version', None)!r}")
            if getattr(emb, "embedding_dim", None) != 97 or getattr(emb, "n_rules", None) != 34:
                problems.append(
                    f"{rid}: layout dims {getattr(emb, 'embedding_dim', None)}/"
                    f"{getattr(emb, 'n_rules', None)} != 97/34"
                )
            shas[rid] = str(info.get("rulepack_sha256", ""))
    except Exception as exc:
        return _check("engine_info", "FAIL", f"probe failed: {exc!r}")
    distinct_shas = sorted(set(shas.values()))
    if len(distinct_shas) != 1 or not distinct_shas[0]:
        problems.append(f"rulepack_sha256 not identical across profiles: {distinct_shas[:4]}")
    return _check(
        "engine_info",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:5]) if problems else f"20 profiles share rulepack_sha256={distinct_shas[0][:16]}…",
        problems=problems,
        rulepack_sha256=distinct_shas[0] if len(distinct_shas) == 1 else distinct_shas,
    )


# ---------------------------------------------------------------------------
# Build / manifest / lock / size
# ---------------------------------------------------------------------------


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def check_deterministic_builds(
    v3_ok: bool, reasons: List[str], *, skip: bool = False, skip_fixtures: bool = False,
    timeout: int = 600,
) -> Dict[str, Any]:
    if not v3_ok:
        return _check("deterministic_builds", "UNAVAILABLE", "; ".join(reasons[:3]))
    if skip:
        return _check("deterministic_builds", "SKIPPED", "--skip-build-checks")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    results: List[Dict[str, Any]] = []
    unavailable: List[str] = []
    failures: List[str] = []
    for name, cmd in BUILD_COMMANDS:
        if name == "fixtures" and skip_fixtures:
            results.append({"name": name, "status": "SKIPPED"})
            continue
        if cmd[0] == "-m":
            if not _module_exists(cmd[1]):
                results.append(
                    {"name": name, "status": "UNAVAILABLE", "detail": f"module {cmd[1]} missing"}
                )
                unavailable.append(name)
                continue
            argv = [sys.executable, *cmd]
        else:
            script = ROOT / cmd[0]
            if not script.exists():
                results.append(
                    {"name": name, "status": "UNAVAILABLE", "detail": f"{cmd[0]} missing"}
                )
                unavailable.append(name)
                continue
            argv = [sys.executable, str(script), *cmd[1:]]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                argv, cwd=str(ROOT), env=env, capture_output=True, text=True,
                timeout=timeout,
            )
            dt = time.perf_counter() - t0
            entry = {
                "name": name,
                "cmd": " ".join(argv[1:]),
                "rc": proc.returncode,
                "seconds": round(dt, 2),
                "stdout_tail": proc.stdout[-1500:],
                "stderr_tail": proc.stderr[-1500:],
                "status": "PASS" if proc.returncode == 0 else "FAIL",
            }
            if proc.returncode != 0:
                failures.append(f"{name} rc={proc.returncode}")
            results.append(entry)
        except subprocess.TimeoutExpired:
            results.append(
                {"name": name, "status": "FAIL", "detail": f"timeout after {timeout}s"}
            )
            failures.append(f"{name} timeout")
        except Exception as exc:
            results.append({"name": name, "status": "FAIL", "detail": repr(exc)})
            failures.append(f"{name} error")
    if failures:
        status = "FAIL"
        detail = "; ".join(failures)
    elif unavailable and len(unavailable) == len([r for r in results if r["status"] != "SKIPPED"]):
        status = "UNAVAILABLE"
        detail = f"no build commands available yet: {unavailable}"
    elif unavailable:
        status = "PASS"
        detail = f"available checks pass; unavailable: {unavailable}"
    else:
        status = "PASS"
        detail = "all build --check commands deterministic (rc=0)"
    return _check(
        "deterministic_builds", status, detail,
        commands=results, failures=failures, unavailable=unavailable,
    )


def _extract_manifest_file_hashes(obj: Any) -> Dict[str, str]:
    results: Dict[str, str] = {}
    hex64 = re.compile(r"^[0-9a-f]{64}$")

    def looks_like_path(p: str) -> bool:
        return "/" in p or p.endswith((".gz", ".json", ".md", ".yaml", ".yml"))

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            h = node.get("sha256") or node.get("sha256_hex") or node.get("hash")
            p = node.get("path") or node.get("file") or node.get("name")
            if isinstance(h, str) and hex64.match(h) and isinstance(p, str) and looks_like_path(p):
                results[p.lstrip("./")] = h
            for k, v in node.items():
                if isinstance(k, str) and isinstance(v, str) and hex64.match(v) and looks_like_path(k):
                    results[k.lstrip("./")] = v
                elif isinstance(k, str) and isinstance(v, dict) and looks_like_path(k):
                    h = v.get("sha256") or v.get("sha256_hex") or v.get("hash")
                    if (
                        isinstance(h, str) and hex64.match(h)
                        and not (v.get("path") or v.get("file") or v.get("name"))
                    ):
                        results[k.lstrip("./")] = h
                    else:
                        walk(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(obj)
    return results


def check_manifest_and_lock(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("manifest_and_rulepack_lock", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    info: Dict[str, Any] = {}
    manifest_path = DATA_ENGINE_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        problems.append("data/engine/MANIFEST.json missing")
        manifest = {}
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            problems.append(f"MANIFEST.json unparseable: {exc!r}")
            manifest = {}
        if manifest.get("schema") != "tajweed-v3-manifest-1":
            problems.append(f"MANIFEST schema={manifest.get('schema')!r}, expected tajweed-v3-manifest-1")
        listed = _extract_manifest_file_hashes(manifest)
        info["manifest_listed_files"] = len(listed)
        if not listed:
            problems.append("could not extract per-file sha256 entries from MANIFEST.json")
        def _norm_rel(rel: str) -> str:
            r = rel.lstrip("./")
            for prefix in ("src/tajweed_embeddings/data/engine/", "data/engine/"):
                if r.startswith(prefix):
                    r = r[len(prefix):]
            return r

        listed = {_norm_rel(k): v for k, v in listed.items()}
        info["manifest_listed_files"] = len(listed)
        actual_files = sorted(
            p.relative_to(DATA_ENGINE_DIR).as_posix()
            for p in DATA_ENGINE_DIR.rglob("*")
            if p.is_file() and p.name != "MANIFEST.json"
        )
        unlisted = [f for f in actual_files if f not in listed]
        if listed and unlisted:
            problems.append(f"{len(unlisted)} data/engine files not hashed in MANIFEST: {unlisted[:6]}")
        mismatches: List[str] = []
        for rel, expected in listed.items():
            candidates = [
                DATA_ENGINE_DIR / rel,
                DATA_ENGINE_DIR / rel.removeprefix("engine/"),
                PKG_DIR / "data" / rel,
                PKG_DIR / "data" / "engine" / rel,
                PKG_DIR / rel,
            ]
            path = next((c for c in candidates if c.exists()), None)
            if path is None:
                mismatches.append(f"missing {rel}")
            elif _sha256_file(path) != expected:
                mismatches.append(f"hash mismatch {rel}")
        if mismatches:
            problems.append(f"MANIFEST hash issues ({len(mismatches)}): {mismatches[:5]}")
        info["manifest_mismatches"] = mismatches[:20]
        for required in ("rulepack.json.gz", "profiles.json.gz", "tables.json.gz"):
            if not (DATA_ENGINE_DIR / required).exists():
                problems.append(f"missing data/engine/{required}")
        for pack in EXPECTED_FULL_PACKS + ("hafs",):
            if not (DATA_ENGINE_DIR / "text" / f"{pack}.json.gz").exists():
                problems.append(f"missing data/engine/text/{pack}.json.gz")
        for rid in EXPECTED_OVERLAYS:
            if not (DATA_ENGINE_DIR / "overlays" / f"{rid}.json.gz").exists():
                problems.append(f"missing data/engine/overlays/{rid}.json.gz")
        if not (DATA_ENGINE_DIR / "NOTICE.md").exists():
            problems.append("missing data/engine/NOTICE.md")
        if not (DATA_ENGINE_DIR / "sources.json").exists():
            problems.append("missing data/engine/sources.json")

    # Rulepack lock cross-check.
    lock_path = RULES_DIR / "rulepack.lock.json"
    lock_info: Dict[str, Any] = {}
    if not lock_path.exists():
        problems.append("rules/rulepack.lock.json missing")
    else:
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception as exc:
            problems.append(f"rulepack.lock.json unparseable: {exc!r}")
            lock = {}
        lock_hashes = {
            m for m in re.findall(r"[0-9a-f]{64}", json.dumps(lock))
        }
        lock_info["lock_hashes"] = sorted(lock_hashes)
        lock_info["lock_keys"] = sorted(lock.keys()) if isinstance(lock, dict) else []
        computed: Dict[str, str] = {}
        rp = DATA_ENGINE_DIR / "rulepack.json.gz"
        if rp.exists():
            computed["rulepack_file_sha256"] = _sha256_file(rp)
        try:
            from tajweed_embeddings import TajweedEmbedder

            emb = TajweedEmbedder("hafs")
            info_e = getattr(emb, "engine_info", {}) or {}
            if info_e.get("rulepack_sha256"):
                computed["engine_info_rulepack_sha256"] = str(info_e["rulepack_sha256"])
        except Exception:
            pass
        for fn_name in ("rulepack_sha256", "engine_info"):
            if _module_exists("tajweed_embeddings"):
                try:
                    import tajweed_embeddings as te

                    fn = getattr(te, fn_name, None)
                    if callable(fn):
                        val = fn()
                        if fn_name == "rulepack_sha256" and isinstance(val, str):
                            computed["module_rulepack_sha256"] = val
                        elif fn_name == "engine_info" and isinstance(val, dict):
                            if val.get("rulepack_sha256"):
                                computed["module_engine_info_rulepack_sha256"] = str(
                                    val["rulepack_sha256"]
                                )
                except Exception:
                    pass
        lock_info["computed_hashes"] = computed
        if not lock_hashes:
            problems.append("rulepack.lock.json contains no sha256 hashes")
        elif computed and not (lock_hashes & set(computed.values())):
            problems.append(
                "rulepack.lock.json hashes do not match compiled rulepack / engine_info sha256"
            )
        if not computed:
            problems.append("could not compute any rulepack sha256 for lock comparison")
        for key in ("rule_set_version", "schema"):
            if isinstance(lock, dict) and key not in lock:
                # tolerate nested version maps, but record
                if key not in json.dumps(lock):
                    problems.append(f"rulepack.lock.json missing {key!r}")
    info["lock"] = lock_info
    return _check(
        "manifest_and_rulepack_lock",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:6]) if problems else "manifest hashes + rulepack lock consistent",
        problems=problems,
        info=info,
    )


def check_size_budget(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("size_budget", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    mb = 1024.0 * 1024.0
    sizes: Dict[str, float] = {}
    data_bytes = _dir_size_bytes(DATA_ENGINE_DIR)
    sizes["data_v3_mb"] = round(data_bytes / mb, 4)
    if sizes["data_v3_mb"] > SIZE_LIMITS["data_v3_mb"]:
        problems.append(f"data/engine {sizes['data_v3_mb']} MB > {SIZE_LIMITS['data_v3_mb']} MB")
    sifat = PKG_DIR / "data" / "sifat.json"
    total_bytes = data_bytes + (sifat.stat().st_size if sifat.exists() else 0)
    sizes["total_package_data_mb"] = round(total_bytes / mb, 4)
    if sizes["total_package_data_mb"] > SIZE_LIMITS["total_package_data_mb"]:
        problems.append(
            f"total package-data {sizes['total_package_data_mb']} MB > "
            f"{SIZE_LIMITS['total_package_data_mb']} MB"
        )
    for rel, key, limit in (
        ("rulepack.json.gz", "rulepack_mb", SIZE_LIMITS["rulepack_mb"]),
        ("profiles.json.gz", "profiles_mb", SIZE_LIMITS["profiles_mb"]),
        ("tables.json.gz", "tables_mb", SIZE_LIMITS["tables_mb"]),
    ):
        p = DATA_ENGINE_DIR / rel
        val = round(p.stat().st_size / mb, 4) if p.exists() else 0.0
        sizes[key] = val
        if p.exists() and val > limit:
            problems.append(f"{rel} {val} MB > {limit} MB")
    # Forbidden per-riwayah span artifacts.
    forbidden = [
        p.relative_to(DATA_ENGINE_DIR).as_posix()
        for p in DATA_ENGINE_DIR.rglob("*")
        if p.is_file() and ("span" in p.name.lower() or "rule_tree" in str(p).lower())
    ]
    if forbidden:
        problems.append(f"forbidden span/tree artifacts in data/engine: {forbidden[:5]}")
    return _check(
        "size_budget",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:5]) if problems else f"data/engine={sizes['data_v3_mb']}MB total={sizes['total_package_data_mb']}MB",
        problems=problems,
        sizes=sizes,
        limits=SIZE_LIMITS,
    )


# ---------------------------------------------------------------------------
# Rules / provenance audit
# ---------------------------------------------------------------------------


def _load_yaml_docs(path: Path) -> List[Any]:
    try:
        import yaml
    except Exception:
        return []
    docs: List[Any] = []
    try:
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if doc is None:
                continue
            if isinstance(doc, list):
                docs.extend(doc)
            elif isinstance(doc, dict):
                docs.append(doc)
    except Exception:
        return []
    return docs


def _flatten_docs(obj: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            out.append(x)
            for v in x.values():
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(x, list):
            for item in x:
                walk(item)

    walk(obj)
    return out


def _review_violations(obj: Any, where: str) -> List[str]:
    bad: List[str] = []

    def walk(x: Any, path: str) -> None:
        if isinstance(x, dict):
            status = x.get("status")
            if isinstance(status, str) and status == "scholar_reviewed":
                reviewer = x.get("reviewer")
                date = x.get("date")
                if not reviewer or not date:
                    bad.append(f"{where}:{path} scholar_reviewed without reviewer+date")
            rev = x.get("review")
            if isinstance(rev, dict) and rev.get("status") == "scholar_reviewed":
                if not rev.get("reviewer") or not rev.get("date"):
                    bad.append(f"{where}:{path}.review scholar_reviewed without reviewer+date")
            for k, v in x.items():
                walk(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")

    walk(obj, "$")
    return bad


def check_rules_docs(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("rules_docs_and_schemas", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    info: Dict[str, Any] = {}
    schema_dir = RULES_DIR / "schema"
    missing_schemas = [s for s in EXPECTED_SCHEMA_FILES if not (schema_dir / s).exists()]
    if missing_schemas:
        problems.append(f"missing schema files: {missing_schemas}")
    for rel in ("stages.yaml", "catalog.yaml"):
        if not (RULES_DIR / rel).exists():
            problems.append(f"missing rules/{rel}")
    rule_docs: List[Dict[str, Any]] = []
    for p in sorted((RULES_DIR / "rules").rglob("*.yaml")):
        for doc in _load_yaml_docs(p):
            if isinstance(doc, dict) and ("id" in doc and "effects" in doc):
                rule_docs.append(doc)
    info["rule_doc_count"] = len(rule_docs)
    if len(rule_docs) < 34:
        problems.append(f"only {len(rule_docs)} rule documents under rules/rules (need >=34)")
    doc_ids: Set[str] = set()
    families: Set[str] = set()
    doc_problems: List[str] = []
    for doc in rule_docs:
        rid = str(doc.get("id", ""))
        if rid:
            doc_ids.add(rid)
            families.add(rid.split(".", 1)[0])
        if doc.get("rule"):
            families.add(str(doc["rule"]))
        if doc.get("schema") != "tajweed-rule/1":
            doc_problems.append(f"{rid}: schema={doc.get('schema')!r}")
        if not doc.get("stage"):
            doc_problems.append(f"{rid}: missing stage")
        prov = doc.get("provenance") or {}
        if not isinstance(prov, dict):
            doc_problems.append(f"{rid}: provenance not a mapping")
            prov = {}
        cites = prov.get("citations")
        if not isinstance(cites, list) or not cites:
            doc_problems.append(f"{rid}: missing citations")
        if prov.get("confidence") not in ("high", "medium", "low"):
            doc_problems.append(f"{rid}: bad confidence {prov.get('confidence')!r}")
        review = prov.get("review") or {}
        if not isinstance(review, dict) or review.get("status") not in (
            "unreviewed", "ai_drafted", "scholar_reviewed"
        ):
            doc_problems.append(f"{rid}: bad review status {review!r}")
        doc_problems.extend(_review_violations(doc, f"rule:{rid}"))
    missing_families = sorted(set(sv.EXTENDED_RULE_NAMES) - families)
    if missing_families:
        problems.append(f"vector rules without a rule document: {missing_families}")
    if doc_problems:
        problems.append(f"rule doc validation issues ({len(doc_problems)}): {doc_problems[:5]}")
    info["rule_families_covered"] = sorted(set(sv.EXTENDED_RULE_NAMES) & families)

    # Fixtures: inline + sidecar documents under rules/fixtures.
    fixture_pos: Dict[str, int] = {}
    fixture_neg: Dict[str, int] = {}
    fixture_docs = 0

    def record_fixture(rule_ref: str, kind: Optional[str], expect_flags: bool = False) -> None:
        nonlocal fixture_docs
        fixture_docs += 1
        key = rule_ref
        if kind == "positive":
            fixture_pos[key] = fixture_pos.get(key, 0) + 1
        elif kind == "negative":
            fixture_neg[key] = fixture_neg.get(key, 0) + 1
        else:
            # Fallback: infer by id substring.
            low = key.lower()
            if ".positive." in low or low.endswith(".positive"):
                fixture_pos[key.split(".positive", 1)[0]] = fixture_pos.get(key.split(".positive", 1)[0], 0) + 1
            elif ".negative." in low or low.endswith(".negative"):
                fixture_neg[key.split(".negative", 1)[0]] = fixture_neg.get(key.split(".negative", 1)[0], 0) + 1

    for doc in rule_docs:
        rid = str(doc.get("id", ""))
        fx = doc.get("fixtures")
        if isinstance(fx, dict):
            for kind in ("positive", "negative"):
                items = fx.get(kind)
                if isinstance(items, list):
                    for _ in items:
                        record_fixture(rid, kind)
    fixtures_dir = RULES_DIR / "fixtures"
    sidecar_rule_ids: Set[str] = set()
    if fixtures_dir.exists():
        def _fixture_items(doc: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], str]]:
            """Yield (key, item_dict, kind_hint) for a fixture source document."""
            out: List[Tuple[str, Dict[str, Any], str]] = []
            rid_ref = str(doc.get("rule_id", ""))
            if rid_ref:
                out.append((str(doc.get("id", "")), doc, rid_ref))
                return out
            # Grouped form: {positive: [...], negative: [...]} possibly with rule_id
            base_rid = str(doc.get("rule_id", doc.get("id", "")))
            for kind in ("positive", "negative"):
                items = doc.get(kind)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            out.append(
                                (str(item.get("id", "")), item, str(item.get("rule_id", base_rid)))
                            )
            return out

        for p in sorted(fixtures_dir.rglob("*.yaml")):
            for d in _load_yaml_docs(p):
                if not isinstance(d, dict):
                    continue
                for fid, item, rid_ref in _fixture_items(d):
                    if not rid_ref:
                        continue
                    sidecar_rule_ids.add(rid_ref)
                    kind = None
                    if ".positive" in fid or fid.endswith(".positive"):
                        kind = "positive"
                    elif ".negative" in fid or fid.endswith(".negative"):
                        kind = "negative"
                    if kind:
                        record_fixture(rid_ref, kind)
                    else:
                        expect = item.get("expect") or {}
                        flags = expect.get("flags") if isinstance(expect, dict) else None
                        record_fixture(rid_ref, "positive" if flags else "negative")
    info["fixture_docs"] = fixture_docs
    info["fixture_rule_ids"] = len(sidecar_rule_ids)
    covered_pos = {k for k, v in fixture_pos.items() if v > 0}
    covered_neg = {k for k, v in fixture_neg.items() if v > 0}
    if not fixture_docs:
        problems.append("no fixtures found (inline or rules/fixtures/**)")
    else:
        missing_pos = sorted(doc_ids - covered_pos) if doc_ids else []
        missing_neg = sorted(doc_ids - covered_neg) if doc_ids else []
        if missing_pos:
            problems.append(f"rule docs without positive fixture: {missing_pos[:8]}")
        if missing_neg:
            problems.append(f"rule docs without negative fixture: {missing_neg[:8]}")
    return _check(
        "rules_docs_and_schemas",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:5]) if problems else f"{len(rule_docs)} rule docs, 34/34 vector rules covered",
        problems=problems,
        info=info,
    )


def check_provenance_audit(v3_ok: bool, reasons: List[str]) -> Dict[str, Any]:
    if not v3_ok:
        return _check("provenance_audit", "UNAVAILABLE", "; ".join(reasons[:3]))
    problems: List[str] = []
    info: Dict[str, Any] = {}
    review_bad: List[str] = []
    entry_bad: List[str] = []

    def check_entries(entries: Any, where: str, key: str, require_confidence: bool = True) -> None:
        if not isinstance(entries, list):
            return
        for i, ent in enumerate(entries):
            if not isinstance(ent, dict):
                continue
            src = ent.get("source")
            conf = ent.get("confidence")
            prov = ent.get("provenance")
            if isinstance(prov, dict):
                src = src or prov.get("source")
                conf = conf or prov.get("confidence")
            elif isinstance(prov, str) and prov:
                src = src or prov
            if not src:
                entry_bad.append(f"{where}.{key}[{i}]: missing source")
            if require_confidence and not conf:
                entry_bad.append(f"{where}.{key}[{i}]: missing confidence")

    # Compiled profiles
    profiles_path = DATA_ENGINE_DIR / "profiles.json.gz"
    if not profiles_path.exists():
        problems.append("data/engine/profiles.json.gz missing")
    else:
        try:
            pdoc = _load_gz_json(profiles_path)
        except Exception as exc:
            problems.append(f"profiles.json.gz unparseable: {exc!r}")
            pdoc = {}
        review_bad.extend(_review_violations(pdoc, "profiles"))
        profiles = pdoc.get("profiles", pdoc) if isinstance(pdoc, dict) else {}
        if isinstance(profiles, dict):
            profile_items = list(profiles.items())
        elif isinstance(profiles, list):
            profile_items = [(str(p.get("id", i)), p) for i, p in enumerate(profiles)]
        else:
            profile_items = []
        info["profiles_found"] = len(profile_items)
        for rid, prof in profile_items:
            if not isinstance(prof, dict):
                continue
            supported = prof.get("supported_rules")
            conf = prof.get("rule_confidence")
            cites = prof.get("rule_citations")
            if not isinstance(supported, list) or not supported:
                problems.append(f"profile {rid}: supported_rules missing/empty")
                continue
            if isinstance(conf, dict):
                miss_c = sorted(set(supported) - set(conf))
                if miss_c:
                    problems.append(f"profile {rid}: rule_confidence missing {miss_c[:5]}")
            else:
                problems.append(f"profile {rid}: rule_confidence missing")
            if isinstance(cites, dict):
                miss_k = sorted(set(supported) - set(cites))
                if miss_k:
                    problems.append(f"profile {rid}: rule_citations missing {miss_k[:5]}")
            else:
                problems.append(f"profile {rid}: rule_citations missing")
            meta = prof.get("metadata") or prof.get("provenance") or {}
            if isinstance(meta, dict):
                if not (meta.get("citations") or meta.get("source") or meta.get("sources")):
                    problems.append(f"profile {rid}: metadata lacks citations/source")
                if not (meta.get("confidence") or meta.get("conflict")):
                    # profile-level confidence may live in provenance/rule_confidence
                    if not prof.get("confidence"):
                        problems.append(f"profile {rid}: lacks confidence")
            # conflicts honesty: record rather than require non-empty
        info["compiled_profile_ids"] = sorted(str(k) for k, _ in profile_items)

    # Compiled rulepack
    rp_path = DATA_ENGINE_DIR / "rulepack.json.gz"
    if rp_path.exists():
        try:
            rpdoc = _load_gz_json(rp_path)
            review_bad.extend(_review_violations(rpdoc, "rulepack"))
            rp_rules = None
            if isinstance(rpdoc, dict):
                for k in ("rules", "rule_docs", "rule_documents"):
                    if isinstance(rpdoc.get(k), (list, dict)):
                        rp_rules = rpdoc[k]
                        break
            if rp_rules is not None:
                rules_list = (
                    list(rp_rules.values()) if isinstance(rp_rules, dict) else rp_rules
                )
                info["compiled_rule_docs"] = len(rules_list)
                for r in rules_list:
                    if not isinstance(r, dict):
                        continue
                    prov = r.get("provenance") or {}
                    rid = r.get("id", "?")
                    if isinstance(prov, dict):
                        if not prov.get("citations"):
                            entry_bad.append(f"rulepack:{rid}: missing citations")
                        if prov.get("confidence") not in ("high", "medium", "low"):
                            entry_bad.append(f"rulepack:{rid}: missing/bad confidence")
        except Exception as exc:
            problems.append(f"rulepack.json.gz unparseable: {exc!r}")

    # Compiled overlays
    overlay_dir = DATA_ENGINE_DIR / "overlays"
    if overlay_dir.exists():
        n_overlays = 0
        for p in sorted(overlay_dir.glob("*.json.gz")):
            n_overlays += 1
            try:
                odoc = _load_gz_json(p)
            except Exception as exc:
                entry_bad.append(f"overlay {p.name}: unparseable {exc!r}")
                continue
            review_bad.extend(_review_violations(odoc, f"overlay:{p.name}"))
            if isinstance(odoc, dict):
                for key in ("word_ops", "rule_ops", "optional_faces", "entries"):
                    check_entries(odoc.get(key), f"overlay:{p.name}", key)
                check_entries(
                    odoc.get("delete_tokens"), f"overlay:{p.name}", "delete_tokens",
                    require_confidence=False,
                )
        info["overlays_checked"] = n_overlays

    if review_bad:
        problems.append(f"scholar_reviewed violations ({len(review_bad)}): {review_bad[:5]}")
    if entry_bad:
        problems.append(f"missing source/confidence ({len(entry_bad)}): {entry_bad[:6]}")
    return _check(
        "provenance_audit",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:5]) if problems else "profiles/rules/overlays have provenance; review honesty ok",
        problems=problems,
        info=info,
    )


# ---------------------------------------------------------------------------
# Offline / read-only
# ---------------------------------------------------------------------------


def check_offline_readonly(
    v3_ok: bool, reasons: List[str], *, skip: bool = False
) -> Dict[str, Any]:
    if not v3_ok:
        return _check("offline_readonly", "UNAVAILABLE", "; ".join(reasons[:3]))
    if skip:
        return _check("offline_readonly", "SKIPPED", "--skip-offline")
    # Copy runtime data into a read-only temp dir, block network/subprocess,
    # construct all 20 profiles with data_dir override and embed sample ayat.
    tmp_root = Path(tempfile.mkdtemp(prefix="tj_v3_ro_"))
    problems: List[str] = []
    info: Dict[str, Any] = {}
    try:
        data = tmp_root / "data"
        data.mkdir()
        sifat = PKG_DIR / "data" / "sifat.json"
        if sifat.exists():
            shutil.copyfile(sifat, data / "sifat.json")
        if DATA_ENGINE_DIR.exists():
            shutil.copytree(DATA_ENGINE_DIR, data / "engine")
        # Some override roots expect data_dir/v3; also provide data_dir/sifat.json.
        for p in sorted(data.rglob("*"), reverse=True):
            os.chmod(p, 0o555 if p.is_dir() else 0o444)
        os.chmod(data, 0o555)
        before = _tree_digest(data)
        pkg_before = _tree_digest(DATA_ENGINE_DIR)

        calls = {"socket": 0, "subprocess": 0, "popen": 0}
        orig_socket = socket.socket
        orig_create = socket.create_connection
        orig_run = subprocess.run
        orig_popen = subprocess.Popen

        def blocked_socket(*a, **k):
            calls["socket"] += 1
            raise RuntimeError("network blocked by verify_v3")

        def blocked_run(*a, **k):
            calls["subprocess"] += 1
            raise RuntimeError("subprocess blocked by verify_v3")

        def blocked_popen(*a, **k):
            calls["popen"] += 1
            raise RuntimeError("subprocess.Popen blocked by verify_v3")

        # Import the package (and its lazy stdlib deps such as ssl/http)
        # before patching socket/subprocess classes.
        try:
            from tajweed_embeddings import TajweedEmbedder, available_riwayat
        except Exception as exc:
            problems.append(f"cannot import tajweed_embeddings: {exc!r}")
            TajweedEmbedder = None  # type: ignore[assignment]
            available_riwayat = None  # type: ignore[assignment]

        try:
            socket.socket = blocked_socket
            socket.create_connection = blocked_socket
            subprocess.run = blocked_run
            subprocess.Popen = blocked_popen

            n_ok = 0
            if TajweedEmbedder is None or available_riwayat is None:
                raise RuntimeError("import failed before read-only probe")
            for rid in available_riwayat():
                e = TajweedEmbedder(rid, data_dir=data)
                emb = e.text_to_embedding(1, 1)
                if len(emb) == 0:
                    problems.append(f"{rid}: empty embedding for 1:1")
                emb2 = e.text_to_embedding(2, 2)
                if len(emb2) == 0:
                    problems.append(f"{rid}: empty embedding for 2:2")
                if getattr(e, "layout_version", None) != sv.LAYOUT_VERSION_V3:
                    problems.append(f"{rid}: layout_version {getattr(e, 'layout_version', None)!r}")
                n_ok += 1
            info["profiles_embedded_readonly"] = n_ok
        except Exception as exc:
            problems.append(f"read-only embedding failed: {type(exc).__name__}: {exc}")
        finally:
            socket.socket = orig_socket
            socket.create_connection = orig_create
            subprocess.run = orig_run
            subprocess.Popen = orig_popen
        if calls["socket"] or calls["subprocess"] or calls["popen"]:
            problems.append(f"network/subprocess attempted during constructor/embedding: {calls}")
        info["blocked_calls"] = calls
        after = _tree_digest(data)
        if before != after:
            problems.append("read-only data_dir tree changed during construction/embedding")
        pkg_after = _tree_digest(DATA_ENGINE_DIR)
        if pkg_before != pkg_after:
            problems.append("packaged data/engine tree changed during embedding")
        info["readonly_tree_unchanged"] = before == after
        info["packaged_tree_unchanged"] = pkg_before == pkg_after
    finally:
        try:
            for p in sorted(tmp_root.rglob("*"), reverse=True):
                os.chmod(p, 0o755 if p.is_dir() else 0o644)
            os.chmod(tmp_root, 0o755)
        except Exception:
            pass
        shutil.rmtree(tmp_root, ignore_errors=True)
    return _check(
        "offline_readonly",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:5]) if problems else "all 20 profiles embed offline from read-only data_dir",
        problems=problems,
        info=info,
    )


# ---------------------------------------------------------------------------
# Emitted-rule audit + anti-cosmetic (bounded or full via sweep report)
# ---------------------------------------------------------------------------


def _emitted_and_signature_sample(v3_ok: bool, reasons: List[str]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    if not v3_ok:
        return None, reasons
    from tajweed_embeddings import TajweedEmbedder, available_riwayat, get_riwayah_info
    from tajweed_embeddings.riwayat.registry import resolve_riwayah

    data: Dict[str, Any] = {"profiles": {}}
    problems: List[str] = []
    for rid in available_riwayat():
        try:
            emb = TajweedEmbedder(rid)
            info = get_riwayah_info(rid)
            supported = set(info.get("supported_rules", []) or [])
            emitted: Set[str] = set()
            sig_parts: List[str] = []
            faces_parts: List[str] = []
            for sura, ayah in sv.CANARY_AYAT:
                try:
                    res = emb.text_to_embedding(sura, ayah)
                except Exception:
                    continue
                arr = np.asarray([np.asarray(v, dtype=np.int8) for v in res])
                if arr.ndim == 2 and arr.size:
                    rs = int(emb.idx_rule_start)
                    names = list(emb.rule_names)
                    bits = arr[:, rs : rs + len(names)] > 0
                    for j, name in enumerate(names):
                        if bits[:, j].any():
                            emitted.add(name)
                    sig_parts.append(
                        sv.sha256_primary(arr) + sv.sha256_primary(arr[:, rs : rs + len(names)])
                    )
                for var in (getattr(res, "stop_variants", {}) or {}, getattr(res, "start_variants", {}) or {}):
                    for v in var.values():
                        va = np.asarray([v], dtype=np.int8).reshape(1, -1)
                        rs = int(emb.idx_rule_start)
                        names = list(emb.rule_names)
                        bits = va[:, rs : rs + len(names)] > 0
                        for j, name in enumerate(names):
                            if bits[:, j].any():
                                emitted.add(name)
                faces = cap_normalize(getattr(res, "optional_faces", {}) or {})
                faces_parts.append(json.dumps(faces, sort_keys=True, ensure_ascii=False, default=str))
            sig = _sha256_bytes("\n".join(sig_parts).encode("utf-8"))
            face_sig = _sha256_bytes("\n".join(faces_parts).encode("utf-8"))
            # Ref signature sample (20x20 refs)
            ref_sig_parts: List[str] = []
            for sura, ayah in ANTI_COSMETIC_REFS:
                try:
                    res = emb.text_to_embedding(sura, ayah)
                except Exception:
                    continue
                arr = np.asarray([np.asarray(v, dtype=np.int8) for v in res])
                if arr.ndim == 2 and arr.size:
                    ref_sig_parts.append(sv.sha256_primary(arr))
                faces = cap_normalize(getattr(res, "optional_faces", {}) or {})
                ref_sig_parts.append(json.dumps(faces, sort_keys=True, ensure_ascii=False, default=str))
            ref_sig = _sha256_bytes("\n".join(ref_sig_parts).encode("utf-8"))
            data["profiles"][rid] = {
                "supported_rules": sorted(supported),
                "emitted_rules": sorted(emitted),
                "missing": sorted(supported - emitted),
                "extra": sorted(emitted - supported),
                "signature": sig,
                "ref_signature": ref_sig,
                "face_signature": face_sig,
            }
        except Exception as exc:
            problems.append(f"{rid}: sample audit failed: {exc!r}")
    return data, problems


def cap_normalize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): cap_normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [cap_normalize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def check_emitted_and_anticosmetic(
    v3_ok: bool,
    reasons: List[str],
    *,
    sweep_report_path: Optional[Path] = None,
    full_audit: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not v3_ok:
        msg = "; ".join(reasons[:3])
        return (
            _check("emitted_rule_audit", "UNAVAILABLE", msg),
            _check("anti_cosmetic_20x20", "UNAVAILABLE", msg),
        )
    full_report: Optional[Dict[str, Any]] = None
    mode = "bounded"
    if sweep_report_path is not None:
        if sweep_report_path.exists():
            try:
                full_report = json.loads(sweep_report_path.read_text(encoding="utf-8"))
                if full_report.get("schema") != "tajweed-v3-sweep-report/1":
                    return (
                        _check("emitted_rule_audit", "FAIL", "sweep report schema mismatch"),
                        _check("anti_cosmetic_20x20", "FAIL", "sweep report schema mismatch"),
                    )
                mode = "full(sweep-report)"
            except Exception as exc:
                return (
                    _check("emitted_rule_audit", "FAIL", f"cannot read sweep report: {exc!r}"),
                    _check("anti_cosmetic_20x20", "FAIL", f"cannot read sweep report: {exc!r}"),
                )
        else:
            return (
                _check("emitted_rule_audit", "FAIL", f"sweep report not found: {sweep_report_path}"),
                _check("anti_cosmetic_20x20", "FAIL", f"sweep report not found: {sweep_report_path}"),
            )
    elif full_audit:
        rc, full_report = sv.run_sweep("all", "all", workers=1, check_realize_every=0)
        mode = "full(internal)"
        if full_report.get("status") == "UNAVAILABLE":
            return (
                _check("emitted_rule_audit", "UNAVAILABLE", "v3 unavailable"),
                _check("anti_cosmetic_20x20", "UNAVAILABLE", "v3 unavailable"),
            )

    if full_report is not None and full_report.get("status") != "UNAVAILABLE":
        profiles = full_report.get("profiles", [])
        if not profiles:
            msg = "sweep report has no profile results"
            return (
                _check("emitted_rule_audit", "FAIL", msg, mode=mode),
                _check("anti_cosmetic_20x20", "FAIL", msg, mode=mode),
            )
        if not full_report.get("full_scope"):
            msg = (
                "sweep report is not full-scope (profiles=all, surahs=all); "
                "rerun scripts/sweep_v3.py --profiles all --surahs all"
            )
            return (
                _check("emitted_rule_audit", "FAIL", msg, mode=mode),
                _check("anti_cosmetic_20x20", "FAIL", msg, mode=mode),
            )
        failures = []
        missing_map = {}
        for p in profiles:
            audit = p.get("emitted_rule_audit") or {}
            if not audit.get("pass"):
                failures.append(p.get("profile"))
                missing_map[p.get("profile")] = audit
        emitted_status = "PASS" if not failures and len(profiles) == 20 else ("FAIL" if failures else "FAIL")
        emitted_detail = (
            f"20/20 exact (mode={mode})"
            if emitted_status == "PASS"
            else f"emitted-rule mismatches: {failures or 'profiles='+str(len(profiles))}"
        )
        emitted_check = _check(
            "emitted_rule_audit", emitted_status, emitted_detail,
            mode=mode, failures=missing_map, profiles_checked=len(profiles),
        )
        anti = full_report.get("anti_cosmetic", {})
        dup = anti.get("duplicate_vector_signatures") or []
        eq_hafs = anti.get("non_hafs_equal_hafs") or []
        anti_ok = not dup and not eq_hafs and len(profiles) == 20
        anti_check = _check(
            "anti_cosmetic_20x20",
            "PASS" if anti_ok else "FAIL",
            (
                "20/20 corpus vector signatures distinct; no non-Hafs == Hafs"
                if anti_ok
                else f"duplicate signatures={dup}; equal-to-hafs={eq_hafs}"
            ),
            mode=mode,
            duplicate_signatures=dup,
            non_hafs_equal_hafs=eq_hafs,
            face_signatures=anti.get("face_signatures", {}),
        )
        return emitted_check, anti_check

    # Bounded canary audit.
    data, problems = _emitted_and_signature_sample(v3_ok, reasons)
    if data is None:
        msg = "; ".join(problems[:3])
        return (
            _check("emitted_rule_audit", "UNAVAILABLE", msg),
            _check("anti_cosmetic_20x20", "UNAVAILABLE", msg),
        )
    profiles = data["profiles"]
    missing = {rid: info["missing"] for rid, info in profiles.items() if info["missing"]}
    extra = {rid: info["extra"] for rid, info in profiles.items() if info["extra"]}
    exact = not missing and not extra and len(profiles) == 20
    if exact:
        emitted_check = _check(
            "emitted_rule_audit", "PASS",
            f"20/20 exact on canary sample (mode={mode}; run --sweep-report/--full-audit for corpus exact)",
            mode=mode, profiles_checked=len(profiles),
        )
    elif not extra and missing:
        # Bounded sample may not exercise rare rules; report as PARTIAL unless
        # an extra (unsupported) rule is emitted.
        emitted_check = _check(
            "emitted_rule_audit", "PARTIAL",
            f"bounded sample missing rules for {len(missing)} profiles (may be rare); "
            "run --full-audit or --sweep-report for exact 20/20",
            mode=mode, missing=missing, extra=extra, problems=problems,
        )
    else:
        emitted_check = _check(
            "emitted_rule_audit", "FAIL",
            f"bounded emitted-rule audit failed: missing={missing} extra={extra}",
            mode=mode, missing=missing, extra=extra, problems=problems,
        )

    sigs: Dict[str, List[str]] = {}
    ref_sigs: Dict[str, List[str]] = {}
    for rid, info in profiles.items():
        sigs.setdefault(info["signature"], []).append(rid)
        ref_sigs.setdefault(info["ref_signature"], []).append(rid)
    dup = [v for v in sigs.values() if len(v) > 1]
    dup_ref = [v for v in ref_sigs.values() if len(v) > 1]
    face_sigs = {rid: info["face_signature"] for rid, info in profiles.items()}
    unresolved_dups = [
        grp for grp in dup
        if len({face_sigs.get(rid) for rid in grp}) < len(grp)
    ]
    hafs_sig = profiles.get("hafs", {}).get("ref_signature")
    eq_hafs = [
        rid for rid, info in profiles.items()
        if rid != "hafs" and hafs_sig is not None and info["ref_signature"] == hafs_sig
    ]
    anti_ok = not dup_ref and not eq_hafs and not unresolved_dups and len(profiles) == 20
    anti_check = _check(
        "anti_cosmetic_20x20",
        "PASS" if anti_ok else "FAIL",
        (
            "20/20 sample signatures distinct (faces distinguish vector ties); no non-Hafs == Hafs (mode=bounded)"
            if anti_ok
            else f"duplicate sample signatures={dup_ref}; unresolved={unresolved_dups}; equal-to-hafs={eq_hafs}"
        ),
        mode=mode,
        duplicate_signatures=dup_ref,
        duplicate_vector_only_signatures=dup,
        unresolved_duplicate_signatures=unresolved_dups,
        non_hafs_equal_hafs=eq_hafs,
        face_signatures=face_sigs,
        problems=problems,
    )
    return emitted_check, anti_check


# ---------------------------------------------------------------------------
# Trace golden validation
# ---------------------------------------------------------------------------


def check_trace_goldens(v3_ok: bool, reasons: List[str], trace_dir: Path) -> Dict[str, Any]:
    if not v3_ok:
        return _check("trace_goldens", "UNAVAILABLE", "; ".join(reasons[:3]))
    manifest_path = trace_dir / "manifest.json"
    if not manifest_path.exists():
        return _check(
            "trace_goldens", "UNAVAILABLE",
            f"trace goldens not captured yet ({manifest_path}); run diff_v2_v3.py --capture-v3-golden test/golden/engine",
        )
    problems: List[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _check("trace_goldens", "FAIL", f"trace manifest unparseable: {exc!r}")
    if manifest.get("schema") != "tajweed-v3-trace-golden/1":
        problems.append(f"trace manifest schema={manifest.get('schema')!r}")
    files = manifest.get("files") or {}
    if not files:
        problems.append("trace manifest lists no files")
    validator = None
    try:
        from tajweed_embeddings.dsl.schema import validate_document

        validator = validate_document
    except Exception:
        validator = None
    checked = 0
    for name, expected_hash in files.items():
        p = trace_dir / name
        if not p.exists():
            problems.append(f"missing trace golden {name}")
            continue
        if _sha256_file(p) != expected_hash:
            problems.append(f"trace golden hash mismatch {name}")
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            problems.append(f"trace golden unparseable {name}: {exc!r}")
            continue
        doc = payload.get("trace") if isinstance(payload, dict) else None
        if not isinstance(doc, dict):
            problems.append(f"{name}: missing trace document")
            continue
        checked += 1
        if doc.get("schema") != "tajweed-trace/1":
            problems.append(f"{name}: trace schema={doc.get('schema')!r}")
        for key in ("engine_info", "sura", "ayah", "level", "tokens", "events", "result", "summary"):
            if key not in doc:
                problems.append(f"{name}: trace missing key {key!r}")
        if validator is not None:
            try:
                issues = validator(doc, "trace")
                if issues:
                    problems.append(f"{name}: schema issues {issues[:2]}")
            except Exception:
                pass
    # Live stability check: regenerate Hafs traces for the listed ayat/levels.
    try:
        from tajweed_embeddings import TajweedEmbedder

        emb = TajweedEmbedder("hafs", trace=True)
        for key in manifest.get("ayat", []):
            sura_s, ayah_s = str(key).split("_", 1)
            for level in manifest.get("levels", []):
                p = trace_dir / f"{key}.{level}.json"
                if not p.exists():
                    continue
                payload = json.loads(p.read_text(encoding="utf-8"))
                res = emb.text_to_embedding(int(sura_s), int(ayah_s), trace=level)
                live = getattr(res, "trace", None) or getattr(emb, "last_trace", None)
                if hasattr(live, "to_dict"):
                    live = live.to_dict()
                elif dataclasses_is_dataclass(live):
                    import dataclasses

                    live = dataclasses.asdict(live)
                if live is None:
                    problems.append(f"{key}.{level}: no live trace")
                elif cap_normalize(live) != payload.get("trace"):
                    problems.append(f"{key}.{level}: live trace differs from golden")
    except Exception as exc:
        problems.append(f"live trace stability check failed: {exc!r}")
    return _check(
        "trace_goldens",
        "PASS" if not problems else "FAIL",
        "; ".join(problems[:5]) if problems else f"{checked} trace goldens valid + stable",
        problems=problems,
        checked=checked,
    )


def dataclasses_is_dataclass(obj: Any) -> bool:
    import dataclasses

    return dataclasses.is_dataclass(obj)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_verify(
    *,
    skip_build_checks: bool = False,
    skip_fixtures: bool = False,
    skip_offline: bool = False,
    sweep_report: Optional[Path] = None,
    full_audit: bool = False,
    allow_unavailable: bool = False,
    trace_dir: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    reasons = sv.v3_unavailable_reasons()
    v3_ok = not reasons
    checks: List[Dict[str, Any]] = []
    checks.append(
        _check(
            "v3_surface",
            "PASS" if v3_ok else "UNAVAILABLE",
            "v3 layout/data/kernel/dsl present" if v3_ok else "; ".join(reasons),
            unavailable=reasons,
        )
    )
    checks.append(check_package_hygiene(v3_ok, reasons))
    checks.append(check_runtime_imports_no_yaml(v3_ok, reasons))
    checks.append(check_rule_branch_audit(v3_ok, reasons))
    checks.append(check_legacy_retirement(v3_ok, reasons))
    checks.append(check_engine_info(v3_ok, reasons))
    checks.append(
        check_deterministic_builds(
            v3_ok, reasons, skip=skip_build_checks, skip_fixtures=skip_fixtures
        )
    )
    checks.append(check_manifest_and_lock(v3_ok, reasons))
    checks.append(check_size_budget(v3_ok, reasons))
    checks.append(check_rules_docs(v3_ok, reasons))
    checks.append(check_provenance_audit(v3_ok, reasons))
    checks.append(check_offline_readonly(v3_ok, reasons, skip=skip_offline))
    emitted, anti = check_emitted_and_anticosmetic(
        v3_ok, reasons, sweep_report_path=sweep_report, full_audit=full_audit
    )
    checks.append(emitted)
    checks.append(anti)
    checks.append(
        check_trace_goldens(
            v3_ok, reasons, trace_dir or (ROOT / "test" / "golden" / "engine" / "trace")
        )
    )

    counts: Dict[str, int] = {}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    failed = [c for c in checks if c["status"] == "FAIL"]
    unavailable_checks = [c for c in checks if c["status"] == "UNAVAILABLE"]
    all_unavailable = (not v3_ok) or (
        len(unavailable_checks) == len(checks) - 1 and checks[0]["status"] == "UNAVAILABLE"
    )
    if failed:
        status = "FAIL"
        rc = 1
    elif not v3_ok:
        status = "UNAVAILABLE"
        rc = 0 if allow_unavailable else 3
    elif any(c["status"] == "PARTIAL" for c in checks):
        status = "PASS_PARTIAL"
        rc = 0
    else:
        status = "PASS"
        rc = 0
    report = {
        "schema": "tajweed-v3-verify-report/1",
        "status": status,
        "exit_code": rc,
        "v3_available": v3_ok,
        "unavailable_reasons": reasons,
        "summary": {
            "checks": len(checks),
            "counts": counts,
            "failed": [c["name"] for c in failed],
            "unavailable": [c["name"] for c in unavailable_checks],
        },
        "checks": checks,
    }
    return rc, report


def _print_report(report: Dict[str, Any]) -> None:
    status = report["status"]
    print(
        f"verify_v3: status={status} checks={report['summary']['checks']} "
        f"counts={report['summary']['counts']}"
    )
    if not report.get("v3_available"):
        print("  v3 surface unavailable:")
        for r in report.get("unavailable_reasons", []):
            print(f"    - {r}")
    for c in report["checks"]:
        mark = {
            "PASS": "PASS", "FAIL": "FAIL", "UNAVAILABLE": "SKIP",
            "SKIPPED": "SKIP", "PARTIAL": "PART",
        }.get(c["status"], c["status"])
        line = f"  [{mark}] {c['name']}"
        if c.get("detail"):
            line += f": {c['detail']}"
        print(line)
        if c["status"] == "FAIL":
            for p in (c.get("problems") or [])[:8]:
                print(f"        - {p}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", metavar="PATH", help="write full JSON report")
    parser.add_argument(
        "--skip-build-checks", action="store_true",
        help="skip deterministic build --check subprocesses",
    )
    parser.add_argument(
        "--skip-fixtures", action="store_true",
        help="skip the fixtures --check command",
    )
    parser.add_argument(
        "--skip-offline", action="store_true",
        help="skip the read-only/offline copy test",
    )
    parser.add_argument(
        "--sweep-report", metavar="PATH",
        help="consume a sweep_v3.py JSON report for full emitted-rule/anti-cosmetic audit",
    )
    parser.add_argument(
        "--full-audit", action="store_true",
        help="run the full 20x114 sweep internally for emitted-rule/anti-cosmetic audit",
    )
    parser.add_argument(
        "--trace-dir", metavar="DIR", default=None,
        help="trace golden directory (default test/golden/engine/trace)",
    )
    parser.add_argument(
        "--allow-unavailable", action="store_true",
        help="exit 0 instead of 3 when v3 surface is not implemented yet",
    )
    args = parser.parse_args(argv)
    _, report = run_verify(
        skip_build_checks=args.skip_build_checks,
        skip_fixtures=args.skip_fixtures,
        skip_offline=args.skip_offline,
        sweep_report=Path(args.sweep_report).resolve() if args.sweep_report else None,
        full_audit=args.full_audit,
        allow_unavailable=args.allow_unavailable,
        trace_dir=Path(args.trace_dir).resolve() if args.trace_dir else None,
    )
    _print_report(report)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {out}")
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
