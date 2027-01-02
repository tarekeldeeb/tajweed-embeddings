"""Public API compatibility / additive v3 surface tests (architecture §1.3, §8.1)."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import helpers as H


ENGINE_INFO_KEYS = (
    "engine_version",
    "rule_set_version",
    "schema_version",
    "profile_version",
    "layout_version",
    "profile_id",
    "hints_version",
    "normalization_version",
    "rulepack_sha256",
    "data_sha256",
)


def _te():
    if not H.has_v3_api():
        pytest.skip("blocked: v3 package exports not landed yet")
    return H.require_module("tajweed_embeddings")


def test_public_exports_and_version():
    te = _te()
    for name in (
        "TajweedEmbedder",
        "TajweedEmbedding",
        "SUPPORTED_RIWAYAT",
        "QIRAAT_REGISTRY",
        "RIWAYAT_REGISTRY",
        "available_riwayat",
        "get_riwayah_info",
        "resolve_riwayah",
        "UnknownRiwayahError",
        "AmbiguousRiwayahError",
        "LAYOUT_VERSION_LEGACY",
        "LAYOUT_VERSION_EXTENDED",
        "LAYOUT_VERSION_V3",
        "LAYOUT_LEGACY",
        "LAYOUT_EXTENDED",
        "LAYOUT_V3",
        "LayoutSpec",
        "layout_for",
        "legacy_layout",
        "extended_layout",
        "engine_info",
        "rule_catalog",
        "rulepack_sha256",
        "validate_rulepack",
    ):
        assert hasattr(te, name), f"package export {name!r} missing"
    assert te.__version__ == "3.0.0"


def test_available_riwayat_order_and_resolution():
    te = _te()
    H.require_full_compiled_data()
    assert list(te.available_riwayat()) == list(H.PROFILES_20)
    assert list(te.SUPPORTED_RIWAYAT) == list(H.PROFILES_20)
    assert te.resolve_riwayah("ورش") == "warsh"
    assert te.resolve_riwayah(" WA-RSH ") == "warsh"
    assert te.resolve_riwayah("khalaf_hamza") == "khalaf_an_hamza"
    assert te.resolve_riwayah("ruwais") == "ruways"
    with pytest.raises(te.UnknownRiwayahError):
        te.resolve_riwayah("zz_no_such_riwayah")
    info = te.get_riwayah_info("hafs")
    assert info.get("rule_set_version") == H.RULE_SET_VERSION
    assert info.get("layout_version") == H.LAYOUT_VERSION_V3
    assert info.get("engine_version") == "3.0.0"
    # legacy contract fields preserved
    for key in ("madd_policy", "supported_rules", "rule_confidence", "citations", "optional_faces"):
        assert key in info, f"get_riwayah_info missing {key}"
    assert set(info["supported_rules"]) == set(H.HAFS_SUPPORTED_RULES)


def test_embedder_v3_layout_for_all_20():
    H.require_compiled_data()
    for rid in H.PROFILES_20:
        emb = H.require_v3_embedder(rid)
        assert emb.embedding_dim == 97, rid
        assert emb.n_rules == 34, rid
        assert emb.layout_version == H.LAYOUT_VERSION_V3, rid
        assert list(emb.rule_names) == list(H.EXTENDED_RULE_NAMES), rid


def test_engine_info_and_metadata_helpers():
    H.require_full_compiled_data()
    emb = H.require_v3_embedder("hafs")
    info = emb.engine_info
    assert isinstance(info, dict)
    for key in ENGINE_INFO_KEYS:
        assert key in info, f"engine_info missing {key}"
    assert info["engine_version"] == "3.0.0"
    assert info["rule_set_version"] == H.RULE_SET_VERSION
    assert info["schema_version"] == H.SCHEMA_VERSION
    assert info["layout_version"] == H.LAYOUT_VERSION_V3
    assert info["profile_id"] == "hafs"
    assert info["hints_version"] == H.HINTS_VERSION
    assert info["normalization_version"] == H.NORMALIZATION_VERSION
    assert len(info["rulepack_sha256"]) == 64
    assert len(info["data_sha256"]) == 64
    te = _te()
    mod_info = te.engine_info("hafs")
    assert mod_info == info or all(mod_info.get(k) == info.get(k) for k in ENGINE_INFO_KEYS)
    sha = te.rulepack_sha256()
    assert sha == info["rulepack_sha256"]
    cat = te.rule_catalog()
    assert isinstance(cat, list) and len(cat) >= 34
    names = set()
    for entry in cat:
        name = H.fget(entry, "name") or H.fget(entry, "rule")
        if name:
            names.add(name)
    assert set(H.EXTENDED_RULE_NAMES) <= names, (
        f"rule_catalog missing: {set(H.EXTENDED_RULE_NAMES) - names}"
    )
    issues = te.validate_rulepack()
    assert not H.error_issues(issues), H.error_issues(issues)[:5]


def test_embedder_signature_and_additive_embedding_attrs():
    H.require_compiled_data()
    emb = H.require_v3_embedder("hafs")
    sig = inspect.signature(emb.text_to_embedding)
    params = list(sig.parameters)
    for p in ("sura", "ayah", "subtext", "count", "trace"):
        assert p in params, f"text_to_embedding missing parameter {p}"
    assert sig.parameters["trace"].default is None
    for attr in ("engine_info", "rule_set_version", "rule_catalog", "last_trace"):
        assert hasattr(emb, attr), f"embedder missing additive attr {attr}"
    assert emb.rule_set_version == H.RULE_SET_VERSION
    out = emb.text_to_embedding(112, 1)
    assert hasattr(out, "rule_set_version") and out.rule_set_version == H.RULE_SET_VERSION
    assert isinstance(getattr(out, "engine_info", None), dict)
    for k in ("engine_version", "layout_version", "profile_id"):
        assert k in out.engine_info, k
    assert getattr(out, "trace", None) is None
    # nested list behavior preserved
    assert isinstance(out, list)
    assert len(out.vectors) == len(out)
    assert getattr(emb, "last_trace", None) is None


def test_madd_count_compare_score_and_mapping_helpers_preserved():
    H.require_full_compiled_data()
    emb = H.require_v3_embedder("hafs")
    assert emb.madd_count("madd_munfasil") == 4
    assert emb.madd_count("madd_munfasil", 5) == 5
    with pytest.raises(ValueError):
        emb.madd_count("ghunnah")
    with pytest.raises(ValueError):
        emb.madd_count("madd_munfasil", 99)
    v = np.zeros(97)
    v[0] = 1.0
    assert emb.compare([v], [v]) == pytest.approx(1.0)
    assert emb.score([v], [v]) == pytest.approx(100.0)
    # Hafs identity + overlay/full mapping helpers
    assert list(emb.hafs_ayahs_for(2, 2)) == [2]
    assert list(emb.riwayah_ayahs_for_hafs(2, 2)) == [2]
    for rid in H.PROFILES_20:
        e = H.require_v3_embedder(rid)
        hafs_list = e.hafs_ayahs_for(2, 2)
        assert hafs_list, rid
        back = e.riwayah_ayahs_for_hafs(2, hafs_list[0])
        assert back, rid


def test_no_riwayah_branching_or_rules_gen_imports_in_v3_runtime():
    H.require_compiled_data()
    roots = [
        H.SRC_DIR / "tajweed_embeddings" / "dsl",
        H.SRC_DIR / "tajweed_embeddings" / "kernel",
        H.SRC_DIR / "tajweed_embeddings" / "embedder",
    ]
    target_files = []
    for root in roots:
        if root.name == "embedder":
            target_files.append(root / "tajweed_embedder.py")
        else:
            target_files.extend(sorted(root.glob("*.py")))
    offenders = []
    for path in target_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "rules_gen" in alias.name:
                        offenders.append((path.name, "import rules_gen"))
            elif isinstance(node, ast.ImportFrom):
                if node.module and "rules_gen" in node.module:
                    offenders.append((path.name, "from rules_gen"))
            elif isinstance(node, ast.FunctionDef):
                if node.name in ("_is_legacy_hafs", "RiwayahRuleEngine"):
                    offenders.append((path.name, f"def {node.name}"))
                if node.name == "layout_for_v2":
                    continue  # frozen v2 decode mapping is required by contract
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Compare):
                        sides = [sub.left] + list(sub.comparators)
                        names = []
                        for side in sides:
                            if isinstance(side, ast.Name):
                                names.append(side.id)
                            elif isinstance(side, ast.Attribute):
                                names.append(side.attr)
                        if "riwayah" in names and any(
                            isinstance(c, ast.Constant) and isinstance(c.value, str)
                            for c in sides
                        ):
                            offenders.append(
                                (path.name, f"riwayah comparison in {node.name} line {sub.lineno}")
                            )
    assert not offenders, f"rule-specific/legacy branches in v3 runtime: {offenders}"
    assert "rules_gen" not in (H.SRC_DIR / "tajweed_embeddings" / "embedder" / "tajweed_embedder.py").read_text(
        encoding="utf-8"
    )


def test_riwayat_public_module_exports():
    H.require_compiled_data()
    riw = H.require_module("tajweed_embeddings.riwayat")
    for name in (
        "available_riwayat",
        "resolve_riwayah",
        "get_riwayah_info",
        "LAYOUT_VERSION_V3",
        "LAYOUT_V3",
    ):
        assert hasattr(riw, name), f"tajweed_embeddings.riwayat missing {name}"
