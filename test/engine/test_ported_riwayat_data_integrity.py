# v3 port of legacy `test/test_riwayat_data_integrity.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""v3 data integrity, offline loading, profiles and provenance tests.

v2 pack/overlay stores are retired; the v3 equivalents are the compiled
data/engine artifacts loaded through ``kernel.store.V3Store``.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import helpers as H

ROOT = Path(__file__).resolve().parents[2]
DATA = H.DATA_DIR
RIWAYAT = DATA / "riwayat"


def test_manifest_and_hashes():
    H.require_compiled_data()
    manifest = json.loads((H.DATA_ENGINE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest.get("schema") == H.MANIFEST_SCHEMA
    assert manifest.get("layout_version") == H.LAYOUT_VERSION_V3
    assert manifest.get("rule_set_version") == H.RULE_SET_VERSION
    assert manifest.get("counts", {}).get("profiles") == 20
    assert manifest.get("counts", {}).get("stages") == 11
    assert manifest.get("rulepack_sha256") and manifest.get("data_sha256")
    assert manifest.get("provenance_digest")
    files = manifest.get("files") or {}
    assert files, "MANIFEST.files hash table missing"
    checked = 0
    for rel, info in files.items():
        p = H.DATA_ENGINE_DIR / rel
        assert p.exists(), f"manifest lists missing file {rel}"
        if isinstance(info, dict) and info.get("sha256"):
            assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], rel
            checked += 1
    assert checked > 0
    # v3 provenance/legal files live in data/engine (architecture §2.3)
    assert (H.DATA_ENGINE_DIR / "NOTICE.md").exists()
    assert (H.DATA_ENGINE_DIR / "sources.json").exists()


def test_hafs_plain_and_gz_loading(tmp_path):
    H.require_compiled_data()
    store = H.get_store()
    text = store.effective_text("hafs", 1, 1)
    assert text and "بِسْمِ" in text
    # data_dir override: copy data/engine into tmp/engine and load from there
    dst = tmp_path / "engine"
    shutil.copytree(H.DATA_ENGINE_DIR, dst)
    mod = H.require_module("tajweed_embeddings.kernel.store")
    store2 = mod.V3Store(tmp_path)
    assert store2.effective_text("hafs", 1, 1) == text
    # corrupt data raises a clear error (no silent fallback)
    bad = tmp_path / "bad"
    shutil.copytree(H.DATA_ENGINE_DIR, bad / "engine")
    (bad / "engine" / "rulepack.json.gz").write_bytes(b"not gzip")
    store3 = mod.V3Store(bad)
    with pytest.raises(Exception):
        store3.rulepack()


def test_full_pack_counts_and_mapping():
    H.require_compiled_data()
    store = H.get_store()
    registry = H.require_module("tajweed_embeddings.riwayat.registry").RIWAYAT_REGISTRY
    full_counts = {
        "warsh": 6214, "qalun": 6214, "bazzi": 6220, "qunbul": 6220,
        "duri_abu_amr": 6218, "susi": 6218, "shubah": 6236, "hafs": 6236,
    }
    for rid in H.FULL_PACK_PROFILES:
        suras = store.surahs(rid)
        assert len(suras) == 114, rid
        total = sum(store.ayah_count(rid, s) for s in suras)
        assert total == registry[rid]["ayah_count"], (rid, total)
        assert total == full_counts[rid], (rid, total)
    for rid in H.OVERLAY_PROFILES:
        suras = store.surahs(rid)
        assert len(suras) == 114, rid
        total = sum(store.ayah_count(rid, s) for s in suras)
        assert total == 6236, (rid, total)
        # mapping helpers are identity for Hafs-numbered overlays
        for s, a in ((1, 1), (2, 2), (114, 1)):
            mapped = store.hafs_ayahs_for(rid, s, a)
            assert mapped, (rid, s, a)
            for h in mapped:
                assert a in store.riwayah_ayahs_for_hafs(rid, s, h)


def test_overlay_validity_and_differences():
    H.require_compiled_data()
    store = H.get_store()
    for rid in H.OVERLAY_PROFILES:
        p = H.DATA_ENGINE_DIR / "overlays" / f"{rid}.json.gz"
        doc = H.load_gz_json(p)
        assert doc.get("schema") == H.OVERLAY_COMPILED_SCHEMA
        assert doc.get("id") == rid and doc.get("base") == "hafs"
        assert isinstance(doc.get("word_ops"), list)
        assert isinstance(doc.get("rule_ops"), list)
        assert isinstance(doc.get("optional_faces"), list)
        assert doc.get("limitations") is not None
        assert doc.get("deferred_rules") is not None
        # effective text must reflect overlay word_ops/delete_tokens vs Hafs
        diffs = 0
        for s, a in ((1, 4), (2, 125), (33, 53), (90, 7)):
            base = store.effective_text("hafs", s, a)
            eff = store.effective_text(rid, s, a)
            if eff != base:
                diffs += 1
        assert diffs >= 1, f"{rid}: overlay effective text identical to Hafs on all witnesses"


def test_profiles_schema_and_provenance():
    H.require_compiled_data()
    pdata = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")
    profiles = pdata.get("profiles", pdata)
    assert set(profiles) == set(H.PROFILES_20)
    allowed = {"high", "medium", "low"}
    for rid, prof in profiles.items():
        ctx = rid
        assert prof.get("layout_version") == H.LAYOUT_VERSION_V3, ctx
        assert prof.get("rule_set_version") == H.RULE_SET_VERSION, ctx
        sup = prof.get("supported_rules") or []
        assert sup, ctx
        conf = prof.get("rule_confidence") or {}
        cites = prof.get("rule_citations") or {}
        for r in sup:
            assert conf.get(r) in allowed, (rid, r, conf.get(r))
            assert cites.get(r), (rid, r)
        meta = prof.get("metadata") or {}
        assert meta.get("support_level") in ("full", "overlay"), ctx
        assert meta.get("limitations") is not None and meta.get("conflicts") is not None, ctx
        assert meta.get("citations"), ctx
        assert prof.get("deferred_rules") is not None, ctx
        if rid == "hafs":
            assert set(sup) == set(H.HAFS_SUPPORTED_RULES)


def test_size_budget_and_no_raw_dumps():
    H.require_compiled_data()
    data_v3_bytes = sum(
        p.stat().st_size for p in H.DATA_ENGINE_DIR.rglob("*") if p.is_file()
    )
    assert data_v3_bytes <= 12 * 1024 * 1024, f"data/engine size {data_v3_bytes} > 12 MB"
    sifat = DATA / "sifat.json"
    total = data_v3_bytes + (sifat.stat().st_size if sifat.exists() else 0)
    assert total <= 25 * 1024 * 1024
    # no giant raw dumps / span tables in compiled data
    for p in H.DATA_ENGINE_DIR.rglob("*"):
        if p.is_file():
            assert p.suffix in (".gz", ".json", ".md"), p
            assert p.stat().st_size < 9 * 1024 * 1024, p
    assert not list((H.DATA_ENGINE_DIR).glob("**/rule_trees/*"))
    # pyproject package-data only ships sifat.json + data/engine/** (architecture §2.3)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "data/engine" in pyproject
    assert "rules_gen/rule_trees" not in pyproject


def test_offline_read_only_constructor_and_data_dir(tmp_path):
    H.require_compiled_data()
    te = H.require_module("tajweed_embeddings")
    dst = tmp_path / "data"
    shutil.copytree(H.DATA_ENGINE_DIR, dst / "engine")
    # make the override read-only
    for p in sorted(dst.rglob("*"), reverse=True):
        try:
            os.chmod(p, 0o555 if p.is_dir() else 0o444)
        except Exception:
            pass
    try:
        snapshot = {
            str(p.relative_to(dst)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in dst.rglob("*") if p.is_file()
        }
        ref = te.TajweedEmbedder("hafs").text_to_embedding(1, 1)
        for rid in H.PROFILES_20:
            e = te.TajweedEmbedder(rid, data_dir=dst)
            assert getattr(e, "_v3_active", True) is not False
            out = e.text_to_embedding(1, 1)
            assert len(out) > 0
            assert all(np.all(np.isfinite(v)) and v.shape == (97,) for v in out)
        after = {
            str(p.relative_to(dst)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in dst.rglob("*") if p.is_file()
        }
        assert after == snapshot, "read-only data_dir was modified"
        h = te.TajweedEmbedder("hafs", data_dir=dst).text_to_embedding(1, 1)
        for a, b in zip(ref, h):
            np.testing.assert_allclose(a, b)
    finally:
        for p in sorted(dst.rglob("*")):
            try:
                os.chmod(p, 0o755 if p.is_dir() else 0o644)
            except Exception:
                pass
