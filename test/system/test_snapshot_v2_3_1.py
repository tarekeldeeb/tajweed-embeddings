"""Integrity checks for the captured v2.3.1 extended baseline snapshot.

The snapshot lives in ``test/golden/v2_3_1_extended/`` and is the immutable
baseline for v3-vs-v2.3.1 parity diffs (docs/architecture.md §6.5/§8.2).
These tests run even while v3 is still being implemented.
"""
from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np
import pytest

import _helpers as H


pytestmark = pytest.mark.skipif(
    not H.SNAPSHOT_DIR.exists(),
    reason="v2.3.1 extended snapshot not captured (test/golden/v2_3_1_extended)",
)


def _load_manifest():
    return json.loads((H.SNAPSHOT_DIR / "manifest.json").read_text(encoding="utf-8"))


def test_snapshot_manifest_schema_and_profiles():
    man = _load_manifest()
    assert man["schema"] == H.cap.SNAPSHOT_SCHEMA
    assert man["version"] == "2.3.1"
    assert man["profiles"] == list(H.EXTENDED_RIWAYAT)
    assert len(man["profiles"]) == 19
    assert "hafs" not in man["profiles"]
    assert man["hafs_auxiliary"] == "hafs"
    assert man["hash_spec"] == H.sv.HASH_SPEC
    assert man["layout_extended"]["embedding_dim"] == 97
    assert man["layout_extended"]["n_rules"] == 34
    assert man["layout_extended"]["rule_names"] == list(H.VECTOR_RULE_NAMES)
    assert man["layout_hafs"]["embedding_dim"] == 86
    assert man["layout_hafs"]["n_rules"] == 23
    # Totals: 19 extended ayat + Hafs auxiliary = 124,608 total corpus ayat.
    assert man["totals"]["profiles"] == 19
    assert man["totals"]["ayahs"] == 118372
    assert man["totals"]["ayahs"] + man["hafs_golden_check"]["ayahs"] == 124608
    assert man["totals"]["vectors"] > 6_000_000
    assert man["source_hashes"], "source data hashes must be recorded"


def test_snapshot_file_hashes_match():
    man = _load_manifest()
    files = man["files"]
    assert len(files) == 19 * 2 + 2  # json.gz + npz per profile + hafs pair
    for rel, expected in files.items():
        p = H.SNAPSHOT_DIR / rel
        assert p.exists(), f"missing snapshot file {rel}"
        assert H.cap._sha256_file(p) == expected, f"hash mismatch {rel}"


def test_snapshot_profile_structure_and_canaries():
    man = _load_manifest()
    canaries = set(man["canaries"])
    assert "2_2" in canaries and "11_41" in canaries and "10_51" in canaries
    for rid in H.EXTENDED_RIWAYAT:
        doc = json.loads(gzip.decompress((H.SNAPSHOT_DIR / "profiles" / f"{rid}.json.gz").read_bytes()))
        assert doc["profile"] == rid
        assert doc["layout"]["rule_names"] == list(H.VECTOR_RULE_NAMES)
        assert len(doc["suras"]) == 114
        assert sum(s["ayahs"] for s in doc["suras"].values()) == doc["ayahs"]
        assert sum(s["vectors"] for s in doc["suras"].values()) == doc["vectors"]
        # Every sura carries hashes, slice hashes, and rule counts.
        s1 = doc["suras"]["1"]
        for key in (
            "primary_sha256", "stop_sha256", "start_sha256", "slice_sha256",
            "rule_counts_primary", "rule_counts_stop", "rule_counts_start",
        ):
            assert key in s1, (rid, key)
        assert set(s1["slice_sha256"]) == {"letters", "haraka", "pause", "sifat", "rules"}
        # Canary vectors present for existing canaries and shapes match meta.
        arrays = np.load(H.SNAPSHOT_DIR / "profiles" / f"{rid}.npz")
        meta22 = doc["canaries"]["2_2"]
        assert meta22["exists"]
        assert arrays["primary_2_2"].shape == (meta22["n_vectors"], 97)
        assert arrays["primary_2_2"].dtype == np.int8
        assert arrays["stop_vec_2_2"].shape[0] == len(meta22["stop_indices"])
        assert arrays["start_vec_2_2"].shape[0] == len(meta22["start_indices"])
        # signature equals hash of per-sura primary hashes (same helper as diff)
        sig = H.sv.corpus_signature({k: v["primary_sha256"] for k, v in doc["suras"].items()})
        assert sig == doc["signature"]


def test_snapshot_distinct_signatures_and_hafs_aux():
    man = _load_manifest()
    sigs = {}
    for rid in H.EXTENDED_RIWAYAT:
        doc = json.loads(gzip.decompress((H.SNAPSHOT_DIR / "profiles" / f"{rid}.json.gz").read_bytes()))
        sigs[rid] = doc["signature"]
    # 19 extended profiles must have distinct vector signatures in v2.3.1
    # (Ishaq/Idris may share base vectors in v2; v3 AC-6 requires distinct).
    assert len(set(sigs.values())) >= 18
    chk = man["hafs_golden_check"]
    assert chk["checked"] is True
    assert chk["layout_match"] is True
    assert chk["fixtures_match"] is True
    assert chk["sura_hashes_match"] is True
    assert chk["mismatches"] == []
    # Hafs auxiliary rich baseline matches the immutable golden suras.
    haux = json.loads(gzip.decompress((H.SNAPSHOT_DIR / "hafs" / "hafs.json.gz").read_bytes()))
    assert haux["layout"]["embedding_dim"] == 86
    assert len(haux["suras"]) == 114
    golden_json = H.GOLDEN_DIR / "hafs_golden.json"
    if golden_json.exists():
        golden = json.loads(golden_json.read_text(encoding="utf-8"))
        for sura, expected in golden["sura_primary_sha256"].items():
            assert haux["suras"][sura]["primary_sha256"] == expected
