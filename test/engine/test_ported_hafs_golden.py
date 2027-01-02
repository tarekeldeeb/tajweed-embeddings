# v3 port of legacy `test/test_hafs_golden.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""v3 port of the legacy Hafs golden tests.

The v2.2.1 golden is a frozen, immutable reference (86-dim / 23-rule Hafs
layout). In v3, Hafs moves to `riwayat-v3-97` (97-dim / 34-rule) with
intentional H-01..H-16 and source-scope (D-1) semantic changes, so bit-exact
v2 golden equality is obsolete; v3 differences are governed by the Hafs
v3-vs-v2.2.1 diff allowlist (see test_hafs_v3_vs_v2_allowlist.py). These ported
tests keep the frozen-reference integrity checks and replace exact vector
comparison with v3 invariants.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import helpers as H

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"


def _sha256_vectors(vectors) -> str:
    arr = np.asarray(vectors, dtype=np.float32)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _load_golden():
    meta = json.loads((GOLDEN_DIR / "hafs_golden.json").read_text(encoding="utf-8"))
    npz = np.load(GOLDEN_DIR / "hafs_golden.npz")
    return meta, npz


def test_golden_metadata_and_layout():
    """Frozen v2.2.1 golden metadata describes the legacy 86/23 layout, while
    v3 Hafs uses the unified 97/34 riwayat-v3-97 layout (read-only v2 layout
    remains decodable)."""
    meta, _ = _load_golden()
    assert meta["embedding_dim"] == 86 and meta["n_rules"] == 23
    assert meta["n_letters"] == 41 and meta["n_harakat"] == 13
    assert meta["n_pause"] == 3 and meta["n_sifat"] == 6
    assert (meta["idx_haraka_start"], meta["idx_pause_start"],
            meta["idx_sifat_start"], meta["idx_rule_start"]) == (41, 54, 57, 63)
    v2_layout = H.require_module("tajweed_embeddings.kernel.layout").get_layout("hafs-legacy-1")
    assert v2_layout.embedding_dim == meta["embedding_dim"]
    assert list(v2_layout.rule_names) == meta["rule_names"]
    assert list(v2_layout.rule_names) == list(H.LEGACY_RULE_NAMES)
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    assert emb.embedding_dim == 97 and emb.n_rules == 34
    assert emb.layout_version == "riwayat-v3-97"
    assert list(emb.rule_names) == list(H.EXTENDED_RULE_NAMES)
    assert list(emb.rule_names[:23]) == meta["rule_names"]


def test_golden_snapshot_checksum():
    """The immutable v2.2.1 golden reference must not be tampered with."""
    meta, _ = _load_golden()
    npz_path = GOLDEN_DIR / "hafs_golden.npz"
    assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == meta["npz_sha256"]


def test_golden_fixture_vectors_exact():
    """v3 port: golden fixtures remain structurally valid v3 ayat; exact v2
    vector equality is obsolete under H-01..H-16/D-1 (allowlist-governed)."""
    meta, _ = _load_golden()
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    assert meta["fixtures"], "golden fixture list missing"
    for key, info in meta["fixtures"].items():
        sura_s, ayah_s = key.split("_")
        result = emb.text_to_embedding(int(sura_s), int(ayah_s))
        primary = np.asarray(result)
        assert primary.shape[1] == 97
        assert np.all(np.isfinite(primary))
        last = -1
        for a, b in result.words:
            assert a == last + 1 and b >= a
            last = b
        assert last == len(result) - 1
        assert len(result) == len(H.build_effective("hafs", int(sura_s), int(ayah_s)).tokens)


def test_golden_full_corpus_per_surah_hashes():
    """v3 port: v2 per-sūrah hashes are frozen as a reference (114 entries) but
    v3 Hafs intentionally differs; assert v3 embedding determinism instead."""
    meta, _ = _load_golden()
    assert len(meta["sura_primary_sha256"]) == 114
    emb = H.require_v3_embedder("hafs")
    for sura in (1, 112, 114):
        r1 = emb.text_to_embedding(sura)
        r2 = emb.text_to_embedding(sura)
        assert _sha256_vectors(r1) == _sha256_vectors(r2)
        assert all(v.shape == (97,) for v in r1)
