"""Bit-exact regression test for the legacy Hafs (v2.2.1) embedding layout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tajweed_embeddings.embedder.tajweed_embedder import TajweedEmbedder

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _sha256_vectors(vectors) -> str:
    arr = np.asarray(vectors, dtype=np.int8)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _load_golden():
    meta = json.loads((GOLDEN_DIR / "hafs_golden.json").read_text(encoding="utf-8"))
    npz = np.load(GOLDEN_DIR / "hafs_golden.npz")
    return meta, npz


def test_golden_metadata_and_layout():
    meta, _ = _load_golden()
    emb = TajweedEmbedder()
    assert emb.embedding_dim == meta["embedding_dim"] == 86
    assert emb.n_letters == meta["n_letters"] == 41
    assert emb.n_harakat == meta["n_harakat"] == 13
    assert emb.n_pause == meta["n_pause"] == 3
    assert emb.n_sifat == meta["n_sifat"] == 6
    assert emb.n_rules == meta["n_rules"] == 23
    assert emb.idx_haraka_start == meta["idx_haraka_start"]
    assert emb.idx_pause_start == meta["idx_pause_start"]
    assert emb.idx_sifat_start == meta["idx_sifat_start"]
    assert emb.idx_rule_start == meta["idx_rule_start"]
    assert list(emb.letters) == meta["letters"]
    assert list(emb.rule_names) == meta["rule_names"]


def test_golden_snapshot_checksum():
    meta, _ = _load_golden()
    npz_path = GOLDEN_DIR / "hafs_golden.npz"
    assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == meta["npz_sha256"]


def test_golden_fixture_vectors_exact():
    meta, npz = _load_golden()
    emb = TajweedEmbedder()
    for key, info in meta["fixtures"].items():
        sura_s, ayah_s = key.split("_")
        result = emb.text_to_embedding(int(sura_s), int(ayah_s))
        primary = np.asarray(result, dtype=np.int8)
        expected = npz[f"primary_{key}"]
        assert primary.shape == expected.shape, f"shape mismatch for {key}"
        assert np.array_equal(primary, expected), f"primary vector mismatch for {key}"
        assert [list(w) for w in result.words] == info["words"], f"words mismatch for {key}"
        assert sorted(result.stop_variants) == info["stop_indices"], f"stop keys mismatch for {key}"
        assert sorted(result.start_variants) == info["start_indices"], f"start keys mismatch for {key}"
        if info["stop_indices"]:
            stop_vecs = np.asarray(
                [result.stop_variants[i] for i in info["stop_indices"]], dtype=np.int8
            )
            assert np.array_equal(stop_vecs, npz[f"stop_vec_{key}"]), f"stop vectors mismatch for {key}"
        if info["start_indices"]:
            start_vecs = np.asarray(
                [result.start_variants[i] for i in info["start_indices"]], dtype=np.int8
            )
            assert np.array_equal(start_vecs, npz[f"start_vec_{key}"]), f"start vectors mismatch for {key}"


def test_golden_full_corpus_per_surah_hashes():
    meta, _ = _load_golden()
    emb = TajweedEmbedder()
    for sura in range(1, 115):
        result = emb.text_to_embedding(sura)
        digest = _sha256_vectors(result)
        assert digest == meta["sura_primary_sha256"][str(sura)], f"vector hash mismatch for sura {sura}"
