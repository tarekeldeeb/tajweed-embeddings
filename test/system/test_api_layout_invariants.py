"""Layout, encoding invariants and v3 public-API compatibility checks.

Contract: docs/architecture.md §1.2/§1.3 (layout + API), §8.2 (layout/
encoding invariants, Package/API), §8.3 (AC-9).
"""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

import _helpers as H


pytestmark = H.needs_v3

SAMPLE_AYAT = (
    (1, 1), (1, 2), (2, 2), (2, 4), (2, 25), (2, 62), (2, 86),
    (10, 51), (11, 41), (18, 1), (52, 37), (83, 14),
)


def test_all_20_layout_contract():
    from tajweed_embeddings import (
        LAYOUT_V3, LAYOUT_VERSION_V3, TajweedEmbedder, available_riwayat,
        get_layout, layout_for, layout_for_v2,
    )

    assert LAYOUT_VERSION_V3 == "riwayat-v3-97"
    assert LAYOUT_V3.version == "riwayat-v3-97"
    assert list(LAYOUT_V3.rule_names) == list(H.VECTOR_RULE_NAMES)
    assert LAYOUT_V3.embedding_dim == 97 and LAYOUT_V3.n_rules == 34
    assert (LAYOUT_V3.idx_haraka_start, LAYOUT_V3.idx_pause_start,
            LAYOUT_V3.idx_sifat_start, LAYOUT_V3.idx_rule_start) == (41, 54, 57, 63)
    assert get_layout("riwayat-v3-97").version == "riwayat-v3-97"
    assert get_layout("hafs-legacy-1").embedding_dim == 86
    assert get_layout("riwayat-extended-20").embedding_dim == 97
    assert layout_for_v2("hafs").version == "hafs-legacy-1"
    assert layout_for_v2("warsh").version == "riwayat-extended-20"
    assert list(available_riwayat()) == list(H.CANONICAL_RIWAYAT)
    from tajweed_embeddings import get_riwayah_info

    for rid in H.CANONICAL_RIWAYAT:
        assert layout_for(rid).version == "riwayat-v3-97"
        emb = TajweedEmbedder(rid)
        assert emb.layout_version == "riwayat-v3-97"
        assert emb.embedding_dim == 97
        assert emb.n_rules == 34
        assert list(emb.rule_names) == list(H.VECTOR_RULE_NAMES)
        info = get_riwayah_info(rid)
        assert info.get("layout_version") == "riwayat-v3-97"
        assert str(info.get("rule_set_version")) == "3.0.0"
        assert str(info.get("engine_version")) == "3.0.0"


def test_engine_info_and_additive_attrs_on_all_profiles():
    from tajweed_embeddings import TajweedEmbedder

    shas = set()
    for rid in H.CANONICAL_RIWAYAT:
        emb = TajweedEmbedder(rid)
        info = emb.engine_info
        assert isinstance(info, dict)
        for key in (
            "engine_version", "rule_set_version", "schema_version",
            "profile_version", "layout_version", "profile_id", "hints_version",
            "normalization_version", "rulepack_sha256", "data_sha256",
        ):
            assert key in info, (rid, key)
        assert info["profile_id"] == rid
        assert info["layout_version"] == "riwayat-v3-97"
        assert str(info["engine_version"]) == "3.0.0"
        assert str(info["rule_set_version"]) == "3.0.0"
        assert info["schema_version"] == "tajweed-rule/1"
        assert info["hints_version"] == "v3-hints-1"
        assert info["normalization_version"] == "v3-norm-1"
        shas.add(info["rulepack_sha256"])
        assert emb.rule_set_version == "3.0.0"
        assert hasattr(emb, "last_trace")
        assert emb.last_trace is None
        res = emb.text_to_embedding(1, 1)
        assert hasattr(res, "rule_set_version")
        assert hasattr(res, "engine_info")
        assert hasattr(res, "trace")
        assert res.rule_set_version == "3.0.0"
        assert res.trace is None
    assert len(shas) == 1, f"rulepack_sha256 differs across profiles: {shas}"


def test_module_level_v3_helpers():
    import tajweed_embeddings as te

    for name in (
        "engine_info", "rule_catalog", "rulepack_sha256", "validate_rulepack",
        "get_layout", "layout_for", "layout_for_v2", "LAYOUT_V3",
        "LAYOUT_VERSION_V3",
    ):
        assert hasattr(te, name), f"missing module export {name}"
    info = te.engine_info()
    assert isinstance(info, dict) and info.get("layout_version") == "riwayat-v3-97"
    sha = te.rulepack_sha256()
    assert isinstance(sha, str) and len(sha) == 64
    catalog = te.rule_catalog()
    entries = catalog if isinstance(catalog, list) else list(catalog.values())
    assert len(entries) >= 34
    names = set()
    for e in entries:
        if isinstance(e, dict):
            names.update(str(v) for v in e.values() if isinstance(v, str))
        else:
            names.add(str(getattr(e, "vector_rule", getattr(e, "rule", ""))))
    assert set(H.VECTOR_RULE_NAMES) <= names or any(
        all(r in json.dumps(e, default=str) for r in H.VECTOR_RULE_NAMES) for e in entries
    ) or {r for r in H.VECTOR_RULE_NAMES if r in json.dumps(entries, default=str)} == set(H.VECTOR_RULE_NAMES)
    te.validate_rulepack()


def test_vector_invariants_on_representative_ayat():
    from tajweed_embeddings import TajweedEmbedder

    for rid in H.CANONICAL_RIWAYAT:
        emb = TajweedEmbedder(rid)
        for sura, ayah in SAMPLE_AYAT:
            res = emb.text_to_embedding(sura, ayah)
            assert len(res) > 0, (rid, sura, ayah)
            H.assert_vector_invariants(emb, res, dim=97)


def test_rule_trigger_consistency_sample():
    from tajweed_embeddings import TajweedEmbedder

    qlq = set("قطبجد")
    for rid in H.CANONICAL_RIWAYAT:
        emb = TajweedEmbedder(rid)
        for sura, ayah in SAMPLE_AYAT:
            res = emb.text_to_embedding(sura, ayah)
            for row in H.rows_of(emb, res):
                flags = row["flags"]
                if "qalqalah" in flags:
                    assert row["letter"] in qlq, (rid, sura, ayah, row)
                if "hamzat_wasl" in flags:
                    assert row["letter"] == "ٱ", (rid, sura, ayah, row)
                if "lam_shamsiyyah" in flags:
                    assert row["letter"] == "ل", (rid, sura, ayah, row)
                if "ghunnah" in flags:
                    assert row["letter"] in "نم", (rid, sura, ayah, row)
                assert "madd_246" not in flags, (rid, sura, ayah, row)
                # pause code 6 never intra-word
                if row["pause"] == 6:
                    words = list(res.words)
                    assert row["word"] is not None
                    assert row["idx"] == int(words[row["word"]][1]), (rid, sura, ayah, row)


def test_realize_and_extend_segment_behaviour():
    from tajweed_embeddings import TajweedEmbedder, TajweedEmbedding

    emb = TajweedEmbedder("hafs")
    res = emb.text_to_embedding(1, 1)
    for stop_words in ([], [0], [1]):
        realized = res.realize(stop_words=stop_words)
        assert len(realized) == len(res)
        for i, (orig, new) in enumerate(zip(res, realized)):
            if i not in res.stop_variants and i not in res.start_variants:
                assert np.array_equal(np.asarray(orig), np.asarray(new))
    # extend_segment offsets variants/words and preserves length.
    other = emb.text_to_embedding(1, 2)
    combined = TajweedEmbedding(res)
    n0 = len(combined)
    combined.extend_segment(other)
    assert len(combined) == len(res) + len(other)
    assert len(combined.words) == len(other.words)
    assert combined.words[0] == (n0 + other.words[0][0], n0 + other.words[0][1])
    for a, b in zip(list(combined)[n0:], list(other)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for idx in other.stop_variants:
        assert (idx + n0) in combined.stop_variants


def test_api_compat_helpers_and_v2_layout_decode():
    from tajweed_embeddings import (
        TajweedEmbedder, available_riwayat, get_riwayah_info, resolve_riwayah,
        UnknownRiwayahError, AmbiguousRiwayahError,
    )

    assert isinstance(available_riwayat(), (list, tuple))
    assert list(available_riwayat()) == list(H.CANONICAL_RIWAYAT)
    assert resolve_riwayah("ورش") == "warsh"
    assert resolve_riwayah("hafs") == "hafs"
    with pytest.raises(UnknownRiwayahError):
        resolve_riwayah("no-such-riwayah-xyz")
    with pytest.raises(AmbiguousRiwayahError):
        resolve_riwayah("khalaf")
    for rid in H.CANONICAL_RIWAYAT:
        info = get_riwayah_info(rid)
        assert info["layout_version"] == "riwayat-v3-97"
        assert info["supported_rules"]
        assert str(info["rule_set_version"]) == "3.0.0"
        assert str(info["engine_version"]) == "3.0.0"
    emb = TajweedEmbedder("hafs")
    assert emb.madd_count("madd_munfasil", 4) == 4
    with pytest.raises(ValueError):
        emb.madd_count("madd_munfasil", 6)
    e1 = emb.text_to_embedding(1, 1)
    e2 = emb.text_to_embedding(1, 1)
    assert emb.compare(e1, e2) == pytest.approx(1.0, abs=1e-6)
    assert emb.score(e1, e2) == pytest.approx(100.0, abs=1e-3)
    # realize() and extend_segment() exist
    assert hasattr(e1, "realize") and hasattr(e1, "extend_segment")
    # Default decode (v3) round-trips a non-empty Arabic string.
    text_v3 = emb.embedding_to_text(e1)
    assert isinstance(text_v3, str) and len(text_v3) > 0
    # v2 layout decode: use captured 86-dim Hafs auxiliary vectors (2:2).
    haux_json = H.SNAPSHOT_DIR / "hafs" / "hafs.json.gz"
    haux_npz = H.SNAPSHOT_DIR / "hafs" / "hafs.npz"
    if haux_json.exists() and haux_npz.exists():
        doc = json.loads(gzip.decompress(haux_json.read_bytes()))
        with np.load(haux_npz) as npz:
            vecs = np.asarray(npz["primary_2_2"], dtype=np.int8)
        decoded = emb.embedding_to_text(vecs, layout_version="hafs-legacy-1")
        assert isinstance(decoded, str) and len(decoded) > 0
        assert any("\u0600" <= ch <= "\u06FF" for ch in decoded)
        expected = doc["canaries"]["2_2"]["text"]
        exp_letters = {ch for ch in expected if "\u0621" <= ch <= "\u064A"}
        got_letters = {ch for ch in decoded if "\u0621" <= ch <= "\u064A"}
        assert got_letters == exp_letters


def test_public_signatures_preserved():
    import inspect
    from tajweed_embeddings import TajweedEmbedder

    assert list(inspect.signature(TajweedEmbedder.__init__).parameters)[:3] == [
        "self", "riwayah", "data_dir",
    ]
    sig = inspect.signature(TajweedEmbedder.text_to_embedding)
    for name in ("sura", "ayah", "subtext", "count", "trace"):
        assert name in sig.parameters, f"text_to_embedding missing {name}"
    sig2 = inspect.signature(TajweedEmbedder.embedding_to_text)
    assert "layout_version" in sig2.parameters
    sig3 = inspect.signature(TajweedEmbedder.encoding_to_string)
    for name in ("style", "secondary"):
        assert name in sig3.parameters
