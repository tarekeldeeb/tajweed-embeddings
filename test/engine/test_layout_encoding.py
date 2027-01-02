"""Layout (riwayat-v3-97 + read-only legacy) and vector-encoding tests
(architecture §1.3, §4.4, §8.1).
"""
from __future__ import annotations

import numpy as np
import pytest

import helpers as H


# ---------------------------------------------------------------------------
# Layout specs (kernel.layout can be tested immediately)
# ---------------------------------------------------------------------------
def _layout_module():
    return H.require_module("tajweed_embeddings.kernel.layout")


def test_riwayat_v3_97_layout_contract():
    mod = _layout_module()
    v3 = mod.LAYOUT_V3
    assert mod.LAYOUT_VERSION_V3 == "riwayat-v3-97"
    assert v3.version == "riwayat-v3-97"
    assert v3.embedding_dim == 97
    assert v3.n_rules == 34
    assert v3.n_letters == 41
    assert v3.n_harakat == 13
    assert v3.n_pause == 3
    assert v3.n_sifat == 6
    assert (v3.idx_haraka_start, v3.idx_pause_start, v3.idx_sifat_start, v3.idx_rule_start) == (41, 54, 57, 63)
    assert tuple(v3.rule_names) == H.EXTENDED_RULE_NAMES
    assert tuple(v3.rule_names[:23]) == H.LEGACY_RULE_NAMES
    assert [str(x) for x in v3.rule_names[23:]] == [
        "madd_badal",
        "silat_mim_jam",
        "naql",
        "hamza_ibdal",
        "idghaam_kabeer",
        "taqlil",
        "lam_taghliz",
        "sakt",
        "ha_kinaya_sukun",
        "idkhal",
        "ha_kinaya_damma",
    ]
    assert mod.get_layout("riwayat-v3-97") is v3
    assert mod.layout_for("hafs") is v3
    for rid in H.PROFILES_20:
        assert mod.layout_for(rid) is v3, rid


def test_legacy_layouts_read_only_and_frozen():
    mod = _layout_module()
    legacy = mod.get_layout("hafs-legacy-1")
    extended = mod.get_layout("riwayat-extended-20")
    assert legacy.embedding_dim == 86 and legacy.n_rules == 23
    assert tuple(legacy.rule_names) == H.LEGACY_RULE_NAMES
    assert extended.embedding_dim == 97 and extended.n_rules == 34
    assert tuple(extended.rule_names) == H.EXTENDED_RULE_NAMES
    assert mod.layout_for_v2("hafs") is legacy
    for rid in H.PROFILES_20:
        if rid != "hafs":
            assert mod.layout_for_v2(rid) is extended, rid
    # deprecated aliases remain importable and behave like the frozen specs
    assert mod.legacy_layout() is legacy or mod.legacy_layout().version == "hafs-legacy-1"
    assert mod.extended_layout().version == "riwayat-extended-20"
    assert mod.LAYOUT_LEGACY.version == "hafs-legacy-1"
    assert mod.LAYOUT_EXTENDED.version == "riwayat-extended-20"
    with pytest.raises(KeyError):
        mod.get_layout("no-such-layout")
    # v3 must not equal legacy objects
    assert mod.LAYOUT_V3.version not in ("hafs-legacy-1", "riwayat-extended-20")


def test_package_exports_v3_layout_helpers():
    if not H.has_v3_api():
        pytest.skip("blocked: package-level v3 layout exports not landed yet")
    te = H.require_module("tajweed_embeddings")
    mod = _layout_module()
    assert te.LAYOUT_VERSION_V3 == "riwayat-v3-97"
    assert te.LAYOUT_V3.version == "riwayat-v3-97"
    assert te.get_layout("riwayat-v3-97") is mod.LAYOUT_V3
    assert te.layout_for("warsh") is mod.LAYOUT_V3
    assert te.layout_for_v2("hafs").version == "hafs-legacy-1"
    rl = H.require_module("tajweed_embeddings.riwayat.layout")
    assert hasattr(rl, "get_layout") and hasattr(rl, "layout_for_v2")
    assert rl.get_layout("riwayat-v3-97").version == "riwayat-v3-97"


# ---------------------------------------------------------------------------
# Encoding via the v3 embedder
# ---------------------------------------------------------------------------
def _assert_valid_vector(vec, layout):
    assert isinstance(vec, np.ndarray), type(vec)
    assert vec.shape == (layout.embedding_dim,), vec.shape
    assert np.all(np.isfinite(vec))
    assert float(np.min(vec)) >= -1e-9
    letters = vec[: layout.n_letters]
    assert float(np.max(letters)) <= 1.0 + 1e-9
    assert abs(float(np.sum(letters)) - 1.0) < 1e-6, "letter slice must be one-hot"
    assert int(np.argmax(letters)) < layout.n_letters
    haraka = vec[layout.idx_haraka_start : layout.idx_haraka_start + layout.n_harakat]
    assert float(np.max(haraka)) <= 1.0 + 1e-9
    assert float(np.sum(haraka)) <= 1.0 + 1e-6, "haraka slice must be <= one-hot"
    pause = vec[layout.idx_pause_start : layout.idx_pause_start + layout.n_pause]
    assert set(np.unique(pause).tolist()) <= {0.0, 1.0}
    sifat = vec[layout.idx_sifat_start : layout.idx_sifat_start + layout.n_sifat]
    assert set(np.unique(sifat).tolist()) <= {0.0, 1.0}
    rules = vec[layout.idx_rule_start : layout.idx_rule_start + layout.n_rules]
    assert set(np.unique(rules).tolist()) <= {0.0, 1.0}


def test_v3_embedding_shape_slices_and_token_alignment():
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    assert emb.embedding_dim == 97
    assert emb.n_rules == 34
    assert list(emb.rule_names) == list(H.EXTENDED_RULE_NAMES)
    assert emb.layout_version == "riwayat-v3-97"
    for sura, ayah_no in ((1, 1), (2, 2), (112, 1)):
        out = emb.text_to_embedding(sura, ayah_no)
        eff = H.build_effective("hafs", sura, ayah_no)
        assert len(out) == len(eff.tokens), (sura, ayah_no, len(out), len(eff.tokens))
        letters = []
        for vec in out:
            _assert_valid_vector(vec, layout)
            letters.append(H.letter_of(vec, layout, emb))
        assert letters == [t.letter for t in eff.tokens], (sura, ayah_no)
    # 112:3 لَمْ يَلِدْ harakat (2:2-style sample; ayah 1 includes basmala in Hafs)
    out = emb.text_to_embedding(112, 3)
    states = [H.haraka_of(v, layout, emb) for v in out]
    assert states[0] == "fatha"  # لَ
    assert states[1] == "sukun"  # مْ


def test_rule_index_mapping_and_metadata_indices():
    H.require_v3_embedder("hafs")
    from tajweed_embeddings.embedder.embedding import TajweedEmbedding

    layout = H.require_layout_v3()
    for i, name in enumerate(H.EXTENDED_RULE_NAMES):
        assert layout.rule_to_index[name] == i
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(99, 7)
    assert len(out) == len(H.build_effective("hafs", 99, 7).tokens)
    # rule_metadata keys, if any, are valid token indices
    for idx in getattr(out, "rule_metadata", {}) or {}:
        assert 0 <= int(idx) < len(out)
    for idx in getattr(out, "optional_faces", {}) or {}:
        assert 0 <= int(idx) < len(out)


def test_embedding_to_text_roundtrip_and_legacy_layout_decode():
    if not H.has_v3_api():
        pytest.skip("blocked: v3 embedder API not landed yet")
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(112, 1)
    text = emb.embedding_to_text(out)
    expected_letters = "".join(t.letter for t in H.build_effective("hafs", 112, 1).tokens)
    got_letters = "".join(
        ch for ch in text if ch not in "ًٌٍََُِّْٓ۠۟ "
    )
    assert got_letters == expected_letters, (text, expected_letters)

    # Decode v2 vectors via explicit layout_version.
    from tajweed_embeddings.embedder.embedding import TajweedEmbedding
    from tajweed_embeddings.embedder.harakat_embedder import HarakatEmbedder
    letters_by_index = H._letters_by_index()
    index_of_letter = {ch: i for i, ch in letters_by_index.items()}
    states = HarakatEmbedder().harakat_states

    legacy = np.zeros(86)
    legacy[index_of_letter["ق"]] = 1.0
    legacy[41 + states.index("fatha")] = 1.0
    legacy[54] = 1.0  # pause category 1 (word boundary)
    decoded = emb.embedding_to_text([legacy], layout_version="hafs-legacy-1")
    assert "ق" in decoded and decoded.strip() == "قَ", decoded

    extended = np.zeros(97)
    extended[index_of_letter["ب"]] = 1.0
    extended[41 + states.index("kasra")] = 1.0
    decoded_ext = emb.embedding_to_text([extended], layout_version="riwayat-extended-20")
    assert decoded_ext.strip() == "بِ", decoded_ext


def test_realize_length_preserving_and_only_variant_indices_change():
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(2, 2)
    plain = out.realize()
    assert len(plain) == len(out)
    # Stop on every word: length preserved, vectors finite, shape unchanged.
    all_words = list(range(len(out.words)))
    stopped = out.realize(stop_words=all_words, start_words=[])
    assert len(stopped) == len(out)
    changed = set(out.stop_variants)
    for i, (orig, new) in enumerate(zip(out, stopped)):
        assert new.shape == orig.shape
        assert np.all(np.isfinite(new))
        if i not in changed:
            np.testing.assert_allclose(orig, new)
    started = out.realize(stop_words=[], start_words=all_words)
    assert len(started) == len(out)
    for i, (orig, new) in enumerate(zip(out, started)):
        assert new.shape == orig.shape
        if i not in set(out.start_variants):
            np.testing.assert_allclose(orig, new)


def test_extend_segment_offsets_variants_and_new_attrs():
    if not H.has_v3_api():
        pytest.skip("blocked: TajweedEmbedding v3 attrs not landed yet")
    from tajweed_embeddings.embedder.embedding import TajweedEmbedding

    layout = H.require_layout_v3()
    v = np.zeros(layout.embedding_dim)
    a = TajweedEmbedding(
        [v],
        words=[(0, 0)],
        riwayah="warsh",
        layout_version="riwayat-v3-97",
        madd_policy={"madd_munfasil": {"counts": [6], "default": 6}},
        optional_faces={0: [{"rule": "x"}]},
        rule_metadata={0: {"k": 1}},
        stop_variants={0: v.copy()},
    )
    b = TajweedEmbedding(
        [v.copy()],
        words=[(0, 0)],
        optional_faces={0: [{"rule": "y"}]},
        rule_metadata={0: {"k": 2}},
        stop_variants={0: v.copy()},
        start_variants={0: v.copy()},
    )
    a.extend_segment(b)
    assert a.words == [(0, 0), (1, 1)]
    assert len(a) == 2
    assert a.riwayah == "warsh" and a.layout_version == "riwayat-v3-97"
    assert 1 in a.optional_faces and 1 in a.rule_metadata
    assert 1 in a.stop_variants and 1 in a.start_variants
    assert a.madd_policy == {"madd_munfasil": {"counts": [6], "default": 6}}
