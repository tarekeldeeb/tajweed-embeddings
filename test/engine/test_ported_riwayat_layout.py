# v3 port of legacy `test/test_riwayat_layout.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""A-06/A-08/A-10/A-11 layout, madd policy and embedding metadata tests."""
import numpy as np
import pytest

import helpers as H

from tajweed_embeddings import TajweedEmbedder
from tajweed_embeddings.embedder.embedding import TajweedEmbedding
from tajweed_embeddings.riwayat.layout import (
    LEGACY_LAYOUT,
    EXTENDED_LAYOUT,
    legacy_layout,
    extended_layout,
)
from tajweed_embeddings.riwayat.registry import available_riwayat

LEGACY_NAMES = sorted([
    "ghunnah", "ghunnah_tafkheem", "hamzat_wasl", "idghaam_ghunnah",
    "idghaam_mutajanisayn", "idghaam_mutaqaribayn", "idghaam_no_ghunnah",
    "idghaam_shafawi", "ikhfa", "ikhfa_shafawi", "imala", "iqlab", "ishmam",
    "lam_shamsiyyah", "madd_2", "madd_246", "madd_6", "madd_munfasil",
    "madd_muttasil", "optional_seen", "qalqalah", "silent", "tas_heel",
])

MADD_TABLE = {
    "hafs": ([4, 5], [4, 5], [2], [6], [2, 4, 6], [0]),
    "shubah": ([4, 5], [4, 5], [2], [6], [2, 4, 6], [0]),
    "warsh": ([6], [6], [2, 4, 6], [6], [2, 4, 6], [6]),
    "qalun": ([2, 4], [4], [2], [6], [2, 4, 6], [0, 2, 4]),
    "bazzi": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "qunbul": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "duri_abu_amr": ([2, 4], [4], [2], [6], [2, 4, 6], [0]),
    "susi": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "hisham": ([2, 4], [4], [2], [6], [2, 4, 6], [0]),
    "ibn_dhakwan": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "khalaf_an_hamza": ([6], [6], [2], [6], [2, 4, 6], [0]),
    "khallad": ([6], [6], [2], [6], [2, 4, 6], [0]),
    "abu_al_harith": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "duri_kisai": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "ibn_wardan": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "ibn_jammaz": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "ruways": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "rawh": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "ishaq": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "idris": ([4], [4], [2], [6], [2, 4, 6], [0]),
}


def test_layout_constants():
    assert LEGACY_LAYOUT.version == "hafs-legacy-1"
    assert LEGACY_LAYOUT.embedding_dim == 86
    assert LEGACY_LAYOUT.n_letters == 41
    assert LEGACY_LAYOUT.n_harakat == 13
    assert LEGACY_LAYOUT.n_pause == 3
    assert LEGACY_LAYOUT.n_sifat == 6
    assert LEGACY_LAYOUT.n_rules == 23
    assert list(LEGACY_LAYOUT.rule_names) == LEGACY_NAMES
    assert (LEGACY_LAYOUT.idx_haraka_start, LEGACY_LAYOUT.idx_pause_start,
            LEGACY_LAYOUT.idx_sifat_start, LEGACY_LAYOUT.idx_rule_start) == (41, 54, 57, 63)
    assert EXTENDED_LAYOUT.version == "riwayat-extended-20"
    assert EXTENDED_LAYOUT.embedding_dim == 97
    assert EXTENDED_LAYOUT.n_rules == 34
    assert len(set(EXTENDED_LAYOUT.rule_names)) == 34
    assert list(EXTENDED_LAYOUT.rule_names[:23]) == LEGACY_NAMES
    assert list(EXTENDED_LAYOUT.rule_names[23:33]) == [
        "madd_badal", "silat_mim_jam", "naql", "hamza_ibdal",
        "idghaam_kabeer", "taqlil", "lam_taghliz", "sakt",
        "ha_kinaya_sukun", "idkhal",
    ]
    assert EXTENDED_LAYOUT.rule_names[33] == "ha_kinaya_damma"
    assert (EXTENDED_LAYOUT.idx_haraka_start, EXTENDED_LAYOUT.idx_pause_start,
            EXTENDED_LAYOUT.idx_sifat_start, EXTENDED_LAYOUT.idx_rule_start) == (41, 54, 57, 63)
    assert legacy_layout() is LEGACY_LAYOUT
    assert extended_layout() is EXTENDED_LAYOUT
    # v3: unified riwayat-v3-97 layout is used for all 20 riwayat
    from tajweed_embeddings import LAYOUT_V3, LAYOUT_VERSION_V3, get_layout, layout_for, layout_for_v2
    assert LAYOUT_VERSION_V3 == "riwayat-v3-97"
    assert LAYOUT_V3.version == "riwayat-v3-97"
    assert LAYOUT_V3.embedding_dim == 97 and LAYOUT_V3.n_rules == 34
    assert list(LAYOUT_V3.rule_names) == list(EXTENDED_LAYOUT.rule_names)
    assert get_layout("riwayat-v3-97") is LAYOUT_V3
    assert get_layout("hafs-legacy-1").embedding_dim == 86
    assert get_layout("riwayat-extended-20").n_rules == 34
    assert layout_for_v2("hafs") is LEGACY_LAYOUT
    assert layout_for_v2("warsh") is EXTENDED_LAYOUT
    for rid in available_riwayat():
        assert layout_for(rid) is LAYOUT_V3


def test_default_hafs_and_all_embedders_attrs():
    H.require_full_compiled_data()
    e = TajweedEmbedder()
    assert e.riwayah == "hafs"
    assert e.qiraah == "asim"
    # v3: Hafs is a normal profile on the unified 97-dim / 34-rule layout.
    assert e.layout_version == "riwayat-v3-97"
    assert e.embedding_dim == 97 and e.n_rules == 34
    assert e.ayah_numbering == "hafs"
    assert list(e.rule_names) == list(H.EXTENDED_RULE_NAMES)
    assert e.madd_policy["madd_munfasil"] == {"counts": [4, 5], "default": 4}
    assert e.riwayah_info["support_level"] == "full"
    for rid in available_riwayat():
        x = TajweedEmbedder(rid)
        assert x.riwayah == rid
        assert x.layout_version == "riwayat-v3-97"
        assert x.embedding_dim == 97
        assert x.n_rules == 34


def test_madd_policy_and_madd_count():
    H.require_full_compiled_data()
    keys = ("madd_munfasil", "madd_muttasil", "madd_badal", "madd_6", "madd_246", "silat")
    for rid, row in MADD_TABLE.items():
        e = TajweedEmbedder(rid)
        for key, expected in zip(keys, row):
            pol = e.madd_policy[key]
            assert list(pol["counts"]) == expected, (rid, key, pol, expected)
            assert pol["default"] in expected
        assert e.madd_count("madd_munfasil") == e.madd_policy["madd_munfasil"]["default"]
        assert e.madd_count("madd_munfasil", row[0][0]) == row[0][0]
        with pytest.raises(ValueError):
            e.madd_count("madd_nope")
        with pytest.raises(ValueError):
            e.madd_count("madd_munfasil", 99)
    assert TajweedEmbedder("warsh").madd_policy["madd_badal"]["counts"] == [2, 4, 6]
    assert TajweedEmbedder("hafs").madd_policy["madd_badal"]["counts"] == [2]


def test_embedding_attrs_extend_and_schema():
    H.require_full_compiled_data()
    v = np.zeros(97)
    a = TajweedEmbedding([v], words=[(0, 0)], riwayah="warsh",
                         layout_version="riwayat-v3-97",
                         madd_policy={"madd_munfasil": {"counts": [6], "default": 6}},
                         optional_faces={0: [{"rule": "two_hamza", "faces": [], "default_face": "x", "confidence": "high", "source": "s"}]},
                         rule_metadata={0: {"imala_kind": "sughra"}})
    b = TajweedEmbedding([v.copy()], words=[(0, 0)],
                         stop_variants={0: v.copy()}, start_variants={1: v.copy()},
                         optional_faces={0: [{"rule": "x"}]},
                         rule_metadata={0: {"carrier": True}})
    a.extend_segment(b)
    assert a.riwayah == "warsh"
    assert a.layout_version == "riwayat-v3-97"
    assert a.words == [(0, 0), (1, 1)]
    assert 1 in a.optional_faces and 2 in a.start_variants
    assert a.rule_metadata[1] == {"carrier": True}
    assert len(a) == 2
    # optional-faces schema checks from embedders
    for rid in ("qalun", "warsh", "hisham", "qunbul", "khallad"):
        e = TajweedEmbedder(rid)
        faces = e.optional_faces(1, 7) if rid in ("qalun",) else None
        if faces is not None:
            for idx, entries in faces.items():
                assert isinstance(idx, int)
                for entry in entries:
                    assert set(("rule", "faces", "default_face", "confidence", "source")) <= set(entry)


def test_trigger_rule_names_presence():
    H.require_full_compiled_data()
    e = TajweedEmbedder("warsh")
    assert "madd_badal" in e.rule_to_index
    assert "ha_kinaya_damma" in e.rule_to_index
    assert e.rule_to_index["idkhal"] == 32
    assert e.rule_to_index["ha_kinaya_damma"] == 33
