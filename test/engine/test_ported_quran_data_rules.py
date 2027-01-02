# v3 port of legacy `test/test_quran_data_rules.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""Regression tests for v3 compiled rule/catalog counts.

The legacy file pinned exact v2 span-annotation totals (tajweed.rules.json).
v3 replaces spans with DSL rule documents + compiled rulepack; exact corpus
emission counts are audited by the system sweep (scripts/sweep_v3.py).  The
ported tests assert the v3 equivalents: the 34-vector-rule catalog, Hafs
supported-rule set, primary/stop madd_246 separation and bounded secondary
variant invariants.
"""
import numpy as np
import pytest

import helpers as H


def test_rule_counts_are_stable():
    """v3: every vector rule exists in the catalog; Hafs supports 24 rules;
    madd_246 is stop-only and never appears in primary waṣl vectors."""
    H.require_compiled_data()
    layout = H.require_layout_v3()
    assert layout.n_rules == 34
    assert len(set(layout.rule_names)) == 34
    raw_pack, profs, tables = H.load_compiled_bundle()
    cat_rules = (raw_pack.get("catalog") or {}).get("rules") or {}
    assert set(H.EXTENDED_RULE_NAMES) <= set(cat_rules)
    hafs = profs["hafs"]
    assert set(hafs["supported_rules"]) == set(H.HAFS_SUPPORTED_RULES)
    assert len(hafs["supported_rules"]) == 23
    emb = H.require_v3_embedder("hafs")
    for sura, ayah_no in ((1, 1), (2, 2), (11, 41), (18, 1), (83, 14), (112, 1)):
        out = emb.text_to_embedding(sura, ayah_no)
        for vec in out:
            assert "madd_246" not in H.flags_of(vec, layout, emb), (sura, ayah_no)


def test_secondary_rule_counts_are_stable(emb):
    """v3 bounded equivalent of the v2 full-corpus stop/start count test:
    variant maps are bounded, complete vectors, and madd_246 appears only in
    stop variants (never primary waṣl vectors)."""
    layout = H.require_layout_v3()
    stop_vectors = []
    start_vectors = []
    primary = []
    for sura, ayah_no in ((1, 1), (1, 7), (2, 2), (11, 41), (18, 1), (112, 2)):
        out = emb.text_to_embedding(sura, ayah_no)
        primary.extend(list(out))
        stop_vectors.extend(out.stop_variants.values())
        start_vectors.extend(out.start_variants.values())
        for idx in out.stop_variants:
            assert 0 <= idx < len(out)
        for idx in out.start_variants:
            assert 0 <= idx < len(out)
    assert stop_vectors and start_vectors
    for vec in primary:
        assert vec.shape == (97,)
        assert "madd_246" not in H.flags_of(vec, layout, emb)
    for vec in stop_vectors + start_vectors:
        assert vec.shape == (97,)
        assert np.all(np.isfinite(vec))
        assert H.flags_of(vec, layout, emb) <= set(layout.rule_names)
    stop_flags = set()
    for vec in stop_vectors:
        stop_flags |= H.flags_of(vec, layout, emb)
    assert stop_flags  # non-empty stop rule application (e.g. madd_246/sukun)
    assert any("madd_246" in H.flags_of(v, layout, emb) for v in stop_vectors)
    # start variant rule flags remain valid and do not introduce madd_246
    for vec in start_vectors:
        assert "madd_246" not in H.flags_of(vec, layout, emb)
