# v3 port of legacy `test/test_riwayat_overlays.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""v3 overlay source/compiled schema, effective text and provenance tests."""
import json
from pathlib import Path

import pytest

import helpers as H


def _overlay(rid):
    return H.load_gz_json(H.DATA_ENGINE_DIR / "overlays" / f"{rid}.json.gz")


def test_overlay_schema_and_ops():
    H.require_compiled_data()
    layout = H.require_layout_v3()
    for rid in H.OVERLAY_PROFILES:
        doc = _overlay(rid)
        assert doc.get("schema") == H.OVERLAY_COMPILED_SCHEMA, rid
        assert doc.get("id") == rid
        assert doc.get("base") == "hafs"
        assert doc.get("profile_ref") == rid
        assert doc.get("limitations") and doc.get("deferred_rules"), rid
        cov = (doc.get("metadata") or {}).get("farsh_overlay_coverage") or {}
        if cov:
            assert cov.get("matched_base_positions") == 2259, (rid, cov)
        assert isinstance(doc.get("word_ops"), list)
        assert isinstance(doc.get("rule_ops"), list)
        assert isinstance(doc.get("optional_faces"), list)
        for op in doc.get("word_ops") or []:
            assert op.get("locator"), (rid, op)
            assert op.get("old_tokens") and op.get("new_tokens"), rid
            prov = op.get("provenance") or {}
            assert prov.get("source") and prov.get("confidence") in ("high", "medium", "low"), (rid, prov)
        for op in doc.get("rule_ops") or []:
            assert op.get("rule") in layout.rule_names, (rid, op)
            assert op.get("mode") in ("set", "clear", "override_haraka")


def test_effective_text_markers_and_fixtures():
    H.require_compiled_data()
    store = H.get_store()
    # v3 keeps genuine pause glyphs (ۖ..ۙ); inline markers, tatweel and the
    # Hafs-only ۜ sakt marker are forbidden in overlay effective text.
    FORBIDDEN = set("۪ۣۭۢ۬۫ـ")
    sample = [(1, 4), (2, 125), (3, 75), (18, 1), (25, 69), (33, 53), (41, 44),
              (43, 68), (52, 37), (67, 3), (83, 14), (90, 7), (9, 109)]
    for rid in H.OVERLAY_PROFILES:
        for s, a in sample:
            eff = store.effective_text(rid, s, a)
            assert not (set(eff) & FORBIDDEN), (rid, s, a, sorted(set(eff) & FORBIDDEN))
            assert "  " not in eff
        if rid in ("hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "ibn_wardan", "ibn_jammaz"):
            assert "مَلِكِ" in store.effective_text(rid, 1, 4), rid
        else:
            assert "مَٰلِكِ" in store.effective_text(rid, 1, 4), rid
        if rid in ("hisham", "ibn_dhakwan"):
            assert "إِبْرَٰهَامَ" in store.effective_text(rid, 2, 125), rid
            assert "وَٱتَّخَذُوا۟" in store.effective_text(rid, 2, 125), rid
        else:
            assert "وَٱتَّخِذُوا۟" in store.effective_text(rid, 2, 125), rid
        if rid in ("hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            assert "بِيُوتَ" in store.effective_text(rid, 33, 53), rid
        if rid in ("abu_al_harith", "duri_kisai"):
            assert "أَرَيْتُمْ" in store.effective_text(rid, 10, 50), rid
        else:
            assert "أَرَءَيْتُمْ" in store.effective_text(rid, 10, 50), rid
        if rid in ("abu_al_harith", "duri_kisai", "ishaq", "idris", "ruways", "rawh"):
            assert "أَيَحْسِبُ" in store.effective_text(rid, 90, 7), rid
        if rid == "hisham":
            assert "يَرَهْ" in store.effective_text(rid, 90, 7)
            assert "يَرَهْ" in store.effective_text(rid, 99, 7)
            ay44 = store.effective_text(rid, 41, 44)
            assert "أَعْجَمِ" in ay44 and "ءَأَعْجَمِ" not in ay44
        if rid == "ruways":
            assert "يَٰعِبَادِي" in store.effective_text(rid, 43, 68)
        if rid == "rawh":
            ay = store.effective_text(rid, 43, 68)
            assert "يَٰعِبَادِ" in ay and "يَٰعِبَادِي" not in ay
        # overlay cleanup: Hafs ۜ sakt marker and silah glyph removed
        assert "ۜ" not in store.effective_text(rid, 18, 1), rid
        assert "فِيهِۦ" not in store.effective_text(rid, 25, 69), rid
        assert "عِوَجًا" in store.effective_text(rid, 18, 1), rid
        # each overlay differs from Hafs on at least one key fixture
        diffs = 0
        for s, a in sample:
            if store.effective_text(rid, s, a) != store.effective_text("hafs", s, a):
                diffs += 1
        assert diffs >= 1, rid


def test_ishaq_idris_distinction_and_sakt_route():
    H.require_compiled_data()
    store = H.get_store()
    for s, a in ((7, 138), (8, 59), (22, 39), (24, 57)):
        fi = store.optional_faces("ishaq", s, a)
        fd = store.optional_faces("idris", s, a)
        assert fi and fd, (s, a)
        assert any(len(H.fget(f, "faces") or []) >= 1 for f in fi)
        assert any(len(H.fget(f, "faces") or []) >= 2 for f in fd)
        assert json.dumps(fi, sort_keys=True) != json.dumps(fd, sort_keys=True), (s, a)
    fd = store.optional_faces("idris", 2, 6)
    assert fd and any("sakt" in json.dumps(f) for f in fd)


def test_overlay_coverage_and_provenance_fields():
    H.require_compiled_data()
    for rid in H.OVERLAY_PROFILES:
        doc = _overlay(rid)
        for op in doc.get("word_ops") or []:
            prov = op.get("provenance") or {}
            assert prov.get("source"), (rid, op)
            assert prov.get("confidence") in ("high", "medium", "low"), (rid, prov)
            assert prov.get("rule"), (rid, prov)
        for face in doc.get("optional_faces") or []:
            assert set(("rule", "faces", "default_face", "confidence", "source")) <= set(face), (rid, face)
            for f in face["faces"]:
                assert "name" in f
