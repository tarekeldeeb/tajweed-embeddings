"""D-05/D-11/D-13 overlay schema, effective text and fixtures."""
import json
from pathlib import Path

import pytest

from tajweed_embeddings.riwayat.data import (
    PACKAGE_DATA_DIR,
    OverlayStore,
    clean_base_ayah,
    load_hafs_data,
)
from tajweed_embeddings.riwayat.layout import EXTENDED_LAYOUT
from tajweed_embeddings.riwayat.registry import RIWAYAT_REGISTRY

OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]
FORBIDDEN = set("۪ۣۭۢ۬۫ۜۖۗۘۚۛۙـ")


@pytest.fixture(scope="module")
def hafs_q():
    return load_hafs_data()[0]


def test_overlay_schema_and_ops():
    hafs_q = load_hafs_data()[0]
    for rid in OVERLAYS:
        doc = json.loads((PACKAGE_DATA_DIR / "riwayat" / "overlays" / f"{rid}.json").read_text(encoding="utf-8"))
        assert doc["id"] == rid
        assert doc["support_level"] == "overlay"
        assert doc["ayah_numbering"] == "hafs"
        assert doc["classical_ayah_count"] == RIWAYAT_REGISTRY[rid]["classical_ayah_count"]
        assert doc["numbering_school"] == RIWAYAT_REGISTRY[rid]["numbering_school"]
        assert doc["limitations"] and doc["deferred_rules"]
        cov = doc["farsh_overlay_coverage"]
        assert cov["matched_base_positions"] == 2259
        assert cov["unmapped_or_placeholder_positions"] == 11
        assert cov["skipped_pause_span_positions"] == 4
        assert cov["qd1_farsh_positions"] == 2270
        assert isinstance(doc["word_ops"], list)
        assert isinstance(doc["rule_ops"], list)
        assert isinstance(doc["optional_faces"], list)
        # word ops: old tokens exist in base; no overlap; new tokens canonical
        by_ayah = {}
        for op in doc["word_ops"]:
            key = (op["sura"], op["ayah"])
            by_ayah.setdefault(key, []).append(op)
        for (s, a), ops in by_ayah.items():
            clean = dict(clean_base_ayah(hafs_q[str(s)][str(a)]))
            spans = []
            for op in sorted(ops, key=lambda o: o["start_token"]):
                st = int(op["start_token"])
                old = op["old_tokens"]
                for k, tok in enumerate(old):
                    assert clean.get(st + k) == tok, (rid, s, a, st)
                spans.append((st, st + len(old)))
                assert op["new_tokens"]
            spans.sort()
            for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
                assert e1 <= s2, (rid, s, a, "overlapping word_ops")
        for op in doc["rule_ops"]:
            assert op["rule"] in EXTENDED_LAYOUT.rule_names
            assert op["mode"] in ("set", "set_flag", "clear", "override_haraka", "add_shadda", "set_metadata")


def test_effective_text_markers_and_fixtures():
    hafs_q = load_hafs_data()[0]
    for rid in OVERLAYS:
        ov = OverlayStore(rid, hafs_q)
        eff = ov.effective_quran()
        for sk, ayat in eff.items():
            for ak, text in ayat.items():
                assert not any(ch in FORBIDDEN for ch in text), (rid, sk, ak)
                assert "  " not in text
                assert all(ch == " " or ch not in "۪ۣۭۢ۬۫ۜ" for ch in text)
        # key effective fixtures per groups
        if rid in ("hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "ibn_wardan", "ibn_jammaz"):
            assert "مَلِكِ" in ov.effective_ayah(1, 4)
        else:
            assert "مَٰلِكِ" in ov.effective_ayah(1, 4)
        if rid in ("hisham", "ibn_dhakwan"):
            assert "إِبْرَٰهَامَ" in ov.effective_ayah(2, 125)
            assert "وَٱتَّخَذُوا۟" in ov.effective_ayah(2, 125)
        else:
            assert "وَٱتَّخِذُوا۟" in ov.effective_ayah(2, 125)
        if rid in ("hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            assert "بِيُوتَ" in ov.effective_ayah(33, 53)
        if rid in ("abu_al_harith", "duri_kisai"):
            assert "أَرَيْتُمْ" in ov.effective_ayah(10, 50)
        else:
            assert "أَرَءَيْتُمْ" in ov.effective_ayah(10, 50)
        if rid in ("abu_al_harith", "duri_kisai", "ishaq", "idris", "ruways", "rawh"):
            assert "أَيَحْسِبُ" in ov.effective_ayah(90, 7)
        if rid == "hisham":
            assert "يَرَهْ" in ov.effective_ayah(90, 7)
            assert "يَرَهْ" in ov.effective_ayah(99, 7)
            ay44 = ov.effective_ayah(41, 44)
            assert "أَعْجَمِ" in ay44 and "ءَأَعْجَمِ" not in ay44
        if rid == "ruways":
            assert "يَٰعِبَادِي" in ov.effective_ayah(43, 68)
        if rid == "rawh":
            assert "يَٰعِبَادِ" in ov.effective_ayah(43, 68) and "يَٰعِبَادِي" not in ov.effective_ayah(43, 68)
        assert "ۜ" not in ov.effective_ayah(18, 1)
        assert "فِيهِۦ" not in ov.effective_ayah(25, 69)
        assert "عِوَجًا" in ov.effective_ayah(18, 1)
        # each overlay differs from Hafs on at least one key fixture
        diffs = 0
        for s, a in [(1, 4), (2, 125), (3, 75), (41, 44), (52, 37), (67, 3), (83, 14), (33, 53), (9, 109), (90, 7)]:
            base = " ".join(t for _, t in clean_base_ayah(hafs_q[str(s)][str(a)]))
            if ov.effective_ayah(s, a) != base:
                diffs += 1
        assert diffs >= 1, rid


def test_ishaq_idris_distinction_and_sakt_route():
    hafs_q = load_hafs_data()[0]
    ishaq = OverlayStore("ishaq", hafs_q)
    idris = OverlayStore("idris", hafs_q)
    for s, a in [(7, 138), (8, 59), (22, 39), (24, 57)]:
        fi = [f for f in ishaq.optional_faces(s, a)]
        fd = [f for f in idris.optional_faces(s, a)]
        assert fi and fd
        assert any(len(f.get("faces", [])) >= 1 for f in fi)
        assert any(len(f.get("faces", [])) >= 2 for f in fd)
        # explicit difference in faces or metadata (not silently equated)
        assert json.dumps(fi, sort_keys=True) != json.dumps(fd, sort_keys=True)
    # Idris sakt route optional face on 2:6
    fd = idris.optional_faces(2, 6)
    assert fd and any("sakt" in json.dumps(f) for f in fd)


def test_overlay_coverage_and_provenance_fields():
    hafs_q = load_hafs_data()[0]
    for rid in OVERLAYS:
        doc = OverlayStore(rid, hafs_q).overlay
        for op in doc["word_ops"]:
            assert op.get("source") and op.get("confidence") in ("high", "medium", "low")
            assert op.get("rule")
        for post in doc.get("optional_faces", []):
            assert set(("rule", "faces", "default_face", "confidence", "source")) <= set(post)
            for face in post["faces"]:
                assert "name" in face
