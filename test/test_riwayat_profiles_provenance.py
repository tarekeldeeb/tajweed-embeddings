"""P-01..P-10 profile, citation, conflict and provenance tests."""
import json
from pathlib import Path

import pytest

from tajweed_embeddings import TajweedEmbedder, get_riwayah_info
from tajweed_embeddings.riwayat.data import load_profiles, load_sources, PACKAGE_DATA_DIR
from tajweed_embeddings.riwayat.layout import EXTENDED_LAYOUT
from tajweed_embeddings.riwayat.registry import available_riwayat, resolve_riwayah, RIWAYAT_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "test" / "fixtures"
RIWAYAT = PACKAGE_DATA_DIR / "riwayat"
OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]


def test_p01_p02_supported_rules_citations_confidence():
    doc = load_profiles()
    allowed = {"high", "medium", "low"}
    for rid, prof in doc["profiles"].items():
        sup = prof["supported_rules"]
        assert sup, rid
        for r in sup:
            assert prof["rule_confidence"][r] in allowed, (rid, r)
            assert prof["rule_citations"].get(r), (rid, r)
        for r, c in prof["rule_confidence"].items():
            if c == "deferred":
                assert r not in sup, (rid, r)
        # deferred rules never appear as implemented supported rules
        assert "supported_rules" in prof and "deferred_rules" in prof
        assert "full farsh parity" in " ".join(prof["deferred_rules"]).lower()


def test_p03_optional_faces_schema_and_catalog():
    doc = load_profiles()
    for rid, prof in doc["profiles"].items():
        for face in prof["optional_faces"]:
            assert face["rule"]
            assert face["faces"]
            assert face["default_face"] in {f["name"] for f in face["faces"]}
            assert face["confidence"] in ("high", "medium", "low")
            assert face["source"]
    # Catalog minimum witnesses
    by = {rid: {(f["sura"], f["ayah"], f["rule"]) for f in doc["profiles"][rid]["optional_faces"]} for rid in doc["profiles"]}
    assert (1, 7, "silat_mim_jam") in by["qalun"]
    assert (2, 6, "silat_mim_jam") in by["qalun"]
    assert (2, 6, "two_hamza") in by["warsh"]
    assert (17, 72, "taqlil") in by["warsh"]
    assert (68, 1, "idghaam_ghunnah") in by["warsh"]
    assert (3, 75, "ha_kinaya") in by["hisham"]
    assert (2, 6, "two_hamza") in by["hisham"]
    assert (1, 6, "small_seen") in by["qunbul"]
    assert (1, 7, "small_seen") in by["qunbul"]
    assert (1, 7, "ishmam") in by["khallad"]
    assert (52, 37, "ishmam") in by["khallad"]
    assert (24, 52, "ha_kinaya") in by["khallad"]
    assert (43, 68, "farsh") in by["ruways"]
    assert (43, 68, "farsh") in by["rawh"]
    assert (24, 52, "ha_kinaya") in by["ibn_wardan"]
    assert (39, 7, "ha_kinaya") in by["ibn_wardan"]
    assert (7, 138, "farsh") in by["ishaq"]
    assert (7, 138, "khulf") in by["idris"]
    assert (11, 41, "taqlil") in by["susi"]
    # Engine faces for khallad al/shay sakt
    e = TajweedEmbedder("khallad")
    assert e.optional_faces(10, 51)
    assert e.optional_faces(12, 51)


def test_p04_p05_p06_p07_p08_p09():
    man = json.loads((RIWAYAT / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(man["entries"]) == 20
    assert man["scholarly_review"]["status"] == "not_reviewed"
    sources = load_sources()
    assert sources["schema"] == "tajweed-riwayat-sources-1"
    notice = (RIWAYAT / "NOTICE.md").read_text(encoding="utf-8").lower()
    for needle in ("quranpedia", "cc by 4.0", "kfgqpc", "tanzil", "legal", "modification"):
        assert needle in notice
    # Public metadata honesty
    for rid in available_riwayat():
        info = get_riwayah_info(rid)
        assert info["support_level"] in ("full", "overlay")
        if info["support_level"] == "overlay":
            assert info["ayah_numbering"] == "hafs"
            assert any("overlay" in lim.lower() for lim in info["limitations"])
            assert info["farsh_overlay_coverage"]["matched_base_positions"] == 2259
        dev = " ".join(info["deferred_rules"]).lower()
        assert "rawm" in dev or "waqf on hamza" in dev
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "12 rule-profile" in readme or "12 overlays" in readme
    assert "8 full" in readme
    assert "20 full texts" not in readme
    assert "20 qira'at" not in readme
    # conflicts recorded in manifest and at least one profile
    assert man["conflicts"]
    all_conf = []
    doc = load_profiles()
    for rid in OVERLAYS + ["warsh", "susi", "duri_abu_amr", "qunbul"]:
        all_conf.extend(doc["profiles"][rid]["metadata"].get("conflicts", []))
    joined = " ".join(all_conf).lower()
    for needle in ("6218", "susi 11:41", "qunbul", "warsh 68:1", "ibn dhakwan 9:109"):
        assert needle in joined, needle
    # no raw dumps/unlicensed repos in tree
    names = [p.name.lower() for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts]
    assert not any("thetenqiraaat" in n or n == "qiraat.json.gz" for n in names)


def test_p10_fixture_provenance():
    prov = json.loads((FIX / "fixture_provenance.json").read_text(encoding="utf-8"))
    assert prov["schema"] == "tajweed-riwayat-fixture-provenance-1"
    assert len(prov["fixtures"]) >= 30
    seen_ids = set()
    for item in prov["fixtures"]:
        for key in ("id", "sura", "hafs_ayah", "local_ayah", "overlay_ayah", "locator", "expected", "confidence", "source", "verify_from_data"):
            assert key in item, (item.get("id"), key)
        assert item["confidence"] in ("high", "medium", "low")
        assert item["source"]
        seen_ids.add(item["id"])
    assert len(seen_ids) == len(prov["fixtures"]), "fixture provenance ids must be unique"
    for mid in ("M1", "M2", "M6", "M7", "M9", "M10", "M12", "M13", "M14", "M17", "M21", "M24", "M25", "M26", "M27", "M28", "M29", "M30", "S-01", "S-02", "S-03", "S-17", "S-18"):
        assert mid in seen_ids, mid


def test_postfix_metadata_honesty_conflicts_and_docs():
    profs = load_profiles()["profiles"]
    # DEF-05 supported_rules honesty (emitted features only)
    assert "imala" in profs["shubah"]["supported_rules"]
    assert "taqlil" in profs["susi"]["supported_rules"]
    assert "idghaam_mutajanisayn" in profs["susi"]["supported_rules"]
    assert "tas_heel" in profs["ibn_dhakwan"]["supported_rules"]
    assert "imala" in profs["rawh"]["supported_rules"]
    assert "idghaam_mutajanisayn" in profs["qalun"]["supported_rules"]
    assert "idghaam_mutaqaribayn" not in profs["qalun"]["supported_rules"]
    assert "idghaam_mutaqaribayn" not in profs["bazzi"]["supported_rules"]
    assert "idghaam_mutaqaribayn" not in profs["qunbul"]["supported_rules"]
    assert "ha_kinaya_sukun" not in profs["ruways"]["supported_rules"]
    assert "ha_kinaya_sukun" not in profs["rawh"]["supported_rules"]
    assert "taqlil" not in profs["ruways"]["supported_rules"]
    assert "hamza_ibdal" in profs["qalun"]["supported_rules"]
    assert "tas_heel" not in profs["hisham"]["supported_rules"]  # optional face only
    assert "imala" not in profs["warsh"]["supported_rules"]
    layout_rules = set(EXTENDED_LAYOUT.rule_names)
    for rid, prof in profs.items():
        assert set(prof["supported_rules"]) <= layout_rules, rid
        assert set(prof["supported_rules"]) == set(prof["rule_confidence"]), rid
        assert set(prof["supported_rules"]) == set(prof["rule_citations"]), rid
    # DEF-12 Arabic alias
    assert resolve_riwayah("دوري") == "duri_abu_amr"
    assert resolve_riwayah("الدوري") == "duri_abu_amr"
    assert resolve_riwayah("duri") == "duri_abu_amr"
    assert resolve_riwayah("duri_kisai") == "duri_kisai"
    # DEF-13 conflicts and explicit 8→9 juncture faces
    man = json.loads((RIWAYAT / "MANIFEST.json").read_text(encoding="utf-8"))
    joined = " ".join(str(c) for c in man["conflicts"])
    assert "79:41" in joined
    assert "90:7" in joined
    assert "8→9" in joined
    for rid in OVERLAYS + ["warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"]:
        feats = profs[rid]["features"]
        assert feats["eight_to_nine_faces"] == ["waqf", "sakt", "wasl"], rid
        assert feats["basmala_juncture"]["8_to_9"] == ["waqf", "sakt", "wasl"], rid
        assert feats["juncture_faces"], rid
    # DEF-11 docs no stale bootstrap/Tanzil runtime claims
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    for stale in (
        "Self-bootstrapping data: downloads the Tanzil text",
        "first run downloads/generates data",
        "must be writable",
        "not overclaimed",
    ):
        assert stale not in readme, stale
    assert "Warsh/Qālūn from Tanzil or QUL" not in roadmap
    assert "_ensure_data_ready()` → tanzil.net download" not in roadmap
    assert "read-only" in readme.lower() and "offline" in readme.lower()


def test_round2_juncture_metadata_exposure():
    doc = load_profiles()
    for rid in available_riwayat():
        info = get_riwayah_info(rid)
        assert info.get("eight_to_nine_faces") == ["waqf", "sakt", "wasl"], rid
        assert info.get("juncture_faces"), rid
        assert info.get("basmala_juncture"), rid
        feats = doc["profiles"][rid]["features"]
        assert feats.get("eight_to_nine_faces") == ["waqf", "sakt", "wasl"], rid
        assert feats.get("juncture_faces"), rid
        assert feats.get("basmala_juncture"), rid
    assert doc["profiles"]["hafs"]["features"]["juncture_faces"] == ["basmala"]
