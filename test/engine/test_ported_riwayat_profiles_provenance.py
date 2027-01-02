# v3 port of legacy `test/test_riwayat_profiles_provenance.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""v3 profile, citation, conflict and provenance tests (compiled profiles + source docs)."""
import json
from pathlib import Path

import pytest

import helpers as H

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "test" / "fixtures"


def _compiled():
    H.require_full_compiled_data()
    data = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")
    return data.get("profiles", data)


def _source_profiles():
    out = {}
    for path in H.iter_profile_yaml_files():
        doc = H.load_yaml_one(path)
        if isinstance(doc, dict) and doc.get("id"):
            out[doc["id"]] = doc
    return out


def _face_ayats(rid, compiled):
    """Return {(sura, ayah, rule)} across profile + overlay face catalogs."""
    out = set()
    for f in compiled[rid].get("optional_faces") or []:
        loc = f.get("locator") or {}
        out.add((loc.get("sura"), loc.get("ayah"), f.get("rule")))
    if rid in H.OVERLAY_PROFILES:
        ov = H.load_gz_json(H.DATA_ENGINE_DIR / "overlays" / f"{rid}.json.gz")
        for f in ov.get("optional_faces") or []:
            loc = f.get("locator") or {}
            out.add((loc.get("sura"), loc.get("ayah"), f.get("rule")))
    return out


def test_p01_p02_supported_rules_citations_confidence():
    comp = _compiled()
    allowed = {"high", "medium", "low"}
    for rid, prof in comp.items():
        sup = prof["supported_rules"]
        assert sup, rid
        for r in sup:
            assert prof["rule_confidence"][r] in allowed, (rid, r)
            assert prof["rule_citations"].get(r), (rid, r)
        for r, c in prof["rule_confidence"].items():
            if c == "deferred":
                assert r not in sup, (rid, r)
        assert "supported_rules" in prof and "deferred_rules" in prof
        assert "full farsh parity" in " ".join(str(x) for x in prof["deferred_rules"]).lower() or rid in H.FULL_PACK_PROFILES


def test_p03_optional_faces_schema_and_catalog():
    comp = _compiled()
    for rid, prof in comp.items():
        for face in prof.get("optional_faces") or []:
            assert face["rule"]
            assert face["faces"]
            assert face["default_face"] in {f["name"] for f in face["faces"]}
            assert face["confidence"] in ("high", "medium", "low")
            assert face["source"]
    by = {rid: _face_ayats(rid, comp) for rid in comp}
    # Catalog minimum witnesses (v3: profile-local numbering may differ for full
    # packs, so map Hafs references through local ayah numbering).
    def has(rid, sura, hafs_ayah, rule):
        locals_ = H.local_ayahs_for_hafs(rid, sura, hafs_ayah)
        return any((sura, la, rule) in by[rid] for la in (locals_ or [hafs_ayah])) or (
            (sura, hafs_ayah, rule) in by[rid]
        )

    witnesses = [
        ("qalun", 1, 7, "silat_mim_jam"), ("qalun", 2, 6, "silat_mim_jam"),
        ("warsh", 2, 6, "two_hamza"), ("warsh", 17, 72, "taqlil"),
        ("warsh", 68, 1, "idghaam_ghunnah"), ("hisham", 3, 75, "ha_kinaya"),
        ("hisham", 2, 6, "two_hamza"), ("qunbul", 1, 6, "small_seen"),
        ("qunbul", 1, 7, "small_seen"), ("khallad", 1, 7, "ishmam"),
        ("khallad", 52, 37, "ishmam"), ("khallad", 24, 52, "ha_kinaya"),
        ("ruways", 43, 68, "farsh"), ("rawh", 43, 68, "farsh"),
        ("ibn_wardan", 24, 52, "ha_kinaya"), ("ibn_wardan", 39, 7, "ha_kinaya"),
        ("ishaq", 7, 138, "farsh"), ("idris", 7, 138, "khulf"),
        ("susi", 11, 41, "taqlil"),
    ]
    missing = [w for w in witnesses if not has(*w)]
    assert not missing, f"optional-face catalog witnesses missing: {missing}"
    e = H.require_v3_embedder("khallad")
    assert e.optional_faces(10, 51)
    assert e.optional_faces(12, 51)


def test_p04_p05_p06_p07_p08_p09():
    H.require_full_compiled_data()
    manifest = json.loads((H.DATA_ENGINE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest.get("schema") == H.MANIFEST_SCHEMA
    comp = _compiled()
    assert len(comp) == 20
    # v3 provenance/legal files in data/engine (architecture §2.3)
    sources_path = H.DATA_ENGINE_DIR / "sources.json"
    assert sources_path.exists(), "data/engine/sources.json missing"
    assert (H.DATA_ENGINE_DIR / "NOTICE.md").exists(), "data/engine/NOTICE.md missing"
    notice = (H.DATA_ENGINE_DIR / "NOTICE.md").read_text(encoding="utf-8").lower()
    for needle in ("quranpedia", "cc by 4.0", "kfgqpc", "tanzil", "legal", "modification"):
        assert needle in notice, needle
    te = H.require_module("tajweed_embeddings")
    for rid in H.PROFILES_20:
        info = te.get_riwayah_info(rid)
        assert info["support_level"] in ("full", "overlay")
        if info["support_level"] == "overlay":
            assert info["ayah_numbering"] == "hafs"
            assert any("overlay" in str(lim).lower() for lim in info["limitations"])
            cov = info.get("farsh_overlay_coverage") or {}
            assert cov.get("matched_base_positions") == 2259, (rid, cov.get("matched_base_positions"))
        dev = " ".join(str(x) for x in info["deferred_rules"]).lower()
        assert "rawm" in dev or "waqf on hamza" in dev, rid
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "12 rule-profile" in readme or "12 overlays" in readme
    assert "8 full" in readme
    assert "20 full texts" not in readme
    assert "20 qira'at" not in readme
    # conflicts recorded at profile metadata level
    all_conf = []
    for rid in H.PROFILES_20:
        md = comp[rid].get("metadata") or {}
        all_conf.extend(md.get("conflicts") or [])
    joined = " ".join(map(str, all_conf)).lower()
    for needle in ("6218", "susi 11:41", "qunbul", "warsh 68:1", "ibn dhakwan 9:109"):
        assert needle in joined, needle


def test_p10_fixture_provenance():
    """v3: fixture provenance artifact is replaced by fixture documents; check
    unique ids, rule coverage and schema-level provenance (description/source
    where supplied)."""
    H.require_rule_docs()
    rule_docs, fixtures = H.load_all_fixture_docs()
    assert len(fixtures) >= 68
    ids = [H.fget(f, "id") for f in fixtures]
    assert len(set(ids)) == len(ids), "fixture ids must be unique"
    by_rule = {}
    for f in fixtures:
        by_rule.setdefault(H.fget(f, "rule_id"), []).append(f)
    for rd in rule_docs:
        rid = H.fget(rd, "id")
        fs = by_rule.get(rid, [])
        assert any(H.fixture_is_positive(f) for f in fs), (rid, "positive")
        assert any(not H.fixture_is_positive(f) for f in fs), (rid, "negative")


def test_postfix_metadata_honesty_conflicts_and_docs():
    comp = _compiled()
    # DEF-05 supported_rules honesty (emitted features only)
    assert "imala" in comp["shubah"]["supported_rules"]
    assert "taqlil" in comp["susi"]["supported_rules"]
    assert "idghaam_mutajanisayn" in comp["susi"]["supported_rules"]
    assert "tas_heel" in comp["ibn_dhakwan"]["supported_rules"]
    assert "imala" in comp["rawh"]["supported_rules"]
    assert "idghaam_mutajanisayn" in comp["qalun"]["supported_rules"]
    assert "idghaam_mutaqaribayn" not in comp["qalun"]["supported_rules"]
    assert "idghaam_mutaqaribayn" not in comp["bazzi"]["supported_rules"]
    assert "idghaam_mutaqaribayn" not in comp["qunbul"]["supported_rules"]
    assert "ha_kinaya_sukun" not in comp["ruways"]["supported_rules"]
    assert "ha_kinaya_sukun" not in comp["rawh"]["supported_rules"]
    assert "taqlil" not in comp["ruways"]["supported_rules"]
    assert "hamza_ibdal" in comp["qalun"]["supported_rules"]
    assert "tas_heel" not in comp["hisham"]["supported_rules"]
    assert "imala" not in comp["warsh"]["supported_rules"]
    layout_rules = set(H.EXTENDED_RULE_NAMES)
    for rid, prof in comp.items():
        assert set(prof["supported_rules"]) <= layout_rules, rid
        assert set(prof["supported_rules"]) == set(prof["rule_confidence"]), rid
        assert set(prof["supported_rules"]) == set(prof["rule_citations"]), rid
    te = H.require_module("tajweed_embeddings")
    assert te.resolve_riwayah("دوري") == "duri_abu_amr"
    assert te.resolve_riwayah("الدوري") == "duri_abu_amr"
    assert te.resolve_riwayah("duri") == "duri_abu_amr"
    assert te.resolve_riwayah("duri_kisai") == "duri_kisai"
    # conflicts and explicit 8→9 juncture faces in source profiles
    src = _source_profiles()
    for rid in list(H.OVERLAY_PROFILES) + ["warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"]:
        feats = src[rid]["features"]
        assert feats.get("eight_to_nine_faces") == ["waqf", "sakt", "wasl"], rid
        assert (feats.get("basmala_juncture") or {}).get("8_to_9") == ["waqf", "sakt", "wasl"], rid
        assert feats.get("juncture_faces"), rid
    # docs honesty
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
    H.require_full_compiled_data()
    src = _source_profiles()
    te = H.require_module("tajweed_embeddings")
    for rid in H.PROFILES_20:
        info = te.get_riwayah_info(rid)
        assert info.get("eight_to_nine_faces") == ["waqf", "sakt", "wasl"], rid
        assert info.get("juncture_faces"), rid
        assert info.get("basmala_juncture"), rid
        feats = src[rid]["features"]
        assert feats.get("eight_to_nine_faces") == ["waqf", "sakt", "wasl"], rid
        assert feats.get("juncture_faces"), rid
        assert feats.get("basmala_juncture"), rid
    assert src["hafs"]["features"]["juncture_faces"] == ["basmala"]
