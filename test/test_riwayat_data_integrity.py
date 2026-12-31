"""D-series data integrity, offline loading, profiles and provenance tests."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tajweed_embeddings import TajweedEmbedder
from tajweed_embeddings.riwayat.data import (
    PACKAGE_DATA_DIR,
    PackStore,
    OverlayStore,
    load_hafs_data,
    load_manifest,
    load_profiles,
    load_sources,
    validate_manifest,
    riwayah_ayahs_for_hafs,
    hafs_ayahs_for,
    clean_base_ayah,
)
from tajweed_embeddings.riwayat.layout import EXTENDED_LAYOUT
from tajweed_embeddings.riwayat.registry import RIWAYAT_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
DATA = PACKAGE_DATA_DIR
RIWAYAT = DATA / "riwayat"
FULL = ["warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"]
OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]


def test_manifest_and_hashes():
    man = validate_manifest(True)
    assert man["format"] == "tajweed-riwayat-manifest-1"
    assert man["version"] == "2.3.0"
    assert len(man["entries"]) == 20
    assert man["normalization_version"] == "riwayat-norm-2"
    assert man["rule_profile_version"] == "riwayat-profile-1"
    assert man["scholarly_review"]["status"] == "not_reviewed"
    assert man["scholarly_review"]["date"] == "2026-12-31"
    assert man["scholarly_review"]["open_items"]
    for rid, e in man["entries"].items():
        assert e["support_level"] == RIWAYAT_REGISTRY[rid]["support_level"]
        assert e["ayah_count"] == RIWAYAT_REGISTRY[rid]["ayah_count"]
        assert e["classical_ayah_count"] == RIWAYAT_REGISTRY[rid]["classical_ayah_count"]
        assert e["numbering_school"] == RIWAYAT_REGISTRY[rid]["numbering_school"]
        assert e["source_url"]
        if rid in FULL:
            assert e["pack_sha256"]
            assert e["raw_json_sha256"]
        if rid == "hafs":
            assert e["pack_sha256"] and e["rules_pack_sha256"]
        if rid in OVERLAYS:
            assert e["overlay_sha256"]
            assert e["overlay_source"]
            assert e["farsh_overlay_coverage"]["matched_base_positions"] == 2259
            assert e["farsh_overlay_coverage"]["unmapped_or_placeholder_positions"] == 11
            assert e["farsh_overlay_coverage"]["skipped_pause_span_positions"] == 4
    hafs_man = json.loads((DATA / "hafs" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert hafs_man["rules_data_version"] == "wasl-4"
    for name, key in (("quran.json.gz", "quran"), ("tajweed.rules.json.gz", "rules")):
        raw = (DATA / "hafs" / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hafs_man[key]["gz_sha256"]
        import gzip
        assert hashlib.sha256(gzip.decompress(raw)).hexdigest() == hafs_man[key]["json_sha256"]


def test_hafs_plain_and_gz_loading(tmp_path, monkeypatch):
    q1, r1, v1 = load_hafs_data()
    assert v1 == "wasl-4"
    assert len(q1) == 114
    assert sum(len(x) for x in q1.values()) == 6236
    assert isinstance(r1, list)
    # gz-only dir (no plain workspace files)
    tdir = tmp_path / "hafsdata"
    (tdir / "hafs").mkdir(parents=True)
    for n in ("quran.json.gz", "tajweed.rules.json.gz", "MANIFEST.json"):
        shutil.copyfile(DATA / "hafs" / n, tdir / "hafs" / n)
    (tdir / "sifat.json").write_bytes((DATA / "sifat.json").read_bytes())
    q2, r2, v2 = load_hafs_data(tdir)
    assert v2 == "wasl-4"
    assert q2 == q1 and r2 == r1


def test_full_pack_counts_and_mapping():
    ps = {}
    for rid in FULL:
        store = PackStore(rid)
        ps[rid] = store
        pack = store.pack
        assert len(pack["surahs"]) == 114
        total = 0
        for sk in sorted(pack["surahs"], key=int):
            ayahs = pack["surahs"][sk]["ayahs"]
            nums = sorted(int(k) for k in ayahs)
            assert nums == list(range(1, len(nums) + 1))
            total += len(nums)
            for ak, ad in ayahs.items():
                assert ad["text"]
                assert ad["hafs_ayahs"]
        assert total == RIWAYAT_REGISTRY[rid]["ayah_count"]
        for h in [(1, 1), (1, 4), (1, 7), (2, 2), (2, 125), (3, 75), (41, 44), (83, 14), (114, 1)]:
            if rid in ("duri_abu_amr", "susi") and h == (1, 1):
                assert store.riwayah_ayahs_for_hafs(*h) == []
            else:
                assert store.riwayah_ayahs_for_hafs(*h), (rid, h)
    assert len(ps["warsh"].riwayah_ayahs_for_hafs(1, 7)) == 2
    assert ps["bazzi"].riwayah_ayahs_for_hafs(1, 1) == [1]
    assert ps["shubah"].riwayah_ayahs_for_hafs(1, 4) == [4]
    assert ps["warsh"].hafs_ayahs(1, 1) == [1, 2]
    # helpers
    assert riwayah_ayahs_for_hafs("warsh", 2, 13) == [12]
    assert hafs_ayahs_for("warsh", 2, 12) == [13]
    assert riwayah_ayahs_for_hafs("hisham", 2, 13) == [13]
    assert hafs_ayahs_for("hisham", 2, 13) == [13]


def test_overlay_validity_and_differences():
    hafs_q, _, _ = load_hafs_data()
    for rid in OVERLAYS:
        ov = OverlayStore(rid, hafs_q)
        doc = ov.overlay
        assert doc["support_level"] == "overlay"
        assert doc["ayah_numbering"] == "hafs"
        assert doc["farsh_overlay_coverage"]["matched_base_positions"] == 2259
        eff = ov.effective_quran()
        assert len(eff) == 114
        for sk, ayat in eff.items():
            for ak, text in ayat.items():
                assert text
                assert not any(ch in text for ch in "۪ۣۭۢ۬۫ۜۖۗۘۚۛۙـ")
                for ch in text:
                    assert ch == " " or ch in EXTENDED_OK_CHARS, (rid, sk, ak, hex(ord(ch)))
        # every overlay differs from Hafs somewhere on key fixtures
        differs = False
        for s, a in [(1, 4), (2, 125), (3, 75), (41, 44), (52, 37), (67, 3), (83, 14), (33, 53), (9, 109), (90, 7)]:
            if ov.effective_ayah(s, a) != " ".join(t for _, t in __import__("tajweed_embeddings.riwayat.data", fromlist=["clean_base_ayah"]).clean_base_ayah(hafs_q[str(s)][str(a)])):
                differs = True
                break
        assert differs, rid
        # optional faces schema
        for f in doc.get("optional_faces", []):
            assert set(("rule", "faces", "default_face", "confidence", "source")) <= set(f)
        # ops targets validated against the base ayah tokens
        for op in doc.get("word_ops", []):
            assert op["old_tokens"] and op["new_tokens"]
            su, ay = int(op["sura"]), int(op["ayah"])
            raw_tokens = hafs_q[str(su)][str(ay)].split()
            start = int(op["start_token"])
            assert 0 <= start < len(raw_tokens), (rid, su, ay, start)
            clean = clean_base_ayah(hafs_q[str(su)][str(ay)])
            pos_by_orig = {orig: k for k, (orig, _) in enumerate(clean)}
            assert start in pos_by_orig, (rid, su, ay, start)
            k = pos_by_orig[start]
            actual = [w for _, w in clean[k : k + len(op["old_tokens"])]]
            assert actual == op["old_tokens"], (rid, su, ay, op["rule"], actual, op["old_tokens"])
        for op in doc.get("rule_ops", []):
            assert op["rule"] in EXTENDED_LAYOUT.rule_names
        # effective ayah must be canonical even for all fixture refs
        for s, a in [(1, 7), (2, 6), (2, 13), (2, 125), (3, 75), (10, 50), (12, 11), (20, 75), (24, 52), (39, 7), (99, 7)]:
            text = ov.effective_ayah(s, a)
            assert text and "  " not in text


EXTENDED_OK_CHARS = set(
    "ءأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىئٰٱۥۦ"
    "ًٌٍََُِّْٓ۠۟ "
)


def test_profiles_schema_and_provenance():
    doc = load_profiles()
    assert doc["schema"] == "tajweed-riwayat-profiles-1"
    assert len(doc["profiles"]) == 20
    sources = load_sources()
    assert sources["schema"] == "tajweed-riwayat-sources-1"
    assert sources["not_used"]["thetenqiraaat"]["used"] is False
    assert sources["not_used"]["quran_foundation_api"]["used"] is False
    notice = (RIWAYAT / "NOTICE.md").read_text(encoding="utf-8").lower()
    for needle in ("quranpedia", "cc by 4.0", "kfgqpc", "tanzil", "legal", "modification", "version"):
        assert needle in notice, needle
    for rid, prof in doc["profiles"].items():
        assert prof["id"] == rid
        assert prof["profile_version"] == "riwayat-profile-1"
        assert prof["layout"]["layout_version"] in ("hafs-legacy-1", "riwayat-extended-20")
        meta = prof["metadata"]
        assert meta["support_level"] == RIWAYAT_REGISTRY[rid]["support_level"]
        assert meta["citations"]
        assert meta["confidence"]["overall"] in ("high", "medium", "low")
        assert "limitations" in meta and meta["limitations"]
        assert "conflicts" in meta
        assert prof["supported_rules"]
        for r in prof["supported_rules"]:
            assert r in prof["rule_confidence"]
            assert prof["rule_confidence"][r] in ("high", "medium", "low", "deferred")
            assert prof["rule_citations"].get(r)
            assert prof["rule_confidence"][r] != "deferred"
        assert set(prof["madd_policy"]) == {
            "madd_munfasil", "madd_muttasil", "madd_badal", "madd_6", "madd_246", "silat"
        }
        assert "deferred_rules" in prof and prof["deferred_rules"]
        if RIWAYAT_REGISTRY[rid]["support_level"] == "overlay":
            assert prof["metadata"]["ayah_numbering"] == "hafs"
            assert prof["farsh_overlay_coverage"] is not None


def test_size_budget_and_no_raw_dumps():
    new_bytes = 0
    for base in (DATA / "hafs", RIWAYAT):
        for p in base.rglob("*"):
            if p.is_file():
                new_bytes += p.stat().st_size
    assert new_bytes < 8 * 1024 * 1024
    total = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total < 25 * 1024 * 1024
    # no raw dumps/unlicensed repos in repo tree (exclude .venv/.git/docs archive)
    names = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if rel.parts and rel.parts[0] in (".git", ".venv", "docs"):
            continue
        if p.is_file():
            names.append(p.name.lower())
    assert not any("thetenqiraaat" in n or "qiraat.json" in n for n in names)
    assert not (DATA / "qiraat").exists()


def test_offline_read_only_constructor_and_data_dir(tmp_path):
    # package read-only style: constructing all 20 must not write in package data
    before = sorted(str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file())
    for rid in RIWAYAT_REGISTRY:
        e = TajweedEmbedder(rid)
        emb = e.text_to_embedding(1, 1)
        assert len(emb) > 0
    after = sorted(str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file())
    assert before == after
    # data_dir override: copy minimal data tree and run Warsh from it
    od = tmp_path / "data_override"
    shutil.copytree(RIWAYAT, od / "riwayat")
    (od / "hafs").mkdir()
    for n in ("quran.json.gz", "tajweed.rules.json.gz", "MANIFEST.json"):
        shutil.copyfile(DATA / "hafs" / n, od / "hafs" / n)
    (od / "sifat.json").write_bytes((DATA / "sifat.json").read_bytes())
    e = TajweedEmbedder("warsh", data_dir=od)
    emb = e.text_to_embedding(2, 12)
    assert len(emb) > 0
    assert e.get_text(2, 12) == TajweedEmbedder("warsh").get_text(2, 12)
