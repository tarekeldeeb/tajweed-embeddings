"""Independent acceptance probes written by the verification tester.

These tests do not import the developer's riwayat test modules or fixture
helpers; they exercise the public API, data files and vectors directly.
Previously confirmed defects were promoted to normal assertions after their
fixes; later additions cover round-2 and Hafs-review follow-up fixes.
"""
from __future__ import annotations
# v3 port of legacy `test/test_riwayat_independent_acceptance.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.

import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pytest

import tajweed_embeddings as te
from tajweed_embeddings import (
    TajweedEmbedder,
    TajweedEmbedding,
    available_riwayat,
    get_riwayah_info,
    resolve_riwayah,
    UnknownRiwayahError,
    AmbiguousRiwayahError,
)
from tajweed_embeddings.riwayat.data import (
    PACKAGE_DATA_DIR,
    OverlayStore,
    PackStore,
    load_hafs_data,
    load_manifest,
    load_profiles,
    load_sources,
    validate_manifest,
)
from tajweed_embeddings.riwayat.layout import (
    EXTENDED_LAYOUT,
    LEGACY_LAYOUT,
    LAYOUT_V3,
    LAYOUT_VERSION_V3,
    LAYOUT_VERSION_EXTENDED,
    LAYOUT_VERSION_LEGACY,
    layout_for,
)
from tajweed_embeddings.riwayat.registry import QIRAAT_REGISTRY, RIWAYAT_REGISTRY

ALL = available_riwayat()
FULL_EXT = ["warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"]
OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]
NON_HAFS = FULL_EXT + OVERLAYS
EXPECTED_ORDER = [
    "qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi",
    "hisham", "ibn_dhakwan", "shubah", "hafs", "khalaf_an_hamza",
    "khallad", "abu_al_harith", "duri_kisai", "ibn_wardan",
    "ibn_jammaz", "ruways", "rawh", "ishaq", "idris",
]
FATHATAN = "\u064b"


@pytest.fixture(scope="module")
def E():
    return {rid: TajweedEmbedder(rid) for rid in ALL}


# ---------------------------------------------------------------------------
# Helpers (independent of developer test helpers)
# ---------------------------------------------------------------------------
def dec(e, vec):
    li = int(np.argmax(vec[: e.n_letters]))
    letter = e.index_to_letter[li]
    hs = vec[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
    state = e.index_to_haraka_state[int(np.argmax(hs))] if np.max(hs) > 0 else None
    flags = {e.rule_names[j] for j in np.nonzero(vec[e.idx_rule_start :])[0]}
    isti = int(round(vec[e.idx_sifat_start + 3]))
    p = vec[e.idx_pause_start : e.idx_pause_start + e.n_pause]
    pause = int(round(p[0])) + 2 * int(round(p[1])) + 4 * int(round(p[2]))
    return {"letter": letter, "state": state, "flags": flags, "isti": isti, "pause": pause}


def words_of(e, emb):
    out = []
    for wi, (a, b) in enumerate(emb.words):
        segs = [dec(e, emb.vectors[i]) for i in range(a, b + 1)]
        out.append({
            "wi": wi,
            "range": (a, b),
            "chars": "".join(s["letter"] for s in segs),
            "seg": segs,
            "states": [s["state"] for s in segs],
            "flags": [s["flags"] for s in segs],
            "isti": [s["isti"] for s in segs],
        })
    return out


def embed_hafs_ref(rid, s, h, E=None, count=None):
    e = E[rid] if E else TajweedEmbedder(rid)
    locs = e.riwayah_ayahs_for_hafs(s, h)
    if not locs:
        return None, [], e, []
    start = locs[0]
    cnt = (max(locs) - start + 1) if count is None else count
    emb = e.text_to_embedding(s, start, count=cnt)
    return emb, words_of(e, emb), e, locs


def wflag(w):
    out = set()
    for f in w["flags"]:
        out |= f
    return out


def find_words(ws, pred):
    return [w for w in ws if pred(w)]


def strip_marks(text):
    out = []
    for ch in text:
        if ch.isspace() or ch in "۪ۣۭۖۗۘۚۛۜۙۢ۬۫ـ":
            continue
        if ch in "ًٌٍََُِّْٰٓ۠۟ٔۦۧـ" or unicodedata.category(ch) == "Mn":
            continue
        if ch == "آ":
            ch = "ا"
        out.append(ch)
    return "".join(out)


def face_at_word(e, emb, idx):
    wi = emb.word_index_of(idx)
    a, b = emb.words[wi]
    chars = "".join(
        e.index_to_letter[int(np.argmax(emb.vectors[k][: e.n_letters]))]
        for k in range(a, b + 1)
    )
    return emb.vectors[idx], wi, a, b, chars


# ---------------------------------------------------------------------------
# A-series: registry, layout, metadata
# ---------------------------------------------------------------------------
def test_independent_registry_aliases_errors():
    assert available_riwayat() == EXPECTED_ORDER
    assert list(QIRAAT_REGISTRY) == [
        "nafi", "ibn_kathir", "abu_amr", "ibn_amir", "asim",
        "hamza", "kisai", "abu_jafar", "yaqub", "khalaf_al_ashir",
    ]
    for q, info in QIRAAT_REGISTRY.items():
        assert len(info["riwayat"]) == 2
        assert info["riwayat"] == [r for r in EXPECTED_ORDER if RIWAYAT_REGISTRY[r]["qiraah"] == q]
    assert sum(RIWAYAT_REGISTRY[r]["support_level"] == "full" for r in ALL) == 8
    assert sum(RIWAYAT_REGISTRY[r]["support_level"] == "overlay" for r in ALL) == 12
    assert [r for r in ALL if RIWAYAT_REGISTRY[r]["support_level"] == "full"] == [
        "qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah", "hafs"
    ]
    # Normalization variants / Arabic names / case / punctuation / diacritics
    cases = {
        " WA-RSH ": "warsh",
        "Khalaf'an Hamzah": "khalaf_an_hamza",
        "خَلَف عَن حَمْزَة": "khalaf_an_hamza",
        "ابـن ذكوان": "ibn_dhakwan",
        "شُعْبَة": "shubah",
        "قالون": "qalun",
        "QALOON": "qalun",
        "AL_DURI_AL_KISAI": "duri_kisai",
        "duri": "duri_abu_amr",
        "الدوري": "duri_abu_amr",
        "الدوري عن الكسائي": "duri_kisai",
    }
    for raw, expected in cases.items():
        assert resolve_riwayah(raw) == expected, raw
    # Plain khalaf and bare qira'ah ids are ambiguous, never silently picked
    with pytest.raises(AmbiguousRiwayahError) as ei:
        resolve_riwayah("khalaf")
    assert "khalaf_an_hamza" in str(ei.value) and "ishaq" in str(ei.value) and "idris" in str(ei.value)
    assert issubclass(AmbiguousRiwayahError, ValueError)
    for q in QIRAAT_REGISTRY:
        with pytest.raises(AmbiguousRiwayahError):
            resolve_riwayah(q)
    for bad in ("nope", "", "   "):
        with pytest.raises(UnknownRiwayahError) as ue:
            resolve_riwayah(bad)
        assert isinstance(ue.value, ValueError)
        assert all(rid in str(ue.value) for rid in EXPECTED_ORDER)
    # Aliases resolve identically to canonical embedding
    for alias, rid in [("ورش", "warsh"), ("khalaf_hamza", "khalaf_an_hamza"), ("ruwais", "ruways")]:
        e1, e2 = TajweedEmbedder(alias), TajweedEmbedder(rid)
        assert e1.riwayah == rid
        v1, v2 = e1.text_to_embedding(1, 1).vectors, e2.text_to_embedding(1, 1).vectors
        assert all(np.array_equal(a, b) for a, b in zip(v1, v2))
    # get_riwayah_info accepts aliases
    assert get_riwayah_info("ورش")["id"] == "warsh"
    # Registry fields and counts/conflicts
    required = [
        "id", "qiraah", "qiraah_id", "rawi", "display_name", "arabic", "aliases",
        "ayah_count", "ayah_numbering", "classical_ayah_count", "ayah_count_conflicts",
        "numbering_school", "tariq", "tariq_detail", "text_source", "license",
        "source_version", "support_level", "supported", "confidence", "limitations",
        "conflicts", "profile_version",
    ]
    for rid in ALL:
        reg = RIWAYAT_REGISTRY[rid]
        assert all(k in reg for k in required), rid
        assert reg["supported"] is True
        assert reg["tariq"] == "shatibiyyah"
        if reg["support_level"] == "overlay":
            assert reg["ayah_numbering"] == "hafs" and reg["ayah_count"] == 6236
            assert reg["limitations"]
        else:
            assert reg["ayah_numbering"] == ("hafs" if rid == "hafs" else "riwayah")
    assert RIWAYAT_REGISTRY["bazzi"]["ayah_count"] == 6220
    assert RIWAYAT_REGISTRY["duri_abu_amr"]["ayah_count"] == 6218
    assert RIWAYAT_REGISTRY["susi"]["classical_ayah_count"] == 6217
    assert RIWAYAT_REGISTRY["ibn_wardan"]["classical_ayah_count"] == 6217
    assert RIWAYAT_REGISTRY["ruways"]["classical_ayah_count"] == 6204
    assert RIWAYAT_REGISTRY["hisham"]["classical_ayah_count"] == 6226
    # Exports and layout helpers
    for name in te.__all__:
        assert hasattr(te, name)
    # v3 port: version bumped and every riwayat (including Hafs) compiles on
    # the unified 97-dim / 34-rule layout; the two legacy layouts remain
    # exported read-only for decoding old vectors.
    assert te.__version__ == "3.0.0"
    assert LAYOUT_VERSION_V3 == "riwayat-v3-97"
    assert LAYOUT_V3.embedding_dim == 97 and LAYOUT_V3.n_rules == 34
    assert all(layout_for(r) is LAYOUT_V3 for r in ALL)
    assert layout_for("hafs") is LAYOUT_V3
    assert LEGACY_LAYOUT.embedding_dim == 86 and EXTENDED_LAYOUT.embedding_dim == 97


def test_independent_layout_madd_policy_and_embedding_attrs(E):
    assert LAYOUT_VERSION_LEGACY == "hafs-legacy-1"
    assert LAYOUT_VERSION_EXTENDED == "riwayat-extended-20"
    assert LEGACY_LAYOUT.embedding_dim == 86 and LEGACY_LAYOUT.n_rules == 23
    assert EXTENDED_LAYOUT.embedding_dim == 97 and EXTENDED_LAYOUT.n_rules == 34
    assert list(EXTENDED_LAYOUT.rule_names[:23]) == list(LEGACY_LAYOUT.rule_names)
    assert list(EXTENDED_LAYOUT.rule_names[23:]) == [
        "madd_badal", "silat_mim_jam", "naql", "hamza_ibdal", "idghaam_kabeer",
        "taqlil", "lam_taghliz", "sakt", "ha_kinaya_sukun", "idkhal", "ha_kinaya_damma",
    ]
    h = E["hafs"]
    # v3 port: Hafs moved to the unified 97-dim / 34-rule layout (D-1..D-9).
    assert h.riwayah == "hafs" and h.qiraah == "asim" and h.layout_version == "riwayat-v3-97"
    assert h.embedding_dim == 97 and h.n_rules == 34
    assert h.n_letters == 41 and h.n_harakat == 13 and h.n_pause == 3 and h.n_sifat == 6
    # 1:1 is basmala-prefixed and has no optional faces; the three small-seen
    # faces (2:245, 7:69, 52:37) are declared on the profile.
    assert h.optional_faces(1, 1) == {}
    embh = h.text_to_embedding(1, 1)
    assert embh.optional_faces == {}
    assert len(h.riwayah_info["optional_faces"]) == 3
    table = {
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
    keys = ("madd_munfasil", "madd_muttasil", "madd_badal", "madd_6", "madd_246", "silat")
    for rid, row in table.items():
        e = E[rid]
        assert e.layout_version == "riwayat-v3-97"
        assert e.embedding_dim == 97
        assert e.n_rules == 34
        for key, expected in zip(keys, row):
            pol = e.madd_policy[key]
            assert list(pol["counts"]) == expected, (rid, key)
            assert pol["default"] in expected
            assert e.madd_count(key) == pol["default"]
            assert e.madd_count(key, pol["default"]) == pol["default"]
        with pytest.raises(ValueError):
            e.madd_count("ghunnah")
        with pytest.raises(ValueError):
            e.madd_count("madd_munfasil", 99)
        info = e.riwayah_info
        assert info["layout_version"] == e.layout_version
        assert info["support_level"] == RIWAYAT_REGISTRY[rid]["support_level"]
        assert info["madd_policy"] and info["supported_rules"] and info["rule_confidence"]
        assert info["citations"] and info["optional_faces"] is not None
        assert info["profile_version"] == "riwayat-profile-1"
        assert info["text_sha256"] or info.get("pack_sha256") or info.get("overlay_sha256")
    # TajweedEmbedding additive attributes and extend_segment offsetting
    v = np.zeros(97)
    a = TajweedEmbedding(
        [v], words=[(0, 0)], riwayah="warsh",
        layout_version="riwayat-v3-97", madd_policy={"x": {"counts": [1], "default": 1}},
        optional_faces={0: [{"rule": "x"}]}, rule_metadata={0: {"k": 1}},
    )
    b = TajweedEmbedding(
        [v.copy()], words=[(0, 0)], optional_faces={0: [{"rule": "y"}]},
        rule_metadata={0: {"k": 2}}, stop_variants={0: v.copy()},
    )
    a.extend_segment(b)
    assert a.words == [(0, 0), (1, 1)]
    assert a.riwayah == "warsh" and a.layout_version == "riwayat-v3-97"
    assert 1 in a.optional_faces and 1 in a.rule_metadata and 1 in a.stop_variants
    assert a.realize() is None or len(a.realize()) == 2
    # Every primary vector keeps optional_seen clear; optional faces are
    # exposed out-of-band (and via stop/face variants).
    for rid in ALL:
        emb = E[rid].text_to_embedding(1, 1)
        idx = E[rid].rule_to_index["optional_seen"]
        assert all(vec[E[rid].idx_rule_start + idx] == 0 for vec in emb.vectors)


# ---------------------------------------------------------------------------
# D-series: data, provenance, offline
# ---------------------------------------------------------------------------
def test_independent_manifest_sources_and_size():
    man = validate_manifest(True)
    assert man["format"] == "tajweed-riwayat-manifest-1" and man["version"] == "2.3.0"
    assert set(man["entries"]) == set(ALL)
    assert man["scholarly_review"]["status"] == "not_reviewed"
    assert man["q2_source"]["ayahs"] == 3456 and man["q2_source"]["surahs"] == 111
    assert man["q2_source"]["rawi_ayah_mentions"] == 116919
    assert man["q2_source"]["missing_surahs"] == [95, 103, 113]
    assert man["q2_source"]["not_bundled"] is True
    src = load_sources()
    assert src["not_used"]["thetenqiraaat"]["used"] is False
    assert src["not_used"]["quran_foundation_api"]["used"] is False
    assert "qiraat_dataset" in src and "quranpedia" in src
    notice = (PACKAGE_DATA_DIR / "riwayat" / "NOTICE.md").read_text(encoding="utf-8").lower()
    for needle in ("quranpedia", "2026-12-29", "https://quranpedia.net", "cc by 4.0",
                   "kfgqpc", "tanzil", "modification", "not_reviewed"):
        assert needle in notice, needle
    # Manifest hash fields match files
    for rid, entry in man["entries"].items():
        for key in ("id", "support_level", "source_url", "source_version", "license",
                    "ayah_count", "classical_ayah_count", "numbering_school",
                    "sura_count", "normalization_version", "rule_profile_version"):
            assert key in entry, (rid, key)
        if entry["support_level"] == "full" and rid != "hafs":
            fp = PACKAGE_DATA_DIR / "riwayat" / "packs" / f"{rid}.json.gz"
            assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["pack_sha256"]
            assert entry["raw_json_sha256"]
        if entry["support_level"] == "overlay":
            fp = PACKAGE_DATA_DIR / "riwayat" / "overlays" / f"{rid}.json"
            assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["overlay_sha256"]
            assert entry["overlay_source"] and entry["farsh_overlay_coverage"]
    # Hafs manifest + plain workspace hashes
    hman = json.loads((PACKAGE_DATA_DIR / "hafs" / "MANIFEST.json").read_text())
    assert hman["rules_data_version"] == "wasl-4"
    assert hman["counts"]["ayahs"] == 6236 and hman["counts"]["annotations"] == 105075
    for name, key in (("quran.json.gz", "quran"), ("tajweed.rules.json.gz", "rules")):
        raw = (PACKAGE_DATA_DIR / "hafs" / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hman[key]["gz_sha256"]
        assert hashlib.sha256(gzip.decompress(raw)).hexdigest() == hman[key]["json_sha256"]
    for rel, expected in (
        ("quran.json", "98986631e8072e79085d00398c36c251fc554798ede668b9e0110d55af1ed592"),
        ("tajweed.rules.json", "15c6ba7fe8298fe5ff91c772319aa1028b9da74de5a8fd7783c7171a5fed74af"),
    ):
        p = PACKAGE_DATA_DIR / rel
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
    # Size budgets (package-data matched files)
    new_files = []
    for sub in ("hafs", "riwayat"):
        new_files.extend(p for p in (PACKAGE_DATA_DIR / sub).rglob("*") if p.is_file())
    assert sum(p.stat().st_size for p in new_files) < 8 * 1024 * 1024
    total = sum(p.stat().st_size for p in PACKAGE_DATA_DIR.rglob("*") if p.is_file())
    assert total < 25 * 1024 * 1024
    # No raw dumps or unlicensed repos in tree (exclude docs archive / venv)
    root = Path(__file__).resolve().parents[2]
    forbidden = ("thetenqiraaat", "qiraat.json", "mushafs-", "qiraat-dataset")
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if rel.parts and rel.parts[0] in (".git", ".venv", "docs", "dist", "test"):
            continue
        if p.is_file():
            assert not any(f in p.name.lower() for f in forbidden), p


def test_independent_offline_readonly_and_determinism():
    tmp = Path(tempfile.mkdtemp(prefix="tj_indep_ro_"))
    data = tmp / "data"
    data.mkdir()
    shutil.copyfile(PACKAGE_DATA_DIR / "sifat.json", data / "sifat.json")
    (data / "hafs").mkdir()
    for n in ("quran.json.gz", "tajweed.rules.json.gz", "MANIFEST.json"):
        shutil.copyfile(PACKAGE_DATA_DIR / "hafs" / n, data / "hafs" / n)
    shutil.copytree(PACKAGE_DATA_DIR / "riwayat", data / "riwayat")
    for p in sorted(data.rglob("*"), reverse=True):
        os.chmod(p, 0o555 if p.is_dir() else 0o444)
    os.chmod(data, 0o555)
    calls = {"socket": 0, "subprocess": 0}
    orig_socket, orig_sub = socket.socket, subprocess.run

    def blocked_socket(*a, **k):
        calls["socket"] += 1
        raise RuntimeError("network blocked")

    def blocked_sub(*a, **k):
        calls["subprocess"] += 1
        raise RuntimeError("subprocess blocked")

    socket.socket = blocked_socket
    subprocess.run = blocked_sub
    try:
        for rid in ALL:
            e = TajweedEmbedder(rid, data_dir=data)
            emb = e.text_to_embedding(1, 1)
            assert len(emb) > 0
            la = e.riwayah_ayahs_for_hafs(2, 6)[0]
            assert len(e.text_to_embedding(2, la)) > 0
        e1 = TajweedEmbedder("hafs", data_dir=data)
        e2 = TajweedEmbedder("hafs", data_dir=data)
        a, b = e1.text_to_embedding(1, 7), e2.text_to_embedding(1, 7)
        assert all(np.array_equal(x, y) for x, y in zip(a.vectors, b.vectors))
        assert e1.get_text(2, 2) == TajweedEmbedder().get_text(2, 2)
        assert calls == {"socket": 0, "subprocess": 0}
    finally:
        socket.socket, subprocess.run = orig_socket, orig_sub
        for p in sorted(data.rglob("*"), reverse=True):
            try:
                os.chmod(p, 0o755 if p.is_dir() else 0o644)
            except OSError:
                pass
        os.chmod(data, 0o755)
        shutil.rmtree(tmp)


def test_independent_pack_and_overlay_integrity():
    hq, hr, version = load_hafs_data()
    assert version == "wasl-4" and len(hq) == 114 and sum(len(v) for v in hq.values()) == 6236
    assert isinstance(hr, list) and len(hr) == 6236
    expected_counts = {
        "warsh": 6214, "qalun": 6214, "bazzi": 6220, "qunbul": 6220,
        "duri_abu_amr": 6218, "susi": 6218, "shubah": 6236,
    }
    for rid, expected in expected_counts.items():
        st = PackStore(rid)
        pack = st.pack
        assert pack["format"] == "tajweed-riwayat-pack-1"
        assert pack["normalization_version"] == "riwayat-norm-2"
        assert len(pack["surahs"]) == 114 and pack["ayah_count"] == expected
        assert pack["basmala_in_ayah"] == (rid in ("bazzi", "qunbul", "shubah"))
        total = 0
        for sk, sd in pack["surahs"].items():
            nums = sorted(int(k) for k in sd["ayahs"])
            assert nums == list(range(1, len(nums) + 1))
            covered = set()
            for ak, ad in sd["ayahs"].items():
                assert ad["text"] and ad["hafs_ayahs"]
                covered.update(ad["hafs_ayahs"])
                assert all(1 <= h <= len(hq[sk]) for h in ad["hafs_ayahs"])
            missing = set(range(1, len(hq[sk]) + 1)) - covered
            if rid in ("duri_abu_amr", "susi") and sk == "1":
                missing.discard(1)
            assert not missing, (rid, sk, missing)
            total += len(sd["ayahs"])
        assert total == expected
        # reverse mapping consistency
        for sk in ("1", "2", "114"):
            for ak, ad in pack["surahs"][sk]["ayahs"].items():
                for h in ad["hafs_ayahs"]:
                    assert int(ak) in st.riwayah_ayahs_for_hafs(int(sk), h)
    # overlays: effective text cleanliness, op validity, coverage, differences
    for rid in OVERLAYS:
        ov = OverlayStore(rid, hq)
        doc = ov.overlay
        assert doc["support_level"] == "overlay" and doc["ayah_numbering"] == "hafs"
        assert doc["classical_ayah_count"] == RIWAYAT_REGISTRY[rid]["classical_ayah_count"]
        assert doc["numbering_school"] == RIWAYAT_REGISTRY[rid]["numbering_school"]
        assert doc["limitations"] and doc["deferred_rules"]
        cov = doc["farsh_overlay_coverage"]
        assert cov["qd1_farsh_positions"] == 2270
        assert cov["matched_base_positions"] == 2259
        assert cov["unmapped_or_placeholder_positions"] == 11
        assert cov["skipped_pause_span_positions"] == 4
        eff = ov.effective_quran()
        for sk, ayat in eff.items():
            for ak, text in ayat.items():
                assert text and "  " not in text
                assert not any(ch in text for ch in "۪ۣۭۢ۬۫ۜۖۗۘۚۛۙـ")
        for op in doc["word_ops"]:
            from tajweed_embeddings.riwayat.data import clean_base_ayah
            clean = dict(clean_base_ayah(hq[str(op["sura"])][str(op["ayah"])]))
            st = int(op["start_token"])
            for k, tok in enumerate(op["old_tokens"]):
                assert clean.get(st + k) == tok, (rid, op["sura"], op["ayah"], st)
            assert op["new_tokens"]
        for op in doc["rule_ops"]:
            assert op["rule"] in EXTENDED_LAYOUT.rule_names
            assert op["mode"] in ("set", "set_flag", "clear", "override_haraka", "add_shadda", "set_metadata")
        assert ov.effective_ayah(1, 4) != ""
        assert not any(ch in ov.effective_ayah(18, 1) for ch in "ۜ")
        assert "فِيهِۦ" not in ov.effective_ayah(25, 69)
        # each overlay genuinely differs from Hafs somewhere on key verses
        diffs = 0
        for s, a in [(1, 4), (2, 125), (3, 75), (41, 44), (52, 37), (67, 3), (83, 14), (33, 53), (9, 109), (90, 7)]:
            from tajweed_embeddings.riwayat.data import clean_base_ayah
            base = " ".join(t for _, t in clean_base_ayah(hq[str(s)][str(a)]))
            if ov.effective_ayah(s, a) != base:
                diffs += 1
        assert diffs >= 1, rid
        if rid == "ishaq":
            ishaq_faces = ov.optional_faces(7, 138)
            idris_faces = OverlayStore("idris", hq).optional_faces(7, 138)
            assert ishaq_faces and idris_faces
            assert json.dumps(ishaq_faces, sort_keys=True) != json.dumps(idris_faces, sort_keys=True)
    # profiles: citations resolve, confidence values, deferred honesty
    profs = load_profiles()["profiles"]
    assert set(profs) == set(ALL)
    for rid, p in profs.items():
        ids = {c["id"] for c in p["metadata"]["citations"]}
        for c in p["metadata"]["citations"]:
            assert c.get("source") and c.get("title") and c.get("url")
        for r in p["supported_rules"]:
            assert p["rule_confidence"][r] in ("high", "medium", "low")
            assert p["rule_citations"].get(r), (rid, r)
            assert any(cid in ids for cid in p["rule_citations"][r]), (rid, r)
        assert "full farsh parity" in " ".join(p["deferred_rules"]).lower()
        if rid != "hafs":
            dev = " ".join(p["deferred_rules"]).lower()
            for needle in ("waqf on hamza", "rawm", "ha al-sakt", "ha al-ta'nith"):
                assert needle in dev, (rid, needle)


# ---------------------------------------------------------------------------
# I-series invariants, round-trip, signatures
# ---------------------------------------------------------------------------
SAMPLE_REFS = [
    (1, 1), (1, 4), (1, 7), (2, 1), (2, 2), (2, 5), (2, 6), (2, 13),
    (2, 24), (2, 125), (2, 185), (2, 255), (3, 75), (3, 81), (4, 35),
    (7, 44), (9, 109), (10, 1), (11, 41), (17, 72), (18, 1), (19, 1),
    (20, 1), (20, 75), (24, 52), (25, 69), (27, 36), (33, 53), (36, 1),
    (36, 52), (39, 7), (41, 44), (43, 68), (52, 37), (67, 3), (68, 1),
    (75, 27), (83, 14), (90, 7), (99, 7), (114, 1), (112, 1), (113, 1),
]


def test_independent_invariants_and_roundtrip(E):
    for rid in ALL:
        e = E[rid]
        for s, a in SAMPLE_REFS:
            locs = e.riwayah_ayahs_for_hafs(s, a)
            if not locs:
                assert rid in ("duri_abu_amr", "susi") and (s, a) == (1, 1)
                continue
            la = locs[0]
            text = e.get_text(s, la)
            emb = e.text_to_embedding(s, la)
            assert len(emb) > 0
            # filtered count matches
            norm = e._normalize_text(text).replace("آ", "آ")
            exp = sum(1 for ch in norm if (e.char_aliases.get(ch, ch) if e.char_aliases.get(ch, ch) != "آ" else "ا") in e.letters)
            assert len(emb) == exp, (rid, s, a)
            # words contiguous
            prev = -1
            for x, y in emb.words:
                assert 0 <= x <= y < len(emb) and x == prev + 1
                prev = y
            assert prev == len(emb) - 1
            # vector slices
            for i, v in enumerate(emb.vectors):
                assert v.shape == (e.embedding_dim,) and np.isfinite(v).all()
                ls = v[: e.n_letters]
                assert ls.sum() == 1.0 and (ls == 1.0).sum() == 1
                letter = e.index_to_letter[int(np.argmax(ls))]
                hs = v[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
                assert set(np.unique(hs)) <= {0.0, 1.0} and hs.sum() <= 1.0
                ps = v[e.idx_pause_start : e.idx_pause_start + e.n_pause]
                assert set(np.unique(ps)) <= {0.0, 1.0}
                ss = v[e.idx_sifat_start : e.idx_sifat_start + e.n_sifat]
                assert set(np.unique(ss)) <= {0.0, 1.0}
                rs = v[e.idx_rule_start :]
                assert len(rs) == e.n_rules and set(np.unique(rs)) <= {0.0, 1.0}
                flags = {e.rule_names[j] for j in np.nonzero(rs)[0]}
                if rid != "hafs":
                    pc = int(round(ps[0])) + 2 * int(round(ps[1])) + 4 * int(round(ps[2]))
                    assert pc != 6
                    if "qalqalah" in flags:
                        assert letter in "قطبجد"
                    if "hamzat_wasl" in flags:
                        assert letter == "ٱ"
                    if "lam_shamsiyyah" in flags:
                        assert letter == "ل"
                    if "ghunnah" in flags or "ghunnah_tafkheem" in flags:
                        # v3 single-carrier model: tanween (the phonetic nūn
                        # sākinah) is carried by the letter bearing the
                        # fathatan/dammatan/kasratan mark itself.
                        hs_state = (
                            e.index_to_haraka_state[int(np.argmax(hs))]
                            if np.max(hs) > 0 else None
                        )
                        assert letter in "نم" or hs_state in ("fathatan", "dammatan", "kasratan"), (rid, s, a, i, letter, hs_state)
                    if "silat_mim_jam" in flags:
                        assert letter == "م"
                    if "naql" in flags:
                        assert rid == "warsh"
                    if "madd_badal" in flags:
                        assert rid == "warsh"
                    if "ha_kinaya_sukun" in flags or "ha_kinaya_damma" in flags:
                        assert letter == "ه"
                    assert "madd_246" not in flags
                assert emb.word_index_of(i) is not None
            # metadata/faces indices in range and schema
            for idx, val in emb.rule_metadata.items():
                assert 0 <= idx < len(emb) and isinstance(val, dict)
            for idx, entries in emb.optional_faces.items():
                assert 0 <= idx < len(emb)
                for ent in entries:
                    assert {"rule", "faces", "default_face", "confidence", "source"} <= set(ent)
                    assert ent["faces"] and ent["default_face"] in {f.get("name") for f in ent["faces"]}
                    for f in ent["faces"]:
                        for rk, rv in (f.get("flags") or {}).items():
                            assert rk in e.rule_to_index, (rid, s, a, rk)
                            assert rv in (0, 1, 0.0, 1.0)
            # text round-trip base letters
            rec = e.embedding_to_text(emb.vectors)
            assert strip_marks(rec) == strip_marks(text), (rid, s, a)
            # stop/start variants valid
            for var in (emb.stop_variants, emb.start_variants):
                for idx, vec in var.items():
                    assert 0 <= idx < len(emb) and vec.shape == (e.embedding_dim,)
                    assert np.isfinite(vec).all()
            realized = emb.realize(stop_words=[0])
            assert len(realized) == len(emb)


def test_independent_20x20_signature(E):
    refs = [(1, 1), (1, 4), (1, 7), (2, 2), (2, 6), (2, 13), (2, 125), (2, 255),
            (3, 75), (3, 81), (4, 35), (7, 44), (7, 138), (9, 109), (10, 1),
            (11, 41), (17, 72), (18, 1), (19, 1), (20, 1), (20, 75), (24, 52),
            (25, 69), (27, 36), (33, 53), (36, 1), (39, 7), (41, 44), (43, 68),
            (52, 37), (67, 3), (68, 1), (75, 27), (83, 14), (90, 7), (99, 7), (114, 1)]
    vec_sigs = {}
    full_sigs = {}
    for rid in ALL:
        e = E[rid]
        vs = []
        for s, a in refs:
            locs = e.riwayah_ayahs_for_hafs(s, a)
            if not locs:
                vs.append(())
                continue
            la = locs[0]
            emb = e.text_to_embedding(s, la)
            vs.append(tuple(
                tuple((x["letter"], x["state"], tuple(sorted(x["flags"])), x["isti"]) for x in w["seg"])
                for w in words_of(e, emb)
            ))
        faces = []
        for s, a in [(1, 7), (2, 6), (3, 75), (4, 18), (7, 111), (7, 138), (8, 59), (9, 109),
                     (17, 72), (22, 39), (24, 52), (24, 57), (39, 7), (43, 68), (52, 37), (75, 27)]:
            locs = e.riwayah_ayahs_for_hafs(s, a)
            faces.append(json.dumps(e.optional_faces(s, locs[0]), sort_keys=True, ensure_ascii=False) if locs else None)
        vec_sigs[rid] = tuple(vs)
        full_sigs[rid] = (
            repr(vec_sigs[rid]), tuple(faces), json.dumps(e.madd_policy, sort_keys=True),
            e.layout_version, e.riwayah_info["support_level"],
        )
    assert len({repr(v) for v in full_sigs.values()}) == 20
    for rid in ALL:
        if rid != "hafs":
            assert vec_sigs[rid] != vec_sigs["hafs"], rid
    # Ishaq/Idris may share base vectors only if khulf faces differ
    if vec_sigs["ishaq"] == vec_sigs["idris"]:
        assert full_sigs["ishaq"] != full_sigs["idris"]
    assert E["ishaq"].optional_faces(7, 138) != E["idris"].optional_faces(7, 138)
    assert E["ishaq"].optional_faces(8, 59) != E["idris"].optional_faces(8, 59)
    assert E["ishaq"].optional_faces(22, 39) != E["idris"].optional_faces(22, 39)
    assert E["ishaq"].optional_faces(24, 57) != E["idris"].optional_faces(24, 57)


# ---------------------------------------------------------------------------
# M-series independent checks (core / High gates)
# ---------------------------------------------------------------------------
def test_independent_m1_to_m7(E):
    # M1
    emb, ws, _, _ = embed_hafs_ref("warsh", 2, 9, E)
    w = find_words(ws, lambda w: "امنوا" in w["chars"])[0]
    alif = [x for x in w["seg"] if x["letter"] == "ا"][0]
    assert {"madd_badal", "madd_2"} <= alif["flags"]
    for rid in ALL:
        if rid == "warsh":
            continue
        _, ws2, _, _ = embed_hafs_ref(rid, 2, 9, E)
        assert not any("madd_badal" in f for w in ws2 for f in w["flags"])
    _, ws3, _, _ = embed_hafs_ref("warsh", 2, 185, E)
    assert not any("madd_badal" in f for w in ws3 for f in w["flags"])
    # M2
    for rid in ALL:
        emb, ws, e, _ = embed_hafs_ref(rid, 2, 13, E)
        w = find_words(ws, lambda w: w["chars"].startswith("كما"))[0]
        assert any("madd_munfasil" in s["flags"] and s["letter"] in "اىٰ" for s in w["seg"]), rid
        emb2, ws2, e2, _ = embed_hafs_ref(rid, 2, 5, E)
        w2 = find_words(ws2, lambda w: any("madd_muttasil" in s["flags"] for s in w["seg"]))[0]
        assert not any("madd_munfasil" in s["flags"] for s in w2["seg"])
        _, ws11, _, _ = embed_hafs_ref(rid, 1, 1, E)
        assert not any(f & {"madd_badal", "madd_munfasil", "madd_muttasil"} for w in ws11 for f in w["flags"])
    # Warsh stop 2:13 كما reverts munfasil -> madd_2
    emb, ws, e, _ = embed_hafs_ref("warsh", 2, 13, E)
    w = find_words(ws, lambda w: w["chars"].startswith("كما"))[0]
    i = w["range"][1]
    assert "madd_munfasil" not in dec(e, emb.stop_variants.get(i, emb.vectors[i]))["flags"]
    # M3
    groups_2 = {"bazzi", "qunbul", "ibn_wardan", "ibn_jammaz"}
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 1, 7, E)
        w = find_words(ws, lambda w: "عليهم" in w["chars"])[0]
        mim = [x for x in w["seg"] if x["letter"] == "م"][-1]
        if rid in groups_2:
            assert {"silat_mim_jam", "madd_2"} <= mim["flags"], rid
        elif rid == "qalun":
            assert "silat_mim_jam" in mim["flags"] and "madd_2" not in mim["flags"]
        else:
            assert "silat_mim_jam" not in mim["flags"], rid
        _, ws2, _, _ = embed_hafs_ref(rid, 2, 6, E)
        w2 = find_words(ws2, lambda w: "عليهم" in w["chars"])[0]
        mim2 = [x for x in w2["seg"] if x["letter"] == "م"][-1]
        if rid in groups_2:
            assert {"silat_mim_jam", "madd_2"} <= mim2["flags"]
        elif rid == "warsh":
            assert {"silat_mim_jam", "madd_munfasil"} <= mim2["flags"]
        elif rid == "qalun":
            assert "silat_mim_jam" in mim2["flags"]
        else:
            assert "silat_mim_jam" not in mim2["flags"], rid
        _, ws3, _, _ = embed_hafs_ref(rid, 2, 216, E)
        w3 = find_words(ws3, lambda w: "عليكم" in w["chars"])[0]
        assert "silat_mim_jam" not in [x for x in w3["seg"] if x["letter"] == "م"][-1]["flags"]
    # M4
    _, ws, _, _ = embed_hafs_ref("warsh", 23, 1, E)
    wq = find_words(ws, lambda w: w["chars"] == "قد")[0]
    wa = find_words(ws, lambda w: "فلح" in w["chars"])[0]
    assert wq["seg"][1]["state"] == "fatha" and "naql" in wq["seg"][1]["flags"]
    assert wa["seg"][0]["state"] is None and {"naql", "silent"} <= wa["seg"][0]["flags"]
    assert wa["range"][1] - wq["range"][0] + 1 == 6
    for rid in ALL:
        if rid == "warsh":
            continue
        _, wsx, _, _ = embed_hafs_ref(rid, 23, 1, E)
        assert not any("naql" in f for w in wsx for f in w["flags"])
    # M5
    for rid in ("warsh", "susi"):
        _, ws, _, _ = embed_hafs_ref(rid, 2, 3, E)
        w = find_words(ws, lambda w: "ومنون" in w["chars"] or "يومنون" in w["chars"])[0]
        waw = [x for x in w["seg"] if x["letter"] == "و"][0]
        assert {"hamza_ibdal", "madd_2"} <= waw["flags"] and waw["state"] == "madd"
    for rid in ("ibn_wardan", "ibn_jammaz"):
        for s, h, sub in ((2, 3, "يومنون"), (2, 14, "ستهزون"), (79, 41, "ماوى")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            assert any(sub in w["chars"] and any("hamza_ibdal" in f for f in w["flags"]) for w in ws), (rid, s, h)
    _, ws, _, _ = embed_hafs_ref("warsh", 79, 41, E)
    assert not any("hamza_ibdal" in f for w in ws for f in w["flags"])
    _, ws, _, _ = embed_hafs_ref("susi", 79, 41, E)
    assert any("hamza_ibdal" in f for w in ws for f in w["flags"])
    _, ws, _, _ = embed_hafs_ref("hafs", 2, 3, E)
    assert not any("hamza_ibdal" in f for w in ws for f in w["flags"])
    # M6 two-hamza flags on the second hamza, 2:6 and 41:44
    tashil_idkhal = {"qalun", "duri_abu_amr", "susi", "ibn_wardan", "ibn_jammaz"}
    tashil_only = {"bazzi", "qunbul", "ruways"}
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 2, 6, E)
        w = find_words(ws, lambda w: "نذر" in w["chars"])[0]
        ham2 = [x for i, x in enumerate(w["seg"]) if x["letter"] in ("ء", "أ", "إ", "ا")][1]
        if rid in tashil_idkhal:
            assert {"tas_heel", "idkhal"} <= ham2["flags"], rid
        elif rid in tashil_only:
            assert "tas_heel" in ham2["flags"] and "idkhal" not in ham2["flags"], rid
        elif rid == "hisham":
            assert "idkhal" in ham2["flags"] and "tas_heel" not in ham2["flags"]
        elif rid == "warsh":
            assert "hamza_ibdal" in ham2["flags"] and ham2["state"] == "madd"
        else:
            assert not ({"tas_heel", "idkhal", "hamza_ibdal"} & ham2["flags"]), rid
        _, ws, _, _ = embed_hafs_ref(rid, 41, 44, E)
        w = find_words(ws, lambda w: "عجم" in w["chars"])[-1]
        fl = {f for s in w["seg"] for f in s["flags"]}
        if rid in tashil_idkhal:
            assert {"tas_heel", "idkhal"} <= fl
        elif rid in tashil_only | {"ibn_dhakwan"}:
            assert "tas_heel" in fl and "idkhal" not in fl, rid
        elif rid == "warsh":
            assert "hamza_ibdal" in fl and "tas_heel" not in fl
        elif rid == "hisham":
            assert "tas_heel" not in fl and "idkhal" not in fl and len(w["chars"]) == 5
        elif rid == "hafs":
            assert "tas_heel" in fl
        else:
            assert "tas_heel" not in fl, rid
    # 2:13 two-word hamza
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 2, 13, E)
        hit = [w for w in ws if w["chars"] in ("ولا", "ألا")]
        assert hit, rid
        w = hit[0]
        if rid in ("qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi", "ibn_wardan", "ibn_jammaz", "ruways"):
            assert w["chars"] == "ولا" and "hamza_ibdal" in wflag(w), rid
        else:
            assert w["chars"] == "ألا" and "hamza_ibdal" not in wflag(w), rid
    # M7 four places / 83:14 / 75:27 / 36:52
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 83, 14, E)
        bal = find_words(ws, lambda w: w["chars"] == "بل")[0]
        raan = find_words(ws, lambda w: "ران" in w["chars"])[0]
        if rid == "hafs":
            assert "idghaam_no_ghunnah" not in wflag(bal)
        else:
            assert "idghaam_no_ghunnah" in bal["seg"][1]["flags"], rid
        expect_imala = rid in {"shubah", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"}
        assert any("imala" in f for f in raan["flags"]) == expect_imala, rid
        if rid != "hafs":
            _, ws2, _, _ = embed_hafs_ref(rid, 75, 27, E)
            man = find_words(ws2, lambda w: w["chars"] == "من")[0]
            assert "idghaam_no_ghunnah" in man["seg"][1]["flags"], rid
            for s, a in ((18, 1), (36, 52), (75, 27), (83, 14)):
                _, wsx, ex, _ = embed_hafs_ref(rid, s, a, E)
                assert not any("sakt" in f for w in wsx for f in w["flags"]), (rid, s, a)
                assert not any(int(round(v[ex.idx_pause_start])) == 6 for v in ex.text_to_embedding(s, ex.riwayah_ayahs_for_hafs(s, a)[0]).vectors), (rid, s, a)
    # Hafs legacy pause 6 attested at 75:27 and 83:14 (18:1/36:52 overwritten by legacy
    # ayah-end/second pause glyph behaviour, frozen by golden)
    for s, a in ((75, 27), (83, 14)):
        emb = E["hafs"].text_to_embedding(s, a)
        assert any(dec(E["hafs"], v)["pause"] == 6 for v in emb.vectors)


def test_independent_m8_to_m14(E):
    # M8 Susi examples that work
    for s, h, sub in ((2, 2, "فيه"), (2, 185, "شهر"), (2, 125, "إبرٰه")):
        emb, ws, e, _ = embed_hafs_ref("susi", s, h, E)
        w = find_words(ws, lambda w: sub in w["chars"])[0]
        assert "idghaam_kabeer" in wflag(w), (s, h)
    emb, ws, e, locs = embed_hafs_ref("susi", 1, 4, E)
    la = locs[0]
    emb = e.text_to_embedding(1, la - 1, count=2)
    ws = words_of(e, emb)
    rahim = find_words(ws, lambda w: "رحيم" in w["chars"])[0]
    malik = find_words(ws, lambda w: "ملك" in w["chars"])[0]
    assert rahim["seg"][-1]["state"] is None and "idghaam_kabeer" in rahim["seg"][-1]["flags"]
    assert malik["seg"][0]["state"].endswith("_shadda")
    stop_src = dec(e, emb.stop_variants[rahim["range"][1]])
    assert stop_src["state"] == "kasra" and "idghaam_kabeer" not in stop_src["flags"]
    start_tgt = dec(e, emb.start_variants[malik["range"][0]])
    assert not (start_tgt["state"] or "").endswith("_shadda")
    # 2:77 stop restores damma / start target drops shadda
    emb, ws, e, _ = embed_hafs_ref("susi", 2, 77, E)
    ya = find_words(ws, lambda w: "يعلم" in w["chars"] and "ون" not in w["chars"])[0]
    ma = ws[ya["wi"] + 1]
    assert dec(e, emb.stop_variants[ya["range"][1]])["state"] == "damma"
    assert not (dec(e, emb.start_variants[ma["range"][0]])["state"] or "").endswith("_shadda")
    for rid in ("duri_abu_amr", "hafs"):
        _, wsd, _, _ = embed_hafs_ref(rid, 2, 77, E)
        assert not any("idghaam_kabeer" in f for w in wsd for f in w["flags"])
    # M9 core table
    expected_1141 = {
        "warsh": "taqlil", "duri_abu_amr": "imala", "susi": "taqlil",
        "khalaf_an_hamza": "imala", "khallad": "imala", "abu_al_harith": "imala",
        "duri_kisai": "imala", "ishaq": "imala", "idris": "imala",
    }
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 11, 41, E)
        w = find_words(ws, lambda w: "مجر" in w["chars"])[0]
        fl = wflag(w)
        if rid == "hafs":
            assert "imala" in fl and "taqlil" not in fl
        elif rid in expected_1141:
            assert expected_1141[rid] in fl, rid
        else:
            assert "imala" not in fl and "taqlil" not in fl, rid
        _, ws2, _, _ = embed_hafs_ref(rid, 114, 1, E)
        w2 = find_words(ws2, lambda w: "ناس" in w["chars"])[0]
        fl2 = wflag(w2)
        if rid == "duri_abu_amr":
            assert "imala" in fl2
        else:
            assert "imala" not in fl2 and "taqlil" not in fl2, rid
        _, ws3, _, _ = embed_hafs_ref(rid, 17, 72, E)
        w3 = find_words(ws3, lambda w: "عم" in w["chars"])[0]
        fl3 = wflag(w3)
        if rid in ("shubah", "duri_abu_amr", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            assert "imala" in fl3, rid
        elif rid in ("warsh", "susi"):
            assert "taqlil" in fl3, rid
        else:
            assert "imala" not in fl3 and "taqlil" not in fl3, rid
        _, ws4, _, _ = embed_hafs_ref(rid, 2, 2, E)
        w4 = find_words(ws4, lambda w: "هد" in w["chars"])[0]
        fl4 = wflag(w4)
        if rid == "warsh":
            assert "taqlil" in fl4
        else:
            assert "taqlil" not in fl4 and "imala" not in fl4, rid
    # 33:53 إناه imala / taqlil groups
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 33, 53, E)
        hits = [w for w in ws if len(w["chars"]) <= 6 and "ه" in w["chars"] and "ن" in w["chars"]
                and any(ch in w["chars"] for ch in ("ى", "ٰ"))]
        assert hits, rid
        fl = wflag(hits[0])
        if rid in ("hisham", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            assert "imala" in fl, rid
        elif rid == "warsh":
            assert "taqlil" in fl
        else:
            assert "imala" not in fl and "taqlil" not in fl, rid
    # M10 Warsh sifat
    _, ws, _, _ = embed_hafs_ref("warsh", 4, 35, E)
    w = find_words(ws, lambda w: "خبير" in w["chars"])[0]
    assert [x for x in w["seg"] if x["letter"] == "ر"][-1]["isti"] == 0
    _, wsh, _, _ = embed_hafs_ref("hafs", 4, 35, E)
    assert [x for x in find_words(wsh, lambda w: "خبير" in w["chars"])[0]["seg"] if x["letter"] == "ر"][-1]["isti"] == 1
    _, ws, _, _ = embed_hafs_ref("warsh", 2, 124, E)
    w = find_words(ws, lambda w: "بر" in w["chars"] and "م" in w["chars"])[0]
    assert [x for x in w["seg"] if x["letter"] == "ر"][0]["isti"] == 1
    for s, h, sub, expect in ((2, 3, "صلو", True), (2, 125, "مصل", True), (108, 2, "فصل", False)):
        _, ws, _, _ = embed_hafs_ref("warsh", s, h, E)
        w = find_words(ws, lambda w: sub in w["chars"])[0]
        lam = [x for x in w["seg"] if x["letter"] == "ل"]
        has = any("lam_taghliz" in x["flags"] for x in lam)
        assert has == expect, (s, h)
    for rid in ALL:
        if rid == "warsh":
            continue
        _, ws, _, _ = embed_hafs_ref(rid, 2, 3, E)
        assert not any("lam_taghliz" in f for w in ws for f in w["flags"]), rid
    _, ws, _, _ = embed_hafs_ref("warsh", 52, 37, E)
    w = find_words(ws, lambda w: "صيطر" in w["chars"])[0]
    assert "ص" in w["chars"] and [x for x in w["seg"] if x["letter"] == "ر"][0]["isti"] == 0
    _, ws, _, _ = embed_hafs_ref("hafs", 52, 37, E)
    wh = find_words(ws, lambda w: "صيطر" in w["chars"] or "سيطر" in w["chars"])[0]
    assert "optional_seen" in wflag(wh) or "س" in wh["chars"]
    # M11 representative word groups
    expected_375 = {
        "shubah": "sukun", "duri_abu_amr": "sukun", "susi": "sukun",
        "khalaf_an_hamza": "sukun", "khallad": "sukun", "ibn_wardan": "sukun",
        "ibn_jammaz": "sukun", "qalun": "kasra", "hisham": "kasra",
        "ruways": "kasra", "rawh": "kasra", "abu_al_harith": "silah",
        "duri_kisai": "silah", "ibn_dhakwan": "silah", "ishaq": "silah",
        "idris": "silah", "warsh": "silah", "bazzi": "silah", "qunbul": "silah",
    }
    for rid in ALL:
        if rid == "hafs":
            continue
        _, ws, _, _ = embed_hafs_ref(rid, 3, 75, E)
        w = find_words(ws, lambda w: ("ود" in w["chars"] or "ؤد" in w["chars"]) and "ه" in w["chars"])[0]
        h = [x for x in w["seg"] if x["letter"] == "ه"][-1]
        has_glyph = any(x["letter"] in ("ۥ", "ۦ") for x in w["seg"])
        if expected_375[rid] == "sukun":
            assert h["state"] == "sukun" and not has_glyph and "ha_kinaya_sukun" in h["flags"], rid
        elif expected_375[rid] == "kasra":
            assert h["state"] == "kasra" and not has_glyph, rid
        else:
            assert has_glyph, rid
        _, ws, _, _ = embed_hafs_ref(rid, 25, 69, E)
        w = find_words(ws, lambda w: "فيه" in w["chars"])[0]
        assert any(x["letter"] in ("ۥ", "ۦ") for x in w["seg"]) == (rid in ("bazzi", "qunbul", "hafs")), rid
    # 24:52 / 39:7 / 7:111 key groups
    for rid, hstate, glyph in (
        ("ibn_wardan", "sukun", False), ("ibn_jammaz", "kasra", True),
        ("khallad", "sukun", False), ("khalaf_an_hamza", "kasra", True),
        ("duri_abu_amr", "sukun", False), ("susi", "sukun", False),
        ("ibn_dhakwan", "kasra", True), ("bazzi", "kasra", True),
    ):
        _, ws, _, _ = embed_hafs_ref(rid, 24, 52, E)
        w = find_words(ws, lambda w: "تق" in w["chars"])[0]
        h = [x for x in w["seg"] if x["letter"] == "ه"][-1]
        assert h["state"] == hstate
        assert any(x["letter"] in ("ۥ", "ۦ") for x in w["seg"]) == glyph, rid
    # M12 idgham sets
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 3, 81, E)
        w = find_words(ws, lambda w: "خذتم" in w["chars"])[0]
        has = any("idghaam_mutajanisayn" in f for f in w["flags"])
        # v3 Hafs profile enables dhal_ta (classical Hafs ذْ→ت idghām);
        # bazzi/qunbul/ruways disable it.
        assert has == (rid not in ("ruways", "bazzi", "qunbul")), rid
        _, ws, _, _ = embed_hafs_ref(rid, 68, 1, E)
        w = find_words(ws, lambda w: w["chars"] == "ن")[0]
        fl = w["seg"][0]["flags"]
        if rid in ("shubah", "hisham", "ibn_dhakwan", "abu_al_harith", "duri_kisai", "ruways", "rawh", "ishaq", "idris", "warsh"):
            assert "idghaam_ghunnah" in fl, rid
        elif rid in ("ibn_wardan", "ibn_jammaz"):
            assert "sakt" in fl and "idghaam_ghunnah" not in fl, rid
        else:
            assert "idghaam_ghunnah" not in fl, rid
        _, ws, _, _ = embed_hafs_ref(rid, 67, 3, E)
        hal = find_words(ws, lambda w: w["chars"] == "هل")[0]
        has = "idghaam_mutaqaribayn" in hal["seg"][1]["flags"]
        assert has == (rid in ("duri_abu_amr", "susi", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "hisham")), rid
        _, ws, _, _ = embed_hafs_ref(rid, 36, 1, E)
        w = find_words(ws, lambda w: w["chars"] == "يس")[0]
        fl = wflag(w)
        if rid in ("warsh", "shubah", "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ruways", "rawh", "ishaq", "idris"):
            assert "idghaam_mutaqaribayn" in fl, rid
        elif rid in ("ibn_wardan", "ibn_jammaz"):
            assert "sakt" in fl
        else:
            assert "idghaam_mutaqaribayn" not in fl, rid
        _, ws, _, _ = embed_hafs_ref(rid, 2, 125, E)
        w = find_words(ws, lambda w: w["chars"] in ("وإذ", "واذ"))[0]
        has = "idghaam_mutaqaribayn" in wflag(w)
        assert has == (rid in ("duri_abu_amr", "susi", "hisham")), rid
    # M13 farsh + splits
    malik = {"shubah", "hafs", "abu_al_harith", "duri_kisai", "ruways", "rawh", "ishaq", "idris"}
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 1, 4, E)
        w = find_words(ws, lambda w: "لك" in w["chars"] and "م" in w["chars"])[0]
        assert ("ٰ" in w["chars"]) == (rid in malik), rid
        _, ws, _, _ = embed_hafs_ref(rid, 2, 125, E)
        w = find_words(ws, lambda w: "تخذ" in w["chars"])[0]
        kh = [x for x in w["seg"] if x["letter"] == "خ"][0]
        assert kh["state"] == ("fatha" if rid in ("qalun", "warsh", "hisham", "ibn_dhakwan") else "kasra"), rid
        allchars = "".join(w["chars"] for w in ws)
        assert ("برٰها" in allchars) == (rid in ("hisham", "ibn_dhakwan")), (rid, allchars)
    # M14 golden / legacy layout checked by golden test; here basic constants
    assert E["hafs"].rule_names == list(LAYOUT_V3.rule_names)
    assert E["hafs"].embedding_dim == 97 and E["hafs"].n_rules == 34


def test_independent_m15_to_m30(E):
    # M15 already covered; M16/M17 Abu Ja'far
    for rid in ("ibn_wardan", "ibn_jammaz"):
        for s, h, sub, target in ((10, 15, "قر", "غ"), (11, 103, "لمن", "خ"), (20, 100, "زر", "خ")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            ws_ = find_words(ws, lambda w: sub in w["chars"])
            assert ws_, (rid, s, h)
            hit = [x for w in ws_ for x in w["seg"] if "ikhfa" in x["flags"]]
            assert hit, (rid, s, h)
        for s, h, sub in ((4, 135, "يكن"), (17, 51, "نغض"), (5, 3, "خنق")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            assert not any("ikhfa" in f for w in find_words(ws, lambda w: sub in w["chars"]) for f in w["flags"]), (rid, s, h)
    for rid in ALL:
        if rid in ("ibn_wardan", "ibn_jammaz"):
            continue
        for s, h, sub in ((10, 15, "قر"), (11, 103, "لمن"), (20, 100, "زر")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            assert not any("ikhfa" in f for w in find_words(ws, lambda w: sub in w["chars"]) for f in w["flags"]), (rid, s, h)
    # M18 Abu Ja'far muqattaat sakt (excluding 42:2 defect)
    for rid in ("ibn_wardan", "ibn_jammaz"):
        for s, a, n in ((2, 1, 3), (10, 1, 3), (19, 1, 5), (20, 1, 2), (36, 1, 2), (68, 1, 1)):
            emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
            muq = [w for w in ws if w["chars"] in ("الم", "الر", "كهيعص", "طه", "يس", "ن")]
            assert muq and len(muq[0]["chars"]) == n, (rid, s, a)
            for idx, ch in enumerate(muq[0]["chars"]):
                seg = muq[0]["seg"][idx]
                # v3 D-4 canonical muqattaat madd classes: standalone alif ->
                # none, {ح,ي,ط,ه,ر} -> madd_2, other letters -> madd_6; Abu
                # Ja'far additionally carries sakt on every muqattaat letter.
                assert "sakt" in seg["flags"], (rid, s, a, seg)
                if seg["letter"] in set("اأإآ"):
                    expected_madd = set()
                elif seg["letter"] in set("حيطهر"):
                    expected_madd = {"madd_2"}
                else:
                    expected_madd = {"madd_6"}
                assert ({"madd_2", "madd_6"} & seg["flags"]) == expected_madd, (rid, s, a, seg)
                assert emb.rule_metadata[muq[0]["range"][0] + idx]["sakt_kind"] == "muqattaat"
        for s, a in ((1, 1), (2, 6)):
            _, ws, _, _ = embed_hafs_ref(rid, s, a, E)
            assert not any("sakt" in f for w in ws for f in w["flags"])
    # M19 Abu Ja'far / Warsh / Susi ibdal + exceptions + negatives
    for rid in ("ibn_wardan", "ibn_jammaz"):
        for s, h, sub in ((2, 3, "يومنون"), (2, 14, "ستهزون"), (7, 44, "موذن"), (16, 33, "تاتي")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            assert any(sub in w["chars"] and any("hamza_ibdal" in f for f in w["flags"]) for w in ws), (rid, s, h)
        for s, h, sub in ((2, 33, "نب"), (54, 28, "نب")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            assert not any("hamza_ibdal" in f for w in find_words(ws, lambda w: sub in w["chars"] and "ه" in w["chars"]) for f in w["flags"]), (rid, s, h)
    for rid in ("warsh", "susi"):
        _, ws, _, _ = embed_hafs_ref(rid, 16, 33, E)
        assert any("hamza_ibdal" in f for w in ws for f in w["flags"])
    for rid in ALL:
        if rid in ("warsh", "susi", "ibn_wardan", "ibn_jammaz"):
            continue
        _, ws, _, _ = embed_hafs_ref(rid, 2, 3, E)
        assert not any("hamza_ibdal" in f for w in ws for f in w["flags"]), rid
    # M20 Abu Ja'far rawi splits (24:52, 39:7, 7:111, 20:75, 3:91, 4:18)
    for rid in ("ibn_wardan", "ibn_jammaz"):
        _, ws, _, _ = embed_hafs_ref(rid, 39, 7, E)
        w = find_words(ws, lambda w: "رضه" in w["chars"])[0]
        h = [x for x in w["seg"] if x["letter"] == "ه"][-1]
        assert h["state"] == ("damma" if rid == "ibn_wardan" else "sukun"), (rid, h)
        _, ws, _, _ = embed_hafs_ref(rid, 7, 111, E)
        w = find_words(ws, lambda w: "رج" in w["chars"])[0]
        assert any(x["letter"] in ("ۥ", "ۦ") for x in w["seg"]) == (rid == "ibn_jammaz")
        _, ws, _, _ = embed_hafs_ref(rid, 20, 75, E)
        w = find_words(ws, lambda w: "ي" in w["chars"] and "ت" in w["chars"] and "ه" in w["chars"])[0]
        fl = wflag(w)
        assert "hamza_ibdal" in fl and any(x["letter"] in ("ۥ", "ۦ") for x in w["seg"]), rid
    for rid, exp in (("ibn_wardan", "م ل"), ("ibn_jammaz", "م ل ء")):
        _, ws, _, _ = embed_hafs_ref(rid, 3, 91, E)
        w = find_words(ws, lambda w: "مل" in w["chars"])[0]
        assert w["chars"] == exp.replace(" ", ""), (rid, w["chars"])
    # M21 Khalaf/Khallad sakt
    for s, a, sub in ((2, 6, "عليهم"), (10, 50, "رءي")):
        emb, ws, e, _ = embed_hafs_ref("khalaf_an_hamza", s, a, E)
        hits = [w for w in find_words(ws, lambda w: sub in w["chars"]) if "sakt" in wflag(w)]
        assert hits, (s, a)
        _, wsk, _, _ = embed_hafs_ref("khallad", s, a, E)
        assert not any("sakt" in f for w in wsk for f in w["flags"])
    for rid, expect_sakt in (("khalaf_an_hamza", True), ("khallad", True)):
        for s, a in ((10, 51), (12, 51)):
            emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
            hits = [(w, i) for w in ws for i, x in enumerate(w["seg"]) if "sakt" in x["flags"]]
            assert bool(hits) == expect_sakt
            for w, i in hits:
                assert emb.rule_metadata[w["range"][0] + i]["sakt_kind"] == "al"
    emb, ws, e, _ = embed_hafs_ref("khallad", 10, 51, E)
    assert any("sakt" in f for w in ws for f in w["flags"])
    # M22 Khalaf no-ghunnah before w/y (all matching idgham metadata in four refs)
    for s, h in ((2, 125, ), (3, 75,), (41, 44,), (14, 19,)):
        for rid in ALL:
            if rid == "hafs":
                continue  # legacy Hafs has no rule_metadata; golden covers its flags
            emb, ws, e, _ = embed_hafs_ref(rid, s, h, E)
            hits = []
            for w in ws:
                for idx, x in enumerate(w["seg"]):
                    md = emb.rule_metadata.get(w["range"][0] + idx, {})
                    if md.get("idgham_target") in ("و", "ي") and ({"idghaam_no_ghunnah", "idghaam_ghunnah"} & x["flags"]):
                        hits.append((x["flags"], md["idgham_target"]))
            assert hits, (rid, s, h)
            if rid == "khalaf_an_hamza":
                assert all("idghaam_no_ghunnah" in f for f, t in hits), (s, h, hits)
                assert not any("idghaam_ghunnah" in f for f, t in hits), (s, h)
            elif rid != "hafs":
                assert any("idghaam_ghunnah" in f for f, t in hits), (rid, s, h)
    # M23 muqattaat core table
    # 10:1 -> 11 rawis imala/taqlil (Warsh taqlil, Susi taqlil raw, Duri/others imala)
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 10, 1, E)
        w = find_words(ws, lambda w: w["chars"] in ("الر", "ألر"))[0]
        fl = wflag(w)
        if rid in ("warsh", "susi"):
            assert "taqlil" in fl, rid
        elif rid in ("duri_abu_amr", "hisham", "ibn_dhakwan", "shubah", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            assert "imala" in fl, rid
        else:
            assert "imala" not in fl and "taqlil" not in fl, rid
    # M24 Kisa'i specifics
    for rid in ("abu_al_harith", "duri_kisai"):
        _, ws, _, _ = embed_hafs_ref(rid, 10, 50, E)
        w = find_words(ws, lambda w: "ريتم" in w["chars"] or "رءيتم" in w["chars"])[0]
        assert "ء" not in w["chars"]
        _, ws, _, _ = embed_hafs_ref(rid, 7, 44, E)
        w = find_words(ws, lambda w: w["chars"] == "نعم")[0]
        assert w["seg"][1]["state"] == "kasra"
        _, ws, _, _ = embed_hafs_ref(rid, 52, 37, E)
        w = find_words(ws, lambda w: "صيطر" in w["chars"])[0]
        assert "ص" in w["chars"] and [x for x in w["seg"] if x["letter"] == "ر"][0]["isti"] == 1
        _, ws, _, _ = embed_hafs_ref(rid, 9, 109, E)
        w = find_words(ws, lambda w: "هار" in w["chars"])[0]
        assert "imala" in wflag(w)
        _, ws, _, _ = embed_hafs_ref(rid, 67, 3, E)
        tr = [w for w in ws if "تر" in w["chars"]]
        assert any("imala" in f for w in tr for f in w["flags"])
        _, ws, _, _ = embed_hafs_ref(rid, 83, 14, E)
        raan = find_words(ws, lambda w: "ران" in w["chars"])[0]
        assert "imala" in wflag(raan)
    _, ws, _, _ = embed_hafs_ref("abu_al_harith", 2, 85, E)
    assert any("idghaam_mutaqaribayn" in f for w in find_words(ws, lambda w: "فعل" in w["chars"]) for f in w["flags"])
    _, ws, _, _ = embed_hafs_ref("duri_kisai", 2, 85, E)
    assert not any("idghaam_mutaqaribayn" in f for w in find_words(ws, lambda w: "فعل" in w["chars"]) for f in w["flags"])
    for rid, expect in (("duri_kisai", True), ("abu_al_harith", False)):
        _, ws, _, _ = embed_hafs_ref(rid, 2, 24, E)
        w = find_words(ws, lambda w: "كٰفر" in w["chars"] or "كافر" in w["chars"])[0]
        assert ("imala" in wflag(w)) == expect
    # M25 Khalaf al-Ashir core
    for rid in ("ishaq", "idris"):
        for s, h, sub in ((11, 41, "مجر"), (17, 72, "عم"), (83, 14, "ران"), (67, 3, "تر")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            w = [w for w in ws if sub in w["chars"]][0]
            assert "imala" in wflag(w), (rid, s, h)
        _, ws, _, _ = embed_hafs_ref(rid, 52, 37, E)
        w = find_words(ws, lambda w: "صيطر" in w["chars"])[0]
        assert "ص" in w["chars"] and [x for x in w["seg"] if x["letter"] == "ر"][0]["isti"] == 1
        _, ws, _, _ = embed_hafs_ref(rid, 41, 44, E)
        w = find_words(ws, lambda w: "عجم" in w["chars"])[-1]
        assert not ({"tas_heel", "idkhal"} & wflag(w))
        _, ws, _, _ = embed_hafs_ref(rid, 68, 1, E)
        assert "idghaam_ghunnah" in find_words(ws, lambda w: w["chars"] == "ن")[0]["seg"][0]["flags"]
        _, ws, _, _ = embed_hafs_ref(rid, 3, 81, E)
        assert any("idghaam_mutajanisayn" in f for w in ws for f in w["flags"])
        _, ws, _, _ = embed_hafs_ref(rid, 3, 75, E)
        w = find_words(ws, lambda w: "د" in w["chars"] and "ه" in w["chars"])[0]
        assert any(x["letter"] in ("ۥ", "ۦ") for x in w["seg"])
        for s, a in ((2, 6), (10, 51)):
            _, ws, _, _ = embed_hafs_ref(rid, s, a, E)
            assert not any("sakt" in f for w in ws for f in w["flags"])
        _, ws, _, _ = embed_hafs_ref(rid, 1, 7, E)
        assert not any("ishmam" in f for w in ws for f in w["flags"])
    # M26 Ya'qub core
    for rid, expected_sad in (("ruways", "س"), ("rawh", "ص")):
        emb, ws, e, _ = embed_hafs_ref(rid, 1, 7, E)
        w = find_words(ws, lambda w: "ر" in w["chars"] and "ط" in w["chars"])[0]
        assert w["seg"][0]["letter"] == expected_sad, rid
        for s, a, sub in ((1, 7, "عليهم"), (2, 6, "عليهم"), (10, 9, "يهديهم"), (41, 44, "عليهم")):
            emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
            w = find_words(ws, lambda w: sub in w["chars"])[0]
            h = [x for x in w["seg"] if x["letter"] == "ه"][-1]
            assert "ha_kinaya_damma" in h["flags"] and h["state"] == "damma", (rid, s, a)
        _, ws, _, _ = embed_hafs_ref(rid, 8, 16, E)
        assert not any("ha_kinaya_damma" in f for w in ws for f in w["flags"])
        emb, ws, e, _ = embed_hafs_ref(rid, 2, 6, E)
        w = find_words(ws, lambda w: "نذر" in w["chars"])[0]
        assert any("tas_heel" in f for f in w["flags"]) == (rid == "ruways")
        emb, ws, e, _ = embed_hafs_ref(rid, 2, 13, E)
        w = [w for w in ws if w["chars"] in ("ولا", "ألا")][0]
        assert (w["chars"] == "ولا") == (rid == "ruways")
        emb, ws, e, _ = embed_hafs_ref(rid, 75, 27, E)
        w = find_words(ws, lambda w: "قيل" in w["chars"])[0]
        assert any("ishmam" in f for f in w["flags"]) == (rid == "ruways")
        _, ws, _, _ = embed_hafs_ref(rid, 3, 81, E)
        assert any("idghaam_mutajanisayn" in f for w in ws for f in w["flags"]) == (rid == "rawh")
        _, ws, _, _ = embed_hafs_ref(rid, 43, 68, E)
        assert ws[0]["chars"].endswith("ي") == (rid == "ruways")
        _, ws, _, _ = embed_hafs_ref(rid, 90, 7, E)
        w = find_words(ws, lambda w: "حسب" in w["chars"])[0]
        assert "س" in w["chars"] and w["seg"][3]["state"] == "kasra"
        _, ws, _, _ = embed_hafs_ref(rid, 5, 53, E)
        w = find_words(ws, lambda w: "قول" in w["chars"])[0]
        assert w["states"][-1] == "fatha"
        _, ws, _, _ = embed_hafs_ref(rid, 25, 69, E)
        w = find_words(ws, lambda w: "ضعف" in w["chars"])[0]
        assert any(x["state"] == "fatha_shadda" for x in w["seg"])
    # M29 muqattaat imala core (19/20/36)
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 19, 1, E)
        w = find_words(ws, lambda w: w["chars"] == "كهيعص")[0]
        notes = {ch: wflag({"flags": [w["seg"][i]["flags"]], "seg": [w["seg"][i]]})
                 for i, ch in enumerate(w["chars"])}
        if rid in ("duri_abu_amr", "susi", "warsh"):
            assert "taqlil" in notes["ه"] or "imala" in notes["ه"], rid
        if rid in ("shubah", "abu_al_harith", "duri_kisai"):
            assert "imala" in notes["ه"] and "imala" in notes["ي"], rid
        if rid in ("khalaf_an_hamza", "khallad", "hisham", "ibn_dhakwan", "ishaq", "idris"):
            assert "imala" in notes["ي"] and "imala" not in notes["ه"], rid
        if rid in ("ibn_wardan", "ibn_jammaz"):
            assert all("sakt" in wflag({"flags": [x["flags"]], "seg": [x]}) for x in w["seg"])
    # M30 farsh batch (working splits)
    for rid, expected in (
        ("ibn_wardan", "مِلُ"), ("ibn_jammaz", "مِلْءُ"),
    ):
        _, ws, _, _ = embed_hafs_ref(rid, 3, 91, E)
        assert find_words(ws, lambda w: "مل" in w["chars"])[0]["chars"] == "مل" + ("ء" if rid == "ibn_jammaz" else "")
    for rid in ("ibn_wardan", "ibn_jammaz"):
        _, ws, _, _ = embed_hafs_ref(rid, 5, 53, E)
        w = find_words(ws, lambda w: "قول" in w["chars"])[0]
        assert w["chars"].startswith("ي") and "و" not in w["chars"][:2], (rid, w["chars"])
    for rid in ("ruways", "rawh"):
        _, ws, _, _ = embed_hafs_ref(rid, 5, 53, E)
        w = find_words(ws, lambda w: "قول" in w["chars"])[0]
        assert w["states"][-1] == "fatha"
    for rid in ("ishaq", "idris"):
        _, ws, _, _ = embed_hafs_ref(rid, 7, 138, E)
        assert find_words(ws, lambda w: "عكف" in w["chars"])[0]["states"][2] == "kasra"
        _, ws, _, _ = embed_hafs_ref(rid, 8, 59, E)
        assert find_words(ws, lambda w: "حسب" in w["chars"])[0]["chars"].startswith("ت")
        _, ws, _, _ = embed_hafs_ref(rid, 24, 57, E)
        assert find_words(ws, lambda w: "حسب" in w["chars"])[0]["chars"].startswith("ت")
    for rid in ALL:
        _, ws, _, _ = embed_hafs_ref(rid, 2, 184, E)
        f = find_words(ws, lambda w: "فدي" in w["chars"])[0]
        assert (f["states"][-1] == "damma") == (rid in ("qalun", "warsh", "ibn_dhakwan", "ibn_wardan", "ibn_jammaz")), rid
        ph = find_words(ws, lambda w: "طع" in w["chars"])[0]
        assert (ph["states"][-1] == "kasra") == (rid in ("qalun", "warsh", "ibn_dhakwan", "ibn_wardan", "ibn_jammaz")), rid
        plural = find_words(ws, lambda w: "س" in w["chars"] and "ك" in w["chars"] and "ي" in w["chars"] and "ن" in w["chars"])
        has_plural = any(("مَسَٰكِينَ" in w["chars"] or "مساكين" in w["chars"] or "مسٰكين" in w["chars"]) for w in plural)
        assert has_plural == (rid in ("qalun", "warsh", "hisham", "ibn_dhakwan", "ibn_wardan", "ibn_jammaz")), (rid, [w["chars"] for w in plural])
        _, ws, _, _ = embed_hafs_ref(rid, 2, 185, E)
        y = find_words(ws, lambda w: "يسر" in w["chars"])[0]
        assert (y["states"][3] == "damma") == (rid in ("ibn_wardan", "ibn_jammaz")), (rid, y["states"])
        _, ws, _, _ = embed_hafs_ref(rid, 33, 53, E)
        b = find_words(ws, lambda w: "بي" in w["chars"] and "ت" in w["chars"] and len(w["chars"]) <= 5)[0]
        assert (b["states"][0] == "kasra") == (rid not in ("warsh", "duri_abu_amr", "susi", "hafs", "ibn_wardan", "ibn_jammaz", "ruways", "rawh")), (rid, b["states"])
        _, ws, _, _ = embed_hafs_ref(rid, 9, 109, E)
        g = find_words(ws, lambda w: "جرف" in w["chars"])[0]
        if rid not in ("hisham",):
            assert (g["states"][1] == "sukun") == (rid in ("ibn_dhakwan", "shubah", "khalaf_an_hamza", "khallad", "ishaq", "idris")), (rid, g["states"])
        _, ws, _, _ = embed_hafs_ref(rid, 114, 1, E)
        w = find_words(ws, lambda w: "ناس" in w["chars"])[0]
        assert ("imala" in wflag(w)) == (rid == "duri_abu_amr"), rid


# ---------------------------------------------------------------------------
# S-series secondary high gates
# ---------------------------------------------------------------------------
def test_independent_secondary_high_gates(E):
    # S-01
    emb, ws, e, _ = embed_hafs_ref("warsh", 2, 13, E)
    w = find_words(ws, lambda w: w["chars"].startswith("كما"))[0]
    stops = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(*ws_range(w))]
    assert not any("madd_munfasil" in x["flags"] for x in stops)
    assert any("madd_2" in x["flags"] for x in stops)
    # S-02
    emb, ws, e, _ = embed_hafs_ref("warsh", 23, 1, E)
    wq = find_words(ws, lambda w: w["chars"] == "قد")[0]
    wa = find_words(ws, lambda w: "فلح" in w["chars"])[0]
    d = dec(e, emb.stop_variants[wq["range"][1]])
    assert d["letter"] == "د" and d["state"] == "sukun" and "naql" not in d["flags"]
    a = dec(e, emb.start_variants[wa["range"][0]])
    assert a["letter"] == "أ" and a["state"] == "fatha" and "naql" not in a["flags"] and "silent" not in a["flags"]
    # S-03
    es = E["susi"]
    la = es.riwayah_ayahs_for_hafs(1, 4)[0]
    emb = es.text_to_embedding(1, la - 1, count=2)
    ws = words_of(es, emb)
    rahim = find_words(ws, lambda w: "رحيم" in w["chars"])[0]
    malik = find_words(ws, lambda w: "ملك" in w["chars"])[0]
    assert dec(es, emb.stop_variants[rahim["range"][1]])["state"] == "kasra"
    assert not (dec(es, emb.start_variants[malik["range"][0]])["state"] or "").endswith("_shadda")
    # S-04
    emb, ws, e, _ = embed_hafs_ref("bazzi", 2, 2, E)
    w = find_words(ws, lambda w: "فيه" in w["chars"])[0]
    stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
    assert [x for x in stop if x["letter"] == "ه"][0]["state"] == "sukun"
    glyphs = [x for x in stop if x["letter"] in ("ۥ", "ۦ")]
    if glyphs:
        assert glyphs[0]["state"] is None and "silent" in glyphs[0]["flags"]
        assert not ({"madd_2", "madd_munfasil"} & glyphs[0]["flags"])
    # S-05
    for s, a, sub in ((2, 2, "هد"), (11, 41, "مجر")):
        emb, ws, e, _ = embed_hafs_ref("warsh", s, a, E)
        w = find_words(ws, lambda w: sub in w["chars"])[0]
        stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
        assert any("taqlil" in x["flags"] for x in stop)
    # S-06
    emb, ws, e, _ = embed_hafs_ref("warsh", 4, 35, E)
    w = find_words(ws, lambda w: "خبير" in w["chars"])[0]
    stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
    assert [x for x in stop if x["letter"] == "ر"][-1]["isti"] == 0
    emb, ws, e, _ = embed_hafs_ref("warsh", 2, 3, E)
    w = find_words(ws, lambda w: "صلو" in w["chars"])[0]
    stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
    assert any("lam_taghliz" in x["flags"] for x in stop)
    # S-07
    for rid in ("bazzi", "qunbul", "ibn_wardan", "ibn_jammaz", "warsh", "qalun"):
        emb, ws, e, _ = embed_hafs_ref(rid, 2, 6, E)
        w = find_words(ws, lambda w: "عليهم" in w["chars"])[0]
        mim_i = [w["range"][0] + i for i, ch in enumerate(w["chars"]) if ch == "م"][-1]
        d = dec(e, emb.stop_variants.get(mim_i, emb.vectors[mim_i]))
        assert "silat_mim_jam" not in d["flags"] and not ({"madd_2", "madd_munfasil"} & d["flags"]), rid
    # S-08
    for rid in ("khalaf_an_hamza", "khallad"):
        for s, a in ((2, 6), (10, 50)):
            emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
            for w in ws:
                stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
                assert not any("sakt" in x["flags"] for x in stop)
            for vec in emb.start_variants.values():
                assert "sakt" not in dec(e, vec)["flags"]
    # S-09
    for rid, s, a, sub, flag in (
        ("warsh", 11, 41, "مجر", "taqlil"), ("warsh", 17, 72, "عم", "taqlil"),
        ("khalaf_an_hamza", 17, 72, "عم", "imala"), ("abu_al_harith", 83, 14, "ران", "imala"),
        ("shubah", 17, 72, "عم", "imala"),
    ):
        emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
        w = find_words(ws, lambda w: sub in w["chars"])[0]
        stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
        assert any(flag in x["flags"] for x in stop), (rid, s, a)
    # S-12 (43:68 and first 27:36 word)
    for rid, expected in (("ruways", True), ("rawh", False)):
        emb, ws, e, _ = embed_hafs_ref(rid, 43, 68, E)
        w = ws[0]
        stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
        assert "".join(x["letter"] for x in stop).endswith("ي") == expected
    for rid in ALL:
        emb, ws, e, _ = embed_hafs_ref(rid, 27, 36, E)
        first = find_words(ws, lambda w: "ات" in w["chars"] and "ن" in w["chars"] and "مد" not in w["chars"])[0]
        has_first = any(x["letter"] in ("ي", "ۦ") for x in first["seg"])
        expect_first = rid in ("qalun", "warsh", "duri_abu_amr", "susi", "hafs", "ibn_wardan", "ibn_jammaz", "ruways", "rawh")
        assert has_first == expect_first, (rid, first["chars"])
        if rid in ("qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi"):
            second = find_words(ws, lambda w: "مدون" in w["chars"])[0]
            assert any(x["letter"] in ("ي", "ۦ") for x in second["seg"]), (rid, second["chars"])
        if rid in ("hafs", "shubah", "hisham", "ibn_dhakwan", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            second = find_words(ws, lambda w: "مدون" in w["chars"])[0]
            assert not any(x["letter"] in ("ي", "ۦ") for x in second["seg"]), (rid, second["chars"])
    # S-16
    for rid, s, a, sub in (("hisham", 7, 111, "رج"), ("ibn_dhakwan", 3, 75, "ده"), ("ibn_dhakwan", 39, 7, "رضه")):
        emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
        w = find_words(ws, lambda w: sub in w["chars"])[0]
        stop = [dec(e, emb.stop_variants.get(i, emb.vectors[i])) for i in range(w["range"][0], w["range"][1] + 1)]
        assert [x for x in stop if x["letter"] == "ه"][-1]["state"] == "sukun"
        assert all(x["state"] is None and "silent" in x["flags"] for x in stop if x["letter"] in ("ۥ", "ۦ"))
    # S-17
    for rid in ALL:
        if rid == "hafs":
            continue
        for s, a, word in ((83, 14, "بل"), (75, 27, "من")):
            emb, ws, e, _ = embed_hafs_ref(rid, s, a, E)
            w = find_words(ws, lambda w: w["chars"] == word)[0]
            d = dec(e, emb.stop_variants.get(w["range"][1], emb.vectors[w["range"][1]]))
            assert d["state"] == "sukun" and "idghaam_no_ghunnah" not in d["flags"], (rid, s, a)
    # S-18 representative shared stop/start invariants
    for rid in ALL:
        emb, _, e, _ = embed_hafs_ref(rid, 2, 2, E)
        for var in (emb.stop_variants, emb.start_variants):
            for idx, vec in var.items():
                assert 0 <= idx < len(emb) and vec.shape == (e.embedding_dim,)
                hs = vec[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
                assert set(np.unique(hs)) <= {0.0, 1.0} and hs.sum() <= 1.0
                rs = vec[e.idx_rule_start :]
                assert set(np.unique(rs)) <= {0.0, 1.0}
        assert len(emb.realize(stop_words=[0])) == len(emb)


def ws_range(w):
    return w["range"][0], w["range"][1] + 1


# ---------------------------------------------------------------------------
# Previously confirmed defects (promoted to normal assertions after fixes)
# ---------------------------------------------------------------------------
def test_defect_duri_arabic_alias():
    assert resolve_riwayah("دوري") == "duri_abu_amr"


def test_defect_qalun_warsh_muqattaat_initial_alef_madd6(E):
    # v3 port (D-4/H-07): the v2 "all madd_6" convention for Qalun/Warsh is
    # replaced by the canonical per-letter muqattaat table for all 20:
    # {ح,ي,ط,ه,ر} -> madd_2; standalone alif -> none; other letters -> madd_6.
    madd_2_letters = set("حيطهر")
    alif_letters = set("اأإآ")
    for rid in ("qalun", "warsh"):
        e = E[rid]
        for s in (2, 3, 7, 10, 11, 12, 13, 14, 15, 29, 30, 31, 32):
            emb = e.text_to_embedding(s, e.riwayah_ayahs_for_hafs(s, 1)[0])
            ws = words_of(e, emb)
            # find muqattaat word (first word not basmala)
            w = ws[0]
            for seg in w["seg"]:
                madd_flags = {"madd_2", "madd_6"} & seg["flags"]
                if seg["letter"] in alif_letters:
                    expected = set()
                elif seg["letter"] in madd_2_letters:
                    expected = {"madd_2"}
                else:
                    expected = {"madd_6"}
                assert madd_flags == expected, (rid, s, w["chars"], seg["letter"], seg["flags"])


def test_defect_muqattaat_20_1_spurious_ma(E):
    for rid in ("warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi"):
        e = E[rid]
        emb = e.text_to_embedding(20, e.riwayah_ayahs_for_hafs(20, 1)[0])
        ws = words_of(e, emb)
        ma = [w for w in ws if w["chars"] == "ما"]
        assert ma and not any("madd_6" in f for f in ma[0]["flags"]), rid


def test_defect_muqattaat_42_2(E):
    for rid in ALL:
        if rid == "hafs":
            continue
        e = E[rid]
        la = e.riwayah_ayahs_for_hafs(42, 2)[0]
        emb = e.text_to_embedding(42, la)
        ws = words_of(e, emb)
        asq = [w for w in ws if w["chars"] == "عسق"]
        if rid in ("qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi"):
            continue  # 42:1+2 merged; engine sees ayah 1
        assert asq and all("madd_6" in f for f in asq[0]["flags"]), rid
        if rid in ("ibn_wardan", "ibn_jammaz"):
            assert all("sakt" in f for f in asq[0]["flags"]), rid


def test_defect_tanwin_seat_source(E):
    for rid in ("warsh", "qalun"):
        e = E[rid]
        emb, ws, _, _ = embed_hafs_ref(rid, 2, 2, E)
        w = find_words(ws, lambda w: "هد" in w["chars"])[0]
        assert "idghaam_no_ghunnah" in w["seg"][1]["flags"], (rid, w["seg"])
        assert "madd_2" not in w["seg"][2]["flags"], (rid, "spurious madd_2 on tanwin seat")
    for rid in OVERLAYS:
        e = E[rid]
        emb, ws, _, _ = embed_hafs_ref(rid, 18, 1, E)
        w = find_words(ws, lambda w: "عوج" in w["chars"])[0]
        # ikhfa belongs to the consonant carrying tanwin, not the seat alif
        assert "ikhfa" in w["seg"][2]["flags"], (rid, w["seg"])
        assert "madd_2" not in w["seg"][3]["flags"], (rid, "spurious madd_2 on seat")


def test_defect_susi_kabeer_nun_lam(E):
    e = E["susi"]
    for s, h, sub in ((4, 115, "تبين"), (22, 39, "اذن")):
        emb, ws, _, _ = embed_hafs_ref("susi", s, h, E)
        w = [w for w in ws if sub in w["chars"].replace("أ", "ا")][0]
        assert "idghaam_kabeer" in wflag(w), (s, h, w["chars"], wflag(w))
        d = dec(e, emb.stop_variants.get(w["range"][1], emb.vectors[w["range"][1]]))
        assert d["state"] == "fatha", (s, h, d)


def test_defect_susi_marker_carrier(E):
    embs = embed_hafs_ref("susi", 18, 17, E)[0]
    ws = words_of(E["susi"], embs)
    w = find_words(ws, lambda w: w["chars"] == "وتري")[0]
    flagged = [x["letter"] for x in w["seg"] if "taqlil" in x["flags"] or "imala" in x["flags"]]
    assert flagged == ["ي"], (w["chars"], flagged)


def test_defect_ibn_dhakwan_10_13_imala(E):
    embs, ws, _, _ = embed_hafs_ref("ibn_dhakwan", 10, 13, E)
    w = [w for w in ws if "جاتهم" in w["chars"].replace("ء", "")][0]
    assert any("imala" in f for f in w["flags"]), (w["chars"], w["flags"])


def test_defect_hisham_9_109_base_face(E):
    e = E["hisham"]
    fac = e.optional_faces(9, 109)
    entries = [ent for ents in fac.values() for ent in ents if ent.get("rule") == "khulf"]
    assert entries
    ent = entries[0]
    default = [f for f in ent["faces"] if f["name"] == ent["default_face"]][0]
    assert default.get("text") == "جُرُفٍ"
    assert "جُرُفٍ" in e.get_text(9, 109)


def test_defect_optional_faces_targets_and_flags(E):
    # Qunbul 1:6: no face on the first word alif
    e = E["qunbul"]
    emb = e.text_to_embedding(1, 6)
    faces = e.optional_faces(1, 6)
    assert 0 not in faces, ("Qunbul 1:6 wrong face on alif", faces.get(0))
    for ents in faces.values():
        for ent in ents:
            for face in ent["faces"]:
                for rk in (face.get("flags") or {}):
                    assert rk in e.rule_to_index, ("invalid face flag", rk)
    # Qalun 19:1: taqlil_ha_ya face must point at ه/ي, not ك
    e = E["qalun"]
    emb = e.text_to_embedding(19, 1)
    for idx, ents in e.optional_faces(19, 1).items():
        for ent in ents:
            if ent.get("rule") == "imala":
                ch = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                assert ch in ("ه", "ي"), ("Qalun 19:1 face letter", ch)
    # Susi 79:41: hamza_ibdal face must be on the replacement alif, not hamzat wasl
    e = E["susi"]
    emb = e.text_to_embedding(79, 41)
    for idx, ents in e.optional_faces(79, 41).items():
        for ent in ents:
            if ent.get("rule") == "hamza_ibdal":
                ch = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                assert ch == "ا", ("Susi 79:41 face letter", ch)
    # Khalaf 10:51: catalog sakt face must not sit on final nūn (base sakt is on lām)
    e = E["khalaf_an_hamza"]
    emb = e.text_to_embedding(10, 51)
    for idx, ents in e.optional_faces(10, 51).items():
        for ent in ents:
            if ent.get("rule") == "sakt" and ent.get("default_face") == "sakt" and len(ent.get("faces", [])) == 1:
                ch = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                assert ch == "ل", ("Khalaf 10:51 catalog sakt face letter", ch)


def test_defect_optional_face_invalid_small_seen_flag(E):
    for rid in ("qunbul",):
        e = E[rid]
        for s, a in ((1, 6), (1, 7), (52, 37)):
            la = e.riwayah_ayahs_for_hafs(s, a)[0]
            for ents in e.optional_faces(s, la).values():
                for ent in ents:
                    for f in ent["faces"]:
                        for rk in (f.get("flags") or {}):
                            assert rk in e.rule_to_index, (rid, s, a, rk)


def test_defect_supported_rules_honesty(E):
    profs = load_profiles()["profiles"]
    assert "imala" in profs["shubah"]["supported_rules"]
    assert "taqlil" in profs["susi"]["supported_rules"]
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


def test_defect_27_36_second_word_ya(E):
    for rid in ("ibn_wardan", "ibn_jammaz", "khalaf_an_hamza", "khallad", "ruways", "rawh"):
        _, ws, _, _ = embed_hafs_ref(rid, 27, 36, E)
        w = find_words(ws, lambda w: "مدون" in w["chars"] or "ت مد" in w["chars"])[0]
        assert any(ch in ("ي", "ى", "ۦ") for ch in w["chars"]), (rid, w["chars"])


def test_defect_yaqub_72_4_false_ha_damma(E):
    e = E["ruways"]
    emb = e.text_to_embedding(72, 4)
    ws = words_of(e, emb)
    w = find_words(ws, lambda w: "سفيه" in w["chars"])[0]
    assert not any("ha_kinaya_damma" in f for f in w["flags"]), (w["chars"], w["flags"])


def test_defect_readme_stale_bootstrap_claims():
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    roadmap = (root / "ROADMAP.md").read_text(encoding="utf-8")
    assert "Self-bootstrapping data: downloads the Tanzil text" not in readme
    assert "first run downloads/generates data" not in readme
    assert "Warsh/Qālūn from Tanzil or QUL" not in roadmap

# ---------------------------------------------------------------------------
# Previously unresolved round-2 defects (fixed; promoted to normal assertions)
# ---------------------------------------------------------------------------
def test_unresolved_tanwin_after_ya_waw(E):
    for rid in ("warsh", "qalun"):
        emb, ws, _, _ = embed_hafs_ref(rid, 4, 45, E)
        w = find_words(ws, lambda w: w["chars"] == "وليا")[0]
        assert "idghaam_ghunnah" in w["seg"][2]["flags"], (rid, w["seg"])
        assert w["seg"][2]["state"] == "fathatan", (rid, w["seg"])
        assert w["seg"][3]["state"] is None and "madd_2" not in w["seg"][3]["flags"], (rid, w["seg"])
        assert "silent" in w["seg"][3]["flags"], (rid, w["seg"])
        assert not ({"idghaam_ghunnah", "idghaam_no_ghunnah", "ikhfa"} & w["seg"][3]["flags"]), (rid, w["seg"])


def test_unresolved_duri_final_ya_imala(E):
    for s, h in ((2, 260), (7, 143)):
        emb, ws, _, _ = embed_hafs_ref("duri_abu_amr", s, h, E)
        w = find_words(ws, lambda w: w["chars"] == "أرني")[0]
        assert not ({"imala", "taqlil"} & wflag(w)), (s, h, w["chars"], w["flags"])
    emb, ws, _, _ = embed_hafs_ref("duri_abu_amr", 27, 29, E)
    w = find_words(ws, lambda w: w["chars"] == "اني")[0]
    assert not ({"imala", "taqlil"} & wflag(w)), (27, 29, w["chars"], w["flags"])


def test_unresolved_ibn_dhakwan_false_imala(E):
    for s, h, word in ((18, 1, "عوجا"), (110, 2, "أفواجا"), (58, 11, "درجٰت")):
        emb, ws, _, _ = embed_hafs_ref("ibn_dhakwan", s, h, E)
        w = find_words(ws, lambda w: w["chars"] == word)[0]
        assert not ({"imala", "taqlil"} & wflag(w)), (s, h, w["chars"], w["flags"])


def test_unresolved_ran_rule_false_imala(E):
    for rid in ("khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
        for s, h, sub in ((2, 185, "قر"), (3, 33, "عمر")):
            emb, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            w = [w for w in ws if sub in w["chars"]][0]
            assert not ({"imala", "taqlil"} & wflag(w)), (rid, s, h, w["chars"], w["flags"])
        emb, ws, _, _ = embed_hafs_ref(rid, 83, 14, E)
        w = find_words(ws, lambda w: w["chars"] == "ران")[0]
        assert "imala" in wflag(w), (rid, "positive 83:14 lost")


def test_unresolved_hamza_27_36_idgham(E):
    for rid in ("khalaf_an_hamza", "khallad"):
        emb, ws, _, _ = embed_hafs_ref(rid, 27, 36, E)
        w = find_words(ws, lambda w: "مدون" in w["chars"])[0]
        assert any("shadda" in (x["state"] or "") for x in w["seg"] if x["letter"] == "ن"), (rid, w["seg"])
        assert "idghaam_kabeer" in wflag(w), (rid, w["flags"])


def test_unresolved_susi_local_41_spurious_face(E):
    e = E["susi"]
    emb_local = e.text_to_embedding(79, 41)
    assert emb_local.optional_faces == {}, emb_local.optional_faces
    emb = e.text_to_embedding(79)
    found = False
    for wi, (a, b) in enumerate(emb.words):
        chars = "".join(e.index_to_letter[int(np.argmax(emb.vectors[i][: e.n_letters]))] for i in range(a, b + 1))
        if "ساعة" in chars:
            found = True
            assert not any(a <= idx <= b for idx in emb.optional_faces), (wi, chars, emb.optional_faces)
    assert found, "whole-sura الساعة word not located"


def test_unresolved_susi_shafawi_duplicate(E):
    emb, ws, _, _ = embed_hafs_ref("susi", 2, 125, E)
    w = find_words(ws, lambda w: w["chars"] == "إبرٰهۦم")[0]
    assert "idghaam_kabeer" in wflag(w)
    assert "idghaam_shafawi" not in wflag(w), w["flags"]


def test_unresolved_qunbul_face_text_duplicate(E):
    e = E["qunbul"]
    la = e.riwayah_ayahs_for_hafs(1, 6)[0]
    emb = e.text_to_embedding(1, la)
    faces = e.optional_faces(1, la)
    counts = {}
    for idx, elist in faces.items():
        for ent in elist:
            key = (idx, ent["rule"])
            counts[key] = counts.get(key, 0) + 1
    assert all(v == 1 for v in counts.values()), counts
    def sk(x):
        return "".join(ch for ch in x if ch in e.letters or ch in ("ۥ", "ۦ"))
    for idx, elist in faces.items():
        _, wi, a, b, wordchars = face_at_word(e, emb, idx)
        for ent in elist:
            df = next(f for f in ent["faces"] if f.get("name") == ent.get("default_face"))
            txt = df.get("text")
            if txt and len(sk(txt)) > 2:
                assert sk(txt) == sk(wordchars), (idx, wordchars, txt)


def test_unresolved_juncture_metadata_exposure():
    for rid in ALL:
        info = get_riwayah_info(rid)
        assert info.get("eight_to_nine_faces") == ["waqf", "sakt", "wasl"], rid
        assert info.get("juncture_faces"), rid
        assert info.get("basmala_juncture"), rid


# ---------------------------------------------------------------------------
# Hafs-review follow-up and round-2 positive controls (final verification)
# ---------------------------------------------------------------------------
def test_hafs_review_item7_overlay_diphthong_no_madd(E):
    # Overlay base شىء / لشاىء has sākin ى (diphthong); it is not a madd carrier.
    for rid in ALL:
        e = E[rid]
        for s, h in ((2, 20), (18, 23)):
            emb, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            hits = []
            for w in ws:
                for seg in w["seg"]:
                    if seg["letter"] in ("ى", "ي") and seg["state"] == "sukun":
                        hits.append((w["chars"], seg))
            assert hits, (rid, s, h)
            for chars, seg in hits:
                assert not ({"madd_muttasil", "madd_2", "madd_6", "madd_munfasil"} & seg["flags"]), (
                    rid, s, h, chars, seg
                )
            if rid in ("khalaf_an_hamza", "khallad"):
                assert any("sakt" in seg["flags"] for _chars, seg in hits), (rid, s, h, hits)


def test_hafs_review_item8_full_pack_ya_silent_before_wasl(E):
    for rid in FULL_EXT:
        e = E[rid]
        for s, h in ((2, 11), (2, 256)):
            emb, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            words = [w for w in ws if w["chars"] == "في"]
            assert words, (rid, s, h)
            w = words[0]
            seg = w["seg"][-1]
            idx = w["range"][1]
            assert seg["letter"] == "ي" and seg["state"] is None, (rid, s, h, seg)
            assert {"silent", "madd_2"} <= seg["flags"], (rid, s, h, seg)
            assert idx in emb.stop_variants, (rid, s, h, "missing stop variant")
            sd = dec(e, emb.stop_variants[idx])
            assert "silent" not in sd["flags"] and "madd_2" in sd["flags"], (rid, s, h, sd)
        # Non-wasl control: في before a normal consonant is not silent.
        emb, ws, _, _ = embed_hafs_ref(rid, 2, 10, E)
        w = [w for w in ws if w["chars"] == "في"][0]
        assert w["seg"][-1]["state"] is None and "madd_2" in w["seg"][-1]["flags"], (rid, w)
        assert "silent" not in w["seg"][-1]["flags"], (rid, w)
    # Hafs and overlays keep their existing فى behavior unchanged.
    for rid in ("hafs",) + tuple(OVERLAYS):
        e = E[rid]
        for s, h in ((2, 11), (2, 256)):
            emb, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            w = [w for w in ws if w["chars"] in ("فى", "في")][0]
            seg = w["seg"][-1]
            idx = w["range"][1]
            assert seg["state"] is None and {"silent", "madd_2"} <= seg["flags"], (rid, s, h, seg)
            sd = dec(e, emb.stop_variants[idx])
            assert "silent" not in sd["flags"] and "madd_2" in sd["flags"], (rid, s, h, sd)
        emb, ws, _, _ = embed_hafs_ref(rid, 2, 10, E)
        w = [w for w in ws if w["chars"] in ("فى", "في")][0]
        assert "silent" not in w["seg"][-1]["flags"], (rid, w)


def test_hafs_review_start_variant_raa(E):
    kasra_cases = [(11, 42, "رك"), (24, 28, "رجع"), (77, 48, "ركع"),
                   (12, 81, "رجع"), (89, 28, "رجع")]
    for rid in NON_HAFS:
        e = E[rid]
        for s, h, sub in kasra_cases:
            emb, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            hit = next(w for w in ws if sub in w["chars"] and w["chars"].startswith(("ٱر", "ار")))
            fi = hit["range"][0]
            ri = fi + 1
            fv = dec(e, emb.start_variants.get(fi, emb.vectors[fi]))
            rv = dec(e, emb.start_variants.get(ri, emb.vectors[ri]))
            assert fv["letter"] == "أ" and fv["state"] == "kasra", (rid, s, h, fv)
            assert rv["letter"] == "ر" and rv["state"] == "sukun" and rv["isti"] == 0, (rid, s, h, rv)
        emb, ws, _, _ = embed_hafs_ref(rid, 38, 42, E)
        hit = next(w for w in ws if w["chars"].startswith(("ٱركض", "اركض")))
        fi = hit["range"][0]
        ri = fi + 1
        fv = dec(e, emb.start_variants.get(fi, emb.vectors[fi]))
        rv = dec(e, emb.start_variants.get(ri, emb.vectors[ri]))
        assert fv["state"] == "damma" and rv["isti"] == 1, (rid, fv, rv)
    # v3 port (H-04): the shared SecondaryEngine start-variant sifat re-eval
    # now also applies to Hafs, so Hafs start-variant rāʾ matches the other
    # 19 profiles (light rāʾ at kasra, heavy at damma) instead of the frozen
    # v2 legacy vectors.
    h = TajweedEmbedder()
    for s, a, sub in kasra_cases:
        emb = h.text_to_embedding(s, a)
        ws = words_of(h, emb)
        hit = next(w for w in ws if sub in w["chars"] and w["chars"].startswith(("ٱر", "ار")))
        fi = hit["range"][0]
        ri = fi + 1
        fv = dec(h, emb.start_variants.get(fi, emb.vectors[fi]))
        rv = dec(h, emb.start_variants.get(ri, emb.vectors[ri]))
        assert fv["letter"] == "أ" and fv["state"] == "kasra", (s, a, fv)
        assert rv["letter"] == "ر" and rv["state"] == "sukun" and rv["isti"] == 0, (s, a, rv)
    emb = h.text_to_embedding(38, 42)
    ws = words_of(h, emb)
    hit = next(w for w in ws if w["chars"].startswith(("ٱركض", "اركض")))
    fi = hit["range"][0]
    ri = fi + 1
    assert dec(h, emb.start_variants.get(fi, emb.vectors[fi]))["state"] == "damma"
    assert dec(h, emb.start_variants.get(ri, emb.vectors[ri]))["isti"] == 1


def test_hafs_review_hafs_legacy_frozen():
    # v3 port: the v2 "frozen Hafs legacy observations" are superseded by the
    # v3 Hafs unification (riwayat-v3-97) and H-01..H-16 fixes.  Legacy
    # 86-dim/23-rule decoding remains tested read-only elsewhere.
    h = TajweedEmbedder()
    assert h.layout_version == "riwayat-v3-97"
    assert h.embedding_dim == 97 and h.n_rules == 34
    # H-01: tatweel stripped -> single words, no split fragments (v2 had 26/14/12)
    for s, a, nwords in ((2, 62, 24), (2, 86, 13), (10, 51, 11)):
        assert len(h.text_to_embedding(s, a).words) == nwords, (s, a)
    ws = words_of(h, h.text_to_embedding(2, 62))
    assert not any(w["chars"] == "وٱلصٰب" for w in ws)
    assert not any(w["chars"] == "ٔين" for w in ws)
    assert any(w["chars"] == "وٱلصٰبٔين" for w in ws)
    # H-02: primary sila flags present on ha_kinaya glyphs; stops silence them.
    for s, a in ((2, 37), (11, 42), (25, 69)):
        emb = h.text_to_embedding(s, a)
        glyphs = []
        for w in words_of(h, emb):
            for off, seg in enumerate(w["seg"]):
                if seg["letter"] in ("ۥ", "ۦ"):
                    glyphs.append((w["range"][0] + off, seg))
        assert glyphs, (s, a)
        for idx, seg in glyphs:
            assert {"madd_2", "madd_munfasil"} & seg["flags"], (s, a, seg)
            assert emb.rule_metadata.get(idx, {}).get("ha_kinaya_kind") == "silah", (s, a, idx)
            assert idx in emb.stop_variants, (s, a, "missing stop variant")
            assert "silent" in dec(h, emb.stop_variants[idx])["flags"]
    # H-03: ayah-initial hamzat_wasl primary bit now set; start variants unchanged.
    for s, a, start_state in ((1, 2, "fatha"), (1, 6, "kasra")):
        emb = h.text_to_embedding(s, a)
        v0 = dec(h, emb.vectors[0])
        assert v0["letter"] == "ٱ" and "hamzat_wasl" in v0["flags"], (s, a, v0)
        sv = dec(h, emb.start_variants.get(0, emb.vectors[0]))
        assert sv["letter"] == "أ" and sv["state"] == start_state
    # H-05/H-12: 2:86 silent wāw is silent-only (no madd_2); dagger alif is the
    # single carrier of the madd_muttasil flag.
    emb = h.text_to_embedding(2, 86)
    w = next(w for w in words_of(h, emb) if w["chars"] == "أولٰئك")
    waw = next(seg for seg in w["seg"] if seg["letter"] == "و")
    assert "silent" in waw["flags"] and "madd_2" not in waw["flags"], waw
    dagger = next(seg for seg in w["seg"] if seg["letter"] == "ٰ")
    assert "madd_muttasil" in dagger["flags"], dagger
    # H-07: 10:51 farq first alif carries madd_6 (word now unsplit by H-01).
    emb = h.text_to_embedding(10, 51)
    w = next(w for w in words_of(h, emb) if w["chars"].startswith("ءال"))
    alif = next(seg for seg in w["seg"] if seg["letter"] == "ا")
    assert "madd_6" in alif["flags"], alif
    # H-06: 11:41 imāla is carried by the dagger alif with metadata.
    emb = h.text_to_embedding(11, 41)
    carriers = []
    for w in words_of(h, emb):
        for off, seg in enumerate(w["seg"]):
            if seg["letter"] == "ٰ" and "imala" in seg["flags"]:
                carriers.append((w["range"][0] + off, seg))
    assert carriers, "11:41 imala carrier missing"
    idx, _seg = carriers[0]
    md = emb.rule_metadata.get(idx, {})
    assert md.get("carrier") is True and md.get("imala_kind") == "kubra" and md.get("r_imala") is True, md


def test_round2_positive_controls(E):
    # Ibn Dhakwan imala still fires on the intended جاء/جاءت forms.
    for s, h, sub in ((10, 13, "جاتهم"), (10, 47, "جا")):
        _, ws, _, _ = embed_hafs_ref("ibn_dhakwan", s, h, E)
        w = next(w for w in ws if sub in w["chars"].replace("ء", ""))
        assert "imala" in wflag(w), (s, h, w["chars"], wflag(w))
    # Susi sakin mim -> mim still emits idghaam_shafawi (moving mim does not).
    _, ws, _, _ = embed_hafs_ref("susi", 2, 10, E)
    w = next(w for w in ws if w["chars"] == "قلوبهم")
    m = w["seg"][-1]
    assert m["letter"] == "م" and "idghaam_shafawi" in m["flags"], m
    assert "idghaam_kabeer" not in m["flags"], m
    # Duri imala on الناس remains positive.
    _, ws, _, _ = embed_hafs_ref("duri_abu_amr", 114, 1, E)
    w = next(w for w in ws if "ناس" in w["chars"])
    assert "imala" in wflag(w), (w["chars"], wflag(w))
    # Qalun/Warsh 9:12 أئمة is tas_heel-only, no taqlil.
    for rid in ("qalun", "warsh"):
        _, ws, _, _ = embed_hafs_ref(rid, 9, 12, E)
        w = next(w for w in ws if "ئم" in w["chars"])
        assert "tas_heel" in wflag(w), (rid, w["chars"], wflag(w))
        assert not ({"taqlil", "imala"} & wflag(w)), (rid, w["chars"], wflag(w))


def test_hafs_review_docs_frozen_honesty():
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    impl = (root / "docs/riwayat/implementation-report.md").read_text(encoding="utf-8")
    profiles = load_profiles()["profiles"]
    assert "Frozen Hafs legacy observations" in readme
    rl = readme.replace(",", "").lower()
    for token in ("tatweel", "1840", "77 kubra", "220/220", "2:86", "madd farq"):
        assert token in rl, token
    assert "## 9. Hafs defect review follow-up" in impl
    sec9 = impl.split("## 9. Hafs defect review follow-up", 1)[1].lower()
    for token in ("item 7 analogue", "item 8 analogue", "start-variant",
                  "frozen hafs legacy", "extended farq note", "residual limitations"):
        assert token in sec9, token
    hlim = "\n".join(profiles["hafs"]["metadata"]["limitations"]).replace(",", "").lower()
    for token in ("tatweel", "1840", "77 kubra", "220/220", "2:86", "madd_2"):
        assert token in hlim, token
    for rid in NON_HAFS:
        lim = "\n".join(profiles[rid]["metadata"]["limitations"]).lower()
        assert "farq" in lim and "10:51" in lim and "out-of-mvp" in lim and "madd_6" in lim, rid
        assert "تراءت" in lim and "pending review" in lim, rid
    assert "## 10. Round-3 final fixes" in impl
    assert "Partially fixed in round 2; completed in §10" in impl
    assert "removed generic suffix/substring matching" not in impl


# ---------------------------------------------------------------------------
# Residual defects found in §10 (fixed in round 3; promoted to normal assertions)
# ---------------------------------------------------------------------------
def test_unresolved_residual_lexical_overmatch(E):
    # Former false matches: Harun forms (rule هار), Warsh سواء/سوءا/سبلا/بلٰؤا
    # (rules سوى/بلى), سترا (rule ترى), and Ibn Dhakwan لجى/سجىٰ (rule جاء).
    cases = [
        ("qalun", 2, 246, "رون"),
        ("warsh", 3, 63, "سواء"),
        ("warsh", 4, 109, "سوءا"),
        ("warsh", 71, 20, "سبلا"),
        ("warsh", 19, 53, "رون"),
        ("duri_abu_amr", 18, 87, "سترا"),
        ("duri_abu_amr", 2, 246, "رون"),
        ("susi", 18, 87, "سترا"),
        ("susi", 10, 75, "رون"),
        ("abu_al_harith", 2, 248, "رون"),
        ("abu_al_harith", 18, 90, "سترا"),
        ("duri_kisai", 2, 248, "رون"),
        ("duri_kisai", 18, 90, "سترا"),
        ("khalaf_an_hamza", 18, 90, "سترا"),
        ("khallad", 18, 90, "سترا"),
        ("ishaq", 18, 90, "سترا"),
        ("idris", 18, 90, "سترا"),
        ("ibn_dhakwan", 24, 40, "لجى"),
        ("ibn_dhakwan", 93, 2, "سجى"),
        ("ibn_dhakwan", 89, 23, "جاىء"),
    ]
    for rid, s, h, sub in cases:
        e = E[rid]
        emb = e.text_to_embedding(s, h)  # local ayah refs (overlays = Hafs)
        ws = words_of(e, emb)
        hits = [w for w in ws if sub in w["chars"]]
        assert hits, (rid, s, h, sub)
        for w in hits:
            assert not ({"imala", "taqlil"} & wflag(w)), (
                rid, s, h, w["chars"], wflag(w)
            )


def test_unresolved_cross_ayah_silent_extended(E):
    # Hafs legacy and all 19 non-Hafs now carry cross-ayah silent; stop
    # variants un-silence and keep madd_2.
    h = TajweedEmbedder()
    he = h.text_to_embedding(20, 4)
    assert "silent" in dec(h, he.vectors[-1])["flags"]
    for rid in NON_HAFS:
        emb, ws, e, _ = embed_hafs_ref(rid, 20, 4, E)
        assert ws, rid
        assert "silent" in wflag(ws[-1]), (rid, ws[-1]["chars"], wflag(ws[-1]))
        idx = ws[-1]["range"][1]
        assert idx in emb.stop_variants, (rid, "no stop variant")
        sd = dec(e, emb.stop_variants[idx])
        assert "silent" not in sd["flags"] and "madd_2" in sd["flags"], (rid, sd)


def test_round3_false_classes_and_true_positives(E):
    # Scholarly-suspect تراءت is not emitted in any non-Hafs profile.
    for rid in NON_HAFS:
        _, ws, _, _ = embed_hafs_ref(rid, 8, 48, E)
        hits = [w for w in ws if "تراءت" in w["chars"]]
        assert hits, (rid, "تراءت word missing")
        for w in hits:
            assert not ({"imala", "taqlil"} & wflag(w)), (rid, w["chars"], wflag(w))
    # Ibn Dhakwan true positives retained (incl. جاءو inflections and جاءنى).
    for s, h, sub in ((10, 13, "جاتهم"), (10, 47, "جاء"), (3, 184, "جاءو"),
                      (4, 62, "جاءوك"), (39, 71, "جاءوها"), (19, 43, "جاءنى")):
        _, ws, _, _ = embed_hafs_ref("ibn_dhakwan", s, h, E)
        w = next(w for w in ws if sub.replace("ء", "") in w["chars"].replace("ء", ""))
        assert "imala" in wflag(w), (s, h, w["chars"], wflag(w))
    # Warsh true positives retained.
    for s, h, sub in ((2, 2, "هدى"), (11, 41, "مجريها"), (17, 72, "عمى"), (9, 109, "هار")):
        _, ws, _, _ = embed_hafs_ref("warsh", s, h, E)
        w = next(w for w in ws if sub in w["chars"].replace("ٰ", ""))
        assert "taqlil" in wflag(w), (s, h, w["chars"], wflag(w))
    # Qalun 9:109 primary is taqlil; imala exists only in the optional face.
    emb, ws, e, _ = embed_hafs_ref("qalun", 9, 109, E)
    hw = next(w for w in ws if "هار" == w["chars"])
    assert "taqlil" in wflag(hw) and "imala" not in wflag(hw), wflag(hw)
    faces = emb.optional_faces
    assert any(ent.get("rule") == "imala" and any(f.get("name") == "imala" for f in ent["faces"])
               for ents in faces.values() for ent in ents), faces
    prof = load_profiles()["profiles"]["qalun"]
    for field in ("supported_rules", "rule_confidence", "rule_citations"):
        assert "imala" not in prof[field], field
    # 83:14 ران remains positive in six profiles.
    for rid in ("khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
        _, ws, _, _ = embed_hafs_ref(rid, 83, 14, E)
        w = next(w for w in ws if w["chars"] == "ران")
        assert "imala" in wflag(w), (rid, wflag(w))
    # Abu al-Harith/Duri Kisai qaf ishmam positives (11:77/39:69) retained.
    for rid in ("abu_al_harith", "duri_kisai"):
        for s, h, sub in ((11, 77, "سىء"), (39, 69, "جاىء")):
            _, ws, _, _ = embed_hafs_ref(rid, s, h, E)
            w = next(w for w in ws if sub in w["chars"])
            assert "ishmam" in wflag(w), (rid, s, h, w["chars"], wflag(w))
    # ترىٰنى positive retained in a ترى-rule profile.
    _, ws, _, _ = embed_hafs_ref("khalaf_an_hamza", 7, 143, E)
    tw = [w for w in ws if "ترىٰنى" in w["chars"]]
    assert tw and any("imala" in wflag(w) for w in tw), [(w["chars"], wflag(w)) for w in ws if "ترى" in w["chars"]]


def test_round3_optional_face_text_alignment(E):
    # Previously residual 10 face-text entries (Hisham 59; Ibn Wardan/Jammaz
    # 2:5901, 4:461/2124, 20:1303, 28:989) are word-skeleton aligned.
    # v3 port performance: embed only the ayahs that actually declare optional
    # faces in these suras (exact same 19 face entries as the v2 full-surah
    # sweep, which took >100s against the v3 DSL engine).
    cases = [
        ("hisham", [(59, 7)]),
        ("ibn_wardan", [(2, 34), (2, 165), (2, 233), (2, 282),
                        (4, 18), (4, 94),
                        (20, 31), (20, 32), (20, 116), (20, 133),
                        (28, 61)]),
        ("ibn_jammaz", [(2, 233), (2, 282), (4, 18), (4, 94), (28, 61)]),
    ]
    checked = 0
    for rid, refs in cases:
        e = E[rid]
        for s, h_ayah in refs:
            emb, _, _, _ = embed_hafs_ref(rid, s, h_ayah, E)
            for idx, ents in emb.optional_faces.items():
                _, _wi, _a, _b, wordchars = face_at_word(e, emb, idx)
                def sk(x):
                    return "".join(ch for ch in x if ch in e.letters or ch in ("ۥ", "ۦ"))
                for ent in ents:
                    checked += 1
                    df = next(f for f in ent["faces"] if f.get("name") == ent.get("default_face"))
                    txt = df.get("text")
                    if txt:
                        assert sk(txt) == sk(wordchars), (rid, s, idx, wordchars, txt, ent.get("rule"))
    assert checked >= 19, f"expected >=19 optional-face entries checked, got {checked}"


def test_cross_ayah_silent_dagger_overlays(E):
    # Independent cross-ayah audit: 695 long-vowel targets (659 non-Hafs +
    # 36 Hafs), 691 pass, 4 previously missed silent: these four overlays
    # carry farsh طُوَىٰ (ى + dagger alif) whose final token letter is ٰ,
    # now covered by the engine's silent rule (ا/ى/ي/ٰ).
    for rid in ("ibn_wardan", "ibn_jammaz", "ruways", "rawh"):
        emb, ws, e, _ = embed_hafs_ref(rid, 79, 16, E)
        last = ws[-1]
        assert last["seg"][-1]["letter"] == "ٰ", (rid, last)
        assert "silent" in wflag(last) or "silent" in {
            f for seg in last["seg"] for f in seg["flags"]
        }, (rid, last["chars"], wflag(last))

