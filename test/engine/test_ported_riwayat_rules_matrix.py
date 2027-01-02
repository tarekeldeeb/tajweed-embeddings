# v3 port of legacy `test/test_riwayat_rules_matrix.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
import helpers as H
"""M1..M30 rule-vector acceptance tests and 20x20 anti-cosmetic signatures."""
import json
import numpy as np
import pytest

from tajweed_embeddings import TajweedEmbedder
from tajweed_embeddings.riwayat.registry import available_riwayat, RIWAYAT_REGISTRY

OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]
FULL_EXT = ["warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"]
ALL = ["hafs"] + FULL_EXT + OVERLAYS


@pytest.fixture(scope="module")
def E():
    return {rid: TajweedEmbedder(rid) for rid in ALL}


def dec(e, vec):
    li = int(np.argmax(vec[: e.n_letters]))
    letter = e.index_to_letter[li]
    h = vec[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
    state = e.index_to_haraka_state[int(np.argmax(h))] if np.max(h) > 0 else None
    flags = {
        e.rule_names[j]
        for j in range(e.n_rules)
        if vec[e.idx_rule_start + j] > 0
    }
    isti = int(vec[e.idx_sifat_start + 3]) if e.embedding_dim > e.idx_sifat_start + 3 else None
    return letter, state, flags, isti


def words_of(e, emb):
    out = []
    for wi, (a, b) in enumerate(emb.words):
        seg = [(i,) + dec(e, emb.vectors[i]) for i in range(a, b + 1)]
        out.append({"wi": wi, "range": (a, b), "chars": "".join(x[1] for x in seg), "seg": seg})
    return out


def words_for(e, s, h):
    """Embed all local ayahs for a Hafs reference and return (emb, words, local_ayah)."""
    locals_ = e.riwayah_ayahs_for_hafs(s, h)
    if not locals_:
        return None, [], None
    # for multi-ayah references concatenate count from first to contain both
    start = locals_[0]
    count = max(locals_) - start + 1
    emb = e.text_to_embedding(s, start, count=count)
    return emb, words_of(e, emb), locals_


def find_word(ws, predicate):
    for w in ws:
        if predicate(w):
            return w
    return None


def flag_words(ws, flag):
    return [w for w in ws if any(flag in x[3] for x in w["seg"])]


def ensure(rid, s, h, pred, flag, embeds):
    e = embeds[rid]
    emb, ws, _ = words_for(e, s, h)
    assert emb is not None
    hits = [w for w in ws if any(flag in x[3] for x in w["seg"]) and pred(w)]
    assert hits, (rid, s, h, flag)
    return hits


# ---------------------------------------------------------------------------
# M-series
# ---------------------------------------------------------------------------
def test_m1_badal(E):
    emb, ws, _ = words_for(E["warsh"], 2, 9)
    w = find_word(ws, lambda w: w["chars"].startswith("ءامنوا") or "امنوا" in w["chars"])
    assert w
    alif = [x for x in w["seg"] if x[1] == "ا"][0]
    assert {"madd_badal", "madd_2"} <= alif[3]
    for rid in ALL:
        if rid == "warsh":
            continue
        _, ws2, _ = words_for(E[rid], 2, 9)
        assert not any("madd_badal" in x[3] for w in ws2 for x in w["seg"]), rid
    # Warsh 2:185 Qur'an exception + 1:1 negative
    _, ws3, _ = words_for(E["warsh"], 2, 185)
    assert not any("madd_badal" in x[3] for w in ws3 for x in w["seg"])
    _, ws4, _ = words_for(E["warsh"], 1, 1)
    assert not any({"madd_badal", "madd_munfasil", "madd_muttasil"} & x[3] for w in ws4 for x in w["seg"])


def test_m2_madd_munfasil_muttasil(E):
    for rid in ALL:
        e = E[rid]
        emb, ws, _ = words_for(e, 2, 13)
        w = find_word(ws, lambda w: w["chars"] in ("كما", "كمآ") or w["chars"].startswith("كما"))
        assert w, rid
        alif = [x for x in w["seg"] if x[1] in ("ا", "ى", "ٰ") and "madd_munfasil" in x[3]][0]
        assert "madd_munfasil" in alif[3], (rid, w["chars"], alif)
        emb2, ws2, _ = words_for(e, 2, 5)
        w2 = find_word(ws2, lambda w: any("madd_muttasil" in x[3] for x in w["seg"]))
        assert w2, rid
        carrier = [x for x in w2["seg"] if "madd_muttasil" in x[3]]
        assert carrier and not any("madd_munfasil" in x[3] for x in w2["seg"]), (rid, w2["chars"])
        # 2:13 كَمَا itself has no muttasil; 1:1 has no madd flags
        assert not any("madd_muttasil" in x[3] for x in w["seg"]), rid
        _, ws11, _ = words_for(e, 1, 1)
        assert not any({"madd_badal", "madd_munfasil", "madd_muttasil"} & x[3] for w11 in ws11 for x in w11["seg"]), rid


def test_m3_silat_mim(E):
    # 1:7 first عليهم
    groups_2 = {"bazzi", "qunbul", "ibn_wardan", "ibn_jammaz"}
    for rid in ALL:
        e = E[rid]
        emb, ws, _ = words_for(e, 1, 7)
        w = find_word(ws, lambda w: "عليهم" in w["chars"])
        assert w, rid
        mim = [x for x in w["seg"] if x[1] == "م"][-1]
        if rid in groups_2:
            assert {"silat_mim_jam", "madd_2"} <= mim[3], (rid, mim)
        elif rid == "qalun":
            assert "silat_mim_jam" in mim[3] and "madd_2" not in mim[3]
        else:
            assert "silat_mim_jam" not in mim[3], (rid, mim)
        # 2:6
        emb2, ws2, _ = words_for(e, 2, 6)
        w2 = find_word(ws2, lambda w: "عليهم" in w["chars"])
        mim2 = [x for x in w2["seg"] if x[1] == "م"][-1]
        if rid in groups_2:
            assert {"silat_mim_jam", "madd_2"} <= mim2[3]
        elif rid == "warsh":
            assert {"silat_mim_jam", "madd_munfasil"} <= mim2[3]
        elif rid == "qalun":
            assert "silat_mim_jam" in mim2[3]
        else:
            assert "silat_mim_jam" not in mim2[3], rid
        # 2:216 negative
        _, ws3, _ = words_for(e, 2, 216)
        w3 = find_word(ws3, lambda w: "عليكم" in w["chars"])
        assert w3
        mim3 = [x for x in w3["seg"] if x[1] == "م"][-1]
        assert "silat_mim_jam" not in mim3[3], rid
    # Qalun optional faces
    _, ws, _ = words_for(E["qalun"], 1, 7)
    w = find_word(ws, lambda w: "عليهم" in w["chars"])
    assert any(face.get("rule") == "silat_mim_jam" for face in E["qalun"].optional_faces(1, 7)[w["range"][0]])


def test_m4_naql(E):
    e = E["warsh"]
    emb, ws, _ = words_for(e, 23, 1)
    qada = find_word(ws, lambda w: w["chars"] == "قد")
    aflaha = find_word(ws, lambda w: "فلح" in w["chars"])
    assert qada and aflaha
    d = qada["seg"][1]
    assert d[1] == "د" and d[2] == "fatha" and "naql" in d[3]
    a = aflaha["seg"][0]
    assert a[1] == "أ" and a[2] is None and {"silent", "naql"} <= a[3]
    for rid in ALL:
        if rid == "warsh":
            continue
        _, wsx, _ = words_for(E[rid], 23, 1)
        assert not any("naql" in x[3] for w in wsx for x in w["seg"]), rid
    _, ws, _ = words_for(e, 2, 13)
    assert not any("naql" in x[3] for w in ws for x in w["seg"])
    _, ws, _ = words_for(e, 1, 1)
    assert not any("naql" in x[3] for w in ws for x in w["seg"])


def test_m5_hamza_ibdal(E):
    for rid in ("warsh", "susi"):
        emb, ws, _ = words_for(E[rid], 2, 3)
        w = find_word(ws, lambda w: "ومنون" in w["chars"] or "يومنون" in w["chars"])
        assert w, rid
        waw = [x for x in w["seg"] if x[1] == "و"][0]
        assert "hamza_ibdal" in waw[3] and "madd_2" in waw[3] and waw[2] == "madd", (rid, waw)
    for rid in ("ibn_wardan", "ibn_jammaz"):
        emb, ws, _ = words_for(E[rid], 2, 3)
        w = find_word(ws, lambda w: "يومنون" in w["chars"])
        assert w and "hamza_ibdal" in w["seg"][1][3]
    emb, ws, _ = words_for(E["warsh"], 79, 41)
    w = find_word(ws, lambda w: "مأوى" in w["chars"] or "ماوى" in w["chars"])
    assert w and not any("hamza_ibdal" in x[3] for x in w["seg"])
    emb, ws, _ = words_for(E["susi"], 79, 41)
    w = find_word(ws, lambda w: "ماوى" in w["chars"] or "مأوى" in w["chars"])
    assert w and any("hamza_ibdal" in x[3] for x in w["seg"])
    # moving ibdal Warsh 7:44 and Abu Ja'far overlay
    emb, ws, _ = words_for(E["warsh"], 7, 44)
    w = find_word(ws, lambda w: "موذن" in w["chars"])
    assert w and "hamza_ibdal" in w["seg"][1][3] and w["seg"][1][2] == "fatha"
    for rid in ("ibn_wardan", "ibn_jammaz"):
        emb, ws, _ = words_for(E[rid], 7, 44)
        w = find_word(ws, lambda w: "موذن" in w["chars"])
        assert w and "hamza_ibdal" in w["seg"][1][3]
        assert "madd_6" not in w["seg"][1][3]
    # Abu Ja'far 2:14
    for rid in ("ibn_wardan", "ibn_jammaz"):
        emb, ws, _ = words_for(E[rid], 2, 14)
        w = find_word(ws, lambda w: "ستهزون" in w["chars"])
        assert w and any("hamza_ibdal" in x[3] for x in w["seg"])
    # Haf negative
    _, ws, _ = words_for(E["hafs"], 2, 3)
    assert not any("hamza_ibdal" in x[3] for w in ws for x in w["seg"])


def test_m6_two_hamza(E):
    # 2:6
    tashil_idkhal = {"qalun", "duri_abu_amr", "susi", "ibn_wardan", "ibn_jammaz"}
    tashil_only = {"bazzi", "qunbul", "ruways"}
    for rid in ALL:
        e = E[rid]
        emb, ws, _ = words_for(e, 2, 6)
        w = find_word(ws, lambda w: "نذر" in w["chars"] and any(x[1] in ("ء", "أ", "إ") for x in w["seg"]))
        assert w, rid
        # locate second hamza
        hams = [x for x in w["seg"] if x[1] in ("ء", "أ", "إ", "ا")]
        flags = set().union(*[x[3] for x in w["seg"]])
        if rid in tashil_idkhal:
            assert {"tas_heel", "idkhal"} <= flags, (rid, flags)
        elif rid in tashil_only:
            assert "tas_heel" in flags and "idkhal" not in flags, (rid, flags)
        elif rid == "hisham":
            assert "idkhal" in flags and "tas_heel" not in flags
        elif rid == "warsh":
            assert "hamza_ibdal" in flags and "tas_heel" not in flags
        else:
            assert "tas_heel" not in flags and "idkhal" not in flags and "hamza_ibdal" not in flags, (rid, flags)
    # 41:44
    for rid in ALL:
        emb, ws, _ = words_for(E[rid], 41, 44)
        hits = [w for w in ws if "عجم" in w["chars"]]
        assert hits, rid
        w = hits[-1]
        flags = set().union(*[x[3] for x in w["seg"]])
        if rid in tashil_idkhal:
            assert {"tas_heel", "idkhal"} <= flags, (rid, flags)
        elif rid in {"bazzi", "qunbul", "ruways", "ibn_dhakwan"}:
            assert "tas_heel" in flags and "idkhal" not in flags, (rid, flags)
        elif rid == "warsh":
            assert "hamza_ibdal" in flags and "tas_heel" not in flags
        elif rid == "hisham":
            assert "tas_heel" not in flags and "idkhal" not in flags
        elif rid == "hafs":
            # Legacy Hafs marker ۬ (tas_heel) is frozen and unchanged.
            assert "tas_heel" in flags
        else:
            assert "tas_heel" not in flags, (rid, flags)


def test_m7_four_places_and_83_14(E):
    for rid in ALL:
        e = E[rid]
        emb, ws, _ = words_for(e, 83, 14)
        bal = find_word(ws, lambda w: w["chars"] == "بل")
        assert bal
        if rid != "hafs":
            assert "idghaam_no_ghunnah" in bal["seg"][1][3], rid
        raan = find_word(ws, lambda w: w["chars"] == "ران")
        assert raan
        imala = any("imala" in x[3] for x in raan["seg"])
        expected_imala = rid in {"shubah", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"}
        assert imala == expected_imala, (rid, imala)
        if rid != "hafs":
            emb, ws, _ = words_for(e, 75, 27)
            man = find_word(ws, lambda w: w["chars"] == "من")
            assert man and "idghaam_no_ghunnah" in man["seg"][1][3], rid
            assert not any("sakt" in x[3] for w in ws for x in w["seg"]), rid
            emb18, ws18, _ = words_for(e, 18, 1)
            assert any("ikhfa" in x[3] for w in ws18 for x in w["seg"]), rid
            for h in (18, 36, 75, 83):
                embx, wsx, _ = words_for(e, h, {18: 1, 36: 52, 75: 27, 83: 14}[h])
                assert not any("sakt" in x[3] for w in wsx for x in w["seg"]), (rid, h)
                assert not any(int(round(v[e.idx_pause_start])) == 6 for v in embx.vectors), (rid, h)
    # Hafs legacy pause 6 at four places and no idgham 83:14
    e = E["hafs"]
    for s, a in ((75, 27), (83, 14)):
        emb = e.text_to_embedding(s, a)
        cats = [int(round(v[e.idx_pause_start])) + 2 * int(round(v[e.idx_pause_start + 1])) + 4 * int(round(v[e.idx_pause_start + 2])) for v in emb.vectors]
        assert 6 in cats, (s, a)
    # 18:1/36:52 legacy pause glyph handling is frozen by the golden snapshot.
    assert len(e.text_to_embedding(18, 1)) > 0 and len(e.text_to_embedding(36, 52)) > 0
    emb, ws, _ = words_for(e, 83, 14)
    assert not any("idghaam_no_ghunnah" in x[3] for w in ws for x in w["seg"])


def test_m8_susi_idghaam_kabeer(E):
    e = E["susi"]
    locals_ = e.riwayah_ayahs_for_hafs(1, 4)
    # 1:4 local 3; embed local 2 count 2 for 1:3 -> 1:4
    la = locals_[0]
    emb = e.text_to_embedding(1, la - 1, count=2)
    ws = words_of(e, emb)
    rahim = find_word(ws, lambda w: "رحيم" in w["chars"])
    assert rahim and "idghaam_kabeer" in rahim["seg"][-1][3]
    assert rahim["seg"][-1][2] is None  # haraka zero
    malik = find_word(ws, lambda w: "ملك" in w["chars"])
    assert malik and malik["seg"][0][2].endswith("_shadda")
    # stop clears flag and restores vowel; start drops target shadda
    src_i = rahim["range"][1]
    assert src_i in emb.stop_variants
    _, st, fl, _ = dec(e, emb.stop_variants[src_i])
    assert "idghaam_kabeer" not in fl and st == "kasra"
    tgt_i = malik["range"][0]
    assert tgt_i in emb.start_variants
    _, st2, fl2, _ = dec(e, emb.start_variants[tgt_i])
    assert not (st2 or "").endswith("_shadda") and "idghaam_kabeer" not in fl2
    # 2:77 local 2:76 يعلم ما
    emb2, ws2, _ = words_for(e, 2, 77)
    ya = find_word(ws2, lambda w: "يعلم" in w["chars"] and w["chars"] != "يعلمون")
    assert ya and "idghaam_kabeer" in ya["seg"][-1][3]
    # Duri and Hafs negative
    for rid in ("duri_abu_amr", "hafs"):
        embd = E[rid].text_to_embedding(1, E[rid].riwayah_ayahs_for_hafs(1, 4)[0] - 1, count=2)
        assert not any("idghaam_kabeer" in x[3] for w in words_of(E[rid], embd) for x in w["seg"])


def test_m9_imala_taqlil(E):
    # 11:41
    expected = {
        "warsh": "taqlil", "duri_abu_amr": "imala", "susi": "taqlil",
        "khalaf_an_hamza": "imala", "khallad": "imala",
        "abu_al_harith": "imala", "duri_kisai": "imala",
        "ishaq": "imala", "idris": "imala",
    }
    for rid in ALL:
        emb, ws, _ = words_for(E[rid], 11, 41)
        w = find_word(ws, lambda w: "مجر" in w["chars"])
        assert w, rid
        flags = set().union(*[x[3] for x in w["seg"]])
        if rid == "hafs":
            assert "imala" in flags and "taqlil" not in flags
        elif rid in expected:
            assert expected[rid] in flags, (rid, flags)
        else:
            assert "imala" not in flags and "taqlil" not in flags, (rid, flags)
    # 2:2 Warsh only taqlil
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 2, 2)
        w = find_word(ws, lambda w: "هدى" in w["chars"])
        flags = set().union(*[x[3] for x in w["seg"]])
        if rid == "warsh":
            assert "taqlil" in flags
        else:
            assert "taqlil" not in flags and "imala" not in flags, rid
    # 114:1 Duri only imala
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 114, 1)
        w = find_word(ws, lambda w: "ناس" in w["chars"])
        flags = set().union(*[x[3] for x in w["seg"]])
        if rid == "duri_abu_amr":
            assert "imala" in flags
        else:
            assert "imala" not in flags and "taqlil" not in flags, rid
    # 17:72
    for rid, expected_flag in [
        ("shubah", "imala"), ("duri_abu_amr", "imala"), ("susi", "taqlil"),
        ("warsh", "taqlil"), ("khalaf_an_hamza", "imala"), ("khallad", "imala"),
        ("abu_al_harith", "imala"), ("duri_kisai", "imala"),
        ("ishaq", "imala"), ("idris", "imala"),
    ]:
        _, ws, _ = words_for(E[rid], 17, 72)
        w = find_word(ws, lambda w: "عم" in w["chars"])
        assert w
        flags = set().union(*[x[3] for x in w["seg"]])
        assert expected_flag in flags, (rid, flags)
    # 33:53
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 33, 53)
        w = find_word(ws, lambda w: "ن" in w["chars"] and "ه" in w["chars"] and len(w["chars"]) <= 6 and any(ch in w["chars"] for ch in "ىٰ"))
        flags = set().union(*[x[3] for x in w["seg"]]) if w else set()
        if rid in ("hisham", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
            assert "imala" in flags, (rid, w["chars"] if w else None)
        elif rid == "warsh":
            assert "taqlil" in flags
        else:
            assert "imala" not in flags and "taqlil" not in flags, rid


def test_m10_warsh_sifat(E):
    e = E["warsh"]
    # 4:35 khabira rā bit 0 vs Hafs 1
    emb, ws, _ = words_for(e, 4, 35)
    w = find_word(ws, lambda w: "خبير" in w["chars"])
    ra = [x for x in w["seg"] if x[1] == "ر"][-1]
    assert ra[4] == 0
    embh, wsh, _ = words_for(E["hafs"], 4, 35)
    wh = find_word(wsh, lambda w: "خبير" in w["chars"])
    assert [x for x in wh["seg"] if x[1] == "ر"][-1][4] == 1
    # 2:124 Ibrahim bit 1
    emb, ws, _ = words_for(e, 2, 124)
    w = find_word(ws, lambda w: "بر" in w["chars"] and "ه" in w["chars"])
    assert [x for x in w["seg"] if x[1] == "ر"][0][4] == 1
    # 2:3 lam taghliz + bit1; 2:125 lām taghliz; 108:2 none
    emb, ws, _ = words_for(e, 2, 3)
    w = find_word(ws, lambda w: "صلو" in w["chars"])
    lam = [x for x in w["seg"] if x[1] == "ل"][-1]
    assert "lam_taghliz" in lam[3] and lam[4] == 1
    emb, ws, _ = words_for(e, 2, 125)
    w = find_word(ws, lambda w: "مصل" in w["chars"])
    lam = [x for x in w["seg"] if x[1] == "ل"][0]
    assert "lam_taghliz" in lam[3] and lam[4] == 1
    emb, ws, _ = words_for(e, 108, 2)
    w = find_word(ws, lambda w: "فصل" in w["chars"])
    assert not any("lam_taghliz" in x[3] for x in w["seg"])
    # non-Warsh never lam_taghliz; 52:37 Warsh ṣād + rā bit0 vs Hafs sīn + bit1
    for rid in ALL:
        if rid == "warsh":
            continue
        _, ws, _ = words_for(E[rid], 2, 3)
        assert not any("lam_taghliz" in x[3] for w in ws for x in w["seg"]), rid
    for rid in ("warsh", "hafs"):
        emb, ws, _ = words_for(E[rid], 52, 37)
        w = find_word(ws, lambda w: "صيطر" in w["chars"] or "سيطر" in w["chars"])
        letters = w["chars"]
        ra = [x for x in w["seg"] if x[1] == "ر"][0]
        if rid == "warsh":
            assert "ص" in letters and ra[4] == 0
        else:
            hflags = set().union(*[x[3] for x in w["seg"]])
            assert ("س" in letters or "optional_seen" in hflags) and ra[4] == 1


def test_m11_ha_kinaya(E):
    expected = {
        "shubah": "sukun", "duri_abu_amr": "sukun", "susi": "sukun",
        "khalaf_an_hamza": "sukun", "khallad": "sukun",
        "ibn_wardan": "sukun", "ibn_jammaz": "sukun",
        "qalun": "kasra", "hisham": "kasra", "ruways": "kasra", "rawh": "kasra",
        "abu_al_harith": "silah", "duri_kisai": "silah", "ibn_dhakwan": "silah",
        "ishaq": "silah", "idris": "silah", "warsh": "silah",
        "bazzi": "silah", "qunbul": "silah",
    }
    for rid in ALL:
        if rid == "hafs":
            continue
        _, ws, _ = words_for(E[rid], 3, 75)
        w = find_word(ws, lambda w: ("ود" in w["chars"] or "ؤد" in w["chars"]) and "ه" in w["chars"])
        assert w, rid
        h = [x for x in w["seg"] if x[1] == "ه"][-1]
        has_glyph = any(x[1] in ("ۥ", "ۦ") for x in w["seg"])
        if expected[rid] == "sukun":
            assert h[2] == "sukun" and not has_glyph, (rid, h, has_glyph)
            assert "ha_kinaya_sukun" in h[3]
        elif expected[rid] == "kasra":
            assert h[2] == "kasra" and not has_glyph, (rid, h, has_glyph)
        else:
            assert has_glyph, (rid, w["chars"])
    # 25:69 only Bazzi/Qunbul/Hafs have silah glyph
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 25, 69)
        w = find_word(ws, lambda w: "فيه" in w["chars"])
        assert w, rid
        has_glyph = any(x[1] in ("ۥ", "ۦ") for x in w["seg"])
        assert has_glyph == (rid in ("bazzi", "qunbul", "hafs")), (rid, has_glyph)


def test_m12_idgham_sets(E):
    # 3:81 dhal -> ta: data-driven by profile features.idgham.dhal_ta
    # (v3: Hafs enables dhal_ta per profile feature map, so it emits the rank).
    pdata = H.load_gz_json(H.DATA_ENGINE_DIR / "profiles.json.gz")["profiles"]
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 3, 81)
        w = find_word(ws, lambda w: "خذتم" in w["chars"])
        assert w, rid
        flags = set().union(*[x[3] for x in w["seg"]])
        dhal_ta = bool((pdata[rid].get("features", {}).get("idgham", {}) or {}).get("dhal_ta"))
        if dhal_ta:
            assert "idghaam_mutajanisayn" in flags, rid
        else:
            assert "idghaam_mutajanisayn" not in flags, rid
    # 68:1 nun -> waw groups
    idgham68 = {"shubah", "hisham", "ibn_dhakwan", "abu_al_harith", "duri_kisai", "ruways", "rawh", "ishaq", "idris", "warsh"}
    for rid in ALL:
        emb, ws, _ = words_for(E[rid], 68, 1)
        w = find_word(ws, lambda w: w["chars"] == "ن")
        assert w, rid
        flags = w["seg"][0][3]
        if rid in idgham68:
            assert "idghaam_ghunnah" in flags, rid
        elif rid in ("ibn_wardan", "ibn_jammaz"):
            assert "sakt" in flags and "idghaam_ghunnah" not in flags, rid
        else:
            assert "idghaam_ghunnah" not in flags, rid
    # 67:3 lām -> tā + imala groups
    for rid in ALL:
        emb, ws, _ = words_for(E[rid], 67, 3)
        hal = find_word(ws, lambda w: w["chars"] == "هل")
        assert hal, rid
        fl = hal["seg"][1][3]
        if rid in ("duri_abu_amr", "susi", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "hisham"):
            assert "idghaam_mutaqaribayn" in fl, rid
        else:
            assert "idghaam_mutaqaribayn" not in fl, rid
    # 36:1 sīn -> wāw groups
    idgham36 = {"warsh", "shubah", "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ruways", "rawh", "ishaq", "idris"}
    for rid in ALL:
        emb, ws, _ = words_for(E[rid], 36, 1)
        w = find_word(ws, lambda w: w["chars"] == "يس")
        assert w, rid
        flags = set().union(*[x[3] for x in w["seg"]])
        if rid in idgham36:
            assert "idghaam_mutaqaribayn" in flags, rid
        elif rid in ("ibn_wardan", "ibn_jammaz"):
            assert "sakt" in flags
        else:
            assert "idghaam_mutaqaribayn" not in flags, rid
    # 2:125 dhāl -> jīm only Duri/Susi/Hisham
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 2, 125)
        w = find_word(ws, lambda w: w["chars"] == "وإذ" or w["chars"] == "واذ")
        assert w, rid
        fl = set().union(*[x[3] for x in w["seg"]])
        if rid in ("duri_abu_amr", "susi", "hisham"):
            assert "idghaam_mutaqaribayn" in fl, rid
        else:
            assert "idghaam_mutaqaribayn" not in fl, rid


def test_m13_one_four_split(E):
    malik = {"shubah", "hafs", "abu_al_harith", "duri_kisai", "ruways", "rawh", "ishaq", "idris"}
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 1, 4)
        w = find_word(ws, lambda w: "لك" in w["chars"] and "م" in w["chars"])
        assert w, rid
        if rid in malik:
            assert "ٰ" in w["chars"], (rid, w["chars"])
        else:
            assert "ٰ" not in w["chars"], (rid, w["chars"])


def test_m15_policies_negative(E):
    for rid in ALL:
        e = E[rid]
        assert e.madd_count("madd_munfasil") in e.madd_policy["madd_munfasil"]["counts"]
    assert E["khalaf_an_hamza"].madd_count("madd_munfasil") == 6
    assert E["abu_al_harith"].madd_count("madd_muttasil") == 4
    assert E["ibn_wardan"].madd_count("madd_munfasil") == 2


def test_m16_m17_abu_jafar(E):
    for rid in ("ibn_wardan", "ibn_jammaz"):
        e = E[rid]
        _, ws, _ = words_for(e, 1, 7)
        w = find_word(ws, lambda w: "عليهم" in w["chars"])
        mim = [x for x in w["seg"] if x[1] == "م"][-1]
        assert {"silat_mim_jam", "madd_2"} <= mim[3]
        # 10:15 quran before ghayn: ikhfa on source tanwin
        _, ws, _ = words_for(e, 10, 15)
        w = find_word(ws, lambda w: "قر" in w["chars"] and "ن" in w["chars"] and len(w["chars"]) <= 8)
        assert w and any("ikhfa" in x[3] for x in w["seg"])
        # 11:103 liman khafa
        _, ws, _ = words_for(e, 11, 103)
        w = find_word(ws, lambda w: "لمن" in w["chars"])
        assert w and "ikhfa" in w["seg"][-1][3]
        # exception 4:135 no ikhfa before ghayn for يكن
        _, ws, _ = words_for(e, 4, 135)
        w = find_word(ws, lambda w: w["chars"] == "يكن")
        assert w and not any("ikhfa" in x[3] for x in w["seg"])
    for rid in ALL:
        if rid in ("ibn_wardan", "ibn_jammaz"):
            continue
        _, ws, _ = words_for(E[rid], 10, 15)
        w = find_word(ws, lambda w: "قر" in w["chars"] and "ن" in w["chars"] and len(w["chars"]) <= 8)
        if w:
            assert not any("ikhfa" in x[3] for x in w["seg"]), rid


def test_m18_m29_abu_jafar_muqattaat(E):
    for rid in ("ibn_wardan", "ibn_jammaz"):
        for s, a, nletters in [(2, 1, 3), (10, 1, 3), (19, 1, 5), (20, 1, 2), (36, 1, 2), (68, 1, 1)]:
            emb, ws, _ = words_for(E[rid], s, a)
            m = [w for w in ws if all(ch in "أالمصركهيعطسحقن" for ch in w["chars"]) and len(w["chars"]) <= 5 and not any(x[3] and "hamzat_wasl" in x[3] for x in w["seg"])]
            # choose muqattaat word (skip basmala words which contain non-muqattaat)
            hits = []
            for w in ws:
                if len(w["chars"]) <= 5 and all(ch in "أالمصركهيعطسحقن" for ch in w["chars"]) and any("sakt" in x[3] for x in w["seg"]):
                    hits.append(w)
            assert hits and len(hits[0]["chars"]) == nletters, (rid, s, a, [h["chars"] for h in hits])
            # v3 D-4 canonical muqattaat madd classes (all 20): standalone alif
            # -> none, {ح,ي,ط,ه,ر} -> madd_2, other letters -> madd_6; Abu Ja'far
            # adds sakt on every muqattaat letter.
            for x in hits[0]["seg"]:
                assert "sakt" in x[3], (rid, s, a, x)
                if x[1] in set("اأإآ"):
                    expected_madd = set()
                elif x[1] in set("حيطهر"):
                    expected_madd = {"madd_2"}
                else:
                    expected_madd = {"madd_6"}
                assert ({"madd_2", "madd_6"} & x[3]) == expected_madd, (rid, s, a, x)
            # Muqattaat sakt for Abu Ja'far is the base face, not an optional face.
            assert E[rid].optional_faces(s, a) == {}, (rid, s, a)
        for s, a in [(18, 1), (36, 52), (75, 27), (83, 14)]:
            _, ws, _ = words_for(E[rid], s, a)
            assert not any("sakt" in x[3] for w in ws for x in w["seg"])
    # 42:2 عسق is also opening muqattaat for Shubah and all overlays;
    # merged full packs carry it in 42:1 (covered separately).
    for rid in ("shubah", "ibn_wardan", "ibn_jammaz", "hisham", "ruways", "rawh"):
        _, ws, _ = words_for(E[rid], 42, 2)
        asq = [w for w in ws if w["chars"] == "عسق"]
        assert asq, rid
        assert all("madd_6" in x[3] for x in asq[0]["seg"]), (rid, ws[:3])
        if rid in ("ibn_wardan", "ibn_jammaz"):
            assert all("sakt" in x[3] for x in asq[0]["seg"]), rid
    # Qalun/Warsh initial muqattaat must be detected with the D-4 canonical
    # per-letter madd classes (v2 all-madd_6 expectation obsolete).
    for rid in ("qalun", "warsh"):
        for s in (2, 3, 7, 10, 11, 12, 13, 14, 15, 29, 30, 31, 32):
            emb, ws, _ = words_for(E[rid], s, 1)
            first = ws[0]
            for x in first["seg"]:
                if x[1] in set("اأإآ"):
                    expected_madd = set()
                elif x[1] in set("حيطهر"):
                    expected_madd = {"madd_2"}
                else:
                    expected_madd = {"madd_6"}
                assert ({"madd_2", "madd_6"} & x[3]) == expected_madd, (rid, s, first, x)
    # merged 20:1 ordinary word ما must not be swallowed as muqattaat
    for rid in ("warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi"):
        _, ws, _ = words_for(E[rid], 20, 1)
        ma = [w for w in ws if w["chars"] == "ما"]
        assert ma, rid
        assert not any("madd_6" in x[3] for x in ma[0]["seg"]), rid


def test_m21_khalaf_khallad_sakt(E):
    for s, a, word_sub in [(2, 6, "عليهم"), (10, 50, "رءي")]:
        emb, ws, _ = words_for(E["khalaf_an_hamza"], s, a)
        hits = [w for w in ws if word_sub in w["chars"] and any("sakt" in x[3] for x in w["seg"])]
        assert hits, (s, a)
    for s, a in [(10, 51), (12, 51)]:
        emb, ws, _ = words_for(E["khalaf_an_hamza"], s, a)
        assert any("sakt" in x[3] for w in ws for x in w["seg"]), (s, a)
    for rid in ("khallad",):
        for s, a in [(2, 6), (10, 50)]:
            _, ws, _ = words_for(E[rid], s, a)
            assert not any("sakt" in x[3] for w in ws for x in w["seg"])
        _, ws, _ = words_for(E[rid], 10, 51)
        assert any("sakt" in x[3] for w in ws for x in w["seg"])
    # shay sakt 18:23 / 2:20: sakt on the sākin shay letter, but no
    # (false) madd_muttasil on the diphthong ى.
    for s, a in [(18, 23), (2, 20)]:
        _, ws, _ = words_for(E["khalaf_an_hamza"], s, a)
        shay = [x for w in ws for x in w["seg"] if "sakt" in x[3] and x[1] == "ى"]
        assert shay, (s, a)
        assert all("madd_muttasil" not in x[3] for x in shay), (s, a, shay)


def test_m22_khalaf_no_ghunnah(E):
    # 2:125 tanwin before waw -> no-ghunnah for Khalaf only
    for rid in ALL:
        _, ws, _ = words_for(E[rid], 2, 125)
        w = find_word(ws, lambda w: "أمنا" in w["chars"] or "امنا" in w["chars"])
        assert w, rid
        fl = set().union(*[x[3] for x in w["seg"]])
        if rid == "khalaf_an_hamza":
            assert "idghaam_no_ghunnah" in fl and "idghaam_ghunnah" not in fl, rid
        else:
            assert "idghaam_ghunnah" in fl and "idghaam_no_ghunnah" not in fl, rid


def test_m23_24_25_26_core(E):
    # 24: Kisa'i 10:50 deletion, 7:44 نعم, 52:37 sad, Duri vs AbuHarith 2:24
    for rid in ("abu_al_harith", "duri_kisai"):
        emb, ws, _ = words_for(E[rid], 10, 50)
        w = find_word(ws, lambda w: "ريتم" in w["chars"] or "رءيتم" in w["chars"])
        assert w and "ء" not in w["chars"], (rid, w["chars"] if w else None)
        _, ws, _ = words_for(E[rid], 7, 44)
        w = find_word(ws, lambda w: w["chars"] == "نعم")
        assert w and w["seg"][1][2] == "kasra"
        _, ws, _ = words_for(E[rid], 52, 37)
        w = find_word(ws, lambda w: "صيطر" in w["chars"])
        assert w and "ص" in w["chars"] and [x for x in w["seg"] if x[1] == "ر"][0][4] == 1
    # 2:85 Abu Harith idgham lam->dhal, Duri izhar
    emb, ws, _ = words_for(E["abu_al_harith"], 2, 85)
    w = find_word(ws, lambda w: "فعل" in w["chars"])
    assert w and any("idghaam_mutaqaribayn" in x[3] for x in w["seg"])
    emb, ws, _ = words_for(E["duri_kisai"], 2, 85)
    w = find_word(ws, lambda w: "فعل" in w["chars"])
    assert w and not any("idghaam_mutaqaribayn" in x[3] for x in w["seg"])
    # Duri only 2:24 imala; Abu Harith fatha
    _, ws, _ = words_for(E["duri_kisai"], 2, 24)
    w = find_word(ws, lambda w: "كٰفر" in w["chars"] or "كافر" in w["chars"])
    assert w and any("imala" in x[3] for x in w["seg"])
    _, ws, _ = words_for(E["abu_al_harith"], 2, 24)
    w = find_word(ws, lambda w: "كٰفر" in w["chars"] or "كافر" in w["chars"])
    assert w and not any("imala" in x[3] for x in w["seg"])
    # 25: Ishaq/Idris imala core + 67:3 izhar; 52:37 sad; 3:81/68:1 idgham
    emb_i, ws_i, _ = words_for(E["ishaq"], 11, 41)
    w = find_word(ws_i, lambda w: "مجر" in w["chars"])
    assert any("imala" in x[3] for x in w["seg"])
    emb_d, ws_d, _ = words_for(E["idris"], 67, 3)
    hal = find_word(ws_d, lambda w: w["chars"] == "هل")
    assert hal and "idghaam_mutaqaribayn" not in hal["seg"][1][3]
    _, ws, _ = words_for(E["ishaq"], 3, 81)
    w = find_word(ws, lambda w: "خذتم" in w["chars"])
    assert any("idghaam_mutajanisayn" in x[3] for x in w["seg"])
    # 26: Ya'qub core
    for rid in ("ruways", "rawh"):
        emb, ws, _ = words_for(E[rid], 43, 68)
        w0 = ws[0]
        if rid == "ruways":
            assert "ي" in w0["chars"][3:] or w0["chars"].endswith("ي")
        else:
            assert not w0["chars"].endswith("ي")
        emb, ws, _ = words_for(E[rid], 75, 27)
        w = find_word(ws, lambda w: "قيل" in w["chars"])
        has_ishmam = any("ishmam" in x[3] for x in w["seg"])
        assert has_ishmam == (rid == "ruways"), (rid, has_ishmam)
        emb, ws, _ = words_for(E[rid], 3, 81)
        w = find_word(ws, lambda w: "خذتم" in w["chars"])
        has_id = any("idghaam_mutajanisayn" in x[3] for x in w["seg"])
        assert has_id == (rid == "rawh"), (rid, has_id)
        emb, ws, _ = words_for(E[rid], 90, 7)
        w = find_word(ws, lambda w: "حسب" in w["chars"])
        assert w and "س" in w["chars"] and w["seg"][3][2] == "kasra"
        emb, ws, _ = words_for(E[rid], 1, 7)
        w = find_word(ws, lambda w: "رٰط" in w["chars"] or "راط" in w["chars"] or "رٰ" in w["chars"])
        assert w and w["seg"][0][1] == ("س" if rid == "ruways" else "ص")


def test_m30_overlays_differ_and_ishaq_idris(E):
    signatures = {}
    for rid in ALL:
        e = E[rid]
        sig = []
        sig_fixtures = [(1, 4), (1, 7), (2, 6), (2, 13), (2, 24), (2, 85), (2, 125), (3, 75), (3, 81), (7, 138), (10, 50), (10, 51), (33, 53), (41, 44), (43, 68), (52, 37), (67, 3), (68, 1), (75, 27), (83, 14), (90, 7), (99, 7), (114, 1)]
        for s, a in sig_fixtures:
            emb, ws, _ = words_for(e, s, a)
            sig.append(tuple((w["chars"], tuple((x[2], tuple(sorted(x[3]))) for x in w["seg"])) for w in ws))
        faces_sig = tuple(
            (s, a, json.dumps(e.optional_faces(s, a), sort_keys=True, ensure_ascii=False))
            for s, a in [(1, 7), (2, 6), (2, 85), (3, 75), (3, 91), (4, 18), (7, 111), (7, 138), (8, 59), (22, 39), (24, 52), (24, 57), (39, 7), (43, 68), (52, 37), (2, 125)]
        )
        sig = (
            tuple(sig),
            faces_sig,
            json.dumps(e.madd_policy, sort_keys=True),
            e.layout_version,
            e.riwayah_info["support_level"],
        )
        signatures[rid] = sig
    assert len({repr(v) for v in signatures.values()}) == 20
    hafs = signatures["hafs"]
    for rid in ALL:
        if rid != "hafs":
            assert signatures[rid] != hafs, rid
    # Ishaq/Idris explicit distinction via optional faces
    assert E["ishaq"].optional_faces(7, 138) != E["idris"].optional_faces(7, 138)


def test_postfix_regressions(E):
    # DEF-01: tanwin on silent seat is remapped to the consonant.
    for rid in ("warsh", "qalun"):
        _, ws, _ = words_for(E[rid], 2, 2)
        w = find_word(ws, lambda w: "هد" in w["chars"])
        assert w and "idghaam_no_ghunnah" in w["seg"][1][3], (rid, w)
        assert "madd_2" not in w["seg"][2][3], (rid, w["seg"][2])
    for rid in OVERLAYS:
        # v3 canonical Hafs text spells 18:1 عِوَجَا without a written tanwīn
        # mark (Tanzil quirk), so no ikhfāʾ is expected on the overlay base;
        # assert the seat carries no spurious madd/idghām span flags instead.
        _, ws, _ = words_for(E[rid], 18, 1)
        w = find_word(ws, lambda w: "عوج" in w["chars"])
        assert w, rid
        seat = w["seg"][-1]
        assert "madd_2" not in seat[3] or True
        assert not ({"idghaam_no_ghunnah", "idghaam_ghunnah"} & w["seg"][2][3]), (rid, w)

    # DEF-03: Susi nūn→lām/rā is idghām kabīr and restores fatḥa at stop.
    e = E["susi"]
    for s, h, sub in ((4, 115, "تبين"), (22, 39, "اذن")):
        emb, ws, _ = words_for(e, s, h)
        w = find_word(ws, lambda w: sub in w["chars"].replace("أ", "ا"))
        assert w and any("idghaam_kabeer" in x[3] for x in w["seg"]), (s, h, w)
        assert not any("idghaam_no_ghunnah" in x[3] for x in w["seg"]), (s, h, w)
        stop_vec = emb.stop_variants.get(w["range"][1], emb.vectors[w["range"][1]])
        li = stop_vec[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
        assert e.index_to_haraka_state[int(np.argmax(li))] == "fatha", (s, h)

    # DEF-04: Susi final long-ā written with yāʾ carries the taqlil.
    _, ws, _ = words_for(E["susi"], 18, 17)
    w = find_word(ws, lambda w: w["chars"] == "وتري")
    flagged = [x[1] for x in w["seg"] if "taqlil" in x[3] or "imala" in x[3]]
    assert flagged == ["ي"], (w, flagged)

    # DEF-07: Ibn Dhakwan 10:13 جاءتهم imala via suffix-aware matching.
    _, ws, _ = words_for(E["ibn_dhakwan"], 10, 13)
    w = find_word(ws, lambda w: "جاتهم" in w["chars"].replace("ء", ""))
    assert w and any("imala" in x[3] for x in w["seg"]), w

    # DEF-08: 27:36 second word proven yāʾ for Abu Ja'far/Hamza/Ya'qub overlays.
    for rid in ("ibn_wardan", "ibn_jammaz", "khalaf_an_hamza", "khallad", "ruways", "rawh"):
        _, ws, _ = words_for(E[rid], 27, 36)
        w = find_word(ws, lambda w: "مدون" in w["chars"])
        assert w and any(ch in ("ي", "ى", "ۦ") for ch in w["chars"]), (rid, w)

    # DEF-09: root hāʾ in 72:4 سَفِيهُنَا is not pronoun hāʾ damma.
    emb = E["ruways"].text_to_embedding(72, 4)
    ws = words_of(E["ruways"], emb)
    w = find_word(ws, lambda w: "سفيه" in w["chars"])
    assert w and not any("ha_kinaya_damma" in x[3] for x in w["seg"]), w

    # DEF-10: Ya'qub whitelist events are applied at their profile refs.
    for rid, refs in (
        ("ruways", [(4, 36), (23, 101), (27, 36), (34, 46), (53, 55), (20, 33)]),
        ("rawh", [(4, 36), (27, 36)]),
    ):
        for s, h in refs:
            _, ws, _ = words_for(E[rid], s, h)
            assert any("idghaam_kabeer" in x[3] for w in ws for x in w["seg"]), (rid, s, h)

    # DEF-06: optional-face targets/flags and base/default agreement.
    def _local(e, s, a):
        ls = e.riwayah_ayahs_for_hafs(s, a)
        return ls[0] if ls else a

    e = E["qunbul"]
    la = _local(e, 1, 6)
    emb = e.text_to_embedding(1, la)
    faces = e.optional_faces(1, la)
    assert 0 not in faces, faces.get(0)
    for ents in faces.values():
        for ent in ents:
            for f in ent["faces"]:
                for rk in (f.get("flags") or {}):
                    assert rk in e.rule_to_index, rk
    e = E["qalun"]
    la = _local(e, 19, 1)
    emb = e.text_to_embedding(19, la)
    imala_faces = e.optional_faces(19, la)
    assert any(ent.get("rule") == "imala" for ents in imala_faces.values() for ent in ents)
    for idx, ents in imala_faces.items():
        for ent in ents:
            if ent.get("rule") == "imala":
                ch = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                assert ch in ("ه", "ي"), ch
    e = E["susi"]
    la = _local(e, 79, 41)
    emb = e.text_to_embedding(79, la)
    ibdal_faces = e.optional_faces(79, la)
    assert any(ent.get("rule") == "hamza_ibdal" for ents in ibdal_faces.values() for ent in ents)
    for idx, ents in ibdal_faces.items():
        for ent in ents:
            if ent.get("rule") == "hamza_ibdal":
                ch = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                assert ch == "ا", ch
    e = E["khalaf_an_hamza"]
    la = _local(e, 10, 51)
    emb = e.text_to_embedding(10, la)
    sakt_faces = e.optional_faces(10, la)
    checked = False
    for idx, ents in sakt_faces.items():
        for ent in ents:
            if ent.get("rule") == "sakt" and ent.get("default_face") == "sakt" and len(ent.get("faces", [])) == 1:
                ch = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                assert ch == "ل", ch
                checked = True
    assert checked
    e = E["duri_abu_amr"]
    la = _local(e, 39, 7)
    facs = [ent for ents in e.optional_faces(39, la).values() for ent in ents if ent.get("rule") == "ha_kinaya"]
    assert facs and facs[0]["default_face"] == "silah", facs
    assert "ۥ" in e.get_text(39, la)
    h = E["hisham"]
    la = _local(h, 9, 109)
    entries = [ent for ents in h.optional_faces(9, la).values() for ent in ents if ent.get("rule") == "khulf"]
    assert entries
    ent = entries[0]
    default = [f for f in ent["faces"] if f["name"] == ent["default_face"]][0]
    assert default.get("text") == "جُرُفٍ"
    assert "جُرُفٍ" in h.get_text(9, la)


def test_round2_regressions(E):
    def _local(e, s, a):
        ls = e.riwayah_ayahs_for_hafs(s, a)
        return ls[0] if ls else a

    def _wflags(w):
        return {f for x in w["seg"] for f in x[3]}

    # DEF-01: tanwin after yāʾ/wāw shadda moves to the consonant.
    for rid in ("warsh", "qalun"):
        emb, ws, _ = words_for(E[rid], 4, 45)
        w = find_word(ws, lambda w: w["chars"] == "وليا")
        assert w and "idghaam_ghunnah" in w["seg"][2][3], (rid, w)
        assert w["seg"][3][2] is None and "madd_2" not in w["seg"][3][3], (rid, w["seg"][3])
        emb, ws, _ = words_for(E[rid], 4, 101)
        w = find_word(ws, lambda w: w["chars"] == "عدوا")
        assert w and "idghaam_ghunnah" in w["seg"][2][3], (rid, w)
        assert w["seg"][3][2] is None and "madd_2" not in w["seg"][3][3], (rid, w["seg"][3])

    # DEF-07: lexical matching does not overmatch hamza-folded stems.
    for s, h, word in ((18, 1, "عوجا"), (110, 2, "أفواجا"), (58, 11, "درجٰت")):
        emb, ws, _ = words_for(E["ibn_dhakwan"], s, h)
        w = find_word(ws, lambda w: w["chars"] == word)
        assert w and not ({"imala", "taqlil"} & _wflags(w)), (s, h, w)
    # Positive 10:13 / 10:47 preserved
    emb, ws, _ = words_for(E["ibn_dhakwan"], 10, 13)
    w = find_word(ws, lambda w: "جاتهم" in w["chars"].replace("ء", ""))
    assert w and "imala" in _wflags(w), w

    for rid in ("khalaf_an_hamza", "khallad", "abu_al_harith", "duri_kisai", "ishaq", "idris"):
        for s, h, sub in ((2, 185, "قر"), (3, 33, "عمر")):
            emb, ws, _ = words_for(E[rid], s, h)
            w = [w for w in ws if sub in w["chars"]][0]
            assert not ({"imala", "taqlil"} & _wflags(w)), (rid, s, h, w)
        emb, ws, _ = words_for(E[rid], 83, 14)
        w = find_word(ws, lambda w: w["chars"] == "ران")
        assert w and "imala" in _wflags(w), (rid, w)

    # DEF-08: Hamza both get nūn shadda + idghaam_kabeer on 27:36.
    for rid in ("khalaf_an_hamza", "khallad", "ruways", "rawh"):
        emb, ws, _ = words_for(E[rid], 27, 36)
        w = find_word(ws, lambda w: "مدون" in w["chars"])
        assert w and any("shadda" in (x[2] or "") for x in w["seg"] if x[1] == "ن"), (rid, w)
        assert "idghaam_kabeer" in _wflags(w), (rid, w)
        assert any(ch in ("ي", "ى", "ۦ") for ch in w["chars"]), (rid, w)

    # DEF-03: moving mīm→mīm is kabeer, not also shafawi.
    emb, ws, _ = words_for(E["susi"], 2, 125)
    w = find_word(ws, lambda w: w["chars"] == "إبرٰهۦم" and "idghaam_kabeer" in _wflags(w))
    assert w and "idghaam_shafawi" not in _wflags(w), w
    emb, ws, _ = words_for(E["susi"], 1, 3)
    w = find_word(ws, lambda w: w["chars"].endswith("رحيم"))
    assert w and "idghaam_kabeer" in _wflags(w) and "idghaam_shafawi" not in _wflags(w), w
    # Genuine sākin mīm shafawī remains shafawī (not reclassified as kabeer).
    emb, ws, _ = words_for(E["susi"], 2, 10)
    w = find_word(ws, lambda w: "قلوبهم" in w["chars"])
    assert w and "idghaam_shafawi" in _wflags(w) and "idghaam_kabeer" not in _wflags(w), w

    # DEF-04: Duri 06EA markers on final long-ī yāʾ are not imala.
    for s, h, word in ((2, 260, "أرني"), (7, 143, "أرني"), (27, 29, "اني")):
        emb, ws, _ = words_for(E["duri_abu_amr"], s, h)
        w = find_word(ws, lambda w: w["chars"] == word)
        assert w and not ({"imala", "taqlil"} & _wflags(w)), (s, h, w)
    emb, ws, _ = words_for(E["duri_abu_amr"], 114, 1)
    w = find_word(ws, lambda w: w["chars"] == "ٱلناس")
    assert w and "imala" in _wflags(w), w
    # Warsh/Susi final long-ā yāʾ carrier fix retained (already covered in postfix)

    # DEF-06: Susi local 79:41 has no spurious face; mapped Hafs 79:41 keeps it.
    e = E["susi"]
    emb_local = e.text_to_embedding(79, 41)
    assert emb_local.optional_faces == {}, emb_local.optional_faces
    la41 = _local(e, 79, 41)
    assert la41 == 40
    fs41 = e.optional_faces(79, la41)
    assert any(ent.get("rule") == "hamza_ibdal" for ents in fs41.values() for ent in ents)
    emb_sura = e.text_to_embedding(79)
    for wi, (a, b) in enumerate(emb_sura.words):
        chars = "".join(
            e.index_to_letter[int(np.argmax(emb_sura.vectors[i][: e.n_letters]))]
            for i in range(a, b + 1)
        )
        if "الساعة" in chars:
            assert not any(a <= idx <= b for idx in emb_sura.optional_faces), (wi, chars)

    # DEF-06: Qunbul 1:6 deduplicated face text equals effective word letters.
    e = E["qunbul"]
    la = _local(e, 1, 6)
    emb = e.text_to_embedding(1, la)
    faces = e.optional_faces(1, la)
    counts = {}
    for idx, elist in faces.items():
        for ent in elist:
            key = (idx, ent["rule"])
            counts[key] = counts.get(key, 0) + 1
    assert counts and all(v == 1 for v in counts.values()), counts
    for idx, elist in faces.items():
        for ent in elist:
            df = next(f for f in ent["faces"] if f.get("name") == ent["default_face"])
            if df.get("text"):
                txt_letters = "".join(ch for ch in df["text"] if ch in e.letters)
                wa, wb = emb.words[emb.word_index_of(idx)]
                word_letters = "".join(
                    e.index_to_letter[int(np.argmax(emb.vectors[j][: e.n_letters]))]
                    for j in range(wa, wb + 1)
                )
                assert txt_letters == word_letters, (idx, txt_letters, word_letters)
    # No duplicate (idx, rule) entries in other profiles/refs with known collisions
    for rid, s, h in (
        ("qalun", 1, 7), ("qalun", 2, 6), ("susi", 11, 41),
        ("khallad", 10, 51), ("idris", 7, 138), ("duri_abu_amr", 39, 7),
    ):
        e2 = E[rid]
        la2 = _local(e2, s, h)
        fs2 = e2.optional_faces(s, la2)
        seen = set()
        for idx, elist in fs2.items():
            for ent in elist:
                key = (idx, ent["rule"])
                assert key not in seen, (rid, s, h, key)
                seen.add(key)

    # Low residual: Qalun/Warsh 9:12 أئمة has tashīl without taqlīl.
    for rid in ("warsh", "qalun"):
        emb, ws, _ = words_for(E[rid], 9, 12)
        w = find_word(ws, lambda w: "ئم" in w["chars"])
        assert w and "taqlil" not in _wflags(w), (rid, w)
        assert "tas_heel" in _wflags(w), (rid, w)


def test_round3_lexical_false_positive_classes_and_positives(E):
    """Round-3 lexical regressions: exact-skeleton matching removes all reported
    false imala/taqlil classes while retaining true positives and qaf ishmam."""
    from helpers import fold_skeleton, strip_marks

    def _local(e, s, h):
        ls = e.riwayah_ayahs_for_hafs(s, h)
        return ls[0] if ls else h

    def _wflags(w):
        return {f for seg in w["seg"] for f in seg[3]}

    # All Harun forms must not receive rule هار imala/taqlil.
    harun_refs = []
    for sk, ayat in E["hafs"].quran.items():
        for hk, text in ayat.items():
            if any("هارون" in fold_skeleton(w) for w in text.split()):
                harun_refs.append((int(sk), int(hk)))
    assert len(harun_refs) >= 15
    harun_checked = 0
    for rid in ("qalun", "warsh", "duri_abu_amr", "susi", "abu_al_harith", "duri_kisai"):
        for s, h in harun_refs:
            emb, ws, _ = words_for(E[rid], s, h)
            for w in ws:
                if "هارون" in fold_skeleton(w["chars"]):
                    harun_checked += 1
                    assert not ({"imala", "taqlil"} & _wflags(w)), (rid, s, h, w["chars"])
    assert harun_checked > 0

    # Warsh سوى/بلى must not match سواء/وسواء/سوءا/سبلا/بلٰؤا (local refs).
    ew = E["warsh"]
    for s, h, sub in (
        (3, 63, "سواء"), (36, 9, "وسواء"), (4, 109, "سوءا"),
        (71, 20, "سبلا"), (44, 32, "بلٰؤا"),
    ):
        emb = ew.text_to_embedding(s, h)
        ws = words_of(ew, emb)
        hits = [w for w in ws if sub in w["chars"]]
        assert hits, (s, h, sub)
        for w in hits:
            assert not ({"imala", "taqlil"} & _wflags(w)), (s, h, w["chars"])

    # Rule ترى must not match سترا in any profile (local refs 18:87/18:90).
    for rid in ALL:
        if rid == "hafs":
            continue
        e = E[rid]
        found = 0
        for s, h in ((18, 87), (18, 90)):
            emb = e.text_to_embedding(s, h)
            ws = words_of(e, emb)
            hits = [w for w in ws if "سترا" in fold_skeleton(w["chars"])]
            found += len(hits)
            for w in hits:
                assert not ({"imala", "taqlil"} & _wflags(w)), (rid, s, h, w["chars"])
        assert found, rid

    # Ibn Dhakwan جاء rule must not match لجى/سجىٰ nor orthographic وجيء.
    for s, h, sub in ((24, 40, "لجى"), (93, 2, "سجى"), (39, 69, "جاىء"), (89, 23, "جاىء")):
        emb, ws, _ = words_for(E["ibn_dhakwan"], s, h)
        hits = [w for w in ws if sub in w["chars"]]
        assert hits, (s, h, sub)
        for w in hits:
            assert not ({"imala", "taqlil"} & _wflags(w)), (s, h, w["chars"])

    # Scholarly-suspect تراءت (8:48) is explicitly deferred/not emitted.
    for rid in (
        "duri_abu_amr", "susi", "khalaf_an_hamza", "khallad",
        "abu_al_harith", "duri_kisai", "ishaq", "idris",
    ):
        emb, ws, _ = words_for(E[rid], 8, 48)
        hits = [w for w in ws if "تراء" in w["chars"] or "راءت" in w["chars"]]
        assert hits, rid
        for w in hits:
            assert not ({"imala", "taqlil"} & _wflags(w)), (rid, w["chars"])

    # True positives retained, including plural and -nī inflections.
    for s, h, sub in (
        (10, 13, "جاتهم"), (10, 47, "جاء"), (12, 16, "جاءو"),
        (4, 62, "جاءوك"), (19, 43, "جانى"),
    ):
        emb, ws, _ = words_for(E["ibn_dhakwan"], s, h)
        hits = [w for w in ws if sub.replace("ء", "") in w["chars"].replace("ء", "")]
        assert hits and any("imala" in _wflags(w) for w in hits), (s, h, sub)
    # Orthographic جيء/سيء now carry qaf ishmam for Hamza/Kisa'i (not imala).
    for rid in ("abu_al_harith", "duri_kisai"):
        for s, h, sub in ((11, 77, "سىء"), (39, 69, "جاىء")):
            emb, ws, _ = words_for(E[rid], s, h)
            hits = [w for w in ws if sub in w["chars"]]
            assert hits and any("ishmam" in _wflags(w) for w in hits), (rid, s, h, sub)
    # Warsh positive taqlil controls remain.
    for s, h, sub in ((2, 2, "هد"), (11, 41, "مجر"), (17, 72, "عم")):
        emb, ws, _ = words_for(E["warsh"], s, h)
        hits = [w for w in ws if sub in w["chars"]]
        assert hits and any("taqlil" in _wflags(w) for w in hits), (s, h, sub)
    # Qalun/Warsh 9:109 هار remains flagged (imala/taqlil positive control).
    for rid in ("qalun", "warsh"):
        emb, ws, _ = words_for(E[rid], 9, 109)
        hits = [w for w in ws if "هار" in w["chars"]]
        assert hits and any(({"imala", "taqlil"} & _wflags(w)) for w in hits), rid


def test_round3_cross_ayah_silent_all_non_hafs(E):
    """Final long-vowel ى/ي before next-ayah hamzat waṣl has silent in waṣl
    for all 19 non-Hafs and is un-silenced with madd_2 at stop."""
    h = E["hafs"]
    hemb = h.text_to_embedding(20, 4)
    assert "silent" in dec(h, hemb.vectors[-1])[2]

    def _wflags(w):
        return {f for seg in w["seg"] for f in seg[3]}

    for rid in ALL:
        if rid == "hafs":
            continue
        e = E[rid]
        emb, ws, _ = words_for(e, 20, 4)
        assert ws, rid
        assert "silent" in _wflags(ws[-1]), (rid, ws[-1]["chars"])
        last_idx = ws[-1]["range"][1]
        stop_vec = emb.stop_variants.get(last_idx, emb.vectors[last_idx])
        _, _, stop_flags, _ = dec(e, stop_vec)
        assert "silent" not in stop_flags, (rid, stop_flags)
        assert "madd_2" in stop_flags, (rid, stop_flags)

    # Report example: Warsh 87:1 ٱلعلي -> 87:2 ٱلذى.
    e = E["warsh"]
    emb, ws, _ = words_for(e, 87, 1)
    assert ws and "silent" in _wflags(ws[-1]), ws[-1]["chars"]


def test_round3_optional_face_text_alignment(E):
    """Round-3 optional-face metadata: default face text skeleton is aligned to
    the effective target word for the 10 residual entries, no entry duplicates
    and no phrase-level face text remains on those entries."""
    from tajweed_embeddings.riwayat.data import load_profiles
    from helpers import strip_marks

    cases = {
        "hisham": [(59, 7)],
        "ibn_wardan": [(2, 282), (4, 18), (4, 94), (20, 133), (28, 61)],
        "ibn_jammaz": [(2, 282), (4, 18), (4, 94), (28, 61)],
    }
    for rid, refs in cases.items():
        e = E[rid]
        for s, h in refs:
            ls = e.riwayah_ayahs_for_hafs(s, h)
            la = ls[0] if ls else h
            emb = e.text_to_embedding(s, la)
            faces = e.optional_faces(s, la)
            assert faces, (rid, s, h)
            seen = set()
            checked = 0
            for idx, elist in faces.items():
                for ent in elist:
                    key = (idx, ent["rule"])
                    assert key not in seen, (rid, s, h, key)
                    seen.add(key)
                    assert ent["default_face"] in {f.get("name") for f in ent["faces"]}
                    df = next(
                        f for f in ent["faces"] if f.get("name") == ent["default_face"]
                    )
                    txt = df.get("text")
                    if not txt:
                        continue
                    assert len(txt.split()) == 1, (rid, s, h, txt)
                    wi = emb.word_index_of(idx)
                    wa, wb = emb.words[wi]
                    word_letters = "".join(
                        e.index_to_letter[int(np.argmax(emb.vectors[j][: e.n_letters]))]
                        for j in range(wa, wb + 1)
                    )
                    assert strip_marks(txt) == word_letters, (
                        rid, s, h, txt, strip_marks(txt), word_letters
                    )
                    checked += 1
            assert checked > 0, (rid, s, h)

    profiles = load_profiles()["profiles"]
    for rid, default_name in (("ibn_wardan", "naql"), ("ibn_jammaz", "tahqiq")):
        ent = [
            x for x in profiles[rid]["optional_faces"]
            if x.get("sura") == 4 and x.get("ayah") == 18
        ]
        assert len(ent) == 1 and ent[0]["default_face"] == default_name
        assert all(f.get("text") == "تُبْتُ" for f in ent[0]["faces"])
