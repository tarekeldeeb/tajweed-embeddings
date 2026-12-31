"""Regression and characterization tests for the Hafs defect review follow-up.

Extended-engine fixes:
* overlays: ى with sukūn is not a madd carrier (2:20 شىء);
* 7 full packs: final long-vowel ي before hamzat waṣl is silent (2:11/2:256);
* all 19 non-Hafs: start variants re-evaluate contextual ṣifāt after
  hamzat-waṣl vocalization (ٱرْ... with kasra → light rāʾ).

Frozen Hafs-legacy characterization (golden/184 tests unchanged):
* tatweel word splitting, missing primary ṣila madd flags, missing
  ayah-initial hamzat_wasl primary flag, 2:86 silent-wāw madd_2, 10:51 farq.
"""
import numpy as np
import pytest

from tajweed_embeddings import TajweedEmbedder
from tajweed_embeddings.riwayat.registry import available_riwayat

OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]
FULL_EXT = ["warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"]
NON_HAFS = FULL_EXT + OVERLAYS


def dec(e, vec):
    li = int(np.argmax(vec[: e.n_letters]))
    letter = e.index_to_letter[li]
    hs = vec[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
    state = e.index_to_haraka_state[int(np.argmax(hs))] if hs.sum() > 0 else None
    isti = int(round(vec[e.idx_sifat_start + 3]))
    flags = {e.rule_names[j] for j in range(e.n_rules) if vec[e.idx_rule_start + j] > 0}
    return letter, state, isti, flags


def words_dec(e, emb):
    out = []
    for wi, (a, b) in enumerate(emb.words):
        seg = [(i,) + dec(e, emb.vectors[i]) for i in range(a, b + 1)]
        out.append({"wi": wi, "range": (a, b), "chars": "".join(x[1] for x in seg), "seg": seg})
    return out


def _local(e, s, a):
    ls = e.riwayah_ayahs_for_hafs(s, a)
    return ls[0] if ls else a


@pytest.fixture(scope="module")
def E():
    return {rid: TajweedEmbedder(rid) for rid in available_riwayat()}


def test_ext_overlays_diphthong_alif_maqsura_no_madd(E):
    # Item 7 analogue: overlays use Hafs base شىء with ى sākin; it is a
    # diphthong consonant, never a madd carrier.
    for rid in OVERLAYS:
        e = E[rid]
        la = _local(e, 2, 20)
        emb = e.text_to_embedding(2, la)
        hits = []
        for w in words_dec(e, emb):
            for idx, letter, state, _isti, flags in w["seg"]:
                if letter in ("ى", "ي") and state == "sukun":
                    hits.append((idx, letter, flags))
        assert hits, rid
        for idx, letter, flags in hits:
            assert not ({"madd_muttasil", "madd_2", "madd_6", "madd_munfasil"} & flags), (
                rid, idx, letter, flags
            )
    # Hafs legacy remains clean too.
    h = E["hafs"]
    emb = h.text_to_embedding(2, 20)
    for w in words_dec(h, emb):
        for _idx, letter, state, _isti, flags in w["seg"]:
            if letter == "ى" and state == "sukun":
                assert not ({"madd_muttasil", "madd_2"} & flags)


def test_ext_full_packs_long_vowel_ya_silent_before_wasl(E):
    # Item 8 analogue: في before ٱ is silent in waṣl (natural madd_2) and
    # un-silenced at stop.
    for rid in FULL_EXT:
        e = E[rid]
        for s, h in ((2, 11), (2, 256)):
            la = _local(e, s, h)
            emb = e.text_to_embedding(s, la)
            found = False
            for w in words_dec(e, emb):
                last = w["seg"][-1]
                if w["chars"] in ("في", "فى") or (len(w["chars"]) == 2 and w["chars"][0] == "ف" and w["chars"][1] in ("ي", "ى")):
                    found = True
                    idx, letter, state, _isti, flags = last
                    assert state is None, (rid, s, h, w)
                    assert "silent" in flags and "madd_2" in flags, (rid, s, h, w)
                    stop_vec = emb.stop_variants.get(idx, emb.vectors[idx])
                    _l, stop_state, _i, stop_flags = dec(e, stop_vec)
                    assert "silent" not in stop_flags, (rid, s, h, "stop still silent")
                    assert "madd_2" in stop_flags, (rid, s, h, "stop lost madd_2")
                    break
            assert found, (rid, s, h)


def test_ext_start_variant_raa_after_wasl(E):
    # Items 3/13 related: starting at ٱرْ... vocalizes hamzat waṣl with
    # kasra; the following sākin rāʾ must be light (isti'la=0).
    cases = [
        (11, 42, "ركب"),
        (24, 28, "رجع"),
        (77, 48, "ركع"),
        (12, 81, "رجع"),
        (89, 28, "رجع"),
    ]
    for rid in NON_HAFS:
        e = E[rid]
        for s, h, sub in cases:
            la = _local(e, s, h)
            emb = e.text_to_embedding(s, la)
            hit = None
            for w in words_dec(e, emb):
                if sub in w["chars"] and w["chars"].startswith(("ٱر", "ار")):
                    hit = w
                    break
            assert hit is not None, (rid, s, h, sub)
            first_idx = hit["range"][0]
            r_idx = first_idx + 1
            first_vec = emb.start_variants.get(first_idx, emb.vectors[first_idx])
            r_vec = emb.start_variants.get(r_idx, emb.vectors[r_idx])
            fl, fstate, _fisti, _ff = dec(e, first_vec)
            rl, rstate, risti, _rf = dec(e, r_vec)
            assert fl == "أ" and fstate == "kasra", (rid, s, h, fl, fstate)
            assert rl == "ر" and rstate == "sukun" and risti == 0, (
                rid, s, h, rl, rstate, risti
            )
        # 38:42 ٱركض has damma start; heavy r remains correct.
        la = _local(e, 38, 42)
        emb = e.text_to_embedding(38, la)
        hit = next(w for w in words_dec(e, emb) if w["chars"].startswith(("ٱركض", "اركض")))
        first_idx = hit["range"][0]
        r_idx = first_idx + 1
        fvec = emb.start_variants.get(first_idx, emb.vectors[first_idx])
        rvec = emb.start_variants.get(r_idx, emb.vectors[r_idx])
        assert dec(e, fvec)[1] == "damma" and dec(e, rvec)[2] == 1, rid


def test_hafs_legacy_frozen_characterization(E):
    h = E["hafs"]
    # Tatweel splits Hafs legacy words; extended riwayat are single-word.
    for s, a, h_words, ext_words in ((2, 62, 26, 24), (2, 86, 14, 13), (10, 51, 12, 11)):
        assert len(h.text_to_embedding(s, a).words) == h_words
        for rid in NON_HAFS:
            e = E[rid]
            la = _local(e, s, a)
            assert len(e.text_to_embedding(s, la).words) == ext_words, (rid, s, a)
    assert len(h.text_to_embedding(27, 9).words) == 6
    # Hafs primary ṣila glyphs lack madd flags (frozen); stop silences them.
    for s, a, sub in ((2, 37, "إنه"), (11, 42, "بنه"), (2, 80, "عهده")):
        emb = h.text_to_embedding(s, a)
        w = next(w for w in words_dec(h, emb) if sub in w["chars"])
        glyph = next(x for x in w["seg"] if x[1] in ("ۥ", "ۦ"))
        idx, _l, state, _i, flags = glyph
        assert "madd_2" not in flags and "madd_munfasil" not in flags, (s, a, glyph)
        stop = emb.stop_variants.get(idx)
        assert stop is not None
        assert "silent" in dec(h, stop)[3]
    # Hafs primary omits hamzat_wasl at ayah start; start variants correct.
    for s, a, expected_start in ((1, 2, "fatha"), (1, 6, "kasra")):
        emb = h.text_to_embedding(s, a)
        assert "hamzat_wasl" not in dec(h, emb.vectors[0])[3]
        sv = emb.start_variants.get(0, emb.vectors[0])
        assert dec(h, sv)[0] == "أ" and dec(h, sv)[1] == expected_start
    # Hafs 2:86 silent wāw also carries madd_2 (low legacy observation).
    emb = h.text_to_embedding(2, 86)
    w = next(w for w in words_dec(h, emb) if "أول" in w["chars"])
    waw = next(x for x in w["seg"] if x[1] == "و")
    assert "silent" in waw[4] and "madd_2" in waw[4]
    # Madd farq: Hafs has madd_6 on first alif; extended has madd_2/badal.
    hw = next(w for w in words_dec(h, h.text_to_embedding(10, 51)) if "ءال" in w["chars"])
    alif = next(x for x in hw["seg"] if x[1] == "ا")
    assert "madd_6" in alif[4]
    for rid in ("warsh", "hisham", "qalun"):
        e = E[rid]
        la = _local(e, 10, 51)
        emb = e.text_to_embedding(10, la)
        w = next(w for w in words_dec(e, emb) if "ءال" in w["chars"])
        alif = next(x for x in w["seg"] if x[1] == "ا")
        assert "madd_2" in alif[4] and "madd_6" not in alif[4], (rid, alif)
        if rid == "warsh":
            assert "madd_badal" in alif[4]
    # Hafs legacy start-variant rāʾ after ٱر with kasra stays heavy (frozen).
    emb = h.text_to_embedding(11, 42)
    w = next(w for w in words_dec(h, emb) if w["chars"].startswith("ٱر"))
    first_idx = w["range"][0]
    r_idx = first_idx + 1
    assert dec(h, emb.start_variants.get(first_idx, emb.vectors[first_idx]))[1] == "kasra"
    assert dec(h, emb.start_variants.get(r_idx, emb.vectors[r_idx]))[2] == 1
