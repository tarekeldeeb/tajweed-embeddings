# v3 port of legacy `test/test_riwayat_secondary.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""S-01..S-18 secondary (waqf/ibtida') tests."""
import numpy as np
import pytest

from tajweed_embeddings import TajweedEmbedder
from tajweed_embeddings.riwayat.registry import available_riwayat

ALL = available_riwayat()


@pytest.fixture(scope="module")
def E():
    return {rid: TajweedEmbedder(rid) for rid in ALL}


def dec(e, v):
    li = int(np.argmax(v[: e.n_letters]))
    letter = e.index_to_letter[li]
    h = v[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
    state = e.index_to_haraka_state[int(np.argmax(h))] if np.max(h) > 0 else None
    flags = {e.rule_names[j] for j in range(e.n_rules) if v[e.idx_rule_start + j] > 0}
    isti = int(v[e.idx_sifat_start + 3])
    return letter, state, flags, isti


def get_word(e, s, h, pred):
    la = e.riwayah_ayahs_for_hafs(s, h)[0]
    emb = e.text_to_embedding(s, la)
    for wi, (a, b) in enumerate(emb.words):
        seg = [(i,) + dec(e, emb.vectors[i]) for i in range(a, b + 1)]
        txt = "".join(x[1] for x in seg)
        if pred(wi, txt, seg):
            return la, emb, wi, (a, b), seg
    return la, emb, None, None, None


def realized_word(e, emb, wi, kind="stop"):
    a, b = emb.words[wi]
    vectors = list(emb.vectors)
    variants = emb.stop_variants if kind == "stop" else emb.start_variants
    for i in range(a, b + 1):
        if i in variants:
            vectors[i] = variants[i]
    return [(i,) + dec(e, vectors[i]) for i in range(a, b + 1)]


def test_s01_warsh_kama_stop(E):
    e = E["warsh"]
    la, emb, wi, rng, seg = get_word(e, 2, 13, lambda w, t, seg: t.startswith("كما"))
    assert wi is not None
    # word 4 in 2:13 local 2:12
    assert any("madd_munfasil" in x[3] for x in realized_word(e, emb, wi, "stop")) is False
    assert any("madd_2" in x[3] for x in realized_word(e, emb, wi, "stop"))


def test_s02_warsh_naql_stop_start(E):
    e = E["warsh"]
    la, emb, wi_q, rng_q, _ = get_word(e, 23, 1, lambda w, t, seg: t == "قد")
    la, emb, wi_a, rng_a, _ = get_word(e, 23, 1, lambda w, t, seg: "فلح" in t)
    stop_q = realized_word(e, emb, wi_q, "stop")
    assert any(x[1] == "د" and x[2] == "sukun" and "naql" not in x[3] for x in stop_q)
    start_a = realized_word(e, emb, wi_a, "start")
    assert any(x[1] == "أ" and x[2] == "fatha" and "naql" not in x[3] and "silent" not in x[3] for x in start_a)
    # 23:1 first two words six letters total
    assert emb.words[1][1] - emb.words[0][0] + 1 == 6


def test_s03_susi_kabeer_stop_start(E):
    e = E["susi"]
    la = e.riwayah_ayahs_for_hafs(1, 4)[0]
    emb = e.text_to_embedding(1, la - 1, count=2)
    # source word 1 الرحيم, target word 2 ملك
    rahim_i = None
    malik_i = None
    for wi, (a, b) in enumerate(emb.words):
        txt = "".join(dec(e, emb.vectors[i])[0] for i in range(a, b + 1))
        if "رحيم" in txt:
            rahim_i = wi
        if txt and "ملك" in txt and malik_i is None:
            malik_i = wi
    assert rahim_i is not None and malik_i is not None
    src = emb.words[rahim_i][1]
    assert "idghaam_kabeer" in dec(e, emb.vectors[src])[2]
    assert src in emb.stop_variants
    _, st, fl, _ = dec(e, emb.stop_variants[src])
    assert "idghaam_kabeer" not in fl and st == "kasra"
    tgt = emb.words[malik_i][0]
    assert dec(e, emb.vectors[tgt])[1].endswith("_shadda")
    if tgt in emb.start_variants:
        _, st2, fl2, _ = dec(e, emb.start_variants[tgt])
        assert not (st2 or "").endswith("_shadda")
    # Duri negative
    ed = E["duri_abu_amr"]
    embd = ed.text_to_embedding(1, ed.riwayah_ayahs_for_hafs(1, 4)[0] - 1, count=2)
    assert not any("idghaam_kabeer" in dec(ed, v)[2] for v in embd.vectors)


def test_s04_stop_silah_and_susi_kabeer(E):
    # Bazzi 2:2 hā silah stop
    e = E["bazzi"]
    la, emb, wi, rng, seg = get_word(e, 2, 2, lambda w, t, seg: "فيه" in t)
    stop = realized_word(e, emb, wi, "stop")
    h = [x for x in stop if x[1] == "ه"][0]
    glyph = [x for x in stop if x[1] in ("ۥ", "ۦ")]
    assert h[2] == "sukun"
    if glyph:
        assert glyph[0][2] is None and "silent" in glyph[0][3]
        assert not ({"madd_2", "madd_munfasil"} & glyph[0][3])
    # Susi 2:2 kabeer cleared + sukun
    es = E["susi"]
    la, embs, wis, rngs, _ = get_word(es, 2, 2, lambda w, t, seg: "فيه" in t)
    stop_s = realized_word(es, embs, wis, "stop")
    h_s = [x for x in stop_s if x[1] == "ه"][0]
    assert "idghaam_kabeer" not in h_s[3] and h_s[2] == "sukun"


def test_s05_warsh_taqlil_stop_and_s06_sifat(E):
    e = E["warsh"]
    for s, a, pred in [(2, 2, lambda w, t, seg: "هدى" in t), (11, 41, lambda w, t, seg: "مجر" in t)]:
        la, emb, wi, rng, seg = get_word(e, s, a, pred)
        assert wi is not None
        realized = realized_word(e, emb, wi, "stop")
        assert any("taqlil" in x[3] for x in realized), (s, a)
    # S-06 4:35 stop rā tarqiq; 2:3 lam taghliz; 108:2 no taghliz
    la, emb, wi, rng, seg = get_word(e, 4, 35, lambda w, t, seg: "خبير" in t)
    realized = realized_word(e, emb, wi, "stop")
    ra = [x for x in realized if x[1] == "ر"][-1]
    assert ra[4] == 0
    la, emb, wi, rng, seg = get_word(e, 2, 3, lambda w, t, seg: "صلو" in t)
    realized = realized_word(e, emb, wi, "stop")
    lam = [x for x in realized if x[1] == "ل"][-1]
    assert "lam_taghliz" in lam[3] and lam[4] == 1
    la, emb, wi, rng, seg = get_word(e, 108, 2, lambda w, t, seg: "فصل" in t)
    realized = realized_word(e, emb, wi, "stop")
    assert not any("lam_taghliz" in x[3] for x in realized)


def test_s07_silat_mim_stop(E):
    for rid in ("bazzi", "qunbul", "ibn_wardan", "ibn_jammaz", "warsh", "qalun"):
        e = E[rid]
        la, emb, wi, rng, seg = get_word(e, 1, 7, lambda w, t, seg: "عليهم" in t)
        stop = realized_word(e, emb, wi, "stop")
        mim = [x for x in stop if x[1] == "م"][-1]
        assert "silat_mim_jam" not in mim[3], (rid, mim)
        assert not ({"madd_2", "madd_munfasil", "madd_6"} & mim[3]), (rid, mim)
        if rid in ("bazzi", "qunbul"):
            glyph = [x for x in stop if x[1] in ("ۥ", "ۦ")]
            assert glyph and glyph[0][2] is None and "silent" in glyph[0][3]
    # 2:216 negative all
    for rid in ALL:
        e = E[rid]
        la, emb, wi, rng, seg = get_word(e, 2, 216, lambda w, t, seg: "عليكم" in t)
        assert wi is not None
        stop = realized_word(e, emb, wi, "stop")
        assert not any("silat_mim_jam" in x[3] for x in stop)


def test_s08_sakt_stop_start_negative(E):
    for rid in ("khalaf_an_hamza", "khallad", "hafs"):
        e = E[rid]
        for s, a in [(2, 6), (10, 50), (10, 51)]:
            la = e.riwayah_ayahs_for_hafs(s, a)[0]
            emb = e.text_to_embedding(s, la)
            for wi, (x, y) in enumerate(emb.words):
                realized = realized_word(e, emb, wi, "stop")
                if rid != "hafs" and (s, a) in ((2, 6), (10, 50)):
                    assert not any("sakt" in t[3] for t in realized), (rid, s, a, wi, "stop")
            if rid != "hafs":
                for idx, vec in emb.start_variants.items():
                    assert "sakt" not in dec(e, vec)[2], (rid, s, a, idx)
    # four Hafs positions never sakt for non-Hafs (v3: Hafs itself DOES emit
    # the sakt bit there — H-10/H-15 — so exclude it from the negative loop).
    for rid in ALL:
        if rid == "hafs":
            continue
        e = E[rid]
        for s, a in [(18, 1), (36, 52), (75, 27), (83, 14)]:
            la = e.riwayah_ayahs_for_hafs(s, a)[0]
            emb = e.text_to_embedding(s, la)
            assert not any("sakt" in dec(e, v)[2] for v in emb.vectors), (rid, s, a)


def test_s09_imala_stop_preserved(E):
    cases = [
        ("warsh", 11, 41, "مجر", "taqlil"),
        ("warsh", 17, 72, "عم", "taqlil"),
        ("khalaf_an_hamza", 17, 72, "عم", "imala"),
        ("abu_al_harith", 83, 14, "ران", "imala"),
        ("shubah", 17, 72, "عم", "imala"),
    ]
    for rid, s, a, sub, flag in cases:
        e = E[rid]
        la, emb, wi, rng, seg = get_word(e, s, a, lambda w, t, seg: sub in t)
        assert wi is not None
        realized = realized_word(e, emb, wi, "stop")
        assert any(flag in x[3] for x in realized), (rid, s, a)


def test_s12_yaqub_yaat_stop(E):
    for rid, expected in (("ruways", True), ("rawh", False)):
        e = E[rid]
        la, emb, wi, rng, seg = get_word(e, 43, 68, lambda w, t, seg: True if w == 0 else False)
        stop = realized_word(e, emb, wi, "stop")
        chars = "".join(x[1] for x in stop)
        assert chars.endswith("ي") == expected, (rid, chars)
    # Hafs 27:36 regression pinned to the frozen pre-v2.3 Hafs text
    e = TajweedEmbedder("hafs")
    assert e.get_text(27, 36) == (
        "فَلَمَّا جَآءَ سُلَيْمَٰنَ قَالَ أَتُمِدُّونَنِ بِمَالٍ فَمَآ ءَاتَىٰنِۦَ "
        "ٱللَّهُ خَيْرٌ مِّمَّآ ءَاتَىٰكُم بَلْ أَنتُم بِهَدِيَّتِكُمْ تَفْرَحُونَ"
    )


def test_s16_hisham_ibn_dhakwan_silah_stop(E):
    h = E["hisham"]
    assert h.optional_faces(3, 75), "Hisham 3:75 optional silah face expected"
    idk = E["ibn_dhakwan"]
    la, emb, wi, rng, seg = get_word(idk, 3, 75, lambda w, t, seg: ("ود" in t or "ؤد" in t) and "ه" in t)
    stop = realized_word(idk, emb, wi, "stop")
    h_stop = [x for x in stop if x[1] == "ه"][-1]
    assert h_stop[2] == "sukun"
    glyph = [x for x in stop if x[1] in ("ۥ", "ۦ")]
    assert not glyph or (glyph[0][2] is None and "silent" in glyph[0][3])
    # Hisham 39:7 stop silah if glyph present; base no glyph optional metadata
    assert h.optional_faces(39, 7) is not None
    # Hisham waqf hamza deferred limitations
    assert any("waqf on hamza" in lim.lower() for lim in h.riwayah_info["limitations"])


def test_s17_four_positions_stop_start(E):
    for rid in ALL:
        e = E[rid]
        # 83:14 bal stop clears idgham flag, restores lām sukun; 75:27 man stop restores nūn sukun
        if rid != "hafs":
            la, emb, wi, rng, seg = get_word(e, 83, 14, lambda w, t, seg: t == "بل")
            stop = realized_word(e, emb, wi, "stop")
            lam = [x for x in stop if x[1] == "ل"][0]
            assert "idghaam_no_ghunnah" not in lam[3], rid
            assert lam[2] == "sukun", (rid, lam)
            la, emb, wi, rng, seg = get_word(e, 75, 27, lambda w, t, seg: t == "من")
            stop = realized_word(e, emb, wi, "stop")
            nun = [x for x in stop if x[1] == "ن"][0]
            assert "idghaam_no_ghunnah" not in nun[3], rid
            assert nun[2] == "sukun", (rid, nun)
        else:
            # legacy pause6 present at 75:27/83:14
            for s, a in ((75, 27), (83, 14)):
                emb = e.text_to_embedding(s, a)
                cats = [int(round(v[e.idx_pause_start])) + 2 * int(round(v[e.idx_pause_start + 1])) + 4 * int(round(v[e.idx_pause_start + 2])) for v in emb.vectors]
                assert 6 in cats


def test_s18_shared_stop_start_invariants(E):
    # Shared hā silah / silat mim / madd arid invariants across all 20
    for rid in ALL:
        e = E[rid]
        for s, a in [(2, 2), (2, 6), (25, 69), (39, 7), (114, 1)]:
            la = e.riwayah_ayahs_for_hafs(s, a)
            if not la:
                continue
            emb = e.text_to_embedding(s, la[0])
            assert len(emb.stop_variants) > 0 and len(emb.start_variants) > 0, (rid, s, a)
            for idx, vec in emb.stop_variants.items():
                assert 0 <= idx < len(emb), (rid, idx)
                assert vec.shape == (e.embedding_dim,)
                assert set(np.unique(vec[e.idx_rule_start :])) <= {0.0, 1.0}
            for idx, vec in emb.start_variants.items():
                assert 0 <= idx < len(emb), (rid, idx)
                assert vec.shape == (e.embedding_dim,)
                assert set(np.unique(vec[e.idx_rule_start :])) <= {0.0, 1.0}
            realized = emb.realize(stop_words=[0])
            assert len(realized) == len(emb)


def test_stretch_deferred_documented(E):
    for rid in ALL:
        if rid == "hafs":
            continue
        info = E[rid].riwayah_info
        deferred_list = info.get("deferred_rules", [])
        assert deferred_list, rid
        deferred = " ".join(deferred_list)
        for needle in ("waqf on hamza", "ha al-sakt", "kisa'i ha al-ta'nith"):
            assert needle in deferred.lower(), (rid, needle)
        # Deferred stop features are never claimed as implemented.
        assert "ha al-sakt" not in " ".join(info.get("supported_rules", [])).lower(), rid
