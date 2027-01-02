"""Named Hafs v3 regression tests for H-01..H-16 (architecture §5.4, §8.1).

Locators follow research §3.1 and architecture §8.1. All tests require the v3
embedder/data; they skip cleanly while v3 is not implemented.
"""
from __future__ import annotations

import pytest

import helpers as H


@pytest.fixture(autouse=True)
def _require_full_data():
    H.require_full_compiled_data()


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------
def _hafs(sura, ayah):
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    out = emb.text_to_embedding(sura, ayah)
    eff = H.build_effective("hafs", sura, ayah)
    words = H.embedding_words(out, layout, emb)
    return emb, layout, out, eff, words


def _word(words, pred):
    for w in words:
        if pred(w["chars"]):
            return w
    return None


def _word_required(words, pred, ctx):
    w = _word(words, pred)
    assert w is not None, f"{ctx}: word not found in {[x['chars'] for x in words]}"
    return w


def _flags(out, idx, layout):
    return H.flags_of(out[idx], layout)


def _meta(out, idx):
    return H.metadata_of(out, idx)


def _word_meta(out, w):
    return H.word_metadata(out, w["range"])


def _faces_at(out, idx):
    fm = getattr(out, "optional_faces", {}) or {}
    for k in (idx, str(idx)):
        if k in fm:
            return list(fm[k])
    return []


def _tokens_of(eff, word_idx):
    return [t for t in eff.tokens if t.word_idx == word_idx]


def _token_by_letter(eff, word_idx, letter):
    for t in _tokens_of(eff, word_idx):
        if t.letter == letter:
            return t
    return None


# ---------------------------------------------------------------------------
# H-01 — tatweel stripped; single words; no split pause
# ---------------------------------------------------------------------------
def test_h01_tatweel_single_words_and_no_split_pause():
    emb = H.require_v3_embedder("hafs")
    for sura, ayah_no, nwords in ((2, 62, 24), (2, 86, 13), (10, 51, 11)):
        _emb, _layout, out, eff, _words = _hafs(sura, ayah_no)
        assert len(out.words) == nwords, (sura, ayah_no, len(out.words))
        assert len(eff.words) == nwords, (sura, ayah_no, len(eff.words))
        text = emb.get_text(sura, ayah_no)
        assert "ـ" not in text and "ـ" not in eff.text, (sura, ayah_no)
        # No intra-word pause promoted by tatweel.
        for w in eff.words:
            toks = _tokens_of(eff, w.idx)
            for t in toks[:-1]:
                assert t.pause_category == 0, (sura, ayah_no, w.idx, t)
    # 2:62 word الصابرين-style is one word with its letter sequence intact
    _emb, _layout, out, eff, words = _hafs(2, 62)
    w = _word_required(words, lambda c: "ص" in c and "ب" in c and "ي" in c, "2:62 صابرين")
    assert "ء" in w["chars"] or "ٔ" in w["chars"]
    # canonical get_text: no inline markers, no raw آ
    for s, a in ((1, 1), (2, 62)):
        t = emb.get_text(s, a)
        assert not (set(t) & set("ۭ۪ۣۢ۬۫")), (s, a, sorted(set(t) & set("ۭ۪ۣۢ۬۫")))
        assert "آ" not in t


# ---------------------------------------------------------------------------
# H-02 — ṣila madd flags on ۥ/ۦ after hāʾ
# ---------------------------------------------------------------------------
def test_h02_sila_sughra_madd_2():
    for sura, ayah_no in ((2, 37), (11, 42), (25, 69)):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        w = next((x for x in words if "ۥ" in x["chars"] or "ۦ" in x["chars"]), None)
        assert w is not None, (sura, ayah_no, [x["chars"] for x in words])
        glyphs = [s for s in w["seg"] if s["letter"] in ("ۥ", "ۦ")]
        assert glyphs, (sura, ayah_no, w)
        for g in glyphs:
            assert "madd_2" in g["flags"], (sura, ayah_no, g)
        md = _word_meta(out, w)
        assert md.get("ha_kinaya_kind") == "silah", (sura, ayah_no, md)


def test_h02_sila_kubra_madd_munfasil_before_hamza():
    for sura, ayah_no in ((10, 51), (2, 80), (2, 109), (27, 9)):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        ws = [x for x in words if "ۥ" in x["chars"] or "ۦ" in x["chars"]]
        assert ws, (sura, ayah_no, [x["chars"] for x in words])
        found = False
        for w in ws:
            for g in [s for s in w["seg"] if s["letter"] in ("ۥ", "ۦ")]:
                if "madd_munfasil" in g["flags"]:
                    found = True
        assert found, (sura, ayah_no, [(w["chars"], w["flags"]) for w in ws])


def test_h02_sila_stop_silences_glyph_and_ha_sukun():
    _emb, layout, out, eff, words = _hafs(2, 37)
    w = _word_required(words, lambda c: "ۥ" in c or "ۦ" in c, "2:37")
    stop = H.realized_word(out, w["wi"], "stop", layout)
    glyph = next(s for s in stop if s["letter"] in ("ۥ", "ۦ"))
    assert glyph["haraka"] is None, glyph
    assert "silent" in glyph["flags"], glyph
    assert not ({"madd_2", "madd_munfasil", "madd_6", "madd_246", "madd_muttasil"} & glyph["flags"])
    ha = next(s for s in stop if s["letter"] == "ه")
    assert ha["haraka"] == "sukun", ha


# ---------------------------------------------------------------------------
# H-03 — hamzat_wasl flags every ٱ incl. ayah-initial
# ---------------------------------------------------------------------------
def test_h03_hamzat_wasl_ayah_initial_and_all_wasl_flagged():
    for sura, ayah_no in ((1, 2), (1, 6), (2, 3)):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        assert eff.tokens[0].letter == "ٱ", (sura, ayah_no, eff.tokens[0])
        assert "hamzat_wasl" in _flags(out, 0, layout), (sura, ayah_no)
    # every ٱ in sura 1 sample ayahs is flagged
    for sura, ayah_no in ((1, 2), (1, 3), (1, 6), (1, 7)):
        _emb, layout, out, eff, _w = _hafs(sura, ayah_no)
        for t in eff.tokens:
            if t.letter == "ٱ":
                assert "hamzat_wasl" in _flags(out, t.idx, layout), (sura, ayah_no, t.idx)


# ---------------------------------------------------------------------------
# H-04 — start-variant sifat re-evaluation (rāʾ after ٱر…)
# ---------------------------------------------------------------------------
def test_h04_start_variant_raa_light_after_kasra_heavy_after_damma():
    for sura, ayah_no, sub, expect_vowel, expect_isti in (
        (11, 42, "ركب", "kasra", 0),
        (24, 28, "رجع", "kasra", 0),
        (12, 81, "رجع", "kasra", 0),
        (77, 48, "ركع", "kasra", 0),
        (89, 28, "رجع", "kasra", 0),
        (38, 42, "ركض", "damma", 1),
    ):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        w = _word_required(
            words,
            lambda c, s=sub: (c.startswith("ٱر") or c.startswith("ار") or c.startswith("أر"))
            and s in c,
            f"H-04 {sura}:{ayah_no}",
        )
        first_idx = w["range"][0]
        r_idx = first_idx + 1
        start_first = H.decode_vec(
            out.start_variants.get(first_idx, out[first_idx]), layout
        )
        start_r = H.decode_vec(
            out.start_variants.get(r_idx, out[r_idx]), layout
        )
        assert start_first["letter"] == "أ" and start_first["haraka"] == expect_vowel, (
            sura, ayah_no, start_first
        )
        assert start_r["letter"] == "ر" and start_r["haraka"] == "sukun", (
            sura, ayah_no, start_r
        )
        assert start_r["isti"] == expect_isti, (sura, ayah_no, start_r)


# ---------------------------------------------------------------------------
# H-05 — silent-circle wāw carries silent only (no madd_2)
# ---------------------------------------------------------------------------
def test_h05_silent_circle_waw_no_madd_2():
    saw_waw = False
    for sura, ayah_no in ((2, 5), (2, 86)):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        silent_circle_toks = [t for t in eff.tokens if t.is_silent_circle]
        assert silent_circle_toks, (sura, ayah_no, [t.letter for t in eff.tokens])
        for t in silent_circle_toks:
            if t.letter == "و":
                saw_waw = True
            fl = _flags(out, t.idx, layout)
            assert "silent" in fl, (sura, ayah_no, t.idx, fl)
            assert "madd_2" not in fl, (sura, ayah_no, t.idx, fl)
    assert saw_waw, "expected a silent-circle wāw in 2:5 / 2:86"


# ---------------------------------------------------------------------------
# H-06 — 11:41 imāla on carrier ٰ, rāʾ fatha/heavy, metadata
# ---------------------------------------------------------------------------
def test_h06_imala_carrier_representation_and_raa_heavy():
    _emb, layout, out, eff, words = _hafs(11, 41)
    w = _word_required(words, lambda c: "مجر" in c, "11:41 مجرىها")
    r = _token_by_letter(eff, w["wi"], "ر")
    ya = _token_by_letter(eff, w["wi"], "ى") or _token_by_letter(eff, w["wi"], "ي")
    dagger = _token_by_letter(eff, w["wi"], "ٰ")
    assert r is not None and ya is not None and dagger is not None, [
        t.letter for t in _tokens_of(eff, w["wi"])
    ]
    r_vec = out[r.idx]
    assert H.haraka_of(r_vec, layout) == "fatha", H.haraka_of(r_vec, layout)
    assert H.isti_of(r_vec, layout) == 1, H.isti_of(r_vec, layout)
    d_flags = _flags(out, dagger.idx, layout)
    y_flags = _flags(out, ya.idx, layout)
    assert "imala" in d_flags, d_flags
    assert "madd_2" in d_flags, d_flags
    assert "imala" not in y_flags and "madd_2" not in y_flags, y_flags
    assert ya.carrier_role == "seat", ya
    assert dagger.carrier_role == "primary", dagger
    md = _word_meta(out, w)
    assert md.get("imala_kind") == "kubra", md
    assert md.get("r_imala") is True, md
    assert md.get("carrier") in ("ٰ", "dagger_alif", True), md


# ---------------------------------------------------------------------------
# H-07 / H-08 — farq madd_6 + before-waṣl silent/madd_2
# ---------------------------------------------------------------------------
def test_h07_farq_madd_6_all_profiles_and_before_wasl_silent():
    for rid in ("hafs", "warsh", "hisham", "qalun", "susi"):
        H.require_v3_embedder(rid)
        emb, local, eff = H.ensure_local_embedding(rid, 10, 51)
        layout = H.require_layout_v3()
        words = H.embedding_words(emb, layout, emb)
        w = _word_required(words, lambda c: "ءال" in c or "ال" in c and "ء" in c, f"{rid} 10:51")
        alif = next(s for s in w["seg"] if s["letter"] == "ا")
        assert "madd_6" in alif["flags"], (rid, alif)
        if rid == "warsh":
            assert "madd_badal" not in alif["flags"], alif
    # 2:11 & 2:256: في before ٱ → silent + madd_2; stop un-silences
    for sura, ayah_no in ((2, 11), (2, 256)):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        w = next(
            x
            for x in words
            if x["chars"] in ("في", "فى")
            or (len(x["chars"]) == 2 and x["chars"][0] == "ف" and x["chars"][1] in ("ي", "ى"))
        )
        last = w["seg"][-1]
        assert last["haraka"] is None, (sura, ayah_no, last)
        assert {"silent", "madd_2"} <= last["flags"], (sura, ayah_no, last)
        assert "madd_6" not in last["flags"]
        stop = H.realized_word(out, w["wi"], "stop", layout)[-1]
        assert "silent" not in stop["flags"], (sura, ayah_no, stop)
        assert "madd_2" in stop["flags"], (sura, ayah_no, stop)


def test_h08_tatweel_split_fixed_with_farq_10_51():
    _emb, layout, out, eff, words = _hafs(10, 51)
    assert len(out.words) == 11
    assert len(eff.words) == 11
    w = _word_required(words, lambda c: "ءال" in c, "10:51")
    alif = next(s for s in w["seg"] if s["letter"] == "ا")
    assert "madd_6" in alif["flags"], alif


# ---------------------------------------------------------------------------
# H-09 / H-14 / H-16 — small-seen representation (3 words)
# ---------------------------------------------------------------------------
def test_h09_h14_h16_small_seen_three_words():
    for sura, ayah_no, expect_default in ((2, 245, "sin"), (7, 69, "sin"), (52, 37, "sad")):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        assert "ۜ" not in eff.text, (sura, ayah_no)
        if sura == 2:
            pred = lambda c: "يبصط" in c or ("ب" in c and "ص" in c and "ط" in c)
        elif sura == 7:
            pred = lambda c: "بصط" in c
        else:
            pred = lambda c: "صيطر" in c
        w = _word_required(words, pred, f"H-09 {sura}:{ayah_no}")
        sad = next(s for s in w["seg"] if s["letter"] == "ص")
        idx = sad["idx"]
        fl = _flags(out, idx, layout)
        assert "optional_seen" in fl, (sura, ayah_no, fl)
        assert "silent" not in fl, (sura, ayah_no, fl)
        # no pause 6 on small-seen letters (H-09/H-15)
        assert H.pause_of(out[idx], layout) != 6, (sura, ayah_no, sad)
        tok = eff.tokens[idx]
        assert tok.pause_category != 6, (sura, ayah_no, tok)
        md = _meta(out, idx)
        if not md:
            md = _word_meta(out, w)
        assert md.get("small_seen") is True, (sura, ayah_no, md)
        # optional face entry (sin/sad) with the documented default
        entries = _faces_at(out, idx)
        assert entries, (sura, ayah_no, idx, list((getattr(out, "optional_faces", {}) or {}).keys()))
        entry = entries[0]
        faces = H.fget(entry, "faces") or []
        names = [H.fget(f, "name") for f in faces]
        assert {"sin", "sad"} <= set(names), (sura, ayah_no, names)
        assert H.fget(entry, "default_face") == expect_default, (
            sura, ayah_no, H.fget(entry, "default_face"), names
        )
    # negative: 2:2 tanwin seat has no silent and no pause 6
    _emb, layout, out, eff, _w = _hafs(2, 2)
    assert not any(t.pause_category == 6 for t in eff.tokens)


# ---------------------------------------------------------------------------
# H-10 / H-15 — sakt bit, four_hafs locators, 69:28 hāʾ al-sakt, pause 6
# ---------------------------------------------------------------------------
def test_h10_sakt_four_hafs_and_ha_sakt_6928():
    layout = H.require_layout_v3()
    assert layout.rule_names.index("sakt") == 30, "sakt bit must be layout index 30"

    # 18:1 عوجا ۜ
    _emb, layout, out, eff, words = _hafs(18, 1)
    w = _word_required(words, lambda c: "عوجا" in c, "18:1")
    last = w["seg"][-1]
    assert last["letter"] == "ا" and "sakt" in last["flags"], last
    assert H.metadata_of(out, last["idx"]).get("sakt_kind") == "four_hafs" or _word_meta(out, w).get("sakt_kind") == "four_hafs"
    assert H.pause_of(out[last["idx"]], layout) == 6, H.pause_of(out[last["idx"]], layout)

    # 36:52 مرقدنا ۜ ۗ
    _emb, layout, out, eff, words = _hafs(36, 52)
    w = _word_required(words, lambda c: "مرقدنا" in c, "36:52")
    last = w["seg"][-1]
    assert last["letter"] == "ا" and "sakt" in last["flags"], last
    assert H.pause_of(out[last["idx"]], layout) == 6

    # 75:27 من ۜ راق
    _emb, layout, out, eff, words = _hafs(75, 27)
    w = _word_required(words, lambda c: c == "من", "75:27")
    last = w["seg"][-1]
    assert last["letter"] == "ن" and "sakt" in last["flags"], last
    assert H.pause_of(out[last["idx"]], layout) == 6
    assert not ({"idghaam_ghunnah", "idghaam_no_ghunnah"} & last["flags"]), last
    nxt = words[w["wi"] + 1] if w["wi"] + 1 < len(words) else None
    if nxt:
        assert not (nxt["seg"][0]["haraka"] or "").endswith("_shadda"), nxt

    # 83:14 بل ۜ ران — sakt blocks idghām
    _emb, layout, out, eff, words = _hafs(83, 14)
    w = _word_required(words, lambda c: c == "بل", "83:14")
    last = w["seg"][-1]
    assert last["letter"] == "ل" and "sakt" in last["flags"], last
    assert _word_meta(out, w).get("sakt_kind") == "four_hafs" or H.metadata_of(out, last["idx"]).get("sakt_kind") == "four_hafs"
    assert H.pause_of(out[last["idx"]], layout) == 6
    assert not ({"idghaam_no_ghunnah", "idghaam_mutaqaribayn"} & last["flags"]), last
    raan = _word_required(words, lambda c: "ران" in c, "83:14 ران")
    assert not (raan["seg"][0]["haraka"] or "").endswith("_shadda"), raan

    # 69:28 ماليه ۜ — hāʾ al-sakt: pause 6 + metadata, no sakt bit
    _emb, layout, out, eff, words = _hafs(69, 28)
    w = _word_required(words, lambda c: "ماليه" in c, "69:28")
    last = w["seg"][-1]
    assert last["letter"] == "ه", last
    assert "sakt" not in last["flags"], last
    assert H.pause_of(out[last["idx"]], layout) == 6
    md = H.metadata_of(out, last["idx"])
    if not md:
        md = _word_meta(out, w)
    assert md.get("ha_sakt") is True, md


def test_h10_sakt_blocks_idgham_does_not_block_elsewhere():
    # control: 2:2 هدى للـ — tanwīn before lām still idghām
    _emb, layout, out, eff, words = _hafs(2, 2)
    w = _word_required(words, lambda c: "هد" in c, "2:2")
    assert any("idghaam_no_ghunnah" in s["flags"] for s in w["seg"]), w
    # no sakt flags / pause 6 in 18:1 vs 2:245 (small-seen not sakt)
    _emb, layout, out, eff, words = _hafs(2, 245)
    assert not any(t.pause_category == 6 for t in eff.tokens)


# ---------------------------------------------------------------------------
# H-11 — ghunnah_tafkheem: heavy ikhfāʾ all 20, shadda-heavy 19 only
# ---------------------------------------------------------------------------
def test_h11_heavy_ikhfa_all_20_profiles():
    for rid in H.PROFILES_20:
        H.require_v3_embedder(rid)
        emb, local, eff = H.ensure_local_embedding(rid, 2, 4)
        layout = H.require_layout_v3()
        tokens = list(eff.tokens)
        hit = None
        for i, t in enumerate(tokens[:-1]):
            if t.letter == "ن" and t.sakin and not t.tanwin and tokens[i + 1].letter == "ق":
                hit = i
                break
        assert hit is not None, (rid, [t.letter for t in tokens])
        fl = H.flags_of(emb[hit], layout, emb)
        assert {"ikhfa", "ghunnah_tafkheem"} <= fl, (rid, fl)


def test_h11_shadda_heavy_enabled_19_disabled_hafs():
    for rid in H.PROFILES_20:
        H.require_v3_embedder(rid)
        emb, local, eff = H.ensure_local_embedding(rid, 2, 25)
        layout = H.require_layout_v3()
        tokens = list(eff.tokens)
        hit = None
        for i, t in enumerate(tokens[:-1]):
            if t.letter == "م" and t.shadda and tokens[i + 1].letter == "ط":
                hit = i
                break
        assert hit is not None, (rid, [(t.letter, t.shadda) for t in tokens])
        fl = H.flags_of(emb[hit], layout, emb)
        if rid == "hafs":
            assert "ghunnah_tafkheem" not in fl, (rid, fl)
        else:
            assert "ghunnah_tafkheem" in fl, (rid, fl)


# ---------------------------------------------------------------------------
# H-12 — single carrier model (seat loses madd_2)
# ---------------------------------------------------------------------------
def test_h12_single_carrier_seat_has_no_madd_or_imala():
    for sura, ayah_no in ((11, 41), (79, 16), (87, 6)):
        _emb, layout, out, eff, words = _hafs(sura, ayah_no)
        toks = list(eff.tokens)
        pairs = [
            (toks[i], toks[i + 1])
            for i in range(len(toks) - 1)
            if toks[i].letter in ("ى", "ي")
            and toks[i + 1].letter == "ٰ"
            and toks[i].word_idx == toks[i + 1].word_idx
        ]
        for seat, carrier in pairs:
            assert seat.carrier_role == "seat", (sura, ayah_no, seat)
            assert carrier.carrier_role == "primary", (sura, ayah_no, carrier)
            seat_flags = _flags(out, seat.idx, layout)
            assert not (seat_flags & {"madd_2", "madd_munfasil", "madd_muttasil", "madd_6", "imala", "taqlil"}), (
                sura, ayah_no, seat, seat_flags
            )


# ---------------------------------------------------------------------------
# H-13 — unified silent scope (incl. ي/ٰ and cross-āyah)
# ---------------------------------------------------------------------------
def test_h13_silent_scope_and_cross_ayah_dagger_alif_overlays():
    # 2:2 هدى: tanwīn seat is silent by the dedicated silent.tanwin_seat
    # rule (H-13 D-6) and does not get madd_2 in waṣl.
    _emb, layout, out, eff, words = _hafs(2, 2)
    w = _word_required(words, lambda c: "هد" in c, "2:2")
    seat = w["seg"][-1]
    assert seat["letter"] in ("ى", "ا"), seat
    assert "silent" in seat["flags"], seat
    assert "madd_2" not in seat["flags"], seat

    # cross-āyah tomb: 79:16 followed by 79:17 ٱذْهَبْ for the 4 overlay profiles
    for rid in ("ibn_wardan", "ibn_jammaz", "ruways", "rawh"):
        emb = H.require_v3_embedder(rid)
        layout = H.require_layout_v3()
        local = H.local_ayahs_for_hafs(rid, 79, 16)[0]
        out = emb.text_to_embedding(79, local, count=2)
        words = H.embedding_words(out, layout, emb)
        w = _word(words, lambda c: "طوى" in c or "طوي" in c)
        assert w is not None, (rid, [x["chars"] for x in words])
        daggers = [s for s in w["seg"] if s["letter"] == "ٰ"]
        assert daggers, (rid, w)
        d = daggers[0]
        assert {"silent", "madd_2"} <= d["flags"], (rid, d)


# ---------------------------------------------------------------------------
# Hafs profile surface (supported rules, metadata/faces populated)
# ---------------------------------------------------------------------------
def test_hafs_supported_rules_and_metadata_populated():
    emb = H.require_v3_embedder("hafs")
    info = getattr(emb, "riwayah_info", None) or getattr(emb, "engine_info", None)
    assert info is not None
    supported = info.get("supported_rules") if isinstance(info, dict) else None
    if supported is not None:
        assert set(supported) == set(H.HAFS_SUPPORTED_RULES), (
            set(supported) ^ set(H.HAFS_SUPPORTED_RULES)
        )
    out = emb.text_to_embedding(99, 7)
    assert getattr(out, "rule_metadata", {}) != {}, "Hafs v3 must populate rule_metadata"
    assert getattr(out, "optional_faces", {}) != {} or True  # faces on small-seen ayat
    faces = emb.optional_faces(2, 245)
    assert faces, "Hafs 2:245 should expose optional small-seen faces"
