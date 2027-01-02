"""Named v2.4 Hafs backport regression tests (architecture §7.2/§7.3).

One test per backported H-item mirroring the v3 Hafs fixtures.
"""
from __future__ import annotations

import numpy as np
import pytest

from tajweed_embeddings import TajweedEmbedder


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


@pytest.fixture(scope="module")
def h():
    return TajweedEmbedder()


# ---------------------------------------------------------------------------
# H-01 — tatweel must not split words / insert pause 1 (KI-02)
# ---------------------------------------------------------------------------
def test_h01_tatweel_word_merge(h):
    # Word counts after merging tatweel-split tokens.
    for sura, ayah, expected in (
        (2, 62, 24),
        (2, 86, 13),
        (10, 51, 11),
        (17, 72, 11),
        (2, 124, 19),
        (2, 125, 22),
        (3, 75, 36),
        (3, 81, 33),
    ):
        emb = h.text_to_embedding(sura, ayah)
        assert len(emb.words) == expected, (sura, ayah, len(emb.words))

    # 2:62 وَٱلصَّٰبِِٔينَ is one 9-letter word with no internal pause 1.
    emb = h.text_to_embedding(2, 62)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "وٱلصٰبٔين")
    assert w["range"][1] - w["range"][0] + 1 == 9
    for idx in range(w["range"][0], w["range"][1]):
        vec = emb.vectors[idx]
        assert list(vec[h.idx_pause_start : h.idx_pause_start + h.n_pause]) == [0.0, 0.0, 0.0]
    # Rule alignment stays intact across the merged word.
    hamzat = [i for i in range(w["range"][0], w["range"][1] + 1) if "hamzat_wasl" in dec(h, emb.vectors[i])[3]]
    assert hamzat and dec(h, emb.vectors[hamzat[0]])[0] == "ٱ"
    madd = [i for i in range(w["range"][0], w["range"][1] + 1) if "madd_2" in dec(h, emb.vectors[i])[3]]
    assert madd and dec(h, emb.vectors[madd[0]])[0] == "ٰ"

    # 10:51 farq first alif keeps madd_6 after the merge.
    emb = h.text_to_embedding(10, 51)
    w = next(w for w in words_dec(h, emb) if "ءال" in w["chars"])
    alif = next(x for x in w["seg"] if x[1] == "ا")
    assert "madd_6" in alif[4]
    # 17:72 double-tatweel token merges into a single word (not three).
    emb = h.text_to_embedding(17, 72)
    assert any(w["chars"] == "ٱلٔاخرة" for w in words_dec(h, emb))


# ---------------------------------------------------------------------------
# H-02 — hāʾ-ṣila madd flags on primary vectors (KI-03)
# ---------------------------------------------------------------------------
def _sila_tokens(e, emb, word_sub):
    """Return (idx, letter, state, flags) for ۥ/ۦ tokens in words containing sub."""
    out = []
    for w in words_dec(e, emb):
        if word_sub in w["chars"]:
            for idx, letter, state, _isti, flags in w["seg"]:
                if letter in ("ۥ", "ۦ"):
                    out.append((idx, letter, state, flags))
    return out


def test_h02_sila_sughra(h):
    for sura, ayah, sub in ((2, 37, "ربه"), (2, 37, "إنه"), (11, 42, "بنه"), (25, 69, "فيه")):
        emb = h.text_to_embedding(sura, ayah)
        hits = _sila_tokens(h, emb, sub)
        assert hits, (sura, ayah, sub)
        idx, letter, _state, flags = hits[0]
        assert "madd_2" in flags, (sura, ayah, sub, flags)
        assert "madd_munfasil" not in flags, (sura, ayah, sub, flags)
        # Stop variant silences glyph + clears madd (existing behaviour).
        stop = emb.stop_variants.get(idx)
        assert stop is not None
        _l, _s, _i, stop_flags = dec(h, stop)
        assert "silent" in stop_flags
        assert "madd_2" not in stop_flags and "madd_munfasil" not in stop_flags


def test_h02_sila_kubra(h):
    # 10:51 first بِهِۦٓ before ءَآلَْٰٔنَ (across pause ۚ) is kubra.
    emb = h.text_to_embedding(10, 51)
    hits = _sila_tokens(h, emb, "به")
    assert len(hits) == 2
    first = hits[0]
    second = hits[1]
    assert first[0] < second[0]
    assert "madd_munfasil" in first[3], first
    assert "madd_2" not in first[3], first
    assert "madd_2" in second[3] and "madd_munfasil" not in second[3], second
    # 2:80 عَهْدَهُۥٓ before أَمْ (across pause ۖ) is kubra.
    emb = h.text_to_embedding(2, 80)
    hit = _sila_tokens(h, emb, "عهده")[0]
    assert "madd_munfasil" in hit[3], hit
    # 27:9 إِنَّهُۥٓ أَنَا before أَنَا is kubra.
    emb = h.text_to_embedding(27, 9)
    hit = _sila_tokens(h, emb, "إنه")[0]
    assert "madd_munfasil" in hit[3], hit
    # Orthographic non-final ۦ in إِبْرَٰهِۦمَ is not a ṣila glyph.
    emb = h.text_to_embedding(2, 124)
    hit = _sila_tokens(h, emb, "برٰه")[0]
    assert not ({"madd_2", "madd_munfasil"} & hit[3]), hit
    # Surah-end ṣila glyph with no following letter defaults to sughra.
    emb = h.text_to_embedding(98, 8)
    last = len(emb) - 1
    assert dec(h, emb.vectors[last])[0] in ("ۥ", "ۦ")
    assert "madd_2" in dec(h, emb.vectors[last])[3]


# ---------------------------------------------------------------------------
# H-03 — āyah-initial hamzat waṣl flag (KI-04)
# ---------------------------------------------------------------------------
def test_h03_ayah_initial_hamzat_wasl(h):
    # 1:2 ٱلْحَمْدُ, 1:6 ٱهْدِنَا / ٱلصِّرَٰطَ / ٱلْمُسْتَقِيمَ.
    for sura, ayah in ((1, 2), (1, 3), (1, 6), (2, 3)):
        emb = h.text_to_embedding(sura, ayah)
        first_letter = dec(h, emb.vectors[0])[0]
        if first_letter == "ٱ":
            assert "hamzat_wasl" in dec(h, emb.vectors[0])[3], (sura, ayah)
    emb = h.text_to_embedding(1, 6)
    assert [dec(h, v)[0] for v in emb.vectors[:12]].count("ٱ") == 3
    for i, v in enumerate(emb.vectors):
        letter = dec(h, v)[0]
        if letter == "ٱ":
            assert "hamzat_wasl" in dec(h, v)[3], i
    # Start variant still vocalizes āyah-initial ٱ → أ and clears the flag.
    emb = h.text_to_embedding(1, 2)
    sv = emb.start_variants.get(0, emb.vectors[0])
    assert dec(h, sv)[0] == "أ"
    assert "hamzat_wasl" not in dec(h, sv)[3]


# ---------------------------------------------------------------------------
# H-05 — silent-circle (۟) letters must not carry madd_2 (KI-06)
# ---------------------------------------------------------------------------
def test_h05_silent_circle_no_madd_2(h):
    # 2:86 أُو۟لَٰٓئِكَ wāw (255 و۟ in corpus) and ٱشْتَرَوُا۟ alif.
    emb = h.text_to_embedding(2, 86)
    w = next(w for w in words_dec(h, emb) if w["chars"].startswith("أول"))
    waw = next(x for x in w["seg"] if x[1] == "و")
    assert "silent" in waw[4], waw
    assert "madd_2" not in waw[4], waw
    w = next(w for w in words_dec(h, emb) if w["chars"] == "ٱشتروا")
    alif = next(x for x in w["seg"] if x[1] == "ا")
    assert "silent" in alif[4], alif
    assert "madd_2" not in alif[4], alif
    # 2:62 ءَامَنُوا۟ also loses the spurious silent-circle madd_2.
    emb = h.text_to_embedding(2, 62)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "ءامنوا")
    alif = w["seg"][-1]
    assert alif[1] == "ا" and "madd_2" not in alif[4], alif
    # Non-circle letters keep their madd_2 (2:2 هُدًى seat is silent only).
    emb = h.text_to_embedding(2, 2)
    assert any("madd_2" in dec(h, v)[3] for v in emb.vectors)


# ---------------------------------------------------------------------------
# H-13 — unified silent scope for bare long vowels before hamzat waṣl
# ---------------------------------------------------------------------------
def _flags_from_vec(vec, e, idx):
    return {e.rule_names[j] for j in range(e.n_rules) if vec[idx][j] > 0}


def _legacy_flags_for_chars(e, chars, next_ayah_first_letter=None):
    from tajweed_embeddings.embedder.tajweed_rules_embedder import TajweedRulesEmbedder

    helper = TajweedRulesEmbedder(
        [],
        e.marker_rule_map,
        e.char_aliases,
        e.letters,
        e.diacritic_chars,
        set(e.marker_rule_map.keys()) | {"ۭ", "ۧ", "ۨ"},
        e.pause_chars,
    )
    flags, _, _ = helper.apply_rule_spans_ex(
        999,
        999,
        list(chars),
        source_text="".join(chars),
        next_ayah_first_letter=next_ayah_first_letter,
    )
    return flags


def test_h13_silent_scope_extended(h):
    # Existing cases: 2:11 فِى ٱلْأَرْضِ, 1:6 ٱهْدِنَا ٱلصِّرَٰطَ.
    for sura, ayah, word_chars in ((2, 11, "فى"), (1, 6, "ٱهدنا")):
        emb = h.text_to_embedding(sura, ayah)
        w = next(w for w in words_dec(h, emb) if w["chars"] == word_chars)
        last = w["seg"][-1]
        assert "silent" in last[4] and "madd_2" in last[4], (sura, ayah, last)
    # Pause glyph between long vowel and ٱ is skipped (bare ا before ۚ ٱ).
    emb = h.text_to_embedding(7, 92)
    flagged = [
        x
        for w in words_dec(h, emb)
        for _i, *rest in w["seg"]
        for x in [(_i,) + tuple(rest)]
        if x[1] in ("ا", "ى", "ي", "ٰ") and "silent" in x[4]
    ]
    assert flagged, "7:92 has silent bare long vowel before pause + ٱ"
    # Cross-āyah context: 20:4 ٱلْعُلَى → 20:5 ٱلرَّحْمَٰنُ.
    emb = h.text_to_embedding(20, 4)
    last = dec(h, emb.vectors[-1])
    assert last[0] == "ى" and "silent" in last[3], last
    # Direct fallback coverage for ي and ٰ (bare long-vowel scope), bare-only
    # and next-āyah aware.
    for ch in ("ي", "ٰ"):
        flags_y = _legacy_flags_for_chars(h, [ch, " ", "ٱ"])
        assert "silent" in _flags_from_vec(flags_y, h, 0), ch
    # A moving ي (fatha attached) is not bare → no silent fallback.
    flags_moving = _legacy_flags_for_chars(h, ["ي", "َ", " ", "ٱ"])
    assert "silent" not in _flags_from_vec(flags_moving, h, 0)
    # Next-ayah context flags a final bare long vowel before next ٱ.
    flags_next = _legacy_flags_for_chars(h, ["ى"], next_ayah_first_letter="ٱ")
    assert "silent" in _flags_from_vec(flags_next, h, 0)
    flags_next_no = _legacy_flags_for_chars(h, ["ى"], next_ayah_first_letter="ب")
    assert "silent" not in _flags_from_vec(flags_next_no, h, 0)


# ---------------------------------------------------------------------------
# H-09 / H-16 — intra-word small-seen ۜ: no pause 6, no silent, optional_seen
# ---------------------------------------------------------------------------
def test_h09_small_seen_no_pause_no_silent(h):
    for sura, ayah, word_chars in ((2, 245, "ويبصط"), (7, 69, "بصطة")):
        emb = h.text_to_embedding(sura, ayah)
        w = next(w for w in words_dec(h, emb) if w["chars"] == word_chars)
        sad = next(x for x in w["seg"] if x[1] == "ص")
        idx = sad[0]
        assert "optional_seen" in sad[4], (sura, ayah, sad)
        assert "silent" not in sad[4], (sura, ayah, sad)
        vec = emb.vectors[idx]
        assert list(vec[h.idx_pause_start : h.idx_pause_start + h.n_pause]) == [
            0.0,
            0.0,
            0.0,
        ], (sura, ayah, "intra-word ۜ became a pause")
    # 52:37 keeps optional_seen from its marker (no silent).
    emb = h.text_to_embedding(52, 37)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "ٱلمصيطرون")
    sad = next(x for x in w["seg"] if x[1] == "ص")
    assert "optional_seen" in sad[4] and "silent" not in sad[4], sad
    # Word-final/standalone ۜ remains a sakt pause: 75:27 مَن ۜ → code 6.
    emb = h.text_to_embedding(75, 27)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "من")
    nun = w["seg"][-1]
    pause_bits = list(emb.vectors[nun[0]][h.idx_pause_start : h.idx_pause_start + h.n_pause])
    assert pause_bits == [0.0, 1.0, 1.0], pause_bits  # 6 = 0b110 LSB-first


def test_h16_small_seen_not_silent(h):
    emb = h.text_to_embedding(2, 245)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "ويبصط")
    sad = next(x for x in w["seg"] if x[1] == "ص")
    assert "silent" not in sad[4]
    emb = h.text_to_embedding(7, 69)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "بصطة")
    sad = next(x for x in w["seg"] if x[1] == "ص")
    assert "silent" not in sad[4]


# ---------------------------------------------------------------------------
# H-10 (pause subset) — sakt pause codes preserved; ۜ outranks ۗ / ayah-end 5
# ---------------------------------------------------------------------------
def _pause_bits(emb, e, idx):
    return list(emb.vectors[idx][e.idx_pause_start : e.idx_pause_start + e.n_pause])


def test_h10_sakt_pause_code_preserved(h):
    # 18:1 عِوَجَا ۜ (ayah-end ۜ stays 6, not overwritten by 5).
    emb = h.text_to_embedding(18, 1)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "عوجا")
    assert _pause_bits(emb, h, w["seg"][-1][0]) == [0.0, 1.0, 1.0]
    # 36:52 مَّرْقَدِنَا ۜ ۗ: ۜ outranks ۗ → 6.
    emb = h.text_to_embedding(36, 52)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "مرقدنا")
    assert _pause_bits(emb, h, w["seg"][-1][0]) == [0.0, 1.0, 1.0]
    # 69:28 مَالِيَهْ ۜ (ayah-end ۜ stays 6).
    emb = h.text_to_embedding(69, 28)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "ماليه")
    assert _pause_bits(emb, h, w["seg"][-1][0]) == [0.0, 1.0, 1.0]
    # 75:27 مَن ۜ and 83:14 بَلْ ۜ keep 6; 83:14 كَلَّا ۖ keeps 2.
    emb = h.text_to_embedding(75, 27)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "من")
    assert _pause_bits(emb, h, w["seg"][-1][0]) == [0.0, 1.0, 1.0]
    emb = h.text_to_embedding(83, 14)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "بل")
    assert _pause_bits(emb, h, w["seg"][-1][0]) == [0.0, 1.0, 1.0]
    w = next(w for w in words_dec(h, emb) if w["chars"] == "كلا")
    assert _pause_bits(emb, h, w["seg"][-1][0]) == [0.0, 1.0, 0.0]  # 2
    # Defaults unchanged: non-final word ends 1, ayah end 5 without glyph.
    emb = h.text_to_embedding(1, 1)
    assert _pause_bits(emb, h, emb.words[0][1]) == [1.0, 0.0, 0.0]
    assert _pause_bits(emb, h, len(emb) - 1) == [1.0, 0.0, 1.0]  # 5


# ---------------------------------------------------------------------------
# H-04 — start-variant sifat re-evaluation (KI-05)
# ---------------------------------------------------------------------------
def test_h04_start_ra_re_eval(h):
    # 20/21 Hafs ٱر... words started with kasra: rāʾ must be light.
    for sura, ayah, prefix in (
        (11, 42, "ٱركب"),
        (24, 28, "ٱرجع"),
        (12, 81, "ٱرجع"),
        (77, 48, "ٱركع"),
        (89, 28, "ٱرجع"),
    ):
        emb = h.text_to_embedding(sura, ayah)
        w = next(w for w in words_dec(h, emb) if w["chars"].startswith(prefix))
        first_idx = w["range"][0]
        r_idx = first_idx + 1
        first_vec = emb.start_variants.get(first_idx, emb.vectors[first_idx])
        r_vec = emb.start_variants.get(r_idx, emb.vectors[r_idx])
        assert dec(h, first_vec)[0] == "أ" and dec(h, first_vec)[1] == "kasra", (
            sura, ayah, w["chars"],
        )
        assert dec(h, r_vec)[0] == "ر" and dec(h, r_vec)[1] == "sukun"
        assert dec(h, r_vec)[2] == 0, (sura, ayah, w["chars"], "r should be light")
        # Primary (waṣl) stays heavy after elided hamzat waṣl.
        assert dec(h, emb.vectors[r_idx])[2] == 1
    # 38:42 ٱرْكُضْ: damma start keeps the rāʾ heavy.
    emb = h.text_to_embedding(38, 42)
    w = next(w for w in words_dec(h, emb) if w["chars"].startswith("ٱركض"))
    first_idx, r_idx = w["range"][0], w["range"][0] + 1
    first_vec = emb.start_variants.get(first_idx, emb.vectors[first_idx])
    r_vec = emb.start_variants.get(r_idx, emb.vectors[r_idx])
    assert dec(h, first_vec)[1] == "damma"
    assert dec(h, r_vec)[2] == 1


# ---------------------------------------------------------------------------
# H-06 — 11:41 imala on carrier, rāʾ fatha + heavy (KI-07)
# ---------------------------------------------------------------------------
def test_h06_imala_carrier_representation(h):
    emb = h.text_to_embedding(11, 41)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "مجرىٰها")
    seg = {x[1]: x for x in w["seg"]}
    ra = seg["ر"]
    seat = seg["ى"]
    carrier = seg["ٰ"]
    # Imala sits on the dagger-alif carrier, not on the rāʾ or the seat.
    assert "imala" in carrier[4], carrier
    assert "imala" not in ra[4], ra
    assert "imala" not in seat[4], seat
    # Rāʾ has fatha and is heavy (istiʿlāʾ=1).
    assert ra[2] == "fatha", ra
    assert ra[3] == 1, ra
    # Second word (وَمُرْسَىٰهَا) is not imala.
    w2 = next(w for w in words_dec(h, emb) if w["chars"] == "ومرسىٰها")
    assert all("imala" not in x[4] for x in w2["seg"]), w2


# ---------------------------------------------------------------------------
# H-12 — single-carrier model: seat ى/ي before ٰ carries no madd_2
# ---------------------------------------------------------------------------
def test_h12_single_carrier_seat_drop(h):
    for sura, ayah, word_chars in ((11, 41, "مجرىٰها"), (2, 5, "علىٰ"), (69, 28, "أغنىٰ")):
        emb = h.text_to_embedding(sura, ayah)
        w = next(w for w in words_dec(h, emb) if w["chars"] == word_chars)
        seg = w["seg"]
        seat = next(x for x in seg if x[1] == "ى")
        carrier = next(x for x in seg if x[1] == "ٰ")
        assert "madd_2" not in seat[4], (sura, ayah, seat)
        assert "madd_2" in carrier[4], (sura, ayah, carrier)
    # 11:41 carrier keeps imala (H-06).
    emb = h.text_to_embedding(11, 41)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "مجرىٰها")
    carrier = next(x for x in w["seg"] if x[1] == "ٰ")
    assert "imala" in carrier[4]
    # 2:7 word 6 وَعَلَىٰٓ (word-final before hamza): seat and carrier stop
    # variants carry no seat madd_2/madd_246.
    emb = h.text_to_embedding(2, 7)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "وعلىٰ")
    seat_idx = next(x[0] for x in w["seg"] if x[1] == "ى")
    assert "madd_2" not in dec(h, emb.vectors[seat_idx])[3]
    sv = emb.stop_variants.get(seat_idx)
    if sv is not None:
        flags = dec(h, sv)[3]
        assert "madd_2" not in flags and "madd_246" not in flags, flags
    # A bare ى NOT followed by ٰ stays a carrier with madd_2 (2:11 فِى).
    emb = h.text_to_embedding(2, 11)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "فى")
    assert "madd_2" in w["seg"][-1][4]
    # 11:41 word رَبِّى ends ى without dagger → keeps madd_2.
    emb = h.text_to_embedding(11, 41)
    w = next(w for w in words_dec(h, emb) if w["chars"] == "ربى")
    assert "madd_2" in w["seg"][-1][4]
