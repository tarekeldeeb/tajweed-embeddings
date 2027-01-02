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
    alif = next(x for x in w["seg"] if x[1] == "ا")
    assert "madd_2" not in alif[4], alif
    # Non-circle letters keep their madd_2 (2:2 هُدًى seat is silent only).
    emb = h.text_to_embedding(2, 2)
    assert any("madd_2" in dec(h, v)[3] for v in emb.vectors)
