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
