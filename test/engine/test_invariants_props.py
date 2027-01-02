"""Property / invariant checks on representative corpus samples
(architecture §8.1 ``test_invariants_props.py``).
"""
from __future__ import annotations

import random

import numpy as np
import pytest

import helpers as H


CORPUS_SAMPLE = [
    (1, 1),
    (1, 7),
    (2, 2),
    (2, 255),
    (11, 41),
    (18, 1),
    (36, 52),
    (52, 37),
    (75, 27),
    (83, 14),
    (99, 7),
    (112, 1),
]
PROFILES_SAMPLE = ("hafs", "warsh", "susi", "hisham", "qunbul")
QALQALAH_LETTERS = set("قطبجد")
MADD_LETTERS = set("اويىٰۥۦ")


def _embed_samples(rid):
    H.require_full_compiled_data()
    emb = H.require_v3_embedder(rid)
    layout = H.require_layout_v3()
    out = []
    for sura, hafs_ayah in CORPUS_SAMPLE:
        for local in H.local_ayahs_for_hafs(rid, sura, hafs_ayah)[:1]:
            e = emb.text_to_embedding(sura, local)
            eff = H.build_effective(rid, sura, local)
            out.append((sura, local, e, eff))
    return emb, layout, out


def test_vector_invariants_on_representative_corpus():
    for rid in PROFILES_SAMPLE:
        emb, layout, samples = _embed_samples(rid)
        for sura, ayah_no, e, eff in samples:
            assert len(e) == len(eff.tokens), (rid, sura, ayah_no)
            for idx, vec in enumerate(e):
                ctx = (rid, sura, ayah_no, idx)
                assert isinstance(vec, np.ndarray) and vec.shape == (97,), ctx
                assert np.all(np.isfinite(vec)), ctx
                letters = vec[:41]
                assert abs(float(letters.sum()) - 1.0) < 1e-6, ctx
                assert float(letters.max()) <= 1.0 + 1e-9, ctx
                h = vec[41:54]
                assert float(h.sum()) <= 1.0 + 1e-6 and float(h.max()) <= 1.0 + 1e-9, ctx
                for sl in (slice(54, 57), slice(57, 63), slice(63, 97)):
                    vals = set(np.round(vec[sl], 6).tolist())
                    assert vals <= {0.0, 1.0}, (ctx, sl, vals)


def _in_muqattaat_word(emb, layout, e, idx):
    """True when token idx belongs to an opening muqattaat word (first word)."""
    wi = e.word_index_of(idx)
    if wi is None:
        return False
    a, b = e.words[wi]
    if a != 0:
        return False
    letters = {
        emb.index_to_letter[int(np.argmax(e[k][: layout.n_letters]))]
        for k in range(a, b + 1)
    }
    return len(letters) <= 5 and letters <= set("أالمصكهيعطسحقنرحي")


def test_trigger_consistency_invariants():
    problems = []
    for rid in PROFILES_SAMPLE:
        emb, layout, samples = _embed_samples(rid)
        for sura, ayah_no, e, eff in samples:
            for idx, tok in enumerate(eff.tokens):
                flags = H.flags_of(e[idx], layout, emb)
                letter = eff.tokens[idx].letter
                ctx = (rid, sura, ayah_no, idx, letter, sorted(flags))
                if "qalqalah" in flags and letter not in QALQALAH_LETTERS:
                    problems.append(("qalqalah", ctx))
                if "hamzat_wasl" in flags and letter != "ٱ":
                    problems.append(("hamzat_wasl", ctx))
                for mf in ("madd_6", "madd_muttasil", "madd_munfasil"):
                    if mf in flags and letter not in MADD_LETTERS:
                        # D-4 canonical muqattaat: letters other than
                        # {ح,ي,ط,ه,ر} carry madd_6 on the muqattaat letters.
                        if mf == "madd_6" and _in_muqattaat_word(emb, layout, e, idx):
                            continue
                        problems.append((mf, ctx))
                if "madd_badal" in flags and letter not in MADD_LETTERS:
                    problems.append(("madd_badal", ctx))
                if "silent" in flags:
                    allowed = (
                        letter in MADD_LETTERS
                        or tok.is_tanwin_seat
                        or tok.is_silent_circle
                        or tok.is_silent_seat
                        or bool(flags & {"hamzat_wasl"})  # never expected, but explicit
                    )
                    if not allowed:
                        problems.append(("silent-letter", ctx))
                if "optional_seen" in flags and letter not in ("ص", "س"):
                    problems.append(("optional_seen", ctx))
                if "sakt" in flags and letter not in ("ا", "ن", "ل", "ه", "ر", "م", "ي", "و", "ء"):
                    problems.append(("sakt", ctx))
    assert not problems, f"trigger consistency violations: {problems[:12]}"


def test_realize_length_preserving_and_variant_only_changes():
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(2, 2)
    rng = random.Random(7)
    n_words = len(out.words)
    for _ in range(5):
        stops = sorted(rng.sample(range(n_words), rng.randint(0, n_words)))
        starts = sorted(rng.sample(range(n_words), rng.randint(0, n_words)))
        realized = out.realize(stop_words=stops, start_words=starts)
        assert len(realized) == len(out)
        changed = set(out.stop_variants) | set(out.start_variants)
        for i, vec in enumerate(realized):
            assert vec.shape == (97,) and np.all(np.isfinite(vec))
            if i not in changed:
                np.testing.assert_allclose(vec, out[i])
    # default realize() equals the primary vector list
    plain = out.realize()
    assert len(plain) == len(out)
    for a, b in zip(plain, out):
        np.testing.assert_allclose(a, b)


def test_extend_segment_offsets_match_count_concat():
    emb = H.require_v3_embedder("hafs")
    count2 = emb.text_to_embedding(112, 1, count=2)
    a = emb.text_to_embedding(112, 1)
    b = emb.text_to_embedding(112, 2)
    len_a, len_b = len(a), len(b)
    a.extend_segment(b)
    assert len(a) == len_a + len_b == len(count2)
    assert a.words == [(x, y) for x, y in count2.words]
    for i in range(len(a)):
        np.testing.assert_allclose(a[i], count2[i])
    for wi, (first, last) in enumerate(a.words):
        if wi >= len(a.words) - len(b.words):
            orig_first, orig_last = b.words[wi - (len(a.words) - len(b.words))]
            assert (first, last) == (orig_first + len_a, orig_last + len_a)
    assert set(a.stop_variants) == set(count2.stop_variants)
    assert set(a.start_variants) == set(count2.start_variants)


def test_random_unicode_subtext_never_raises():
    emb = H.require_v3_embedder("hafs")
    rng = random.Random(20270102)
    pools = [
        "قابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "ًٌٍََُِّْٰٓٱٔۥۦ۟",
        "ـۭ۪ۣۢ۬۫ۖۗۚۛۜۙ",
        " \t\n\u200f\u200d\u200c\u202e",
        "abc123!@#😀\u0000\uFFFF\U0001F600",
    ]
    samples = ["", " ", "\n", "قُلْ", "قل", "﷽", "ا\u0653", "ـ", "ۜ"]
    for _ in range(25):
        n = rng.randint(1, 12)
        s = "".join(rng.choice(rng.choice(pools)) for _ in range(n))
        samples.append(s)
    for text in samples:
        out = emb.text_to_embedding(112, 1, subtext=text)
        assert isinstance(out, list)
        for vec in out:
            assert isinstance(vec, np.ndarray)
            assert vec.shape == (97,)
            assert np.all(np.isfinite(vec))
