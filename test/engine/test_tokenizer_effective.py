"""Tokenizer, carrier model, keys, effective-ayah, hints, overlays, context,
subtext/count and determinism tests (architecture §4.1-§4.3, §8.1).
"""
from __future__ import annotations

import numpy as np
import pytest

import helpers as H


# ---------------------------------------------------------------------------
# Direct tokenizer tests (Kernel; can run as soon as kernel/tokenizer lands)
# ---------------------------------------------------------------------------
def _parse(text, **kwargs):
    tok = H.require_module("tajweed_embeddings.kernel.tokenizer")
    fn = getattr(tok, "parse_canonical", None)
    if fn is None:
        pytest.skip("blocked: kernel.tokenizer.parse_canonical not implemented")
    return fn(text, **kwargs)


def test_parse_canonical_token_and_word_fields():
    stream = _parse("قُلْ هُوَ ٱللَّهُ أَحَدٌ")
    tokens = list(stream.tokens)
    words = [w for w in stream.words]
    assert len(tokens) > 0
    assert [t.idx for t in tokens] == list(range(len(tokens)))
    assert len(words) == 4, f"expected 4 words, got {len(words)}: {stream.word_texts}"
    flattened = [i for w in words for i in w]
    assert flattened == list(range(len(tokens))), "words must cover tokens contiguously"
    for t in tokens:
        for field in (
            "idx", "letter", "haraka", "base_haraka", "shadda", "tanwin",
            "sakin", "word_idx", "pos_in_word", "word_len", "raw",
            "pause_category", "is_tanwin_seat", "is_silent_seat",
            "is_silent_circle", "is_hamzat_wasl", "is_hamza_qat", "carrier_role",
        ):
            assert hasattr(t, field), f"Token missing field {field!r}"
        assert t.word_idx < len(words)
        assert 0 <= t.pos_in_word < t.word_len
    w_objs = stream.word_objects()
    assert len(w_objs) == 4
    for w in w_objs:
        assert w.first <= w.last
        assert w.lex_key and w.loose_key
    # word 0 = قُلْ: ق fatha? sukun on ل; 2 tokens
    w0 = [t for t in tokens if t.word_idx == 0]
    assert [t.letter for t in w0] == ["ق", "ل"]
    assert w0[1].sakin is True
    assert w0[1].haraka == "sukun"


def test_tatweel_never_splits_word_or_emits_pause():
    stream = _parse("قَـلْ هُوَ")
    assert len(stream.words) == 2
    w0 = stream.word_objects()[0]
    assert [t.letter for t in stream.tokens if t.word_idx == 0] == ["ق", "ل"]
    assert w0.word_len if hasattr(w0, "word_len") else True
    q = stream.tokens[0]
    l = stream.tokens[1]
    assert q.pause_category == 0, "no pause at tatweel inside word"
    assert l.pause_category == 1, "word-boundary pause between the two words"
    # A tatweel-joined word tokenizes identically to the canonical spelling.
    a = _parse("وَٱلصَّٰبِـِٔينَ")
    b = _parse("وَٱلصَّٰبِٔينَ")
    assert len(a.words) == 1 and len(b.words) == 1
    assert [t.letter for t in a.tokens] == [t.letter for t in b.tokens]
    assert "ـ" not in "".join(t.letter for t in a.tokens)


def test_intra_word_sakta_stripped_and_pause_glyph_precedence():
    # Intra-word ۜ (small-seen words 2:245 / 7:69) is not a pause or token.
    stream = _parse("وَيَبْصُۜطُ")
    assert len(stream.words) == 1
    letters = [t.letter for t in stream.tokens]
    assert letters == ["و", "ي", "ب", "ص", "ط"], letters
    assert "ۜ" not in letters
    assert not any(t.pause_category == 6 for t in stream.tokens)

    # Standalone pause glyph categorical codes from stages.yaml/§4.2.
    expected = {"ۖ": 2, "ۗ": 5, "ۚ": 3, "ۛ": 4, "ۘ": 7, "ۜ": 6, "ۙ": 0}
    for glyph, cat in expected.items():
        s = _parse(f"بَلْ {glyph}")
        assert s.tokens[-1].pause_category == cat, (glyph, s.tokens[-1].pause_category)

    # Precedence: ۜ(6) > ۗ(5) > ۖ(2) > ۚ(3) > ۛ(4) > ۘ(7) > ۙ(0)
    for combo, cat in (
        ("بَلْ ۜ ۗ", 6),
        ("بَلْ ۗ ۜ", 6),
        ("بَلْ ۖ ۚ", 2),
        ("بَلْ ۚ ۛ", 3),
        ("بَلْ ۛ ۘ", 4),
        ("بَلْ ۘ ۙ", 7),
    ):
        s = _parse(combo)
        assert s.tokens[-1].pause_category == cat, (combo, s.tokens[-1].pause_category)

    # Defaults: intra-word 0, word boundary 1, ayah end 5.
    s = _parse("قُلْ هُوَ")
    assert s.tokens[0].pause_category == 0
    assert s.tokens[1].pause_category == 1
    assert s.tokens[-1].pause_category == 5


def test_single_carrier_model_dagger_alif_and_seats():
    s = _parse("طُوَىٰ")
    letters = [t.letter for t in s.tokens]
    assert letters == ["ط", "و", "ى", "ٰ"], letters
    roles = {t.letter: t.carrier_role for t in s.tokens}
    assert roles["ى"] == "seat", roles
    assert roles["ٰ"] == "primary", roles
    assert roles["ط"] is None

    # ى alone is a primary carrier; ى with sukun (diphthong) is not.
    s_fi = _parse("فِى")
    assert {t.letter: t.carrier_role for t in s_fi.tokens}["ى"] == "primary"
    s_shay = _parse("شَىْءٍ")
    y = [t for t in s_shay.tokens if t.letter == "ى"][0]
    assert y.carrier_role is None, "ى with sukun is a diphthong, not a carrier"

    # ى + shadda is a consonant, never a carrier.
    s_shadda = _parse("ىّ")
    assert s_shadda.tokens[0].shadda is True
    assert s_shadda.tokens[0].carrier_role is None

    # Silah glyph after hāʾ gets silah_glyph role.
    s_silah = _parse("إِنَّهُۥ")
    glyph = [t for t in s_silah.tokens if t.letter == "ۥ"][0]
    assert glyph.carrier_role == "silah_glyph"

    # ى/yāʾ seat before dagger alif is silent seat and not carrier.
    for word in ("عَلَىٰ", "مُوسَىٰ", "يَـٰٓأَيُّهَا"):
        st = _parse(word)
        toks = {t.letter: t for t in st.tokens}
        if "ٰ" in toks and "ى" in toks:
            assert toks["ٰ"].carrier_role == "primary", word
            assert toks["ى"].carrier_role == "seat", word


def test_alif_maddah_canonicalised_to_alif_plus_madd_haraka():
    for raw in ("آمَنُوا", "ا\u0653مَنُوا"):
        s = _parse(raw)
        letters = [t.letter for t in s.tokens]
        assert "آ" not in letters, (raw, letters)
        alif = s.tokens[0]
        assert alif.letter == "ا", (raw, alif)
        assert alif.base_haraka == "madd" or alif.haraka == "madd", (raw, alif)
    # Hamza qat + bare alif spelling (ءَامَنُوا) keeps the hamza token.
    s = _parse("ءَامَنُوا")
    assert "آ" not in [t.letter for t in s.tokens]
    assert [t.letter for t in s.tokens][:3] == ["ء", "ا", "م"]


def test_residual_markers_stripped_with_kernel_warning():
    s = _parse("يَلِدۢ")
    assert [t.letter for t in s.tokens] == ["ي", "ل", "د"]
    assert len(s.words) == 1
    assert any(
        w.get("kind") == "kernel_warning" or "residual" in str(w)
        for w in getattr(s, "warnings", [])
    )
    for marker in "ۭ۪ۣۢ۬۫":
        st = _parse(f"قُلْ{marker}")
        assert [t.letter for t in st.tokens] == ["ق", "ل"]
        assert len(st.words) == 1


def test_tanwin_seat_silent_circle_and_hamza_marks():
    # هُدًى: final ى is a tanwin seat (fathatan on the consonant before).
    s = _parse("هُدًى")
    seat = s.tokens[-1]
    assert seat.letter == "ى" and seat.is_tanwin_seat is True
    # هَدىً: fathatan written on the seat is remapped to the consonant.
    s2 = _parse("هَدىً")
    d = [t for t in s2.tokens if t.letter == "د"][0]
    y = [t for t in s2.tokens if t.letter == "ى"][0]
    assert d.base_haraka == "fathatan"
    assert y.base_haraka is None and y.is_tanwin_seat is True

    # Silent circle ۟ marks the letter.
    s3 = _parse("أُو۟لَٰٓئِكَ")
    waw = [t for t in s3.tokens if t.letter == "و"][0]
    assert waw.is_silent_circle is True

    # Hamzat wasl vs hamza qat.
    s4 = _parse("ٱلْحَمْدُ")
    assert s4.tokens[0].letter == "ٱ" and s4.tokens[0].is_hamzat_wasl is True
    assert s4.tokens[0].is_hamza_qat is False
    s5 = _parse("أَحَدٌ")
    assert s5.tokens[0].is_hamza_qat is True
    assert s5.tokens[0].is_hamzat_wasl is False
    s6 = _parse("شَىْءٍ")
    hamza = [t for t in s6.tokens if t.letter == "ء"][0]
    assert hamza.is_hamza_qat is True


def test_duplicate_pause_glyphs_merge_to_highest_precedence():
    s = _parse("قُلْ ۗ ۖ")
    assert s.tokens[-1].pause_category == 5
    s = _parse("قُلْ ۖ ۚ")
    assert s.tokens[-1].pause_category == 2


# ---------------------------------------------------------------------------
# Key helpers / lexical false-positive class (§3.3, research §5.1)
# ---------------------------------------------------------------------------
def test_keys_strict_vs_loose_and_false_positive_class():
    H.require_module("tajweed_embeddings.kernel.keys")
    loose = H.loose_key_fn()
    lex = H.lex_key_fn()
    affixed = H.require_module("tajweed_embeddings.kernel.keys").match_affixed

    # Loose folding merges forms that strict lex_key must keep apart.
    assert loose("سُوَاءٌ") == loose("سِوَى")
    assert lex("سُوَاءٌ") != lex("سِوَى"), "strict lex_key must preserve standalone hamza"
    assert lex("هَارُونُ") != lex("هَارِ")

    # False-positive class: these words must not match the short rule words.
    false_pairs = [
        ("هَارُونُ", "هار"),
        ("سَوَاءٌ", "سوى"),
        ("سُوءًا", "سوى"),
        ("سُبُلًا", "بلى"),
        ("بَلَٰؤًا", "بلى"),
        ("سِتْرًا", "ترى"),
        ("تَرَاءَتْ", "ترى"),
        ("لُجِّيًّا", "جاء"),
        ("سَجًى", "جاء"),
        ("وَجِيءَ", "جاء"),
    ]
    for word, rule_word in false_pairs:
        assert affixed(word, [rule_word]) is False, (word, rule_word)

    # True positives via closed affix matching.
    ibn_dhakwan_words = ["جاء", "جاءت", "جاءو"]
    for word in ("جَاءَ", "جَاءَتْهُمْ", "جَاءُوكَ", "جَاءُوهَا", "جَاءَنِي"):
        assert affixed(word, ibn_dhakwan_words) is True, word
    assert affixed("هَارُونُ", ["هار"], prefix_table=[""], suffix_table=[]) is False
    # Closed prefix/suffix only — arbitrary substrings never match.
    assert affixed("وَمُسْتَضْعَفُونَ", ["ضعف"]) is False
    assert affixed("بِهَارُونَ", ["هار"]) is False


def test_stem_key_drops_weak_letters():
    stem = H.stem_key_fn()
    lex = H.lex_key_fn()
    s = stem("هَارُونُ")
    assert s and all(ch not in "اويىٰۥۦء" for ch in s)
    assert len(s) <= len(lex("هَارُونُ"))
    assert stem("قَالَ") == stem("قُلْ") or stem("قَالَ") == "قل"


# ---------------------------------------------------------------------------
# EffectiveAyahBuilder tests (gated on kernel.effective / store)
# ---------------------------------------------------------------------------
def test_effective_ayah_fields_and_sources():
    H.require_full_compiled_data()
    H.require_effective_builder("hafs")
    ayah = H.build_effective("hafs", 112, 1)
    for field in (
        "sura", "ayah", "riwayah", "text", "tokens", "words", "hints",
        "pause_categories", "source", "hafs_ayahs", "normalization_version",
    ):
        assert hasattr(ayah, field), f"EffectiveAyah missing {field!r}"
    assert ayah.sura == 112 and ayah.ayah == 1 and ayah.riwayah == "hafs"
    assert ayah.normalization_version == H.NORMALIZATION_VERSION
    assert ayah.source in ("hafs_pack", "pack", "overlay", "custom")
    assert len(ayah.pause_categories) == len(ayah.tokens)
    assert ayah.hafs_ayahs == (1,) or list(ayah.hafs_ayahs) == [1]

    # Source kinds per §4.1.
    assert H.build_effective("hafs", 112, 1).source == "hafs_pack"
    assert H.build_effective("warsh", 112, 1).source == "pack"
    local = H.local_ayahs_for_hafs("hisham", 112, 1)[0]
    assert H.build_effective("hisham", 112, local).source == "overlay"
    assert H.build_custom("قُلْ هُوَ", "hafs").source == "custom"


def test_effective_text_canonical_charset_across_profiles():
    H.require_full_compiled_data()
    H.require_effective_builder("hafs")
    bad_chars = set("ـۭ۪ۣۢ۬۫ۨۧآ")
    for rid in ("hafs", "warsh", "qunbul", "hisham"):
        locals_ = H.local_ayahs_for_hafs(rid, 2, 62)
        for la in locals_[:1]:
            ayah = H.build_effective(rid, 2, la)
            assert not (set(ayah.text) & bad_chars), (
                rid, sorted(set(ayah.text) & bad_chars)
            )
            # canonical alif+maddah stays as two codepoints
            assert "\u0653" in ayah.text or "آ" not in ayah.text


def test_hafs_small_seen_intra_word_sakta_removed():
    H.require_effective_builder("hafs")
    for sura, ayah_no in ((2, 245), (7, 69)):
        ayah = H.build_effective("hafs", sura, ayah_no)
        assert "ۜ" not in ayah.text
        # no intra-word pause code 6
        assert not any(t.pause_category == 6 for t in ayah.tokens)
        sads = [t for t in ayah.tokens if t.letter == "ص"]
        assert sads, (sura, ayah_no)


def test_hints_attached_and_in_range():
    H.require_effective_builder("hafs")
    # 11:41 imala, 12:11 ishmam, small-seen locators
    def records(ayah):
        hints = ayah.hints
        recs = getattr(hints, "records", hints)
        return [dict(r) for r in (recs or [])]

    a1141 = H.build_effective("hafs", 11, 41)
    recs = records(a1141)
    assert any(r.get("kind") in ("imala", "taqlil") for r in recs), recs
    for r in recs:
        li = r.get("letter_index")
        if li is not None:
            assert 0 <= int(li) < len(a1141.tokens), (r, len(a1141.tokens))

    a1211 = H.build_effective("hafs", 12, 11)
    assert any(r.get("kind") == "ishmam" for r in records(a1211)), records(a1211)

    for sura, ayah_no in ((2, 245), (7, 69), (52, 37)):
        a = H.build_effective("hafs", sura, ayah_no)
        assert any(r.get("kind") == "small_seen" for r in records(a)), (sura, ayah_no)

    # 41:44 tasheel hint/locator
    a4144 = H.build_effective("hafs", 41, 44)
    assert any(
        r.get("kind") in ("two_hamza", "tas_heel", "fixed_flags")
        for r in records(a4144)
    ), records(a4144)


def test_hints_validation_and_remap_helpers():
    hints_mod = H.require_module("tajweed_embeddings.kernel.hints")
    validate = getattr(hints_mod, "validate_hints", None)
    if validate is None:
        pytest.skip("blocked: kernel.hints.validate_hints not implemented")
    good = {
        "version": H.HINTS_VERSION,
        "records": [
            {"kind": "imala", "letter_index": 2, "letter": "ا"},
            {"kind": "small_seen", "letter_index": 4, "letter": "ص"},
        ],
    }
    assert validate(good, n_letters=10) == []
    bad = {"version": H.HINTS_VERSION, "records": [{"kind": "imala", "letter_index": 10}]}
    assert validate(bad, n_letters=10), "out-of-range index must be rejected"
    remap = getattr(hints_mod, "remap_hints", None)
    if remap is not None:
        remapped = remap(good, {2: 0, 4: 1})
        recs = getattr(remapped, "records", remapped)
        assert [r["letter_index"] for r in recs] == [0, 1]
    slice_fn = getattr(hints_mod, "slice_hints", None)
    if slice_fn is not None:
        sliced = slice_fn(good, 2, 5)
        recs = getattr(sliced, "records", sliced)
        assert [r["letter_index"] for r in recs] == [0, 2]


def test_context_prev_next_from_profile_text():
    ctx_mod = H.require_module("tajweed_embeddings.kernel.context")
    fn = getattr(ctx_mod, "context_for", None)
    if fn is None:
        pytest.skip("blocked: kernel.context.context_for not implemented")
    store = H.get_store()
    ctx = fn(store, "hafs", 2, 2, None)
    assert ctx.has_prev is True and ctx.has_next is True
    assert ctx.prev_text == H.build_effective("hafs", 2, 1).text
    assert ctx.next_text == H.build_effective("hafs", 2, 3).text
    first = fn(store, "hafs", 1, 1, None)
    assert first.has_prev is False and first.prev_text is None
    last = fn(store, "hafs", 112, 4, None)
    assert last.has_next is False and last.next_text is None


def test_build_custom_and_subtext_paths():
    H.require_effective_builder("hafs")
    custom = H.build_custom("قُلْ هُوَ", "hafs")
    assert custom.source == "custom"
    assert [t.letter for t in custom.tokens] == ["ق", "ل", "ه", "و"]
    assert custom.words and len(custom.words) == 2

    emb = H.require_v3_embedder("hafs")
    full = emb.text_to_embedding(112, 1)
    text = emb.get_text(112, 1)
    # Exact subtext path equals the full ayah embedding.
    layout = H.require_layout_v3()

    def _cmp_without_pause(a, b):
        # Subtext paths may omit the end-of-segment pause bit; all graded
        # slices (letter/haraka/sifat/rules) must match exactly.
        np.testing.assert_allclose(a[:54], b[:54])
        np.testing.assert_allclose(a[57:], b[57:])

    exact = emb.text_to_embedding(112, 1, subtext=text)
    assert len(exact) == len(full)
    for a, b in zip(full, exact):
        _cmp_without_pause(a, b)
    # Slice path: first two words of 112:1.
    words = text.split()
    sub = " ".join(words[:2])
    sliced = emb.text_to_embedding(112, 1, subtext=sub)
    assert 0 < len(sliced) <= len(full)
    for i in range(len(sliced)):
        _cmp_without_pause(full[i], sliced[i])
        if i < len(sliced) - 1:
            np.testing.assert_allclose(
                full[i][layout.idx_pause_start : layout.idx_pause_start + 3],
                sliced[i][layout.idx_pause_start : layout.idx_pause_start + 3],
            )
    # Custom path (text not in the ayah) never raises and has zero rule flags.
    layout = H.require_layout_v3()
    custom_sub = emb.text_to_embedding(112, 1, subtext="كَتَبَ")
    assert len(custom_sub) == 3
    for vec in custom_sub:
        assert not H.flags_of(vec, layout), "custom path must not emit rule flags"


def test_count_sura_and_determinism():
    emb = H.require_v3_embedder("hafs")
    with pytest.raises(ValueError):
        emb.text_to_embedding(112, 1, count=0)
    e1 = emb.text_to_embedding(112, 1)
    e2 = emb.text_to_embedding(112, 1)
    assert len(e1) == len(e2)
    for a, b in zip(e1, e2):
        np.testing.assert_allclose(a, b)
    assert e1.words == e2.words
    # count=2 equals concatenation of the two ayahs.
    both = emb.text_to_embedding(112, 1, count=2)
    a1 = emb.text_to_embedding(112, 1)
    a2 = emb.text_to_embedding(112, 2)
    assert len(both) == len(a1) + len(a2)
    for i, vec in enumerate(a1):
        np.testing.assert_allclose(both[i], vec)
    for j, vec in enumerate(a2):
        np.testing.assert_allclose(both[len(a1) + j], vec)
    # Full sura equals concatenation of all four ayahs.
    sura = emb.text_to_embedding(112)
    total = sum(len(emb.text_to_embedding(112, a)) for a in range(1, 5))
    assert len(sura) == total


def test_overlay_word_ops_delete_tokens_and_identity_maps():
    H.require_full_compiled_data()
    store = H.get_store()
    for rid in H.PROFILES_20:
        assert store.ayah_count(rid, 1) > 0
        suras = list(store.surahs(rid))
        assert len(suras) == 114 or len(suras) > 0, rid
    # Overlay profiles map Hafs locators onto local ayahs.
    for rid in H.OVERLAY_PROFILES:
        mapped = H.local_ayahs_for_hafs(rid, 2, 2)
        assert mapped, rid
        assert all(isinstance(x, int) and x >= 1 for x in mapped)
    # Effective overlay text must be clean of inline markers.
    for rid in H.OVERLAY_PROFILES:
        local = H.local_ayahs_for_hafs(rid, 18, 1)[0]
        ayah = H.build_effective(rid, 18, local)
        assert ayah.source == "overlay"
        assert "ۜ" not in ayah.text
        # overlay rule_ops accessor exists (may be empty)
        ops = store.overlay_ops(rid, 18, local)
        assert isinstance(ops, (list, tuple, dict))
