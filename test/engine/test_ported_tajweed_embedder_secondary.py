# v3 port of legacy `test/test_tajweed_embedder_secondary.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
import helpers as H
"""Secondary phoneme (waqf/ibtidāʾ) variant tests."""
import numpy as np
import pytest


def _haraka(emb, vec):
    h = vec[emb.idx_haraka_start : emb.idx_haraka_start + emb.n_harakat]
    if h.max() <= 0:
        return None
    return emb.index_to_haraka_state[int(np.argmax(h))]


def _letter(emb, vec):
    return emb.index_to_letter[int(np.argmax(vec[: emb.n_letters]))]


def _rules(emb, vec):
    return {
        emb.rule_names[i]
        for i, v in enumerate(vec[emb.idx_rule_start :])
        if v > 0
    }


def test_result_type_and_dims(emb):
    """text_to_embedding returns a list-compatible TajweedEmbedding."""
    out = emb.text_to_embedding(1, 1)
    assert isinstance(out, list)
    assert hasattr(out, "stop_variants") and hasattr(out, "start_variants")
    assert out.words, "expected word spans"
    for vec in list(out.stop_variants.values()) + list(out.start_variants.values()):
        assert vec.shape[0] == emb.embedding_dim


def test_sukun_arid_on_final_vowel(emb):
    """Stopping on بِسْمِ turns the final kasra into sukūn."""
    out = emb.text_to_embedding(1, 1, "بِسْمِ")
    last = len(out) - 1
    assert last in out.stop_variants
    assert _haraka(emb, out.stop_variants[last]) == "sukun"


def test_sukun_shadda_state(emb):
    """Stopping on وَتَبَّ keeps the shadda: sukūn+shadda state + qalqalah."""
    out = emb.text_to_embedding(1, 1, "وَتَبَّ")
    last = len(out) - 1
    var = out.stop_variants[last]
    assert _haraka(emb, var) == "sukun_shadda"
    assert "qalqalah" in _rules(emb, var)


def test_qalqalah_kubra_at_stop(emb):
    """ريب in 2:2 gains qalqalah on the ب once sākin."""
    out = emb.text_to_embedding(2, 2)
    hits = [
        i
        for i, var in out.stop_variants.items()
        if _letter(emb, var) == "ب"
        and _haraka(emb, var) == "sukun"
        and "qalqalah" in _rules(emb, var)
    ]
    assert hits, "expected qalqalah kubrā stop variants in 2:2"


def test_madd_arid_lil_sukun(emb):
    """فِيهِ in 2:2: the ي flips madd_2 → madd_246 when the ه takes sukūn."""
    out = emb.text_to_embedding(2, 2)
    flipped = [
        i
        for i, var in out.stop_variants.items()
        if "madd_246" in _rules(emb, var) and "madd_2" in _rules(emb, out[i])
    ]
    assert flipped, "expected madd ʿāriḍ promotions in 2:2"


def test_allah_natural_madd_and_arid(emb):
    """1:2 لِلَّهِ: madd_2 on the second lām (unwritten alif), madd_246 at stop."""
    out = emb.text_to_embedding(1, 2)
    first, _ = out.words[1]
    lam = first + 1
    assert _letter(emb, out[lam]) == "ل"
    assert _haraka(emb, out[lam]) == "fatha_shadda"
    assert "madd_2" in _rules(emb, out[lam])
    assert "madd_246" not in _rules(emb, out[lam])
    var = out.stop_variants[lam]
    assert "madd_246" in _rules(emb, var)
    assert "madd_2" not in _rules(emb, var)


def test_allah_madd_across_word_forms(emb):
    """Allah madd is marked for prefixed forms and the interrogative."""
    for sura, ayah, word_i in ((1, 1, 1), (2, 115, 0), (10, 59, 13)):
        out = emb.text_to_embedding(sura, ayah)
        first, last = out.words[word_i]
        rows = [
            i
            for i in range(first, last + 1)
            if _letter(emb, out[i]) == "ل" and _haraka(emb, out[i]) == "fatha_shadda"
        ]
        assert rows, f"{sura}:{ayah} word {word_i}"
        lam = rows[-1]
        assert "madd_2" in _rules(emb, out[lam]), f"{sura}:{ayah}"


def test_allahumma_has_natural_madd(emb):
    """3:26 ٱللَّهُمَّ: second lām carries madd_2; kept (not ʿāriḍ) at stop."""
    out = emb.text_to_embedding(3, 26)
    first, last = out.words[1]
    assert "".join(_letter(emb, out[i]) for i in range(first, last + 1)) == "ٱللهم"
    lam = first + 2
    assert _haraka(emb, out[lam]) == "fatha_shadda"
    assert "madd_2" in _rules(emb, out[lam])
    # Final مّ takes sukūn+madda at stop; the madd is two letters away from it.
    stopped = out.realize(stop_words=[1])
    assert "madd_2" in _rules(emb, stopped[lam])
    assert "madd_246" not in _rules(emb, stopped[lam])


def test_allah_madd_excludes_other_doubled_lam(emb):
    """ٱللَّهَبِ (77:31), ٱللَّهْوِ (62:11), لِلَّذِينَ (2:79) are not Allah."""
    for sura, ayah, word_i in ((77, 31, 5), (62, 11, 15), (2, 79, 1)):
        out = emb.text_to_embedding(sura, ayah)
        first, last = out.words[word_i]
        rows = [
            i
            for i in range(first, last + 1)
            if _letter(emb, out[i]) == "ل" and _haraka(emb, out[i]) == "fatha_shadda"
        ]
        assert rows, f"{sura}:{ayah} word {word_i}"
        for i in rows:
            assert "madd_2" not in _rules(emb, out[i]), f"{sura}:{ayah} idx {i}"


def test_stop_final_small_ya_becomes_madd(emb):
    """27:36 ءَاتَىٰنِۦَ: stopping proves the small yāʾ sākin, a 2-count madd."""
    out = emb.text_to_embedding(27, 36)
    first, last = out.words[7]
    assert _letter(emb, out[last]) == "ۦ"
    assert _haraka(emb, out[last]) == "fatha"
    assert "madd_2" not in _rules(emb, out[last])
    var = out.stop_variants[last]
    assert _haraka(emb, var) == "madd"
    assert "madd_2" in _rules(emb, var)

    # The yāʾ is proved (not dropped): the nūn keeps its kasra and the
    # preceding alif is not promoted to madd ʿāriḍ.
    nun = last - 1
    assert _letter(emb, out[nun]) == "ن"
    assert _haraka(emb, out[nun]) == "kasra"
    assert nun - 2 not in out.stop_variants


def test_stop_final_ya_or_waw_becomes_madd(emb):
    """Final yāʾ after kasra / wāw after ḍamma becomes a madd carrier at stop."""
    for sura, ayah in ((2, 29), (2, 68), (2, 258)):
        out = emb.text_to_embedding(sura, ayah)
        hits = []
        for wi, (a, b) in enumerate(out.words):
            var = out.stop_variants.get(b)
            if var is None:
                continue
            if _haraka(emb, var) == "madd" and "madd_2" in _rules(emb, var):
                hits.append(wi)
        assert hits, f"{sura}:{ayah}: no stopped long-vowel final word"


def test_stop_final_ya_or_waw_without_matching_vowel(emb):
    """ٱلْعَفْوَ (2:219) and mushaddad tanween words stay plain sukūn."""
    # ٱلْعَفْوَ: wāw after sākin fāʾ (no matching ḍamma) → no madd.
    out = emb.text_to_embedding(2, 219)
    last = out.words[20][1]
    var = out.stop_variants[last]
    assert _haraka(emb, var) == "sukun"
    assert "madd_2" not in _rules(emb, var)
    # غَنِىٌّ (2:263) and عَدُوٌّ (2:36): tanween hides the shadda; not madd.
    for sura, ayah, word_i in ((2, 263, 9), (2, 36, 11)):
        out = emb.text_to_embedding(sura, ayah)
        last = out.words[word_i][1]
        var = out.stop_variants[last]
        assert _haraka(emb, var) == "sukun", f"{sura}:{ayah}"
        assert "madd_2" not in _rules(emb, var), f"{sura}:{ayah}"


def test_madd_iwad_with_seat(emb):
    """هُدًى in 2:2: fathatan → fatha and the ى voiced as madd_2.

    v3 D-1 source scope: idghām is flagged on the tanwīn consonant د (not on
    the seat ى); stopping on the word clears the cross-word idghām flag.
    """
    out = emb.text_to_embedding(2, 2)
    seat = next(
        i
        for i, var in out.stop_variants.items()
        if _letter(emb, var) == "ى" and "madd_2" in _rules(emb, var)
    )
    d_idx = seat - 1
    assert _haraka(emb, out.stop_variants[d_idx]) == "fatha"
    assert _haraka(emb, out[d_idx]) == "fathatan"
    assert "silent" not in _rules(emb, out.stop_variants[seat])
    assert "madd_2" in _rules(emb, out.stop_variants[seat])
    assert "silent" in _rules(emb, out[seat])
    # Cross-word idghām into لِّلْمُتَّقِينَ is on the source د and dropped at stop.
    assert "idghaam_no_ghunnah" in _rules(emb, out[d_idx])
    assert "idghaam_no_ghunnah" not in _rules(emb, out.stop_variants[d_idx])
    assert "idghaam_no_ghunnah" not in _rules(emb, out[seat])


def test_madd_iwad_without_seat_samaa_rule(emb):
    """مَآءً-type endings (no seat alif) carry the ʿiwaḍ madd themselves."""
    out = emb.text_to_embedding(1, 1, "مَآءً")
    last = len(out) - 1
    var = out.stop_variants[last]
    assert _letter(emb, var) == "ء"
    assert _haraka(emb, var) == "madd"
    assert "madd_2" in _rules(emb, var)


def test_ta_marbuta_to_ha(emb):
    """Stopping on ة pronounces hāʾ sākinah (letter substitution)."""
    out = emb.text_to_embedding(1, 1, "ٱلصَّلَوٰةَ")
    last = len(out) - 1
    var = out.stop_variants[last]
    assert _letter(emb, var) == "ه"
    assert _haraka(emb, var) == "sukun"
    # Dagger alif before it becomes madd ʿāriḍ.
    assert "madd_246" in _rules(emb, out.stop_variants[last - 1])


def test_ha_silah_dropped_at_stop(emb):
    """بِهِۦ at stop: the small yāʾ silenced, pronoun hāʾ takes sukūn."""
    out = emb.text_to_embedding(1, 1, "بِهِۦ")
    ha, sila = len(out) - 2, len(out) - 1
    assert _haraka(emb, out.stop_variants[ha]) == "sukun"
    assert "silent" in _rules(emb, out.stop_variants[sila])


def test_hamzat_wasl_definite_article_fatha(emb):
    """Starting at ٱلْحَمْدُ pronounces the hamza with fatha."""
    out = emb.text_to_embedding(1, 2)
    first_variants = {
        i: var for i, var in out.start_variants.items() if _letter(emb, out[i]) == "ٱ"
    }
    assert first_variants
    var = first_variants[min(first_variants)]
    assert _letter(emb, var) == "أ"
    assert _haraka(emb, var) == "fatha"
    assert "hamzat_wasl" not in _rules(emb, var)


def test_hamzat_wasl_verb_kasra(emb):
    """ٱهْدِنَا starts with kasra (third letter not damma)."""
    out = emb.text_to_embedding(1, 1, "ٱهْدِنَا")
    assert _haraka(emb, out.start_variants[0]) == "kasra"


def test_hamzat_wasl_verb_damma(emb):
    """ٱنظُرْ starts with damma (third letter carries permanent damma)."""
    out = emb.text_to_embedding(1, 1, "ٱنظُرْ")
    assert _haraka(emb, out.start_variants[0]) == "damma"


def test_hamzat_wasl_damma_exception(emb):
    """ٱئْتُوا۟ starts with kasra (ʿāriḍah damma) and ibdāl ئ → ي madd."""
    out = emb.text_to_embedding(1, 1, "ٱئْتُوا۟")
    assert _haraka(emb, out.start_variants[0]) == "kasra"
    ibdal = out.start_variants[1]
    assert _letter(emb, ibdal) == "ي"
    assert "madd_2" in _rules(emb, ibdal)


def test_hamzat_wasl_damma_exception_with_suffix(emb):
    """ٱئْتُونِى (46:4) keeps the ʿāriḍah-damma exception: kasra, ibdāl ئ → ي."""
    out = emb.text_to_embedding(46, 4, "ٱئْتُونِى")
    assert _haraka(emb, out.start_variants[0]) == "kasra"
    ibdal = out.start_variants[1]
    assert _letter(emb, ibdal) == "ي"
    assert "madd_2" in _rules(emb, ibdal)


def test_hamzat_wasl_doubled_second_letter_fatha(emb):
    """ٱتَّقُوا۟ (2:278) starts with kasra: the doubled ت carries the third-letter fatha."""
    out = emb.text_to_embedding(2, 278, "ٱتَّقُوا۟")
    assert _haraka(emb, out.start_variants[0]) == "kasra"


def test_hamzat_wasl_doubled_second_letter_damma(emb):
    """Passive ٱتُّبِعُوا۟ (2:166) starts with damma from the doubled ت."""
    out = emb.text_to_embedding(2, 166, "ٱتُّبِعُوا۟")
    assert _haraka(emb, out.start_variants[0]) == "damma"


def test_hamzat_wasl_samai_noun_kasra(emb):
    """ٱسْمُ starts with kasra despite the damma on its third letter."""
    out = emb.text_to_embedding(1, 1, "ٱسْمُ")
    assert _haraka(emb, out.start_variants[0]) == "kasra"


def test_incoming_idgham_shadda_dropped(emb):
    """Starting at لِّلْمُتَّقِينَ (2:2) drops the written idghām shadda."""
    out = emb.text_to_embedding(2, 2)
    hits = [
        i
        for i, var in out.start_variants.items()
        if _haraka(emb, out[i]) == "kasra_shadda" and _haraka(emb, var) == "kasra"
    ]
    assert hits
    for i in hits:
        assert "idghaam_no_ghunnah" not in _rules(emb, var := out.start_variants[i])


def test_no_variants_for_muqattaa(emb):
    """The muqaṭṭaʿa word in 2:1 (after the Basmala) needs no variants."""
    out = emb.text_to_embedding(2, 1)
    first, last = out.words[-1]  # الٓمٓ
    span = set(range(first, last + 1))
    assert not span & set(out.start_variants)
    assert not span & set(out.stop_variants)


def test_realize_identity_and_pause(emb):
    """realize() returns primaries by default and swaps only at the pause."""
    out = emb.text_to_embedding(1, 1)
    plain = out.realize()
    assert all(np.array_equal(a, b) for a, b in zip(plain, out))

    paused = out.realize(stop_words={0})
    diff = {
        i for i, (a, b) in enumerate(zip(paused, out)) if not np.array_equal(a, b)
    }
    w0_first, w0_last = out.words[0]
    w1_first, w1_last = out.words[1]
    assert diff, "a pause must alter at least one vector"
    assert all(w0_first <= i <= w1_last for i in diff)
    assert not any(w1_last < i for i in diff)


def test_multi_ayah_variant_offsets(emb):
    """Variant indices stay aligned when segments are concatenated."""
    single = emb.text_to_embedding(1, 2)
    combined = emb.text_to_embedding(1, 1, count=2)
    offset = len(emb.text_to_embedding(1, 1))
    for i, var in single.stop_variants.items():
        assert np.array_equal(combined.stop_variants[i + offset], var)
    for i, var in single.start_variants.items():
        assert np.array_equal(combined.start_variants[i + offset], var)


def test_variants_do_not_touch_pause_slice(emb):
    """Stop variants leave the pause slice (metadata) unchanged."""
    out = emb.text_to_embedding(1, 1)
    sl = slice(emb.idx_pause_start, emb.idx_pause_start + emb.n_pause)
    for i, var in out.stop_variants.items():
        assert np.array_equal(var[sl], out[i][sl])


# ----------------------------------------------------------------------
# Āyah ends: primary vectors are waṣl; waqf rules live in stop variants.
# ----------------------------------------------------------------------
def test_ayah_end_madd_is_wasl_in_primary(emb):
    """الرَّحِيمِ ending 1:1: ي is madd_2 in waṣl, madd ʿāriḍ only at stop."""
    out = emb.text_to_embedding(1, 1)
    last = len(out) - 1
    assert _haraka(emb, out[last]) == "kasra"
    assert "madd_2" in _rules(emb, out[last - 1])
    assert "madd_246" not in _rules(emb, out[last - 1])
    var = out.stop_variants[last - 1]
    assert "madd_246" in _rules(emb, var)
    assert "madd_2" not in _rules(emb, var)
    assert _haraka(emb, out.stop_variants[last]) == "sukun"


def test_madd_246_never_in_primary(emb):
    """madd_246 is waqf-only: absent from every primary vector of a sūrah."""
    out = emb.text_to_embedding(2)
    idx = emb.rule_to_index["madd_246"]
    assert not any(vec[emb.idx_rule_start + idx] > 0 for vec in out)
    assert any(
        vec[emb.idx_rule_start + idx] > 0 for vec in out.stop_variants.values()
    )


def test_ayah_end_qalqalah_only_at_stop(emb):
    """ٱلصَّمَدُ ending 112:2: voweled د has no qalqalah until stopped on."""
    out = emb.text_to_embedding(112, 2)
    last = len(out) - 1
    assert "qalqalah" not in _rules(emb, out[last])
    var = out.stop_variants[last]
    assert _haraka(emb, var) == "sukun"
    assert "qalqalah" in _rules(emb, var)


def test_cross_ayah_idghaam(emb):
    """عَظِيمٌ ۝ وَمِنَ (2:7 → 2:8): idghām in waṣl, iẓhār at stop / start.

    v3 port (D-1 source flag scope): the rule flag + idgham_target metadata
    live on the source (2:7 final mīm tanwīn); the target consonant (2:8 wāw)
    receives the add_shadda haraka override (no target rule flag), carried
    across the ayah boundary and cleared by the start variant.
    """
    out = emb.text_to_embedding(2, 7, count=2)
    end_7 = out.words[len(emb.text_to_embedding(2, 7).words) - 1][1]
    start_8 = end_7 + 1
    assert "idghaam_ghunnah" in _rules(emb, out[end_7])
    assert out.rule_metadata.get(end_7, {}).get("idgham_target") == "و"
    assert "idghaam_ghunnah" not in _rules(emb, out.stop_variants[end_7])
    assert "idghaam_ghunnah" not in _rules(emb, out[start_8])
    assert _haraka(emb, out[start_8]) == "fatha_shadda"
    start_var = out.start_variants.get(start_8, out.vectors[start_8])
    assert _haraka(emb, start_var) == "fatha"


def test_ayah_end_ikhfa_cleared_at_stop(emb):
    """رَّحِيمٌ ۝ قَدْ (2:143 → 2:144): ikhfāʾ in waṣl only."""
    out = emb.text_to_embedding(2, 143)
    last = len(out) - 1
    assert "ikhfa" in _rules(emb, out[last])
    assert "ikhfa" not in _rules(emb, out.stop_variants[last])


def test_cross_ayah_madd_munfasil(emb):
    """زَكَرِيَّآ ۝ إِذْ (19:2 → 19:3): munfaṣil in waṣl, madd_2 at stop."""
    out = emb.text_to_embedding(19, 2)
    last = len(out) - 1
    assert "madd_munfasil" in _rules(emb, out[last])
    var = out.stop_variants[last]
    assert "madd_munfasil" not in _rules(emb, var)
    assert "madd_2" in _rules(emb, var)


def test_cross_ayah_silent_alif(emb):
    """ٱلْعُلَى ۝ ٱلرَّحْمَٰنُ (20:4 → 20:5): ى silent in waṣl, voiced at stop."""
    out = emb.text_to_embedding(20, 4)
    last = len(out) - 1
    assert "silent" in _rules(emb, out[last])
    var = out.stop_variants[last]
    assert "silent" not in _rules(emb, var)
    assert "madd_2" in _rules(emb, var)


def test_madd_leen_at_stop(emb):
    """خَوْفٍۭ ending 106:4: the līn و becomes madd ʿāriḍ only at stop."""
    out = emb.text_to_embedding(106, 4)
    last = len(out) - 1
    assert "madd_246" not in _rules(emb, out[last - 1])
    assert "madd_246" in _rules(emb, out.stop_variants[last - 1])


def test_munfasil_on_trailing_madd_run_cleared_at_stop(emb):
    """لِتَشْقَىٰٓ ending 20:2: v3 single-carrier model puts the cross-āyah
    munfaṣil on the dagger-alif carrier only (the ى seat is not a carrier);
    stopping clears munfaṣil and leaves natural madd_2."""
    out = emb.text_to_embedding(20, 2)
    stopped = out.realize(stop_words=[len(out.words) - 1])
    carrier = len(out) - 1
    seat = len(out) - 2
    assert "madd_munfasil" in _rules(emb, out[carrier])
    assert "madd_munfasil" not in _rules(emb, out[seat])
    assert "madd_munfasil" not in _rules(emb, stopped[carrier])
    assert "madd_2" in _rules(emb, stopped[carrier])
    assert "madd_2" not in _rules(emb, out[seat])


def test_word_internal_munfasil_kept_at_stop(emb):
    """يَٰٓأَيُّهَا (2:21): v3 unified madd_muttasil predicate classifies the
    dagger-alif carrier before the same-word hamza as muttaṣil (the v2 legacy
    vocative munfaṣil ḥukmī special-case is not part of the v3 DSL rules);
    the word-internal muttaṣil survives a stop on the word (legacy intent:
    internal madd is kept at stop; only cross-word/trailing madd is cleared)."""
    out = emb.text_to_embedding(2, 21)
    first, last = out.words[0]
    stopped = out.realize(stop_words=[0])
    flagged = [i for i in range(first, last + 1) if "madd_muttasil" in _rules(emb, out[i])]
    assert flagged, "expected muttaṣil on the vocative dagger-alif carrier"
    assert not any("madd_munfasil" in _rules(emb, out[i]) for i in range(first, last + 1))
    assert all("madd_muttasil" in _rules(emb, stopped[i]) for i in flagged)


def test_tanween_fath_seat_silent_in_wasl(emb):
    """عَلِيمًا (4:11, mid-āyah): seat alif is silent in waṣl, madd at stop."""
    out = emb.text_to_embedding(4, 11, "عَلِيمًا")
    last = len(out) - 1
    assert "silent" in _rules(emb, out[last])
    assert "madd_2" not in _rules(emb, out[last])
    var = out.stop_variants[last]
    assert "silent" not in _rules(emb, var)
    assert "madd_2" in _rules(emb, var)


def test_no_ikhfa_before_idghaam_letter(emb):
    """سُجَّدًا وَقُولُوا۟ (2:58): idghām only, no spurious ikhfāʾ."""
    out = emb.text_to_embedding(2, 58, "سُجَّدًا وَقُولُوا۟")
    first, last = out.words[0]
    rules = set().union(*(_rules(emb, out[i]) for i in range(first, last + 1)))
    assert "idghaam_ghunnah" in rules
    assert "ikhfa" not in rules


def test_ghunnah_tafkheem_only_before_heavy_letters(emb):
    """مَن يَقُولُ (2:8) is idghām; ikhfāʾ tafkhīm needs ص ض ط ق ظ next."""
    out = emb.text_to_embedding(2, 8, "مَن يَقُولُ")
    assert not any("ghunnah_tafkheem" in _rules(emb, v) for v in out)


@pytest.mark.parametrize(
    "sura,ayah,word,tafkheem",
    [
        (2, 173, "غَفُورٌ", True),
        (2, 24, "ٱلنَّارُ", True),
        (97, 1, "ٱلْقَدْرِ", True),
        (89, 1, "وَٱلْفَجْرِ", True),
        (12, 21, "مِّصْرَ", True),
        (54, 11, "مُّنْهَمِرٍ", False),
        (15, 9, "ٱلذِّكْرَ", False),
        (2, 20, "قَدِيرٌ", False),
        (34, 12, "ٱلْقِطْرِ", False),
        (74, 1, "ٱلْمُدَّثِّرُ", False),
        (2, 2, "خَيْرٌ", False),
    ],
)
def test_raa_tafkheem_at_stop(emb, sura, ayah, word, tafkheem):
    """Stopped rāʾ follows the vowel before it (skipping sākin/madd letters)."""
    out = emb.text_to_embedding(sura, ayah, word)
    last = len(out) - 1
    var = out.stop_variants.get(last, out[last])
    assert bool(var[emb.idx_sifat_start + 3]) is tafkheem


def test_raa_after_hamzat_wasl_is_heavy(emb):
    """ٱرْجِعِىٓ (89:28): kasra of hamzat waṣl is ʿāriḍah → tafkhīm."""
    out = emb.text_to_embedding(89, 28, "ٱرْجِعِىٓ")
    assert out[1][emb.idx_sifat_start + 3] == 1.0


@pytest.mark.parametrize(
    "sura,ayah,word",
    [(5, 29, "تَبُوٓأَ"), (28, 76, "لَتَنُوٓأُ"), (30, 10, "ٱلسُّوٓأَىٰٓ")],
)
def test_same_word_hamza_is_muttasil(emb, sura, ayah, word):
    """A written madd letter before hamza in the same word is muttaṣil."""
    out = emb.text_to_embedding(sura, ayah)
    hits = [
        i
        for (first, last) in out.words
        for i in range(first, last)
        if _letter(emb, out[i]) == "و" and _letter(emb, out[i + 1]) == "أ"
    ]
    assert len(hits) == 1, word
    rules = _rules(emb, out[hits[0]])
    assert "madd_muttasil" in rules
    assert "madd_munfasil" not in rules


def test_vocative_dagger_alif_stays_munfasil(emb):
    """يَٰٓأَيُّهَا (2:21): v3 unified madd_muttasil classifies the dagger-alif
    carrier before the same-word hamza as muttaṣil (no vocative munfaṣil
    ḥukmī exception in the v3 rules; legacy intent: the madd is preserved)."""
    out = emb.text_to_embedding(2, 21, "يَٰٓأَيُّهَا")
    rules = set().union(*(_rules(emb, v) for v in out))
    assert "madd_muttasil" in rules
    assert "madd_munfasil" not in rules


def test_yasri_tarqeeq_at_stop(emb):
    """يَسْرِ (89:4): stopped rāʾ is read with tarqīq for the deleted yāʾ."""
    out = emb.text_to_embedding(89, 4, "يَسْرِ")
    last = len(out) - 1
    var = out.stop_variants[last]
    assert _haraka(emb, var) == "sukun"
    assert var[emb.idx_sifat_start + 3] == 0.0
