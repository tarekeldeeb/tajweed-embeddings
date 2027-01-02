"""Predicate-vocabulary and predicate-semantics tests (architecture §3.3, §8.1).

Covers the closed predicate registry, arg-schema acceptance, selector defaults,
``sakt_between``, the strict ``lex_key`` false-positive/true-positive classes,
and direct ``RuleEngine.apply`` semantics on synthetic canonical text.
"""
from __future__ import annotations

import numpy as np
import pytest

import helpers as H


PREDICATE_SAMPLE_ARGS = {
    "letter": "ق",
    "letter_in": ["ق", "ط"],
    "letter_in_table": "base/qalqalah_letters",
    "letter_class": "heavy",
    "haraka": "sukun",
    "haraka_in": ["sukun", "sukun_zero"],
    "has_shadda": True,
    "has_tanwin": False,
    "is_sakin": True,
    "is_moving": False,
    "is_madd_carrier": True,
    "is_madd_letter": True,
    "carrier_role": "primary",
    "is_silent_seat": False,
    "is_tanwin_seat": False,
    "is_word_seat_before_dagger": False,
    "is_hamza_qat": True,
    "is_hamzat_wasl": False,
    "is_hamza_ibr": False,
    "is_silent_circle": False,
    "is_nun_sakin_or_tanwin": True,
    "word_position": "last",
    "pos_in_word": 0,
    "word_letter_count": 3,
    "is_shadda_target": False,
    "is_letter_variant": "small_seen",
    "pause_category": 0,
    "pause_category_in": [0, 1],
    "sakt_between": False,
    "prev": {"letter_in": ["ا"]},
    "next": {"letter_in": ["ق"]},
    "prev_pronounced": {"letter_in": ["ا"]},
    "next_pronounced": {"letter_in": ["ق"]},
    "precedes_hamzat_wasl": True,
    "follows_hamzat_wasl": False,
    "next_ayah_starts_with": ["ٱ"],
    "prev_ayah_ends_with": ["ا"],
    "is_first_in_word": False,
    "is_last_in_word": True,
    "profile_flag": {"path": "features.sakt.four_hafs", "eq": True},
    "profile_table": {"table": "base/qalqalah_letters", "contains": "ق"},
    "hint": {"kind": "imala"},
    "madd_policy": {"rule": "madd_munfasil", "includes": 4},
    "word_matches": ["قل"],
    "word_matches_affixed": {
        "words": ["جاء"],
        "prefix_table": ["و"],
        "suffix_table": ["ه"],
    },
    "word_in_table": "base/allah_words",
    "locator_in_table": {"table": "hafs/sakt_positions", "kind": "four_hafs"},
    "locator": "18:1",
    "muqattaat_word": True,
    "in_muqattaat_surah": True,
    "is_farq_word": True,
    "is_allah_word": True,
    "next_letter_in_table": "base/ikhfa_letters",
    "exception_match": {"table": "hafs/sakt_positions", "stem": False},
    "word_prefix": ["و"],
    "word_suffix": ["ه"],
}


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------
def test_predicate_registry_is_closed_vocabulary():
    mod = H.require_module("tajweed_embeddings.dsl.predicates")
    reg = getattr(mod, "PREDICATES", None)
    assert isinstance(reg, dict) and reg, "dsl.predicates.PREDICATES missing/empty"
    names = set(reg)
    expected = set(H.PREDICATE_NAMES)
    assert expected <= names, f"missing predicates: {sorted(expected - names)}"
    assert names <= expected, f"unlisted predicates in closed registry: {sorted(names - expected)}"
    spec = reg["letter"]
    for attr in ("name", "arg_schema", "fn"):
        assert hasattr(spec, attr), f"PredicateSpec missing {attr}"
    assert callable(spec.fn)


def test_effect_registry_is_closed_vocabulary():
    mod = H.require_module("tajweed_embeddings.dsl.effects")
    reg = getattr(mod, "EFFECTS", None)
    assert isinstance(reg, dict) and reg, "dsl.effects.EFFECTS missing/empty"
    names = set(reg)
    expected = set(H.EFFECT_NAMES)
    assert expected <= names, f"missing effects: {sorted(expected - names)}"
    assert names <= expected, f"unlisted effects in closed registry: {sorted(names - expected)}"
    spec = reg["set_flag"]
    for attr in ("name", "arg_schema", "fn"):
        assert hasattr(spec, attr), f"EffectSpec missing {attr}"
    assert callable(spec.fn)


def test_every_predicate_leaf_accepted_by_validator():
    H.require_rule_docs()
    base = H.first_rule_doc()
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "validate_rule_doc", None)
    if fn is None:
        pytest.skip("blocked: validator.validate_rule_doc not implemented")
    problems = []
    for name in H.PREDICATE_NAMES:
        arg = PREDICATE_SAMPLE_ARGS.get(name, True)
        doc = __import__("copy").deepcopy(base)
        doc["when"] = {name: arg}
        c, exc, res = H.call_collect_codes(fn, doc)
        errs = H.error_issues(res)
        if exc is not None or "L-06" in c or errs:
            problems.append((name, arg, exc, sorted(c), errs[:2]))
    assert not problems, f"predicate arg schemas rejected valid leaves: {problems[:8]}"


def test_selector_predicates_accept_documented_keys():
    H.require_rule_docs()
    base = H.first_rule_doc()
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "validate_rule_doc", None)
    if fn is None:
        pytest.skip("blocked: validator.validate_rule_doc not implemented")
    selector = {
        "same_word": False,
        "skip_silent_seats": True,
        "skip_tanwin_seats": True,
        "skip_pause": True,
        "allow_next_ayah_context": False,
        "letter_in": ["ق"],
    }
    problems = []
    for name in ("prev", "next", "prev_pronounced", "next_pronounced"):
        doc = __import__("copy").deepcopy(base)
        doc["when"] = {"all": [{name: selector}]}
        c, exc, res = H.call_collect_codes(fn, doc)
        if exc is not None or "L-06" in c or H.error_issues(res):
            problems.append((name, exc, sorted(c)))
    assert not problems, problems
    # unknown selector key rejected (L-06)
    doc = __import__("copy").deepcopy(base)
    doc["when"] = {"all": [{"next_pronounced": {"letter": "ق", "zz_bad_key": 1}}]}
    c, exc, res = H.call_collect_codes(fn, doc)
    all_codes = set(c) | H.collect_codes(res) | H.collect_codes(exc)
    assert "L-06" in all_codes, f"unknown selector key not rejected: {all_codes}"


# ---------------------------------------------------------------------------
# Direct RuleEngine semantics on synthetic canonical text
# ---------------------------------------------------------------------------
def _engine(riwayah="hafs"):
    H.require_full_compiled_data()
    evaluator = H.require_module("tajweed_embeddings.dsl.evaluator")
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    store = H.get_store()
    layout = H.require_layout_v3()
    pack = loader.load_compiled_rulepack()
    profile = store.profile(riwayah)
    tables = store.tables(riwayah)
    builder, _s, _p, _t = H.require_effective_builder(riwayah)
    return evaluator.RuleEngine(pack, profile, tables, layout), builder, layout, profile, tables


def _flags_rows(res, layout):
    rows = res.flags
    if isinstance(rows, np.ndarray):
        rows = list(rows)
    out = []
    for row in rows:
        arr = np.asarray(row)
        out.append(
            {layout.rule_names[j] for j in range(layout.n_rules) if float(arr[j]) > 0}
        )
    return out


def _ctx(next_text=None, prev_text=None):
    types = H.require_module("tajweed_embeddings.kernel.types")
    return types.AyahContext(
        sura=1,
        ayah=1,
        prev_text=prev_text,
        next_text=next_text,
        has_prev=prev_text is not None,
        has_next=next_text is not None,
    )


def _apply_custom(text, riwayah="hafs", context=None):
    engine, builder, layout, profile, tables = _engine(riwayah)
    ayah = builder.build_custom(text, riwayah)
    res = engine.apply(ayah, context)
    return ayah, res, layout


def _tok(ayah, *, letter=None, word_index=None, letter_offset=None):
    toks = list(ayah.tokens)
    if word_index is not None:
        toks = [t for t in toks if t.word_idx == word_index]
    if letter_offset is not None:
        return toks[letter_offset]
    if letter is not None:
        for t in toks:
            if t.letter == letter:
                return t
    raise AssertionError(f"token not found letter={letter} word={word_index}")


def test_engine_qalqalah_and_tanwin_negative():
    ayah, res, layout = _apply_custom("يَلِدْ")
    rows = _flags_rows(res, layout)
    assert rows, "engine produced no result rows"
    d = _tok(ayah, letter="د")
    assert "qalqalah" in rows[d.idx], rows
    # tanwin is not sākin: أَحَدٌ has no qalqalah in primary
    ayah2, res2, layout2 = _apply_custom("أَحَدٌ")
    rows2 = _flags_rows(res2, layout2)
    d2 = _tok(ayah2, letter="د")
    assert "qalqalah" not in rows2[d2.idx], rows2


def test_engine_idgham_ghunnah_cross_word_and_target_shadda():
    ayah, res, layout = _apply_custom("مَن يَقُولُ")
    rows = _flags_rows(res, layout)
    n = _tok(ayah, letter="ن")
    y = _tok(ayah, letter="ي")
    assert "idghaam_ghunnah" in rows[n.idx], rows
    assert n.idx in res.haraka_overrides  # source loses vowel in idghām
    assert res.haraka_overrides[n.idx] is None
    assert y.idx in res.haraka_overrides
    assert str(res.haraka_overrides[y.idx]).endswith("_shadda")
    md = (res.rule_metadata.get(n.idx) or {})
    assert md.get("idgham_target") == "ي", res.rule_metadata


def test_engine_ikhfa_heavy_ghunnah_tafkheem_and_metadata():
    ayah, res, layout = _apply_custom("مِن قَبْلِ")
    rows = _flags_rows(res, layout)
    n = _tok(ayah, letter="ن")
    assert "ikhfa" in rows[n.idx], rows
    assert "ghunnah_tafkheem" in rows[n.idx], rows
    md = res.rule_metadata.get(n.idx) or {}
    assert md.get("ikhfa_target") == "ق", md


def test_engine_iqlab_before_ba():
    ayah, res, layout = _apply_custom("مِنۢ بَعْدِ")
    rows = _flags_rows(res, layout)
    n = _tok(ayah, letter="ن")
    b = _tok(ayah, letter="ب")
    assert "iqlab" in rows[n.idx], rows
    md = res.rule_metadata.get(n.idx) or {}
    assert md.get("iqlab_target") == "ب", md


def test_engine_idgham_shafawi_and_ikhfa_shafawi():
    ayah, res, layout = _apply_custom("لَكُم مَّا")
    rows = _flags_rows(res, layout)
    m1 = _tok(ayah, letter="م", letter_offset=2)
    assert "idghaam_shafawi" in rows[m1.idx], rows
    ayah2, res2, layout2 = _apply_custom("لَكُم بَعْدُ")
    rows2 = _flags_rows(res2, layout2)
    m = _tok(ayah2, letter="م")
    assert "ikhfa_shafawi" in rows2[m.idx], rows2


def test_engine_hamzat_wasl_at_ayah_start_and_lam_shamsiyyah():
    ayah, res, layout = _apply_custom("ٱلشَّمْسُ")
    rows = _flags_rows(res, layout)
    wasl = _tok(ayah, letter="ٱ")
    lam = _tok(ayah, letter="ل")
    assert "hamzat_wasl" in rows[wasl.idx], rows
    assert "lam_shamsiyyah" in rows[lam.idx], rows
    ayah2, res2, layout2 = _apply_custom("ٱلْقَمَرُ")
    rows2 = _flags_rows(res2, layout2)
    lam2 = _tok(ayah2, letter="ل")
    assert "lam_shamsiyyah" not in rows2[lam2.idx], rows2


def test_engine_silent_before_wasl_skip_pause_and_cross_ayah():
    # bare long vowel before hamzat waṣl: silent + madd_2
    ayah, res, layout = _apply_custom("فِى ٱلْأَرْضِ")
    rows = _flags_rows(res, layout)
    ya = _tok(ayah, letter="ى")
    assert {"silent", "madd_2"} <= rows[ya.idx], rows
    # across a pause glyph (skip_pause default True)
    ayah_p, res_p, layout_p = _apply_custom("فِى ۗ ٱلْأَرْضِ")
    rows_p = _flags_rows(res_p, layout_p)
    ya_p = _tok(ayah_p, letter="ى")
    assert {"silent", "madd_2"} <= rows_p[ya_p.idx], rows_p
    # cross-ayah only with allow_next_ayah_context + has_next context
    ayah_c, res_c, layout_c = _apply_custom("فِى", context=_ctx(next_text="ٱلْأَرْضِ"))
    rows_c = _flags_rows(res_c, layout_c)
    ya_c = _tok(ayah_c, letter="ى")
    assert {"silent", "madd_2"} <= rows_c[ya_c.idx], rows_c
    ayah_n, res_n, layout_n = _apply_custom("فِى")
    rows_n = _flags_rows(res_n, layout_n)
    ya_n = _tok(ayah_n, letter="ى")
    assert "silent" not in rows_n[ya_n.idx], "must not fabricate next-āyah context"


def test_engine_madd_munfasil_muttasil_and_stop_cross_flags():
    ayah, res, layout = _apply_custom("بِمَا أُنزِلَ")
    rows = _flags_rows(res, layout)
    alif = _tok(ayah, letter="ا")
    assert "madd_munfasil" in rows[alif.idx], rows
    assert alif.idx in res.cross_stop, res.cross_stop
    # same-word hamza -> madd_muttasil, not munfasil
    ayah2, res2, layout2 = _apply_custom("جَاءَ")
    rows2 = _flags_rows(res2, layout2)
    alif2 = _tok(ayah2, letter="ا")
    assert "madd_muttasil" in rows2[alif2.idx], rows2
    assert "madd_munfasil" not in rows2[alif2.idx]


def test_engine_silent_circle_only_silent_no_madd():
    ayah, res, layout = _apply_custom("أُو۟لَٰٓئِكَ")
    rows = _flags_rows(res, layout)
    waw = _tok(ayah, letter="و")
    assert "silent" in rows[waw.idx], rows
    assert "madd_2" not in rows[waw.idx], "silent-circle wāw must not carry madd_2"


def test_engine_next_pronounced_skips_tanwin_seat():
    ayah, res, layout = _apply_custom("هُدًى لِّلْمُتَّقِينَ")
    rows = _flags_rows(res, layout)
    d = _tok(ayah, letter="د")
    assert "idghaam_no_ghunnah" in rows[d.idx], rows
    # seat ى is skipped (not the rule source and no madd_2)
    y = _tok(ayah, letter="ى")
    assert "madd_2" not in rows[y.idx], rows


# ---------------------------------------------------------------------------
# sakt_between and lexical controls via the v3 embedder
# ---------------------------------------------------------------------------
def test_sakt_between_blocks_cross_word_idgham():
    H.require_full_compiled_data()
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    for sura, ayah_no, word_letters in ((83, 14, "بل"), (75, 27, "من")):
        out = emb.text_to_embedding(sura, ayah_no)
        eff = H.build_effective("hafs", sura, ayah_no)
        words = H.embedding_words(out, layout, emb)
        hit = None
        for w in words:
            if "".join(ch for ch in w["chars"] if ch in word_letters) == word_letters:
                hit = w
                break
        assert hit is not None, (sura, ayah_no, [w["chars"] for w in words])
        for seg in hit["seg"]:
            assert not (seg["flags"] & {"idghaam_no_ghunnah", "idghaam_ghunnah", "idghaam_mutaqaribayn"}), (
                sura, ayah_no, seg
            )
    # Control: tanwīn before lām where no sakt → idghām fires.
    out = emb.text_to_embedding(2, 2)
    words = H.embedding_words(out, layout, emb)
    huda = next(w for w in words if "هد" in w["chars"])
    assert any("idghaam_no_ghunnah" in s["flags"] for s in huda["seg"]), huda


def _words_for(riwayah, sura, hafs_ayah):
    H.require_full_compiled_data()
    emb, local, eff = H.ensure_local_embedding(riwayah, sura, hafs_ayah)
    layout = H.require_layout_v3()
    return emb, local, eff, H.embedding_words(emb, layout, emb)


def _fold_match(chars, needle):
    # H.fold_ar strips Mn marks (including dagger alif U+0670), so map a
    # dagger alif to plain alif before folding: Warsh هٰرون must match هارون.
    c = H.fold_ar(str(chars).replace("\u0670", "ا")).replace("ء", "")
    n = H.fold_ar(str(needle).replace("\u0670", "ا")).replace("ء", "")
    if n in c:
        return True
    c2 = c.lstrip("وفبلك")
    return n in c2


def _assert_word_flag(riwayah, sura, hafs_ayah, word_pred, flag, *, present=True):
    emb, local, eff, words = _words_for(riwayah, sura, hafs_ayah)
    matches = [w for w in words if word_pred(w)]
    assert matches, (riwayah, sura, hafs_ayah, [w["chars"] for w in words])
    hit = any(flag in w["flags"] for w in matches)
    assert hit is present, (riwayah, sura, hafs_ayah, [w["chars"] for w in matches], matches)


def test_true_positive_lexical_controls_ibn_dhakwan_imala():
    H.require_v3_embedder("ibn_dhakwan")
    for sura, ayah_no in ((10, 13), (10, 47), (3, 184), (4, 62), (39, 71), (19, 43)):
        _assert_word_flag(
            "ibn_dhakwan",
            sura,
            ayah_no,
            lambda w: _fold_match(w["chars"], "جا"),
            "imala",
            present=True,
        )


def test_true_positive_lexical_controls_warsh_and_ran():
    H.require_v3_embedder("warsh")
    for sura, ayah_no, sub in ((2, 2, "هد"), (11, 41, "مجر"), (17, 72, "عم")):
        _assert_word_flag(
            "warsh", sura, ayah_no, lambda w, s=sub: s in w["chars"], "taqlil", present=True
        )
    _assert_word_flag(
        "warsh", 9, 109, lambda w: _fold_match(w["chars"], "هار"), "taqlil", present=True
    )
    # 83:14 ران imala profiles
    for rid in (
        "shubah",
        "khalaf_an_hamza",
        "khallad",
        "abu_al_harith",
        "duri_kisai",
        "ishaq",
        "idris",
    ):
        H.require_v3_embedder(rid)
        _assert_word_flag(rid, 83, 14, lambda w: "ران" in w["chars"], "imala", present=True)
    # Hafs does not imala ران
    _assert_word_flag("hafs", 83, 14, lambda w: "ران" in w["chars"], "imala", present=False)


def test_true_positive_lexical_controls_qaf_ishmam_and_khalaf_taraani():
    for rid in ("abu_al_harith", "duri_kisai"):
        H.require_v3_embedder(rid)
        for sura, ayah_no in ((11, 77), (29, 33), (39, 69), (89, 23)):
            emb, local, eff, words = _words_for(rid, sura, ayah_no)
            assert any("ishmam" in f for w in words for f in w["flags"]), (
                rid, sura, ayah_no, [(w["chars"], w["flags"]) for w in words]
            )
    for rid in ("khalaf_an_hamza", "khallad"):
        H.require_v3_embedder(rid)
        _assert_word_flag(
            rid,
            7,
            143,
            lambda w: "تر" in w["chars"] and ("ن" in w["chars"] or "ى" in w["chars"]),
            "imala",
            present=True,
        )


def test_lexical_false_positive_class_emits_no_imala_taqlil():
    # هارون must not match the Warsh/Ibn Dhakwan هار rule.
    H.require_v3_embedder("warsh")
    _assert_word_flag("warsh", 20, 90, lambda w: _fold_match(w["chars"], "هارون"), "taqlil", present=False)
    _assert_word_flag("warsh", 20, 90, lambda w: _fold_match(w["chars"], "هارون"), "imala", present=False)
    # سواء must not match سوى.
    _assert_word_flag("warsh", 2, 6, lambda w: _fold_match(w["chars"], "سواء"), "taqlil", present=False)
    _assert_word_flag("warsh", 2, 6, lambda w: _fold_match(w["chars"], "سواء"), "imala", present=False)
    # تراءت (8:48) is deferred in all profiles.
    for rid in ("warsh", "susi", "khalaf_an_hamza", "hafs"):
        H.require_v3_embedder(rid)
        emb, local, eff, words = _words_for(rid, 8, 48)
        cand = [w for w in words if "تراءت" in H.fold_ar(w["chars"])]
        for w in cand:
            assert not ({"imala", "taqlil"} & w["flags"]), (rid, w["chars"], w["flags"])
