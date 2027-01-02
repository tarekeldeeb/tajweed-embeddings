"""Hafs v3 clean-profile acceptance checks (AC-3) + intentional 19-profile fixes.

Contract: docs/architecture.md §5.2 (D-1..D-9), §5.4 (H-01..H-16), §8.2,
§8.3 AC-3/AC-6. These are system-level checks with the contract defaults
(HS-1..HS-7); unit tests own the exhaustive per-item fixture coverage.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

import _helpers as H


pytestmark = H.needs_v3


def _hafs():
    from tajweed_embeddings import TajweedEmbedder

    return TajweedEmbedder("hafs")


def _rows(emb, sura, ayah):
    return H.rows_of(emb, emb.text_to_embedding(sura, ayah))


def _rows_at(emb, rid, sura, ayah):
    e = emb if getattr(emb, "riwayah", rid) == rid else None
    return e, H.rows_of(e, e.text_to_embedding(sura, ayah))


def _metadata_values(result):
    return [m for m in (getattr(result, "rule_metadata", {}) or {}).values() if isinstance(m, dict)]


def _faces_for(emb, result, sura, ayah):
    faces = getattr(result, "optional_faces", None) or {}
    if faces:
        return faces
    method = getattr(emb, "optional_faces", None)
    if callable(method):
        rid = getattr(emb, "riwayah", None)
        for args in ((sura, ayah), (rid, sura, ayah)):
            if args[0] is None:
                continue
            try:
                faces = method(*args) or {}
            except Exception:
                faces = {}
            if faces:
                return faces
    return {}


# ---------------------------------------------------------------------------
# Profile + layout + canonical effective text
# ---------------------------------------------------------------------------


def test_hafs_profile_supported_rules_and_layout():
    from tajweed_embeddings import get_riwayah_info

    info = get_riwayah_info("hafs")
    supported = set(info["supported_rules"])
    assert len(supported) == 23
    assert "sakt" in supported
    legacy23 = set(H.VECTOR_RULE_NAMES) - set(
        (
            "madd_badal", "silat_mim_jam", "naql", "hamza_ibdal", "idghaam_kabeer",
            "taqlil", "lam_taghliz", "sakt", "ha_kinaya_sukun", "idkhal",
            "ha_kinaya_damma",
        )
    )
    # D-24: lam→rā idghām unified under idghaam_no_ghunnah (Hafs emits it
    # there), so idghaam_mutaqaribayn is not a Hafs-supported family in v3.
    assert supported == (legacy23 - {"idghaam_mutaqaribayn"}) | {"sakt"}
    disabled = set(H.VECTOR_RULE_NAMES) - supported
    assert disabled == {
        "madd_badal", "silat_mim_jam", "naql", "hamza_ibdal", "idghaam_kabeer",
        "taqlil", "lam_taghliz", "ha_kinaya_sukun", "idkhal", "ha_kinaya_damma",
        "idghaam_mutaqaribayn",
    }
    emb = _hafs()
    assert emb.layout_version == "riwayat-v3-97"
    assert emb.embedding_dim == 97 and emb.n_rules == 34


def test_hafs_get_text_canonical_effective_corpus():
    emb = _hafs()
    # Tatweel + inline rule markers are stripped; آ normalized to ا+ٓ.
    # ۟ (silent circle) is a real mark and ۜ may remain as a word-final pause glyph.
    forbidden = set("ـۭ۪ۣۢۧۨ۫۬آ")
    # ۟ must be kept; all inline markers + tatweel must be stripped, آ normalized.
    pause_glyphs = set()
    total_texts = 0
    for sura in range(1, 115):
        entry = emb.quran[str(sura)]
        for ayah, text in entry.items():
            total_texts += 1
            bad = forbidden & set(str(text))
            assert not bad, (sura, ayah, bad)
            pause_glyphs |= set(str(text)) & set("ۖۗۚۛۘۜۙ")
    assert total_texts == 6236
    assert pause_glyphs, "pause glyphs must be retained in canonical effective text"
    # Tatweel-split fixtures are single words now.
    assert len(emb.text_to_embedding(2, 62).words) == 24
    assert len(emb.text_to_embedding(2, 86).words) == 13
    assert len(emb.text_to_embedding(10, 51).words) == 11
    assert "ٰ" in emb.get_text(1, 1) and "ٱ" in emb.get_text(1, 1)


# ---------------------------------------------------------------------------
# H-01 .. H-16
# ---------------------------------------------------------------------------


def test_h01_tatweel_words_merged():
    emb = _hafs()
    for key, expected in (("2_62", 24), ("2_86", 13), ("10_51", 11)):
        s, a = (int(x) for x in key.split("_"))
        res = emb.text_to_embedding(s, a)
        assert len(res.words) == expected, (key, len(res.words))
        # No word-boundary pause code 1 introduced by tatweel splitting.
        for row in H.rows_of(emb, res):
            if row["letter"] == "ـ":
                pytest.fail(f"tatweel leaked into 2:{a}")


def test_h02_sila_madd_flags():
    emb = _hafs()
    # Sughra: 2:37 إِنَّهُۥ + 25:69 فِيهِۦ
    for s, a in ((2, 37), (25, 69)):
        res = emb.text_to_embedding(s, a)
        rows = H.rows_of(emb, res)
        silah = [r for r in rows if r["letter"] in ("ۥ", "ۦ")]
        assert silah, (s, a, "no sila glyph token")
        assert any("madd_2" in r["flags"] for r in silah), (s, a, silah)
    # Kubra: 2:80 عَهْدَهُۥٓ and 10:51 بِهِۦٓ before hamza qatʿ -> madd_munfasil
    for s, a in ((2, 80), (10, 51)):
        res = emb.text_to_embedding(s, a)
        rows = H.rows_of(emb, res)
        silah = [r for r in rows if r["letter"] in ("ۥ", "ۦ")]
        assert any("madd_munfasil" in r["flags"] for r in silah), (s, a, silah)
    # Metadata ha_kinaya_kind == "silah" recorded.
    meta_vals = _metadata_values(emb.text_to_embedding(2, 37))
    assert any(v.get("ha_kinaya_kind") == "silah" for v in meta_vals), meta_vals


def test_h03_ayah_initial_hamzat_wasl():
    emb = _hafs()
    for s, a in ((1, 2), (1, 6), (2, 3)):
        rows = _rows(emb, s, a)
        initial = rows[0]
        assert initial["letter"] == "ٱ", (s, a, initial)
        assert "hamzat_wasl" in initial["flags"], (s, a, initial)
    # 1:6 has three ٱ tokens (ٱهدنا, ٱلصراط, ٱلمستقيم), all flagged.
    rows16 = _rows(emb, 1, 6)
    wasl_tokens = [r for r in rows16 if r["letter"] == "ٱ"]
    assert len(wasl_tokens) == 3 and all("hamzat_wasl" in r["flags"] for r in wasl_tokens)


def _start_variant_ra_sifat(emb, sura, ayah):
    res = emb.text_to_embedding(sura, ayah)
    # Find a word beginning with hamzat-wasl + rāʾ; use its start-variant
    # geometry: variant tokens that changed are in start_variants, unchanged
    # tokens (e.g. heavy 38:42 رْكُض) fall back to the primary vector.
    for first, last in res.words:
        if last < first + 1:
            continue
        l0 = H.letter_for(emb, np.asarray(res[first], dtype=float))
        l1 = H.letter_for(emb, np.asarray(res[first + 1], dtype=float))
        if l0 == "ٱ" and l1 == "ر":
            ri = first + 1
            vec = res.start_variants.get(ri, res[ri])
            return H.sifat_for(emb, np.asarray(vec, dtype=float))
    return None


def test_h04_start_variant_ra_sifat():
    emb = _hafs()
    light_ayat = ((11, 41), (11, 42), (24, 28), (12, 81), (77, 48), (89, 28))
    checked = 0
    for s, a in light_ayat:
        sifat = _start_variant_ra_sifat(emb, s, a)
        if sifat is None:
            continue
        checked += 1
        assert "isti'la" not in sifat and "istiʿlāʾ" not in sifat, (s, a, sifat)
    assert checked >= 4, f"expected start-rāʾ variants in kasra-start words, checked={checked}"
    heavy = _start_variant_ra_sifat(emb, 38, 42)
    assert heavy is not None and ("isti'la" in heavy or "istiʿlāʾ" in heavy), (38, 42, heavy)


def test_h05_silent_circle_waw_has_no_madd():
    emb = _hafs()
    for s, a in ((2, 5), (2, 86)):
        rows = _rows(emb, s, a)
        circle_waws = [
            r for r in rows
            if r["letter"] == "و" and "silent" in r["flags"] and r["haraka"] == "sukun"
        ]
        assert circle_waws, (s, a)
        for r in circle_waws:
            assert "madd_2" not in r["flags"], (s, a, r)


def test_h06_h12_imala_carrier_and_single_carrier():
    emb = _hafs()
    res = emb.text_to_embedding(11, 41)
    rows = H.rows_of(emb, res)
    imala_rows = [r for r in rows if "imala" in r["flags"]]
    assert imala_rows, "11:41 must carry Hafs imāla"
    # D-8: carrier is ٰ (dagger alif); flag is not on rāʾ.
    assert any(r["letter"] == "ٰ" for r in imala_rows), imala_rows
    assert all(r["letter"] != "ر" for r in imala_rows)
    # H-12: ى seat does not carry madd_2 when ٰ is present.
    for i, r in enumerate(rows[:-1]):
        if r["letter"] == "ى" and rows[i + 1]["letter"] == "ٰ":
            assert "madd_2" not in r["flags"], (11, 41, r)
    # D-8: rāʾ in the imāla word has fatha + heavy istiʿlāʾ.
    imala_word = imala_rows[0]["word"]
    r_rows = [r for r in rows if r["letter"] == "ر" and r["word"] == imala_word]
    assert r_rows, f"rāʾ token missing in imāla word (word={imala_word})"
    r_row = r_rows[0]
    assert r_row["haraka"] == "fatha", r_row
    assert "isti'la" in r_row["sifat"] or "istiʿlāʾ" in r_row["sifat"], r_row
    meta_vals = _metadata_values(res)
    assert any(
        (v.get("imala_kind") == "kubra") or ("carrier" in v) for v in meta_vals
    ), meta_vals
    assert any(v.get("r_imala") is True for v in meta_vals), meta_vals
    # Single carrier on 2:5 عَلَىٰ: ى seat not madd_2 while ٰ is.
    rows25 = _rows(emb, 2, 5)
    dagger = [r for r in rows25 if r["letter"] == "ٰ"]
    assert dagger and any("madd_2" in r["flags"] for r in dagger)
    for r in rows25:
        if r["letter"] == "ى":
            # The seat of a ىٰ pair must not carry madd_2.
            nxt = rows25[r["idx"] + 1] if r["idx"] + 1 < len(rows25) else None
            if nxt is not None and nxt["letter"] == "ٰ":
                assert "madd_2" not in r["flags"], (2, 5, r)


def test_h09_h14_h16_small_seen():
    emb = _hafs()
    expected_default = {(2, 245): "sin", (7, 69): "sin", (52, 37): "sad"}
    for (s, a), default_name in expected_default.items():
        res = emb.text_to_embedding(s, a)
        rows = H.rows_of(emb, res)
        seen = [r for r in rows if "optional_seen" in r["flags"]]
        assert seen, (s, a, "optional_seen missing")
        assert any(r["letter"] == "ص" for r in seen), seen
        for r in seen:
            assert "silent" not in r["flags"], (s, a, r)
            assert r["pause"] != 6, (s, a, r)
        meta_vals = _metadata_values(res)
        assert any(v.get("small_seen") is True for v in meta_vals), (s, a, meta_vals)
        faces = _faces_for(emb, res, s, a)
        face_rules = []
        for entries in faces.values():
            for ent in entries or []:
                face_rules.append(ent)
        assert face_rules, (s, a, "optional small-seen face missing")
        names = {
            str(f.get("name", "")).lower()
            for ent in face_rules
            for f in (ent.get("faces") or [])
        }
        assert any("sin" in n for n in names) and any("sad" in n for n in names), (s, a, names)
        assert any(
            default_name in str(ent.get("default_face", "")).lower()
            for ent in face_rules
        ), (s, a, face_rules)


def test_h10_h15_sakt_model():
    emb = _hafs()
    for s, a in ((18, 1), (36, 52), (75, 27), (83, 14)):
        res = emb.text_to_embedding(s, a)
        rows = H.rows_of(emb, res)
        sakt_rows = [r for r in rows if "sakt" in r["flags"]]
        assert sakt_rows, (s, a, "sakt flag missing")
        assert all(r["pause"] == 6 for r in sakt_rows), (s, a, sakt_rows)
        meta_vals = _metadata_values(res)
        assert any(v.get("sakt_kind") == "four_hafs" for v in meta_vals), (s, a, meta_vals)
    # 83:14 sakt blocks idghām across the break.
    rows83 = _rows(emb, 83, 14)
    sakt83 = [r for r in rows83 if "sakt" in r["flags"]][0]
    assert sakt83["letter"] == "ل"
    assert not any(f.startswith("idghaam") for f in sakt83["flags"]), sakt83
    # 69:28 hāʾ al-sakt: pause 6 + ha_sakt metadata, no sakt bit.
    res69 = emb.text_to_embedding(69, 28)
    rows69 = H.rows_of(emb, res69)
    assert any(r["pause"] == 6 for r in rows69), rows69
    assert any(v.get("ha_sakt") is True for v in _metadata_values(res69)), _metadata_values(res69)
    assert all("sakt" not in r["flags"] for r in rows69)
    # Intra-word pause 6 never occurs (small-seen pause stripped).
    for s, a in ((2, 245), (7, 69)):
        assert all(r["pause"] != 6 for r in _rows(emb, s, a))


def test_h11_ghunnah_tafkheem_definitions():
    emb = _hafs()
    # Hafs heavy-ikhfāʾ (classical) preserved at 2:4.
    rows4 = _rows(emb, 2, 4)
    heavy_ikhfa = [r for r in rows4 if {"ikhfa", "ghunnah_tafkheem"} <= r["flags"]]
    assert heavy_ikhfa, rows4
    assert all(r["letter"] == "ن" for r in heavy_ikhfa), heavy_ikhfa
    # Hafs disables shadda-heavy (D-2); 2:25 م shadda before ط must not be flagged.
    rows25 = _rows(emb, 2, 25)
    assert not any(
        "ghunnah_tafkheem" in r["flags"] and r["letter"] == "م" for r in rows25
    ), [r for r in rows25 if "ghunnah_tafkheem" in r["flags"]]
    # 19 non-Hafs: heavy_ikhfa present (E-02) on mapped Hafs 2:4, and shadda-heavy on 2:25.
    from tajweed_embeddings import TajweedEmbedder

    for rid in H.EXTENDED_RIWAYAT:
        e = TajweedEmbedder(rid)
        locs4 = e.riwayah_ayahs_for_hafs(2, 4) or [4]
        rows = H.rows_of(e, e.text_to_embedding(2, locs4[0]))
        assert any(
            {"ikhfa", "ghunnah_tafkheem"} <= r["flags"] for r in rows
        ), f"{rid}: heavy_ikhfa (E-02) missing at mapped 2:4"
        locs25 = e.riwayah_ayahs_for_hafs(2, 25) or [25]
        rows25b = H.rows_of(e, e.text_to_embedding(2, locs25[0]))
        assert any(
            "ghunnah_tafkheem" in r["flags"] and r["letter"] == "م" for r in rows25b
        ), f"{rid}: shadda-heavy ghunnah_tafkheem missing at mapped 2:25"


def test_d1_flag_scope_source_only():
    emb = _hafs()
    rows = _rows(emb, 2, 2)
    idgham_rows = [r for r in rows if "idghaam_no_ghunnah" in r["flags"]]
    assert idgham_rows, "2:2 idghaam_no_ghunnah missing"
    # Source scope: only the source consonant (dāl / tanwin seat) is flagged;
    # target lām gets add_shadda instead of a flag.
    target_lams = [
        r for r in rows
        if r["letter"] == "ل" and "idghaam_no_ghunnah" in r["flags"]
    ]
    assert not target_lams, f"target lām still flagged (D-1 source scope violation): {target_lams}"
    assert any("shadda" in str(r["haraka"]) for r in rows if r["letter"] == "ل"), (
        "target consonant should receive shadda haraka override"
    )


def test_d3_allah_madd_all_20():
    from tajweed_embeddings import TajweedEmbedder

    checked = 0
    for rid in H.CANONICAL_RIWAYAT:
        e = TajweedEmbedder(rid)
        rows = H.rows_of(e, e.text_to_embedding(1, 1))
        if not any(r["letter"] == "ل" and "madd_2" in r["flags"] for r in rows):
            pytest.fail(f"{rid}: Allāh lam madd_2 missing on 1:1 (E-01)")
        checked += 1
    assert checked == 20


def test_d5_muqattaat_canonical_lengths():
    from tajweed_embeddings import TajweedEmbedder

    checked_2_1 = 0
    checked_19_1 = 0
    for rid in H.CANONICAL_RIWAYAT:
        e = TajweedEmbedder(rid)
        # 2:1 canonical muqattaat: alif none, lām/mīm madd_6 (when text is الم)
        rows = H.rows_of(e, e.text_to_embedding(2, 1))
        tail = [(r["letter"], r["flags"]) for r in rows[-3:]]
        if [x[0] for x in tail] == ["ا", "ل", "م"]:
            checked_2_1 += 1
            assert "madd_6" not in tail[0][1] and "madd_2" not in tail[0][1], (rid, tail)
            assert "madd_6" in tail[1][1] and "madd_6" in tail[2][1], (rid, tail)
        # 19:1 كهيعص: ك/ع/ص madd_6; ه/ي madd_2
        rows = H.rows_of(e, e.text_to_embedding(19, 1))
        letters = [r["letter"] for r in rows]
        idx = None
        for i in range(len(letters) - 4):
            if letters[i : i + 5] == ["ك", "ه", "ي", "ع", "ص"]:
                idx = i
                break
        if idx is not None:
            checked_19_1 += 1
            seg = rows[idx : idx + 5]
            by = {r["letter"]: r["flags"] for r in seg}
            assert "madd_6" in by["ك"] and "madd_6" in by["ع"] and "madd_6" in by["ص"], (rid, seg)
            assert "madd_2" in by["ه"] and "madd_2" in by["ي"], (rid, seg)
    assert checked_2_1 >= 8 and checked_19_1 >= 8, (checked_2_1, checked_19_1)


def test_d6_farq_madd6_all_profiles():
    from tajweed_embeddings import TajweedEmbedder

    checked = 0
    for rid in H.CANONICAL_RIWAYAT:
        e = TajweedEmbedder(rid)
        locs = e.riwayah_ayahs_for_hafs(10, 51) or [51]
        rows = H.rows_of(e, e.text_to_embedding(10, locs[0]))
        m6 = [r for r in rows if "madd_6" in r["flags"]]
        if not m6:
            pytest.fail(f"{rid}: farq madd_6 missing at mapped 10:51 (rows={len(rows)})")
        if rid == "warsh":
            assert all("madd_badal" not in r["flags"] for r in m6), m6
        checked += 1
    assert checked == 20


def test_h13_silent_long_vowel_before_wasl():
    emb = _hafs()
    rows = _rows(emb, 2, 11)
    carriers = [r for r in rows if r["letter"] in ("ى", "ي", "ا", "ٰ") and "silent" in r["flags"]]
    assert carriers, "2:11 silent long-vowel before ٱ missing"
    # 79:16 final ى before next ayah/stop: silent behaviour retained.
    rows79 = _rows(emb, 79, 16)
    assert rows79[-1]["letter"] in ("ى", "ٰ", "ا"), rows79[-1]
    assert "silent" in rows79[-1]["flags"], rows79[-1]
