# v3 port of legacy `test/test_riwayat_invariants.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""I-01..I-15 invariants over representative corpus for all 20 riwayat."""
import unicodedata
import numpy as np
import pytest

import helpers as H

from tajweed_embeddings import TajweedEmbedder, TajweedEmbedding
from tajweed_embeddings.riwayat.registry import available_riwayat

ALL = available_riwayat()
SAMPLE_REFS = [
    (1, 1), (1, 4), (1, 7), (2, 1), (2, 5), (2, 6), (2, 13),
    (2, 125), (18, 1), (36, 1), (36, 52), (75, 27), (83, 14), (114, 1),
]


@pytest.fixture(scope="module")
def embeds():
    H.require_full_compiled_data()
    return {rid: TajweedEmbedder(rid) for rid in ALL}


def _letters_for_embedding(e, text):
    text = e._normalize_text(text).replace("آ", "آ")
    n = 0
    for ch in text:
        c = e.char_aliases.get(ch, ch)
        if c == "آ":
            c = "ا"
        if c in e.letters:
            n += 1
    return n


def _plain_letters(text):
    out = []
    for ch in text:
        if ch in "ۖۗۘۚۛۜۙ ٓ۠۟ـ" or ch in "ًٌٍََُِّْ":
            continue
        if unicodedata.category(ch) == "Mn":
            continue
        out.append(ch)
    return "".join(out)


def test_i01_i06_vector_slices(embeds):
    for rid, e in embeds.items():
        emb = e.text_to_embedding(1, 1)
        for v in emb.vectors:
            assert v.shape == (e.embedding_dim,)
            assert np.isfinite(v).all()
            letter_slice = v[: e.n_letters]
            assert letter_slice.sum() == 1.0 and (letter_slice == 1.0).sum() == 1
            h = v[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
            assert set(np.unique(h)) <= {0.0, 1.0} and h.sum() <= 1.0
            p = v[e.idx_pause_start : e.idx_pause_start + e.n_pause]
            assert set(np.unique(p)) <= {0.0, 1.0} and len(p) == 3
            s = v[e.idx_sifat_start : e.idx_sifat_start + e.n_sifat]
            assert set(np.unique(s)) <= {0.0, 1.0} and len(s) == 6
            r = v[e.idx_rule_start :]
            assert len(r) == e.n_rules and set(np.unique(r)) <= {0.0, 1.0}
        assert len(e.rule_names) == e.n_rules
        assert len(e.rule_to_index) == e.n_rules
        for i, name in enumerate(e.rule_names):
            assert e.rule_to_index[name] == i


def test_i07_vector_count_matches_text(embeds):
    for rid, e in embeds.items():
        for s, a in [(1, 1), (2, 5), (2, 6), (18, 1), (83, 14)]:
            locals_ = e.riwayah_ayahs_for_hafs(s, a)
            if not locals_:
                continue
            la = locals_[0]
            text = e.get_text(s, la)
            emb = e.text_to_embedding(s, la)
            assert len(emb) == _letters_for_embedding(e, text), (rid, s, la)


def test_i08_trigger_invariants(embeds):
    for rid, e in embeds.items():
        for s, a in [(1, 7), (2, 6), (2, 13), (2, 125), (18, 1), (36, 1), (67, 3), (83, 14)]:
            locals_ = e.riwayah_ayahs_for_hafs(s, a)
            if not locals_:
                continue
            emb = e.text_to_embedding(s, locals_[0])
            for idx, v in enumerate(emb.vectors):
                letter = e.index_to_letter[int(np.argmax(v[: e.n_letters]))]
                flags = {e.rule_names[j] for j in range(e.n_rules) if v[e.idx_rule_start + j] > 0}
                if "qalqalah" in flags and rid != "hafs":
                    assert letter in "قطبجد", (rid, letter)
                if "hamzat_wasl" in flags:
                    assert letter == "ٱ", (rid, letter)
                if "lam_shamsiyyah" in flags:
                    assert letter == "ل", (rid, letter)
                if "ghunnah" in flags:
                    assert letter in ("ن", "م"), (rid, letter)
                if "ghunnah_tafkheem" in flags:
                    # v3 D-1 source scope: heavy ikhfāʾ sits on the nūn or on
                    # the tanwīn-bearing consonant (any letter with tanwīn).
                    hs = v[e.idx_haraka_start : e.idx_haraka_start + e.n_harakat]
                    state = (
                        e.index_to_haraka_state[int(np.argmax(hs))]
                        if float(np.max(hs)) > 0
                        else None
                    )
                    assert letter in ("ن", "م") or state in (
                        "fathatan", "kasratan", "dammatan"
                    ), (rid, s, a, letter, state)
                if "silat_mim_jam" in flags:
                    assert letter == "م", (rid, letter)
                if "naql" in flags:
                    assert rid == "warsh", rid
                if "lam_taghliz" in flags:
                    assert rid == "warsh" and letter == "ل", (rid, letter)
                if "ha_kinaya_sukun" in flags or "ha_kinaya_damma" in flags:
                    assert letter == "ه", (rid, letter)
                if "idkhal" in flags:
                    assert letter in ("ء", "أ", "إ", "ؤ", "ئ"), (rid, letter)
                if "ishmam" in flags:
                    assert letter in set("قغجحسصءأإؤئ"), (rid, s, a, letter)
                for madd_flag in ("madd_2", "madd_6", "madd_246", "madd_muttasil", "madd_munfasil", "madd_badal"):
                    if madd_flag in flags:
                        if madd_flag == "madd_246":
                            continue
                        muqattaat_suras = {2, 3, 7, 10, 11, 12, 13, 14, 15, 19, 20, 26, 27, 28, 29, 30, 31, 32, 36, 38, 40, 41, 42, 43, 44, 45, 46, 50, 68}
                        muqattaat_ok = (
                            a == 1
                            and s in muqattaat_suras
                            and letter in set("المصركهيعطسحقن")
                        )
                        # v3: madd_2.allah_lam sits on the second lām of Allāh;
                        # canonical muqattaat letters may carry madd_2/madd_6.
                        allowed = (
                            letter in set("اىٰويۥۦ")
                            or letter == "م"
                            or letter == "ل"
                            or muqattaat_ok
                            or (letter in ("ء", "أ", "إ", "ؤ", "ئ") and "hamza_ibdal" in flags)
                            or (rid == "hafs")
                        )
                        assert allowed, (rid, madd_flag, letter, s, a)
                if "ha_kinaya_damma" in flags:
                    assert rid in ("khalaf_an_hamza", "khallad", "ruways", "rawh")
                if "idghaam_no_ghunnah" in flags and rid != "hafs":
                    # Target metadata must be one of lām/rā or (Khalaf only) wāw/yāʾ.
                    target = emb.rule_metadata.get(idx, {}).get("idgham_target")
                    assert target in ("ل", "ر", "و", "ي"), (rid, s, a, letter, target)
                    if target in ("و", "ي"):
                        assert rid == "khalaf_an_hamza", (rid, s, a, target)
            if rid != "hafs":
                # no ikhfa before khāʾ/ghayn outside Abu Ja'far profiles
                if rid not in ("ibn_wardan", "ibn_jammaz"):
                    for idx, v in enumerate(emb.vectors):
                        flags = {e.rule_names[j] for j in range(e.n_rules) if v[e.idx_rule_start + j] > 0}
                        if "ikhfa" in flags:
                            # target is next pronounced letter; check metadata target
                            target = emb.rule_metadata.get(idx, {}).get("ikhfa_target")
                            assert target not in ("خ", "غ"), (rid, target)


def test_i09_words_realize_extend(embeds):
    for rid, e in embeds.items():
        emb = e.text_to_embedding(2, 1)
        last_end = -1
        for a, b in emb.words:
            assert 0 <= a <= b < len(emb)
            assert a == last_end + 1
            last_end = b
        assert last_end == len(emb) - 1
        for i in range(len(emb)):
            wi = emb.word_index_of(i)
            assert wi is not None and emb.words[wi][0] <= i <= emb.words[wi][1]
        before = len(emb)
        realized = emb.realize(stop_words=[0])
        assert len(realized) == before
        # extend_segment offsets attributes
        a = TajweedEmbedding([np.zeros(e.embedding_dim)], words=[(0, 0)])
        b = TajweedEmbedding([np.zeros(e.embedding_dim)], words=[(0, 0)],
                             optional_faces={0: [{"rule": "x"}]}, rule_metadata={0: {"k": 1}},
                             stop_variants={0: np.ones(e.embedding_dim)})
        a.extend_segment(b)
        assert a.words == [(0, 0), (1, 1)]
        assert 1 in a.optional_faces and 1 in a.rule_metadata and 1 in a.stop_variants


def test_i10_determinism_and_i11_roundtrip(embeds):
    for rid, e in embeds.items():
        locals_ = e.riwayah_ayahs_for_hafs(2, 6)
        la = locals_[0] if locals_ else 6
        emb1 = e.text_to_embedding(2, la)
        emb2 = e.text_to_embedding(2, la)
        # compare letters/haraka/flags deterministically at the mapped ayah
        assert len(emb1) == len(emb2)
        for v1, v2 in zip(emb1.vectors, emb2.vectors):
            assert np.array_equal(v1, v2)
        if rid != "hafs":
            text = e.get_text(2, la)
            reconstructed = e.embedding_to_text(emb1.vectors)
            assert _plain_letters(reconstructed) == _plain_letters(text), (rid, la)


def test_i12_i13_i14_metadata_and_faces(embeds):
    seen = set()
    for rid, e in embeds.items():
        info = e.riwayah_info
        assert info["support_level"] == ("full" if rid in ("hafs", "shubah", "warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi") else "overlay")
        # optional faces valid structure on key ayahs
        for s, a in [(1, 7), (2, 6), (3, 75), (7, 138)]:
            locals_ = e.riwayah_ayahs_for_hafs(s, a)
            local = locals_[0] if locals_ else a
            emb = e.text_to_embedding(s, local)
            faces = e.optional_faces(s, local)
            assert isinstance(faces, dict)
            for idx, entries in faces.items():
                assert 0 <= idx < len(emb)
                target_letter = e.index_to_letter[int(np.argmax(emb.vectors[idx][: e.n_letters]))]
                base_flags = {
                    e.rule_names[j]
                    for j in range(e.n_rules)
                    if emb.vectors[idx][e.idx_rule_start + j] > 0
                }
                for entry in entries:
                    assert set(("rule", "faces", "default_face", "confidence", "source")) <= set(entry)
                    assert entry["faces"]
                    assert entry["default_face"] in {f.get("name") for f in entry["faces"]}
                    assert entry["confidence"] in ("high", "medium", "low")
                    default_face = next(
                        f for f in entry["faces"] if f.get("name") == entry["default_face"]
                    )
                    for face in entry["faces"]:
                        for rk in (face.get("flags") or {}):
                            assert rk in e.rule_to_index, (rid, s, a, rk)
                    for rk, v in (default_face.get("flags") or {}).items():
                        if v and rk in e.rule_to_index:
                            assert rk in base_flags, (rid, s, a, entry["rule"], rk, target_letter)
                    # Rule-specific target letter sanity
                    rule = entry.get("rule")
                    if rule == "small_seen":
                        assert target_letter in ("س", "ص"), (rid, s, a, target_letter)
                    if rule in ("imala", "taqlil"):
                        wi = emb.word_index_of(idx)
                        wa, wb = emb.words[wi]
                        word_chars = "".join(
                            e.index_to_letter[int(np.argmax(emb.vectors[j][: e.n_letters]))]
                            for j in range(wa, wb + 1)
                        )
                        is_muqattaat = len(word_chars) <= 5 and all(
                            ch in "أالمصركهيعطسحقن" for ch in word_chars
                        )
                        final_long_ya = (
                            target_letter == "ي"
                            and word_chars.endswith("ي")
                            and rid in ("warsh", "susi")
                        )
                        assert (
                            target_letter in set("اىٰ")
                            or is_muqattaat
                            or final_long_ya
                        ), (rid, s, a, rule, target_letter, word_chars)
        # mapping helpers identity/validity
        if rid != "hafs":
            for s, a in [(1, 1), (2, 6), (114, 1)]:
                hafs_list = e.riwayah_ayahs_for_hafs(s, a)
                if rid in ("duri_abu_amr", "susi") and (s, a) == (1, 1):
                    assert hafs_list == []
                else:
                    assert hafs_list
                for h in hafs_list:
                    assert a in e.hafs_ayahs_for(s, h)
        seen.add(rid)
    assert len(seen) == 20


def test_i15_no_audio_hafs_legacy_smoke():
    """v3 Hafs smoke: unified layout, populated metadata/faces where applicable."""
    H.require_full_compiled_data()
    e = TajweedEmbedder()
    emb = e.text_to_embedding(1, 1)
    assert emb.riwayah == "hafs"
    assert emb.layout_version == "riwayat-v3-97"
    assert e.embedding_dim == 97 and e.n_rules == 34
    assert isinstance(emb.optional_faces, dict) and isinstance(emb.rule_metadata, dict)
    # v3 populates metadata/faces at their real locators (H-06 / H-09/H-14).
    out1141 = e.text_to_embedding(11, 41)
    assert getattr(out1141, "rule_metadata", {}), "H-06 imala metadata expected"
    assert e.optional_faces(2, 245), "H-14 small-seen faces expected"
