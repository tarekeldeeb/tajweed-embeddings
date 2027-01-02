"""Stop/start secondary mechanics and ṣifāt tests (architecture §4.4, §8.1)."""
from __future__ import annotations

import pytest

import helpers as H


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------
def test_secondary_and_sifat_modules_surface():
    sec = H.require_module("tajweed_embeddings.kernel.secondary")
    for name in ("SecondaryEngine", "SecondaryVariants"):
        assert hasattr(sec, name), f"kernel.secondary.{name} missing"
    sif = H.require_module("tajweed_embeddings.kernel.sifat")
    assert hasattr(sif, "ProfileSifatEngine"), "kernel.sifat.ProfileSifatEngine missing"
    # retired riwayat modules must not be imported by kernel/DSL at runtime
    import ast

    offenders = []
    for p in (H.SRC_DIR / "tajweed_embeddings" / "kernel").glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("tajweed_embeddings.riwayat") or alias.name == "riwayat":
                        offenders.append((p.name, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("riwayat") or (node.level and mod.split(".")[0] in ("riwayat",)):
                    offenders.append((p.name, mod))
    assert not offenders, f"kernel imports retired riwayat modules: {offenders}"


# ---------------------------------------------------------------------------
# Stop mechanics (base 9 steps) on Hafs v3
# ---------------------------------------------------------------------------
def _hafs(sura, ayah, subtext=None):
    H.require_full_compiled_data()
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    out = emb.text_to_embedding(sura, ayah, subtext) if subtext is not None else emb.text_to_embedding(sura, ayah)
    return emb, layout, out


def _word_containing(out, layout, emb, pred):
    for wi, w in enumerate(H.embedding_words(out, layout, emb)):
        if pred(w):
            return wi, w
    return None, None


def test_stop_on_tanwin_seat_madd_aliwad_and_cross_clear():
    emb, layout, out = _hafs(2, 2)
    wi, w = _word_containing(out, layout, emb, lambda w: "هد" in w["chars"])
    assert wi is not None
    # primary: tanwīn on د, seat ى silent (and idghām across word boundary)
    d = next(s for s in w["seg"] if s["letter"] == "د")
    seat = w["seg"][-1]
    assert d["haraka"] == "fathatan", d
    assert "silent" in seat["flags"], seat
    stop = H.realized_word(out, wi, "stop", layout, emb)
    d_s = next(s for s in stop if s["letter"] == "د")
    seat_s = stop[-1]
    assert d_s["haraka"] == "fatha", d_s
    assert "silent" not in seat_s["flags"], seat_s
    assert "madd_2" in seat_s["flags"], seat_s
    assert "idghaam_no_ghunnah" not in d_s["flags"], d_s


def test_stop_madd_246_only_in_stop_variants():
    emb, layout, out = _hafs(2, 2)
    # Primary vectors never carry madd_246
    for vec in out:
        assert "madd_246" not in H.flags_of(vec, layout), "madd_246 must be stop-only"
    # stopping on the last word yields madd_246 on the madd carrier before
    # the stopped final consonant (المتقين: ي before ن)
    last_wi = len(out.words) - 1
    stop = H.realized_word(out, last_wi, "stop", layout, emb)
    assert any("madd_246" in s["flags"] for s in stop), stop
    assert stop[-1]["haraka"] == "sukun", stop[-1]
    # stopping on فيه: carrier ي takes madd_246, hāʾ sukun
    wi, w = _word_containing(out, layout, emb, lambda w: "فيه" in w["chars"])
    stop_f = H.realized_word(out, wi, "stop", layout, emb)
    assert any("madd_246" in s["flags"] and s["letter"] in ("ي", "ى") for s in stop_f), stop_f
    ha = next(s for s in stop_f if s["letter"] == "ه")
    assert ha["haraka"] == "sukun", ha


def test_stop_unsilences_long_vowel_before_wasl_and_qalqalah_kubra():
    emb, layout, out = _hafs(2, 11)
    wi, w = _word_containing(
        out, layout, emb, lambda w: w["chars"] in ("في", "فى") or (
            len(w["chars"]) == 2 and w["chars"][0] == "ف" and w["chars"][-1] in ("ي", "ى")
        )
    )
    assert wi is not None
    stop = H.realized_word(out, wi, "stop", layout, emb)
    assert "silent" not in stop[-1]["flags"], stop[-1]
    assert "madd_2" in stop[-1]["flags"], stop[-1]
    # qalqalah kubra: stop on a final qalqalah letter adds qalqalah if absent
    emb2, layout2, out2 = _hafs(2, 2)
    wi2, w2 = _word_containing(out2, layout2, emb2, lambda w: "ريب" in w["chars"])
    assert wi2 is not None
    stop2 = H.realized_word(out2, wi2, "stop", layout2, emb2)
    b = next(s for s in stop2 if s["letter"] == "ب")
    assert b["haraka"] == "sukun" and "qalqalah" in b["flags"], b
    # 1:1 الرَّحِيمِ stop: mīm sukun + preceding ي madd_246
    _e, lay, o = _hafs(1, 1)
    last = H.realized_word(o, len(o.words) - 1, "stop", lay)
    assert last[-1]["letter"] == "م" and last[-1]["haraka"] == "sukun", last[-1]


def test_stop_silah_glyph_and_silat_mim_stop():
    # Bazzi 2:6 عليهم: stopping clears silat_mim_jam + madd flags
    emb = H.require_v3_embedder("bazzi")
    layout = H.require_layout_v3()
    local = H.local_ayahs_for_hafs("bazzi", 2, 6)[0]
    out = emb.text_to_embedding(2, local)
    words = H.embedding_words(out, layout, emb)
    w = next(x for x in words if "عليهم" in x["chars"])
    primary_mims = [s for s in w["seg"] if s["letter"] == "م"]
    last_mim = primary_mims[-1]
    assert "silat_mim_jam" in last_mim["flags"], last_mim
    stop = H.realized_word(out, w["wi"], "stop", layout, emb)
    mim_stop = [s for s in stop if s["letter"] == "م"][-1]
    assert "silat_mim_jam" not in mim_stop["flags"], mim_stop
    assert not ({"madd_2", "madd_munfasil"} & mim_stop["flags"]), mim_stop


# ---------------------------------------------------------------------------
# Start mechanics (2 steps)
# ---------------------------------------------------------------------------
def test_start_hamzat_wasl_vocalization_and_flag_clear():
    emb, layout, out = _hafs(1, 2)
    # word 0 ٱلْحَمْدُ: fatha on hamzat waṣl
    first = H.realized_word(out, 0, "start", layout, emb)[0]
    assert first["letter"] == "أ" and first["haraka"] == "fatha", first
    assert "hamzat_wasl" not in first["flags"], first
    # 1:6 ٱهْدِنَا: kasra start
    _e, lay, o6 = _hafs(1, 6)
    first6 = H.realized_word(o6, 0, "start", lay)[0]
    assert first6["letter"] == "أ" and first6["haraka"] == "kasra", first6
    assert "hamzat_wasl" not in first6["flags"], first6
    # 1:6 word 1 ٱلصِّرَٰطَ: definite-article lām → fatha
    w1 = H.realized_word(o6, 1, "start", lay)[0]
    assert w1["letter"] == "أ" and w1["haraka"] == "fatha", w1


def test_start_susi_idgham_kabeer_drops_shadda_and_restores():
    emb = H.require_v3_embedder("susi")
    layout = H.require_layout_v3()
    local = H.local_ayahs_for_hafs("susi", 2, 77)[0]
    out = emb.text_to_embedding(2, local)
    words = H.embedding_words(out, layout, emb)
    ya = next((w for w in words if "يعلم" in w["chars"] and "ون" not in w["chars"]), None)
    assert ya is not None, [w["chars"] for w in words]
    nxt = words[ya["wi"] + 1]
    # primary: source last letter has idghaam_kabeer and no vowel
    src = ya["seg"][-1]
    assert "idghaam_kabeer" in src["flags"], src
    stop_src = H.realized_word(out, ya["wi"], "stop", layout, emb)[-1]
    assert "idghaam_kabeer" not in stop_src["flags"], stop_src
    assert stop_src["haraka"] == "damma", stop_src
    start_tgt = H.realized_word(out, nxt["wi"], "start", layout, emb)[0]
    assert not (start_tgt["haraka"] or "").endswith("_shadda"), start_tgt


# ---------------------------------------------------------------------------
# Ṣifāt base mechanics
# ---------------------------------------------------------------------------
def _sifat(emb, sura, ayah, subtext, *, stop_last=True):
    layout = H.require_layout_v3()
    out = emb.text_to_embedding(sura, ayah, subtext)
    if stop_last:
        vec = out.stop_variants.get(len(out) - 1, out[len(out) - 1])
    else:
        vec = out[len(out) - 1]
    return out, layout, vec


def test_sifat_raa_cases_at_stop_and_primary():
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    stop_cases = [
        (2, 173, "غَفُورٌ", 1, "3:16-like heavy stop"),
        (2, 20, "قَدِيرٌ", 0, "2:20 light stop"),
        (12, 21, "مِّصْرَ", 1, "12:21 مصر heavy stop"),
        (34, 12, "ٱلْقِطْرِ", 0, "34:12 القطر light stop"),
        (89, 4, "يَسْرِ", 0, "89:4 يسر light stop"),
        (2, 2, "خَيْرٌ", 0, "2:2 خير light stop"),
    ]
    for sura, ayah, sub, expect, label in stop_cases:
        out, lay, vec = _sifat(emb, sura, ayah, sub, stop_last=True)
        # find rāʾ vector among realized stop vectors
        stop_vecs = [out.stop_variants.get(i, out[i]) for i in range(len(out))]
        r_idx = None
        for i, v in enumerate(stop_vecs):
            if H.letter_of(v, lay, emb) == "ر":
                r_idx = i
                break
        assert r_idx is not None, (label, sub)
        got = H.isti_of(stop_vecs[r_idx], lay)
        assert got == expect, (label, got, expect)
    # 3:16 النار stop: r heavy
    out316 = emb.text_to_embedding(3, 16)
    w_words = H.embedding_words(out316, layout, emb)
    nar = next(w for w in w_words if "النار" in w["chars"] or w["chars"].endswith("نار"))
    stop_vecs = [out316.stop_variants.get(i, out316[i]) for i in range(nar["range"][0], nar["range"][1] + 1)]
    r_pos = [i for i, v in enumerate(stop_vecs) if H.letter_of(v, layout, emb) == "ر"]
    assert r_pos, nar
    assert H.isti_of(stop_vecs[r_pos[-1]], layout) == 1
    # primary r after elided hamzat-waṣl: 2:40/77:48/24:28 heavy
    for sura, ayah, marker in ((2, 40, "ذ"), (77, 48, "ك"), (24, 28, "ج")):
        local_out = emb.text_to_embedding(sura, ayah)
        words = H.embedding_words(local_out, layout, emb)
        w = next(
            (
                x
                for x in words
                if any(ch == "ر" for ch in x["chars"])
                and marker in x["chars"]
                and x["chars"].startswith(("ٱر", "ار", "أر")) or (
                    any(ch == "ر" for ch in x["chars"]) and marker in x["chars"] and sura == 2
                )
            ),
            None,
        )
        r_seg = next((s for s in w["seg"] if s["letter"] == "ر"), None)
        assert r_seg is not None and r_seg["isti"] == 1, (sura, ayah, w)


def test_sifat_warsh_ra_tarqiq_and_lam_taghliz():
    emb = H.require_v3_embedder("warsh")
    layout = H.require_layout_v3()
    # 4:35 خبير: rāʾ light
    local = H.local_ayahs_for_hafs("warsh", 4, 35)[0]
    out = emb.text_to_embedding(4, local)
    words = H.embedding_words(out, layout, emb)
    w = next(x for x in words if "خبير" in x["chars"])
    r = [s for s in w["seg"] if s["letter"] == "ر"][-1]
    assert r["isti"] == 0, r
    # exception إبراهيم: rāʾ stays heavy in Warsh
    local = H.local_ayahs_for_hafs("warsh", 2, 124)[0]
    out = emb.text_to_embedding(2, local)
    words = H.embedding_words(out, layout, emb)
    w = next(x for x in words if "بر" in x["chars"] and "م" in x["chars"])
    rs = [s for s in w["seg"] if s["letter"] == "ر"]
    assert rs and rs[0]["isti"] == 1, w
    # lām taghlīẓ: 2:3 صلو (active), 2:125 مصل (active), 108:2 فصل (inactive)
    for sura, ayah, sub, active in ((2, 3, "صلو", True), (2, 125, "مصل", True), (108, 2, "فصل", False)):
        local = H.local_ayahs_for_hafs("warsh", sura, ayah)[0]
        out = emb.text_to_embedding(sura, local)
        words = H.embedding_words(out, layout, emb)
        w = next((x for x in words if sub in x["chars"]), None)
        assert w is not None, (sura, ayah, sub, [x["chars"] for x in words])
        lams = [s for s in w["seg"] if s["letter"] == "ل"]
        flagged = any("lam_taghliz" in s["flags"] for s in lams)
        assert flagged is active, (sura, ayah, sub, lams)
        if active:
            assert any(s["isti"] == 1 for s in lams), lams
    # non-Warsh profiles must not emit lam_taghliz
    h = H.require_v3_embedder("hafs")
    local = H.local_ayahs_for_hafs("hafs", 2, 3)[0]
    out_h = h.text_to_embedding(2, local)
    for vec in out_h:
        assert "lam_taghliz" not in H.flags_of(vec, layout)


def test_only_istila_sifat_bit_is_mutable():
    emb = H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    from tajweed_embeddings.embedder.sifat_embedder import SifatEmbedder

    sifat = H.load_json(H.DATA_DIR / "sifat.json")
    enc = SifatEmbedder()
    intrinsic = {
        ch: enc.encode(entry.get("sifat", {}))
        for ch, entry in sifat.items()
        if isinstance(entry, dict)
    }
    out = emb.text_to_embedding(2, 2)
    for vec in out:
        letter = H.letter_of(vec, layout, emb)
        if letter not in intrinsic:
            continue
        got = H.sifat_bits_of(vec, layout)
        base = [int(round(float(x))) for x in intrinsic[letter]]
        for bit in (0, 1, 2, 4, 5):
            assert got[bit] == base[bit], (letter, bit, got, base)
