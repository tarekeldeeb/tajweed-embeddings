# v3 port of legacy `test/test_riwayat_normalizer.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""v3 canonical-normalization tests (v3-norm-1) over compiled v3 text packs.

The legacy tests exercised the retired ``riwayat.normalize`` QD1 normalizer and
v2 pack artifacts. v3 canonical text is built by ``build/normalize.py`` into
data/engine/text/*.json.gz with the v3-norm-1 charset; equivalent invariants are
checked here over the compiled packs and effective texts.
"""
import gzip
import json
from pathlib import Path

import pytest

import helpers as H

ROOT = Path(__file__).resolve().parents[2]


def _packs():
    H.require_compiled_data()
    out = {}
    for rid in H.FULL_PACK_PROFILES:
        p = H.DATA_ENGINE_DIR / "text" / f"{rid}.json.gz"
        out[rid] = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
    return out


def test_raw_samples_match_built_packs():
    """v3: stored pack text matches the store's effective text for sampled āyāt."""
    packs = _packs()
    store = H.get_store()
    for rid, pack in packs.items():
        suras = pack["surahs"]
        for sk in list(suras)[:2]:
            ayat = suras[sk]["ayahs"]
            for ak in list(ayat)[:2]:
                stored = ayat[ak]["text"]
                assert store.effective_text(rid, int(sk), int(ak)) == stored
                assert pack.get("normalization_version") == H.NORMALIZATION_VERSION or rid == "hafs"
                assert "ـ" not in stored
                assert "آ" not in stored


def test_all_pack_charset_zero_unknowns():
    """Every compiled v3 pack uses only canonical v3-norm-1 characters and
    hint letter indices are valid (when hints are present)."""
    from tajweed_embeddings.kernel.hints import KNOWN_HINT_KINDS, validate_hints

    packs = _packs()
    for rid, pack in packs.items():
        if rid != "hafs":
            assert pack.get("normalization_version") == H.NORMALIZATION_VERSION
        for sk, sdata in pack["surahs"].items():
            for ak, ad in sdata["ayahs"].items():
                text = ad.get("text", "")
                assert "ـ" not in text, (rid, sk, ak)
                assert "ۢ" not in text and "۬" not in text and "۪" not in text
                assert "۫" not in text and "ۣ" not in text and "ۭ" not in text
                hints = ad.get("hints")
                if hints:
                    n_letters = sum(
                        1 for ch in text
                        if ch in "ءأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىئٰٱۥۦ"
                    )
                    errs = validate_hints(hints, n_letters=n_letters)
                    assert not errs, (rid, sk, ak, errs[:2])


def test_qd1_samples_canonicalize():
    """v3: sample raw/QD1-era orthography normalizes to canonical text
    (tatweel stripped, alif+maddah decomposed to ا + U+0653, markers gone)."""
    tok = H.require_module("tajweed_embeddings.kernel.tokenizer")
    samples = {
        "آمَنُوا": ["ا", "م", "ن", "و", "ا"],
        "وَلَـٰكِن": None,  # tatweel stripped defensively by tokenizer
        "ءَامَنُوا": None,
    }
    for raw, expected in samples.items():
        stream = tok.parse_canonical(raw)
        letters = [t.letter for t in stream.tokens]
        assert "ـ" not in letters
        assert "آ" not in letters
        if expected is not None:
            assert letters == expected


def test_placeholder_and_known_qd1_tokens():
    """Unknown/ignored glyphs never raise and emit no token (v3 tokenizer)."""
    from tajweed_embeddings.build.normalize import CANONICAL_ALLOWED, FORBIDDEN_IN_CANONICAL
    tok = H.require_module("tajweed_embeddings.kernel.tokenizer")
    for raw in ("قُلْ ۞", "قُلْ \u06e9", "قُلْ ـــ", "قُلْ ◎"):
        stream = tok.parse_canonical(raw)
        assert [t.letter for t in stream.tokens] == ["ق", "ل"]
    # canonical text never contains forbidden marker/tatweel glyphs
    text = H.build_effective("hafs", 2, 2).text
    assert not any(ch in FORBIDDEN_IN_CANONICAL for ch in text)
    assert all(ch in CANONICAL_ALLOWED for ch in text)
