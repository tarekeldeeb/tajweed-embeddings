# v3 port of legacy `test/test_tajweed_embedder_ignored.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""Tests for symbols that should be ignored or skipped in embeddings."""
import helpers as H


def test_ignored_symbols_do_not_create_embeddings(emb):
    """Spaces, tatweel, and sajda symbols should be skipped."""
    txt = "ب ـ \u06e9 ت"  # includes space, tatweel, sajda between letters
    out = H.embed_custom(emb, txt)
    # Only the two letters should produce embeddings
    assert len(out) == 2
    letters = [emb.index_to_letter[i] for i in (out[0][:emb.n_letters].argmax(), out[1][:emb.n_letters].argmax())]
    assert letters == ["ب", "ت"]


def test_all_ignored_text_returns_zero_vector(emb):
    """v3 (§4.3): text with no tokens yields an empty embedding (no synthetic
    fallback vector) and never raises."""
    txt = "   ـــ \u06e9"
    out = H.embed_custom(emb, txt)
    assert isinstance(out, list)
    assert len(out) == 0
