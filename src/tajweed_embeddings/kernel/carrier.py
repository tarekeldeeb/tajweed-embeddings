"""Single-carrier model (architecture §4.2 / H-12).

``classify_carriers(stream, policy)`` marks each token with a carrier role:

* ``primary``      — the token is the long-vowel madd carrier;
* ``seat``         — a ``ى/ي`` seat immediately before a dagger alif ``ٰ``
                     (not a carrier, carries no madd/imala flag);
* ``silah_glyph``  — the small silah glyphs ``ۥ/ۦ`` after hāʾ (or mīm);
* ``None``         — consonant / diphthong / tanwīn seat / non-madd letter.

The role is assigned at parse time and read by the ``is_madd_carrier`` /
``carrier_role`` / ``is_silent_seat`` predicates.  ``policy`` is an optional
carrier-table mapping (``{"madd_letters": [...], ...}``) but the v3 single
carrier model has no per-riwayah branches.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Mapping, Optional, Set

MADD_LETTERS: Set[str] = set("اويىٰۥۦ")
SILAH_GLYPHS: Set[str] = set("ۥۦ")
TANWIN_SEAT_LETTERS: Set[str] = set("اى")
SHORT_VOWELS = ("fatha", "kasra", "damma", "fathatan", "kasratan", "dammatan")
HAMZA_QAT = set("ءأإؤئٔ")


def _is_carrier_role(tok, prev, policy: Optional[Mapping[str, Any]]) -> Optional[str]:
    letter = tok.letter
    base = tok.base_haraka
    if letter in SILAH_GLYPHS:
        if tok.shadda or base in ("fatha", "kasra", "damma"):
            return None
        return "silah_glyph"
    if letter == "ٰ":
        if tok.is_tanwin_seat:
            return None
        return "primary"
    if letter in ("ى", "ي"):
        # Seat directly before a dagger alif is not a carrier (H-12).
        if tok.carrier_role == "seat":
            return "seat"
        if tok.shadda:
            return None
        if tok.is_tanwin_seat:
            return None
        if base in ("sukun", "sukun_zero"):
            # Word-final yāʾ after fatḥa written as long-ā carrier (Warsh/Susi
            # وتري / والي forms) — base sukun is tolerated only there.
            if (
                letter == "ي"
                and tok.pos_in_word == tok.word_len - 1
                and prev is not None
                and prev.word_idx == tok.word_idx
                and (prev.base_haraka in ("fatha", "fathatan") or prev.haraka == "fatha_shadda")
            ):
                return "primary"
            return None
        if base in SHORT_VOWELS:
            return None
        if base == "madd":
            return "primary"
        if letter == "ى":
            return "primary"
        # Bare yāʾ: long ī only after kasra (or the word-final long-ā yāʾ case).
        if prev is not None and prev.word_idx == tok.word_idx and prev.base_haraka == "kasra":
            return "primary"
        if (
            tok.pos_in_word == tok.word_len - 1
            and prev is not None
            and prev.word_idx == tok.word_idx
            and prev.base_haraka in ("fatha", "fathatan")
        ):
            return "primary"
        return None
    if letter in ("ا", "ى"):
        if tok.is_tanwin_seat:
            return None
        if tok.shadda:
            return None
        if base in SHORT_VOWELS:
            return None
        if base in ("sukun", "sukun_zero") and letter == "ى":
            return None
        if base in ("sukun", "sukun_zero") and letter == "ا":
            return None
        return "primary"
    if letter == "و":
        if tok.shadda or tok.is_tanwin_seat:
            return None
        if base in SHORT_VOWELS:
            return None
        if base in ("sukun", "sukun_zero"):
            return None
        if base == "madd":
            return "primary"
        if prev is not None and prev.word_idx == tok.word_idx and prev.base_haraka == "damma":
            return "primary"
        return None
    return None


def classify_carriers(stream, policy: Optional[Mapping[str, Any]] = None) -> None:
    """Assign ``carrier_role``/``is_silent_seat`` marks on a TokenStream in place."""
    tokens = list(getattr(stream, "tokens", []))
    n = len(tokens)
    # First pass: mark ``ى/ي`` seats that immediately precede a dagger alif.
    roles = [None] * n
    for i, tok in enumerate(tokens):
        if tok.letter in ("ى", "ي") and i + 1 < n:
            nxt = tokens[i + 1]
            if nxt.letter == "ٰ" and nxt.word_idx == tok.word_idx:
                roles[i] = "seat"
    # Second pass: evaluate the remaining letters with the single-carrier model.
    for i, tok in enumerate(tokens):
        if roles[i] == "seat":
            continue
        prev = tokens[i - 1] if i > 0 else None
        if prev is not None and prev.word_idx != tok.word_idx:
            prev = None
        tmp = type(tok)(
            idx=tok.idx, letter=tok.letter, haraka=tok.haraka,
            base_haraka=tok.base_haraka, shadda=tok.shadda, tanwin=tok.tanwin,
            sakin=tok.sakin, word_idx=tok.word_idx, pos_in_word=tok.pos_in_word,
            word_len=tok.word_len, raw=tok.raw, pause_category=tok.pause_category,
            is_tanwin_seat=tok.is_tanwin_seat, is_silent_seat=tok.is_silent_seat,
            is_silent_circle=tok.is_silent_circle,
            is_hamzat_wasl=tok.is_hamzat_wasl, is_hamza_qat=tok.is_hamza_qat,
            carrier_role=roles[i], pause_explicit=tok.pause_explicit,
        )
        roles[i] = _is_carrier_role(tmp, prev, policy)
    if hasattr(stream, "tokens"):
        new_tokens = []
        for i, tok in enumerate(tokens):
            role = roles[i]
            new_tokens.append(
                type(tok)(
                    idx=tok.idx,
                    letter=tok.letter,
                    haraka=tok.haraka,
                    base_haraka=tok.base_haraka,
                    shadda=tok.shadda,
                    tanwin=tok.tanwin,
                    sakin=tok.sakin,
                    word_idx=tok.word_idx,
                    pos_in_word=tok.pos_in_word,
                    word_len=tok.word_len,
                    raw=tok.raw,
                    pause_category=tok.pause_category,
                    is_tanwin_seat=tok.is_tanwin_seat,
                    is_silent_seat=(role == "seat"),
                    is_silent_circle=tok.is_silent_circle,
                    is_hamzat_wasl=tok.is_hamzat_wasl,
                    is_hamza_qat=tok.is_hamza_qat,
                    carrier_role=role,
                    pause_explicit=tok.pause_explicit,
                )
            )
        stream.tokens = new_tokens


def is_madd_carrier(tok) -> bool:
    return getattr(tok, "carrier_role", None) in ("primary", "silah_glyph")


def is_madd_letter(tok_or_letter) -> bool:
    letter = getattr(tok_or_letter, "letter", tok_or_letter)
    return letter in MADD_LETTERS


__all__ = [
    "MADD_LETTERS",
    "SILAH_GLYPHS",
    "SHORT_VOWELS",
    "HAMZA_QAT",
    "classify_carriers",
    "is_madd_carrier",
    "is_madd_letter",
]
