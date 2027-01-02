"""Lexical key helpers: loose key, strict lex_key, stem key, affix matching."""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set, Tuple

# Closed clitic prefix set (و ف ب ل ك) per architecture §3.3.
DEFAULT_PREFIXES: Tuple[str, ...] = ("و", "ف", "ب", "ل", "ك")
# Closed pronominal suffix table (matches legacy _key_matches semantics).
DEFAULT_SUFFIXES: Tuple[str, ...] = (
    "هم", "كم", "هما", "هن", "ها", "ه", "ك", "نا", "ني", "ي", "انا",
)

_MARKS_LOOSE = "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200d"
_MARKS_LEX = "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200dۥۦ"
_WEAK = "اويىٰۥۦأإآٱ"


def loose_key(text: str) -> str:
    """Lexical word-matching key: strips marks and folds orthography.

    Used for muqattaat/basmala/catalog lookup where loose folding is opted in.
    Never used for strict lexical table membership.
    """
    out: List[str] = []
    for ch in text or "":
        if ch in _MARKS_LOOSE:
            continue
        if ch in ("ۥ", "ۦ", "ٔ"):
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch == "ى":
            out.append("ا")
        elif ch == "ئ":
            out.append("ي")
        elif ch == "ؤ":
            out.append("و")
        elif ch == "ء":
            continue
        elif ch == "ة":
            out.append("ه")
        else:
            out.append(ch)
    key = "".join(out)
    while "اا" in key:
        key = key.replace("اا", "ا")
    return key


def lex_key(text: str) -> str:
    """Strict lexical key preserving standalone hamza and tāʾ marbūṭa."""
    cleaned: List[str] = []
    src = text or ""
    i = 0
    while i < len(src):
        if src[i] == "ا" and i + 1 < len(src) and src[i + 1] == "۟":
            i += 2
            continue
        cleaned.append(src[i])
        i += 1
    out: List[str] = []
    last_vowel: Optional[str] = None
    for ch in cleaned:
        if ch in _MARKS_LEX:
            if ch == "َ":
                last_vowel = "fatha"
            elif ch == "ُ":
                last_vowel = "damma"
            elif ch == "ِ":
                last_vowel = "kasra"
            elif ch in ("ْ", "ً", "ٌ", "ٍ"):
                last_vowel = None
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch == "ى":
            out.append("ي" if last_vowel == "kasra" else "ا")
        elif ch == "ؤ":
            out.append("و")
        elif ch in ("ئ", "ٔ"):
            out.append("ي")
        else:
            out.append(ch)
        last_vowel = None
    key = "".join(out)
    while "اا" in key:
        key = key.replace("اا", "ا")
    return key


def stem_key(text: str) -> str:
    """Consonantal skeleton: lex_key with weak/long-vowel letters removed."""
    key = lex_key(text)
    return "".join(ch for ch in key if ch not in _WEAK)


def _as_entries(values: Optional[Iterable[str]]) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    return [str(v) for v in values if v is not None]


def match_affixed(
    text: str,
    words: Sequence[str] | str,
    prefix_table: Optional[Iterable[str]] = None,
    suffix_table: Optional[Iterable[str]] = None,
) -> bool:
    """Strict lex_key match allowing closed prefixes/suffixes only.

    ``words`` are rule words (normalized through ``lex_key`` here too, making
    the helper idempotent).  ``prefix_table``/``suffix_table`` are glyph
    iterables; ``None`` uses the closed default tables.
    """
    wk = lex_key(text)
    rks = [lex_key(w) for w in (([words] if isinstance(words, str) else list(words)))]
    rks = [rk for rk in rks if rk]
    if not wk or not rks:
        return False
    prefixes = list(DEFAULT_PREFIXES if prefix_table is None else prefix_table)
    suffixes = set(DEFAULT_SUFFIXES if suffix_table is None else suffix_table)
    cands: List[str] = [wk]
    for p in prefixes:
        lp = lex_key(p)
        if lp and wk.startswith(lp) and len(wk) > len(lp):
            cands.append(wk[len(lp):])
    for cand in cands:
        for rk in rks:
            if cand == rk:
                return True
            if cand.startswith(rk) and cand[len(rk):] in suffixes:
                return True
    return False


def word_has_prefix(text: str, prefixes: Iterable[str]) -> bool:
    wk = lex_key(text)
    for p in prefixes or ():
        lp = lex_key(p)
        if lp and wk.startswith(lp):
            return True
    return False


def word_has_suffix(text: str, suffixes: Iterable[str]) -> bool:
    wk = lex_key(text)
    for s in suffixes or ():
        ls = lex_key(s)
        if ls and wk.endswith(ls):
            return True
    return False


# Legacy-compatible private aliases (used by occasional callers/tests).
_key = loose_key
_lex_key = lex_key
_stem_key = stem_key
_key_matches = match_affixed


__all__ = [
    "DEFAULT_PREFIXES",
    "DEFAULT_SUFFIXES",
    "loose_key",
    "lex_key",
    "stem_key",
    "match_affixed",
    "word_has_prefix",
    "word_has_suffix",
    "_key",
    "_lex_key",
    "_stem_key",
    "_key_matches",
]
