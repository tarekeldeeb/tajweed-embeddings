"""v3 canonical tokenizer (architecture §4.2).

Ports the legacy ``riwayat.engine.parse_canonical`` tokenization with the v3
fixes: tatweel never splits a word, inline markers are stripped defensively,
intra-word pause glyphs are ignored, pause glyphs merge by precedence, and the
single-carrier model + tanwīn-seat marks are applied at parse time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .carrier import classify_carriers
from .keys import lex_key, loose_key
from .types import Token, Word

SHADDA_CHAR = "ّ"
ALT_SUKUN_CHAR = "۠"

DEFAULT_HARAKA_BASE_MAP: Dict[str, str] = {
    "َ": "fatha",
    "ِ": "kasra",
    "ُ": "damma",
    "ْ": "sukun",
    ALT_SUKUN_CHAR: "sukun_zero",
    "۟": "sukun",  # rounded zero mark treated as plain sukun (+ silent_circle mark)
    "ً": "fathatan",
    "ٍ": "kasratan",
    "ٌ": "dammatan",
    "ٓ": "madd",
    "ﹰ": "fathatan",
    "ﹱ": "fathatan",
    "ﹲ": "dammatan",
    "ﹴ": "kasratan",
}
DEFAULT_DIACRITIC_CHARS: Set[str] = set(DEFAULT_HARAKA_BASE_MAP.keys()) | {SHADDA_CHAR}
DEFAULT_PAUSE_CHARS: Set[str] = set("ۖۗۘۚۛۜۙ")
DEFAULT_MARKER_CHARS: Set[str] = set("ۭ۪ۣۢ۬۫")
DEFAULT_ALIASES: Dict[str, str] = {"ۨ": "ن", "ۧ": "ۦ"}

DEFAULT_PAUSE_PRECEDENCE: Tuple[str, ...] = ("ۜ", "ۗ", "ۖ", "ۚ", "ۛ", "ۘ", "ۙ")
DEFAULT_PAUSE_CATEGORIES: Dict[str, int] = {
    "ۖ": 2,  # seli (continue preferred)
    "ۗ": 5,  # qeli (stop preferred)
    "ۚ": 3,  # jaiz (optional)
    "ۛ": 4,  # taanoq (paired dots)
    "ۘ": 7,  # lazem (mandatory)
    "ۜ": 6,  # sakta (brief mandatory pause)
    "ۙ": 0,  # mamnoo (do not stop)
}
PAUSE_DEFAULTS = {"intra": 0, "word_boundary": 1, "ayah_end": 5}

TATWEEL = "ـ"
HAMZA_QAT = set("ءأإؤئٔ")
HAMZAT_WASL = "ٱ"
TANWIN_BASES = ("fathatan", "kasratan", "dammatan")
SHORT_VOWELS = ("fatha", "kasra", "damma")
TANWIN_SEAT_LETTERS = ("ا", "ى")


def _normalize_text(text: str) -> str:
    try:
        from ..util.normalization import normalize_superscript_alef
    except Exception:  # pragma: no cover - defensive
        return text or ""
    return normalize_superscript_alef(text or "")


@lru_cache(maxsize=1)
def default_letters() -> Tuple[str, ...]:
    """Canonical 41-entry letter alphabet derived from packaged sifat.json."""
    sifat_path = Path(__file__).resolve().parents[1] / "data" / "sifat.json"
    try:
        with sifat_path.open("r", encoding="utf-8") as fh:
            sifat = json.load(fh)
    except Exception:  # pragma: no cover - fallback static alphabet
        base = "ءأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىئٰٱۥۦ"
        return tuple(sorted(base))
    exclude = DEFAULT_DIACRITIC_CHARS | DEFAULT_MARKER_CHARS | DEFAULT_PAUSE_CHARS
    return tuple(sorted(k for k in sifat if k not in exclude))


@dataclass
class TokenStream:
    tokens: List[Token] = field(default_factory=list)
    words: List[List[int]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    word_texts: List[str] = field(default_factory=list)

    @property
    def letters(self) -> List[str]:
        return [t.letter for t in self.tokens]

    @property
    def pause_categories(self) -> Tuple[int, ...]:
        return tuple(t.pause_category for t in self.tokens)

    def word_objects(self) -> List[Word]:
        out: List[Word] = []
        for wi, idxs in enumerate(self.words):
            text = self.word_texts[wi] if wi < len(self.word_texts) else ""
            out.append(
                Word(
                    idx=wi,
                    first=idxs[0] if idxs else -1,
                    last=idxs[-1] if idxs else -1,
                    text=text,
                    lex_key=lex_key(text),
                    loose_key=loose_key(text),
                )
            )
        return out


def encode_pause_bits(category: int) -> List[float]:
    """Encode a 0..7 pause category into 3 bits (LSB first)."""
    cat = max(0, min(7, int(category)))
    return [float((cat >> 0) & 1), float((cat >> 1) & 1), float((cat >> 2) & 1)]


# Backwards-compatible helper name
pause_bits = encode_pause_bits


def _compose_state(base: Optional[str], shadda: bool) -> Optional[str]:
    if base in SHORT_VOWELS:
        return base + ("_shadda" if shadda else "")
    if base == "sukun":
        return "sukun_shadda" if shadda else "sukun"
    if base in ("sukun_zero", "fathatan", "kasratan", "dammatan", "madd"):
        return base
    return None


class _Rec:
    __slots__ = (
        "letter", "raw", "base", "shadda", "word_idx", "pos_in_word",
        "silent_circle", "last_vowel",
    )

    def __init__(self, letter: str, raw: str, word_idx: int, pos_in_word: int):
        self.letter = letter
        self.raw = raw
        self.base: Optional[str] = None
        self.shadda = False
        self.word_idx = word_idx
        self.pos_in_word = pos_in_word
        self.silent_circle = False
        self.last_vowel: Optional[str] = "madd" if False else None


def parse_canonical(
    text: str,
    letters: Optional[Sequence[str]] = None,
    *,
    aliases: Optional[Mapping[str, str]] = None,
    diacritic_chars: Optional[Set[str]] = None,
    pause_chars: Optional[Set[str]] = None,
    marker_chars: Optional[Set[str]] = None,
    haraka_base_map: Optional[Mapping[str, str]] = None,
    shadda_char: str = SHADDA_CHAR,
    pause_precedence: Optional[Sequence[str]] = None,
    pause_char_categories: Optional[Mapping[str, int]] = None,
    ayah_end_pause: bool = True,
    policy: Optional[Mapping[str, Any]] = None,
    normalize: bool = True,
) -> TokenStream:
    """Tokenize canonical effective text into filtered letter tokens."""
    raw_text = _normalize_text(text) if normalize else (text or "")
    letters_seq = list(default_letters() if letters is None else letters)
    letters_set = set(letters_seq)
    aliases_map = dict(DEFAULT_ALIASES if aliases is None else aliases)
    diac_set = set(DEFAULT_DIACRITIC_CHARS if diacritic_chars is None else diacritic_chars)
    pause_set = set(DEFAULT_PAUSE_CHARS if pause_chars is None else pause_chars)
    marker_set = set(DEFAULT_MARKER_CHARS if marker_chars is None else marker_chars)
    hmap = dict(DEFAULT_HARAKA_BASE_MAP if haraka_base_map is None else haraka_base_map)
    precedence = tuple(DEFAULT_PAUSE_PRECEDENCE if pause_precedence is None else pause_precedence)
    pause_cats = dict(DEFAULT_PAUSE_CATEGORIES if pause_char_categories is None else pause_char_categories)
    prec_rank = {g: i for i, g in enumerate(precedence)}
    diac_set = diac_set | {shadda_char}

    chars = list(raw_text)
    records: List[_Rec] = []
    words_idx: List[List[int]] = []
    word_texts: List[str] = []
    warnings: List[Dict[str, Any]] = []
    pause_info: Dict[int, Tuple[int, str]] = {}

    current_word: List[int] = []
    word_buf: List[str] = []
    cur_rec: Optional[_Rec] = None

    def close_word() -> None:
        nonlocal current_word, word_buf
        if current_word:
            words_idx.append(current_word)
            word_texts.append("".join(word_buf))
            current_word = []
            word_buf = []

    def attach_pause(ch: str) -> None:
        target: Optional[int]
        if cur_rec is not None:
            target = len(records) - 1
        elif records:
            target = len(records) - 1
        else:
            target = None
        if target is None:
            return
        cat = int(pause_cats.get(ch, 0))
        existing = pause_info.get(target)
        if existing is None or prec_rank.get(ch, 99) < prec_rank.get(existing[1], 99):
            pause_info[target] = (cat, ch)

    def looks_intra_word_pause(start: int) -> bool:
        if cur_rec is None:
            return False
        j = start
        while j < len(chars):
            cj = chars[j]
            if cj == TATWEEL or cj in diac_set or cj in marker_set or cj in pause_set:
                j += 1
                continue
            cj2 = aliases_map.get(cj, cj)
            if cj2 == "آ":
                cj2 = "ا"
            return cj2 in letters_set
        return False

    i = 0
    n_chars = len(chars)
    while i < n_chars:
        raw_ch = chars[i]
        # Tatweel never splits a word and never emits a token (H-01).
        if raw_ch == TATWEEL:
            i += 1
            continue
        # Residual inline markers are stripped defensively (build lint prevents).
        if raw_ch in marker_set:
            warnings.append(
                {
                    "kind": "kernel_warning",
                    "message": "residual_marker",
                    "marker": raw_ch,
                    "char_index": i,
                }
            )
            i += 1
            continue
        madd_on_letter = False
        ch = raw_ch
        if ch == "آ":
            ch = "ا"
            madd_on_letter = True
        ch = aliases_map.get(ch, ch)
        if ch in marker_set:
            warnings.append(
                {
                    "kind": "kernel_warning",
                    "message": "residual_marker",
                    "marker": ch,
                    "char_index": i,
                }
            )
            i += 1
            continue

        if ch in letters_set:
            # A letter closes the previous token (but not the word).
            cur_rec = None
            next_ch = chars[i + 1] if i + 1 < n_chars else None
            rec = _Rec(
                letter=ch,
                raw=raw_ch,
                word_idx=len(words_idx),
                pos_in_word=len(current_word),
            )
            if madd_on_letter or (next_ch is not None and hmap.get(next_ch) == "madd"):
                rec.base = "madd"
            records.append(rec)
            current_word.append(len(records) - 1)
            word_buf.append(raw_ch)
            cur_rec = rec
            i += 1
            continue

        if ch in diac_set:
            if cur_rec is not None:
                cur_rec.raw += raw_ch
                if raw_ch in word_buf or True:
                    word_buf.append(raw_ch)
                if ch == shadda_char:
                    cur_rec.shadda = True
                elif hmap.get(ch) == "madd":
                    cur_rec.base = "madd"
                else:
                    base = hmap.get(ch)
                    if base is not None:
                        cur_rec.base = base
                    if ch == "۟":
                        cur_rec.silent_circle = True
            i += 1
            continue

        if ch in pause_set:
            if not looks_intra_word_pause(i + 1):
                attach_pause(ch)
            i += 1
            continue

        # Any other character is a word separator.
        if cur_rec is not None:
            cur_rec = None
        close_word()
        i += 1

    close_word()

    # ------------------------------------------------------------------
    # Post-scan normalisation: word lengths, fathatan seat remap, marks
    # ------------------------------------------------------------------
    word_lens = [0] * len(records)
    for idxs in words_idx:
        for ti in idxs:
            word_lens[ti] = len(idxs)

    # Move fathatan written on a silent seat alif/yāʾ to the preceding consonant.
    for ti in range(1, len(records)):
        t = records[ti]
        if t.letter in TANWIN_SEAT_LETTERS and t.base == "fathatan":
            prev = records[ti - 1]
            if prev.word_idx == t.word_idx and prev.letter not in ("ا", "ى", "ٰ", "ۥ", "ۦ"):
                prev.base = "fathatan"
                t.base = None
                t.silent_circle = t.silent_circle

    is_tanwin_seat = [False] * len(records)
    for ti in range(1, len(records)):
        t = records[ti]
        prev = records[ti - 1]
        if (
            t.letter in TANWIN_SEAT_LETTERS
            and prev.word_idx == t.word_idx
            and prev.base == "fathatan"
        ):
            is_tanwin_seat[ti] = True

    tokens: List[Token] = []
    for ti, rec in enumerate(records):
        base = rec.base
        shadda = bool(rec.shadda)
        state = _compose_state(base, shadda)
        if base == "madd":
            state = "madd"
            base = "madd"
        tanwin = base in TANWIN_BASES
        sakin = base in ("sukun", "sukun_zero") or (base is None and not shadda)
        letter = rec.letter
        tokens.append(
            Token(
                idx=ti,
                letter=letter,
                haraka=state,
                base_haraka=base,
                shadda=shadda,
                tanwin=tanwin,
                sakin=sakin,
                word_idx=rec.word_idx,
                pos_in_word=rec.pos_in_word,
                word_len=word_lens[ti],
                raw=rec.raw,
                pause_category=PAUSE_DEFAULTS["intra"],
                is_tanwin_seat=is_tanwin_seat[ti],
                is_silent_seat=False,
                is_silent_circle=rec.silent_circle,
                is_hamzat_wasl=(letter == HAMZAT_WASL),
                is_hamza_qat=(letter in HAMZA_QAT),
                carrier_role=None,
                pause_explicit=False,
            )
        )

    # Resolve pause categories: explicit glyphs → precedence winner; then
    # word-boundary (1) and ayah-end (5) defaults when nothing explicit.
    final_tokens: List[Token] = []
    last_idx = len(tokens) - 1
    for ti, tok in enumerate(tokens):
        explicit = ti in pause_info
        if explicit:
            cat, _glyph = pause_info[ti]
        else:
            cat = PAUSE_DEFAULTS["intra"]
            if ti == last_idx:
                cat = PAUSE_DEFAULTS["ayah_end"] if ayah_end_pause else (
                    PAUSE_DEFAULTS["word_boundary"]
                    if tok.pos_in_word == tok.word_len - 1
                    else PAUSE_DEFAULTS["intra"]
                )
            elif tok.pos_in_word == tok.word_len - 1:
                cat = PAUSE_DEFAULTS["word_boundary"]
        final_tokens.append(
            Token(
                idx=tok.idx, letter=tok.letter, haraka=tok.haraka,
                base_haraka=tok.base_haraka, shadda=tok.shadda, tanwin=tok.tanwin,
                sakin=tok.sakin, word_idx=tok.word_idx, pos_in_word=tok.pos_in_word,
                word_len=tok.word_len, raw=tok.raw, pause_category=int(cat),
                is_tanwin_seat=tok.is_tanwin_seat, is_silent_seat=tok.is_silent_seat,
                is_silent_circle=tok.is_silent_circle,
                is_hamzat_wasl=tok.is_hamzat_wasl, is_hamza_qat=tok.is_hamza_qat,
                carrier_role=tok.carrier_role, pause_explicit=explicit,
            )
        )

    stream = TokenStream(
        tokens=final_tokens,
        words=words_idx,
        warnings=warnings,
        word_texts=word_texts,
    )
    classify_carriers(stream, policy)
    return stream


def slice_token_stream(stream: TokenStream, start: int, end: int) -> TokenStream:
    """Return a re-indexed slice of a TokenStream (tokens [start, end))."""
    sub_tokens = stream.tokens[start:end]
    if not sub_tokens:
        return TokenStream()
    remap = {old.idx: new for new, old in enumerate(sub_tokens)}
    # Slice words that intersect the range.
    new_words: List[List[int]] = []
    new_texts: List[str] = []
    word_id_remap: Dict[int, int] = {}
    for wi, idxs in enumerate(stream.words):
        kept = [remap[i] for i in idxs if i in remap]
        if not kept:
            continue
        word_id_remap[wi] = len(new_words)
        new_words.append(kept)
        new_texts.append(stream.word_texts[wi] if wi < len(stream.word_texts) else "")
    new_tokens: List[Token] = []
    for new_idx, tok in enumerate(sub_tokens):
        new_wi = word_id_remap[tok.word_idx]
        idxs = new_words[new_wi]
        new_pos = idxs.index(new_idx)
        new_len = len(idxs)
        new_tokens.append(
            Token(
                idx=new_idx, letter=tok.letter, haraka=tok.haraka,
                base_haraka=tok.base_haraka, shadda=tok.shadda, tanwin=tok.tanwin,
                sakin=tok.sakin, word_idx=new_wi, pos_in_word=new_pos,
                word_len=new_len, raw=tok.raw, pause_category=tok.pause_category,
                is_tanwin_seat=tok.is_tanwin_seat, is_silent_seat=tok.is_silent_seat,
                is_silent_circle=tok.is_silent_circle,
                is_hamzat_wasl=tok.is_hamzat_wasl, is_hamza_qat=tok.is_hamza_qat,
                carrier_role=tok.carrier_role, pause_explicit=tok.pause_explicit,
            )
        )
    return TokenStream(
        tokens=new_tokens,
        words=new_words,
        warnings=list(stream.warnings),
        word_texts=new_texts,
    )


__all__ = [
    "TokenStream",
    "parse_canonical",
    "slice_token_stream",
    "encode_pause_bits",
    "pause_bits",
    "default_letters",
    "DEFAULT_HARAKA_BASE_MAP",
    "DEFAULT_DIACRITIC_CHARS",
    "DEFAULT_PAUSE_CHARS",
    "DEFAULT_MARKER_CHARS",
    "DEFAULT_ALIASES",
    "DEFAULT_PAUSE_PRECEDENCE",
    "DEFAULT_PAUSE_CATEGORIES",
    "PAUSE_DEFAULTS",
    "SHADDA_CHAR",
    "ALT_SUKUN_CHAR",
]
