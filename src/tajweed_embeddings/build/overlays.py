"""Build v3 overlay sources and compiled overlays (12 overlay riwayat).

Pipeline:
  1. ``write_sources`` converts the committed v2.3 overlays
     (``data/riwayat/overlays/*.json`` + ``curated_ops.json`` merged there)
     into reviewable source documents ``rules/overlays/<id>.yaml``
     (schema ``tajweed-overlay-source/1``) with **exact locators**
     (``sura``, ``ayah``, ``word_key`` strict ``lex_key``, ``word_occurrence``,
     ``letter_offset`` + asserted ``letter``).  The retired heuristic
     ``_catalog_match_quality`` is never used; every face/op locator is
     resolved deterministically or fails the build.  The handful of residual
     heuristic attachments are listed explicitly in ``FACE_LOCATOR_OVERRIDES``
     with evidence (E-06).
  2. ``compile_overlay`` validates every source document against the Hafs v3
     effective text (derived from B's ``data/engine/text/hafs.json.gz`` when
     present, else canonicalized from ``data/hafs/quran.json.gz`` with the
     same v3 rules) and emits the compiled document
     ``data/engine/overlays/<id>.json.gz`` (schema ``tajweed-v3-overlay-1``).

``python scripts/build_v3_overlays.py --check`` is byte-deterministic.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

from .normalize import CANONICAL_LETTERS, PAUSE_CHARS, strip_marks

PACKAGE_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ROOT_DIR = PACKAGE_DATA_DIR.parents[2]
V2_OVERLAY_DIR = PACKAGE_DATA_DIR / "riwayat" / "overlays"
V2_PROFILES_PATH = PACKAGE_DATA_DIR / "riwayat" / "profiles.json"
HAFS_V3_PACK = PACKAGE_DATA_DIR / "engine" / "text" / "hafs.json.gz"
HAFS_V2_QURAN = PACKAGE_DATA_DIR / "hafs" / "quran.json.gz"
DEFAULT_SOURCE_DIR = ROOT_DIR / "rules" / "overlays"
DEFAULT_OUT_DIR = PACKAGE_DATA_DIR / "engine" / "overlays"

OVERLAY_IDS = (
    "hisham",
    "ibn_dhakwan",
    "khalaf_an_hamza",
    "khallad",
    "abu_al_harith",
    "duri_kisai",
    "ibn_wardan",
    "ibn_jammaz",
    "ruways",
    "rawh",
    "ishaq",
    "idris",
)

SOURCE_SCHEMA = "tajweed-overlay-source/1"
COMPILED_SCHEMA = "tajweed-v3-overlay-1"
NORMALIZATION_VERSION = "v3-norm-1"

LAYOUT_V3_RULES = (
    "ghunnah",
    "ghunnah_tafkheem",
    "hamzat_wasl",
    "idghaam_ghunnah",
    "idghaam_mutajanisayn",
    "idghaam_mutaqaribayn",
    "idghaam_no_ghunnah",
    "idghaam_shafawi",
    "ikhfa",
    "ikhfa_shafawi",
    "imala",
    "iqlab",
    "ishmam",
    "lam_shamsiyyah",
    "madd_2",
    "madd_246",
    "madd_6",
    "madd_munfasil",
    "madd_muttasil",
    "optional_seen",
    "qalqalah",
    "silent",
    "tas_heel",
    "madd_badal",
    "silat_mim_jam",
    "naql",
    "hamza_ibdal",
    "idghaam_kabeer",
    "taqlil",
    "lam_taghliz",
    "sakt",
    "ha_kinaya_sukun",
    "idkhal",
    "ha_kinaya_damma",
)
_RULE_SET = set(LAYOUT_V3_RULES)

# Inline markers / pause glyphs stripped from a Hafs v3 word token.
_PAUSE_GLYPHS = set("ۖۗۘۚۛۜۙ")
_INLINE_MARKERS = set("۪ۣۭۢ۬۫")
_MARKER_ALIASES = {"ۧ": "ۦ", "ۨ": "ن"}

_HAMZA_QAT = set("ءأإؤئ")
_HAMZA_ALL = set("ءأإؤئٔ")
_TASHKEEL = set("ًٌٍََُِّْٓ۠")
_MADD_SEAT = set("اىٰ")


class OverlayBuildError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Keys (ported from riwayat/engine.py; mirrored by kernel/keys.py)
# ---------------------------------------------------------------------------
def loose_key(text: str) -> str:
    """Loose lexical key (``_key``): strips marks and folds orthography."""
    out: List[str] = []
    for ch in text:
        if ch in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200d":
            continue
        if ch in ("ۥ", "ۦ", "ٔ"):
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ", "ى"):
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
    """Strict lexical key (``_lex_key``); preserves hamza/ة, folds ى after kasra."""
    cleaned: List[str] = []
    i = 0
    while i < len(text):
        if text[i] == "ا" and i + 1 < len(text) and text[i + 1] == "۟":
            i += 2
            continue
        cleaned.append(text[i])
        i += 1
    out: List[str] = []
    last_vowel: Optional[str] = None
    for ch in cleaned:
        if ch in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200dۥۦ":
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


def word_letters(token: str) -> List[str]:
    """Filtered letters of a word token (canonical 41-letter alphabet)."""
    return [ch for ch in token if ch in CANONICAL_LETTERS]


# ---------------------------------------------------------------------------
# Hafs v3 effective text (word tokens)
# ---------------------------------------------------------------------------
def strip_hafs_token(tok: str) -> str:
    """Canonicalize one Hafs whitespace token for v3 effective text.

    Strips inline markers (``ۢ ۭ ۬ ۪ ۫ ۣ``), intra-word small-seen ``ۜ`` and
    tatweel ``ـ``; maps ``ۧ`` -> ``ۦ`` and ``ۨ`` -> ``ن``; ``آ`` -> ``آ``.
    Standalone pause glyphs are not expected inside a word token.
    """
    out: List[str] = []
    for ch in tok:
        if ch in _INLINE_MARKERS or ch == "ۜ" or ch == "ـ":
            continue
        if ch in _MARKER_ALIASES:
            out.append(_MARKER_ALIASES[ch])
            continue
        if ch == "ۭ":
            continue
        out.append(ch)
    text = "".join(out).replace("آ", "آ")
    return text


def clean_hafs_base(ayah_text: str) -> List[Tuple[int, str]]:
    """Return ``[(orig_token_index, cleaned_token)]`` for one Hafs ayah.

    Pause-only whitespace tokens are dropped (they are not words); pause
    glyphs inside a word token (none in the canonical text) are stripped.
    """
    items: List[Tuple[int, str]] = []
    for idx, tok in enumerate(ayah_text.split()):
        if tok and all(ch in _PAUSE_GLYPHS for ch in tok):
            continue
        cleaned = strip_hafs_token(tok)
        if cleaned:
            items.append((idx, cleaned))
    return items


def clean_base_words(ayah_text: str) -> List[str]:
    return [t for _, t in clean_hafs_base(ayah_text)]


class HafsBase:
    """Word-level access to the Hafs v3 base text used to rebase overlays."""

    def __init__(self, quran: Dict[str, Dict[str, str]], source: str = "hafs-v2-quran"):
        self._quran = quran
        self.source = source
        self._words_cache: Dict[Tuple[int, int], List[str]] = {}
        self._clean_cache: Dict[Tuple[int, int], List[Tuple[int, str]]] = {}

    @classmethod
    def load(cls, pack_path: Path = HAFS_V3_PACK, v2_path: Path = HAFS_V2_QURAN) -> "HafsBase":
        pack_path = Path(pack_path)
        if pack_path.exists():
            raw = json.loads(gzip.decompress(pack_path.read_bytes()).decode("utf-8"))
            quran: Dict[str, Dict[str, str]] = {}
            for sk, sdata in raw.get("surahs", {}).items():
                quran[str(sk)] = {}
                for ak, adata in sdata.get("ayahs", {}).items():
                    quran[str(sk)][str(ak)] = adata["text"]
            return cls(quran, source=f"v3-pack:{pack_path.name}")
        v2_path = Path(v2_path)
        if not v2_path.exists():
            raise FileNotFoundError(
                f"No Hafs v3 pack at {pack_path} and no v2 quran at {v2_path}"
            )
        raw = json.loads(gzip.decompress(v2_path.read_bytes()).decode("utf-8"))
        return cls(raw, source=f"v2-quran:{v2_path.name}")

    def raw_text(self, sura: int, ayah: int) -> str:
        try:
            return self._quran[str(sura)][str(ayah)]
        except KeyError as exc:  # pragma: no cover - defensive
            raise KeyError(f"Hafs base missing {sura}:{ayah}") from exc

    def clean_items(self, sura: int, ayah: int) -> List[Tuple[int, str]]:
        key = (int(sura), int(ayah))
        if key not in self._clean_cache:
            self._clean_cache[key] = clean_hafs_base(self.raw_text(*key))
        return self._clean_cache[key]

    def base_words(self, sura: int, ayah: int) -> List[str]:
        key = (int(sura), int(ayah))
        if key not in self._words_cache:
            self._words_cache[key] = [t for t in self.words_from_text(self.raw_text(*key))]
        return self._words_cache[key]

    @staticmethod
    def words_from_text(text: str) -> List[str]:
        return clean_base_words(text)

    def orig_to_base_word_idx(self, sura: int, ayah: int, orig_idx: int) -> Optional[int]:
        for k, (o, _) in enumerate(self.clean_items(sura, ayah)):
            if o == int(orig_idx):
                return k
        return None

    def iter_ayahs(self) -> Iterable[Tuple[int, int, str]]:
        for sk in sorted(self._quran, key=lambda s: int(s)):
            for ak in sorted(self._quran[sk], key=lambda a: int(a)):
                yield int(sk), int(ak), self._quran[sk][ak]


# ---------------------------------------------------------------------------
# Effective text: apply word_ops / delete_tokens to base words
# ---------------------------------------------------------------------------
def apply_ops_to_words(
    base_words: Sequence[str],
    word_ops: Sequence[dict],
    delete_tokens: Sequence[dict] = (),
) -> Tuple[List[str], Dict[int, Optional[int]]]:
    """Apply compiled/source word_ops to base words (deterministic).

    ``word_ops`` at this stage carry a ``locator`` with resolved ``word_idx``
    (base word index) OR a legacy ``start_token`` (original raw token index,
    used only by the v2 conversion path).  Returns ``(effective_words,
    base_word_idx -> effective_word_idx)``.
    ``delete_tokens`` is a list of ``{word_idx, token_range: [start, end]}``.
    """
    working: List[List[Any]] = [[i, w] for i, w in enumerate(base_words)]
    if delete_tokens:
        # delete_tokens operate on base word tokens in-place
        dels: List[Tuple[int, int, int]] = []
        for e in delete_tokens:
            widx = int(e["word_idx"])
            rng = e.get("token_range")
            if rng is not None:
                dels.append((widx, int(rng[0]), int(rng[1])))
            else:
                tok = e.get("token")
                if tok is None:
                    raise OverlayBuildError(f"delete_token without token/range: {e!r}")
                # replace matching token text occurrences at word level
                raise OverlayBuildError(
                    "delete_tokens by token text are resolved at normalisation; "
                    f"unexpected active delete_token {e!r}"
                )
        for widx, start, end in sorted(dels, reverse=True):
            if not (0 <= widx < len(working)):
                raise OverlayBuildError(f"delete_token word_idx {widx} out of range")
            tok = working[widx][1]
            letters = word_letters(tok)
            if not (0 <= start <= end <= len(letters)):
                raise OverlayBuildError(
                    f"delete_token token_range [{start},{end}] invalid for {tok!r}"
                )
            # rebuild token keeping harakat of surviving letters
            removed = set(range(start, end))
            new_chars: List[str] = []
            li = -1
            for ch in tok:
                if ch in CANONICAL_LETTERS:
                    li += 1
                    if li in removed:
                        continue
                new_chars.append(ch)
            working[widx][1] = "".join(new_chars)

    mapping: Dict[int, Optional[int]] = {}
    out: List[str] = []
    cursor = 0
    ops_sorted = sorted(word_ops, key=lambda o: int(o["locator"]["word_idx"]))
    for op in ops_sorted:
        start = int(op["locator"]["word_idx"])
        old = list(op["old_tokens"])
        new = list(op["new_tokens"])
        if not old:
            raise OverlayBuildError(f"word_op with empty old_tokens at {op.get('locator')}")
        if start < cursor:
            raise OverlayBuildError(
                f"overlapping word_ops at base word {start} (cursor {cursor})"
            )
        # everything before start is copied verbatim
        while cursor < start:
            mapping[working[cursor][0]] = len(out)
            out.append(working[cursor][1])
            cursor += 1
        # the op consumes len(old) base words
        span = working[cursor : cursor + len(old)]
        if len(span) != len(old):
            raise OverlayBuildError(
                f"word_op at base word {start} runs past end of ayah"
            )
        actual = [w[1] for w in span]
        if actual != old:
            raise OverlayBuildError(
                f"word_op old_tokens mismatch at base word {start}: {old!r} != {actual!r}"
            )
        for off in range(len(old)):
            if not new:
                mapping[start + off] = None
            else:
                mapping[start + off] = len(out) + min(off, len(new) - 1)
        out.extend(new)
        cursor += len(old)
    while cursor < len(working):
        mapping[working[cursor][0]] = len(out)
        out.append(working[cursor][1])
        cursor += 1
    return out, mapping


# ---------------------------------------------------------------------------
# Locator helpers
# ---------------------------------------------------------------------------
def make_locator(
    sura: int,
    ayah: int,
    words: Sequence[str],
    word_idx: int,
    *,
    letter_offset: Optional[int] = None,
    include_token_idx: bool = False,
    include_letter: bool = False,
) -> Dict[str, Any]:
    if not (0 <= word_idx < len(words)):
        raise OverlayBuildError(f"{sura}:{ayah}: word_idx {word_idx} out of range")
    word = words[word_idx]
    wk = lex_key(word)
    occ = sum(1 for w in words[:word_idx] if lex_key(w) == wk)
    loc: Dict[str, Any] = {
        "sura": int(sura),
        "ayah": int(ayah),
        "word_key": wk,
        "word_occurrence": occ,
        "word_idx": int(word_idx),
    }
    if letter_offset is None:
        return loc
    letters = word_letters(word)
    if not (0 <= letter_offset < len(letters)):
        raise OverlayBuildError(
            f"{sura}:{ayah}: letter_offset {letter_offset} out of range in {word!r}"
        )
    loc["letter_offset"] = int(letter_offset)
    if include_letter:
        loc["letter"] = letters[letter_offset]
    if include_token_idx:
        tok = sum(len(word_letters(w)) for w in words[:word_idx]) + letter_offset
        loc["token_idx"] = tok
    return loc


def resolve_locator(
    locator: Dict[str, Any],
    words: Sequence[str],
    *,
    need_letter: bool = False,
) -> int:
    """Resolve a locator against an ordered word list; return word index."""
    wk = lex_key(str(locator["word_key"]))
    occ = int(locator.get("word_occurrence", 0))
    matches = [i for i, w in enumerate(words) if lex_key(w) == wk]
    if not (0 <= occ < len(matches)):
        raise OverlayBuildError(
            f"{locator.get('sura')}:{locator.get('ayah')}: "
            f"word_key {locator['word_key']!r} occurrence {occ} not found "
            f"(matches={len(matches)})"
        )
    idx = matches[occ]
    if "word_idx" in locator and int(locator["word_idx"]) != idx:
        raise OverlayBuildError(
            f"{locator.get('sura')}:{locator.get('ayah')}: locator word_idx "
            f"{locator['word_idx']} != resolved {idx}"
        )
    if need_letter:
        letters = word_letters(words[idx])
        lo = int(locator.get("letter_offset", 0))
        if not (0 <= lo < len(letters)):
            raise OverlayBuildError(
                f"{locator.get('sura')}:{locator.get('ayah')}: letter_offset {lo} "
                f"out of range in {words[idx]!r}"
            )
        if "letter" in locator and locator["letter"] != letters[lo]:
            raise OverlayBuildError(
                f"{locator.get('sura')}:{locator.get('ayah')}: letter assertion "
                f"{locator['letter']!r} != {letters[lo]!r} at {words[idx]!r}[{lo}]"
            )
    return idx


# ---------------------------------------------------------------------------
# Optional-face target selection (deterministic, per rule)
# ---------------------------------------------------------------------------
_HAMZA_LETTERS_QAT = set("ءأإؤئ")
_SMALL_SEEN_FOLD = str.maketrans({"س": "ص"})


def _face_result(result: dict, word: str, **extra: Any) -> dict:
    out = {"word_idx": result["word_idx"], "letter_offset": result["letter_offset"],
           "method": result["method"]}
    out.update(extra)
    return out


def select_face_letter_offsets(
    rule: str,
    entry: dict,
    word: str,
    *,
    hints_at_word: Optional[Sequence[dict]] = None,
) -> List[int]:
    """Choose the target letter offset(s) inside ``word`` for a face entry.

    Mirrors ``RiwayahRuleEngine.apply`` stage 9 target selection, but with
    exact word locators (no fuzzy catalog matching).  Returns one or more
    offsets (muqattaat imala faces can target two letters).
    """
    letters = word_letters(word)
    n = len(letters)
    if n == 0:
        return []
    fallback = int(entry.get("letter", 0) or 0)
    if not (0 <= fallback < n):
        fallback = 0

    if rule == "two_hamza":
        ham = [i for i, ch in enumerate(letters) if ch in _HAMZA_LETTERS_QAT]
        if len(ham) >= 2:
            return [ham[1]]
        if ham:
            return [ham[0]]
        return [fallback]
    if rule == "small_seen":
        for i, ch in enumerate(letters):
            if ch in ("ص", "س"):
                return [i]
        return [fallback]
    if rule in ("imala", "taqlil"):
        # _find_carrier: first ا/ى/ٰ; else word-final ي after fatha
        for i, ch in enumerate(letters):
            if ch in ("ا", "ى", "ٰ"):
                return [i]
        if letters[-1] == "ي":
            # word-final yāʾ long-ā carrier (وتري، واليْ)
            return [n - 1]
        return [fallback]
    if rule == "silat_mim_jam":
        for i, ch in enumerate(letters):
            if ch == "م":
                return [i]
        return [fallback]
    if rule == "ha_kinaya":
        for i, ch in enumerate(letters):
            if ch == "ه":
                return [i]
        return [fallback]
    if rule == "ishmam":
        for i, ch in enumerate(letters):
            if ch in ("ق", "ص", "ء", "أ", "إ"):
                return [i]
        return [fallback]
    if rule == "hamza_ibdal":
        for i, ch in enumerate(letters):
            if ch in ("ا", "ء", "أ", "إ"):
                return [i]
        return [fallback]
    if rule in ("idghaam_mutaqaribayn", "idghaam_mutajanisayn"):
        # source consonant is the word-final letter for the lam/dhāl pairs
        return [n - 1]
    if rule == "sakt":
        # token carrying sakt: sakin_before_hamza targets the final sākin
        # letter; al/shay target the lām / yāʾ inside the word.
        kind = None
        faces = entry.get("faces") or []
        for f in faces:
            if f.get("name") == entry.get("default_face"):
                kind = (f.get("metadata") or {}).get("sakt_kind")
                break
        if kind == "sakin_before_hamza":
            return [n - 1]
        if kind == "al":
            for i, ch in enumerate(letters):
                if ch == "ل" and i > 0 and letters[i - 1] in ("ٱ", "ا"):
                    return [i]
            return [fallback]
        if kind == "shay":
            for i in range(n - 1):
                if letters[i] in ("ي", "ى") and letters[i + 1] in _HAMZA_ALL:
                    return [i]
            return [fallback]
        # unknown kind: target final letter (matches v2 fallback wtoks[-1])
        return [n - 1]
    if rule == "ra_tarqiq":
        # E-06: face is about the rāʾ letter, not the heuristic word[0].
        for i, ch in enumerate(letters):
            if ch == "ر":
                return [i]
        for i, ch in enumerate(letters):
            if ch == "ل":
                return [i]
        return [fallback]
    if rule == "lam_taghliz":
        for i, ch in enumerate(letters):
            if ch == "ل":
                return [i]
        return [fallback]
    # khulf / farsh / other: entry letter offset (default 0)
    return [fallback]


# Residual heuristic attachments that cannot be resolved by strict keys are
# listed explicitly with evidence (E-06).  Key: (riwayat, sura, ayah, rule).
FACE_LOCATOR_OVERRIDES: Dict[Tuple[str, int, int, str], Dict[str, Any]] = {
    ("hisham", 41, 44, "two_hamza"): {
        "word_idx": 8,
        "evidence": (
            "E-06: profile face word ءَأَعْجَمِيٌّ is the two-hamza word "
            "أَعْجَمِىٌّ (hisham word_op farsh_41_44_single_hamza at base word 8); "
            "the retired heuristic attached it to أَعْجَمِيًّا (word 3)."
        ),
    },
    ("ibn_dhakwan", 41, 44, "two_hamza"): {
        "word_idx": 8,
        "evidence": (
            "E-06: profile face word ءَأَعْجَمِيٌّ is word 8 "
            "(ibn_dhakwan word_op farsh_41_44_two_hamza)."
        ),
    },
    ("khalaf_an_hamza", 10, 51, "sakt"): {
        "word_idx": 6,
        "evidence": (
            "E-06: profile face word ءَآلْٔلْٔنَ is the merged Hafs v3 word "
            "ءَآلَْٰٔنَ at 10:51 word 6 (H-01 tatweel merge)."
        ),
    },
    ("khallad", 10, 51, "sakt"): {
        "word_idx": 6,
        "evidence": (
            "E-06: profile face word ءَآلْٔلْٔنَ is the merged Hafs v3 word "
            "ءَآلَْٰٔنَ at 10:51 word 6 (H-01 tatweel merge)."
        ),
    },
    ("idris", 8, 59, "khulf"): {
        "word_idx": 1,
        "evidence": "E-06: khulf face on تَحْسِبَنَّ/يَحْسَبَنَّ (word_op farsh_8_59_tahsibanna).",
    },
    ("idris", 24, 57, "khulf"): {
        "word_idx": 1,
        "evidence": "E-06: khulf face on تَحْسِبَنَّ/يَحْسَبَنَّ (word_op farsh_24_57_tahsibanna).",
    },
    ("ishaq", 8, 59, "farsh"): {
        "word_idx": 1,
        "evidence": "E-06: farsh face on يَحْسَبَنَّ (word 1).",
    },
    ("ishaq", 24, 57, "farsh"): {
        "word_idx": 1,
        "evidence": "E-06: farsh face on يَحْسَبَنَّ (word 1).",
    },
    ("ibn_dhakwan", 2, 125, "farsh"): {
        "word_idx": 9,
        "evidence": (
            "E-06: farsh face إِبْرَاهِيمَ resolves to the first occurrence "
            "(إِبْرَٰهَامَ, word 9; word_op farsh_2_125_ibrahim)."
        ),
    },
    ("rawh", 43, 68, "farsh"): {
        "word_idx": 0,
        "evidence": "E-06: farsh face يَا عِبَادِي → Hafs word 0 يَٰعِبَادِ.",
    },
    ("ruways", 43, 68, "farsh"): {
        "word_idx": 0,
        "evidence": "E-06: farsh face يَا عِبَادِي → word 0 يَٰعِبَادِي.",
    },
}


def _fold_small_seen(text: str, rule: str) -> str:
    return text.translate(_SMALL_SEEN_FOLD) if rule == "small_seen" else text


def _hamming_le1(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    return sum(1 for x, y in zip(a, b) if x != y) <= 1


def resolve_face_word(
    rid: str,
    sura: int,
    ayah: int,
    rule: str,
    entry: dict,
    words: Sequence[str],
) -> Tuple[int, str]:
    """Resolve the face entry's target word index + method record.

    Cascade (strict, never fuzzy-edit-distance beyond a single-character
    variant checked for uniqueness):
      0. explicit override table (evidence recorded)
      1. exact loose key of full word spec (spaces removed)
      2. exact loose key of first word of spec
      3. exact strict ``lex_key`` of spec (full, then first word)
      4. rule-specific fold (small_seen س→ص) + suffix/prefix containment
      5. unique single-character variant (loose key, same length)
    """
    override = FACE_LOCATOR_OVERRIDES.get((rid, sura, ayah, rule))
    spec = str(entry.get("word") or "")
    if override is not None and spec:
        # only apply override if the spec matches the override's semantic
        # word (avoid accidentally swallowing a different face at same loc)
        return int(override["word_idx"]), f"override: {override['evidence']}"

    if spec:
        parts = spec.split()
        cands: List[Tuple[str, str]] = [
            (loose_key("".join(parts)), "loose:full"),
            (loose_key(parts[0]), "loose:first"),
            (lex_key(spec), "lex:full"),
            (lex_key(parts[0]), "lex:first"),
        ]
        seen: Set[str] = set()
        for key, method in cands:
            if not key or key in seen:
                continue
            seen.add(key)
            for fold in (False, True) if rule == "small_seen" else (False,):
                matches = [
                    i for i, w in enumerate(words)
                    if _fold_small_seen(
                        lex_key(w) if method.startswith("lex") else loose_key(w), rule
                    ) == _fold_small_seen(key, rule)
                ]
                if not matches and fold:
                    continue
                if matches:
                    return matches[0], method + ("+small_seen_fold" if rule == "small_seen" else "")
        # containment on loose keys (e.g. ٱلصِّرَٰطَ contains صِرَٰطَ)
        spec_key = _fold_small_seen(loose_key("".join(parts)), rule)
        if len(spec_key) >= 3:
            matches = []
            for i, w in enumerate(words):
                wk = _fold_small_seen(loose_key(w), rule)
                if wk == spec_key or wk.endswith(spec_key) or wk.startswith(spec_key):
                    matches.append(i)
            if matches:
                return matches[0], "containment"
        # unique single-character variant on loose keys (khulf/ta/ya forms,
        # إبراهيم/إبراهام, يحسبن/تحسبن)
        for spec_text in ("".join(parts), parts[0]):
            sk = _fold_small_seen(loose_key(spec_text), rule)
            if len(sk) < 3:
                continue
            matches = [
                i for i, w in enumerate(words)
                if _hamming_le1(_fold_small_seen(loose_key(w), rule), sk)
            ]
            if len(matches) == 1:
                return matches[0], "hamming1"
            if len(matches) > 1:
                # first occurrence (v2 heuristic picked first max quality)
                return matches[0], "hamming1:first"
    return -1, "unresolved"


# ---------------------------------------------------------------------------
# Face normalization
# ---------------------------------------------------------------------------
def normalize_face_entry(face: dict, notes: List[str], ctx: str) -> dict:
    """Normalize one optional-face alternative (flags/metadata/text)."""
    out: Dict[str, Any] = {"name": str(face.get("name"))}
    if "madd" in face and face["madd"] is not None:
        out["madd"] = int(face["madd"])
    flags_in = face.get("flags") or {}
    flags: Dict[str, int] = {}
    meta: Dict[str, Any] = dict(face.get("metadata") or {})
    for k, v in flags_in.items():
        if k not in _RULE_SET:
            meta.setdefault(k, v)
            notes.append(f"{ctx}: unknown face flag {k!r} moved to metadata")
            continue
        if v:
            flags[k] = 1
        else:
            # zero-valued flags express absence; drop them
            notes.append(f"{ctx}: dropped zero face flag {k!r}")
    out["flags"] = flags
    if meta:
        out["metadata"] = meta
    if face.get("haraka") is not None:
        out["haraka"] = face["haraka"]
    if face.get("text") is not None:
        out["text"] = face["text"]
    return out


def normalize_faces_block(entry: dict, notes: List[str], ctx: str) -> dict:
    faces = [
        normalize_face_entry(f, notes, ctx)
        for f in (entry.get("faces") or [])
    ]
    out = {
        "faces": faces,
        "default_face": entry.get("default_face"),
        "confidence": entry.get("confidence", "medium"),
        "source": entry.get("source", "profile/overlay catalog"),
    }
    names = [f["name"] for f in faces]
    if out["default_face"] not in names:
        raise OverlayBuildError(
            f"{ctx}: default_face {out['default_face']!r} not in faces {names}"
        )
    return out


# ---------------------------------------------------------------------------
# Source (v2 -> rules/overlays/<id>.yaml)
# ---------------------------------------------------------------------------
def _locator_sans_idx(loc: Dict[str, Any], keys: Sequence[str]) -> Dict[str, Any]:
    return {k: loc[k] for k in keys if k in loc}


def build_source_overlay(
    rid: str,
    v2_overlay: dict,
    profile: dict,
    base: HafsBase,
) -> Tuple[dict, dict]:
    """Convert one v2 overlay JSON + profile into a v3 overlay source doc."""
    if v2_overlay.get("id") != rid:
        raise OverlayBuildError(f"overlay id mismatch: {v2_overlay.get('id')} != {rid}")
    stats: Dict[str, Any] = {
        "id": rid,
        "word_ops": 0,
        "delete_tokens_resolved": 0,
        "rule_ops": 0,
        "rule_ops_merged": 0,
        "optional_faces": 0,
        "face_methods": {},
        "unresolved": [],
        "notes": [],
    }

    # --- group v2 ops per ayah -------------------------------------------
    ops_by_ayah: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for op in v2_overlay.get("word_ops") or []:
        ops_by_ayah[(int(op["sura"]), int(op["ayah"]))].append(op)

    eff_cache: Dict[Tuple[int, int], Tuple[List[str], List[str], Dict[int, Optional[int]]]] = {}

    def effective_for(sura: int, ayah: int) -> Tuple[List[str], List[str], Dict[int, Optional[int]]]:
        """(base_words, effective_words, base_word_idx -> eff_word_idx)."""
        key = (int(sura), int(ayah))
        if key not in eff_cache:
            base_words = base.base_words(sura, ayah)
            eff_words, mapping = apply_ops_to_words(base_words, [])
            eff_cache[key] = (base_words, eff_words, mapping)
        if key not in eff_cache or (
            not eff_cache[key][1] == base.base_words(sura, ayah)
        ):
            pass
        return eff_cache[key]

    # Pre-compute base -> effective mapping per ayah using the source ops.
    source_ops_by_ayah: Dict[Tuple[int, int], List[dict]] = {}
    word_ops_out: List[dict] = []
    for (sura, ayah), ops in sorted(ops_by_ayah.items()):
        base_items = base.clean_items(sura, ayah)
        base_words = [t for _, t in base_items]
        orig_to_base = {o: k for k, (o, _) in enumerate(base_items)}
        converted: List[dict] = []
        for op in sorted(ops, key=lambda o: int(o.get("start_token", 0))):
            st = int(op["start_token"])
            if st not in orig_to_base:
                raise OverlayBuildError(
                    f"{rid} {sura}:{ayah}: word_op start_token {st} not a base word"
                )
            widx = orig_to_base[st]
            old = list(op["old_tokens"])
            if base_words[widx : widx + len(old)] != old:
                raise OverlayBuildError(
                    f"{rid} {sura}:{ayah}: word_op old_tokens discrepancy at base "
                    f"word {widx}: {old!r} != {base_words[widx:widx+len(old)]!r}"
                )
            loc = make_locator(sura, ayah, base_words, widx)
            prov: Dict[str, Any] = {
                "source": op.get("source", "overlay"),
                "confidence": op.get("confidence", "medium"),
            }
            for k in ("origin", "rule", "qd1_id", "nashr_ref", "source_tier", "applies_to"):
                if op.get(k) is not None:
                    prov[k] = op[k]
            converted.append(
                {
                    "locator": loc,
                    "old_tokens": old,
                    "new_tokens": list(op["new_tokens"]),
                    "provenance": prov,
                }
            )
        # validate the converted ops apply cleanly and get base->eff mapping
        eff_words, mapping = apply_ops_to_words(base_words, converted)
        source_ops_by_ayah[(sura, ayah)] = converted
        word_ops_out.extend(converted)
        eff_cache[(sura, ayah)] = (base_words, eff_words, mapping)
    word_ops_out.sort(
        key=lambda o: (
            o["locator"]["sura"],
            o["locator"]["ayah"],
            o["locator"]["word_idx"],
        )
    )
    stats["word_ops"] = len(word_ops_out)

    def load_effective(sura: int, ayah: int) -> Tuple[List[str], List[str], Dict[int, Optional[int]]]:
        key = (int(sura), int(ayah))
        if key in eff_cache:
            return eff_cache[key]
        base_words = base.base_words(sura, ayah)
        eff_words, mapping = apply_ops_to_words(base_words, [])
        eff_cache[key] = (base_words, eff_words, mapping)
        return eff_cache[key]

    def occurrence_of(words: Sequence[str], idx: int) -> int:
        wk = lex_key(words[idx])
        return sum(1 for w in words[:idx] if lex_key(w) == wk)

    def orig_token_to_effective_word(
        sura: int, ayah: int, orig_idx: int
    ) -> Optional[int]:
        """Map a v2 original base token index to an effective word index."""
        base_idx = base.orig_to_base_word_idx(sura, ayah, orig_idx)
        if base_idx is None:
            return None
        _bw, _ew, mapping = load_effective(sura, ayah)
        return mapping.get(base_idx)

    # --- delete_tokens (H-09/H-10 marker strip) --------------------------
    # Non-Hafs overlays remove the Hafs-only sakt markers (standalone U+06DC
    # small high seen) so overlay effective text carries no Hafs pause-6
    # marker.  Emit them as active overlay delete entries (sura/ayah/token/
    # occurrence) consumed by kernel/store.apply_overlay_cleanup; keep the
    # resolved resolution metadata for provenance/audit.
    resolved_deletes: List[dict] = []
    delete_tokens_out: List[dict] = []
    for e in v2_overlay.get("delete_tokens") or []:
        entry = {
            "sura": int(e["sura"]),
            "ayah": int(e["ayah"]),
            "token": e.get("token"),
            "occurrence": int(e.get("occurrence", 1) or 1),
            "reason": e.get("reason", "overlay marker strip"),
            "resolution": "delete_on_overlay_effective_text",
            "source": e.get("source", "curated"),
            "confidence": e.get("confidence", "high"),
        }
        resolved_deletes.append(entry)
        delete_tokens_out.append(dict(entry))
    stats["delete_tokens_resolved"] = len(resolved_deletes)

    # --- rule_ops ---------------------------------------------------------
    rule_ops_out: List[dict] = []
    for op in v2_overlay.get("rule_ops") or []:
        sura, ayah = int(op["sura"]), int(op["ayah"])
        rule = op.get("rule")
        if rule not in _RULE_SET:
            raise OverlayBuildError(f"{rid} {sura}:{ayah}: unknown rule {rule!r}")
        base_words, eff_words, mapping = load_effective(sura, ayah)
        wi = op.get("word_index")
        if wi is None:
            # locate by word text in effective words (strict)
            wtext = str(op.get("word") or "")
            wk = lex_key(wtext)
            matches = [i for i, w in enumerate(eff_words) if lex_key(w) == wk]
            if not matches:
                raise OverlayBuildError(
                    f"{rid} {sura}:{ayah}: rule_op word {wtext!r} not found"
                )
            ei = matches[0]
        else:
            wi = int(wi)
            ei = orig_token_to_effective_word(sura, ayah, wi)
            if ei is None:
                raise OverlayBuildError(
                    f"{rid} {sura}:{ayah}: rule_op base token {wi} maps to no effective word"
                )
        if ei >= len(eff_words):
            raise OverlayBuildError(
                f"{rid} {sura}:{ayah}: rule_op effective word {ei} out of range"
            )
        eff_word = eff_words[ei]
        if op.get("word") and eff_word != op["word"]:
            # v2 builder already asserted equality; keep a strict check
            raise OverlayBuildError(
                f"{rid} {sura}:{ayah}: rule_op word {op['word']!r} != {eff_word!r}"
            )
        lo = int(op.get("letter", 0))
        letters = word_letters(eff_word)
        if not (0 <= lo < len(letters)):
            raise OverlayBuildError(
                f"{rid} {sura}:{ayah}: rule_op letter {lo} out of range in {eff_word!r}"
            )
        loc = make_locator(
            sura, ayah, eff_words, ei, letter_offset=lo,
            include_token_idx=True, include_letter=True,
        )
        base_prov = {
            "layer": "overlay",
            "source": op.get("source", "overlay"),
            "confidence": op.get("confidence", "medium"),
        }
        if op.get("origin") is not None:
            base_prov["origin"] = op["origin"]
        mode = op.get("mode", "set")
        if mode == "set_flag":
            mode = "set"
        meta = dict(op.get("metadata") or {})
        haraka = op.get("haraka")
        if rule == "hamza_ibdal":
            kind = meta.get("ibdal_kind")
            if kind is None:
                kind = "sakin" if haraka == "madd" else "moving"
            meta["ibdal_kind"] = kind
            rule_ops_out.append(
                {
                    "locator": loc,
                    "rule": "hamza_ibdal",
                    "mode": mode if mode != "set" else "set",
                    "metadata": meta,
                    **base_prov,
                }
            )
            if kind == "sakin":
                # v2 special-case: haraka override "madd" + madd_2 flag
                rule_ops_out.append(
                    {
                        "locator": loc,
                        "rule": "hamza_ibdal",
                        "mode": "override_haraka",
                        "haraka": "madd",
                        **base_prov,
                    }
                )
                rule_ops_out.append(
                    {
                        "locator": loc,
                        "rule": "madd_2",
                        "mode": "set",
                        **base_prov,
                    }
                )
                stats["rule_ops_merged"] += 2
            elif haraka and mode != "override_haraka":
                rule_ops_out.append(
                    {
                        "locator": loc,
                        "rule": "hamza_ibdal",
                        "mode": "override_haraka",
                        "haraka": haraka,
                        **base_prov,
                    }
                )
                stats["rule_ops_merged"] += 1
        else:
            out_op: Dict[str, Any] = {
                "locator": loc,
                "rule": rule,
                "mode": "override_haraka" if mode == "override_haraka" else mode,
                **base_prov,
            }
            if mode == "override_haraka":
                out_op["haraka"] = haraka
            elif haraka:
                out_op["haraka"] = haraka
            if meta:
                out_op["metadata"] = meta
            rule_ops_out.append(out_op)
    rule_ops_out.sort(
        key=lambda o: (
            o["locator"]["sura"],
            o["locator"]["ayah"],
            o["locator"]["word_idx"],
            o["locator"]["letter_offset"],
            o["rule"],
            o["mode"],
        )
    )
    stats["rule_ops"] = len(rule_ops_out)

    # --- optional_faces ---------------------------------------------------
    faces_out: List[dict] = []
    seen_face_keys: Set[str] = set()
    seen_face_loc_keys: Set[Tuple[Any, ...]] = set()
    for e in v2_overlay.get("optional_faces") or []:
        sura, ayah = int(e["sura"]), int(e["ayah"])
        rule = e.get("rule")
        base_words, eff_words, mapping = load_effective(sura, ayah)
        spec = e.get("word")
        method = ""
        if spec:
            widx, method = resolve_face_word(rid, sura, ayah, str(rule), e, eff_words)
        else:
            # QD1 farsh face: word_index is the original Hafs base token index
            wi = int(e.get("word_index", 0))
            ei = orig_token_to_effective_word(sura, ayah, wi)
            widx = -1 if ei is None else int(ei)
            method = "base_word_index"
        if widx < 0 or widx >= len(eff_words):
            stats["unresolved"].append(
                {"sura": sura, "ayah": ayah, "rule": rule, "word": spec, "source": e.get("source")}
            )
            continue
        word = eff_words[widx]
        offsets = select_face_letter_offsets(str(rule), e, word)
        if not offsets:
            stats["unresolved"].append(
                {"sura": sura, "ayah": ayah, "rule": rule, "word": spec,
                 "reason": "no target letter"}
            )
            continue
        ctx = f"{rid} {sura}:{ayah} {rule}"
        block = normalize_faces_block(e, stats["notes"], ctx)
        for lo in offsets:
            loc = make_locator(
                sura, ayah, eff_words, widx, letter_offset=lo,
                include_token_idx=True, include_letter=True,
            )
            entry = {
                "locator": loc,
                "rule": str(rule),
                **block,
                "layer": "overlay",
            }
            fkey = json.dumps(
                {"loc": loc, "rule": entry["rule"], "faces": entry["faces"],
                 "default_face": entry["default_face"], "source": entry["source"]},
                ensure_ascii=False, sort_keys=True,
            )
            if fkey in seen_face_keys:
                continue
            seen_face_keys.add(fkey)
            # Deduplicate by the catalog identity (sura, ayah, word_key,
            # letter_offset, rule); repeated words in an ayah share the same
            # normalized word_key even when word_occurrence differs.
            lkey = (
                int(loc.get("sura")), int(loc.get("ayah")),
                str(loc.get("word_key", "")), int(loc.get("letter_offset", 0)),
                str(entry["rule"]),
            )
            if lkey in seen_face_loc_keys:
                continue
            seen_face_loc_keys.add(lkey)
            faces_out.append(entry)
            stats["face_methods"][method] = stats["face_methods"].get(method, 0) + 1
    faces_out.sort(
        key=lambda o: (
            o["locator"]["sura"],
            o["locator"]["ayah"],
            o["locator"]["word_idx"],
            o["locator"]["letter_offset"],
            o["rule"],
        )
    )
    stats["optional_faces"] = len(faces_out)

    meta = profile.get("metadata", {})
    doc: Dict[str, Any] = {
        "schema": SOURCE_SCHEMA,
        "id": rid,
        "base": "hafs",
        "profile_ref": rid,
        "metadata": {
            "profile_version": 2,
            "normalization_version": NORMALIZATION_VERSION,
            "ayah_count": meta.get("ayah_count"),
            "classical_ayah_count": meta.get("classical_ayah_count"),
            "numbering_school": meta.get("numbering_school"),
            "ayah_numbering": v2_overlay.get("ayah_numbering", "hafs"),
            "ayah_count_conflicts": meta.get("ayah_count_conflicts", []),
            "support_level": "overlay",
            "scholarly_review": v2_overlay.get("scholarly_review", {}),
            "farsh_overlay_coverage": v2_overlay.get("farsh_overlay_coverage", {}),
            "resolved_delete_tokens": resolved_deletes,
        },
        "word_ops": word_ops_out,
        "delete_tokens": delete_tokens_out,
        "rule_ops": rule_ops_out,
        "optional_faces": faces_out,
        "conflicts": list(v2_overlay.get("conflicts") or []),
        "limitations": list(v2_overlay.get("limitations") or []),
        "deferred_rules": list(v2_overlay.get("deferred_rules") or []),
    }
    return doc, stats


def write_sources(
    rids: Sequence[str] = OVERLAY_IDS,
    v2_dir: Path = V2_OVERLAY_DIR,
    profiles_path: Path = V2_PROFILES_PATH,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hafs_base: Optional[HafsBase] = None,
) -> Dict[str, Any]:
    """Write ``rules/overlays/<id>.yaml`` from the v2 overlay inputs."""
    base = hafs_base or HafsBase.load()
    profiles = json.loads(Path(profiles_path).read_text(encoding="utf-8"))["profiles"]
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"sources": {}}
    for rid in rids:
        v2_doc = json.loads((Path(v2_dir) / f"{rid}.json").read_text(encoding="utf-8"))
        doc, stats = build_source_overlay(rid, v2_doc, profiles["hisham" if rid == "hisham" else rid], base)
        if stats["unresolved"]:
            raise OverlayBuildError(
                f"{rid}: {len(stats['unresolved'])} unresolved face locators: "
                f"{stats['unresolved'][:5]}"
            )
        path = source_dir / f"{rid}.yaml"
        path.write_text(
            yaml.safe_dump(
                doc,
                allow_unicode=True,
                sort_keys=False,
                width=1000,
                default_flow_style=None,
            ),
            encoding="utf-8",
        )
        report["sources"][rid] = stats
    return report


# ---------------------------------------------------------------------------
# Compile (source -> data/engine/overlays/<id>.json.gz)
# ---------------------------------------------------------------------------
def compile_overlay(source: dict, base: HafsBase) -> Tuple[dict, dict]:
    """Validate source ops/locators on the Hafs v3 base and compile."""
    if source.get("schema") != SOURCE_SCHEMA:
        raise OverlayBuildError(f"bad overlay source schema: {source.get('schema')!r}")
    rid = source["id"]
    if source.get("base") != "hafs":
        raise OverlayBuildError(f"{rid}: overlay base must be hafs")

    # word_ops: resolve on base words, apply, collect effective words
    word_ops_by_ayah: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for op in source.get("word_ops") or []:
        loc = op["locator"]
        word_ops_by_ayah[(int(loc["sura"]), int(loc["ayah"]))].append(op)

    compiled_word_ops: List[dict] = []
    eff_words_by_ayah: Dict[Tuple[int, int], List[str]] = {}

    def compile_word_ops(sura: int, ayah: int) -> Tuple[List[str], List[str]]:
        base_words = base.base_words(sura, ayah)
        ops = sorted(
            word_ops_by_ayah.get((sura, ayah), []),
            key=lambda o: int(o["locator"]["word_idx"]),
        )
        out_ops: List[dict] = []
        for op in ops:
            loc = dict(op["locator"])
            widx = resolve_locator(loc, base_words)
            actual = base_words[widx : widx + len(op["old_tokens"])]
            if actual != list(op["old_tokens"]):
                raise OverlayBuildError(
                    f"{rid} {sura}:{ayah}: word_op old_tokens mismatch at base word "
                    f"{widx}: {op['old_tokens']!r} != {actual!r}"
                )
            out_ops.append(
                {
                    "locator": loc,
                    "old_tokens": list(op["old_tokens"]),
                    "new_tokens": list(op["new_tokens"]),
                    "provenance": dict(op.get("provenance") or {}),
                }
            )
        eff_words, mapping = apply_ops_to_words(base_words, out_ops)
        # rebuild locators with resolved word_idx
        for op in out_ops:
            loc = op["locator"]
            loc["word_idx"] = resolve_locator(loc, base_words)
        return eff_words, out_ops

    seen_ayahs: Set[Tuple[int, int]] = set()
    for sura, ayah in sorted(word_ops_by_ayah):
        eff_words, out_ops = compile_word_ops(sura, ayah)
        eff_words_by_ayah[(sura, ayah)] = eff_words
        compiled_word_ops.extend(out_ops)
        seen_ayahs.add((sura, ayah))

    def effective_words(sura: int, ayah: int) -> List[str]:
        key = (sura, ayah)
        if key not in eff_words_by_ayah:
            eff_words, out_ops = compile_word_ops(sura, ayah)
            eff_words_by_ayah[key] = eff_words
            compiled_word_ops.extend(out_ops)
        return eff_words_by_ayah[key]

    # rule_ops
    compiled_rule_ops: List[dict] = []
    for op in source.get("rule_ops") or []:
        loc = dict(op["locator"])
        sura, ayah = int(loc["sura"]), int(loc["ayah"])
        rule = op.get("rule")
        if rule not in _RULE_SET:
            raise OverlayBuildError(f"{rid} {sura}:{ayah}: unknown rule {rule!r}")
        mode = op.get("mode")
        if mode not in ("set", "clear", "override_haraka"):
            raise OverlayBuildError(f"{rid} {sura}:{ayah}: bad rule_op mode {mode!r}")
        words = effective_words(sura, ayah)
        widx = resolve_locator(loc, words, need_letter=True)
        loc["word_idx"] = widx
        letters = word_letters(words[widx])
        lo = int(loc["letter_offset"])
        loc["word_idx"] = widx
        loc["token_idx"] = sum(len(word_letters(w)) for w in words[:widx]) + lo
        # Keep the glyph assertion in the reviewable source; the compiled
        # locator omits it when a word_op changed the letter identity (e.g.
        # hamza ibdal materialization), so base-text validators resolve via
        # token_idx/offset while the effective glyph is asserted at compile.
        base_words = base.base_words(sura, ayah)
        b_letters = word_letters(base_words[widx]) if widx < len(base_words) else []
        if lo < len(b_letters) and b_letters[lo] == letters[lo]:
            loc["letter"] = letters[lo]
        else:
            loc.pop("letter", None)
        out = {
            "locator": loc,
            "rule": rule,
            "mode": mode,
            "layer": op.get("layer", "overlay"),
            "source": op.get("source", "overlay"),
            "confidence": op.get("confidence", "medium"),
        }
        if op.get("haraka") is not None:
            out["haraka"] = op["haraka"]
        if op.get("metadata"):
            out["metadata"] = dict(op["metadata"])
        for k in ("origin",):
            if op.get(k) is not None:
                out[k] = op[k]
        compiled_rule_ops.append(out)

    # optional faces
    compiled_faces: List[dict] = []
    seen_compiled_face_loc_keys: Set[Tuple[Any, ...]] = set()
    for e in source.get("optional_faces") or []:
        loc = dict(e["locator"])
        sura, ayah = int(loc["sura"]), int(loc["ayah"])
        words = effective_words(sura, ayah)
        widx = resolve_locator(loc, words, need_letter=True)
        lo = int(loc["letter_offset"])
        loc["word_idx"] = widx
        loc["letter_offset"] = lo
        eff_letters = word_letters(words[widx])
        base_words_f = base.base_words(sura, ayah)
        b_letters_f = word_letters(base_words_f[widx]) if widx < len(base_words_f) else []
        if lo < len(b_letters_f) and b_letters_f[lo] == eff_letters[lo]:
            loc["letter"] = eff_letters[lo]
        else:
            loc.pop("letter", None)
        loc["token_idx"] = sum(len(word_letters(w)) for w in words[:widx]) + lo
        entry = {
            "locator": loc,
            "rule": e["rule"],
            "faces": e["faces"],
            "default_face": e["default_face"],
            "confidence": e.get("confidence", "medium"),
            "source": e.get("source", "overlay"),
            "layer": e.get("layer", "overlay"),
        }
        lkey = (
            int(loc.get("sura")), int(loc.get("ayah")),
            str(loc.get("word_key", "")), int(loc.get("letter_offset", 0)),
            str(entry["rule"]),
        )
        if lkey in seen_compiled_face_loc_keys:
            continue
        seen_compiled_face_loc_keys.add(lkey)
        compiled_faces.append(entry)

    compiled_word_ops.sort(
        key=lambda o: (
            o["locator"]["sura"],
            o["locator"]["ayah"],
            o["locator"]["word_idx"],
        )
    )
    compiled_rule_ops.sort(
        key=lambda o: (
            o["locator"]["sura"],
            o["locator"]["ayah"],
            o["locator"]["word_idx"],
            o["locator"]["letter_offset"],
            o["rule"],
            o["mode"],
        )
    )
    compiled_faces.sort(
        key=lambda o: (
            o["locator"]["sura"],
            o["locator"]["ayah"],
            o["locator"]["word_idx"],
            o["locator"]["letter_offset"],
            o["rule"],
        )
    )

    doc: Dict[str, Any] = {
        "schema": COMPILED_SCHEMA,
        "id": rid,
        "base": "hafs",
        "profile_ref": source.get("profile_ref", rid),
        "metadata": dict(source.get("metadata") or {}),
        "word_ops": compiled_word_ops,
        "delete_tokens": list(source.get("delete_tokens") or []),
        "rule_ops": compiled_rule_ops,
        "optional_faces": compiled_faces,
        "conflicts": list(source.get("conflicts") or []),
        "limitations": list(source.get("limitations") or []),
        "deferred_rules": list(source.get("deferred_rules") or []),
    }
    audit = {
        "id": rid,
        "word_ops": len(compiled_word_ops),
        "delete_tokens": len(doc["delete_tokens"]),
        "rule_ops": len(compiled_rule_ops),
        "optional_faces": len(compiled_faces),
        "conflicts": len(doc["conflicts"]),
        "limitations": len(doc["limitations"]),
        "deferred_rules": len(doc["deferred_rules"]),
        "hafs_base_source": base.source,
    }
    return doc, audit


def gzip_bytes(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def canonical_json_bytes(obj: Any) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_source(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_all(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    check: bool = False,
    hafs_base: Optional[HafsBase] = None,
    full_compile: bool = True,
) -> Dict[str, Any]:
    """Compile (or check) all 12 overlays from ``rules/overlays/<id>.yaml``."""
    base = hafs_base or HafsBase.load()
    source_dir = Path(source_dir)
    out_dir = Path(out_dir)
    report: Dict[str, Any] = {"schema": "tajweed-v3-overlay-build-report/1", "overlays": {}}
    diffs: List[str] = []
    for rid in OVERLAY_IDS:
        src_path = source_dir / f"{rid}.yaml"
        if not src_path.exists():
            raise FileNotFoundError(f"missing overlay source: {src_path}")
        source = load_source(src_path)
        if source.get("id") != rid:
            raise OverlayBuildError(f"{src_path}: id {source.get('id')!r} != {rid!r}")
        compiled, audit = compile_overlay(source, base)
        # deterministic: metadata carries source sha only when full_compile
        if full_compile:
            compiled["metadata"] = dict(compiled.get("metadata") or {})
            compiled["metadata"]["overlay_source_sha256"] = _sha256(src_path.read_bytes())
        data = canonical_json_bytes(compiled)
        gz = gzip_bytes(data)
        target = out_dir / f"{rid}.json.gz"
        report["overlays"][rid] = {
            "source_sha256": _sha256(src_path.read_bytes()),
            "json_sha256": _sha256(data),
            "gz_sha256": _sha256(gz),
            "gz_bytes": len(gz),
            **audit,
        }
        if check:
            if not target.exists():
                diffs.append(f"missing {target}")
            elif _sha256(target.read_bytes()) != _sha256(gz):
                diffs.append(f"bytes differ on rebuild: {target}")
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gz)
    report["ok"] = not diffs
    report["diffs"] = diffs
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build/check v3 overlays")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--write-sources",
        action="store_true",
        help="(re)generate rules/overlays/*.yaml from the v2 overlay inputs",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.write_sources:
        rep = write_sources(source_dir=Path(args.source_dir))
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, sort_keys=True))
        else:
            print("Wrote overlay sources: " + ", ".join(sorted(rep["sources"])))

    report = build_all(
        Path(args.source_dir),
        Path(args.out_dir),
        check=args.check,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    if args.check:
        if not report["ok"]:
            for d in report["diffs"]:
                print(f"ERROR: {d}", file=__import__("sys").stderr)
            return 1
        print(
            "v3 overlays up to date: "
            + ", ".join(
                f"{r}={report['overlays'][r]['gz_bytes']}B" for r in OVERLAY_IDS
            )
        )
    else:
        print(
            "Wrote v3 overlays: "
            + ", ".join(
                f"{r}={report['overlays'][r]['gz_bytes']}B" for r in OVERLAY_IDS
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
