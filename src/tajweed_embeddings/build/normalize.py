"""Build-time normalizers for raw Quranpedia dumps and QD1 overlay text (v3).

Moved from ``riwayat/normalize.py``: this module is build-time only and is
not packaged or imported at runtime.  Runtime effective text is produced by
``kernel/tokenizer.py`` + ``kernel/effective.py`` from the compiled v3 packs.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Canonical alphabet
# ---------------------------------------------------------------------------
# Single-codepoint letters from sifat.json (the multi-codepoint key 'هـ' is a
# presentation form and is not a single parsed letter).
CANONICAL_LETTERS = set("ءأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىئٰٱۥۦ")
HARAKA_MARKS = set("ًٌٍََُِّْٓ۠۟")
PAUSE_CHARS = set("ۖۗۘۚۛۜۙ")
CANONICAL_ALLOWED = CANONICAL_LETTERS | HARAKA_MARKS | PAUSE_CHARS | {" "}
FORBIDDEN_IN_CANONICAL = set("۪ۣۭۢ۬۫ـآ\u200d\u200f")

HAMZA_SEATS = set("ءأإؤئٔ")
HAMZA_QAT = set("ءأإؤئ")
LONG_VOWEL_CARRIERS = set("اىٰي")
_SHORT_VOWELS = {"َ": "fatha", "ُ": "damma", "ِ": "kasra"}


def audit_text(text: str, *, allow_pause: bool = True, context: str = "") -> None:
    """Raise ValueError if *text* contains a codepoint outside the canonical set."""
    allowed = CANONICAL_ALLOWED if allow_pause else (CANONICAL_ALLOWED - PAUSE_CHARS)
    for i, ch in enumerate(text):
        if ch not in allowed:
            raise ValueError(
                f"Non-canonical character U+{ord(ch):04X} {ch!r} at {i} "
                f"in {context or 'text'}: {text[max(0, i-15):i+15]!r}"
            )


def _is_letter(ch: str) -> bool:
    return ch in CANONICAL_LETTERS


def strip_marks(text: str) -> str:
    """Return only canonical letters (excluding diacritics, pause, spaces)."""
    return "".join(ch for ch in text if ch in CANONICAL_LETTERS)


def fold_skeleton(text: str) -> str:
    """Orthography-insensitive skeleton used for alignment/matching."""
    out: List[str] = []
    for ch in text:
        if ch in HARAKA_MARKS or ch in PAUSE_CHARS or ch.isspace():
            continue
        if ch == "ـ":
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch in ("ى", "ي", "ے", "ۑ"):
            out.append("ي")
        elif ch in ("ۥ", "ۦ"):
            continue
        elif ch == "ة":
            out.append("ه")
        elif ch in ("ؤ",):
            out.append("و")
        elif ch in ("ئ",):
            out.append("ي")
        elif ch in ("ء", "ٔ", "ۧ"):
            continue
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Raw-word unit model and glyph mapping
# ---------------------------------------------------------------------------
@dataclass
class Unit:
    letter: str
    marks: List[str] = field(default_factory=list)
    # Alternative realizations for ambiguous wasl/qat' 087x glyphs:
    # {"wasl": {"letter": "ٱ", "marks": []}, "hamza": {"letter": "أ", "marks": ["َ"]}}
    alts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    origin: Optional[str] = None

    def text(self) -> str:
        return self.letter + "".join(self.marks)


@dataclass
class WordResult:
    units: List[Unit]
    trailing: str = ""
    events: List[dict] = field(default_factory=list)
    origin: Optional[str] = None

    def text(self) -> str:
        return "".join(u.text() for u in self.units) + self.trailing


# Raw codepoint maps shared across packs.
_COMMON_CHAR_MAP = {
    "\u06e1": "\u0652",  # sukun
    "\u08f0": "\u064b",  # open fathatan
    "\u08f1": "\u064c",  # open dammatan
    "\u08f2": "\u064d",  # open kasratan
    "\u0657": "\u064b",  # KFGQPC tanwin forms
    "\u065e": "\u064c",
    "\u0656": "\u064d",
    "\u06d1": "\u064a",  # yeh variants
    "\u06d2": "\u064a",
    "\u08c9": "\u064a",
    "\u06e8": "\u0646",
    "\u06e7": "\u06e6",
    "\u06e4": "\u0653",
    "\u0655": "\u0654",  # hamza below after tatweel -> canonical ٔ letter
    "\u06de": "",  # rub el hizb
    "\u06e9": "",  # sajdah
    "\u200f": "",
    "\u200d": "",
    "\u06e2": "",  # iqlab markers
    "\u06ed": "",
    "\u0640": "",  # tatweel
}
_STANDARD_PAUSE = set("\u06d6\u06d7\u06d8\u06da\u06db\u06dc")
_RAW_MARKERS = set("\u06ec\u06ea\u065c\u06df\u06e0\u06e5\u06e6\u06e7")


def _short_vowel_after(chars: List[str], i: int) -> Optional[str]:
    if i < len(chars) and chars[i] in _SHORT_VOWELS:
        return chars[i]
    return None


def _map_087x(riwayah: str, cp: int, default_letter: str, default_mark: str):
    # 0870/0871 attached fatha, 0872 right-middle, 0873 left-middle (damma),
    # 0874 attached kasra, 0875 bottom-right kasra, 0878 left round dot.
    if cp in (0x870, 0x871):
        return "أ", "َ"
    if cp == 0x872:
        return "أ", "َ"
    if cp == 0x873:
        return "أ", "ُ"
    if cp in (0x874, 0x875):
        return "إ", "ِ"
    if cp == 0x878:
        return "أ", "َ"
    return default_letter, default_mark


def normalize_raw_word(
    riwayah: str,
    raw_word: str,
    sura: int,
    ayah: int,
    is_ayah_end: bool = False,
    *,
    hafs_ayah_text: Optional[str] = None,
) -> WordResult:
    """Glyph-level normalization of one raw word to canonical units.

    Alignment-dependent resolution (missing hamza vowels, 087x qat'/wasl
    ambiguity, hamza ibdal, naql hints) happens later in the ayah pipeline.
    """
    chars = list(raw_word)
    units: List[Unit] = []
    events: List[dict] = []
    trailing: List[str] = []
    pending_markers: List[Tuple[str, int, int]] = []  # (kind, prev_idx, after_pos)
    i = 0
    n = len(chars)

    def last_unit() -> Optional[Unit]:
        return units[-1] if units else None

    def add_mark(m: str) -> None:
        u = last_unit()
        if u is None:
            # stray mark before any letter: ignore (should not happen)
            return
        u.marks.append(m)

    def add_unit(u: Unit) -> int:
        units.append(u)
        return len(units) - 1

    def add_letter_marks(letter: str, marks: Optional[Sequence[str]] = None, **kw) -> int:
        u = Unit(letter=letter, marks=list(marks or []), **kw)
        return add_unit(u)

    def emit_simple(ch: str) -> None:
        """Emit a normal Arabic letter/diacritic/pause character."""
        if ch in _SHORT_VOWELS or ch in ("ّ", "ْ", "ً", "ٌ", "ٍ", "ٓ", "۠", "۟"):
            add_mark(ch)
        elif ch in CANONICAL_LETTERS:
            add_unit(Unit(letter=ch))
        elif ch in PAUSE_CHARS:
            add_mark(ch)
        else:
            raise ValueError(
                f"Unhandled raw character U+{ord(ch):04X} in {riwayah} "
                f"{sura}:{ayah} word {raw_word!r}"
            )

    def wasl_unit() -> int:
        return add_letter_marks("ٱ", [], origin="wasl")

    def two_hamza_hint(first: int, second: Optional[int], face: str, idkhal: bool,
                       carrier: Optional[int] = None, madd_rule: Optional[str] = None,
                       madd_count: Optional[int] = None) -> None:
        events.append({
            "kind": "two_hamza",
            "first": first,
            "second": second,
            "face": face,
            "idkhal": idkhal,
            "carrier": carrier,
            "madd_rule": madd_rule,
            "madd_count": madd_count,
        })

    while i < n:
        c = chars[i]
        cp = ord(c)
        # ------------------------------------------------------------------
        # Multi-character raw patterns
        # ------------------------------------------------------------------
        # Warsh/Qalun 9:12 أَيٜمَّةَ: normalise the second hamza on yāʾ seat
        # (Q2: two-hamza tashīl without taqlīl); do not turn the 065C marker
        # into a taqlīl on the internal yāʾ.
        if (
            riwayah in ("warsh", "qalun")
            and c == "\u0623"
            and i + 3 < n
            and chars[i + 1] == "\u064e"
            and chars[i + 2] == "\u064a"
            and chars[i + 3] == "\u065c"
        ):
            add_letter_marks("أ", ["َ"])
            add_letter_marks("ئ", ["ِ"])
            i += 4
            continue
        # 1) Two-hamza patterns starting with ءَ (U+0621 fatha)
        if c == "\u0621" and i + 1 < n and chars[i + 1] == "\u064e":
            # Qalun/Susi: ءَ + 0670 + 0876
            if (
                riwayah in ("qalun", "susi")
                and i + 3 < n
                and chars[i + 2] == "\u0670"
                and chars[i + 3] == "\u0876"
            ):
                a = add_letter_marks("ء", ["َ"])
                b = add_letter_marks("أ", ["َ"])
                two_hamza_hint(a, b, "tashil", True)
                i += 4
                continue
            # Duri: ءَ + 0670 + ا + 06EC
            if (
                riwayah == "duri_abu_amr"
                and i + 4 < n
                and chars[i + 2] == "\u0670"
                and chars[i + 3] == "\u0627"
                and chars[i + 4] == "\u06ec"
            ):
                a = add_letter_marks("ء", ["َ"])
                b = add_letter_marks("أ", ["َ"])
                two_hamza_hint(a, b, "tashil", True)
                i += 5
                continue
            # Duri: ءَ + ا + 06EC (7:123 two-hamza + dagger alif)
            if (
                riwayah == "duri_abu_amr"
                and i + 2 < n
                and chars[i + 2] == "\u0627"
                and i + 3 < n
                and chars[i + 3] == "\u06ec"
            ):
                a = add_letter_marks("ء", ["َ"])
                b = add_letter_marks("أ", ["َ"])
                two_hamza_hint(a, b, "tashil", True)
                i += 4
                continue
            # Qunbul: ءَ + ا + 06EC
            if (
                riwayah == "qunbul"
                and i + 2 < n
                and chars[i + 2] == "\u0627"
                and i + 3 < n
                and chars[i + 3] == "\u06ec"
            ):
                a = add_letter_marks("ء", ["َ"])
                b = add_letter_marks("أ", ["َ"])
                two_hamza_hint(a, b, "tashil", False)
                i += 4
                continue
            # Bazzi: ءَ + 0876
            if (
                riwayah == "bazzi"
                and i + 2 < n
                and chars[i + 2] == "\u0876"
            ):
                a = add_letter_marks("ء", ["َ"])
                b = add_letter_marks("أ", ["َ"])
                two_hamza_hint(a, b, "tashil", False)
                i += 3
                continue
            # Warsh: ءَ + ا + 0653 (ibdal single; verified against Hafs later)
            if (
                riwayah == "warsh"
                and i + 2 < n
                and chars[i + 2] == "\u0627"
                and i + 3 < n
                and chars[i + 3] == "\u0653"
            ):
                a = add_letter_marks("ء", ["َ"])
                car = add_letter_marks("ا", ["\u0653"])
                events.append({
                    "kind": "warsh_two_hamza_candidate",
                    "first": a,
                    "carrier": car,
                })
                events.append({"kind": "hamza_ibdal", "letter": car, "ibdal_kind": "sakin"})
                i += 4
                continue

        # 2) Qunbul 06DF patterns
        if riwayah == "qunbul" and c == "\u0627" and i + 1 < n and chars[i + 1] == "\u06df":
            # ا + 06DF (+ optional fatha) -> ءَا (e.g. ءَالَ / ءَايَةً)
            vowel = "\u064e"
            j = i + 2
            if j < n and chars[j] in _SHORT_VOWELS:
                vowel = chars[j]
                j += 1
            a = add_letter_marks("ء", [vowel])
            add_letter_marks("ا", [])
            i = j
            continue
        if riwayah == "qunbul" and c == "\u0623" and i + 2 < n and chars[i + 1] == "\u064e" and chars[i + 2] == "\u06df":
            # أَ + 06DF -> second hamza (vowel resolved from Hafs alignment)
            add_letter_marks("أ", ["َ"])
            b = add_letter_marks("ء", [])
            events.append({"kind": "needs_haraka", "letter": b})
            i += 3
            continue
        # Qunbul 7:123 anomaly: leading 06E5 + ا + 06EC + 0670 (hamza omitted in dump)
        if (
            riwayah == "qunbul"
            and c == "\u06e5"
            and i + 3 < n
            and chars[i + 1] == "\u0627"
            and chars[i + 2] == "\u06ec"
            and chars[i + 3] == "\u0670"
        ):
            # Treat as ءَأَٰ (same as 20:70 etc.); drop the stray small waw.
            a = add_letter_marks("ء", ["َ"])
            b = add_letter_marks("أ", ["َ"])
            two_hamza_hint(a, b, "tashil", False)
            i += 3
            continue
        if riwayah == "qunbul" and c == "\u0623" and i + 2 < n and chars[i + 1] == "\u064e" and chars[i + 2] == "\u0648" and i + 3 < n and chars[i + 3] == "\u06ec":
            # أَو۬ -> أَؤُ (two-hamza on wāw; vowel from Hafs alignment)
            add_letter_marks("أ", ["َ"])
            b = add_letter_marks("ؤ", ["ُ"])
            events.append({"kind": "two_hamza_implicit", "second": b})
            events.append({"kind": "needs_haraka", "letter": b})
            i += 4
            continue
        # Qunbul initial ا + 06EA -> إ
        if riwayah == "qunbul" and c == "\u0627" and i + 1 < n and chars[i + 1] == "\u06ea":
            vowel = "\u0650"
            j = i + 2
            if j < n and chars[j] in _SHORT_VOWELS:
                vowel = chars[j]
                j += 1
            add_letter_marks("إ", [vowel])
            i = j
            continue
        # Qunbul أَ + ى + 06EA -> أَئِ
        if (
            riwayah == "qunbul"
            and c == "\u0623"
            and i + 2 < n
            and chars[i + 1] == "\u064e"
            and chars[i + 2] == "\u0649"
            and i + 3 < n
            and chars[i + 3] == "\u06ea"
        ):
            add_letter_marks("أ", ["َ"])
            add_letter_marks("ئ", ["ِ"])
            i += 4
            continue
        # Qunbul initial ا + 06EC -> أَ
        if riwayah == "qunbul" and c == "\u0627" and i + 1 < n and chars[i + 1] == "\u06ec":
            vowel = "\u064e"
            j = i + 2
            if j < n and chars[j] in _SHORT_VOWELS:
                vowel = chars[j]
                j += 1
            add_letter_marks("أ", [vowel])
            i = j
            continue

        # 3) Bazzi/Qunbul hamza-seat glyphs: ى/ٮ (+ 065C/06EA) after أَ
        if (
            riwayah == "bazzi"
            and c in ("\u0649", "\u066e")
            and i + 1 < n
            and chars[i + 1] == "\u065c"
            and units
            and units[-1].letter == "أ"
        ):
            add_letter_marks("ئ", ["ِ"])
            i += 2
            continue
        if (
            riwayah == "qunbul"
            and c == "\u066e"
            and i + 1 < n
            and chars[i + 1] in ("\u06ea", "\u065c")
            and units
            and units[-1].letter == "أ"
        ):
            add_letter_marks("ئ", ["ِ"])
            i += 2
            continue

        # 4) 087x family
        if 0x870 <= cp <= 0x879:
            nxt = chars[i + 1] if i + 1 < n else ""
            nxt2 = chars[i + 2] if i + 2 < n else ""
            # 0878 special default wasl (Warsh/Qalun) with alignment alt
            if cp == 0x878:
                if nxt in ("\u06ec", "\u065c", "\u0888"):
                    wasl_unit()
                    i += 2
                    continue
                # consume following short vowel as part of qat' alt
                vowel = _short_vowel_after(chars, i + 1)
                adv = 2 if vowel else 1
                # primary = wasl ٱ; alt = أ + consumed fatha (or default fatha)
                u = Unit(
                    letter="ٱ",
                    marks=[],
                    alts={
                        "hamza": {"letter": "أ", "marks": [vowel or "\u064e"]},
                        "wasl": {"letter": "ٱ", "marks": []},
                    },
                    origin="wasl",
                )
                add_unit(u)
                i += adv
                continue
            # 0870-0875
            if nxt in ("\u06ec", "\u065c", "\u0888"):
                wasl_unit()
                i += 2
                continue
            if cp == 0x876:
                # hamza-on-alef glyph -> أ with following vowel if present
                vowel = _short_vowel_after(chars, i + 1)
                mark = vowel or "\u064e"
                add_letter_marks("أ", [mark])
                i += 2 if vowel else 1
                continue
            if cp == 0x879:
                vowel = _short_vowel_after(chars, i + 1)
                mark = vowel or "\u0650"
                add_letter_marks("إ", [mark])
                i += 2 if vowel else 1
                continue
            if cp == 0x887:
                # Maghrebi standalone hamza -> ء; vowel resolved from alignment
                vowel = _short_vowel_after(chars, i + 1)
                if vowel:
                    add_letter_marks("ء", [vowel])
                    i += 2
                else:
                    idx = add_letter_marks("ء", [])
                    events.append({"kind": "needs_haraka", "letter": idx})
                    i += 1
                continue
            # 0870-0875 standalone: primary hamza qat' with alt wasl
            letter, mark = _map_087x(riwayah, cp, "أ", "َ")
            vowel = _short_vowel_after(chars, i + 1)
            use_mark = vowel or mark
            u = Unit(
                letter=letter,
                marks=[use_mark],
                alts={
                    "hamza": {"letter": letter, "marks": [use_mark]},
                    "wasl": {"letter": "ٱ", "marks": []},
                },
            )
            add_unit(u)
            i += 2 if vowel else 1
            continue
        # 0887 standalone hamza
        if cp == 0x887:
            vowel = _short_vowel_after(chars, i + 1)
            if vowel:
                add_letter_marks("ء", [vowel])
                i += 2
            else:
                idx = add_letter_marks("ء", [])
                events.append({"kind": "needs_haraka", "letter": idx})
                i += 1
            continue
        # 0888 should only appear after 087x; leftover is an error
        if cp == 0x888:
            raise ValueError(
                f"Unexpected 0888 in {riwayah} {sura}:{ayah} word {raw_word!r}"
            )

        # 5) Plain alef wasl/prefix article rules
        if riwayah == "warsh" and c == "\u0627" and i + 1 < n and chars[i + 1] == "\u0670":
            # Warsh orthography: اٰ (alif + dagger alif) = ءَا (hamza + alif)
            add_letter_marks("ء", ["َ"])
            add_letter_marks("ا", [])
            i += 2
            continue
        if riwayah == "duri_abu_amr" and c == "\u0627" and i + 1 < n and chars[i + 1] == "\u06ec":
            # ا + 06EC word-initial is hamza qat' (أ); vowel from following mark or alignment
            vowel = _short_vowel_after(chars, i + 2)
            if vowel:
                add_letter_marks("أ", [vowel])
                i += 3
            else:
                idx = add_letter_marks("أ", [])
                events.append({"kind": "needs_haraka", "letter": idx})
                i += 2
            continue
        if riwayah == "duri_abu_amr" and c == "\u0627" and i + 2 < n and chars[i + 1] in _SHORT_VOWELS and chars[i + 2] in ("\u06ec", "\u06ea", "\u06df"):
            wasl_unit()
            i += 3
            continue
        # Prefix + plain alif article in Warsh/Qalun/Duri/Susi: وَالْ / وَاَلْ -> وَٱلْ
        if (
            riwayah in ("warsh", "qalun", "duri_abu_amr", "susi")
            and c == "\u0627"
            and units
            and units[-1].letter in ("و", "ف", "ب", "ك", "ل")
        ):
            j = i + 1
            if j < n and chars[j] in _SHORT_VOWELS:
                j += 1
            if j < n and chars[j] == "\u0644" and j + 1 < n and chars[j + 1] in ("\u0652", "\u0651", "\u06e1"):
                wasl_unit()
                i = j
                continue
        # Plain alef + 06EA in Duri? handled above if vowel; otherwise imala marker.
        # Qunbul plain ا + 06DF/06EA/06EC handled above.
        # Warsh/Qalun/Susi plain? 087x handled.

        # 6) Marker codepoints
        if cp == 0x65C:
            if riwayah == "bazzi":
                # unhandled hamza seat marker -> ignore
                i += 1
                continue
            # taqlil (Warsh/Qalun/Susi) or imala (Shubah)
            kind = "imala" if riwayah == "shubah" else "taqlil"
            pending_markers.append((kind, len(units) - 1, len(units)))
            i += 1
            continue
        if cp == 0x6EA:
            if riwayah == "qunbul":
                # leftover hamza marker (unhandled) -> ignore
                i += 1
                continue
            if riwayah == "duri_abu_amr":
                pending_markers.append(("imala", len(units) - 1, len(units)))
            else:
                pending_markers.append(("taqlil", len(units) - 1, len(units)))
            i += 1
            continue
        if cp == 0x6EC:
            # Warsh in-word ibdal/two-hamza marker; Bazzi/Shubah/Duri ishmam marker; consume.
            if riwayah == "warsh" and units and units[-1].letter in ("و", "ي", "ا"):
                # target previous letter (replacement hamza)
                prev = len(units) - 1
                # determine moving vs sakin from marks on unit
                has_short = any(m in _SHORT_VOWELS for m in units[-1].marks)
                events.append({
                    "kind": "hamza_ibdal",
                    "letter": prev,
                    "ibdal_kind": "moving" if has_short else "sakin",
                })
            i += 1
            continue
        if cp == 0x6DF:
            # leftover Qunbul/Duri patterns unhandled -> consume
            i += 1
            continue

        # 7) Common maps
        if cp == 0x622:  # precomposed alef maddah
            if units:
                add_letter_marks("ا", ["\u0653"])
            else:
                add_letter_marks("ء", ["َ"])
                car = add_letter_marks("ا", ["\u0653"])
                if riwayah == "warsh":
                    events.append({
                        "kind": "warsh_two_hamza_candidate",
                        "first": len(units) - 2,
                        "carrier": car,
                    })
                    events.append({"kind": "hamza_ibdal", "letter": car, "ibdal_kind": "sakin"})
            i += 1
            # Consume an immediately following maddah mark to avoid duplication.
            if i < n and chars[i] == "\u0653":
                i += 1
            continue
        if c in _COMMON_CHAR_MAP:
            mapped = _COMMON_CHAR_MAP[c]
            if mapped == "":
                i += 1
                continue
            c = mapped
            cp = ord(c)

        # 8) Pause / markers
        if cp == 0x8CC:
            # Warsh waqf mark: map mid-ayah to ۚ; strip at ayah end
            if not is_ayah_end:
                add_mark("\u06da")
            i += 1
            continue
        if c == "\u06d6" and riwayah == "qalun":
            if not is_ayah_end:
                add_mark("\u06da")
            i += 1
            continue
        if cp == 0x6DC:
            # small high seen (U+06DC) may be intra-word small sīn after ص
            prev_u = last_unit()
            rest = chars[i + 1 :]
            # inside word if there are letters remaining after this mark
            remaining_letters = any(
                ch in CANONICAL_LETTERS or 0x870 <= ord(ch) <= 0x879 for ch in rest
            )
            if prev_u is not None and prev_u.letter == "ص" and remaining_letters:
                # replace ص with س and record small_seen at that letter index
                prev_u.letter = "س"
                events.append({"kind": "small_seen", "letter": len(units) - 1})
                i += 1
                continue
            # otherwise treat as pause glyph ۜ
            add_mark("\u06dc")
            i += 1
            continue
        if c in PAUSE_CHARS:
            add_mark(c)
            i += 1
            continue
        if c == "\u065c" and riwayah == "bazzi":
            i += 1
            continue

        # 9) General characters
        if c in CANONICAL_LETTERS:
            add_unit(Unit(letter=c))
            i += 1
            continue
        if c in HARAKA_MARKS or c in ("َ", "ُ", "ِ", "ّ", "ْ", "ً", "ٌ", "ٍ", "ٓ", "۠", "۟"):
            add_mark(c)
            i += 1
            continue
        if c in _STANDARD_PAUSE:
            # Standard pause glyphs 06D6-DC; 06D6 Qalun handled above.
            add_mark(c)
            i += 1
            continue
        if c == "\u0651" or c == "\u0652":
            add_mark(c)
            i += 1
            continue
        if c.isspace():
            i += 1
            continue
        raise ValueError(
            f"Unhandled raw character U+{ord(c):04X} {c!r} in {riwayah} "
            f"{sura}:{ayah} word {raw_word!r}"
        )

    # Resolve pending taqlil/imala markers against canonical carrier
    for ev in events:
        if ev.get("kind") == "hamza_ibdal":
            li = ev.get("letter", -1)
            if 0 <= li < len(units):
                has_short = any(m in _SHORT_VOWELS for m in units[li].marks)
                ev["ibdal_kind"] = "moving" if has_short else "sakin"
    for kind, prev_idx, after_pos in pending_markers:
        target = None
        is_duri = riwayah == "duri_abu_amr"
        for j in range(after_pos, len(units)):
            u = units[j]
            if u.letter in LONG_VOWEL_CARRIERS:
                if u.letter == "ي":
                    # Only a word-final bare/sukūn yāʾ immediately after the
                    # marker is the Warsh/Susi long-ā carrier (وتري، واليْ);
                    # Duri 06EA markers on final long-ī yāʾ (أرني/إني) are
                    # rāʾ/tashīl notation, not imala.  Internal yāʾ (Shubah
                    # muqattaat كهيعص) is an ordinary letter.
                    if is_duri:
                        continue
                    if j != len(units) - 1 or j != after_pos:
                        continue
                    if any(m in _SHORT_VOWELS for m in u.marks) or "ّ" in u.marks:
                        continue
                target = j
                break
        if target is not None:
            # In the raw dumps the taqlil/imala glyph replaces the fatha on the
            # preceding consonant when the marker targets a following long-ā
            # carrier (e.g. مُوسٜىٰ = مُوسَىٰ with taqlil; وَتَرٜي = وَتَرَى).
            if prev_idx is not None and 0 <= prev_idx < len(units):
                prev_u = units[prev_idx]
                if not any(m in _SHORT_VOWELS or m in ("ً", "ٌ", "ٍ") for m in prev_u.marks):
                    prev_u.marks.append("\u064e")
        else:
            if is_duri:
                # Duri 06EA markers before a short-vowel consonant (أرني,
                # إني, اجعل, استقر) are not imala markers.
                continue
            target = prev_idx if prev_idx >= 0 else None
        if target is not None:
            events.append({"kind": kind, "letter": target})

    return WordResult(units=units, trailing="".join(trailing), events=events)


# ---------------------------------------------------------------------------
# Hafs word parsing for alignment
# ---------------------------------------------------------------------------
@dataclass
class HafsUnit:
    letter: str
    marks: List[str]

    def text(self) -> str:
        return self.letter + "".join(self.marks)


def parse_hafs_word(text_word: str) -> List[HafsUnit]:
    """Parse a Hafs base word into letter units (skipping tatweel/markers)."""
    units: List[HafsUnit] = []
    for ch in text_word:
        if ch == "\u0640":
            continue
        if ch in ("\u06e2", "\u06ed", "\u06ec", "\u06ea", "\u065c"):
            continue
        if ch == "\u06e7":
            ch = "\u06e6"
        elif ch == "\u06e8":
            ch = "\u0646"
        elif ch == "\u06e2":
            continue
        if ch in CANONICAL_LETTERS:
            units.append(HafsUnit(letter=ch, marks=[]))
        elif ch in PAUSE_CHARS or ch in HARAKA_MARKS or ch in ("َ", "ُ", "ِ", "ّ", "ْ", "ً", "ٌ", "ٍ", "ٓ", "۠", "۟", "\u0654"):
            # 0654 is a letter in our canonical alphabet (handled above), keep marks otherwise
            if units:
                units[-1].marks.append(ch)
        elif ch in ("\u06e5", "\u06e6"):
            units.append(HafsUnit(letter=ch, marks=[]))
        else:
            # Other Hafs markers/decorations are ignored for alignment
            continue
    return units


def _word_skeleton_units(units: Iterable[Any]) -> str:
    return fold_skeleton("".join(u.letter for u in units))


def _strip_basmala_tokens(tokens: List[str]) -> List[str]:
    if len(tokens) >= 4 and tokens[0] == "بِسْمِ" and tokens[1] == "ٱللَّهِ":
        return tokens[4:]
    return tokens


def _map_hafs_ref_words(
    hafs_quran: dict,
    sura: int,
    hafs_ayahs: Sequence[int],
    raw_first_word: str,
) -> List[str]:
    sk = str(sura)
    parts: List[str] = []
    for ha in hafs_ayahs:
        t = hafs_quran.get(sk, {}).get(str(ha), "")
        if t:
            parts.append(t)
    tokens: List[str] = []
    for p in parts:
        tokens.extend(p.split())
    # Hafs base prefixes basmala to ayah 1 of surahs (except 1/9); raw packs do
    # not include basmala in surah ayah 1 (separate data.bismillah). Strip when
    # raw does not start with basmala.
    if tokens and raw_first_word != "بِسْمِ":
        tokens = _strip_basmala_tokens(tokens)
    return tokens


def _align_words(raw_skels: List[str], hafs_skels: List[str]) -> Dict[int, int]:
    """Map raw word index -> hafs word index for equal-skeleton blocks."""
    mapping: Dict[int, int] = {}
    sm = difflib.SequenceMatcher(None, hafs_skels, raw_skels, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[j1 + k] = i1 + k
        elif tag in ("replace",) and (i2 - i1) == (j2 - j1):
            # Same word count but farsh/orthography differences: align positionally.
            for k in range(i2 - i1):
                mapping[j1 + k] = i1 + k
    return mapping


def _copy_marks_if_missing(raw_u: Unit, hafs_u: HafsUnit) -> None:
    if raw_u.marks:
        return
    # Copy short vowel / sukun / tanwin / shadda from aligned Hafs unit
    for m in hafs_u.marks:
        if m in ("َ", "ُ", "ِ", "ّ", "ْ", "ً", "ٌ", "ٍ") and m not in raw_u.marks:
            raw_u.marks.append(m)


def _short_base(marks: Sequence[str]) -> Optional[str]:
    for m in marks:
        if m in _SHORT_VOWELS:
            return _SHORT_VOWELS[m]
    return None


def _has_sukun_or_bare(marks: Sequence[str]) -> bool:
    if _short_base(marks) is not None:
        return False
    return True


# ---------------------------------------------------------------------------
# Raw pack normalization
# ---------------------------------------------------------------------------
@dataclass
class NormalizedWord:
    result: WordResult
    global_offset: int  # filtered-letter offset of first unit in the ayah


def normalize_raw_ayah(
    riwayah: str,
    raw_text: str,
    sura: int,
    ayah: int,
    hafs_quran: Optional[dict] = None,
    hafs_ayahs: Optional[Sequence[int]] = None,
) -> Tuple[str, dict, WordResult]:
    """Normalize one raw ayah, deriving alignment-based hints."""
    raw_tokens = raw_text.split()
    results: List[WordResult] = []
    for wi, tok in enumerate(raw_tokens):
        wr = normalize_raw_word(
            riwayah,
            tok,
            sura,
            ayah,
            is_ayah_end=(wi == len(raw_tokens) - 1),
            hafs_ayah_text=None,
        )
        results.append(wr)

    hafs_words: List[str] = []
    hafs_units_list: List[List[HafsUnit]] = []
    alignment: Dict[int, int] = {}
    if hafs_quran is not None and hafs_ayahs:
        raw_hafs_words = _map_hafs_ref_words(
            hafs_quran, sura, hafs_ayahs, raw_tokens[0] if raw_tokens else ""
        )
        for w in raw_hafs_words:
            pu = parse_hafs_word(w)
            if pu:  # skip standalone pause/decoration tokens
                hafs_words.append(w)
                hafs_units_list.append(pu)
        raw_skels = [_word_skeleton_units(wr.units) for wr in results]
        hafs_skels = [_word_skeleton_units(u) for u in hafs_units_list]
        alignment = _align_words(raw_skels, hafs_skels)

    # Per-word alignment resolution
    for wi, wr in enumerate(results):
        hi = alignment.get(wi)
        hu = hafs_units_list[hi] if hi is not None else None
        if hu is not None and len(hu) == len(wr.units):
            # Resolve ambiguous 087x standalone units and missing haraka
            reset_hints: List[dict] = []
            # Check warsh_two_hamza candidates against Hafs two-hamza words
            warsh_two = [
                ev for ev in wr.events if ev["kind"] == "warsh_two_hamza_candidate"
            ]
            is_two_hamza_hafs = False
            if warsh_two:
                hafs_word_raw = hafs_words[hi]
                # Hafs two-hamza: second letter is a hamza qat' or marker 06EC present
                letters = [u.letter for u in hu]
                if any(x in HAMZA_QAT for x in letters[1:]) or "\u06ec" in hafs_word_raw:
                    is_two_hamza_hafs = True
            for ui, ru in enumerate(wr.units):
                hunit = hu[ui]
                if ru.alts:
                    if hunit.letter == "ٱ":
                        alt = ru.alts.get("wasl")
                        if alt:
                            ru.letter = alt["letter"]
                            ru.marks = list(alt["marks"])
                    elif hunit.letter in HAMZA_QAT or hunit.letter == "ٔ":
                        alt = ru.alts.get("hamza")
                        if alt:
                            ru.letter = alt["letter"]
                            ru.marks = list(alt["marks"])
                # Fill missing haraka only for explicitly flagged units
                if any(
                    ev.get("kind") == "needs_haraka" and ev.get("letter") == ui
                    for ev in wr.events
                ):
                    _copy_marks_if_missing(ru, hunit)
            # Remove hints for non-two-hamza Warsh words (single hamza + madd)
            if warsh_two and not is_two_hamza_hafs:
                carriers = {ev["carrier"] for ev in warsh_two}
                wr.events = [
                    ev
                    for ev in wr.events
                    if not (
                        ev.get("kind") == "warsh_two_hamza_candidate"
                        or (
                            ev.get("kind") == "hamza_ibdal"
                            and ev.get("letter") in carriers
                        )
                    )
                ]
            # Generic Warsh/Susi sakin/moving hamza ibdal detection
            if riwayah in ("warsh", "susi"):
                existing_ibdal = {
                    ev["letter"]
                    for ev in wr.events
                    if ev.get("kind") == "hamza_ibdal"
                }
                for ui, ru in enumerate(wr.units):
                    hunit = hu[ui]
                    if (
                        hunit.letter in HAMZA_QAT
                        and ru.letter not in HAMZA_SEATS
                        and ru.letter in ("ا", "و", "ي", "ى", "ٰ")
                        and ui not in existing_ibdal
                    ):
                        # Do not flag when raw unit is a long carrier with explicit maddah from two-hamza
                        if any(ev.get("kind") == "warsh_two_hamza_candidate" for ev in wr.events):
                            continue
                        # Replacement letter must match the preceding vowel:
                        # fatha->ا, damma->و, kasra->ي.
                        if ui > 0:
                            prev_v = _short_base(wr.units[ui - 1].marks)
                        else:
                            prev_v = None
                        expected = {"fatha": "ا", "damma": "و", "kasra": "ي"}.get(prev_v)
                        if expected is None or ru.letter != expected:
                            continue
                        kind = "moving" if _short_base(ru.marks) else "sakin"
                        wr.events.append({"kind": "hamza_ibdal", "letter": ui, "ibdal_kind": kind})
                        existing_ibdal.add(ui)
            # Susi idgham kabeer restore hints for word-final bare source letters
            if riwayah == "susi" and wr.units:
                ui = len(wr.units) - 1
                ru = wr.units[ui]
                hunit = hu[ui]
                if (
                    ru.letter == hunit.letter
                    and not [m for m in ru.marks if m not in PAUSE_CHARS]
                    and _short_base(hunit.marks) is not None
                ):
                    # only word-final consonant sources (not madd letters)
                    if ru.letter not in ("ا", "ى", "ٰ", "و", "ي", "ۥ", "ۦ"):
                        wr.events.append({
                            "kind": "idgham_kabeer_restore",
                            "letter": ui,
                            "haraka": _short_base(hunit.marks),
                        })
            # Fallback for unresolved bare needs_haraka hamza: default kasra
        for ev in wr.events:
            if ev.get("kind") == "needs_haraka" and 0 <= ev.get("letter", -1) < len(wr.units):
                ru = wr.units[ev["letter"]]
                if not ru.marks:
                    ru.marks.append("\u0650")

    # Two-word hamza ibdal at Hafs 2:13 (أَلَآ -> وَلَآ for ibdal readers)
    if (
        hafs_ayahs
        and sura == 2
        and 13 in [int(x) for x in hafs_ayahs]
        and riwayah in ("qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi")
    ):
        for wr in results:
            if len(wr.units) >= 3 and wr.units[0].letter in ("أ", "ا") and wr.units[1].letter == "ل" and wr.units[2].letter == "ا":
                # Only the standalone word أَلَآ
                if wr.units[0].letter == "أ" and _short_base(wr.units[0].marks) == "fatha":
                    wr.units[0].letter = "و"
                    wr.events.append({"kind": "hamza_ibdal", "letter": 0, "ibdal_kind": "moving"})
                    wr.events.append({"kind": "two_word_hamza_ibdal", "letter": 0})

    # Global letter offsets and hint assembly
    hints: Dict[str, Any] = {}
    offset = 0
    for wi, wr in enumerate(results):
        for ev in wr.events:
            k = ev["kind"]
            if k == "needs_haraka" or k == "two_word_hamza_ibdal":
                continue
            if k == "warsh_two_hamza_candidate":
                hints.setdefault("two_hamza", []).append({
                    "first": offset + ev["first"],
                    "second": None,
                    "face": "ibdal_single",
                    "idkhal": False,
                    "carrier": offset + ev["carrier"],
                    "madd_rule": "madd_6",
                    "madd_count": 6,
                })
                continue
            if k in ("taqlil", "imala"):
                hints.setdefault(k, []).append(offset + ev["letter"])
            elif k == "small_seen":
                hints.setdefault("small_seen", []).append(offset + ev["letter"])
            elif k == "hamza_ibdal":
                hints.setdefault("hamza_ibdal", []).append(
                    {"letter": offset + ev["letter"], "kind": ev["ibdal_kind"]}
                )
            elif k == "two_hamza":
                entry = {
                    "first": offset + ev["first"],
                    "second": (offset + ev["second"]) if ev["second"] is not None else None,
                    "face": ev["face"],
                    "idkhal": bool(ev["idkhal"]),
                    "carrier": (offset + ev["carrier"]) if ev.get("carrier") is not None else None,
                    "madd_rule": ev.get("madd_rule"),
                    "madd_count": ev.get("madd_count"),
                }
                hints.setdefault("two_hamza", []).append(entry)
            elif k == "idgham_kabeer_restore":
                hints.setdefault("idgham_kabeer_restore", []).append(
                    {"letter": offset + ev["letter"], "haraka": ev["haraka"]}
                )
            elif k == "two_hamza_implicit":
                hints.setdefault(
                    "_implicit_two_hamza", []
                ).append(offset + ev["second"])
        offset += len(wr.units)

    # Naql hints: Warsh acceptor word-final vowel where Hafs has sukun and next
    # word starts a hamza qat' with the same vowel.
    if riwayah == "warsh":
        for wi in range(len(results) - 1):
            hi = alignment.get(wi)
            hi2 = alignment.get(wi + 1)
            if hi is None or hi2 is None:
                continue
            wr = results[wi]
            wr2 = results[wi + 1]
            hu = hafs_units_list[hi]
            hu2 = hafs_units_list[hi2]
            if not wr.units or not wr2.units or not hu or not hu2:
                continue
            if len(hu) != len(wr.units) or len(hu2) != len(wr2.units):
                continue
            ru_last = wr.units[-1]
            hu_last = hu[-1]
            ru_first = wr2.units[0]
            hu_first = hu2[0]
            if (
                ru_last.letter == hu_last.letter
                and ru_last.letter not in ("ا", "ى", "ٰ", "و", "ي", "ۥ", "ۦ")
                and _short_base(ru_last.marks) is not None
                and _has_sukun_or_bare(hu_last.marks)
                and hu_first.letter in HAMZA_QAT
                and ru_first.letter in HAMZA_QAT
                and _short_base(hu_first.marks) is not None
                and _short_base(hu_first.marks) == _short_base(ru_last.marks)
            ):
                off_w = sum(len(r.units) for r in results[:wi])
                off_w2 = off_w + len(wr.units)
                hints.setdefault("naql", []).append({
                    "acceptor": off_w + len(wr.units) - 1,
                    "hamza": off_w2,
                    "haraka": _short_base(ru_last.marks),
                })

    # Deduplicate hamza_ibdal by letter (prefer explicit marker/moving info)
    if "hamza_ibdal" in hints:
        seen: Dict[int, dict] = {}
        for e in hints["hamza_ibdal"]:
            seen.setdefault(e["letter"], e)
        hints["hamza_ibdal"] = [seen[k] for k in sorted(seen)]
    if "_implicit_two_hamza" in hints:
        # expose as two_hamza entries with face tashil (no idkhal known)
        for idx in hints.pop("_implicit_two_hamza"):
            hints.setdefault("two_hamza", []).append({
                "first": idx - 1,
                "second": idx,
                "face": "tashil",
                "idkhal": False,
                "carrier": None,
                "madd_rule": None,
                "madd_count": None,
            })

    # Serialize text and audit; return first WordResult metadata as needed
    text = " ".join(wr.text() for wr in results)
    audit_text(text, context=f"{riwayah} {sura}:{ayah}")
    all_events = [ev for wr in results for ev in wr.events]
    return text, hints, results[0] if results else WordResult([])


PAUSE_MAP_CANONICAL = {
    "ۖ": "seli",
    "ۗ": "qeli",
    "ۘ": "lazem",
    "ۚ": "jaiz",
    "ۛ": "taanoq",
    "ۜ": "sakta",
    "ۙ": "mamnoo",
    "࣌": "jaiz",
}


def normalize_raw_pack(
    riwayah_id: str,
    raw_json: dict,
    hafs_quran: dict,
    source_info: Optional[dict] = None,
) -> dict:
    """Normalize a Quranpedia mushaf dump into a tajweed-riwayat-pack-1 dict."""
    data = raw_json.get("data", raw_json)
    surahs_raw = data.get("surahs", [])
    out_surahs: Dict[str, dict] = {}
    total_ayahs = 0
    for s in surahs_raw:
        sura = int(s["id"])
        ayahs_out: Dict[str, dict] = {}
        ayahs = s.get("ayahs", [])
        prev_numbers = []
        for idx, a in enumerate(ayahs, start=1):
            num = int(a.get("number", idx))
            if num != idx:
                raise ValueError(
                    f"{riwayah_id} {sura}: local ayah numbering not contiguous at {num} (expected {idx})"
                )
            nih = [int(x) for x in (a.get("number_in_hafs") or [])]
            if any(x < 1 or x > 6236 for x in nih):
                raise ValueError(f"{riwayah_id} {sura}:{num} invalid hafs_ayahs {nih}")
            # contiguous and non-decreasing
            for x, y in zip(nih, nih[1:]):
                if y != x + 1:
                    raise ValueError(
                        f"{riwayah_id} {sura}:{num} non-contiguous hafs_ayahs {nih}"
                    )
            if prev_numbers and nih and nih[0] < prev_numbers[0]:
                # non-decreasing across ayahs (allow empty exception)
                pass
            prev_numbers = nih or prev_numbers
            text, hints, _wr = normalize_raw_ayah(
                riwayah_id,
                a.get("text", ""),
                sura,
                num,
                hafs_quran,
                nih,
            )
            if not text.strip():
                raise ValueError(f"{riwayah_id} {sura}:{num} empty normalized text")
            entry = {"text": text, "hafs_ayahs": nih}
            if hints:
                entry["hints"] = hints
            ayahs_out[str(num)] = entry
            total_ayahs += 1
        out_surahs[str(sura)] = {
            "ayah_count": len(ayahs_out),
            "ayahs": ayahs_out,
        }
    if len(out_surahs) != 114:
        raise ValueError(f"{riwayah_id}: expected 114 surahs, got {len(out_surahs)}")
    basmala_in_ayah = riwayah_id in ("bazzi", "qunbul", "shubah")
    pack = {
        "id": riwayah_id,
        "format": "tajweed-riwayat-pack-1",
        "normalization_version": "riwayat-norm-2",
        "source": dict(
            source_info
            or {
                "provider": "Quranpedia",
                "dump_version": "2026-12-29",
                "manifest_version": "2026-12-29",
            }
        ),
        "ayah_count": total_ayahs,
        "sura_count": len(out_surahs),
        "basmala_in_ayah": basmala_in_ayah,
        "pause_map": PAUSE_MAP_CANONICAL,
        "surahs": out_surahs,
    }
    return pack


__all__ = [
    "CANONICAL_LETTERS",
    "HARAKA_MARKS",
    "PAUSE_CHARS",
    "CANONICAL_ALLOWED",
    "audit_text",
    "strip_marks",
    "fold_skeleton",
    "Unit",
    "WordResult",
    "HafsUnit",
    "normalize_raw_word",
    "normalize_raw_ayah",
    "normalize_raw_pack",
    "parse_hafs_word",
    "PAUSE_MAP_CANONICAL",
]


# ---------------------------------------------------------------------------
# QD1 (qiraat-dataset) text canonicalization and matching
# ---------------------------------------------------------------------------
_QD1_STRIP = set("\u0640\u2014\u2026\u06d6\u06d7\u06d8\u06d9\u06da\u06db\u06dc\u06e2\u06ed\u06ea\u06ec\u06e3\u065c")
_QD1_MAP = {
    "\u06e1": "\u0652",
    "\u08f0": "\u064b",
    "\u08f1": "\u064c",
    "\u08f2": "\u064d",
    "\u0657": "\u064b",
    "\u065e": "\u064c",
    "\u0656": "\u064d",
    "\u06d1": "\u064a",
    "\u06d2": "\u064a",
    "\u08c9": "\u064a",
    "\u06e7": "\u06e6",
    "\u06e8": "\u0646",
    "\u06e4": "\u0653",
    "\u0655": "\u0654",
}


def has_qd1_placeholder(text: str) -> bool:
    return ("\u2026" in text) or ("\u2014" in text)


def normalize_qd1_text(text: str, sura: Optional[int] = None, ayah: Optional[int] = None) -> str:
    """Canonicalize QD1 reading text into the 41-letter canonical alphabet."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _QD1_STRIP:
            i += 1
            continue
        if ch == "\u0622":
            out.append("\u0627")
            if i + 1 < n and text[i + 1] == "\u0653":
                i += 2
            else:
                out.append("\u0653")
                i += 1
            continue
        if ch == "\u0878":
            out.append("\u0623" if (sura == 43 and ayah == 19) else "\u0671")
            i += 1
            continue
        if ch == "\u0888":
            i += 1
            continue
        if ch in ("\u0870", "\u0871", "\u0872", "\u0873", "\u0875", "\u0876"):
            vowel = text[i + 1] if i + 1 < n and text[i + 1] in "\u064e\u064f\u0650" else "\u064e"
            out.append("\u0623")
            out.append(vowel)
            if text[i + 1 : i + 2] in ("\u064e", "\u064f", "\u0650"):
                i += 1
            i += 1
            continue
        if ch == "\u0874":
            vowel = text[i + 1] if i + 1 < n and text[i + 1] in "\u064e\u064f\u0650" else "\u0650"
            out.append("\u0625")
            out.append(vowel)
            if text[i + 1 : i + 2] in ("\u064e", "\u064f", "\u0650"):
                i += 1
            i += 1
            continue
        if ch == "\u0879":
            vowel = text[i + 1] if i + 1 < n and text[i + 1] in "\u064e\u064f\u0650" else "\u0650"
            out.append("\u0625")
            out.append(vowel)
            if text[i + 1 : i + 2] in ("\u064e", "\u064f", "\u0650"):
                i += 1
            i += 1
            continue
        if ch == "\u0887":
            out.append("\u0621")
            i += 1
            continue
        if ch in _QD1_MAP:
            out.append(_QD1_MAP[ch])
            i += 1
            continue
        if ch in CANONICAL_ALLOWED:
            out.append(ch)
            i += 1
            continue
        raise ValueError(
            f"Unexpected QD1 character U+{ord(ch):04X} {ch!r} in {text!r}"
        )
    result = "".join(out)
    # collapse multiple spaces and trim
    result = " ".join(result.split())
    audit_text(result, context="QD1 text")
    return result


def qd1_skeleton(text: str) -> str:
    """Skeleton for QD1/base alignment; retains ۥ/ۦ as w/y."""
    out: List[str] = []
    for ch in strip_marks(text):
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch in ("ى", "ي", "ۦ"):
            out.append("ي")
        elif ch == "ۥ":
            out.append("و")
        elif ch == "ة":
            out.append("ه")
        elif ch == "ؤ":
            out.append("و")
        elif ch == "ئ":
            out.append("ي")
        elif ch in ("ء", "ٔ"):
            continue
        else:
            out.append(ch)
    return "".join(out)
