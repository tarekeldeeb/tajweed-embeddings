"""Build (or ``--check``) the v3 Hafs effective-text pack.

Input (build-time only, pinned by sha256):
  ``src/tajweed_embeddings/data/quran.json`` (plain Tanzil Hafs ``wasl-4``)
  or equivalently the deterministic ``data/hafs/quran.json.gz`` archive.

Output:
  ``src/tajweed_embeddings/data/engine/text/hafs.json.gz``
  schema ``tajweed-v3-pack-1``, hints ``tajweed-v3-hints-1``,
  normalization ``v3-norm-1`` (architecture §5.2/§5.3).

Normalization (``v3-norm-1``) applied per whitespace token:

* strip tatweel ``ـ`` (H-01: no word split, no pause at the split point);
* map the Uthmani quranic glyph aliases ``ۧ`` → ``ۦ`` and ``ۨ`` → ``ن``;
* strip the iqlab markers ``ۢ`` / ``ۭ`` (the core nūn/tanwīn-before-bāʾ
  predicate handles iqlāb; no hint is needed);
* extract and strip the inline markers, recording typed hints/locators:
  - ``۪`` (11:41 ``مَجْر۪ىٰهَا``) → ``imala`` hint on the dagger-alif carrier;
  - ``۫`` (12:11 ``تَأْمَ۫نَّا``) → ``ishmam`` hint (``word_12_11``) on the
    legacy target letter (the following nūn);
  - ``۬`` (41:44 ``ءَا۬عْجَمِىٌّ``) → ``two_hamza`` hint (``face: tashil``)
    on the second hamza seat (the alif token);
  - ``ۣ`` (52:37 ``ٱلْمُصَۣيْطِرُونَ``) → ``small_seen`` hint (default sad);
  - intra-word ``ۜ`` (2:245, 7:69) → stripped; ``small_seen`` hint
    (default sin) at the preceding ṣād;
* keep word-final / standalone pause glyphs (``ۖ ۗ ۘ ۚ ۛ ۜ ۙ``); pause
  categories are computed at runtime by the kernel tokenizer from the
  precedence table, and audited here;
* canonicalize ``آ`` → ``ا`` + maddah ``ٓ``;
* keep ``ٰ``, ``ٱ``, ``ٔ``, ``ۥ``, ``ۦ``, ``۟``.

The resulting text is validated against the v3 canonical charset and
tokenized with the runtime kernel tokenizer (no rule evaluation) so hint
indices agree with runtime token indices.

Determinism: canonical JSON (sorted keys, compact separators, LF) gzipped
with ``mtime=0`` at level 9.  ``--check`` rebuilds in memory and compares
bytes; it never writes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .normalize import (
    CANONICAL_ALLOWED,
    CANONICAL_LETTERS,
    FORBIDDEN_IN_CANONICAL,
    HARAKA_MARKS,
    PAUSE_CHARS,
    strip_marks,
)
from ..kernel.carrier import HAMZA_QAT
from ..kernel.hints import HINTS_VERSION, validate_hints
from ..kernel.keys import lex_key
from ..kernel.layout import LAYOUT_V3
from ..kernel.tokenizer import parse_canonical

PACKAGE_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PLAIN_SRC = PACKAGE_DATA_DIR / "quran.json"
DEFAULT_GZ_SRC = PACKAGE_DATA_DIR / "hafs" / "quran.json.gz"
DEFAULT_OUT_DIR = PACKAGE_DATA_DIR / "engine" / "text"
DEFAULT_OUT_PATH = DEFAULT_OUT_DIR / "hafs.json.gz"

PACK_SCHEMA = "tajweed-v3-pack-1"
HINTS_SCHEMA = "tajweed-v3-hints-1"
HINTS_VERSION_STR = "v3-hints-1"
NORMALIZATION_VERSION = "v3-norm-1"
RULE_SET_VERSION = "3.0.0"
PACK_ID = "hafs"

# Pinned v2 Hafs source (build_hafs_packs.py / data/hafs/MANIFEST.json).
EXPECTED_PLAIN_QURAN_SHA256 = (
    "98986631e8072e79085d00398c36c251fc554798ede668b9e0110d55af1ed592"
)
EXPECTED_GZ_QURAN_SHA256 = (
    "63c57bd74fa44814d8872ed4445ecabb923a02cbb90e46ba342a8766ead38b94"
)
EXPECTED_SURAHS = 114
EXPECTED_AYAHS = 6236
SOURCE_VERSION = "wasl-4"
TEXT_SOURCE = "tanzil-hafs-wasl-4"

TATWEEL = "ـ"
_MARKERS_STRIP = frozenset("ۭۢ")
_MARKERS_ALIAS = {"ۧ": "ۦ", "ۨ": "ن"}
# Markers extracted into typed hints (stripped from effective text).
_MARKER_IMALA = "۪"
_MARKER_ISHMAM = "۫"
_MARKER_TWO_HAMZA = "۬"
_MARKER_SMALL_SEEN = "ۣ"
_SMALL_SEEN_SIND = "ۜ"  # intra-word small-seen marker (U+06DC)

# Expected hint totals for the pinned Hafs corpus (audit guard).
EXPECTED_HINT_COUNTS = {
    "imala": 1,
    "ishmam": 1,
    "small_seen": 3,
    "two_hamza": 1,
}
# Expected word merges from stripping tatweel (H-01): 811 whitespace tokens
# carrying 812 tatweel chars in 741 ayat.
EXPECTED_WORD_SPLITS_REMOVED = 812


class HafsPackBuildError(ValueError):
    """Raised when the Hafs source text fails normalization/audit checks."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gzip_bytes(data: bytes) -> bytes:
    """Deterministic gzip (mtime=0, compresslevel 9)."""
    return gzip.compress(data, compresslevel=9, mtime=0)


def canonical_json_bytes(obj: Any) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# Source loading (pinned)
# ---------------------------------------------------------------------------
def load_hafs_source(src: Optional[Path] = None) -> Tuple[dict, Dict[str, Any]]:
    """Load the pinned raw Hafs Quran mapping and source metadata.

    Accepts a plain ``quran.json`` or gzip ``quran.json.gz``.  Both the
    compressed and decompressed sha256 are verified.
    """
    path = Path(src) if src is not None else (
        DEFAULT_PLAIN_SRC if DEFAULT_PLAIN_SRC.exists() else DEFAULT_GZ_SRC
    )
    if not path.exists():
        raise HafsPackBuildError(
            f"Missing Hafs source text: {path} "
            "(expected data/quran.json or data/hafs/quran.json.gz)"
        )
    raw_bytes = path.read_bytes()
    gz_sha: Optional[str] = None
    if path.suffix == ".gz" or raw_bytes[:2] == b"\x1f\x8b":
        gz_sha = _sha256(raw_bytes)
        if gz_sha != EXPECTED_GZ_QURAN_SHA256:
            raise HafsPackBuildError(
                f"Hafs source gz sha256 mismatch for {path}: "
                f"{gz_sha} != {EXPECTED_GZ_QURAN_SHA256}"
            )
        plain_bytes = gzip.decompress(raw_bytes)
    else:
        plain_bytes = raw_bytes
    plain_sha = _sha256(plain_bytes)
    if plain_sha != EXPECTED_PLAIN_QURAN_SHA256:
        raise HafsPackBuildError(
            f"Hafs source plain sha256 mismatch for {path}: "
            f"{plain_sha} != {EXPECTED_PLAIN_QURAN_SHA256}"
        )
    try:
        quran = json.loads(plain_bytes.decode("utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        raise HafsPackBuildError(f"Cannot parse Hafs source JSON: {exc}") from exc
    if not isinstance(quran, dict) or len(quran) != EXPECTED_SURAHS:
        raise HafsPackBuildError(
            f"Hafs source must contain {EXPECTED_SURAHS} surahs, got "
            f"{len(quran) if isinstance(quran, dict) else type(quran).__name__}"
        )
    meta = {
        "text_source": TEXT_SOURCE,
        "source_version": SOURCE_VERSION,
        "provider": "Tanzil (Hafs ʿan ʿĀṣim, Uthmani)",
        "plain_quran_sha256": plain_sha,
        "gzip_quran_sha256": gz_sha,
        "license": "see data/riwayat/NOTICE.md",
    }
    return quran, meta


# ---------------------------------------------------------------------------
# Normalization + marker extraction
# ---------------------------------------------------------------------------
def normalize_ayah(build: str) -> Tuple[str, List[Tuple[str, int, Dict[str, Any]]], Dict[str, int]]:
    """Normalize one raw Hafs ayah to ``v3-norm-1``.

    Returns ``(normalized_text, marker_events, marker_counts)`` where
    ``marker_events`` is a list of ``(kind, word_idx, extra)`` in letter-
    ordinal terms and ``marker_counts`` counts the raw markers consumed.
    """
    norm_tokens: List[str] = []
    events: List[Tuple[str, int, Dict[str, Any]]] = []
    marker_counts: Counter = Counter()
    word_i = -1
    for raw_tok in build.split(" "):
        has_letter = any(
            (ch in CANONICAL_LETTERS) or ch == "آ" or ch in _MARKERS_ALIAS
            for ch in raw_tok
        )
        if has_letter:
            word_i += 1
        letters_before = 0
        out: List[str] = []
        pending: List[Tuple[str, int]] = []
        for ch in raw_tok:
            if ch == TATWEEL:
                marker_counts[TATWEEL] += 1
                continue
            if ch in _MARKERS_STRIP:
                marker_counts[ch] += 1
                continue
            if ch in _MARKERS_ALIAS:
                marker_counts[ch] += 1
                out.append(_MARKERS_ALIAS[ch])
                letters_before += 1
                continue
            if ch == _MARKER_IMALA:
                marker_counts[ch] += 1
                if not has_letter:
                    raise HafsPackBuildError(
                        f"imala marker outside a word in token {raw_tok!r}"
                    )
                pending.append(("imala", letters_before))
                continue
            if ch == _MARKER_ISHMAM:
                marker_counts[ch] += 1
                if not has_letter:
                    raise HafsPackBuildError(
                        f"ishmam marker outside a word in token {raw_tok!r}"
                    )
                pending.append(("ishmam", letters_before))
                continue
            if ch == _MARKER_TWO_HAMZA:
                marker_counts[ch] += 1
                if not has_letter:
                    raise HafsPackBuildError(
                        f"two-hamza marker outside a word in token {raw_tok!r}"
                    )
                pending.append(("two_hamza", letters_before))
                continue
            if ch == _MARKER_SMALL_SEEN:
                marker_counts[ch] += 1
                if not has_letter:
                    raise HafsPackBuildError(
                        f"small-seen marker outside a word in token {raw_tok!r}"
                    )
                pending.append(("small_seen_marker", letters_before))
                continue
            if ch == _SMALL_SEEN_SIND:
                if has_letter:
                    # Intra-word small-sīn marker (2:245, 7:69): not a pause.
                    marker_counts[ch] += 1
                    pending.append(("small_seen_sakt", letters_before))
                    continue
                marker_counts[ch] += 1
                out.append(ch)  # word-final/standalone sakt pause glyph kept
                continue
            if ch == "آ":
                out.append("ا")
                out.append("ٓ")
                letters_before += 1
                continue
            if ch in CANONICAL_LETTERS:
                letters_before += 1
            out.append(ch)
        norm_tok = "".join(out)
        for kind, anchor in pending:
            events.append((kind, word_i, {"letters_before": anchor}))
        norm_tokens.append(norm_tok)
    return " ".join(norm_tokens), events, dict(sorted(marker_counts.items()))


def _tail_after_anchor(text: str) -> str:  # pragma: no cover - diagnostic helper
    return text


def build_ayah_hints(
    text: str,
    events: Sequence[Tuple[str, int, Dict[str, Any]]],
    *,
    ctx: str,
) -> Tuple[Dict[str, Any], List[str]]:
    """Convert raw marker events into a ``tajweed-v3-hints-1`` document.

    Uses the kernel tokenizer to map letter ordinals to filtered token
    indices and validates index ranges and expected anchor letters.
    """
    stream = parse_canonical(text)
    letters = [t.letter for t in stream.tokens]
    n_letters = len(stream.tokens)
    words = stream.words
    records: List[Dict[str, Any]] = []

    def _word_range(wi: int) -> List[int]:
        if wi < 0 or wi >= len(words):
            raise HafsPackBuildError(
                f"{ctx}: marker word index {wi} out of range ({len(words)} words)"
            )
        return list(words[wi])

    def _word_positions(wi: int) -> List[int]:
        """Return filtered token indices of word ``wi`` (letters only)."""
        return _word_range(wi)

    for kind, wi, info in events:
        idxs = _word_positions(wi)
        before = int(info.get("letters_before", 0))

        if kind == "imala":
            # Carrier = dagger alif in the same word (single-carrier model,
            # D-8/H-12); fall back to the preceding letter if none exists.
            carrier = None
            for pos, ti in enumerate(idxs):
                if pos >= 0 and letters[ti] == "ٰ":
                    carrier = ti
                    break
            if carrier is None:
                carrier = idxs[before - 1] if before > 0 else idxs[0]
            if letters[carrier] != "ٰ":
                raise HafsPackBuildError(
                    f"{ctx}: imala carrier expected 'ٰ', got {letters[carrier]!r} "
                    f"(word {''.join(letters[i] for i in idxs)!r})"
                )
            records.append(
                {
                    "kind": "imala",
                    "letter_index": carrier,
                    "letter": letters[carrier],
                    "imala_kind": "kubra",
                    "carrier": True,
                    "r_imala": True,
                }
            )
            continue

        if kind == "ishmam":
            target_pos = before
            if target_pos >= len(idxs):
                raise HafsPackBuildError(
                    f"{ctx}: ishmam marker has no following letter "
                    f"(word {''.join(letters[i] for i in idxs)!r})"
                )
            target = idxs[target_pos]
            if letters[target] != "ن":
                raise HafsPackBuildError(
                    f"{ctx}: ishmam 12:11 target expected 'ن', got "
                    f"{letters[target]!r}"
                )
            records.append(
                {
                    "kind": "ishmam",
                    "letter_index": target,
                    "letter": letters[target],
                    "ishmam_kind": "word_12_11",
                }
            )
            continue

        if kind == "two_hamza":
            if before < 2:
                raise HafsPackBuildError(
                    f"{ctx}: two-hamza marker lacks two preceding letters "
                    f"(word {''.join(letters[i] for i in idxs)!r})"
                )
            first = idxs[before - 2]
            second = idxs[before - 1]
            if letters[first] != "ء" or letters[second] != "ا":
                raise HafsPackBuildError(
                    f"{ctx}: two-hamza 41:44 anchors expected 'ء' + 'ا', got "
                    f"{letters[first]!r} + {letters[second]!r}"
                )
            records.append(
                {
                    "kind": "two_hamza",
                    "letter_index": second,
                    "letter": letters[second],
                    "first": first,
                    "second": second,
                    "face": "tashil",
                    "idkhal": False,
                    "carrier": None,
                    "madd_rule": None,
                    "madd_count": None,
                }
            )
            continue

        if kind in ("small_seen_marker", "small_seen_sakt"):
            if before < 1:
                raise HafsPackBuildError(
                    f"{ctx}: small-seen marker lacks a preceding letter "
                    f"(word {''.join(letters[i] for i in idxs)!r})"
                )
            target = idxs[before - 1]
            if letters[target] != "ص":
                raise HafsPackBuildError(
                    f"{ctx}: small-seen target expected 'ص', got "
                    f"{letters[target]!r} "
                    f"(word {''.join(letters[i] for i in idxs)!r})"
                )
            if kind == "small_seen_marker":
                # 52:37 ٱلْمُصَۣيْطِرُونَ — ṣād default, optional sīn.
                default_face, alt_face = "sad", "sin"
            else:
                # 2:245 وَيَبْصُۜطُ / 7:69 بَصْۜطَةً — sīn default, optional ṣād.
                default_face, alt_face = "sin", "sad"
            records.append(
                {
                    "kind": "small_seen",
                    "letter_index": target,
                    "letter": letters[target],
                    "default_face": default_face,
                    "alt_face": alt_face,
                }
            )
            continue

        raise HafsPackBuildError(f"{ctx}: unknown marker event kind {kind!r}")

    records.sort(
        key=lambda r: (
            int(r["letter_index"]),
            str(r["kind"]),
            json.dumps(r, ensure_ascii=False, sort_keys=True),
        )
    )
    hints_doc = {"version": HINTS_VERSION_STR, "records": records}

    # Validate against the hints schema contract (range, kinds, offsets).
    errors = validate_hints(hints_doc, n_letters=n_letters, layout=LAYOUT_V3)
    if errors:
        raise HafsPackBuildError(f"{ctx}: invalid hints: {'; '.join(errors)}")
    for rec in records:
        li = int(rec["letter_index"])
        if not (0 <= li < n_letters):
            raise HafsPackBuildError(f"{ctx}: hint index {li} out of range")
        if letters[li] != rec.get("letter"):
            raise HafsPackBuildError(
                f"{ctx}: hint letter mismatch at {li}: {rec.get('letter')!r} != "
                f"{letters[li]!r}"
            )
    return hints_doc, letters


# ---------------------------------------------------------------------------
# Corpus audit helpers
# ---------------------------------------------------------------------------
def _legacy_tatweel_splits(raw: str) -> Tuple[int, int]:
    """Return (tatweel_tokens, splits_removed) for one raw ayah.

    A tatweel inside a whitespace token that has letters on both sides would
    have split the legacy tokenizer's word (H-01).
    """
    tatweel_tokens = 0
    splits = 0
    for tok in raw.split(" "):
        if TATWEEL not in tok:
            continue
        if any(ch in CANONICAL_LETTERS or ch in _MARKERS_ALIAS for ch in tok):
            tatweel_tokens += 1
            for i, ch in enumerate(tok):
                if ch != TATWEEL:
                    continue
                has_left = any(
                    c in CANONICAL_LETTERS or c in _MARKERS_ALIAS
                    for c in tok[:i]
                )
                has_right = any(
                    c in CANONICAL_LETTERS or c in _MARKERS_ALIAS
                    for c in tok[i + 1:]
                )
                if has_left and has_right:
                    splits += 1
    return tatweel_tokens, splits


def _next_pronounced_letter(
    toks: Sequence[Any],
    words: Sequence[Sequence[int]],
    ayah_tokens: List[Any],
    idx: int,
):
    """Approximate selector ``next_pronounced`` (architecture §3.3).

    Skips tanwīn seats and carrier seats marked ``is_silent_seat``; pause
    glyphs are not tokens.  Crosses the āyah boundary into ``ayah_tokens``
    when provided.
    """
    j = idx + 1
    while j < len(toks):
        t = toks[j]
        if t.is_tanwin_seat or t.is_silent_seat:
            j += 1
            continue
        return t
    if ayah_tokens:
        for t in ayah_tokens:
            if t.is_tanwin_seat or t.is_silent_seat:
                continue
            return t
    return None


def compute_audit(
    quran_tags: Sequence[Tuple[int, int, str, str, Any, Any, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Aggregate deterministic corpus audit counts."""
    pause_counts: Counter = Counter()
    hint_counts: Counter = Counter()
    marker_counts: Counter = Counter()
    circle_letters: Counter = Counter()
    sila_sughra = 0
    sila_kubra = 0
    sila_total = 0
    wasl_total = 0
    wasl_ayah_initial = 0
    seat_pairs_bare = 0
    seat_pairs_moved = 0
    tanwin_seats = 0
    total_letters = 0
    total_words = 0
    ayahs_with_tatweel = 0
    tatweel_tokens = 0
    word_splits_removed = 0

    # Build a per-surah next-ayah lookup so surah-end stays out of scope.
    by_surah: Dict[int, Dict[int, Any]] = {}
    for (sura, ayah, raw, text, stream, hints, _audit) in quran_tags:
        by_surah.setdefault(sura, {})[ayah] = stream

    for sura, ayah, raw, text, stream, hints, ayah_audit in quran_tags:
        total_letters += len(stream.tokens)
        total_words += len(stream.words)
        for tok in stream.tokens:
            pause_counts[int(tok.pause_category)] += 1
            if tok.is_silent_circle:
                circle_letters[tok.letter] += 1
            if tok.is_tanwin_seat:
                tanwin_seats += 1
            if tok.letter == "ٱ":
                wasl_total += 1
                if tok.idx == 0:
                    wasl_ayah_initial += 1
        # Seat pairs (H-12): ى/ي immediately before ٰ in the same word.
        for wi, idxs in enumerate(stream.words):
            for k in range(len(idxs) - 1):
                a = stream.tokens[idxs[k]]
                b = stream.tokens[idxs[k + 1]]
                if a.letter in ("ى", "ي") and b.letter == "ٰ":
                    if a.base_haraka is None and not a.shadda:
                        seat_pairs_bare += 1
                    else:
                        seat_pairs_moved += 1
        for rec in hints.get("records", []):
            hint_counts[str(rec["kind"])] += 1
        for marker, count in (ayah_audit.get("marker_counts") or {}).items():
            marker_counts[marker] += int(count)
        if ayah_audit.get("has_tatweel"):
            ayahs_with_tatweel += 1
        tatweel_tokens += int(ayah_audit.get("tatweel_tokens", 0))
        word_splits_removed += int(ayah_audit.get("word_splits_removed", 0))
        # Ṣila glyphs after hāʾ (H-02) and their next-pronounced context.
        next_stream = None
        next_ayah = ayah + 1
        if next_ayah in by_surah.get(sura, {}):
            next_stream = by_surah[sura][next_ayah]
        next_first = None
        if next_stream is not None and next_stream.tokens:
            for t in next_stream.tokens:
                if t.is_tanwin_seat or t.is_silent_seat:
                    continue
                next_first = t
                break
        toks = stream.tokens
        for i, tok in enumerate(toks):
            if tok.letter not in ("ۥ", "ۦ"):
                continue
            if i == 0 or toks[i - 1].letter != "ه":
                continue
            if toks[i - 1].word_idx != tok.word_idx:
                continue
            # True hāʾ-ṣila glyphs are word-final; non-final ۥ/ۦ after ه are
            # orthographic small yāʾ/wāw spellings (e.g. إِبْرَٰهِۦمَ, 15 cases).
            if tok.pos_in_word != tok.word_len - 1:
                continue
            sila_total += 1
            nxt = _next_pronounced_letter(toks, stream.words, [], i)
            if nxt is None:
                nxt = next_first
            if nxt is not None and nxt.letter in HAMZA_QAT:
                sila_kubra += 1
            else:
                sila_sughra += 1

    return {
        "ayah_count": len(quran_tags),
        "sura_count": EXPECTED_SURAHS,
        "total_letters": total_letters,
        "total_words": total_words,
        "word_splits_removed": word_splits_removed,
        "tatweel_tokens": tatweel_tokens,
        "ayat_with_tatweel": ayahs_with_tatweel,
        "hint_counts": dict(sorted(hint_counts.items())),
        "marker_counts": {f"U+{ord(k):04X}": int(v) for k, v in sorted(marker_counts.items())},
        "pause_category_counts": {
            str(k): int(v) for k, v in sorted(pause_counts.items())
        },
        "wasl_count": wasl_total,
        "wasl_ayah_initial": wasl_ayah_initial,
        "silent_circle_letters": int(sum(circle_letters.values())),
        "silent_circle_by_letter": {
            k: int(v) for k, v in sorted(circle_letters.items())
        },
        "sila_glyphs_after_ha": sila_total,
        "sila_sughra_contexts": sila_sughra,
        "sila_kubra_contexts": sila_kubra,
        "seat_pairs_bare": seat_pairs_bare,
        "seat_pairs_moved": seat_pairs_moved,
        "tanwin_seats": tanwin_seats,
    }


# ---------------------------------------------------------------------------
# Pack build
# ---------------------------------------------------------------------------
def build_pack_from_source(
    quran: Mapping[str, Mapping[str, str]], source_meta: Mapping[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build the ``tajweed-v3-pack-1`` Hafs document + audit report."""
    surahs_out: Dict[str, Any] = {}
    audit_rows: List[
        Tuple[int, int, str, str, Any, Dict[str, Any], Dict[str, Any]]
    ] = []
    total_ayahs = 0
    hints_total = 0

    for sk in sorted(quran.keys(), key=lambda s: int(s)):
        sura_data = quran[sk]
        nums = sorted(int(a) for a in sura_data.keys())
        if nums != list(range(1, len(nums) + 1)):
            raise HafsPackBuildError(
                f"hafs sura {sk}: ayah numbers are not contiguous 1..N"
            )
        ayahs_out: Dict[str, Any] = {}
        for ak in sorted(sura_data.keys(), key=lambda a: int(a)):
            raw = str(sura_data[ak])
            ctx = f"hafs {sk}:{ak}"
            if not raw:
                raise HafsPackBuildError(f"{ctx}: empty raw ayah text")
            text, events, marker_counts = normalize_ayah(raw)
            # Canonical charset audit.
            for i, ch in enumerate(text):
                if ch not in CANONICAL_ALLOWED:
                    raise HafsPackBuildError(
                        f"{ctx}: non-canonical char U+{ord(ch):04X} {ch!r} at {i}"
                    )
            if any(ch in FORBIDDEN_IN_CANONICAL for ch in text):
                raise HafsPackBuildError(f"{ctx}: forbidden marker/tatweel remained")
            stream = parse_canonical(text)
            if stream.warnings:
                raise HafsPackBuildError(
                    f"{ctx}: kernel tokenizer warnings: {stream.warnings[:3]}"
                )
            n_letters = len(stream.tokens)
            filtered = list(strip_marks(text))
            if len(filtered) != n_letters:
                raise HafsPackBuildError(
                    f"{ctx}: filtered letter count mismatch ({len(filtered)} != {n_letters})"
                )
            hints_doc, letters = build_ayah_hints(text, events, ctx=ctx)
            if letters != filtered:
                raise HafsPackBuildError(f"{ctx}: token letters != strip_marks(text)")
            ta_tokens, ta_splits = _legacy_tatweel_splits(raw)
            ayah_audit = {
                "marker_counts": marker_counts,
                "has_tatweel": TATWEEL in raw,
                "tatweel_tokens": ta_tokens,
                "word_splits_removed": ta_splits,
            }
            audit_rows.append(
                (int(sk), int(ak), raw, text, stream, hints_doc, ayah_audit)
            )
            ayahs_out[str(int(ak))] = {
                "text": text,
                "hafs_ayahs": [int(ak)],
                "hints": hints_doc,
            }
            hints_total += len(hints_doc["records"])
            total_ayahs += 1
        surahs_out[str(int(sk))] = {
            "ayah_count": len(ayahs_out),
            "ayahs": ayahs_out,
        }

    if total_ayahs != EXPECTED_AYAHS:
        raise HafsPackBuildError(
            f"hafs pack ayah_count {total_ayahs} != expected {EXPECTED_AYAHS}"
        )

    counts = compute_audit(audit_rows)
    # Pinned audit guards.
    if counts["hint_counts"] != dict(sorted(EXPECTED_HINT_COUNTS.items())):
        raise HafsPackBuildError(
            f"hafs hint counts {counts['hint_counts']} != expected "
            f"{dict(sorted(EXPECTED_HINT_COUNTS.items()))}"
        )
    if counts["word_splits_removed"] != EXPECTED_WORD_SPLITS_REMOVED:
        raise HafsPackBuildError(
            f"hafs word splits removed {counts['word_splits_removed']} != expected "
            f"{EXPECTED_WORD_SPLITS_REMOVED}"
        )
    if counts["wasl_count"] != 13819:
        raise HafsPackBuildError(
            f"hafs wasl count {counts['wasl_count']} != expected 13819"
        )
    if counts["silent_circle_letters"] != 3988:
        raise HafsPackBuildError(
            f"hafs silent-circle letter count {counts['silent_circle_letters']} != 3988"
        )

    pack = {
        "schema": PACK_SCHEMA,
        "id": PACK_ID,
        "rule_set_version": RULE_SET_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "hints_version": HINTS_VERSION_STR,
        "ayah_count": total_ayahs,
        "sura_count": len(surahs_out),
        "basmala_in_ayah": True,
        "source": dict(source_meta),
        "counts": counts,
        "surahs": surahs_out,
    }
    audit = {
        "id": PACK_ID,
        "schema": PACK_SCHEMA,
        "ayah_count": total_ayahs,
        "sura_count": len(surahs_out),
        "hint_records": hints_total,
        **counts,
    }
    return pack, audit


def build_v3_hafs_pack(
    src: Optional[Path] = None,
    out_path: Optional[Path] = None,
    *,
    check: bool = False,
) -> Dict[str, Any]:
    """Build (or check) ``data/engine/text/hafs.json.gz``; return a report dict."""
    quran, source_meta = load_hafs_source(src)
    pack, audit = build_pack_from_source(quran, source_meta)
    data = canonical_json_bytes(pack)
    gz = gzip_bytes(data)
    target = Path(out_path) if out_path is not None else DEFAULT_OUT_PATH
    report: Dict[str, Any] = {
        "schema": "tajweed-v3-hafs-build-report/1",
        "id": PACK_ID,
        "path": str(target),
        "json_sha256": _sha256(data),
        "gz_sha256": _sha256(gz),
        "json_bytes": len(data),
        "gz_bytes": len(gz),
        "audit": audit,
    }
    if check:
        if not target.exists():
            report["ok"] = False
            report["diffs"] = [f"missing {target}"]
        else:
            committed = target.read_bytes()
            if committed == gz:
                report["ok"] = True
                report["diffs"] = []
            else:
                report["ok"] = False
                report["diffs"] = [
                    f"bytes differ on rebuild: {target} "
                    f"(committed sha256={_sha256(committed)}, rebuilt sha256={_sha256(gz)})"
                ]
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(gz)
        report["ok"] = True
        report["diffs"] = []
    return report


# Alias matching the architecture module description.
build_hafs_pack = build_v3_hafs_pack


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build v3 Hafs effective-text pack")
    parser.add_argument(
        "--src",
        default=None,
        help="raw Hafs quran.json or quran.json.gz (default: packaged data source)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="output directory for hafs.json.gz",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="explicit output path (overrides --out-dir)",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", action="store_true", help="print report JSON")
    args = parser.parse_args(argv)
    out_path = Path(args.out) if args.out else Path(args.out_dir) / "hafs.json.gz"
    src = Path(args.src) if args.src else None
    report = build_v3_hafs_pack(src, out_path, check=args.check)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.check:
        if not report.get("ok"):
            for diff in report.get("diffs", []):
                print(f"ERROR: {diff}", file=sys.stderr)
            return 1
        print(
            f"v3 Hafs pack up to date: {report['gz_bytes']}B "
            f"(json={report['json_bytes']}B, sha256={report['gz_sha256']})"
        )
        return 0
    audit = report["audit"]
    print(
        f"Wrote v3 Hafs pack: {report['path']} "
        f"({report['gz_bytes']}B gz, {audit['ayah_count']} ayahs, "
        f"{audit['total_words']} words, {audit['total_letters']} letters, "
        f"{audit['hint_records']} hints)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
