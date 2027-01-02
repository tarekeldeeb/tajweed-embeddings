"""Tajwīd rule spans, pause encoding, and helpers."""
# pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments,too-many-locals,duplicate-code
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


class TajweedRulesEmbedder:
    """Rule spans, pause categories, and helpers."""

    # Span rules emitted by rules_gen. Fixed so the embedding layout does not
    # depend on which rules occur in the data (e.g. madd_246 is a waqf-only
    # rule: it never appears in the waṣl spans, only in stop variants).
    SPAN_RULE_NAMES = (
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
        "iqlab",
        "lam_shamsiyyah",
        "madd_2",
        "madd_246",
        "madd_6",
        "madd_munfasil",
        "madd_muttasil",
        "qalqalah",
        "silent",
    )

    def __init__(
        self,
        rules: List[Dict],
        marker_rule_map: Dict[str, str],
        char_aliases: Dict[str, str],
        letters: List[str],
        diacritic_chars: set[str],
        marker_chars: set[str],
        pause_chars: set[str],
    ):
        self.char_aliases = char_aliases
        self.letters = set(letters)
        self.diacritic_chars = diacritic_chars
        self.marker_chars = marker_chars
        self.pause_chars = pause_chars

        rule_names_set = set(self.SPAN_RULE_NAMES)
        for entry in rules:
            anns = entry.get("annotations", [])
            for ann in anns:
                rn = ann.get("rule")
                if rn:
                    rule_names_set.add(rn)
        rule_names_set.update(marker_rule_map.values())
        self.rule_names: List[str] = sorted(rule_names_set)
        self.n_rules: int = len(self.rule_names)
        self.rule_to_index: Dict[str, int] = {
            name: i for i, name in enumerate(self.rule_names)
        }

        self.rules_index: Dict[Tuple[str, str], List[Dict]] = {}
        for entry in rules:
            sura = str(entry.get("surah") or entry.get("sura"))
            ayah = str(entry.get("ayah"))
            key = (sura, ayah)
            anns = entry.get("annotations", [])
            if not isinstance(anns, list):
                continue
            self.rules_index.setdefault(key, []).extend(anns)

        # Pause slice: 3-bit code for stop categories
        self.n_pause: int = 3
        self.pause_categories: Dict[int, str] = {
            0: "do_not_stop",
            1: "word_boundary_emergency",
            2: "seli",
            3: "jaiz",
            4: "taanoq",
            5: "qeli_or_ayah_end",
            6: "sakta",
            7: "lazem",
        }
        self.pause_category_symbol: Dict[int, str] = {
            0: "-",
            1: "!",
            2: "↦",
            3: "≈",
            4: "⋀",
            5: "⏹",
            6: "˽",
            7: "⛔",
        }
        self.pause_char_category: Dict[str, int] = {
            "ۖ": 2,  # Seli (continue preferred)
            "ۗ": 5,  # Qeli (stop preferred)
            "ۚ": 3,  # Jaiz (optional)
            "ۛ": 4,  # Taanoq (paired dots)
            "ۘ": 7,  # Lazem (mandatory)
            "ۜ": 6,  # Sakta (brief mandatory pause)
            "ۙ": 0,  # Mamnoo (do not stop)
        }
        # Default pause (inside a word): do not stop.
        self.pause_default: np.ndarray = self.encode_pause_bits(0)
        # Word boundary / emergency stop when no explicit pause mark is present.
        self.word_boundary_pause: np.ndarray = self.encode_pause_bits(1)

    # ------------------------------------------------------------------
    def encode_pause_bits(self, category: int) -> np.ndarray:
        """Encode pause category (0-7) into 3-bit binary vector."""
        category = max(0, min(7, int(category)))
        return np.array(
            [(category >> 0) & 1, (category >> 1) & 1, (category >> 2) & 1],
            dtype=float,
        )

    def pause_vector(self, ch: str) -> np.ndarray:
        """Return pause slice 3-bit code for a pause glyph."""
        category = self.pause_char_category.get(ch, 0)
        return self.encode_pause_bits(category)

    # ------------------------------------------------------------------
    def apply_rule_spans(self, sura, ayah, chars: List[str]) -> List[np.ndarray]:
        """Rule flags only (see apply_rule_spans_ex for cross-word info)."""
        flags, _, _ = self.apply_rule_spans_ex(sura, ayah, chars)
        return flags

    def apply_rule_spans_ex(
        self,
        sura,
        ayah,
        chars: List[str],
        source_text: Optional[str] = None,
        next_ayah_first_letter: Optional[str] = None,
    ) -> Tuple[List[np.ndarray], Dict[int, set], Dict[int, set]]:
        """
        Returns rule flags aligned to the filtered character sequence (letters only),
        plus cross-word rule maps for secondary (waqf/ibtidāʾ) variants:

        - cross_stop:  filtered idx → rule indices set by spans that continue into a
          FOLLOWING word (dropped when the reciter stops on this word).
        - cross_start: filtered idx → rule indices set by spans that began in a
          PREVIOUS word (dropped when the reciter starts at this word).
        """
        norm_len = len(chars)

        # First pass: map normalized text indices → filtered indices, and
        # assign a word id to every filtered letter.
        norm_to_filtered: List[int] = [-1] * norm_len
        word_ids: List[int] = []
        filtered_len = 0
        wid = 0
        emitted_in_word = 0
        for i, ch in enumerate(chars):
            norm_ch = self.char_aliases.get(ch, ch)
            if norm_ch == "آ":
                # Match TajweedEmbedder behavior: treat alif maddah as a
                # regular alif for indexing, so rule flags stay aligned
                # with the embedding sequence.
                norm_ch = "ا"
            if norm_ch in self.letters:
                norm_to_filtered[i] = filtered_len
                word_ids.append(wid)
                filtered_len += 1
                emitted_in_word += 1
            elif i > 0 and (
                norm_ch in self.diacritic_chars
                or norm_ch in self.marker_chars
                or norm_ch in self.pause_chars
            ):
                norm_to_filtered[i] = norm_to_filtered[i - 1]
            else:
                if emitted_in_word:
                    wid += 1
                    emitted_in_word = 0

        # Build a mapping for the original classifier indices (which were produced
        # over the raw source text). When ``source_text`` is given, account for
        # tatweel removal (H-01: tatweel never splits a word and emits no token)
        # and for collapsing decomposed "آ" into "آ" (two codepoints → one).
        # Otherwise keep the frozen v2.2.1 behaviour (each "آ" duplicated).
        if source_text is not None:
            orig_to_norm: List[int] = []
            out_idx = 0
            src = source_text or ""
            k = 0
            src_len = len(src)
            while k < src_len:
                s_ch = src[k]
                if s_ch == "\u0640":  # tatweel stripped from chars
                    orig_to_norm.append(-1)
                    k += 1
                    continue
                if s_ch == "\u0627" and k + 1 < src_len and src[k + 1] == "\u0653":
                    # decomposed alif + maddah collapsed to one "آ"
                    orig_to_norm.append(out_idx)
                    orig_to_norm.append(out_idx)
                    out_idx += 1
                    k += 2
                    continue
                orig_to_norm.append(out_idx)
                out_idx += 1
                k += 1
            if out_idx != norm_len:
                # Fall back to the frozen mapping if normalization differed.
                orig_to_norm = []
                for norm_idx, ch in enumerate(chars):
                    orig_to_norm.append(norm_idx)
                    if ch == "آ":
                        orig_to_norm.append(norm_idx)
        else:
            orig_to_norm = []
            for norm_idx, ch in enumerate(chars):
                orig_to_norm.append(norm_idx)
                if ch == "آ":
                    orig_to_norm.append(norm_idx)

        raw_to_filtered: List[int] = [
            norm_to_filtered[norm_idx] if 0 <= norm_idx < norm_len else -1
            for norm_idx in orig_to_norm
        ]
        raw_len = len(raw_to_filtered)

        flags = [np.zeros(self.n_rules, dtype=float) for _ in range(filtered_len)]
        cross_stop: Dict[int, set] = {}
        cross_start: Dict[int, set] = {}

        if self.n_rules == 0 or filtered_len == 0:
            return flags, cross_stop, cross_start

        key = (str(sura), str(ayah))
        anns = self.rules_index.get(key, [])

        for ann in anns:
            rule_name = ann.get("rule")
            if rule_name not in self.rule_to_index:
                continue
            idx_rule = self.rule_to_index[rule_name]

            start = int(ann.get("start", 0))
            end = int(ann.get("end", 0))

            start = max(0, start)
            end = min(raw_len, end)

            covered: List[int] = []
            for raw_idx in range(start, end):
                f_idx = raw_to_filtered[raw_idx]
                if f_idx < 0 or f_idx >= filtered_len:
                    continue
                flags[f_idx][idx_rule] = 1.0
                if not covered or covered[-1] != f_idx:
                    covered.append(f_idx)

            # Spans straddling an āyah boundary: "continues" into the next
            # āyah (dropped at a stop here), "continued" from the previous one
            # (dropped when starting here).
            if ann.get("continues"):
                for f_idx in covered:
                    cross_stop.setdefault(f_idx, set()).add(idx_rule)
            if ann.get("continued"):
                for f_idx in covered:
                    cross_start.setdefault(f_idx, set()).add(idx_rule)

            # Spans straddling a word boundary feed the secondary variants.
            if covered:
                wmin = word_ids[covered[0]]
                wmax = word_ids[covered[-1]]
                if wmin != wmax:
                    for f_idx in covered:
                        if word_ids[f_idx] < wmax:
                            cross_stop.setdefault(f_idx, set()).add(idx_rule)
                        if word_ids[f_idx] > wmin:
                            cross_start.setdefault(f_idx, set()).add(idx_rule)

        # H-13: fallback silent for a bare long vowel (ا/ى/ي/ٰ) whose next
        # pronounced letter is hamzat wasl, across spaces, pause glyphs and
        # the ayah boundary (next_ayah_first_letter).
        silent_idx = self.rule_to_index.get("silent")
        if silent_idx is not None:
            for i, ch in enumerate(chars):
                if ch not in {"ا", "ى", "ي", "ٰ"}:
                    continue
                j = i + 1
                bare = True
                while j < norm_len and chars[j] in self.diacritic_chars:
                    bare = False
                    j += 1
                if not bare:
                    continue
                while j < norm_len and (
                    chars[j].isspace()
                    or chars[j] in self.pause_chars
                    or chars[j] in self.marker_chars
                ):
                    j += 1
                is_wasl = False
                if j < norm_len:
                    is_wasl = chars[j] == "ٱ"
                elif next_ayah_first_letter == "ٱ":
                    is_wasl = True
                if is_wasl:
                    f_idx_norm = norm_to_filtered[i]
                    if 0 <= f_idx_norm < filtered_len:
                        flags[f_idx_norm][silent_idx] = 1.0

        return flags, cross_stop, cross_start
