"""Profile-driven contextual ṣifāt edits for extended-layout riwayat.

Hafs keeps the legacy :class:`~tajweed_embeddings.embedder.sifat_editor.SifatEditor`
untouched. For all non-Hafs riwayat this wrapper delegates to the legacy editor
(rāʾ standard rules, lām of the Divine Name, istiʿlāʾ interaction) and adds the
Warsh rāʾ tarqīq and lām taghlīẓ rules from the loaded profile.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .engine import _key as _lexical_key


def _stem_key(key: str) -> str:
    """Consonantal skeleton for robust lexical exception matching.

    Dagger alif, long-vowel letters and small silah glyphs are dropped so
    Uthmani spellings (إِبْرَٰهِـۧمَ) match profile words (إِبْرَاهِيم).
    """
    out = []
    for ch in key:
        if ch in ("ا", "أ", "إ", "آ", "ٱ", "ى", "ي", "و", "ٰ", "ۥ", "ۦ"):
            continue
        out.append(ch)
    return "".join(out)


class RiwayahSifatEditor:
    """Contextual sifat editor with profile extras (Warsh rāʾ / lām)."""

    ISTI_LA_BIT = 3

    def __init__(self, base_editor, haraka_helper, isti_la_letters, profile):
        self.base = base_editor
        self.haraka_helper = haraka_helper
        self.isti_la_letters = set(isti_la_letters)
        self.profile = profile or {}
        self.features = self.profile.get("features", {})
        self._ra = self.features.get("ra_tarqiq", {}) or {}
        self._lam = self.features.get("lam_taghliz", {}) or {}
        self._ra_enabled = bool(self._ra.get("enabled"))
        self._lam_enabled = bool(self._lam.get("enabled"))
        self._ra_exceptions = {
            _stem_key(_lexical_key(str(w)))
            for w in self._ra.get("exceptions", []) or []
            if w
        }
        self._lam_exceptions = {
            _stem_key(_lexical_key(str(w)))
            for w in self._lam.get("exceptions", []) or []
            if w
        }
        self._ra_disputed = {
            _stem_key(_lexical_key(str(w)))
            for w in self._ra.get("disputed_words", []) or []
            if w
        }

    # ------------------------------------------------------------------
    # Word helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _word_slices(n: int, word_last_indices: Set[int]) -> List[Tuple[int, int]]:
        if n <= 0:
            return []
        ends = sorted(i for i in word_last_indices if 0 <= i < n)
        if not ends or ends[-1] != n - 1:
            ends.append(n - 1)
        out: List[Tuple[int, int]] = []
        start = 0
        for end in ends:
            if end >= start:
                out.append((start, end))
            start = end + 1
        return out

    @staticmethod
    def _word_has_exception(word_key: str, exceptions: Set[str]) -> bool:
        if not word_key:
            return False
        word_stem = _stem_key(word_key)
        if not word_stem:
            return False
        for exc in exceptions:
            if not exc:
                continue
            if (
                word_stem == exc
                or (len(word_stem) >= 2 and word_stem.startswith(exc))
                or (len(exc) >= 2 and exc.startswith(word_stem))
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def apply(
        self,
        embeddings: List[np.ndarray],
        letters: Sequence[str],
        idx_haraka_start: int,
        n_harakat: int,
        idx_sifat_start: int,
        word_last_indices: Set[int],
        wasl_embeddings: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        if not embeddings:
            return
        # Always apply the shared legacy contextual rules first.
        self.base.apply(
            embeddings,
            letters,
            idx_haraka_start,
            n_harakat,
            idx_sifat_start,
            word_last_indices,
            wasl_embeddings=wasl_embeddings,
        )
        if not (self._ra_enabled or self._lam_enabled):
            return

        n = len(letters)
        word_last = set(word_last_indices)

        def haraka_state(i: int) -> Tuple[Optional[str], bool]:
            if i < 0 or i >= n:
                return None, False
            vec = embeddings[i][idx_haraka_start : idx_haraka_start + n_harakat]
            return self.haraka_helper.decode_haraka(vec)

        def is_kasra_like(state: Optional[str]) -> bool:
            return state in ("kasra", "kasra_shadda", "kasratan")

        def is_fatha_like(state: Optional[str]) -> bool:
            return state in ("fatha", "fatha_shadda", "fathatan")

        def is_sakin_like(state: Optional[str]) -> bool:
            return state in ("sukun", "sukun_zero", "sukun_shadda", None, "madd")

        def set_isti_la(i: int, enabled: bool) -> None:
            embeddings[i][idx_sifat_start + self.ISTI_LA_BIT] = 1.0 if enabled else 0.0

        for w_start, w_end in self._word_slices(n, word_last):
            word_letters = list(letters[w_start : w_end + 1])
            word_key = _lexical_key("".join(word_letters))

            if self._ra_enabled:
                for rel, letter in enumerate(word_letters):
                    if letter != "ر":
                        continue
                    i = w_start + rel
                    state, _shadda = haraka_state(i)
                    base = state
                    if base in ("fatha_shadda",):
                        base = "fatha"
                    elif base in ("damma_shadda",):
                        base = "damma"
                    # Extra tarqīq applies to moving (fatḥa/damma) rāʾ only.
                    if base not in ("fatha", "damma", "fathatan", "dammatan"):
                        continue
                    prev_letter = letters[i - 1] if i > w_start else None
                    prev_state, _ = haraka_state(i - 1) if i > w_start else (None, False)
                    prev_state_base = prev_state
                    if prev_state_base and prev_state_base.endswith("_shadda"):
                        prev_state_base = prev_state_base[: -len("_shadda")]

                    # حيران: tarqīq preferred; disputed/foreign/repeated rāʾ:
                    # tafkhīm exceptions from the profile.
                    if "حيران" in word_key or "حرن" in _stem_key(word_key):
                        set_isti_la(i, False)
                        continue
                    if self._word_has_exception(word_key, self._ra_exceptions):
                        # Disputed words are listed in exceptions with tafkhīm
                        # preferred; repeated rāʾ / foreign proper names too.
                        set_isti_la(i, True)
                        continue

                    tarqiq = False
                    if prev_letter is None:
                        tarqiq = False
                    else:
                        # After an istiʿlāʾ letter: tafkhīm unless that letter
                        # itself carries kasra (e.g. ٱلْمُصَيْطِرُونَ, صِرَاط).
                        if (
                            prev_letter in self.isti_la_letters
                            and not is_kasra_like(prev_state_base)
                        ):
                            tarqiq = False
                        elif is_kasra_like(prev_state_base):
                            tarqiq = True
                        elif prev_letter == "ي" and is_sakin_like(prev_state):
                            # Sākin or madd yāʾ before the rāʾ (خَبِيرًا).
                            tarqiq = True
                        elif (
                            is_sakin_like(prev_state)
                            and prev_state not in (None, "madd")
                            and prev_letter not in ("ا", "ى", "و", "ٰ", "ۥ", "ۦ")
                            and prev_letter not in self.isti_la_letters
                        ):
                            before_state, _ = haraka_state(i - 2) if i - 2 >= w_start else (None, False)
                            if before_state and before_state.endswith("_shadda"):
                                before_state = before_state[: -len("_shadda")]
                            tarqiq = is_kasra_like(before_state)
                    set_isti_la(i, not tarqiq)

            if self._lam_enabled:
                if self._word_has_exception(word_key, self._lam_exceptions):
                    continue
                for rel, letter in enumerate(word_letters):
                    if letter != "ل":
                        continue
                    i = w_start + rel
                    state, _shadda = haraka_state(i)
                    lam_fatha = is_fatha_like(state) or state in (
                        "fatha_shadda",
                        "fathatan",
                    )
                    if not lam_fatha and state is None and i + 1 <= w_end:
                        nxt_state, _ = haraka_state(i + 1)
                        if letters[i + 1] in ("ى", "ا") and nxt_state == "fathatan":
                            lam_fatha = True
                    if not lam_fatha:
                        continue
                    if i <= w_start:
                        continue
                    prev_letter = letters[i - 1]
                    if prev_letter not in ("ص", "ط", "ظ"):
                        continue
                    prev_state, _ = haraka_state(i - 1)
                    prev_base = prev_state
                    if prev_base and prev_base.endswith("_shadda"):
                        prev_base = prev_base[: -len("_shadda")]
                    if prev_base in ("fatha", "fathatan", "sukun", "sukun_zero"):
                        # Also accept shadda+fatha (state was normalised above).
                        set_isti_la(i, True)
