"""Extended-layout waqf / ibtidāʾ wrapper.

The legacy :class:`SecondaryPhonemeEmbedder` is left untouched. This wrapper
calls it with the extended rule maps (all 34 rules) to obtain the shared stop
and start variants, then patches the riwayah-specific cases:

* naql (Warsh): stop restores the acceptor sukūn; start restores the hamza
  vowel and clears the silent/naql flags.
* idghām kabīr (Susi) and cross-word idghām: stop restores the source vowel
  from ``rule_result.stop_restore_haraka``.
* silat mīm al-jamʿ: stop silences the trailing ۥ/ۦ glyph and clears the
  silat/madd flags on the mīm (and on the glyph).
* start/stop restore maps passed by the engine.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class RiwayahSecondaryEmbedder:
    """Wraps SecondaryPhonemeEmbedder for non-Hafs riwayat."""

    MADD_RULES = (
        "madd_2",
        "madd_6",
        "madd_246",
        "madd_muttasil",
        "madd_munfasil",
        "madd_badal",
    )
    SILAT_CLEAR_RULES = (
        "silat_mim_jam",
        "madd_2",
        "madd_6",
        "madd_246",
        "madd_muttasil",
        "madd_munfasil",
        "madd_badal",
    )

    def __init__(self, base_secondary, profile: Optional[dict] = None, store=None):
        self.base = base_secondary
        self.profile = profile or {}
        self.store = store

    def _patch(
        self,
        variants: Dict[int, np.ndarray],
        embeddings: Sequence[np.ndarray],
        idx: int,
        mutate,
    ) -> None:
        if idx < 0 or idx >= len(embeddings):
            return
        vec = variants.get(idx)
        if vec is None:
            vec = embeddings[idx].copy()
        mutate(vec)
        if np.array_equal(vec, embeddings[idx]):
            variants.pop(idx, None)
        else:
            variants[idx] = vec

    def compute(
        self,
        embeddings: Sequence[np.ndarray],
        letters: Sequence[str],
        words: Sequence[Sequence[int]],
        cross_stop: Dict[int, set],
        cross_start: Dict[int, set],
        *,
        rule_result=None,
        profile: Optional[dict] = None,
        hints: Optional[dict] = None,
        sura=None,
        ayah=None,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        base = self.base
        stop_variants, start_variants = base.compute(
            embeddings, letters, words, cross_stop, cross_start
        )

        if rule_result is not None:
            # 1) Stop-side restored vowel (naql acceptor, idghām source).
            for idx, state in (rule_result.stop_restore_haraka or {}).items():
                def _stop_fix(vec, st=state, i=idx):
                    base._set_haraka(vec, st)
                    base._set_flag(vec, "naql", False)
                    base._set_flag(vec, "idghaam_kabeer", False)

                self._patch(stop_variants, embeddings, int(idx), _stop_fix)

            # 2) Start-side restored vowel (naql hamza qaṭʿ).
            for idx, state in (rule_result.start_restore_haraka or {}).items():
                def _start_fix(vec, st=state):
                    base._set_haraka(vec, st)
                    base._set_flag(vec, "silent", False)
                    base._set_flag(vec, "naql", False)

                self._patch(start_variants, embeddings, int(idx), _start_fix)

            # 3) Silat mīm al-jamʿ stop handling.
            for word in words:
                if not word:
                    continue
                idxs = list(word)
                silat_mims: List[int] = []
                for i in idxs:
                    if letters[i] == "م" and base._flag_on(
                        embeddings[i], "silat_mim_jam"
                    ):
                        silat_mims.append(i)
                trailing = None
                last = idxs[-1]
                if (
                    letters[last] in ("ۥ", "ۦ")
                    and len(idxs) >= 2
                    and letters[idxs[-2]] == "م"
                ):
                    trailing = last
                    if not silat_mims:
                        # Trailing silah glyph after mīm is silat mīm even when
                        # the profile's base face carries no madd flag.
                        silat_mims.append(idxs[-2])
                if not silat_mims and trailing is None:
                    continue

                def _stop_silat_word(vecs):
                    pass

                # Patch mīm vectors.
                for mi in silat_mims:
                    def _mim_fix(vec, i=mi):
                        base._set_flag(vec, "silat_mim_jam", False)
                        for rule in self.SILAT_CLEAR_RULES:
                            if rule != "silat_mim_jam":
                                base._set_flag(vec, rule, False)
                        # Word-final mīm al-jam' is sākin at waqf.
                        if letters[i] == "م":
                            base._set_haraka(vec, "sukun")

                    self._patch(stop_variants, embeddings, mi, _mim_fix)

                # Patch trailing silah glyph (if any).
                if trailing is not None:
                    def _glyph_fix(vec):
                        base._set_haraka(vec, None)
                        for rule in self.MADD_RULES:
                            base._set_flag(vec, rule, False)
                        base._set_flag(vec, "silent", True)

                    self._patch(stop_variants, embeddings, trailing, _glyph_fix)

        # Stop-side un-silencing of a final long-vowel before hamzat waṣl
        # (base handles in-ayah alif/alif-maqṣurah; wrapper covers yāʾ and
        # ayah-final/next-ayah silence).
        for w_num, idxs in enumerate(words):
            if not idxs:
                continue
            last = idxs[-1]
            next_is_wasl = (
                w_num + 1 < len(words)
                and words[w_num + 1]
                and letters[words[w_num + 1][0]] == "ٱ"
            )
            if (
                letters[last] in ("ا", "ى", "ي")
                and (next_is_wasl or w_num == len(words) - 1)
                and base._flag_on(embeddings[last], "silent")
                and base._haraka_state(embeddings[last]) is None
            ):
                def _stop_unsilence(vec):
                    base._set_flag(vec, "silent", False)
                    base._set_flag(vec, "madd_2", True)

                self._patch(stop_variants, embeddings, int(last), _stop_unsilence)

        # Re-run the profile-aware contextual sifat editor on start variants
        # after hamzat-waṣl vocalization.  Starting at ٱرْ... pronounces the
        # hamzat with kasra, so the following sākin rāʾ must be light (tarqīq)
        # rather than retaining the primary waṣl heavy value.  This wrapper is
        # only used by the 19 non-Hafs riwayat; Hafs legacy stays frozen.
        for idxs in words:
            if not idxs:
                continue
            word_idxs = list(idxs)
            if not any(i in start_variants for i in word_idxs):
                continue
            pool = {
                i: start_variants[i].copy()
                for i in word_idxs
                if i in start_variants
            }
            base._reapply_sifat(embeddings, letters, word_idxs, pool)
            for i in word_idxs:
                if i not in pool:
                    continue
                vec = pool[i]
                if np.array_equal(vec, embeddings[i]):
                    start_variants.pop(i, None)
                else:
                    start_variants[i] = vec

        return stop_variants, start_variants
