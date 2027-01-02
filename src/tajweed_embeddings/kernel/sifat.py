"""Contextual ṣifāt engine (architecture §4.4) — table-driven for all 20 riwayat.

A generic port of the legacy ``SifatEditor`` base algorithm (lām of Allāh,
rāʾ own vowel, sākin rāʾ chain with ``wasl_embeddings`` tie-break,
``waqf_tarqeeq_raa_words``) plus table-driven profile extras from the
``sifat_policy`` table:

* ``ra_tarqiq`` — moving rāʾ tarqīq rules (Warsh): exceptions (stem-matched),
  ``special_tarqiq_words`` (e.g. حيران), disputed-word metadata;
* ``lam_taghliz`` — lām tafkhīm after ص/ط/ظ with fatḥa (Warsh): exceptions,
  preceding-letter set.

The engine contains **no riwayah-id branches**: everything profile-specific
comes from the resolved ``sifat_policy`` table(s).

Only the istiʿlāʾ bit (sifat bit 3) is mutable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

ISTI_LA_BIT = 3
DEFAULT_ISTI_LA_LETTERS = set("خصضغطقظ")
DEFAULT_HARAKA_STATES: Tuple[str, ...] = (
    "fatha",
    "fatha_shadda",
    "kasra",
    "kasra_shadda",
    "damma",
    "damma_shadda",
    "sukun",
    "sukun_zero",
    "fathatan",
    "kasratan",
    "dammatan",
    "madd",
    "sukun_shadda",
)


# ---------------------------------------------------------------------------
# Small key helpers (kept local so kernel has no build/riwayat dependency)
# ---------------------------------------------------------------------------
def _loose_key(text: str) -> str:
    out: List[str] = []
    for ch in text or "":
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


def _stem_key(key: str) -> str:
    """Consonantal skeleton for robust lexical exception matching."""
    out = []
    for ch in key:
        if ch in ("ا", "أ", "إ", "آ", "ٱ", "ى", "ي", "و", "ٰ", "ۥ", "ۦ"):
            continue
        out.append(ch)
    return "".join(out)


def _norm_stem_set(words: Iterable[Any]) -> Set[str]:
    out: Set[str] = set()
    for w in words or ():
        if w:
            out.add(_stem_key(_loose_key(str(w))))
    return out


# ---------------------------------------------------------------------------
# Table access helpers (tolerant of the compiled-tables container shape)
# ---------------------------------------------------------------------------
def _get_body(doc: Any) -> Any:
    if doc is None:
        return None
    if isinstance(doc, Mapping):
        # A TableDoc-like wrapper with data/body
        if "data" in doc and isinstance(doc["data"], Mapping) and "kind" not in doc:
            return doc["data"]
        if "body" in doc and isinstance(doc["body"], Mapping):
            return doc["body"]
        return doc
    if hasattr(doc, "data") and isinstance(getattr(doc, "data"), Mapping):
        return getattr(doc, "data")
    if hasattr(doc, "body") and isinstance(getattr(doc, "body"), Mapping):
        return getattr(doc, "body")
    return doc


class ProfileSifatEngine:
    """Apply contextual rāʾ/lām ṣifāt edits for any profile (table-driven)."""

    ISTI_LA_BIT = ISTI_LA_BIT

    def __init__(
        self,
        tables: Any = None,
        helpers: Any = None,
        *,
        profile: Optional[Mapping[str, Any]] = None,
        profile_id: Optional[str] = None,
    ):
        self.tables = tables
        self.helpers = helpers
        self.profile = dict(profile or {})
        self.profile_id = profile_id or self.profile.get("id")
        self._policy: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Policy / table loading
    # ------------------------------------------------------------------
    def _table_candidates(self) -> List[Any]:
        t = self.tables
        out: List[Any] = []
        if t is None:
            return out
        # callable: tables("sifat_policy")
        if callable(t) and not isinstance(t, Mapping):
            for key in self._table_keys():
                try:
                    val = t(key)
                except Exception:
                    val = None
                if val is not None:
                    out.append(val)
            return out
        for attr in ("get_table", "table", "resolved_table"):
            fn = getattr(t, attr, None)
            if callable(fn):
                for key in self._table_keys():
                    try:
                        val = fn(key)
                    except Exception:
                        val = None
                    if val is not None:
                        out.append(val)
        # resolved_tables mapping (from the tables container or the profile)
        resolved = None
        if isinstance(t, Mapping):
            resolved = t.get("resolved_tables")
        else:
            resolved = getattr(t, "resolved_tables", None)
        if not isinstance(resolved, Mapping) and isinstance(self.profile, Mapping):
            pr = self.profile.get("resolved_tables")
            if isinstance(pr, Mapping):
                resolved = pr
        if isinstance(resolved, Mapping):
            for key in self._table_keys():
                if key in resolved:
                    out.append(resolved[key])
            for key, val in resolved.items():
                ks = str(key)
                if ks.endswith("sifat_policy") or ks.endswith("sifat_policy.base"):
                    if (
                        not self.profile_id
                        or ks.startswith(f"{self.profile_id}/")
                        or ks.startswith("base/")
                    ):
                        out.append(val)
        # direct mapping (table id -> body).  The tables container may be the
        # global compiled table map; only accept profile/base-scoped policy
        # tables so another riwayah's policy never overrides this profile.
        if isinstance(t, Mapping):
            for key in self._table_keys():
                if key in t:
                    out.append(t[key])
            for key, val in t.items():
                ks = str(key)
                if ks.endswith("sifat_policy") or ks.endswith("sifat_policy.base"):
                    if (
                        not self.profile_id
                        or ks.startswith(f"{self.profile_id}/")
                        or ks.startswith("base/")
                    ):
                        out.append(val)
        # attribute lookup
        for key in self._table_keys():
            if hasattr(t, key):
                out.append(getattr(t, key))
        return out

    def _table_keys(self) -> List[str]:
        keys: List[str] = []
        if self.profile_id:
            keys += [
                f"{self.profile_id}/sifat_policy",
                f"{self.profile_id}/sifat_policy.base",
            ]
        keys += [
            "base/sifat_policy.base",
            "base/sifat_policy",
            "base/agreement/sifat_policy.base",
            "sifat_policy",
        ]
        return keys

    def _merged_policy(self) -> Dict[str, Any]:
        if self._policy is not None:
            return self._policy
        policy: Dict[str, Any] = {
            "isti_la_letters": sorted(DEFAULT_ISTI_LA_LETTERS),
            "waqf_tarqeeq_raa_words": ["يسر"],
            "ra_tarqiq": {"enabled": False},
            "lam_taghliz": {"enabled": False},
        }
        # Lowest precedence: profile.features (v2-compatible source)
        features = self.profile.get("features") if isinstance(self.profile, Mapping) else None
        if isinstance(features, Mapping):
            for key in ("ra_tarqiq", "lam_taghliz"):
                val = features.get(key)
                if isinstance(val, Mapping):
                    self._merge_policy_key(policy, key, val)
        # Then table bodies: base first, profile-specific later (override).
        bodies: List[Dict[str, Any]] = []
        for doc in self._table_candidates():
            body = _get_body(doc)
            if isinstance(body, Mapping):
                bodies.append(dict(body))
        # base policy first; profile-specific tables override it later
        bodies.sort(key=lambda b: 0 if str(b.get("id", "")).startswith("base/") else 1)
        for body in bodies:
            meta = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
            src = dict(meta) if meta else {}
            for k in (
                "isti_la_letters",
                "waqf_tarqeeq_raa_words",
                "ra_tarqiq",
                "lam_taghliz",
            ):
                if k in body:
                    src.setdefault(k, body[k])
            # direct keys on body (table docs keep policy in metadata or top-level)
            for k in (
                "isti_la_letters",
                "waqf_tarqeeq_raa_words",
                "ra_tarqiq",
                "lam_taghliz",
            ):
                if k in body and k not in meta:
                    src[k] = body[k]
            for k, val in src.items():
                if k in ("ra_tarqiq", "lam_taghliz") and isinstance(val, Mapping):
                    self._merge_policy_key(policy, k, val)
                elif k == "isti_la_letters" and isinstance(val, (list, tuple, set)):
                    policy["isti_la_letters"] = sorted(str(x) for x in val)
                elif k == "waqf_tarqeeq_raa_words" and isinstance(val, (list, tuple, set)):
                    policy["waqf_tarqeeq_raa_words"] = [str(x) for x in val]
        self._policy = policy
        self._ra_exceptions = _norm_stem_set(policy["ra_tarqiq"].get("exceptions", []))
        self._ra_disputed = _norm_stem_set(policy["ra_tarqiq"].get("disputed_words", []))
        self._ra_special = [
            str(x) for x in (policy["ra_tarqiq"].get("special_tarqiq_words", []) or [])
        ]
        self._lam_exceptions = _norm_stem_set(policy["lam_taghliz"].get("exceptions", []))
        self._isti_la_letters = set(policy["isti_la_letters"])
        self._waqf_tarqeeq_words = set(policy["waqf_tarqeeq_raa_words"])
        return policy

    @staticmethod
    def _merge_policy_key(policy: Dict[str, Any], key: str, val: Mapping[str, Any]) -> None:
        cur = dict(policy.get(key) or {})
        for k, v in val.items():
            if k in ("exceptions", "disputed_words", "special_tarqeeq_words", "preceding_letters"):
                # later (profile) entries override base lists
                cur[k] = list(v or [])
            else:
                cur[k] = v
        policy[key] = cur

    # ------------------------------------------------------------------
    # Haraka decode helpers
    # ------------------------------------------------------------------
    def _state_from_vec(
        self, vec: np.ndarray, idx_haraka_start: int, n_harakat: int
    ) -> Tuple[Optional[str], bool]:
        """Return ``(base_state, has_shadda)`` from an embedding vector slice."""
        h = vec[idx_haraka_start : idx_haraka_start + n_harakat]
        if h.size != n_harakat or float(np.max(h)) <= 0:
            return None, False
        idx = int(np.argmax(h))
        helper = self.helpers
        state: Optional[str] = None
        if helper is not None:
            decode = getattr(helper, "decode_haraka", None)
            if callable(decode):
                try:
                    base, sh = decode(h)
                    if base is not None or sh:
                        return base, sh
                except Exception:
                    pass
            table = getattr(helper, "index_to_haraka_state", None)
            if isinstance(table, Mapping):
                state = table.get(idx)
        if state is None:
            if idx < len(DEFAULT_HARAKA_STATES):
                state = DEFAULT_HARAKA_STATES[idx]
        if state is None:
            return None, False
        if state.endswith("_shadda"):
            return state[: -len("_shadda")], True
        return state, False

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def apply(
        self,
        embeddings: List[np.ndarray],
        tokens: Sequence[Any],
        layout: Any,
        *,
        word_last_indices: Optional[Set[int]] = None,
        wasl_embeddings: Optional[Sequence[np.ndarray]] = None,
        stage: str = "primary",
    ) -> None:
        """Mutate the istiʿlāʾ sifat bit of ``embeddings`` in place."""
        if embeddings is None or len(embeddings) == 0:
            return
        n = len(embeddings)
        idx_h = int(getattr(layout, "idx_haraka_start", 41))
        n_h = int(getattr(layout, "n_harakat", 13))
        idx_s = int(getattr(layout, "idx_sifat_start", 57))
        isti_bit = int(getattr(layout, "ISTI_LA_BIT", ISTI_LA_BIT))

        letters: List[str] = []
        for tok in tokens:
            if hasattr(tok, "letter"):
                letters.append(str(tok.letter))
            else:
                letters.append(str(tok))
        if len(letters) < n:
            letters.extend([""] * (n - len(letters)))
        letters = letters[:n]

        if word_last_indices is None:
            derived: Set[int] = set()
            for i, tok in enumerate(list(tokens)[:n]):
                pos = getattr(tok, "pos_in_word", None)
                wlen = getattr(tok, "word_len", None)
                if pos is not None and wlen is not None and int(pos) == int(wlen) - 1:
                    derived.add(i)
            if not derived:
                derived = {n - 1}
            word_last = derived
        else:
            word_last = {int(i) for i in word_last_indices if 0 <= int(i) < n}
            if n - 1 not in word_last:
                word_last.add(n - 1)

        policy = self._merged_policy()
        isti_letters = self._isti_la_letters

        def state_at(i: int) -> Tuple[Optional[str], bool]:
            if i < 0 or i >= n:
                return None, False
            return self._state_from_vec(embeddings[i], idx_h, n_h)

        def set_isti(i: int, enabled: bool) -> None:
            if 0 <= i < n:
                embeddings[i][idx_s + isti_bit] = 1.0 if enabled else 0.0

        def prev_vowel_value(i: int) -> Optional[str]:
            for j in range(i, -1, -1):
                base, _ = state_at(j)
                if base in (
                    "fatha",
                    "fathatan",
                    "damma",
                    "dammatan",
                    "kasra",
                    "kasratan",
                ):
                    return base
            return None

        def is_fatha(b: Optional[str]) -> bool:
            return b in ("fatha", "fathatan")

        def is_damma(b: Optional[str]) -> bool:
            return b in ("damma", "dammatan")

        def is_kasra(b: Optional[str]) -> bool:
            return b in ("kasra", "kasratan")

        def is_sukun(b: Optional[str]) -> bool:
            return b in ("sukun", "sukun_zero")

        def word_slices() -> List[Tuple[int, int]]:
            ends = sorted(word_last)
            out: List[Tuple[int, int]] = []
            start = 0
            for end in ends:
                if end >= start:
                    out.append((start, end))
                start = end + 1
            if start < n:
                out.append((start, n - 1))
            return out

        # ---------------- Base contextual rules (legacy SifatEditor) -------
        for i, letter in enumerate(letters):
            if letter == "ل":
                base, has_shadda = state_at(i)
                if (
                    has_shadda
                    and i not in word_last
                    and i + 1 < n
                    and letters[i + 1] == "ه"
                ):
                    prev_base = prev_vowel_value(i - 1)
                    if is_fatha(prev_base) or is_damma(prev_base):
                        set_isti(i, True)
                    elif is_kasra(prev_base):
                        set_isti(i, False)
                continue
            if letter != "ر":
                continue
            base, _ = state_at(i)
            if is_fatha(base) or is_damma(base):
                set_isti(i, True)
                continue
            if is_kasra(base):
                set_isti(i, False)
                continue
            if not is_sukun(base):
                continue
            prev_base, _ = state_at(i - 1) if i > 0 else (None, False)
            prev_letter = letters[i - 1] if i > 0 else None
            if is_fatha(prev_base) or is_damma(prev_base):
                set_isti(i, True)
                continue
            if is_kasra(prev_base):
                if i not in word_last and i + 1 < n:
                    next_letter = letters[i + 1]
                    next_base, _ = state_at(i + 1)
                    if next_letter in isti_letters and not is_kasra(next_base):
                        set_isti(i, True)
                        continue
                set_isti(i, False)
                continue
            if prev_letter == "ٱ":
                set_isti(i, True)
                continue
            if prev_letter == "ي":
                set_isti(i, False)
                continue
            vowel = None
            for j in range(i - 2, -1, -1):
                if j in word_last:
                    vowel = None
                    break
                b, _ = state_at(j)
                if is_fatha(b) or is_damma(b) or is_kasra(b):
                    vowel = b
                    break
            if is_kasra(vowel) and prev_letter in isti_letters:
                wasl_base = None
                if wasl_embeddings is not None and i < len(wasl_embeddings):
                    wasl_base, _ = self._state_from_vec(wasl_embeddings[i], idx_h, n_h)
                set_isti(i, not is_kasra(wasl_base))
                continue
            set_isti(i, is_fatha(vowel) or is_damma(vowel))

        def word_key_for(start: int, end: int) -> str:
            return _loose_key("".join(letters[start : end + 1]))

        def word_has_exception(word_key: str, exceptions: Set[str]) -> bool:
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

        ra_pol = policy.get("ra_tarqiq") or {}
        lam_pol = policy.get("lam_taghliz") or {}
        ra_enabled = bool(ra_pol.get("enabled"))
        lam_enabled = bool(lam_pol.get("enabled"))
        preceding = set(lam_pol.get("preceding_letters") or ("ص", "ط", "ظ"))

        # ---------------- Profile extras: rāʾ tarqīq ------------------------
        if ra_enabled:
            for w_start, w_end in word_slices():
                wkey = word_key_for(w_start, w_end)
                for i in range(w_start, w_end + 1):
                    if letters[i] != "ر":
                        continue
                    base, _ = state_at(i)
                    if base not in ("fatha", "damma", "fathatan", "dammatan"):
                        continue
                    prev_letter = letters[i - 1] if i > w_start else None
                    prev_state, _ = state_at(i - 1) if i > w_start else (None, False)
                    prev_base = prev_state
                    if prev_base and prev_base.endswith("_shadda"):
                        prev_base = prev_base[: -len("_shadda")]

                    special = False
                    for sw in self._ra_special:
                        if sw and (sw in wkey or _stem_key(_loose_key(sw)) in _stem_key(wkey)):
                            special = True
                            break
                    if "حيران" in wkey or "حرن" in _stem_key(wkey):
                        special = True
                    if special:
                        set_isti(i, False)
                        continue
                    if word_has_exception(wkey, getattr(self, "_ra_exceptions", set())):
                        set_isti(i, True)
                        continue
                    tarqiq = False
                    if prev_letter is None:
                        tarqiq = False
                    elif prev_letter in isti_letters and not is_kasra(prev_base):
                        tarqiq = False
                    elif is_kasra(prev_base):
                        tarqiq = True
                    elif prev_letter == "ي" and (
                        is_sukun(prev_state) or prev_state in ("madd", None)
                    ):
                        tarqiq = True
                    elif (
                        is_sukun(prev_state)
                        and prev_state not in (None, "madd")
                        and prev_letter not in ("ا", "ى", "و", "ٰ", "ۥ", "ۦ")
                        and prev_letter not in isti_letters
                    ):
                        before_state, _ = (
                            state_at(i - 2) if i - 2 >= w_start else (None, False)
                        )
                        if before_state and before_state.endswith("_shadda"):
                            before_state = before_state[: -len("_shadda")]
                        tarqiq = is_kasra(before_state)
                    set_isti(i, not tarqiq)

        # ---------------- Profile extras: lām taghlīẓ -----------------------
        if lam_enabled:
            for w_start, w_end in word_slices():
                wkey = word_key_for(w_start, w_end)
                if word_has_exception(wkey, getattr(self, "_lam_exceptions", set())):
                    continue
                for i in range(w_start, w_end + 1):
                    if letters[i] != "ل" or i <= w_start:
                        continue
                    state, _ = state_at(i)
                    lam_fatha = state in ("fatha", "fathatan") or (
                        state == "fatha_shadda"
                    )
                    if not lam_fatha and state is None and i + 1 <= w_end:
                        nxt_state, _ = state_at(i + 1)
                        if letters[i + 1] in ("ى", "ا") and nxt_state == "fathatan":
                            lam_fatha = True
                    if not lam_fatha:
                        continue
                    prev_letter = letters[i - 1]
                    if prev_letter not in preceding:
                        continue
                    prev_state, _ = state_at(i - 1)
                    prev_base = prev_state
                    if prev_base and prev_base.endswith("_shadda"):
                        prev_base = prev_base[: -len("_shadda")]
                    if prev_base in ("fatha", "fathatan", "sukun", "sukun_zero"):
                        set_isti(i, True)

        # ---------------- Stop-only waqf tarqīq rāʾ words -------------------
        if stage == "stop" and n > 0 and letters[-1] == "ر":
            skel = "".join(letters)
            if skel in self._waqf_tarqeeq_words:
                set_isti(n - 1, False)


__all__ = [
    "ProfileSifatEngine",
    "ISTI_LA_BIT",
    "DEFAULT_ISTI_LA_LETTERS",
]
