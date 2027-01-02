"""Secondary (waqf / ibtidaʾ) mechanics for all 20 riwayat (architecture §4.4).

``SecondaryEngine(profile, tables, layout).compute(embeddings, ayah, result,
context=None)`` returns ``SecondaryVariants(stop_variants, start_variants)``
mapping filtered token index -> mutated vector (only differing vectors are
included).

Stop (waqf) mechanics — the 9 base steps of ``SecondaryPhonemeEmbedder``:
  1. sukūn ʿāriḍ (final short vowel / tanwīn → sukūn; final yāʾ/wāw after its
     matching vowel becomes a madd letter; shadda+vowel → sukūn+shadda);
  2. madd al-ʿiwaḍ (fathatān → fatḥa + seat madd_2, or letter madd with no
     seat);
  3. tāʾ marbūṭa → hāʾ sākinah;
  4. qalqalah kubrā on the stopped final qalqalah letter;
  5. madd ʿāriḍ lil-sukūn (madd/leen carrier before the stopped final →
     madd_246, the only place madd_246 is produced);
  6. hāʾ ṣila (trailing ۥ/ۦ silenced, hāʾ → sukūn);
  7. un-silencing of a word-final long vowel ``ا/ى/ي/ٰ`` (silent only before
     the next word's hamzat waṣl) → madd_2;
  8. cross-word assimilation undo (``cross_stop`` rules cleared; a cleared
     ``madd_munfasil`` reverts to ``madd_2``; a bare assimilated nasal takes
     sukūn; word-final nasals and trailing madd_munfasil cleared);
  9. rāʾ/lām ṣifāt re-evaluation under the stopped ending
     (``ProfileSifatEngine``, stage="stop", with wasl tie-break and
     ``waqf_tarqeeq_raa_words``).

Start (ibtidāʾ) mechanics — the 2 base steps:
  1. hamzat waṣl vocalization via profile/tables (``wasl_kasra_nouns``,
     ``wasl_damma_exceptions``, ``wasl_lam_verbs``, article fatḥa, doubled
     second letter, third-letter damma) + ibdāl of a following sākin hamza
     into the matching madd letter;
  2. cross-word assimilation undo (``cross_start`` rules cleared; written
     idghām shadda on the first letter dropped).

Then, in order (§3.7):
  base mechanics → ``stop_restore_haraka`` / ``start_restore_haraka`` →
  profile/table patches (silat mīm stop, trailing silah glyph silencing,
  un-silencing, naql/idghām kabīr restore clearing) → ``on_stop``/``on_start``
  action tables → ṣifāt re-evaluation (stop: per modified word; start: all 20,
  fixing H-04).

No riwayah-id branches; every profile-specific datum comes from ``result``
(metadata/restore/cross maps + action tables) or tables (``base/wasl``,
``base/qalqalah_letters``, ``sifat_policy``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .sifat import ProfileSifatEngine

# ---------------------------------------------------------------------------
# Constants (defaults mirror the legacy SecondaryPhonemeEmbedder)
# ---------------------------------------------------------------------------
QALQALAH_LETTERS = set("قطبجد")
HAMZA_LETTERS = set("ءأإؤئ")
MADD_SEAT_LETTERS = set("اى")
SMALL_SILA_LETTERS = set("ۥۦ")
MADD_LETTERS = set("اويىٰۥۦ")
MADD_RULE_NAMES = ("madd_2", "madd_6", "madd_246", "madd_muttasil", "madd_munfasil")
SILAT_CLEAR_RULES = (
    "silat_mim_jam",
    "madd_2",
    "madd_6",
    "madd_246",
    "madd_muttasil",
    "madd_munfasil",
    "madd_badal",
)
NASAL_ASSIMILATION_RULES = {
    "ikhfa",
    "ikhfa_shafawi",
    "iqlab",
    "idghaam_ghunnah",
    "idghaam_no_ghunnah",
    "idghaam_shafawi",
    "idghaam_mutajanisayn",
    "idghaam_mutaqaribayn",
}
WORD_FINAL_NASAL_RULES = ("ikhfa", "ikhfa_shafawi", "ghunnah_tafkheem", "iqlab")
WASL_KASRA_NOUN_PREFIXES = ("ٱسم", "ٱبن", "ٱمرؤ", "ٱمرأ", "ٱثن", "ٱيم")
WASL_DAMMA_EXCEPTIONS = ("ٱمشو", "ٱبنو", "ٱقضو", "ٱئتو")
WASL_LAM_VERB_PREFIXES = ("ٱلتق", "ٱلتم")
WAQF_TARQEEQ_RAA_WORDS = {"يسر"}

# Haraka state order (matches HarakatEmbedder.harakat_states).
_HARAKA_STATES: Tuple[str, ...] = (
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
_HARAKA_INDEX: Dict[str, int] = {s: i for i, s in enumerate(_HARAKA_STATES)}

_SIFAT_PATH = Path(__file__).resolve().parents[1] / "data" / "sifat.json"


@dataclass
class SecondaryVariants:
    stop_variants: Dict[int, np.ndarray] = field(default_factory=dict)
    start_variants: Dict[int, np.ndarray] = field(default_factory=dict)

    def as_tuple(self) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        return self.stop_variants, self.start_variants

    def __iter__(self):
        # allow tuple unpacking: stop, start = engine.compute(...)
        yield self.stop_variants
        yield self.start_variants


# ---------------------------------------------------------------------------
# Table helpers (tolerant of compiled-tables containers)
# ---------------------------------------------------------------------------
def _table_body(doc: Any) -> Any:
    if doc is None:
        return None
    if isinstance(doc, Mapping):
        if "data" in doc and isinstance(doc["data"], Mapping) and "kind" not in doc:
            return doc["data"]
        return doc
    if hasattr(doc, "data") and isinstance(getattr(doc, "data"), Mapping):
        return getattr(doc, "data")
    return doc


def _lookup_table(tables: Any, keys: Sequence[str], profile: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Best-effort lookup of a table body by candidate keys."""
    if tables is None:
        return None
    candidates: List[Any] = []

    def collect(container: Any) -> None:
        if container is None:
            return
        if callable(container) and not isinstance(container, Mapping):
            for key in keys:
                try:
                    val = container(key)
                except Exception:
                    val = None
                if val is not None:
                    candidates.append(val)
            return
        for attr in ("get_table", "table"):
            fn = getattr(container, attr, None)
            if callable(fn):
                for key in keys:
                    try:
                        val = fn(key)
                    except Exception:
                        val = None
                    if val is not None:
                        candidates.append(val)
        resolved = (
            container.get("resolved_tables")
            if isinstance(container, Mapping)
            else getattr(container, "resolved_tables", None)
        )
        if isinstance(resolved, Mapping):
            for key in keys:
                if key in resolved:
                    candidates.append(resolved[key])
        if isinstance(container, Mapping):
            for key in keys:
                if key in container:
                    candidates.append(container[key])
        for key in keys:
            if hasattr(container, key):
                candidates.append(getattr(container, key))

    collect(tables)
    if profile is not None and profile is not tables:
        resolved = (
            profile.get("resolved_tables")
            if isinstance(profile, Mapping)
            else getattr(profile, "resolved_tables", None)
        )
        if isinstance(resolved, Mapping):
            for key in keys:
                if key in resolved:
                    candidates.append(resolved[key])
    for cand in candidates:
        body = _table_body(cand)
        if isinstance(body, Mapping):
            return dict(body)
    return None


def _policy_table(tables: Any, profile: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    pid = None
    if profile is not None:
        pid = profile.get("id") if isinstance(profile, Mapping) else getattr(profile, "id", None)
    keys = []
    if pid:
        keys += [f"{pid}/sifat_policy", f"{pid}/sifat_policy.base"]
    keys += [
        "base/sifat_policy.base",
        "base/sifat_policy",
        "base/agreement/sifat_policy.base",
        "sifat_policy",
    ]
    return _lookup_table(tables, keys, profile)


def _wasl_values(tables: Any, profile: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "wasl_kasra_nouns": list(WASL_KASRA_NOUN_PREFIXES),
        "wasl_damma_exceptions": list(WASL_DAMMA_EXCEPTIONS),
        "wasl_lam_verbs": list(WASL_LAM_VERB_PREFIXES),
    }
    body = _lookup_table(tables, ["base/wasl", "wasl"], profile)
    if body:
        meta = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
        for k in out:
            val = body.get(k, meta.get(k))
            if isinstance(val, (list, tuple)):
                out[k] = [str(x) for x in val]
    return out


def _qalqalah_letters(tables: Any, profile: Optional[Mapping[str, Any]]) -> Set[str]:
    body = _lookup_table(
        tables, ["base/qalqalah_letters", "qalqalah_letters"], profile
    )
    if body:
        meta = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
        for src in (body.get("values"), body.get("letters"), meta.get("values")):
            if isinstance(src, (list, tuple, set)) and src:
                return {str(x) for x in src}
    return set(QALQALAH_LETTERS)


def _waqf_tarqeeq_words(tables: Any, profile: Optional[Mapping[str, Any]]) -> Set[str]:
    body = _policy_table(tables, profile)
    if body:
        meta = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
        for src in (body.get("waqf_tarqeeq_raa_words"), meta.get("waqf_tarqeeq_raa_words")):
            if isinstance(src, (list, tuple, set)) and src:
                return {str(x) for x in src}
    return set(WAQF_TARQEEQ_RAA_WORDS)


# ---------------------------------------------------------------------------
# Letter / sifat helpers (lazy, cached)
# ---------------------------------------------------------------------------
_SIFAT_CACHE: Dict[str, Any] = {}


def _letter_tables() -> Tuple[Dict[str, int], Dict[str, Dict[str, float]]]:
    if "data" in _SIFAT_CACHE:
        return _SIFAT_CACHE["data"]
    try:
        raw = json.loads(_SIFAT_PATH.read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - defensive
        raw = {}
    exclude = set("ًٌٍََُِّْۭ۪ۣٓ۠۟ۖۗۘۚۛۜۙۢ۬۫")
    letters = sorted(k for k in raw if k not in exclude)
    letter_to_index = {ch: i for i, ch in enumerate(letters)}
    sifat_map: Dict[str, Dict[str, float]] = {}
    for ch in letters:
        entry = raw.get(ch, {})
        s = entry.get("sifat", {}) if isinstance(entry, Mapping) else {}
        sifat_map[ch] = dict(s)
    _SIFAT_CACHE["data"] = (letter_to_index, sifat_map)
    return letter_to_index, sifat_map


def _encode_sifat(s_dict: Mapping[str, Any]) -> np.ndarray:
    """Encode a raw sifat dict into the 6-bit vector (SifatEmbedder order)."""
    vec = np.zeros(6, dtype=float)
    jahr = float(s_dict.get("jahr", 0) or 0)
    vec[0] = 1.0 if jahr > 0 else 0.0
    shiddah = float(s_dict.get("shiddah", 0) or 0)
    tawassut = float(s_dict.get("tawassut", 0) or 0)
    rikhwah = float(s_dict.get("rikhwah", 0) or 0)
    state = 2 if shiddah > 0 else (1 if tawassut > 0 else 0)
    vec[1] = float(state & 1)
    vec[2] = float((state >> 1) & 1)
    vec[3] = 1.0 if float(s_dict.get("isti_la", 0) or 0) > 0 else 0.0
    vec[4] = 1.0 if float(s_dict.get("infitah", 0) or 0) > 0 else 0.0
    vec[5] = 1.0 if float(s_dict.get("idhlaq", 0) or 0) > 0 else 0.0
    return vec


# ---------------------------------------------------------------------------
# SecondaryEngine
# ---------------------------------------------------------------------------
class SecondaryEngine:
    """Parameterized waqf/ibtidāʾ mechanics for all 20 riwayat."""

    def __init__(
        self,
        profile: Any = None,
        tables: Any = None,
        layout: Any = None,
        *,
        helpers: Any = None,
        sifat_engine: Optional[ProfileSifatEngine] = None,
    ):
        self.profile = profile
        self.tables = tables
        self.layout = layout
        self.helpers = helpers
        if isinstance(profile, Mapping):
            self.profile_id = profile.get("id")
        else:
            self.profile_id = getattr(profile, "id", None)
        if sifat_engine is None:
            sifat_engine = ProfileSifatEngine(
                tables, helpers, profile=profile if isinstance(profile, Mapping) else None,
                profile_id=self.profile_id,
            )
        self.sifat_engine = sifat_engine

        self.n_letters = int(getattr(layout, "n_letters", 41))
        self.idx_haraka_start = int(getattr(layout, "idx_haraka_start", 41))
        self.n_harakat = int(getattr(layout, "n_harakat", 13))
        self.idx_sifat_start = int(getattr(layout, "idx_sifat_start", 57))
        self.n_sifat = int(getattr(layout, "n_sifat", 6))
        self.idx_rule_start = int(getattr(layout, "idx_rule_start", 63))
        self.rule_names: Tuple[str, ...] = tuple(getattr(layout, "rule_names", ()))
        self.rule_to_index: Dict[str, int] = {
            name: i for i, name in enumerate(self.rule_names)
        }
        self.qalqalah_letters = _qalqalah_letters(tables, profile)
        self.wasl_values = _wasl_values(tables, profile)
        self.waqf_tarqeeq_words = _waqf_tarqeeq_words(tables, profile)
        self.letter_to_index, self.sifat_map = _letter_tables()

    # ------------------------------------------------------------------
    # Vector slice helpers
    # ------------------------------------------------------------------
    def _haraka_state(self, vec: np.ndarray) -> Optional[str]:
        h = vec[self.idx_haraka_start : self.idx_haraka_start + self.n_harakat]
        if h.size != self.n_harakat or float(np.max(h)) <= 0:
            return None
        idx = int(np.argmax(h))
        helper = self.helpers
        if helper is not None:
            table = getattr(helper, "index_to_haraka_state", None)
            if isinstance(table, Mapping) and idx in table:
                return str(table[idx])
        return _HARAKA_STATES[idx] if idx < len(_HARAKA_STATES) else None

    def _base_state(self, state: Optional[str]) -> Optional[str]:
        """State without shadda composition (legacy decode_haraka base)."""
        if state is None:
            return None
        if state.endswith("_shadda"):
            return state[: -len("_shadda")]
        return state

    def _set_haraka(self, vec: np.ndarray, state: Optional[str]) -> None:
        h_slice = slice(self.idx_haraka_start, self.idx_haraka_start + self.n_harakat)
        if state is None:
            vec[h_slice] = 0.0
            return
        helper = self.helpers
        if helper is not None:
            table = getattr(helper, "harakat_vectors", None)
            if isinstance(table, Mapping) and state in table:
                vec[h_slice] = table[state]
                return
            decode_map = getattr(helper, "index_to_haraka_state", None)
            if isinstance(decode_map, Mapping):
                for idx, name in decode_map.items():
                    if name == state:
                        vec[h_slice] = 0.0
                        vec[self.idx_haraka_start + int(idx)] = 1.0
                        return
        idx = _HARAKA_INDEX.get(state)
        vec[h_slice] = 0.0
        if idx is not None:
            vec[self.idx_haraka_start + idx] = 1.0

    def _set_letter(self, vec: np.ndarray, letter: str) -> None:
        vec[: self.n_letters] = 0.0
        li = self.letter_to_index.get(letter)
        if li is not None and li < self.n_letters:
            vec[li] = 1.0
        vec[
            self.idx_sifat_start : self.idx_sifat_start + self.n_sifat
        ] = _encode_sifat(self.sifat_map.get(letter, {}))

    def _rule_index(self, rule: Any) -> Optional[int]:
        if isinstance(rule, (int, np.integer)):
            return int(rule)
        return self.rule_to_index.get(str(rule))

    def _flag_on(self, vec: np.ndarray, rule: Any) -> bool:
        ri = self._rule_index(rule)
        return ri is not None and vec[self.idx_rule_start + ri] > 0

    def _set_flag(self, vec: np.ndarray, rule: Any, enabled: bool) -> None:
        ri = self._rule_index(rule)
        if ri is not None:
            vec[self.idx_rule_start + ri] = 1.0 if enabled else 0.0

    def _is_madd_carrier(
        self, vec: np.ndarray, letter: str, preceding_state: Optional[str]
    ) -> bool:
        if self._flag_on(vec, "madd_2") or self._haraka_state(vec) == "madd":
            return True
        if self._haraka_state(vec) is not None:
            return False
        if letter in {"ا", "ى", "ٰ"}:
            return True
        if letter == "و":
            return preceding_state in ("damma", "damma_shadda")
        if letter == "ي":
            return preceding_state in ("kasra", "kasra_shadda")
        return False

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def compute(
        self,
        embeddings: Sequence[np.ndarray],
        ayah: Any,
        result: Any,
        *,
        context: Any = None,
    ) -> SecondaryVariants:
        tokens = list(getattr(ayah, "tokens", []) or [])
        n = len(embeddings)
        letters = [
            str(getattr(tok, "letter", tok)) for tok in tokens[:n]
        ] if tokens else [str(getattr(t, "letter", t)) for t in range(n)]
        if len(letters) < n:
            letters = list(letters) + [""] * (n - len(letters))

        words_obj = list(getattr(ayah, "words", []) or [])
        if words_obj:
            word_idxs: List[List[int]] = []
            for w in words_obj:
                first = int(getattr(w, "first", -1))
                last = int(getattr(w, "last", -1))
                if 0 <= first <= last:
                    word_idxs.append(list(range(first, last + 1)))
            words = word_idxs
        else:
            # derive from token word_idx
            words = []
            cur: List[int] = []
            cur_w = None
            for i, tok in enumerate(tokens[:n]):
                wi = getattr(tok, "word_idx", None)
                if wi != cur_w and cur:
                    words.append(cur)
                    cur = []
                cur.append(i)
                cur_w = wi
            if cur:
                words.append(cur)

        cross_stop_raw = getattr(result, "cross_stop", {}) or {}
        cross_start_raw = getattr(result, "cross_start", {}) or {}
        cross_stop = {
            int(k): {self._rule_key(v) for v in (vals or ())}
            for k, vals in cross_stop_raw.items()
        }
        cross_start = {
            int(k): {self._rule_key(v) for v in (vals or ())}
            for k, vals in cross_start_raw.items()
        }
        stop_restore = dict(getattr(result, "stop_restore_haraka", {}) or {})
        start_restore = dict(getattr(result, "start_restore_haraka", {}) or {})
        action_tables = getattr(result, "action_tables", None) or {}

        stop_variants: Dict[int, np.ndarray] = {}
        start_variants: Dict[int, np.ndarray] = {}
        for w_num, idxs in enumerate(words):
            if not idxs:
                continue
            next_word = words[w_num + 1] if w_num + 1 < len(words) else None
            next_first_letter = letters[next_word[0]] if next_word else None
            is_last_word = w_num == len(words) - 1
            self._collect(
                stop_variants,
                self._stop_word(
                    embeddings, letters, list(idxs), cross_stop,
                    next_first_letter, is_last_word,
                ),
                embeddings,
            )
            self._collect(
                start_variants,
                self._start_word(embeddings, letters, list(idxs), cross_start),
                embeddings,
            )

        # --- stop-side restore + profile patches ---------------------------
        for idx, state in stop_restore.items():
            idx = int(idx)
            if not (0 <= idx < n):
                continue

            def _stop_fix(vec, st=state):
                self._set_haraka(vec, st)
                self._set_flag(vec, "naql", False)
                self._set_flag(vec, "idghaam_kabeer", False)

            self._patch(stop_variants, embeddings, idx, _stop_fix)

        # silat mīm al-jamʿ stop + trailing silah glyph silencing
        for idxs in words:
            if not idxs:
                continue
            silat_mims: List[int] = []
            for i in idxs:
                if letters[i] == "م" and self._flag_on(embeddings[i], "silat_mim_jam"):
                    silat_mims.append(i)
            trailing = None
            last = idxs[-1]
            if (
                letters[last] in SMALL_SILA_LETTERS
                and len(idxs) >= 2
                and letters[idxs[-2]] == "م"
            ):
                trailing = last
                if not silat_mims:
                    silat_mims.append(idxs[-2])
            for mi in silat_mims:
                def _mim_fix(vec, i=mi):
                    for rule in SILAT_CLEAR_RULES:
                        self._set_flag(vec, rule, False)
                    if letters[i] == "م":
                        self._set_haraka(vec, "sukun")

                self._patch(stop_variants, embeddings, mi, _mim_fix)
            if trailing is not None:
                def _glyph_fix(vec):
                    self._set_haraka(vec, None)
                    for rule in MADD_RULE_NAMES + ("madd_badal",):
                        self._set_flag(vec, rule, False)
                    self._set_flag(vec, "silent", True)

                self._patch(stop_variants, embeddings, trailing, _glyph_fix)

        # on_stop actions (per-token resolved or keyed by vector rule)
        self._apply_actions(
            stop_variants, embeddings, words, letters, cross_stop,
            action_tables, "on_stop",
        )

        # --- start-side restore + on_start actions -------------------------
        for idx, state in start_restore.items():
            idx = int(idx)
            if not (0 <= idx < n):
                continue

            def _start_fix(vec, st=state):
                self._set_haraka(vec, st)
                self._set_flag(vec, "silent", False)
                self._set_flag(vec, "naql", False)

            self._patch(start_variants, embeddings, idx, _start_fix)

        self._apply_actions(
            start_variants, embeddings, words, letters, cross_start,
            action_tables, "on_start",
        )

        # --- stop sifat re-eval (modified words) ---------------------------
        self._reapply_sifat_for_variants(
            stop_variants, embeddings, letters, words, stage="stop"
        )
        # --- start sifat re-eval for all 20 (H-04) -------------------------
        self._reapply_sifat_for_variants(
            start_variants, embeddings, letters, words, stage="start"
        )

        # drop no-op variants
        for i in list(stop_variants):
            if np.array_equal(stop_variants[i], embeddings[i]):
                stop_variants.pop(i, None)
        for i in list(start_variants):
            if np.array_equal(start_variants[i], embeddings[i]):
                start_variants.pop(i, None)
        return SecondaryVariants(stop_variants=stop_variants, start_variants=start_variants)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _rule_key(self, rule: Any) -> str:
        if isinstance(rule, (int, np.integer)):
            ri = int(rule)
            if 0 <= ri < len(self.rule_names):
                return self.rule_names[ri]
            return str(rule)
        return str(rule)

    def _patch(self, variants, embeddings, idx: int, mutate) -> None:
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

    @staticmethod
    def _collect(
        target: Dict[int, np.ndarray],
        pool: Dict[int, np.ndarray],
        embeddings: Sequence[np.ndarray],
    ) -> None:
        for i, vec in pool.items():
            if not np.array_equal(vec, embeddings[i]):
                target[i] = vec

    def _apply_action_map(self, vec: np.ndarray, action: Mapping[str, Any]) -> None:
        for rule in action.get("clear_flag", []) or []:
            self._set_flag(vec, rule, False)
        for rule in action.get("set_flag", []) or []:
            self._set_flag(vec, rule, True)
        if "haraka_override" in action:
            self._set_haraka(vec, action.get("haraka_override"))
        # metadata / clear_metadata are primary-result annotations; variants
        # only carry vectors (documented).

    def _apply_actions(
        self,
        variants: Dict[int, np.ndarray],
        embeddings: Sequence[np.ndarray],
        words: Sequence[Sequence[int]],
        letters: Sequence[str],
        cross_map: Dict[int, Set[str]],
        action_tables: Any,
        action_key: str,
    ) -> None:
        table = None
        if isinstance(action_tables, Mapping):
            table = action_tables.get(action_key)
        if not isinstance(table, Mapping) or not table:
            return
        # Two supported shapes:
        #   per-token: {token_idx(int): action_map | [action_map, ...]}
        #   keyed by rule (vector rule name / rule id): {rule: action_map}
        per_token = all(isinstance(k, int) for k in table.keys())
        for idxs in words:
            for i in idxs:
                actions: List[Mapping[str, Any]] = []
                if per_token:
                    entry = table.get(i)
                    if isinstance(entry, Mapping):
                        actions.append(entry)
                    elif isinstance(entry, (list, tuple)):
                        actions.extend(e for e in entry if isinstance(e, Mapping))
                else:
                    for rule in sorted(cross_map.get(i, ()) or ()):
                        act = table.get(rule)
                        if isinstance(act, Mapping):
                            actions.append(act)
                for action in actions:
                    self._patch(
                        variants, embeddings, i,
                        lambda vec, a=action: self._apply_action_map(vec, a),
                    )

    def _reapply_sifat_for_variants(
        self,
        variants: Dict[int, np.ndarray],
        embeddings: Sequence[np.ndarray],
        letters: Sequence[str],
        words: Sequence[Sequence[int]],
        *,
        stage: str,
    ) -> None:
        for idxs in words:
            if not idxs:
                continue
            word_idxs = list(idxs)
            if not any(i in variants for i in word_idxs):
                continue
            first, last = word_idxs[0], word_idxs[-1]
            window = [
                (variants[i] if i in variants else embeddings[i]).copy()
                for i in range(first, last + 1)
            ]
            win_letters = [letters[i] for i in range(first, last + 1)]
            wasl = [embeddings[i] for i in range(first, last + 1)]
            self.sifat_engine.apply(
                window,
                win_letters,
                self.layout,
                word_last_indices={len(window) - 1},
                wasl_embeddings=wasl,
                stage=stage,
            )
            for off, vec in enumerate(window):
                i = first + off
                if np.array_equal(vec, embeddings[i]):
                    variants.pop(i, None)
                else:
                    variants[i] = vec

    # ------------------------------------------------------------------
    # STOP (WAQF)
    # ------------------------------------------------------------------
    def _stop_word(
        self,
        embeddings: Sequence[np.ndarray],
        letters: Sequence[str],
        idxs: List[int],
        cross_stop: Dict[int, Set[str]],
        next_first_letter: Optional[str],
        is_last_word: bool,
    ) -> Dict[int, np.ndarray]:
        pool: Dict[int, np.ndarray] = {}

        def cur(i: int) -> np.ndarray:
            return pool.get(i, embeddings[i])

        def mut(i: int) -> np.ndarray:
            if i not in pool:
                pool[i] = embeddings[i].copy()
            return pool[i]

        # (8) Clear rules whose spans continue into the next word / ayah.
        for i in idxs:
            rule_names = cross_stop.get(i)
            if not rule_names:
                continue
            for name in sorted(rule_names):
                if not self._flag_on(cur(i), name):
                    continue
                vec = mut(i)
                self._set_flag(vec, name, False)
                if name == "madd_munfasil":
                    self._set_flag(vec, "madd_2", True)
                elif (
                    name in NASAL_ASSIMILATION_RULES
                    and letters[i] in {"ن", "م"}
                    and self._haraka_state(vec) is None
                ):
                    self._set_haraka(vec, "sukun")

        # word-final nasal rules cleared (incl. letter before tanwīn seat)
        final_letters = [idxs[-1]]
        if len(idxs) >= 2 and letters[idxs[-1]] in MADD_SEAT_LETTERS:
            final_letters.append(idxs[-2])
        for i in final_letters:
            for rule in WORD_FINAL_NASAL_RULES:
                if self._flag_on(cur(i), rule):
                    self._set_flag(mut(i), rule, False)
        # trailing madd_munfasil on final madd run reverts to madd_2
        for i in reversed(idxs):
            if letters[i] not in MADD_LETTERS:
                break
            if self._flag_on(cur(i), "madd_munfasil"):
                vec = mut(i)
                self._set_flag(vec, "madd_munfasil", False)
                self._set_flag(vec, "madd_2", True)

        last = idxs[-1]
        letter_last = letters[last]
        effective_final = last
        final_letter = letter_last
        state = self._haraka_state(cur(last))
        base_state = self._base_state(state)
        ended_sakin = False

        # (6) Hāʾ ṣila
        if (
            letter_last in SMALL_SILA_LETTERS
            and len(idxs) >= 2
            and letters[idxs[-2]] == "ه"
        ):
            vec = mut(last)
            self._set_haraka(vec, None)
            for madd_rule in MADD_RULE_NAMES:
                self._set_flag(vec, madd_rule, False)
            self._set_flag(vec, "silent", True)
            self._set_haraka(mut(idxs[-2]), "sukun")
            effective_final = idxs[-2]
            final_letter = "ه"
            ended_sakin = True
        # (3) Tāʾ marbūṭa → hāʾ sākinah
        elif letter_last == "ة":
            vec = mut(last)
            self._set_letter(vec, "ه")
            self._set_haraka(vec, "sukun")
            final_letter = "ه"
            ended_sakin = True
        # (2) Madd al-ʿiwaḍ with written seat
        elif (
            letter_last in MADD_SEAT_LETTERS
            and len(idxs) >= 2
            and self._base_state(self._haraka_state(cur(idxs[-2]))) == "fathatan"
        ):
            self._set_haraka(mut(idxs[-2]), "fatha")
            vec = mut(last)
            self._set_flag(vec, "silent", False)
            self._set_flag(vec, "madd_2", True)
            ended_sakin = False
        # (2) Madd al-ʿiwaḍ without seat
        elif base_state == "fathatan":
            vec = mut(last)
            self._set_haraka(vec, "madd")
            self._set_flag(vec, "madd_2", True)
            ended_sakin = False
        # (7) Un-silence a word-final long vowel muted by next word's hamzat waṣl
        elif (
            letter_last in {"ا", "ى", "ي", "ٰ"}
            and state is None
            and (next_first_letter == "ٱ" or is_last_word)
            and self._flag_on(cur(last), "silent")
        ):
            vec = mut(last)
            self._set_flag(vec, "silent", False)
            self._set_flag(vec, "madd_2", True)
            ended_sakin = False
        # (1) Sukūn ʿāriḍ
        elif state in {"fatha", "kasra", "damma", "kasratan", "dammatan"}:
            prev_state = (
                self._haraka_state(cur(idxs[-2])) if len(idxs) >= 2 else None
            )
            if state in {"fatha", "kasra", "damma"} and (
                (
                    letter_last in {"ي", "ى", "ۦ"}
                    and prev_state in {"kasra", "kasra_shadda"}
                )
                or (
                    letter_last in {"و", "ۥ"}
                    and prev_state in {"damma", "damma_shadda"}
                )
            ):
                vec = mut(last)
                self._set_haraka(vec, "madd")
                self._set_flag(vec, "madd_2", True)
            else:
                self._set_haraka(mut(last), "sukun")
            ended_sakin = True
        elif state in {"fatha_shadda", "kasra_shadda", "damma_shadda"}:
            self._set_haraka(mut(last), "sukun_shadda")
            ended_sakin = True
        else:
            ended_sakin = state in {"sukun", "sukun_zero", "sukun_shadda"}

        if ended_sakin:
            # (4) Qalqalah kubrā on the audible final letter
            if final_letter in self.qalqalah_letters and not self._flag_on(
                cur(effective_final), "qalqalah"
            ):
                self._set_flag(mut(effective_final), "qalqalah", True)
            # (5) Madd ʿāriḍ lil-sukūn on the madd letter before the final
            pos = idxs.index(effective_final)
            if pos > 0:
                prev_i = idxs[pos - 1]
                prev_vec = cur(prev_i)
                before_state = (
                    self._haraka_state(cur(idxs[pos - 2])) if pos > 1 else None
                )
                is_leen = (
                    letters[prev_i] in {"و", "ي"}
                    and self._haraka_state(prev_vec) in ("sukun", "sukun_zero")
                    and self._base_state(before_state) == "fatha"
                )
                if (
                    is_leen
                    or self._is_madd_carrier(prev_vec, letters[prev_i], before_state)
                ) and not self._flag_on(prev_vec, "silent"):
                    vec = mut(prev_i)
                    self._set_flag(vec, "madd_2", False)
                    self._set_flag(vec, "madd_246", True)
        return pool

    # ------------------------------------------------------------------
    # START (IBTIDĀʾ)
    # ------------------------------------------------------------------
    def _start_word(
        self,
        embeddings: Sequence[np.ndarray],
        letters: Sequence[str],
        idxs: List[int],
        cross_start: Dict[int, Set[str]],
    ) -> Dict[int, np.ndarray]:
        pool: Dict[int, np.ndarray] = {}

        def cur(i: int) -> np.ndarray:
            return pool.get(i, embeddings[i])

        def mut(i: int) -> np.ndarray:
            if i not in pool:
                pool[i] = embeddings[i].copy()
            return pool[i]

        first = idxs[0]

        # (2) Drop rules whose spans began in the previous word.
        for i in idxs:
            rule_names = cross_start.get(i)
            if not rule_names:
                continue
            for name in sorted(rule_names):
                if not self._flag_on(cur(i), name):
                    continue
                self._set_flag(mut(i), name, False)
        # Drop the written idghām shadda on the first letter when starting here.
        if first in cross_start:
            state = self._haraka_state(cur(first))
            if state and state.endswith("_shadda"):
                self._set_haraka(mut(first), state[: -len("_shadda")])

        # (1) Hamzat waṣl vocalization
        if letters[first] == "ٱ":
            haraka = self._hamzat_wasl_haraka(embeddings, letters, idxs)
            vec = mut(first)
            self._set_letter(vec, "أ")
            self._set_haraka(vec, haraka)
            self._set_flag(vec, "hamzat_wasl", False)
            self._set_flag(vec, "silent", False)
            # Ibdāl: following sākin hamza becomes the matching madd letter.
            if len(idxs) >= 2 and letters[idxs[1]] in HAMZA_LETTERS:
                second_state = self._haraka_state(cur(idxs[1]))
                if second_state in (None, "sukun", "sukun_zero"):
                    madd_letter = {"kasra": "ي", "damma": "و", "fatha": "ا"}[haraka]
                    vec2 = mut(idxs[1])
                    self._set_letter(vec2, madd_letter)
                    self._set_haraka(vec2, None)
                    self._set_flag(vec2, "madd_2", True)
        return pool

    def _hamzat_wasl_haraka(
        self,
        embeddings: Sequence[np.ndarray],
        letters: Sequence[str],
        idxs: List[int],
    ) -> str:
        skeleton = "".join(letters[i] for i in idxs)
        kasra_nouns = tuple(self.wasl_values.get("wasl_kasra_nouns", WASL_KASRA_NOUN_PREFIXES))
        damma_exc = tuple(self.wasl_values.get("wasl_damma_exceptions", WASL_DAMMA_EXCEPTIONS))
        lam_verbs = tuple(self.wasl_values.get("wasl_lam_verbs", WASL_LAM_VERB_PREFIXES))
        if kasra_nouns and skeleton.startswith(kasra_nouns):
            return "kasra"
        if damma_exc and skeleton.startswith(damma_exc):
            return "kasra"
        if (
            len(idxs) >= 2
            and letters[idxs[1]] == "ل"
            and not (lam_verbs and skeleton.startswith(lam_verbs))
        ):
            return "fatha"
        if len(idxs) >= 2:
            second_state = self._haraka_state(embeddings[idxs[1]])
            if second_state and second_state.endswith("_shadda"):
                return "damma" if second_state == "damma_shadda" else "kasra"
        if len(idxs) >= 3:
            third_state = self._haraka_state(embeddings[idxs[2]])
            if third_state in ("damma", "damma_shadda", "dammatan"):
                return "damma"
        return "kasra"


__all__ = [
    "SecondaryEngine",
    "SecondaryVariants",
    "NASAL_ASSIMILATION_RULES",
    "QALQALAH_LETTERS",
    "MADD_RULE_NAMES",
]
