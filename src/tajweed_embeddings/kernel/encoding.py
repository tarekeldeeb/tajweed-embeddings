"""Vector encoder + embedding assembly (architecture §4.4)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .layout import LAYOUT_V3, LayoutSpec
from .tokenizer import encode_pause_bits
from .types import EffectiveAyah, RuleResult

HARAKA_STATES: Tuple[str, ...] = (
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
_HARAKA_INDEX = {s: i for i, s in enumerate(HARAKA_STATES)}
_HARAKA_EYE = np.eye(len(HARAKA_STATES), dtype=float)

# Sifat bit layout (matches SifatEmbedder.encode):
# [jahr, strength_bit0, strength_bit1, isti'la, infitah, idhlaq]
SIFAT_BIT_INDEX = {
    "jahr": 0,
    "strength_0": 1,
    "strength_1": 2,
    "isti_la": 3,
    "infitah": 4,
    "idhlaq": 5,
    "hams": 0,
    "istifal": 3,
    "itbaq": 4,
    "ismat": 5,
}


def _hget(helpers: Any, name: str, default: Any = None) -> Any:
    if helpers is None:
        return default
    if isinstance(helpers, Mapping):
        return helpers.get(name, default)
    return getattr(helpers, name, default)


def encode_sifat_bits(s_dict: Mapping[str, Any]) -> np.ndarray:
    """Encode raw ṣifāt dict into 6-bit vector (SifatEmbedder-compatible)."""
    def _f(v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    vec = np.zeros(6, dtype=float)
    s = s_dict or {}
    vec[0] = 1.0 if _f(s.get("jahr", 0)) > 0 else 0.0
    shiddah = _f(s.get("shiddah", 0))
    tawassut = _f(s.get("tawassut", 0))
    rikhwah = _f(s.get("rikhwah", 0))
    state = 2 if shiddah > 0 else (1 if tawassut > 0 else 0)
    vec[1] = state & 1
    vec[2] = (state >> 1) & 1
    vec[3] = 1.0 if _f(s.get("isti'la", 0)) > 0 else 0.0
    vec[4] = 1.0 if _f(s.get("infitah", 0)) > 0 else 0.0
    vec[5] = 1.0 if _f(s.get("idhlaq", 0)) > 0 else 0.0
    return vec


def _extract_sifat_dict(sifat_entry: Any) -> Mapping[str, Any]:
    if isinstance(sifat_entry, Mapping):
        inner = sifat_entry.get("sifat")
        if isinstance(inner, Mapping):
            return inner
        return sifat_entry
    return {}


class VectorEncoder:
    """Encodes an EffectiveAyah + RuleResult into 97-dim primary vectors."""

    def __init__(
        self,
        layout: LayoutSpec = LAYOUT_V3,
        helpers: Any = None,
        sifat_engine: Any = None,
        *,
        profile: Any = None,
        tables: Any = None,
    ):
        self.layout = layout
        self.helpers = helpers
        self.sifat_engine = sifat_engine
        self.profile = profile
        self.tables = tables
        self.letters: List[str] = list(_hget(helpers, "letters", []) or [])
        self.letter_to_index: Dict[str, int] = dict(
            _hget(helpers, "letter_to_index", None)
            or {ch: i for i, ch in enumerate(self.letters)}
        )
        self.sifat: Dict[str, Any] = dict(_hget(helpers, "sifat", {}) or {})

    def _letter_index(self, glyph: str) -> int:
        idx = self.letter_to_index.get(glyph)
        if idx is not None:
            return int(idx)
        if glyph == "آ":
            return int(self.letter_to_index.get("ا", 0))
        return 0

    def encode(
        self,
        ayah: EffectiveAyah,
        result: Optional[RuleResult] = None,
        *,
        add_end_pause: bool = True,
    ) -> List[np.ndarray]:
        layout = self.layout
        tokens = ayah.tokens
        n = len(tokens)
        dim = layout.embedding_dim
        embeddings: List[np.ndarray] = []
        rule_start = layout.idx_rule_start
        haraka_start = layout.idx_haraka_start
        pause_start = layout.idx_pause_start
        sifat_start = layout.idx_sifat_start
        n_pause = layout.n_pause
        n_sifat = layout.n_sifat
        n_harakat = layout.n_harakat
        n_rules = layout.n_rules

        haraka_overrides = result.haraka_overrides if result is not None else {}
        sifat_bits = result.sifat_bits if result is not None else {}
        flags = result.flags if result is not None else None
        letter_identity = result.letter_identity if result is not None else None

        for i, tok in enumerate(tokens):
            vec = np.zeros(dim, dtype=float)
            glyph = tok.letter
            if letter_identity is not None and i < len(letter_identity) and letter_identity[i]:
                glyph = letter_identity[i]
            vec[self._letter_index(glyph)] = 1.0

            state = haraka_overrides.get(i, tok.haraka) if i in haraka_overrides else tok.haraka
            if state is not None and state in _HARAKA_INDEX:
                vec[haraka_start : haraka_start + n_harakat] = _HARAKA_EYE[_HARAKA_INDEX[state]]
            else:
                vec[haraka_start : haraka_start + n_harakat] = 0.0

            # Pause slice: explicit glyph / resolved token category, with
            # word-boundary (1) and ayah-end (5) defaults when not explicit.
            cat = int(tok.pause_category)
            if not tok.pause_explicit:
                if i == n - 1:
                    cat = 5 if add_end_pause else (
                        1 if tok.pos_in_word == tok.word_len - 1 else 0
                    )
                elif tok.pos_in_word == tok.word_len - 1 and cat == 0:
                    cat = 1
            vec[pause_start : pause_start + n_pause] = np.array(
                encode_pause_bits(cat), dtype=float
            )

            entry = self.sifat.get(tok.letter, {})
            svec = encode_sifat_bits(_extract_sifat_dict(entry))
            over = sifat_bits.get(i)
            if over:
                for bit, val in over.items():
                    bi = SIFAT_BIT_INDEX.get(str(bit))
                    if bi is not None and bi < n_sifat:
                        svec[bi] = float(val)
            vec[sifat_start : sifat_start + n_sifat] = svec

            if flags is not None and i < len(flags):
                row = flags[i]
                m = min(n_rules, len(row))
                if m > 0:
                    vec[rule_start : rule_start + m] = np.asarray(row[:m], dtype=float)

            embeddings.append(vec)

        # Contextual sifat stage (kernel/sifat.py or fallback adapter).
        if self.sifat_engine is not None and n > 0:
            word_last = {t.idx for t in tokens if t.pos_in_word == t.word_len - 1}
            self._apply_sifat_engine(embeddings, list(tokens), word_last)

        return embeddings

    def _apply_sifat_engine(self, embeddings: List[np.ndarray], tokens: list, word_last: Set[int]) -> None:
        engine = self.sifat_engine
        apply_fn = getattr(engine, "apply", None)
        if not callable(apply_fn):
            return
        layout = self.layout
        try:
            apply_fn(
                embeddings,
                tokens,
                layout,
                word_last_indices=word_last,
                stage="primary",
            )
        except TypeError:
            # Legacy SifatEditor-style callable signature
            try:
                letters = [t.letter for t in tokens]
                apply_fn(
                    embeddings,
                    letters,
                    layout.idx_haraka_start,
                    layout.n_harakat,
                    layout.idx_sifat_start,
                    word_last,
                )
            except Exception:
                pass
        except Exception:
            pass


def assemble_embedding(
    embeddings: Sequence[np.ndarray],
    *,
    ayah: EffectiveAyah,
    result: Optional[RuleResult],
    profile: Any,
    layout: LayoutSpec = LAYOUT_V3,
    engine_info: Optional[Mapping[str, Any]] = None,
    stop_variants: Optional[Mapping[int, np.ndarray]] = None,
    start_variants: Optional[Mapping[int, np.ndarray]] = None,
    words: Optional[Sequence[Tuple[int, int]]] = None,
    trace: Any = None,
    rule_set_version: Optional[str] = None,
):
    """Assemble a TajweedEmbedding from encoded vectors and metadata."""
    from ..embedder.embedding import TajweedEmbedding

    if words is None:
        words = [(w.first, w.last) for w in ayah.words]
    madd_policy = {}
    if profile is not None:
        madd_policy = dict(getattr(profile, "madd_policy", None) or {})
        if not madd_policy and isinstance(profile, Mapping):
            madd_policy = dict(profile.get("madd_policy") or {})
    return TajweedEmbedding(
        list(embeddings),
        words=list(words),
        stop_variants=dict(stop_variants or {}),
        start_variants=dict(start_variants or {}),
        riwayah=ayah.riwayah,
        layout_version=layout.version,
        madd_policy=madd_policy,
        optional_faces=(result.optional_faces if result is not None else {}),
        rule_metadata=(result.rule_metadata if result is not None else {}),
        rule_set_version=rule_set_version,
        engine_info=dict(engine_info or {}),
        trace=(trace if trace is not None else (result.trace if result is not None else None)),
    )


__all__ = [
    "VectorEncoder",
    "assemble_embedding",
    "encode_sifat_bits",
    "HARAKA_STATES",
    "SIFAT_BIT_INDEX",
]
