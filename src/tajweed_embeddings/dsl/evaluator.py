"""RuleEngine: stage loop, predicate index, conflicts, effects and trace."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..kernel.hints import HintsDoc
from ..kernel.keys import lex_key, loose_key, stem_key
from ..kernel.layout import LAYOUT_V3, LayoutSpec
from ..kernel.tokenizer import TokenStream, default_letters, parse_canonical
from ..kernel.types import (
    AyahContext,
    EffectiveAyah,
    EngineInfo,
    RuleResult,
    Token,
    TraceDocument,
    TraceEvent,
    Word,
)
from .conflicts import ExclusiveGroupSpec, resolve_stage
from .effects import apply_effects
from .models import CompiledProfile, CompiledRulePack, Effect, RuleDoc
from .predicates import (
    BUILTIN_LETTER_CLASSES,
    MUQATTAAT_SURAHS_FALLBACK,
    MUQATTAAT_WORDS_FALLBACK,
    evaluate_where,
    compile_when,
)
from ..kernel.trace import TraceCollector, normalize_trace_level

_SHADDA_STATES = {"fatha", "kasra", "damma", "sukun"}


def _compose_shadda(cur: Optional[str]) -> Optional[str]:
    if cur in ("fatha", "kasra", "damma"):
        return cur + "_shadda"
    if cur == "sukun":
        return "sukun_shadda"
    if cur is None:
        return "sukun_shadda"
    return cur


class RuleEvalState:
    """Mutable evaluation state for one ayah; finalized into RuleResult."""

    def __init__(self, ayah: EffectiveAyah, rulepack: CompiledRulePack, layout: LayoutSpec):
        self.ayah = ayah
        self.rulepack = rulepack
        self.layout = layout
        self.rule_to_index: Dict[str, int] = layout.rule_to_index
        self.n_rules = layout.n_rules
        n = len(ayah.tokens)
        self.flags: List[np.ndarray] = [
            np.zeros(self.n_rules, dtype=np.uint8) for _ in range(n)
        ]
        self.haraka_overrides: Dict[int, Optional[str]] = {}
        self.cross_stop: Dict[int, Set[str]] = {}
        self.cross_start: Dict[int, Set[str]] = {}
        self.stop_restore_haraka: Dict[int, str] = {}
        self.start_restore_haraka: Dict[int, str] = {}
        self.optional_faces: Dict[int, List[dict]] = {}
        self.rule_metadata: Dict[int, Dict[str, Any]] = {}
        self.letter_identity: List[str] = [t.letter for t in ayah.tokens]
        self.next_cross_start: Set[str] = set()
        self.next_haraka_overrides: Dict[int, Optional[str]] = {}
        self.sifat_bits: Dict[int, Dict[str, int]] = {}
        self.shadda_targets: Set[int] = set()
        self.blocked: Set[Tuple[int, str]] = set()
        self.blockers: Dict[Tuple[int, str], str] = {}

    # -- flags --------------------------------------------------------------
    def set_flag(self, idx: int, rule: str) -> str:
        ri = self.rule_to_index.get(rule)
        if ri is None or not (0 <= idx < len(self.flags)):
            return "unknown_rule"
        if self.flags[idx][ri] > 0:
            return "already_set"
        self.flags[idx][ri] = 1
        return "applied"

    def clear_flag(self, idx: int, rule: str) -> bool:
        ri = self.rule_to_index.get(rule)
        if ri is None or not (0 <= idx < len(self.flags)):
            return False
        self.flags[idx][ri] = 0
        return True

    def flag_is(self, idx: int, rule: str) -> bool:
        ri = self.rule_to_index.get(rule)
        return bool(ri is not None and 0 <= idx < len(self.flags) and self.flags[idx][ri] > 0)

    # -- haraka / shadda ----------------------------------------------------
    def haraka_override(self, idx: int, state: Optional[str]) -> None:
        if 0 <= idx < len(self.flags):
            self.haraka_overrides[idx] = state

    def add_shadda(self, idx: int) -> str:
        if not (0 <= idx < len(self.flags)):
            return "no_target"
        cur = self.haraka_overrides.get(idx, self.ayah.tokens[idx].haraka)
        new = _compose_shadda(cur)
        if new == cur:
            self.shadda_targets.add(idx)
            return "already_shadda"
        self.haraka_overrides[idx] = new
        self.shadda_targets.add(idx)
        return "applied"

    def is_shadda_target(self, idx: int) -> bool:
        return idx in self.shadda_targets

    def set_sifat_bit(self, idx: int, bit: str, value: int) -> None:
        if 0 <= idx < len(self.flags):
            self.sifat_bits.setdefault(idx, {})[str(bit)] = int(value)

    def set_letter(self, idx: int, glyph: str) -> None:
        if 0 <= idx < len(self.letter_identity):
            self.letter_identity[idx] = str(glyph)

    # -- cross maps ---------------------------------------------------------
    def add_cross_stop(self, idx: int, rule: str) -> None:
        if 0 <= idx < len(self.flags):
            self.cross_stop.setdefault(idx, set()).add(str(rule))

    def add_cross_start(self, idx: int, rule: str) -> None:
        if 0 <= idx < len(self.flags):
            self.cross_start.setdefault(idx, set()).add(str(rule))

    def add_next_cross_start(self, rule: str) -> None:
        self.next_cross_start.add(str(rule))

    def add_stop_restore(self, idx: int, state: Optional[str]) -> None:
        if 0 <= idx < len(self.flags) and state is not None:
            self.stop_restore_haraka[idx] = str(state)

    def add_start_restore(self, idx: int, state: Optional[str]) -> None:
        if 0 <= idx < len(self.flags) and state is not None:
            self.start_restore_haraka[idx] = str(state)

    def add_next_haraka_override(self, idx: int, state: Optional[str]) -> None:
        self.next_haraka_overrides[int(idx)] = state

    # -- metadata / faces / suppression -------------------------------------
    def add_metadata(self, idx: int, key: str, value: Any) -> None:
        if 0 <= idx < len(self.flags):
            self.rule_metadata.setdefault(idx, {})[str(key)] = copy.deepcopy(value)

    def add_optional_face(self, idx: int, entry: Mapping[str, Any]) -> None:
        if not (0 <= idx < len(self.flags)) or not isinstance(entry, Mapping):
            return
        ent = copy.deepcopy(dict(entry))
        self.optional_faces.setdefault(idx, []).append(ent)

    def block_rule(self, idx: int, rule_id: str, blocker: Optional[str] = None) -> None:
        key = (int(idx), str(rule_id))
        self.blocked.add(key)
        if blocker:
            self.blockers[key] = str(blocker)

    def is_blocked(self, idx: int, rule_id: str) -> bool:
        return (int(idx), str(rule_id)) in self.blocked

    def blocker_of(self, idx: int, rule_id: str) -> Optional[str]:
        return self.blockers.get((int(idx), str(rule_id)))

    def clear_suppressed_rule(self, idx: int, rule_id: str) -> None:
        rd = self.rulepack.by_id.get(rule_id)
        if rd is not None and rd.rule:
            self.clear_flag(idx, rd.rule)

    # -- finalize -----------------------------------------------------------
    def finalize(self) -> RuleResult:
        faces: Dict[int, List[dict]] = {}
        for idx, entries in self.optional_faces.items():
            seen_rules: Set[str] = set()
            deduped: List[dict] = []
            for ent in entries:
                key = str(ent.get("rule", ""))
                if key in seen_rules:
                    continue
                seen_rules.add(key)
                deduped.append(ent)
            if deduped:
                faces[idx] = deduped
        return RuleResult(
            flags=[f.copy() for f in self.flags],
            haraka_overrides=dict(self.haraka_overrides),
            cross_stop={k: frozenset(sorted(v)) for k, v in sorted(self.cross_stop.items())},
            cross_start={k: frozenset(sorted(v)) for k, v in sorted(self.cross_start.items())},
            stop_restore_haraka=dict(sorted(self.stop_restore_haraka.items())),
            start_restore_haraka=dict(sorted(self.start_restore_haraka.items())),
            optional_faces={k: faces[k] for k in sorted(faces)},
            rule_metadata={k: dict(sorted(v.items())) for k, v in sorted(self.rule_metadata.items())},
            letter_identity=list(self.letter_identity),
            next_cross_start=frozenset(sorted(self.next_cross_start)),
            next_haraka_overrides={k: self.next_haraka_overrides[k] for k in sorted(self.next_haraka_overrides)},
            sifat_bits={k: dict(sorted(v.items())) for k, v in sorted(self.sifat_bits.items())},
        )


# ---------------------------------------------------------------------------
# EvalContext
# ---------------------------------------------------------------------------
class EvalContext:
    """Helpers exposed to predicates/effects for one ayah evaluation."""

    def __init__(
        self,
        ayah: EffectiveAyah,
        profile: Any,
        tables: Any,
        *,
        context: Optional[AyahContext] = None,
        rulepack: Optional[CompiledRulePack] = None,
        state: Optional[RuleEvalState] = None,
    ):
        self.ayah = ayah
        self.profile = profile
        self.tables = tables
        self.context = context or AyahContext(
            sura=ayah.sura, ayah=ayah.ayah, prev_text=None, next_text=None,
            has_prev=False, has_next=False, carry=None,
        )
        self.rulepack = rulepack
        self.state = state
        self.current_rule: Any = None
        self.active_stream = "cur"
        self.current_idx = 0
        self._streams: Dict[str, Optional[TokenStream]] = {
            "cur": TokenStream(
                tokens=list(ayah.tokens),
                words=[list(range(w.first, w.last + 1)) for w in ayah.words],
                word_texts=[w.text for w in ayah.words],
            ),
            "next": None,
            "prev": None,
        }
        self._words_cache: Dict[str, List[Word]] = {
            "cur": list(ayah.words),
        }
        self._hints_by_idx: Optional[Dict[int, List[dict]]] = None
        self._locator_cache: Dict[str, List[Tuple[int, dict]]] = {}
        self._profile_tables: Optional[Dict[str, Dict[str, Any]]] = None
        self._table_resolve_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self._global_table_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self._table_data_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self._muqattaat_words_cache: Optional[Set[str]] = None

    # -- streams ------------------------------------------------------------
    def _parse_context_stream(self, text: Optional[str]) -> Optional[TokenStream]:
        if not text:
            return None
        return parse_canonical(
            text,
            letters=default_letters(),
            ayah_end_pause=False,
        )

    def _stream(self, name: str) -> Optional[TokenStream]:
        if name == "cur":
            return self._streams["cur"]
        if self._streams[name] is None:
            text = self.context.next_text if name == "next" else self.context.prev_text
            self._streams[name] = self._parse_context_stream(text)
        return self._streams[name]

    def _stream_words(self, name: str) -> List[Word]:
        if name not in self._words_cache:
            st = self._stream(name)
            self._words_cache[name] = st.word_objects() if st is not None else []
        return self._words_cache[name]

    @contextmanager
    def stream_scope(self, name: str) -> Iterator[None]:
        prev = self.active_stream
        self.active_stream = name
        try:
            yield
        finally:
            self.active_stream = prev

    @contextmanager
    def at(self, name: str, idx: int) -> Iterator[None]:
        """Temporarily evaluate predicates at ``(stream, idx)``."""
        prev_stream = self.active_stream
        prev_idx = self.current_idx
        self.active_stream = name
        self.current_idx = int(idx)
        try:
            yield
        finally:
            self.active_stream = prev_stream
            self.current_idx = prev_idx

    def set_stream(self, name: str, idx: int) -> None:
        self.active_stream = name
        self.current_idx = int(idx)

    def current_token(self) -> Token:
        st = self._stream(self.active_stream)
        if st is None:
            raise IndexError("no active token stream")
        return st.tokens[self.current_idx]

    def current_word(self) -> Word:
        tok = self.current_token()
        words = self._stream_words(self.active_stream)
        if 0 <= tok.word_idx < len(words):
            return words[tok.word_idx]
        # Fallback for context streams with missing word data
        return Word(
            idx=tok.word_idx,
            first=tok.idx - tok.pos_in_word,
            last=tok.idx - tok.pos_in_word + tok.word_len - 1,
            text="",
            lex_key="",
            loose_key="",
        )

    def find_neighbor(
        self,
        source_idx: int,
        direction: int,
        *,
        same_word: bool = False,
        skip_silent: bool = True,
        skip_tanwin: bool = True,
        skip_pause: bool = True,
        allow_next_ayah_context: bool = False,
        offset: int = 1,
    ) -> Optional[Tuple[str, int]]:
        cur = self._streams["cur"]
        if cur is None or not (0 <= source_idx < len(cur.tokens)):
            return None
        source_tok = cur.tokens[source_idx]
        start_offset = max(1, int(offset or 1))
        distance = start_offset
        next_tokens = None
        prev_tokens = None
        max_steps = (
            len(cur.tokens) + 2
            + (
                len(self._stream("next").tokens)
                if direction > 0 and allow_next_ayah_context and self._stream("next") is not None
                else 0
            )
            + (
                len(self._stream("prev").tokens)
                if direction < 0 and allow_next_ayah_context and self._stream("prev") is not None
                else 0
            )
        )
        steps = 0
        while steps <= max_steps + 4:
            steps += 1
            pos = source_idx + direction * distance
            if 0 <= pos < len(cur.tokens):
                tok = cur.tokens[pos]
                if same_word and tok.word_idx != source_tok.word_idx:
                    return None
                if skip_silent and tok.is_silent_seat:
                    distance += 1
                    continue
                if skip_tanwin and tok.is_tanwin_seat:
                    distance += 1
                    continue
                return ("cur", pos)
            if direction > 0:
                if not allow_next_ayah_context:
                    return None
                nxt = self._stream("next")
                if nxt is None or not nxt.tokens:
                    return None
                if same_word:
                    return None
                j = pos - len(cur.tokens)
                if j < 0 or j >= len(nxt.tokens):
                    return None
                tok = nxt.tokens[j]
                if skip_silent and tok.is_silent_seat:
                    distance += 1
                    continue
                if skip_tanwin and tok.is_tanwin_seat:
                    distance += 1
                    continue
                return ("next", j)
            else:
                if not allow_next_ayah_context:
                    return None
                prv = self._stream("prev")
                if prv is None or not prv.tokens:
                    return None
                if same_word:
                    return None
                j = len(prv.tokens) + pos
                if j < 0 or j >= len(prv.tokens):
                    return None
                tok = prv.tokens[j]
                if skip_silent and tok.is_silent_seat:
                    distance += 1
                    continue
                if skip_tanwin and tok.is_tanwin_seat:
                    distance += 1
                    continue
                return ("prev", j)
        return None

    # -- tables -------------------------------------------------------------
    @staticmethod
    def _merge_table_wrapper(tid: str, raw: Any) -> Optional[Dict[str, Any]]:
        if isinstance(raw, Mapping):
            d = dict(raw)
            if (
                isinstance(d.get("data"), Mapping)
                and not (set(d) - {"id", "kind", "schema", "digest", "hash", "source_hash", "data"})
            ):
                data = copy.deepcopy(d["data"])
                merged = {
                    "id": d.get("id", tid),
                    "kind": d.get("kind") or data.get("kind"),
                    "schema": d.get("schema", "tajweed-table/1"),
                }
                merged.update(data)
                return merged
            d.setdefault("id", tid)
            return d
        if hasattr(raw, "to_dict"):
            return raw.to_dict()
        return None

    def _global_table_data(self, table_id: str) -> Optional[Dict[str, Any]]:
        if not table_id:
            return None
        if self.tables is None:
            return None
        raw = None
        try:
            raw = self.tables.get(table_id)
        except Exception:
            try:
                raw = self.tables[table_id]
            except Exception:
                raw = None
        if raw is None:
            return None
        if table_id in self._global_table_cache:
            return self._global_table_cache[table_id]
        merged = self._merge_table_wrapper(table_id, raw)
        self._global_table_cache[table_id] = merged
        return merged

    def table_data(self, table_id: str) -> Optional[Dict[str, Any]]:
        """Profile-scoped table lookup (only tables included by the profile)."""
        if not table_id:
            return None
        if table_id in self._table_data_cache:
            return self._table_data_cache[table_id]
        body = self._resolve_profile_table(table_id)
        if body is not None:
            self._table_data_cache[table_id] = body
            return body
        ptab = self._profile_tables_map()
        if not ptab:
            body = self._global_table_data(table_id)
            self._table_data_cache[table_id] = body
            return body
        self._table_data_cache[table_id] = None
        return None

    def _profile_tables_map(self) -> Dict[str, Dict[str, Any]]:
        if self._profile_tables is not None:
            return self._profile_tables
        out: Dict[str, Dict[str, Any]] = {}
        resolved = {}
        try:
            resolved = getattr(self.profile, "resolved_tables", None) or {}
        except Exception:
            resolved = {}
        if isinstance(resolved, Mapping):
            for tid, raw in resolved.items():
                body = self._merge_table_wrapper(str(tid), raw)
                if body is not None:
                    out[str(tid)] = body
        # Also merge global tables for ids listed on the profile.
        try:
            prof_table_ids = list(getattr(self.profile, "tables", []) or [])
        except Exception:
            prof_table_ids = []
        for tid in prof_table_ids:
            if tid not in out:
                body = self._global_table_data(tid)
                if body is not None:
                    out[tid] = body
        self._profile_tables = out
        return out

    def _resolve_profile_table(self, table_id: str) -> Optional[Dict[str, Any]]:
        if not table_id:
            return None
        cache = getattr(self, "_table_resolve_cache", None)
        if cache is not None and table_id in cache:
            return cache[table_id]
        result = self._resolve_profile_table_uncached(table_id)
        if cache is not None:
            cache[table_id] = result
        return result

    def _resolve_profile_table_uncached(self, table_id: str) -> Optional[Dict[str, Any]]:
        ptab = self._profile_tables_map()
        if table_id in ptab:
            return ptab[table_id]
        # suffix fallback: profile tables named "<profile>/<name>"
        suffix = "/" + table_id
        matches = [tid for tid in sorted(ptab) if tid.endswith(suffix)]
        if matches:
            return ptab[matches[0]]
        # Shared base vocabulary tables (base/*) are available to every
        # profile (a profile resolved_tables entry or explicit inclusion above
        # still takes precedence for overrides). Profile-namespaced tables
        # remain strictly scoped to profiles that include them.
        if table_id.startswith("base/"):
            return self._global_table_data(table_id)
        return None

    def profile_table_data(self, table_id: str) -> Optional[Dict[str, Any]]:
        return self._resolve_profile_table(table_id)

    def table_glyph_values(self, table_id: Optional[str]) -> Optional[List[str]]:
        if not table_id:
            return None
        body = self.table_data(str(table_id))
        if body is None:
            return None
        for key in ("values", "words", "letters", "entries"):
            vals = body.get(key)
            if isinstance(vals, list):
                out: List[str] = []
                for v in vals:
                    if isinstance(v, str):
                        out.append(v)
                    elif isinstance(v, Mapping):
                        for k in ("prefix", "suffix", "value", "word"):
                            if isinstance(v.get(k), str):
                                out.append(v[k])
                                break
                return out
        return None

    @staticmethod
    def _table_members_from_body(body: Mapping[str, Any]) -> Set[str]:
        out: Set[str] = set()
        for key in ("values", "letters"):
            vals = body.get(key)
            if isinstance(vals, list):
                for v in vals:
                    if isinstance(v, str):
                        if len(v) == 1:
                            out.add(v)
                        else:
                            out.update(v)
            elif isinstance(vals, Mapping):
                for v in vals.values():
                    if isinstance(v, list):
                        for l in v:
                            if isinstance(l, str):
                                out.update(l)
        classes = body.get("classes")
        if isinstance(classes, Mapping):
            for letters in classes.values():
                if isinstance(letters, list):
                    for l in letters:
                        if isinstance(l, str):
                            out.update(l if len(l) == 1 else list(l))
        return out

    def table_members(self, table_id: str) -> Optional[Set[str]]:
        body = self.table_data(table_id)
        if body is None:
            return None
        return self._table_members_from_body(body)

    def table_lex_values(self, table_id: str) -> Optional[Set[str]]:
        body = self.table_data(table_id)
        if body is None:
            return None
        vals = None
        for key in ("values", "words", "entries"):
            if isinstance(body.get(key), list):
                vals = body[key]
                break
        if vals is None:
            return None
        out: Set[str] = set()
        for v in vals:
            if isinstance(v, str):
                out.add(lex_key(v))
            elif isinstance(v, Mapping):
                for k in ("word", "key", "value"):
                    if isinstance(v.get(k), str):
                        out.add(lex_key(v[k]))
                        break
        return out

    def table_loose_values(self, table_id: str) -> Optional[Set[str]]:
        body = self.table_data(table_id)
        if body is None:
            return None
        vals = None
        for key in ("values", "words", "entries"):
            if isinstance(body.get(key), list):
                vals = body[key]
                break
        if vals is None:
            return None
        out: Set[str] = set()
        for v in vals:
            if isinstance(v, str):
                out.add(loose_key(v))
            elif isinstance(v, Mapping) and isinstance(v.get("word"), str):
                out.add(loose_key(v["word"]))
        return out

    def table_classes(self) -> Dict[str, Set[str]]:
        classes: Dict[str, Set[str]] = {}
        ptab_all = self._profile_tables_map()
        def _iter_tables():
            if ptab_all:
                for tid, body in ptab_all.items():
                    yield tid, body
            if self.tables is not None:
                try:
                    for tid, raw in self.tables.items():
                        ts = str(tid)
                        if ptab_all and not ts.startswith("base/"):
                            continue
                        body = self._merge_table_wrapper(ts, raw)
                        if body is not None:
                            yield ts, body
                except Exception:
                    pass
        seen = set()
        for tid, body in _iter_tables():
            if tid in seen:
                continue
            seen.add(tid)
            kind = body.get("kind")
            if kind == "letter_classes" and isinstance(body.get("classes"), Mapping):
                for cname, letters in body["classes"].items():
                    if isinstance(letters, list):
                        classes.setdefault(str(cname), set()).update(
                            str(l) for l in letters if isinstance(l, str)
                        )
            elif kind == "letter_set":
                base = tid.split("/")[-1]
                if base.endswith("_letters"):
                    cname = base[: -len("_letters")]
                    classes.setdefault(cname, set()).update(
                        self._table_members_from_body(body)
                    )
                elif tid.startswith("base/"):
                    cname = base
                    classes.setdefault(cname, set()).update(
                        self._table_members_from_body(body)
                    )
        return classes

    def profile_flag(self, path: str) -> Any:
        cur: Any = self.profile
        for part in str(path).split("."):
            if part == "":
                continue
            if isinstance(cur, Mapping):
                if part in cur:
                    cur = cur[part]
                else:
                    return None
            else:
                raw = getattr(cur, "raw", None)
                if isinstance(raw, Mapping) and part in raw:
                    cur = raw[part]
                elif hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    return None
        return cur

    def profile_table_contains(self, table_id: str, contains: Any) -> bool:
        body = self._resolve_profile_table(table_id)
        if body is None:
            return False
        kind = body.get("kind")
        if isinstance(body.get("classes"), Mapping):
            classes = body["classes"]
            if isinstance(contains, str) and contains in classes:
                return True
            for letters in classes.values():
                if isinstance(letters, list) and contains in letters:
                    return True
        if kind in ("lexical_set", "exception_list"):
            lex = self.table_lex_values(table_id)
            return lex is not None and lex_key(str(contains)) in lex
        members = self._table_members_from_body(body)
        if isinstance(contains, str) and contains in members:
            return True
        for key in ("values", "words", "entries"):
            vals = body.get(key)
            if isinstance(vals, list) and contains in vals:
                return True
        return False

    def madd_policy_allows(self, rule: str, includes: int) -> bool:
        try:
            madd = getattr(self.profile, "madd_policy", None)
            if madd is None:
                madd = self.profile.get("madd_policy", {})
        except Exception:
            madd = {}
        if not isinstance(madd, Mapping):
            return False
        spec = madd.get(rule)
        if spec is None:
            return False
        if isinstance(spec, list):
            return int(includes) in [int(x) for x in spec]
        if isinstance(spec, Mapping):
            counts = spec.get("counts") or []
            if int(includes) in [int(c) for c in counts]:
                return True
            return spec.get("default") == includes
        return False

    # -- hints --------------------------------------------------------------
    def _hints_index(self) -> Dict[int, List[dict]]:
        if self._hints_by_idx is None:
            idx: Dict[int, List[dict]] = {}
            hd = self.ayah.hints
            for rec in hd.records:
                li = rec.get("letter_index")
                if isinstance(li, int):
                    idx.setdefault(li, []).append(dict(rec))
            self._hints_by_idx = idx
        return self._hints_by_idx

    def hint_records_at(self, idx: int) -> List[dict]:
        return list(self._hints_index().get(int(idx), []))

    def hint_matches(self, spec: Mapping[str, Any]) -> bool:
        if self.active_stream != "cur":
            return False
        records = self.hint_records_at(self.current_idx)
        if not records:
            return False
        kind = spec.get("kind")
        field_name = spec.get("field")
        expected = spec.get("eq")
        has_field = spec.get("has")
        direct = {k: v for k, v in spec.items() if k not in ("kind", "field", "eq", "has")}
        for rec in records:
            if kind is not None and rec.get("kind") != kind:
                continue
            if field_name is not None and rec.get(field_name) != expected:
                continue
            if has_field is not None:
                val = rec.get(has_field)
                if val is None or val is False:
                    continue
            if all(rec.get(k) == v for k, v in direct.items()):
                return True
        return False

    def hint_field(self, idx: int, field: str) -> Any:
        for rec in self.hint_records_at(idx):
            if field in rec and rec.get(field) is not None:
                return rec.get(field)
        return None

    def variant_at(self, idx: int, variant: str) -> bool:
        for rec in self.hint_records_at(idx):
            if rec.get("kind") == variant:
                return True
        # Table-backed small-seen / locator-backed variants.
        ptab = self._profile_tables_map()
        for tid, body in ptab.items():
            kind = body.get("kind")
            if kind == variant or tid.endswith("/" + variant):
                for token_idx, _row in self._resolve_locator_rows(tid, body):
                    if token_idx == idx:
                        return True
        return False

    # -- locators -----------------------------------------------------------
    def resolve_locator_dict(self, loc: Mapping[str, Any]) -> Optional[int]:
        if not isinstance(loc, Mapping):
            return None
        tokens = self.ayah.tokens
        words = self.ayah.words
        if "token_idx" in loc and loc["token_idx"] is not None:
            try:
                idx = int(loc["token_idx"])
            except (TypeError, ValueError):
                return None
            if 0 <= idx < len(tokens):
                if loc.get("letter") and tokens[idx].letter != str(loc["letter"]):
                    return None
                return idx
            return None
        if "sura" in loc and loc["sura"] is not None:
            try:
                if int(loc["sura"]) != self.ayah.sura:
                    return None
            except (TypeError, ValueError):
                return None
        if "ayah" in loc and loc["ayah"] is not None:
            try:
                if int(loc["ayah"]) != self.ayah.ayah:
                    return None
            except (TypeError, ValueError):
                return None
        word: Optional[Word] = None
        if loc.get("word_index") is not None:
            try:
                wi = int(loc["word_index"])
            except (TypeError, ValueError):
                return None
            if 0 <= wi < len(words):
                word = words[wi]
        elif loc.get("word_key") is not None or loc.get("word") is not None:
            raw_word = loc.get("word_key") if loc.get("word_key") is not None else loc.get("word")
            if isinstance(raw_word, int):
                if 0 <= raw_word < len(words):
                    word = words[raw_word]
            elif isinstance(raw_word, str):
                wk_lex = lex_key(raw_word)
                wk_loose = loose_key(raw_word)
                occ = int(loc.get("word_occurrence", 0) or 0)
                seen = 0
                for w in words:
                    matched = w.lex_key == wk_lex
                    if not matched and loc.get("word") is not None:
                        matched = w.loose_key == wk_loose or w.lex_key == wk_lex
                    if matched:
                        if seen == occ:
                            word = w
                            break
                        seen += 1
        if word is None:
            # Direct ayah-letter-index locator.
            if loc.get("letter_index") is not None:
                try:
                    idx = int(loc["letter_index"])
                except (TypeError, ValueError):
                    return None
                if 0 <= idx < len(tokens):
                    if loc.get("letter") and tokens[idx].letter != str(loc["letter"]):
                        return None
                    return idx
            return None
        word_tokens = tokens[word.first : word.last + 1]
        if not word_tokens:
            return None
        tok: Optional[Token] = None
        if loc.get("letter_offset") is not None:
            try:
                off = int(loc["letter_offset"])
            except (TypeError, ValueError):
                return None
            if off < 0 or off >= len(word_tokens):
                return None
            tok = word_tokens[off]
        elif loc.get("letter"):
            glyph = str(loc["letter"])
            occ = int(loc.get("letter_occurrence", 0) or 0)
            seen = 0
            for t in word_tokens:
                if t.letter == glyph:
                    if seen == occ:
                        tok = t
                        break
                    seen += 1
            if tok is None:
                return None
        else:
            tok = word_tokens[0]
        if loc.get("letter") and tok.letter != str(loc["letter"]):
            return None
        return tok.idx

    def _resolve_locator_rows(self, tid: str, body: Mapping[str, Any]) -> List[Tuple[int, dict]]:
        if tid in self._locator_cache:
            return self._locator_cache[tid]
        entries = None
        for key in ("entries", "rows", "locators"):
            if isinstance(body.get(key), list):
                entries = body[key]
                break
        out: List[Tuple[int, dict]] = []
        for row in entries or []:
            if not isinstance(row, Mapping):
                continue
            idx = self.resolve_locator_dict(row)
            if idx is not None:
                out.append((idx, dict(row)))
        out.sort(key=lambda x: (x[0], str(x[1].get("kind", "")), str(x[1].get("letter", ""))))
        self._locator_cache[tid] = out
        return out

    def locator_rows(self, table_id: str) -> List[Tuple[int, dict]]:
        body = self.table_data(table_id)
        if body is None:
            return []
        return self._resolve_locator_rows(table_id, body)

    def locator_has(self, table_id: str, idx: int, kind: Any = None) -> bool:
        cache = getattr(self, "_locator_index_cache", None)
        if cache is None:
            cache = self._locator_index_cache = {}
        index = cache.get(table_id)
        if index is None:
            index = {}
            for token_idx, row in self.locator_rows(table_id):
                index.setdefault(token_idx, set()).add(row.get("kind"))
            cache[table_id] = index
        kinds = index.get(idx)
        if not kinds:
            return False
        return kind is None or kind in kinds

    def word_in_locator_table(self, table_id: str) -> bool:
        rows = self.locator_rows(table_id)
        if not rows:
            return False
        tok = self.current_token()
        word = self.current_word()
        first = word.first if word.first >= 0 else tok.idx
        last = word.last if word.last >= 0 else tok.idx + max(0, tok.word_len - 1)
        return any(first <= idx <= last for idx, _row in rows)

    def sakt_tables(self) -> List[str]:
        ids: List[str] = []
        ptab = self._profile_tables_map()
        for tid, body in ptab.items():
            if body.get("kind") == "sakt_positions" or tid.endswith("/sakt_positions"):
                ids.append(tid)
        if not ids:
            body = self.table_data("base/sakt_positions")
            if body is not None:
                ids.append("base/sakt_positions")
        return sorted(ids)

    def sakt_between(self, idx: int) -> bool:
        for tid in self.sakt_tables():
            for token_idx, row in self.locator_rows(tid):
                if token_idx != idx:
                    continue
                kind = row.get("kind")
                if kind in (None, "ha_sakt"):
                    continue
                return True
        return False

    def exception_matches(self, table_id: str, stem: bool) -> bool:
        word = self.current_word()
        body = self._resolve_profile_table(table_id)
        if body is None:
            return False
        vals = None
        for key in ("values", "words", "entries"):
            if isinstance(body.get(key), list):
                vals = body[key]
                break
        entries: List[str] = []
        for v in vals or []:
            if isinstance(v, str):
                entries.append(v)
            elif isinstance(v, Mapping):
                for k in ("word", "key", "value", "stem"):
                    if isinstance(v.get(k), str):
                        entries.append(v[k])
                        break
        if stem:
            target = stem_key(word.text)
            return any(stem_key(e) == target for e in entries)
        target = word.lex_key
        return any(lex_key(e) == target for e in entries)

    def muqattaat_surahs(self) -> Set[int]:
        body = self.table_data("base/muqattaat")
        if isinstance(body, Mapping) and isinstance(body.get("surahs"), list):
            out = set()
            for s in body["surahs"]:
                try:
                    out.add(int(s))
                except (TypeError, ValueError):
                    pass
            if out:
                return out
        return set(MUQATTAAT_SURAHS_FALLBACK)

    def muqattaat_words(self) -> Set[str]:
        if self._muqattaat_words_cache is not None:
            return self._muqattaat_words_cache
        body = self.table_data("base/muqattaat")
        words: Set[str] = set()
        if isinstance(body, Mapping) and isinstance(body.get("words"), list):
            for w in body["words"]:
                if isinstance(w, str):
                    words.add(lex_key(w))
                    words.add(loose_key(w))
        if not words:
            for w in MUQATTAAT_WORDS_FALLBACK:
                words.add(lex_key(w))
                words.add(loose_key(w))
        self._muqattaat_words_cache = words
        return words

    # -- cross-ayah context -------------------------------------------------
    def next_ayah_first_letter(self) -> Optional[str]:
        if not self.context.has_next:
            return None
        st = self._stream("next")
        if st is None or not st.tokens:
            return None
        return st.tokens[0].letter

    def prev_ayah_last_letter(self) -> Optional[str]:
        if not self.context.has_prev:
            return None
        st = self._stream("prev")
        if st is None or not st.tokens:
            return None
        return st.tokens[-1].letter

    # -- effect targets -----------------------------------------------------
    def resolve_effect_target(self, target: Any, cur_idx: int) -> Optional[Tuple[str, int]]:
        if target is None or target == "source":
            return ("cur", cur_idx)
        if isinstance(target, Mapping):
            if "offset" in target:
                try:
                    off = int(target["offset"])
                except (TypeError, ValueError):
                    return None
                idx = cur_idx + off
                tokens = self.ayah.tokens
                if not (0 <= idx < len(tokens)):
                    return None
                if tokens[idx].word_idx != tokens[cur_idx].word_idx:
                    return None
                return ("cur", idx)
            if target.get("stream") in ("cur", "next", "prev") and "index" in target:
                return (str(target["stream"]), int(target["index"]))
            return None
        if target == "next_pronounced":
            return self.find_neighbor(
                cur_idx, +1, same_word=False, skip_silent=True, skip_tanwin=True,
                skip_pause=True, allow_next_ayah_context=True, offset=1,
            )
        if target == "prev_pronounced":
            return self.find_neighbor(
                cur_idx, -1, same_word=False, skip_silent=True, skip_tanwin=True,
                skip_pause=True, allow_next_ayah_context=False, offset=1,
            )
        if target == "span":
            return None
        return None


# ---------------------------------------------------------------------------
# RuleEngine
# ---------------------------------------------------------------------------
class RuleEngine:
    """Evaluates a compiled rulepack against an EffectiveAyah."""

    def __init__(
        self,
        rulepack: CompiledRulePack,
        profile: CompiledProfile,
        tables: Any,
        layout: LayoutSpec = LAYOUT_V3,
        *,
        engine_info: Optional[EngineInfo] = None,
    ):
        if not isinstance(rulepack, CompiledRulePack):
            rulepack = CompiledRulePack.from_dict(rulepack)
        if not isinstance(profile, CompiledProfile):
            profile = CompiledProfile.from_dict(profile)
        self.rulepack = rulepack
        self.profile = profile
        self.tables = tables
        self.layout = layout
        self.rule_to_index = layout.rule_to_index
        self.rules_by_id: Dict[str, RuleDoc] = dict(rulepack.by_id)
        # Cache plain predicate-condition dicts once per engine: converting
        # PredicateNode trees via deepcopy on every token/rule evaluation is
        # the dominant hot path.
        self._when_dicts: Dict[str, Dict[str, Any]] = {
            rid: rd.when.to_dict() for rid, rd in self.rules_by_id.items()
        }
        self._when_compiled: Dict[str, Any] = {
            rid: compile_when(wd) for rid, wd in self._when_dicts.items()
        }
        self._table_resolve_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self.stage_order: Dict[str, int] = rulepack.stage_order
        self.stages: List[Dict[str, Any]] = sorted(
            rulepack.stages, key=lambda s: int(s.get("order", 0))
        )
        self.predicate_index: Dict[str, Any] = rulepack.predicate_index
        self.action_tables: Dict[str, Any] = rulepack.action_tables
        self.provenance_refs: Dict[str, str] = dict(getattr(rulepack, "provenance_refs", {}) or {})
        self.engine_info = engine_info
        raw_profile = profile.to_dict() if hasattr(profile, "to_dict") else dict(profile)
        if "enabled_rule_ids" in raw_profile:
            self.enabled_rule_ids: Set[str] = set(raw_profile.get("enabled_rule_ids") or [])
        else:
            self.enabled_rule_ids = set(self.rules_by_id)
        self.secondary_action_tables: Dict[str, Dict[str, Dict[str, Any]]] = (
            self._build_secondary_action_tables()
        )
        self._group_specs: Dict[str, ExclusiveGroupSpec] = {}
        for gname, gspec in (rulepack.exclusive_groups or {}).items():
            if isinstance(gspec, Mapping):
                self._group_specs[str(gname)] = ExclusiveGroupSpec(
                    name=str(gname),
                    priority_order=tuple(gspec.get("priority_order") or ()),
                    priorities=dict(gspec.get("priorities") or {}),
                )
            else:
                self._group_specs[str(gname)] = ExclusiveGroupSpec(name=str(gname))

    def _build_secondary_action_tables(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Aggregate compiled per-rule-id action tables by vector rule name.

        Shape expected by ``kernel/secondary.py``:
        ``{"on_stop": {vector_rule: action_map}, "on_start": {...}}``.
        """
        out: Dict[str, Dict[str, Dict[str, Any]]] = {"on_stop": {}, "on_start": {}}
        for rid, acts in (self.action_tables or {}).items():
            if not isinstance(acts, Mapping):
                continue
            rd = self.rules_by_id.get(rid)
            if rd is None or not rd.rule:
                continue
            for key in ("on_stop", "on_start"):
                act = acts.get(key) or {}
                if not isinstance(act, Mapping) or not act:
                    continue
                dest = out[key].setdefault(rd.rule, {})
                for flag_key in ("clear_flag", "set_flag", "clear_metadata"):
                    vals = act.get(flag_key)
                    if isinstance(vals, list):
                        merged = sorted(set(dest.get(flag_key, []) or []) | {str(v) for v in vals})
                        if merged:
                            dest[flag_key] = merged
                if "haraka_override" in act:
                    dest["haraka_override"] = copy.deepcopy(act["haraka_override"])
                if isinstance(act.get("metadata"), Mapping):
                    md = dest.setdefault("metadata", {})
                    md.update(copy.deepcopy(dict(act["metadata"])))
        return out

    # -- helpers ------------------------------------------------------------
    def _trace_engine_info(self) -> Dict[str, Any]:
        info = self.engine_info
        if info is None:
            return {
                "engine_version": self.rulepack.engine_version,
                "rule_set_version": self.rulepack.rule_set_version,
                "layout_version": self.layout.version,
                "profile_id": getattr(self.profile, "id", None),
                "rulepack_sha256": self.rulepack.sha256,
                "engine_info_schema": "tajweed-engine-info/1",
            }
        return {
            "engine_version": info.engine_version,
            "rule_set_version": info.rule_set_version,
            "layout_version": info.layout_version,
            "profile_id": info.profile_id,
            "rulepack_sha256": info.rulepack_sha256,
            "engine_info_schema": "tajweed-engine-info/1",
        }

    @staticmethod
    def _result_to_trace_dict(result: RuleResult, layout: LayoutSpec) -> Dict[str, Any]:
        flags: Dict[str, List[str]] = {}
        for i, row in enumerate(result.flags):
            names = [
                layout.rule_names[j]
                for j in range(len(layout.rule_names))
                if j < len(row) and int(row[j]) > 0
            ]
            if names:
                flags[str(i)] = names
        return {
            "flags": flags,
            "haraka_overrides": {str(k): v for k, v in sorted(result.haraka_overrides.items())},
            "metadata": {str(k): v for k, v in sorted(result.rule_metadata.items())},
            "cross_stop": {str(k): sorted(v) for k, v in sorted(result.cross_stop.items())},
            "cross_start": {str(k): sorted(v) for k, v in sorted(result.cross_start.items())},
            "stop_restore_haraka": {str(k): v for k, v in sorted(result.stop_restore_haraka.items())},
            "start_restore_haraka": {str(k): v for k, v in sorted(result.start_restore_haraka.items())},
            "optional_faces": {str(k): v for k, v in sorted(result.optional_faces.items())},
        }

    def _token_dicts(self, ayah: EffectiveAyah) -> List[Dict[str, Any]]:
        return [
            {
                "idx": t.idx,
                "letter": t.letter,
                "haraka": t.haraka,
                "word_idx": t.word_idx,
                "pos_in_word": t.pos_in_word,
                "raw": t.raw,
            }
            for t in ayah.tokens
        ]

    # -- stage helpers ------------------------------------------------------
    def _stage_candidates(self, stage_id: str, idx: int, tok: Token, ctx: EvalContext) -> List[str]:
        index = self.predicate_index.get(stage_id)
        if not isinstance(index, Mapping):
            return [
                rd.id
                for rd in self.rules_by_id.values()
                if rd.stage == stage_id
            ]
        ids: Set[str] = set()
        ids.update(index.get("all_tokens") or [])
        letter_map = index.get("letter") or {}
        if isinstance(letter_map, Mapping):
            ids.update(letter_map.get(tok.letter) or [])
        word = ctx.current_word()
        word_map = index.get("word_key") or {}
        if isinstance(word_map, Mapping):
            ids.update(word_map.get(word.lex_key) or [])
        hint_map = index.get("hint_kind") or {}
        if isinstance(hint_map, Mapping):
            for rec in ctx.hint_records_at(idx):
                kind = rec.get("kind")
                if kind in hint_map:
                    ids.update(hint_map[kind] or [])
        loc_map = index.get("locator") or {}
        if isinstance(loc_map, Mapping):
            ids.update(loc_map.get(f"{ctx.ayah.sura}:{ctx.ayah.ayah}") or [])
        loc_tbl_map = index.get("locator_table") or {}
        if isinstance(loc_tbl_map, Mapping):
            for tid, rids in loc_tbl_map.items():
                for token_idx, _row in ctx.locator_rows(tid):
                    if token_idx == idx:
                        ids.update(rids or [])
                        break
        return [rid for rid in ids if rid in self.rules_by_id]

    def _apply_fixed_flags(self, ctx: EvalContext, state: RuleEvalState, collector: TraceCollector) -> None:
        ayah = ctx.ayah
        n = len(ayah.tokens)
        for rec in ayah.hints.records:
            if rec.get("kind") != "fixed_flags":
                continue
            idx = rec.get("letter_index")
            if not isinstance(idx, int) or not (0 <= idx < n):
                continue
            flags = rec.get("flags") or {}
            effects_trace: List[Dict[str, Any]] = []
            for flag, val in sorted(flags.items()):
                if int(val) == 0:
                    state.clear_flag(idx, str(flag))
                    effects_trace.append({"op": "clear_flag", "rule": str(flag), "target": idx, "applied": True})
                else:
                    status = state.set_flag(idx, str(flag))
                    effects_trace.append({
                        "op": "set_flag", "rule": str(flag), "target": idx,
                        "applied": status == "applied", "status": status,
                    })
            meta = rec.get("metadata")
            if isinstance(meta, Mapping):
                for k, v in sorted(meta.items()):
                    state.add_metadata(idx, str(k), v)
            if collector.enabled:
                collector.record(
                    TraceEvent(
                        stage="hints",
                        order=ctx.rulepack.stage_order.get("hints", 0) if ctx.rulepack else 0,
                        rule_id="hint.fixed_flags",
                        vector_rule=None,
                        token_idx=idx,
                        letter=ayah.tokens[idx].letter,
                        matched=True,
                        predicates={"fixed_flags": True},
                        effects=effects_trace,
                        priority=0,
                        provenance_ref=str(rec.get("source", "")),
                    )
                )

    def _apply_carry(self, ctx: EvalContext, state: RuleEvalState) -> None:
        carry = ctx.context.carry
        if carry is None or not ctx.ayah.tokens:
            return
        for idx, val in (carry.next_haraka_overrides or {}).items():
            try:
                i = int(idx)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(ctx.ayah.tokens):
                state.haraka_override(i, val)
        for rule in carry.next_cross_start or ():
            state.add_cross_start(0, str(rule))

    def _apply_overlay_ops(
        self,
        ctx: EvalContext,
        state: RuleEvalState,
        collector: TraceCollector,
        stage_spec: Mapping[str, Any],
    ) -> None:
        ayah = ctx.ayah
        if not ayah.rule_ops:
            return
        order = int(stage_spec.get("order", self.stage_order.get("overlay_ops", 7)))
        for op in ayah.rule_ops:
            if not isinstance(op, Mapping):
                continue
            loc = op.get("locator") if isinstance(op.get("locator"), Mapping) else op
            idx = ctx.resolve_locator_dict(loc)
            if idx is None:
                continue
            rule = op.get("rule")
            mode = op.get("mode")
            effects_trace: List[Dict[str, Any]] = []
            if mode == "set" and isinstance(rule, str):
                status = state.set_flag(idx, rule)
                effects_trace.append({
                    "op": "set_flag", "rule": rule, "target": idx,
                    "applied": status == "applied", "status": status,
                })
                meta = op.get("metadata")
                if isinstance(meta, Mapping):
                    for k, v in sorted(meta.items()):
                        state.add_metadata(idx, str(k), v)
            elif mode == "clear" and isinstance(rule, str):
                state.clear_flag(idx, rule)
                effects_trace.append({"op": "clear_flag", "rule": rule, "target": idx, "applied": True})
            elif mode == "override_haraka":
                val = op.get("haraka", op.get("value"))
                state.haraka_override(idx, val)
                effects_trace.append({"op": "haraka_override", "target": idx, "applied": True, "state": val})
            elif mode == "set" and rule is None:
                # pure metadata op
                meta = op.get("metadata")
                if isinstance(meta, Mapping):
                    for k, v in sorted(meta.items()):
                        state.add_metadata(idx, str(k), v)
                    effects_trace.append({"op": "metadata", "target": idx, "applied": True})
            if collector.enabled:
                collector.record(
                    TraceEvent(
                        stage="overlay_ops",
                        order=order,
                        rule_id=f"overlay:{rule}:{mode}",
                        vector_rule=rule if isinstance(rule, str) else None,
                        token_idx=idx,
                        letter=ayah.tokens[idx].letter,
                        matched=True,
                        predicates={"overlay_op": True},
                        effects=effects_trace,
                        priority=int(op.get("priority", 0) or 0),
                        provenance_ref=str(op.get("source", op.get("layer", "overlay"))),
                    )
                )

    def _apply_optional_faces_stage(
        self,
        ctx: EvalContext,
        state: RuleEvalState,
        collector: TraceCollector,
        stage_spec: Mapping[str, Any],
    ) -> None:
        ayah = ctx.ayah
        entries: List[Mapping[str, Any]] = list(ayah.optional_faces_ops or ())
        if not entries:
            prof_faces = getattr(self.profile, "optional_faces", None) or []
            entries = [e for e in prof_faces if isinstance(e, Mapping)]
        order = int(stage_spec.get("order", self.stage_order.get("optional_faces", 8)))

        # Engine-canonical face entries (emitted by rule effects in earlier
        # stages) take precedence: a catalog entry that resolves to the same
        # (token_idx, rule) is dropped rather than duplicated.
        engine_keys: Set[Tuple[int, str]] = set()
        seen_keys: Set[Tuple[int, str]] = set()
        for i, ents in state.optional_faces.items():
            for ent in ents:
                engine_keys.add((int(i), str(ent.get("rule", ""))))

        def _default_face(entry: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
            faces = entry.get("faces") or []
            default_name = entry.get("default_face")
            for f in faces:
                if isinstance(f, Mapping) and f.get("name") == default_name:
                    return f
            for f in faces:
                if isinstance(f, Mapping):
                    return f
            return None

        def _default_face_flags(entry: Mapping[str, Any]) -> Dict[str, int]:
            flags = (_default_face(entry) or {}).get("flags") or {}
            return {str(k): int(v) for k, v in flags.items() if int(v or 0) > 0}

        def _token_flag_set(idx: int) -> Set[str]:
            row = state.flags[idx]
            return {name for name, ri in state.rule_to_index.items() if ri < len(row) and row[ri] > 0}

        def _flag_target(idx: int, default_flags: Mapping[str, int]) -> Optional[int]:
            if not default_flags:
                return None
            want = set(default_flags)
            cur = _token_flag_set(idx)
            if want <= cur:
                return idx
            tok = ayah.tokens[idx]
            # Prefer a token inside the locator's word whose primary flag set
            # equals the default face's flags; fall back to the whole ayah.
            same_word = [t.idx for t in ayah.tokens if t.word_idx == tok.word_idx]
            for j in same_word:
                if want == _token_flag_set(j):
                    return j
            for j in range(len(ayah.tokens)):
                if want == _token_flag_set(j):
                    return j
            for j in same_word:
                if want <= _token_flag_set(j):
                    return j
            for j in range(len(ayah.tokens)):
                if want <= _token_flag_set(j):
                    return j
            return None

        def _rule_targets(entry: Mapping[str, Any], idx: int, rule: str, default_flags: Mapping[str, int]) -> List[int]:
            """Resolve the canonical token(s) for a catalog face inside the
            locator's word (v2 target semantics; exact word locator only)."""
            if default_flags:
                j = _flag_target(idx, default_flags)
                if j is not None:
                    return [j]
            tok = ayah.tokens[idx]
            wtoks = [t for t in ayah.tokens if t.word_idx == tok.word_idx]
            if not wtoks:
                return [idx]
            meta = state.rule_metadata

            def has_flag(t: Token, flag: str) -> bool:
                ri = state.rule_to_index.get(flag)
                return ri is not None and bool(state.flags[t.idx][ri])

            if rule in ("imala", "taqlil"):
                if default_flags:
                    # Flag-bearing rule face: prefer a token carrying the face rule.
                    for t in wtoks:
                        if any(has_flag(t, f) for f in ("imala", "taqlil")):
                            return [t.idx]
                    return [idx]
                word = ayah.words[tok.word_idx] if tok.word_idx < len(ayah.words) else None
                words_set = ctx.muqattaat_words()
                is_muq = bool(
                    word is not None
                    and (word.lex_key in words_set or word.loose_key in words_set)
                )
                if is_muq:
                    # Muqattaat optional imala faces target hā/yā letters.
                    hits = [t.idx for t in wtoks if t.letter in ("ه", "ي")]
                    if hits:
                        return hits
                return [idx]
            if rule == "small_seen":
                for t in wtoks:
                    if (meta.get(t.idx) or {}).get("small_seen"):
                        return [t.idx]
                for t in wtoks:
                    if has_flag(t, "optional_seen"):
                        return [t.idx]
                for t in wtoks:
                    if t.letter in ("ص", "س"):
                        return [t.idx]
                return [idx]
            if rule == "sakt":
                kind_want = ((_default_face(entry) or {}).get("metadata") or {}).get("sakt_kind")
                for t in wtoks:
                    if has_flag(t, "sakt") and (
                        not kind_want or (meta.get(t.idx) or {}).get("sakt_kind") == kind_want
                    ):
                        return [t.idx]
                for t in ayah.tokens:
                    if has_flag(t, "sakt"):
                        return [t.idx]
                return [wtoks[-1].idx]
            if rule == "ishmam":
                for t in wtoks:
                    if has_flag(t, "ishmam"):
                        return [t.idx]
                for t in wtoks:
                    if t.letter in ("ق", "ص", "ء", "أ", "إ"):
                        return [t.idx]
                return [idx]
            if rule == "hamza_ibdal":
                for t in wtoks:
                    if has_flag(t, "hamza_ibdal"):
                        return [t.idx]
                for t in wtoks:
                    if t.letter in ("ا", "ء", "أ", "إ"):
                        return [t.idx]
                return [idx]
            if rule == "silat_mim_jam":
                for t in wtoks:
                    if t.letter == "م":
                        return [t.idx]
                return [idx]
            if rule == "ha_kinaya":
                for t in wtoks:
                    if t.letter == "ه":
                        return [t.idx]
                return [idx]
            if rule in ("idghaam_mutaqaribayn", "idghaam_mutajanisayn"):
                for t in wtoks:
                    if has_flag(t, rule):
                        return [t.idx]
                return [wtoks[-1].idx]
            if rule == "two_hamza":
                # Prefer the token where the two-hamza face flags were applied
                # (engine-canonical target), then the two-hamza hint carrier.
                for t in wtoks:
                    if any(has_flag(t, f) for f in ("hamza_ibdal", "tas_heel", "idkhal")):
                        return [t.idx]
                hints = getattr(ayah, "hints", None)
                for rec in getattr(hints, "records", ()) or ():
                    if not isinstance(rec, Mapping) or rec.get("kind") != "two_hamza":
                        continue
                    carrier = rec.get("carrier")
                    li = rec.get("letter_index")
                    cand = carrier if carrier is not None else li
                    if cand is not None and any(t.idx == int(cand) for t in wtoks):
                        return [int(cand)]
                return [idx]
            return [idx]

        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            loc = entry.get("locator") if isinstance(entry.get("locator"), Mapping) else entry
            idx = ctx.resolve_locator_dict(loc)
            if idx is None:
                continue
            rule = str(entry.get("rule", ""))
            default_flags = _default_face_flags(entry)
            targets = _rule_targets(entry, idx, rule, default_flags) or [idx]
            for target_idx in targets:
                key = (int(target_idx), rule)
                if key in engine_keys or key in seen_keys:
                    continue
                seen_keys.add(key)
                state.add_optional_face(target_idx, entry)
                if collector.enabled:
                    collector.record(
                        TraceEvent(
                            stage="optional_faces",
                            order=order,
                            rule_id=f"face:{entry.get('rule', '')}",
                            vector_rule=None,
                            token_idx=target_idx,
                            letter=ayah.tokens[target_idx].letter,
                            matched=True,
                            predicates={"optional_face": True},
                            effects=[{"op": "add_optional_face", "rule": entry.get("rule"), "target": target_idx, "applied": True}],
                            priority=0,
                            provenance_ref=str(entry.get("source", "optional_faces")),
                        )
                    )

    def evaluate_stage(
        self,
        stage_id: str,
        stage_spec: Mapping[str, Any],
        ctx: EvalContext,
        collector: Optional[TraceCollector] = None,
    ) -> None:
        ayah = ctx.ayah
        state = ctx.state
        order = int(stage_spec.get("order", self.stage_order.get(stage_id, 0)))
        stage_groups = {**dict(stage_spec), "exclusive_group_specs": self._group_specs}
        for idx, tok in enumerate(ayah.tokens):
            ctx.set_stream("cur", idx)
            cand_ids = self._stage_candidates(stage_id, idx, tok, ctx)
            if not cand_ids:
                continue
            candidates: List[Tuple[RuleDoc, Dict[str, bool]]] = []
            for rid in cand_ids:
                rd = self.rules_by_id.get(rid)
                if rd is None or rd.stage != stage_id:
                    continue
                if rid not in self.enabled_rule_ids:
                    continue
                if state.is_blocked(idx, rid):
                    continue
                fn = self._when_compiled.get(rid)
                if fn is None:
                    when_dict = rd.when.to_dict()
                    self._when_dicts[rid] = when_dict
                    fn = compile_when(when_dict)
                    self._when_compiled[rid] = fn
                if collector is not None and collector.enabled:
                    matched, preds = evaluate_where(self._when_dicts[rid], idx, ctx)
                    collector.note_evaluated(1)
                else:
                    matched = fn(idx, ctx, None)
                    preds = {}
                if matched:
                    candidates.append((rd, preds))
                elif collector is not None and collector.full:
                    collector.record(
                        TraceEvent(
                            stage=stage_id,
                            order=order,
                            rule_id=rd.id,
                            vector_rule=rd.rule,
                            token_idx=idx,
                            letter=tok.letter,
                            matched=False,
                            predicates=preds,
                            effects=[],
                            priority=rd.priority,
                            provenance_ref=self.provenance_refs.get(rd.id, rd.provenance_ref),
                        )
                    )
            if not candidates:
                continue
            candidates.sort(key=lambda x: (-int(x[0].priority), x[0].id))
            resolution = resolve_stage([c[0] for c in candidates], stage_groups)
            preds_by_id = {rd.id: preds for rd, preds in candidates}
            # Record suppressed matches.
            if collector is not None and collector.enabled:
                for sup in resolution.suppressed:
                    rd = self.rules_by_id.get(sup.rule_id)
                    if rd is None:
                        continue
                    collector.record(
                        TraceEvent(
                            stage=stage_id,
                            order=order,
                            rule_id=rd.id,
                            vector_rule=rd.rule,
                            token_idx=idx,
                            letter=tok.letter,
                            matched=True,
                            predicates=preds_by_id.get(rd.id, {}),
                            effects=[],
                            suppressed_by=sup.suppressed_by,
                            priority=rd.priority,
                            provenance_ref=self.provenance_refs.get(rd.id, rd.provenance_ref),
                        )
                    )
            for winner in resolution.winners:
                if state.is_blocked(idx, winner.id):
                    if collector is not None and collector.enabled:
                        collector.record(
                            TraceEvent(
                                stage=stage_id,
                                order=order,
                                rule_id=winner.id,
                                vector_rule=winner.rule,
                                token_idx=idx,
                                letter=tok.letter,
                                matched=True,
                                predicates=preds_by_id.get(winner.id, {}),
                                effects=[],
                                suppressed_by=(
                                    state.blocker_of(idx, winner.id) or "suppressed"
                                ),
                                priority=winner.priority,
                                provenance_ref=self.provenance_refs.get(winner.id, winner.provenance_ref),
                            )
                        )
                    continue
                ctx.set_stream("cur", idx)
                ctx.current_rule = winner
                eff_trace = apply_effects(winner.effects, idx, ctx)
                ctx.current_rule = None
                if collector is not None and collector.enabled:
                    collector.record(
                        TraceEvent(
                            stage=stage_id,
                            order=order,
                            rule_id=winner.id,
                            vector_rule=winner.rule,
                            token_idx=idx,
                            letter=tok.letter,
                            matched=True,
                            predicates=preds_by_id.get(winner.id, {}),
                            effects=eff_trace,
                            suppressed_by=None,
                            priority=winner.priority,
                            provenance_ref=self.provenance_refs.get(winner.id, winner.provenance_ref),
                        )
                    )

    # -- public API ---------------------------------------------------------
    def apply(
        self,
        ayah: EffectiveAyah,
        context: Optional[AyahContext] = None,
        *,
        trace: Any = None,
    ) -> RuleResult:
        level = normalize_trace_level(trace)
        collector = (
            TraceCollector(level, stage_order=self.stage_order, engine_info=self._trace_engine_info())
            if level is not None
            else TraceCollector(None)
        )
        state = RuleEvalState(ayah, self.rulepack, self.layout)
        ctx = EvalContext(
            ayah,
            self.profile,
            self.tables,
            context=context,
            rulepack=self.rulepack,
            state=state,
        )
        if collector.enabled:
            collector.set_tokens(self._token_dicts(ayah))

        self._apply_carry(ctx, state)
        self._apply_fixed_flags(ctx, state, collector)

        for stage_spec in self.stages:
            stage_id = str(stage_spec.get("id"))
            mode = stage_spec.get("mode")
            if mode == "secondary":
                continue
            if stage_id == "overlay_ops" or mode == "data_layer":
                self._apply_overlay_ops(ctx, state, collector, stage_spec)
                continue
            if stage_id == "optional_faces":
                self._apply_optional_faces_stage(ctx, state, collector, stage_spec)
                continue
            self.evaluate_stage(stage_id, stage_spec, ctx, collector)

        result = state.finalize()
        result.action_tables = copy.deepcopy(self.secondary_action_tables)
        if collector.enabled:
            doc = collector.document(
                sura=ayah.sura,
                ayah=ayah.ayah,
                result_dict=self._result_to_trace_dict(result, self.layout),
                engine_info=collector.engine_info,
                n_tokens=len(ayah.tokens),
            )
            result.trace = doc
        if self.engine_info is not None:
            result.engine_info = self.engine_info
        return result


__all__ = ["RuleEngine", "RuleEvalState", "EvalContext"]
