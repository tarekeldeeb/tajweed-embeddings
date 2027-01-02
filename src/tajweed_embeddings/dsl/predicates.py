"""Closed predicate vocabulary (architecture §3.3).

``PREDICATES`` maps each predicate name to a :class:`PredicateSpec`.  Leaf
evaluation receives the active :class:`~tajweed_embeddings.dsl.evaluator.EvalContext`
(duck-typed) and the token index in the active token stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..kernel import carrier as _carrier
from ..kernel import keys as _keys

# ---------------------------------------------------------------------------
# Canonical constants
# ---------------------------------------------------------------------------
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
HARAKA_STATES_OR_NULL = HARAKA_STATES + (None,)

SELECTOR_KEYS = (
    "same_word",
    "skip_silent_seats",
    "skip_tanwin_seats",
    "skip_pause",
    "allow_next_ayah_context",
    "offset",
)
SELECTOR_PREDICATES = ("prev", "next", "prev_pronounced", "next_pronounced")

# Built-in letter classes used when no table overrides them.
BUILTIN_LETTER_CLASSES: Dict[str, Set[str]] = {
    "heavy": set("خصضغطقظ"),
    "isti_la": set("خصضغطقظ"),
    "qalqalah": set("قطبجد"),
    "ikhfa": set("تثجدذرزسشصضطظفقك"),
    "idgham_ghunnah": set("ينمو"),
    "idgham_no_ghunnah": set("لر"),
    "sun": set("تثدذرزسشصضطظلن"),
    "throat": set("ءأإؤئهعحغخ"),
    "hamza_qat": set("ءأإؤئٔ"),
    "hamza_wasl": set("ٱ"),
    "heavy_ikhfa": set("صضطقظ"),
}

# Fallbacks when profile/tables do not carry muqattaat data.
MUQATTAAT_WORDS_FALLBACK = {
    "الم", "المص", "المر", "الر", "كهيعص", "طه", "طسم", "طس", "يس",
    "حم", "عسق", "ص", "ق", "ن",
}
MUQATTAAT_SURAHS_FALLBACK = {
    2, 3, 7, 10, 11, 12, 13, 14, 15, 19, 20, 26, 27, 28, 29, 30, 31, 32,
    36, 38, 40, 41, 42, 43, 44, 45, 46, 50, 68,
}


@dataclass(frozen=True)
class SelectorSpec:
    same_word: bool = False
    skip_silent_seats: bool = True
    skip_pause: bool = True
    cross_ayah: bool = False
    skip_tanwin_seats: bool = True


@dataclass(frozen=True)
class PredicateSpec:
    name: str
    arg_schema: Any
    fn: Callable[[Any, int, Any], bool]
    needs_selector: bool = False


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    return bool(value)


def _range_match(arg: Any, value: int) -> bool:
    if isinstance(arg, Mapping):
        lo = arg.get("min")
        hi = arg.get("max")
        if lo is not None and value < int(lo):
            return False
        if hi is not None and value > int(hi):
            return False
        return True
    return value == int(arg)


def _glyph_set(arg: Any) -> Set[str]:
    if isinstance(arg, str):
        return set(arg)
    return set(arg or ())


def _in_table(ctx, table_id: str, glyph: str) -> bool:
    members = ctx.table_members(table_id)
    if members is None:
        return False
    return glyph in members


def _token_pred(ctx, name: str, arg: Any) -> bool:
    spec = PREDICATES.get(name)
    if spec is None:
        return False
    ci = ctx.current_idx
    idx = ci() if callable(ci) else ci
    return bool(spec.fn(arg, idx, ctx))


# ---------------------------------------------------------------------------
# Token predicates
# ---------------------------------------------------------------------------
def p_letter(arg, idx, ctx):
    return ctx.current_token().letter == arg


def p_letter_in(arg, idx, ctx):
    return ctx.current_token().letter in set(arg or ())


def p_letter_in_table(arg, idx, ctx):
    return _in_table(ctx, str(arg), ctx.current_token().letter)


def p_letter_class(arg, idx, ctx):
    tok = ctx.current_token()
    classes = ctx.table_classes() or {}
    name = str(arg)
    letters = classes.get(name)
    if letters is None:
        letters = BUILTIN_LETTER_CLASSES.get(name)
    if letters is None:
        return False
    return tok.letter in set(letters)


def p_haraka(arg, idx, ctx):
    return ctx.current_token().haraka == arg


def p_haraka_in(arg, idx, ctx):
    return ctx.current_token().haraka in list(arg or ())


def p_has_shadda(arg, idx, ctx):
    return ctx.current_token().shadda == _as_bool(arg)


def p_has_tanwin(arg, idx, ctx):
    return ctx.current_token().tanwin == _as_bool(arg)


def p_is_sakin(arg, idx, ctx):
    return ctx.current_token().sakin == _as_bool(arg)


def p_is_moving(arg, idx, ctx):
    tok = ctx.current_token()
    if tok.letter == "ٱ":
        value = False
    elif tok.base_haraka in ("fatha", "kasra", "damma") or tok.tanwin:
        value = True
    elif tok.base_haraka is None and tok.letter in _carrier.HAMZA_QAT:
        value = True
    else:
        value = False
    return value == _as_bool(arg)


def p_is_madd_carrier(arg, idx, ctx):
    return _carrier.is_madd_carrier(ctx.current_token()) == _as_bool(arg)


def p_is_madd_letter(arg, idx, ctx):
    return _carrier.is_madd_letter(ctx.current_token()) == _as_bool(arg)


def p_carrier_role(arg, idx, ctx):
    role = ctx.current_token().carrier_role
    if isinstance(arg, (list, tuple, set)):
        return role in arg
    return role == arg


def p_is_silent_seat(arg, idx, ctx):
    return ctx.current_token().is_silent_seat == _as_bool(arg)


def p_is_tanwin_seat(arg, idx, ctx):
    return ctx.current_token().is_tanwin_seat == _as_bool(arg)


def p_is_hamza_qat(arg, idx, ctx):
    return ctx.current_token().is_hamza_qat == _as_bool(arg)


def p_is_hamzat_wasl(arg, idx, ctx):
    return ctx.current_token().is_hamzat_wasl == _as_bool(arg)


def p_is_hamza_ibr(arg, idx, ctx):
    return (ctx.current_token().letter == "ء") == _as_bool(arg)


def p_is_silent_circle(arg, idx, ctx):
    return ctx.current_token().is_silent_circle == _as_bool(arg)


def p_is_nun_sakin_or_tanwin(arg, idx, ctx):
    tok = ctx.current_token()
    value = (tok.letter == "ن" and tok.sakin) or tok.tanwin
    return value == _as_bool(arg)


def p_word_position(arg, idx, ctx):
    tok = ctx.current_token()
    if arg == "first":
        return tok.pos_in_word == 0
    if arg == "last":
        return tok.pos_in_word == tok.word_len - 1
    return tok.pos_in_word == int(arg)


def p_pos_in_word(arg, idx, ctx):
    return _range_match(arg, ctx.current_token().pos_in_word)


def p_word_letter_count(arg, idx, ctx):
    return _range_match(arg, ctx.current_token().word_len)


def p_is_shadda_target(arg, idx, ctx):
    value = False
    if ctx.active_stream == "cur":
        value = ctx.state.is_shadda_target(idx)
    return value == _as_bool(arg)


def p_is_letter_variant(arg, idx, ctx):
    value = False
    if ctx.active_stream == "cur":
        value = ctx.variant_at(idx, str(arg))
    return value


def p_pause_category(arg, idx, ctx):
    return ctx.current_token().pause_category == int(arg)


def p_pause_category_in(arg, idx, ctx):
    return ctx.current_token().pause_category in [int(x) for x in (arg or ())]


def p_sakt_between(arg, idx, ctx):
    value = False
    if ctx.active_stream == "cur":
        value = ctx.sakt_between(idx)
    return value == _as_bool(arg)


def p_precedes_hamzat_wasl(arg, idx, ctx):
    value = False
    if ctx.active_stream == "cur":
        ref = ctx.find_neighbor(
            idx, +1, same_word=False, skip_silent=True, skip_tanwin=True,
            skip_pause=True, allow_next_ayah_context=True, offset=1,
        )
        if ref is not None:
            stream, ni = ref
            with ctx.at(stream, ni):
                value = ctx.current_token().letter == "ٱ"
    return value == _as_bool(arg)


def p_follows_hamzat_wasl(arg, idx, ctx):
    value = False
    if ctx.active_stream == "cur":
        ref = ctx.find_neighbor(
            idx, -1, same_word=False, skip_silent=True, skip_tanwin=True,
            skip_pause=True, allow_next_ayah_context=True, offset=1,
        )
        if ref is not None:
            stream, ni = ref
            with ctx.at(stream, ni):
                value = ctx.current_token().letter == "ٱ"
    return value == _as_bool(arg)


def p_next_ayah_starts_with(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    first = ctx.next_ayah_first_letter()
    if first is None:
        return False
    return first in _glyph_set(arg)


def p_prev_ayah_ends_with(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    last = ctx.prev_ayah_last_letter()
    if last is None:
        return False
    return last in _glyph_set(arg)


def p_is_first_in_word(arg, idx, ctx):
    return (ctx.current_token().pos_in_word == 0) == _as_bool(arg)


def p_is_last_in_word(arg, idx, ctx):
    tok = ctx.current_token()
    return (tok.pos_in_word == tok.word_len - 1) == _as_bool(arg)


# ---------------------------------------------------------------------------
# Context / selector predicates
# ---------------------------------------------------------------------------
_SELECTOR_ARG_CACHE: Dict[Tuple[bool, int], Tuple[Any, Tuple[Any, ...]]] = {}


def _selector_spec(arg, pronounced: bool):
    key = (bool(pronounced), id(arg))
    cached = _SELECTOR_ARG_CACHE.get(key)
    if cached is not None and cached[0] is arg:
        return cached[1]
    sel = dict(arg or {})
    same_word = bool(sel.get("same_word", False))
    if pronounced:
        skip_silent = True
        skip_tanwin = True
    else:
        skip_silent = bool(sel.get("skip_silent_seats", True))
        skip_tanwin = bool(sel.get("skip_tanwin_seats", True))
    skip_pause = bool(sel.get("skip_pause", True))
    allow_next = bool(sel.get("allow_next_ayah_context", False))
    offset = sel.get("offset", 1)
    try:
        offset = int(offset)
    except (TypeError, ValueError):
        offset = 1
    if offset < 1:
        offset = 1
    content = {k: v for k, v in sel.items() if k not in SELECTOR_KEYS}
    content_fn = compile_when(content) if content else None
    spec = (same_word, skip_silent, skip_tanwin, skip_pause, allow_next, offset, content_fn)
    _SELECTOR_ARG_CACHE[key] = (arg, spec)
    return spec


def _make_selector_fn(direction: int, pronounced: bool):
    def fn(arg, idx, ctx):
        if ctx.active_stream != "cur":
            return False
        (same_word, skip_silent, skip_tanwin, skip_pause, allow_next,
         offset, content_fn) = _selector_spec(arg, pronounced)
        ref = ctx.find_neighbor(
            idx,
            direction,
            same_word=same_word,
            skip_silent=skip_silent,
            skip_tanwin=skip_tanwin,
            skip_pause=skip_pause,
            allow_next_ayah_context=allow_next,
            offset=offset,
        )
        if ref is None:
            return False
        if content_fn is None:
            return True
        stream, ni = ref
        with ctx.at(stream, ni):
            return content_fn(ni, ctx, None)
    return fn


# ---------------------------------------------------------------------------
# Profile / hints predicates
# ---------------------------------------------------------------------------
def p_profile_flag(arg, idx, ctx):
    if isinstance(arg, Mapping):
        path = str(arg.get("path", ""))
        has_eq = "eq" in arg
        expected = arg.get("eq")
        val = ctx.profile_flag(path)
        if has_eq:
            return val == expected
        return bool(val)
    return bool(ctx.profile_flag(str(arg)))


def p_profile_table(arg, idx, ctx):
    table = str(arg.get("table", ""))
    contains = arg.get("contains")
    return ctx.profile_table_contains(table, contains)


def p_hint(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    if not isinstance(arg, Mapping):
        return False
    return ctx.hint_matches(dict(arg))


def p_madd_policy(arg, idx, ctx):
    rule = str(arg.get("rule", ""))
    if "includes" in arg:
        return ctx.madd_policy_allows(rule, int(arg["includes"]))
    if "counts" in arg:
        return all(ctx.madd_policy_allows(rule, int(c)) for c in arg["counts"])
    return bool(ctx.madd_policy_allows(rule, 0))


# ---------------------------------------------------------------------------
# Lexical / special predicates
# ---------------------------------------------------------------------------
def p_word_matches(arg, idx, ctx):
    word = ctx.current_word()
    entries = [arg] if isinstance(arg, str) else list(arg or ())
    keys = {_keys.lex_key(str(w)) for w in entries if w is not None}
    return word.lex_key in keys


def p_word_matches_affixed(arg, idx, ctx):
    word = ctx.current_word()
    words = arg.get("words", [])
    prefix_table = arg.get("prefix_table")
    suffix_table = arg.get("suffix_table")
    prefixes = ctx.table_glyph_values(prefix_table) if prefix_table else None
    suffixes = ctx.table_glyph_values(suffix_table) if suffix_table else None
    return _keys.match_affixed(word.lex_key, words, prefixes, suffixes)


def p_word_in_table(arg, idx, ctx):
    word = ctx.current_word()
    values = ctx.table_lex_values(str(arg))
    if values is None:
        return False
    return word.lex_key in values


def p_locator_in_table(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    if isinstance(arg, Mapping):
        table = str(arg.get("table", ""))
        kind = arg.get("kind")
    else:
        table = str(arg)
        kind = None
    return ctx.locator_has(table, idx, kind)


def _parse_locator(arg: str) -> Optional[Tuple[int, int, Optional[str]]]:
    parts = str(arg).split(":")
    if len(parts) < 2:
        return None
    try:
        sura = int(parts[0])
        ayah = int(parts[1])
    except ValueError:
        return None
    word = parts[2] if len(parts) >= 3 and parts[2] != "" else None
    return sura, ayah, word


def p_locator(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    parsed = _parse_locator(str(arg))
    if parsed is None:
        return False
    sura, ayah, word = parsed
    if ctx.ayah.sura != sura or ctx.ayah.ayah != ayah:
        return False
    if word is None:
        return True
    if word.isdigit():
        return ctx.current_word().idx == int(word)
    return ctx.current_word().lex_key == _keys.lex_key(word)


def p_muqattaat_word(arg, idx, ctx):
    word = ctx.current_word()
    words = ctx.muqattaat_words()
    value = word.lex_key in words or word.loose_key in words
    return value == _as_bool(arg)


def p_in_muqattaat_surah(arg, idx, ctx):
    value = ctx.ayah.sura in ctx.muqattaat_surahs()
    return value == _as_bool(arg)


def p_is_farq_word(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    value = ctx.word_in_locator_table("base/farq_positions")
    return value == _as_bool(arg)


def p_is_allah_word(arg, idx, ctx):
    word = ctx.current_word()
    values = ctx.table_lex_values("base/allah_words")
    loose = ctx.table_loose_values("base/allah_words")
    value = False
    if values is not None and word.lex_key in values:
        value = True
    if loose is not None and word.loose_key in loose:
        value = True
    return value == _as_bool(arg)


def p_next_letter_in_table(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    ref = ctx.find_neighbor(
        idx, +1, same_word=False, skip_silent=True, skip_tanwin=True,
        skip_pause=True, allow_next_ayah_context=False, offset=1,
    )
    if ref is None:
        return False
    stream, ni = ref
    with ctx.at(stream, ni):
        letter = ctx.current_token().letter
    return _in_table(ctx, str(arg), letter)


def p_exception_match(arg, idx, ctx):
    if ctx.active_stream != "cur":
        return False
    table = str(arg.get("table", ""))
    stem = bool(arg.get("stem", False))
    return ctx.exception_matches(table, stem)


def p_word_prefix(arg, idx, ctx):
    word = ctx.current_word()
    return _keys.word_has_prefix(word.text, arg or ())


def p_word_suffix(arg, idx, ctx):
    word = ctx.current_word()
    return _keys.word_has_suffix(word.text, arg or ())


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _build_specs() -> Dict[str, PredicateSpec]:
    specs: List[PredicateSpec] = [
        PredicateSpec("letter", {"type": "string"}, p_letter),
        PredicateSpec("letter_in", {"type": "array"}, p_letter_in),
        PredicateSpec("letter_in_table", {"type": "string"}, p_letter_in_table),
        PredicateSpec("letter_class", {"type": "string"}, p_letter_class),
        PredicateSpec("haraka", {"type": ["string", "null"]}, p_haraka),
        PredicateSpec("haraka_in", {"type": "array"}, p_haraka_in),
        PredicateSpec("has_shadda", {"type": "boolean"}, p_has_shadda),
        PredicateSpec("has_tanwin", {"type": "boolean"}, p_has_tanwin),
        PredicateSpec("is_sakin", {"type": "boolean"}, p_is_sakin),
        PredicateSpec("is_moving", {"type": "boolean"}, p_is_moving),
        PredicateSpec("is_madd_carrier", {"type": "boolean"}, p_is_madd_carrier),
        PredicateSpec("is_madd_letter", {"type": "boolean"}, p_is_madd_letter),
        PredicateSpec("carrier_role", {"type": ["string", "array"]}, p_carrier_role),
        PredicateSpec("is_silent_seat", {"type": "boolean"}, p_is_silent_seat),
        PredicateSpec("is_word_seat_before_dagger", {"type": "boolean"}, p_is_silent_seat),
        PredicateSpec("is_tanwin_seat", {"type": "boolean"}, p_is_tanwin_seat),
        PredicateSpec("is_hamza_qat", {"type": "boolean"}, p_is_hamza_qat),
        PredicateSpec("is_hamzat_wasl", {"type": "boolean"}, p_is_hamzat_wasl),
        PredicateSpec("is_hamza_ibr", {"type": "boolean"}, p_is_hamza_ibr),
        PredicateSpec("is_silent_circle", {"type": "boolean"}, p_is_silent_circle),
        PredicateSpec("is_nun_sakin_or_tanwin", {"type": "boolean"}, p_is_nun_sakin_or_tanwin),
        PredicateSpec("word_position", {"type": ["string", "integer"]}, p_word_position),
        PredicateSpec("pos_in_word", {"type": ["integer", "object"]}, p_pos_in_word),
        PredicateSpec("word_letter_count", {"type": ["integer", "object"]}, p_word_letter_count),
        PredicateSpec("is_shadda_target", {"type": "boolean"}, p_is_shadda_target),
        PredicateSpec("is_letter_variant", {"type": "string"}, p_is_letter_variant),
        PredicateSpec("pause_category", {"type": "integer"}, p_pause_category),
        PredicateSpec("pause_category_in", {"type": "array"}, p_pause_category_in),
        PredicateSpec("sakt_between", {"type": "boolean"}, p_sakt_between),
        PredicateSpec("precedes_hamzat_wasl", {"type": "boolean"}, p_precedes_hamzat_wasl),
        PredicateSpec("follows_hamzat_wasl", {"type": "boolean"}, p_follows_hamzat_wasl),
        PredicateSpec("next_ayah_starts_with", {"type": "array"}, p_next_ayah_starts_with),
        PredicateSpec("prev_ayah_ends_with", {"type": "array"}, p_prev_ayah_ends_with),
        PredicateSpec("is_first_in_word", {"type": "boolean"}, p_is_first_in_word),
        PredicateSpec("is_last_in_word", {"type": "boolean"}, p_is_last_in_word),
        PredicateSpec("profile_flag", {"type": ["string", "object"]}, p_profile_flag),
        PredicateSpec("profile_table", {"type": "object"}, p_profile_table),
        PredicateSpec("hint", {"type": "object"}, p_hint),
        PredicateSpec("madd_policy", {"type": "object"}, p_madd_policy),
        PredicateSpec("word_matches", {"type": ["array", "string"]}, p_word_matches),
        PredicateSpec("word_matches_affixed", {"type": "object"}, p_word_matches_affixed),
        PredicateSpec("word_in_table", {"type": "string"}, p_word_in_table),
        PredicateSpec("locator_in_table", {"type": ["string", "object"]}, p_locator_in_table),
        PredicateSpec("locator", {"type": "string"}, p_locator),
        PredicateSpec("muqattaat_word", {"type": "boolean"}, p_muqattaat_word),
        PredicateSpec("in_muqattaat_surah", {"type": "boolean"}, p_in_muqattaat_surah),
        PredicateSpec("is_farq_word", {"type": "boolean"}, p_is_farq_word),
        PredicateSpec("is_allah_word", {"type": "boolean"}, p_is_allah_word),
        PredicateSpec("next_letter_in_table", {"type": "string"}, p_next_letter_in_table),
        PredicateSpec("exception_match", {"type": "object"}, p_exception_match),
        PredicateSpec("word_prefix", {"type": "array"}, p_word_prefix),
        PredicateSpec("word_suffix", {"type": "array"}, p_word_suffix),
        PredicateSpec(
            "prev", {"type": "object"}, _make_selector_fn(-1, False),
            needs_selector=True,
        ),
        PredicateSpec(
            "next", {"type": "object"}, _make_selector_fn(+1, False),
            needs_selector=True,
        ),
        PredicateSpec(
            "prev_pronounced", {"type": "object"}, _make_selector_fn(-1, True),
            needs_selector=True,
        ),
        PredicateSpec(
            "next_pronounced", {"type": "object"}, _make_selector_fn(+1, True),
            needs_selector=True,
        ),
    ]
    return {s.name: s for s in specs}


PREDICATES: Dict[str, PredicateSpec] = _build_specs()
TOKEN_PREDICATES: Set[str] = {k for k, v in PREDICATES.items() if not v.needs_selector}
SELECTOR_SPEC = SelectorSpec()

# Predicate names that constitute profile/riwayah branching (lint L-21).
FORBIDDEN_BRANCHING_PREDICATES = {"riwayah_in", "riwayah_is", "riwayah", "profile_id", "riwayah_eq"}


# ---------------------------------------------------------------------------
# Compile-time AST validation
# ---------------------------------------------------------------------------
def _validate_arg(name: str, arg: Any) -> List[str]:
    errs: List[str] = []
    spec = PREDICATES.get(name)
    if spec is None:
        return [f"unknown predicate {name!r}"]
    if name in SELECTOR_PREDICATES:
        if not isinstance(arg, Mapping):
            return [f"predicate {name}: selector must be a mapping"]
        for key, val in arg.items():
            if key in SELECTOR_KEYS:
                if key == "offset" and not isinstance(val, int):
                    errs.append(f"predicate {name}: selector offset must be an integer")
                elif key != "offset" and not isinstance(val, bool):
                    errs.append(f"predicate {name}: selector {key} must be a boolean")
                continue
            if key in ("all", "any", "one_of", "not"):
                errs.extend(
                    validate_when({key: val}, path=f"{name}.{key}")
                )
                continue
            if key in SELECTOR_PREDICATES:
                errs.append(f"predicate {name}: nested selector predicate {key!r} is not allowed")
                continue
            if key not in PREDICATES:
                errs.append(f"predicate {name}: unknown selector predicate {key!r}")
                continue
            errs.extend(_validate_arg(key, val))
        return errs
    if name == "letter":
        if not isinstance(arg, str) or len(arg) != 1:
            errs.append("predicate letter: argument must be a single glyph")
    elif name in ("letter_in", "word_matches", "word_prefix", "word_suffix", "haraka_in",
                  "next_ayah_starts_with", "prev_ayah_ends_with", "pause_category_in"):
        if not isinstance(arg, (list, tuple, str)):
            errs.append(f"predicate {name}: argument must be a list")
        elif name == "haraka_in":
            for st in arg:
                if st not in HARAKA_STATES and st is not None:
                    errs.append(f"predicate haraka_in: unknown state {st!r}")
        elif name in ("word_matches", "word_prefix", "word_suffix"):
            entries = [arg] if isinstance(arg, str) else list(arg)
            for entry in entries:
                if isinstance(entry, str) and any(ch in entry for ch in "*?[]%"):
                    errs.append(
                        f"L-12 predicate {name}: wildcard/substring pattern {entry!r} is not allowed (strict lex_key only)"
                    )
    elif name == "haraka":
        if arg is not None and arg not in HARAKA_STATES:
            errs.append(f"predicate haraka: unknown state {arg!r}")
    elif name == "carrier_role":
        allowed = {"primary", "seat", "silah_glyph", None}
        vals = arg if isinstance(arg, (list, tuple)) else [arg]
        for v in vals:
            if v not in allowed:
                errs.append(f"predicate carrier_role: unknown role {v!r}")
    elif name == "word_position":
        if not (arg in ("first", "last") or (isinstance(arg, int) and not isinstance(arg, bool))):
            errs.append("predicate word_position: expected 'first', 'last' or integer")
    elif name in ("pos_in_word", "word_letter_count"):
        if isinstance(arg, Mapping):
            if set(arg) - {"min", "max"}:
                errs.append(f"predicate {name}: range keys must be min/max")
        elif not isinstance(arg, int) or isinstance(arg, bool):
            errs.append(f"predicate {name}: expected integer or {{min,max}}")
    elif name in (
        "has_shadda", "has_tanwin", "is_sakin", "is_moving", "is_madd_carrier",
        "is_madd_letter", "is_silent_seat", "is_word_seat_before_dagger",
        "is_tanwin_seat", "is_hamza_qat", "is_hamzat_wasl", "is_hamza_ibr",
        "is_silent_circle", "is_nun_sakin_or_tanwin", "is_shadda_target",
        "sakt_between", "precedes_hamzat_wasl", "follows_hamzat_wasl",
        "is_first_in_word", "is_last_in_word", "muqattaat_word",
        "in_muqattaat_surah", "is_farq_word", "is_allah_word",
    ):
        if not isinstance(arg, bool) and arg is not None:
            errs.append(f"predicate {name}: argument must be a boolean")
    elif name == "profile_flag":
        if isinstance(arg, Mapping):
            if "path" not in arg:
                errs.append("predicate profile_flag: object form requires `path`")
            if set(arg) - {"path", "eq"}:
                errs.append("predicate profile_flag: only `path` and `eq` are allowed")
        elif not isinstance(arg, str):
            errs.append("predicate profile_flag: expected path string or {path, eq}")
    elif name == "profile_table":
        if not isinstance(arg, Mapping) or "table" not in arg or "contains" not in arg:
            errs.append("predicate profile_table: requires {table, contains}")
        elif set(arg) - {"table", "contains"}:
            errs.append("predicate profile_table: unexpected keys")
    elif name == "hint":
        if not isinstance(arg, Mapping):
            errs.append("predicate hint: argument must be a mapping")
        elif "kind" not in arg and "has" not in arg:
            errs.append("predicate hint: requires `kind` (or `has`)")
    elif name == "madd_policy":
        if not isinstance(arg, Mapping) or "rule" not in arg or (
            "includes" not in arg and "counts" not in arg
        ):
            errs.append("predicate madd_policy: requires {rule, includes}")
        elif set(arg) - {"rule", "includes", "counts"}:
            errs.append("predicate madd_policy: unexpected keys")
    elif name == "word_matches_affixed":
        if not isinstance(arg, Mapping) or "words" not in arg:
            errs.append("predicate word_matches_affixed: requires {words, prefix_table?, suffix_table?}")
        elif set(arg) - {"words", "prefix_table", "suffix_table"}:
            errs.append("predicate word_matches_affixed: unexpected keys")
        else:
            wl = arg.get("words")
            for entry in (wl if isinstance(wl, (list, tuple)) else [wl]):
                if isinstance(entry, str) and any(ch in entry for ch in "*?[]%"):
                    errs.append(
                        f"L-12 predicate word_matches_affixed: wildcard/substring pattern {entry!r} is not allowed"
                    )
    elif name == "exception_match":
        if not isinstance(arg, Mapping) or "table" not in arg:
            errs.append("predicate exception_match: requires {table, stem?}")
        elif set(arg) - {"table", "stem"}:
            errs.append("predicate exception_match: unexpected keys")
    elif name == "locator_in_table":
        if isinstance(arg, Mapping):
            if "table" not in arg or set(arg) - {"table", "kind"}:
                errs.append("predicate locator_in_table: requires {table, kind?}")
        elif not isinstance(arg, str):
            errs.append("predicate locator_in_table: expected table id or {table, kind?}")
    elif name == "locator":
        if _parse_locator(str(arg)) is None:
            errs.append(f"predicate locator: invalid locator {arg!r} (expected sura:ayah[:word])")
    elif name in ("letter_in_table", "word_in_table", "next_letter_in_table", "letter_class"):
        if not isinstance(arg, str) or not arg:
            errs.append(f"predicate {name}: expected a non-empty string")
    elif name in ("is_letter_variant",):
        if not isinstance(arg, str):
            errs.append("predicate is_letter_variant: expected variant name")
    elif name in ("pause_category",):
        if not isinstance(arg, int) or isinstance(arg, bool):
            errs.append("predicate pause_category: expected integer")
    return errs


def validate_when(when: Any, *, path: str = "when") -> List[str]:
    """Validate a predicate AST; return list of error strings (L-06/L-21)."""
    errs: List[str] = []
    if when is None:
        return [f"{path}: predicate must be a mapping"]
    if not isinstance(when, Mapping):
        return [f"{path}: predicate must be a mapping, got {type(when).__name__}"]
    if len(when) == 0:
        return []
    if len(when) > 1:
        # Multi-key leaf mapping is an implicit `all` (arch §3.2 examples).
        errs: List[str] = []
        for k, v in when.items():
            if k in ("all", "any", "one_of", "not"):
                errs.append(f"{path}: combinator {k!r} cannot be combined with other keys")
                continue
            errs.extend(validate_when({k: v}, path=f"{path}.{k}"))
        return errs
    key, val = next(iter(when.items()))
    if key in FORBIDDEN_BRANCHING_PREDICATES:
        errs.append(f"{path}: predicate {key!r} is forbidden (L-21: no profile-id branching)")
        return errs
    if key in ("all", "any", "one_of"):
        if not isinstance(val, list):
            errs.append(f"{path}.{key}: expected a list")
            return errs
        if key in ("all", "any") and len(val) == 0:
            pass  # empty all = true, empty any = false
        for i, child in enumerate(val):
            errs.extend(validate_when(child, path=f"{path}.{key}[{i}]"))
        return errs
    if key == "not":
        if not isinstance(val, Mapping):
            errs.append(f"{path}.not: expected a predicate mapping")
            return errs
        return validate_when(val, path=f"{path}.not")
    if key not in PREDICATES:
        errs.append(f"{path}: unknown predicate {key!r}")
        return errs
    if key == "profile_flag":
        path_arg = arg_path = val.get("path") if isinstance(val, Mapping) else val
        if isinstance(path_arg, str) and (
            path_arg == "id" or path_arg.startswith("id.") or path_arg.startswith("metadata.id")
        ):
            errs.append(f"{path}: profile_flag on profile id is forbidden (L-21)")
    for e in _validate_arg(key, val):
        errs.append(f"{path}: {e}")
    return errs


def validate_selector_references(when: Any) -> List[str]:
    """Placeholder — selector table refs are validated by the compiler."""
    return []


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_when(
    when: Any,
    token_idx: int,
    ctx,
    trace: Optional[Dict[str, Any]] = None,
) -> bool:
    """Evaluate a predicate AST; optionally record every leaf result in trace."""
    if when is None:
        return True
    if isinstance(when, dict):
        if not when:
            return True
    elif isinstance(when, Mapping) and not when:
        return True
    elif not isinstance(when, Mapping):
        return False
    if len(when) > 1:
        result = True
        for k, v in when.items():
            if k in ("all", "any", "one_of", "not"):
                result = False
                continue
            if not evaluate_when({k: v}, token_idx, ctx, trace):
                result = False
        return result
    key, val = next(iter(when.items()))
    if key == "all":
        result = True
        for child in val:
            if not evaluate_when(child, token_idx, ctx, trace):
                result = False
        return result
    if key == "any":
        result = False
        for child in val:
            if evaluate_when(child, token_idx, ctx, trace):
                result = True
        return result
    if key == "not":
        return not evaluate_when(val, token_idx, ctx, trace)
    if key == "one_of":
        trues = sum(1 for child in val if evaluate_when(child, token_idx, ctx, trace))
        return trues == 1
    spec = PREDICATES.get(key)
    if spec is None:
        result = False
    else:
        try:
            result = bool(spec.fn(val, token_idx, ctx))
        except Exception:
            result = False
    if trace is not None:
        trace[key] = result
    return result


def evaluate_where(when: Any, token_idx: int, ctx) -> Tuple[bool, Dict[str, bool]]:
    trace: Dict[str, bool] = {}
    ok = evaluate_when(when, token_idx, ctx, trace)
    return ok, trace


def compile_when(when: Any):
    """Compile a predicate AST once into a fast callable (idx, ctx, trace).

    Semantics match :func:`evaluate_when` exactly; this avoids repeated dict
    dispatch and recursion on the hot per-token/per-rule path.
    """
    if when is None:
        return lambda idx, ctx, trace: True
    if isinstance(when, dict):
        if not when:
            return lambda idx, ctx, trace: True
    elif isinstance(when, Mapping):
        if not when:
            return lambda idx, ctx, trace: True
    else:
        return lambda idx, ctx, trace: False
    if len(when) > 1:
        return lambda idx, ctx, trace: evaluate_when(when, idx, ctx, trace)
    key, val = next(iter(when.items()))
    if key == "all":
        fns = [compile_when(c) for c in val]
        def _all(idx, ctx, trace):
            result = True
            for f in fns:
                if not f(idx, ctx, trace):
                    result = False
            return result
        return _all
    if key == "any":
        fns = [compile_when(c) for c in val]
        def _any(idx, ctx, trace):
            result = False
            for f in fns:
                if f(idx, ctx, trace):
                    result = True
            return result
        return _any
    if key == "not":
        fn = compile_when(val)
        return lambda idx, ctx, trace: not fn(idx, ctx, trace)
    if key == "one_of":
        fns = [compile_when(c) for c in val]
        def _one_of(idx, ctx, trace):
            trues = 0
            for f in fns:
                if f(idx, ctx, trace):
                    trues += 1
            return trues == 1
        return _one_of
    spec = PREDICATES.get(key)
    if spec is None:
        return lambda idx, ctx, trace: False
    pred_fn = spec.fn
    def _leaf(idx, ctx, trace):
        try:
            result = bool(pred_fn(val, idx, ctx))
        except Exception:
            result = False
        if trace is not None:
            trace[key] = result
        return result
    return _leaf


__all__ = [
    "PREDICATES",
    "PredicateSpec",
    "SelectorSpec",
    "SELECTOR_KEYS",
    "SELECTOR_PREDICATES",
    "TOKEN_PREDICATES",
    "HARAKA_STATES",
    "HARAKA_STATES_OR_NULL",
    "BUILTIN_LETTER_CLASSES",
    "MUQATTAAT_WORDS_FALLBACK",
    "MUQATTAAT_SURAHS_FALLBACK",
    "FORBIDDEN_BRANCHING_PREDICATES",
    "validate_when",
    "validate_selector_references",
    "evaluate_when",
    "evaluate_where",
    "compile_when",
]
