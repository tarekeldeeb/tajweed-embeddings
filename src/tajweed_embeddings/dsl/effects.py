"""Closed effect vocabulary (architecture §3.4) and ValueExpr resolution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .models import VALUE_EXPR_KEYS, Effect

HARAKA_STATES = (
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
MUTABLE_SIFAT_BITS = ("isti_la",)
SIFAT_BITS = ("jahr", "strength_0", "strength_1", "isti_la", "infitah", "idhlaq")

# Metadata keys allowed by §3.4 (catalog may narrow per vector rule).
GLOBAL_METADATA_KEYS: Tuple[str, ...] = (
    "sakt_kind",
    "ishmam_kind",
    "ikhfa_target",
    "iqlab_target",
    "idgham_target",
    "imala_kind",
    "carrier",
    "r_imala",
    "ha_kinaya_kind",
    "idkhal_count",
    "two_hamza_face",
    "two_word_hamza",
    "ibdal_kind",
    "silat_kind",
    "small_seen",
    "rawm_ishmam",
    "qalqalah_kind",
    "madd_kind",
    "naql_role",
    "ha_sakt",
    "ghunnah_kind",
    "farsh_rule",
    "waqf_hamza",
    "stop_imala_ha_tanith",
)

# Value-type policy for metadata keys (bool / int / str / enum list).
METADATA_KEY_TYPES: Dict[str, Any] = {
    "carrier": "bool",
    "r_imala": "bool",
    "small_seen": "bool",
    "ha_sakt": "bool",
    "idkhal_count": "int",
    "ikhfa_target": "str",
    "iqlab_target": "str",
    "idgham_target": "str",
    "sakt_kind": "str",
    "ishmam_kind": "str",
    "imala_kind": "str",
    "ha_kinaya_kind": "str",
    "two_hamza_face": "str",
    "two_word_hamza": "str",
    "ibdal_kind": "str",
    "silat_kind": "str",
    "rawm_ishmam": "str",
    "qalqalah_kind": "str",
    "madd_kind": "str",
    "naql_role": "str",
    "ghunnah_kind": "str",
    "farsh_rule": "str",
    "waqf_hamza": "str",
    "stop_imala_ha_tanith": "str",
}

FLAG_EFFECT_OPS = {
    "set_flag",
    "clear_flag",
    "cross_stop",
    "cross_start",
    "next_cross_start",
}
DECLARATIVE_OPS = {"flag_scope", "on_stop", "on_start"}


@dataclass(frozen=True)
class EffectSpec:
    name: str
    arg_schema: Any
    fn: Callable[[Any, Any, int, Any], Optional[Dict[str, Any]]]


# ---------------------------------------------------------------------------
# ValueExpr resolution
# ---------------------------------------------------------------------------
def is_value_expr(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and len(value) == 1
        and next(iter(value)) in VALUE_EXPR_KEYS
    )


def resolve_value(expr: Any, idx: int, ctx, target_ref=None) -> Any:
    """Resolve a ValueExpr at the currently active token stream/index."""
    if not is_value_expr(expr):
        return expr
    key, field = next(iter(expr.items()))
    if key == "from_hint":
        return ctx.hint_field(idx, str(field))
    if key == "from_profile":
        return ctx.profile_flag(str(field))
    if key == "from_token":
        tok = ctx.current_token()
        if field == "letter":
            return tok.letter
        if field == "haraka":
            return tok.haraka
        if field == "base_haraka":
            return tok.base_haraka
        if field == "carrier_role":
            return tok.carrier_role
        if field == "raw":
            return tok.raw
        return getattr(tok, str(field), None)
    if key in ("from_next_pronounced", "from_prev_pronounced"):
        direction = +1 if key == "from_next_pronounced" else -1
        ref = ctx.find_neighbor(
            idx, direction, same_word=False, skip_silent=True, skip_tanwin=True,
            skip_pause=True, allow_next_ayah_context=True, offset=1,
        )
        if ref is None:
            return None
        stream, ni = ref
        with ctx.at(stream, ni):
            tok = ctx.current_token()
            if field == "letter":
                return tok.letter
            if field == "haraka":
                return tok.haraka
            if field == "base_haraka":
                return tok.base_haraka
            if field == "carrier_role":
                return tok.carrier_role
            return getattr(tok, str(field), None)
    return None


# ---------------------------------------------------------------------------
# Effect functions. Each returns a trace effect record (or None to skip).
# ---------------------------------------------------------------------------
def _trace(op: str, *, target=None, applied: bool = True, **extra) -> Dict[str, Any]:
    out: Dict[str, Any] = {"op": op}
    if target is not None:
        out["target"] = target[1] if isinstance(target, tuple) else target
    out["applied"] = applied
    out.update(extra)
    return out


def _target_descriptor(ctx, target, idx):
    ref = ctx.resolve_effect_target(target, idx)
    return ref  # Optional[(stream, index)]


def e_set_flag(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None:
        return _trace("set_flag", rule=arg, applied=False, status="no_target")
    stream, ti = ref
    if stream != "cur":
        # Cross-ayah target: record a cross-start carry rather than touching a
        # non-existent token in this ayah.
        ctx.state.add_next_cross_start(str(arg))
        return _trace("set_flag", rule=arg, target=ti, applied=True, status="cross_ayah")
    status = ctx.state.set_flag(ti, str(arg))
    return _trace("set_flag", rule=arg, target=ti, applied=(status == "applied"), status=status)


def e_clear_flag(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None:
        return _trace("clear_flag", rule=arg, applied=False, status="no_target")
    stream, ti = ref
    if stream == "cur":
        ctx.state.clear_flag(ti, str(arg))
    return _trace("clear_flag", rule=arg, target=ti, applied=True, status="cleared")


def e_haraka_override(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None:
        return _trace("haraka_override", applied=False, status="no_target")
    stream, ti = ref
    if stream != "cur":
        return _trace("haraka_override", target=ti, applied=False, status="cross_ayah")
    with ctx.stream_scope("cur"):
        value = resolve_value(arg, idx, ctx)
    if value is not None and value not in HARAKA_STATES:
        return _trace("haraka_override", target=ti, applied=False, status="invalid_state")
    ctx.state.haraka_override(ti, value)
    return _trace("haraka_override", target=ti, applied=True, state=value)


def e_add_shadda(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None:
        return _trace("add_shadda", applied=False, status="no_target")
    stream, ti = ref
    if stream != "cur":
        # Add shadda into the next ayah's carried haraka override.  Read the
        # target token from the neighbour stream at the resolved index (not
        # the source index left on the context).
        with ctx.at(stream, ti):
            tok = ctx.current_token()
            cur = tok.haraka
        new = _compose_shadda(cur)
        if new != cur:
            ctx.state.add_next_haraka_override(ti, new)
        return _trace("add_shadda", target=ti, applied=(new != cur), status="cross_ayah")
    status = ctx.state.add_shadda(ti)
    return _trace("add_shadda", target=ti, applied=(status == "applied"), status=status)


def _compose_shadda(cur: Optional[str]) -> Optional[str]:
    if cur in ("fatha", "kasra", "damma"):
        return cur + "_shadda"
    if cur == "sukun":
        return "sukun_shadda"
    if cur is None:
        return "sukun_shadda"
    return cur


def e_set_sifat_bit(arg, target, idx, ctx):
    if not isinstance(arg, Mapping):
        return _trace("set_sifat_bit", applied=False, status="invalid")
    bit = str(arg.get("bit", ""))
    value = int(arg.get("value", 0))
    ref = _target_descriptor(ctx, target, idx)
    if bit not in MUTABLE_SIFAT_BITS:
        return _trace("set_sifat_bit", bit=bit, applied=False, status="immutable_bit")
    if ref is None or ref[0] != "cur":
        return _trace("set_sifat_bit", bit=bit, applied=False, status="no_target")
    ctx.state.set_sifat_bit(ref[1], bit, value)
    return _trace("set_sifat_bit", target=ref[1], bit=bit, value=value, applied=True)


def e_set_letter(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None or ref[0] != "cur":
        return _trace("set_letter", applied=False, status="no_target")
    ctx.state.set_letter(ref[1], str(arg))
    return _trace("set_letter", target=ref[1], letter=arg, applied=True)


def e_cross_stop(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None:
        return _trace("cross_stop", rule=arg, applied=False, status="no_target")
    stream, ti = ref
    if stream == "cur":
        ctx.state.add_cross_stop(ti, str(arg))
    return _trace("cross_stop", rule=arg, target=ti, applied=(stream == "cur"))


def e_cross_start(arg, target, idx, ctx):
    effective_target = target
    # A default-source cross_start on a rule whose `add_shadda` lands on the
    # next pronounced token is attached to that shadda target (the word whose
    # written idghām shadda must be dropped when starting there), matching the
    # legacy extended engine's add_cross_target(nxt) semantics.
    if target == "source" and getattr(ctx, "current_rule", None) is not None:
        has_next_shadda = any(
            getattr(e, "op", None) == "add_shadda"
            and getattr(e, "target", None) == "next_pronounced"
            for e in (ctx.current_rule.effects or ())
        )
        if has_next_shadda:
            eff_ref = ctx.resolve_effect_target("next_pronounced", idx)
            if eff_ref is not None:
                effective_target = "next_pronounced"
    ref = _target_descriptor(ctx, effective_target, idx)
    if ref is None:
        return _trace("cross_start", rule=arg, applied=False, status="no_target")
    stream, ti = ref
    if stream == "cur":
        ctx.state.add_cross_start(ti, str(arg))
    else:
        ctx.state.add_next_cross_start(str(arg))
    return _trace("cross_start", rule=arg, target=ti, applied=True)


def e_next_cross_start(arg, target, idx, ctx):
    ctx.state.add_next_cross_start(str(arg))
    return _trace("next_cross_start", rule=arg, applied=True)


def e_stop_restore(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None or ref[0] != "cur":
        return _trace("stop_restore_haraka", applied=False, status="no_target")
    with ctx.stream_scope("cur"):
        value = resolve_value(arg, idx, ctx)
    if value is not None and value not in HARAKA_STATES:
        return _trace("stop_restore_haraka", target=ref[1], applied=False, status="invalid_state")
    ctx.state.add_stop_restore(ref[1], value)
    return _trace("stop_restore_haraka", target=ref[1], applied=True, state=value)


def e_start_restore(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    if ref is None or ref[0] != "cur":
        return _trace("start_restore_haraka", applied=False, status="no_target")
    with ctx.stream_scope("cur"):
        value = resolve_value(arg, idx, ctx)
    if value is not None and value not in HARAKA_STATES:
        return _trace("start_restore_haraka", target=ref[1], applied=False, status="invalid_state")
    ctx.state.add_start_restore(ref[1], value)
    return _trace("start_restore_haraka", target=ref[1], applied=True, state=value)


def e_next_haraka_override(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    with ctx.stream_scope("cur"):
        value = resolve_value(arg, idx, ctx)
    if value is not None and value not in HARAKA_STATES:
        return _trace("next_haraka_override", applied=False, status="invalid_state")
    key = ref[1] if (ref is not None and ref[0] != "cur") else 0
    ctx.state.add_next_haraka_override(key, value)
    return _trace("next_haraka_override", target=key, applied=True, state=value)


def e_metadata(arg, target, idx, ctx):
    if not isinstance(arg, Mapping):
        return _trace("metadata", applied=False, status="invalid")
    ref = _target_descriptor(ctx, target, idx)
    if ref is None or ref[0] != "cur":
        return _trace("metadata", applied=False, status="no_target")
    ti = ref[1]
    with ctx.stream_scope("cur"):
        for key, expr in arg.items():
            value = resolve_value(expr, idx, ctx)
            ctx.state.add_metadata(ti, str(key), value)
    return _trace("metadata", target=ti, keys=sorted(str(k) for k in arg), applied=True)


def e_add_optional_face(arg, target, idx, ctx):
    ref = _target_descriptor(ctx, target, idx)
    ti = ref[1] if (ref is not None and ref[0] == "cur") else idx
    ctx.state.add_optional_face(ti, arg if isinstance(arg, Mapping) else {})
    return _trace("add_optional_face", target=ti, applied=True)


def e_suppress(arg, target, idx, ctx):
    if not isinstance(arg, Mapping):
        return _trace("suppress", applied=False, status="invalid")
    rule_id = str(arg.get("rule_id", ""))
    mode = str(arg.get("mode", "block"))
    ref = _target_descriptor(ctx, target, idx)
    if ref is None or ref[0] != "cur":
        return _trace("suppress", rule_id=rule_id, applied=False, status="no_target")
    ti = ref[1]
    blocker = getattr(getattr(ctx, "current_rule", None), "id", None)
    if mode == "clear":
        ctx.state.clear_suppressed_rule(ti, rule_id)
    elif mode == "block":
        ctx.state.block_rule(ti, rule_id, blocker=blocker)
    else:
        return _trace("suppress", rule_id=rule_id, target=ti, applied=False, status="invalid_mode")
    return _trace("suppress", rule_id=rule_id, mode=mode, target=ti, applied=True)


def e_declarative(arg, target, idx, ctx):
    return None


def _build_registry() -> Dict[str, EffectSpec]:
    specs = [
        EffectSpec("set_flag", {"type": "string"}, e_set_flag),
        EffectSpec("clear_flag", {"type": "string"}, e_clear_flag),
        EffectSpec("flag_scope", {"enum": ["source", "span"]}, e_declarative),
        EffectSpec("haraka_override", {"type": ["string", "null", "object"]}, e_haraka_override),
        EffectSpec("add_shadda", {"type": ["object", "string", "null"]}, e_add_shadda),
        EffectSpec("set_sifat_bit", {"type": "object"}, e_set_sifat_bit),
        EffectSpec("set_letter", {"type": "string"}, e_set_letter),
        EffectSpec("cross_stop", {"type": "string"}, e_cross_stop),
        EffectSpec("cross_start", {"type": "string"}, e_cross_start),
        EffectSpec("stop_restore_haraka", {"type": ["string", "object"]}, e_stop_restore),
        EffectSpec("start_restore_haraka", {"type": ["string", "object"]}, e_start_restore),
        EffectSpec("next_cross_start", {"type": "string"}, e_next_cross_start),
        EffectSpec("next_haraka_override", {"type": ["string", "null", "object"]}, e_next_haraka_override),
        EffectSpec("metadata", {"type": "object"}, e_metadata),
        EffectSpec("on_stop", {"type": "object"}, e_declarative),
        EffectSpec("on_start", {"type": "object"}, e_declarative),
        EffectSpec("add_optional_face", {"type": "object"}, e_add_optional_face),
        EffectSpec("suppress", {"type": "object"}, e_suppress),
    ]
    return {s.name: s for s in specs}


EFFECTS: Dict[str, EffectSpec] = _build_registry()


def apply_effect(effect: Effect, idx: int, ctx) -> Optional[Dict[str, Any]]:
    spec = EFFECTS.get(effect.op)
    if spec is None or effect.op in DECLARATIVE_OPS:
        return None
    try:
        return spec.fn(effect.arg, effect.target, idx, ctx)
    except Exception as exc:  # pragma: no cover - defensive trace
        return {
            "op": effect.op,
            "target": idx,
            "applied": False,
            "status": "error",
            "error": str(exc),
        }


def apply_effects(effects: Iterable[Effect], idx: int, ctx) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for eff in effects:
        rec = apply_effect(eff, idx, ctx)
        if rec is not None:
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Validation helpers (used by dsl.validator)
# ---------------------------------------------------------------------------
def _is_haraka_or_expr(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value in HARAKA_STATES
    return is_value_expr(value)


def validate_effect_shape(
    effect: Effect,
    *,
    allowed_metadata: Optional[Iterable[str]] = None,
    metadata_types: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Validate one effect's op/arg shape; return error strings (empty = ok)."""
    errors: List[str] = []
    op, arg, target = effect.op, effect.arg, effect.target
    if op not in EFFECTS:
        return [f"unknown effect op {op!r}"]
    if target == "span":
        errors.append("effect target 'span' is not allowed in v3 rulepack (L-11)")
    elif not (
        target in ("source", "next_pronounced", "prev_pronounced")
        or (isinstance(target, Mapping) and set(target) <= {"offset"} and isinstance(target.get("offset"), int))
    ):
        errors.append(f"effect {op}: invalid target {target!r}")
    if op in FLAG_EFFECT_OPS or op == "flag_scope":
        if op == "flag_scope":
            if arg not in ("source", "span"):
                errors.append(f"effect flag_scope: invalid scope {arg!r}")
        elif not isinstance(arg, str) or not arg:
            errors.append(f"effect {op}: expected rule name string")
    elif op == "haraka_override":
        if not _is_haraka_or_expr(arg):
            errors.append(f"effect haraka_override: invalid value {arg!r}")
    elif op in ("stop_restore_haraka", "start_restore_haraka"):
        if not _is_haraka_or_expr(arg):
            errors.append(f"effect {op}: invalid state {arg!r}")
    elif op == "next_haraka_override":
        if not _is_haraka_or_expr(arg):
            errors.append("effect next_haraka_override: invalid state")
    elif op == "set_sifat_bit":
        if not isinstance(arg, Mapping):
            errors.append("effect set_sifat_bit: expected {bit, value}")
        else:
            if arg.get("bit") not in MUTABLE_SIFAT_BITS:
                errors.append(
                    f"effect set_sifat_bit: bit {arg.get('bit')!r} not mutable "
                    f"(allowed: {MUTABLE_SIFAT_BITS})"
                )
            if arg.get("value") not in (0, 1):
                errors.append("effect set_sifat_bit: value must be 0 or 1")
    elif op == "set_letter":
        if not isinstance(arg, str) or len(arg) != 1:
            errors.append("effect set_letter: expected single glyph")
    elif op == "metadata":
        if not isinstance(arg, Mapping) or not arg:
            errors.append("effect metadata: expected a non-empty mapping")
        else:
            allowed = set(GLOBAL_METADATA_KEYS) if allowed_metadata is None else set(allowed_metadata)
            types = dict(METADATA_KEY_TYPES)
            if metadata_types:
                types.update(metadata_types)
            for key, val in arg.items():
                if not isinstance(key, str) or not key:
                    errors.append("effect metadata: empty metadata key")
                    continue
                if key not in allowed:
                    errors.append(f"effect metadata: key {key!r} not allowed by catalog (L-10)")
                    continue
                if is_value_expr(val):
                    continue
                expected = types.get(key)
                if expected == "bool" and not isinstance(val, bool):
                    errors.append(f"effect metadata: key {key!r} expects bool")
                elif expected == "int" and (not isinstance(val, int) or isinstance(val, bool)):
                    errors.append(f"effect metadata: key {key!r} expects int")
                elif expected == "str" and not isinstance(val, str):
                    errors.append(f"effect metadata: key {key!r} expects string")
    elif op == "add_optional_face":
        if not isinstance(arg, Mapping) or "faces" not in arg or "rule" not in arg:
            errors.append("effect add_optional_face: requires a face entry {rule, faces, ...}")
    elif op == "suppress":
        if not isinstance(arg, Mapping) or not arg.get("rule_id"):
            errors.append("effect suppress: requires {rule_id, mode}")
        elif arg.get("mode") not in ("clear", "block"):
            errors.append("effect suppress: mode must be 'clear' or 'block'")
    elif op in ("on_stop", "on_start"):
        if not isinstance(arg, Mapping):
            errors.append(f"effect {op}: expected action mapping")
        else:
            errors.extend(validate_action_map(arg, action=op, allowed_metadata=allowed_metadata))
    return errors


def validate_action_map(
    actions: Mapping[str, Any],
    *,
    action: str = "on_stop",
    allowed_metadata: Optional[Iterable[str]] = None,
) -> List[str]:
    errors: List[str] = []
    if not isinstance(actions, Mapping):
        return [f"{action}: action map must be a mapping"]
    allowed_keys = {"clear_flag", "set_flag", "haraka_override", "metadata", "clear_metadata"}
    for key in actions:
        if key not in allowed_keys:
            errors.append(f"{action}: unknown action key {key!r}")
    for key in ("clear_flag", "set_flag", "clear_metadata"):
        if key in actions:
            val = actions[key]
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(f"{action}.{key}: expected list of strings")
    if "haraka_override" in actions:
        if not _is_haraka_or_expr(actions["haraka_override"]):
            errors.append(f"{action}.haraka_override: invalid state")
    if "metadata" in actions:
        if not isinstance(actions["metadata"], Mapping):
            errors.append(f"{action}.metadata: expected mapping")
        else:
            allowed = set(GLOBAL_METADATA_KEYS) if allowed_metadata is None else set(allowed_metadata)
            for key in actions["metadata"]:
                if key not in allowed:
                    errors.append(f"{action}.metadata: key {key!r} not allowed by catalog (L-10)")
    return errors


__all__ = [
    "EFFECTS",
    "EffectSpec",
    "GLOBAL_METADATA_KEYS",
    "METADATA_KEY_TYPES",
    "MUTABLE_SIFAT_BITS",
    "HARAKA_STATES",
    "FLAG_EFFECT_OPS",
    "DECLARATIVE_OPS",
    "is_value_expr",
    "resolve_value",
    "apply_effect",
    "apply_effects",
    "validate_effect_shape",
    "validate_action_map",
]
