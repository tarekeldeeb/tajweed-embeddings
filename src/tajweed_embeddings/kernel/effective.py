"""EffectiveAyahBuilder: text + overlay ops + hints -> tokens/words (§4.3)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .hints import HintsDoc, slice_hints, validate_hints
from .layout import LAYOUT_V3
from .store import PAUSE_ONLY
from .tokenizer import (
    DEFAULT_ALIASES,
    DEFAULT_DIACRITIC_CHARS,
    DEFAULT_HARAKA_BASE_MAP,
    DEFAULT_MARKER_CHARS,
    DEFAULT_PAUSE_CATEGORIES,
    DEFAULT_PAUSE_CHARS,
    DEFAULT_PAUSE_PRECEDENCE,
    TokenStream,
    parse_canonical,
    slice_token_stream,
)
from .types import AyahContext, EffectiveAyah

NORMALIZATION_VERSION = "v3-norm-1"


def _letters_from_sifat(sifat: Mapping[str, Any]) -> Tuple[str, ...]:
    exclude = set(DEFAULT_DIACRITIC_CHARS) | set(DEFAULT_MARKER_CHARS) | set(DEFAULT_PAUSE_CHARS)
    return tuple(sorted(k for k in sifat if k not in exclude))


def _pause_config_from_tables(tables) -> Tuple[Tuple[str, ...], Dict[str, int]]:
    precedence: Tuple[str, ...] = DEFAULT_PAUSE_PRECEDENCE
    categories: Dict[str, int] = dict(DEFAULT_PAUSE_CATEGORIES)
    body = None
    if tables is not None:
        try:
            body = tables.get("base/pause_precedence")
        except Exception:
            body = None
    if isinstance(body, Mapping):
        for key in ("precedence", "order", "values", "glyphs"):
            val = body.get(key)
            if isinstance(val, list) and val:
                precedence = tuple(str(x) for x in val)
                break
        for key in ("categories", "char_categories", "mapping", "map"):
            val = body.get(key)
            if isinstance(val, Mapping):
                categories.update({str(k): int(v) for k, v in val.items()})
                break
        # Also accept a direct glyph->category map at top-level.
        direct = {str(k): v for k, v in body.items() if isinstance(k, str) and len(k) == 1 and isinstance(v, int)}
        if direct:
            categories.update(direct)
    return precedence, categories


class EffectiveAyahBuilder:
    """Build EffectiveAyah objects from the v3 store for a compiled profile."""

    def __init__(self, store, profile, tables):
        self.store = store
        self.profile = profile
        self.tables = tables
        try:
            self.sifat = store.sifat()
        except Exception:
            self.sifat = {}
        self.letters = _letters_from_sifat(self.sifat) if self.sifat else None
        self.pause_precedence, self.pause_categories = _pause_config_from_tables(tables)
        self._carrier_policy = None
        if tables is not None:
            try:
                carrier_tbl = tables.get("base/carrier")
                if isinstance(carrier_tbl, Mapping):
                    self._carrier_policy = carrier_tbl
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _tokenize(self, text: str, *, ayah_end_pause: bool = True) -> TokenStream:
        return parse_canonical(
            text,
            letters=self.letters,
            aliases=DEFAULT_ALIASES,
            diacritic_chars=set(DEFAULT_DIACRITIC_CHARS),
            pause_chars=set(DEFAULT_PAUSE_CHARS),
            marker_chars=set(DEFAULT_MARKER_CHARS),
            haraka_base_map=DEFAULT_HARAKA_BASE_MAP,
            pause_precedence=self.pause_precedence,
            pause_char_categories=self.pause_categories,
            ayah_end_pause=ayah_end_pause,
            policy=self._carrier_policy,
        )

    def _make_effective(
        self,
        *,
        sura: int,
        ayah: int,
        riwayah: str,
        text: str,
        stream: TokenStream,
        hints: HintsDoc,
        source: str,
        hafs_ayahs: Sequence[int],
        rule_ops: Sequence[dict] = (),
        optional_faces: Sequence[dict] = (),
        overlay_id: Optional[str] = None,
    ) -> EffectiveAyah:
        if stream.warnings:
            # Residual markers are stripped defensively by the tokenizer; they
            # are recorded as kernel warnings (never present in valid data).
            pass
        eff = EffectiveAyah(
            sura=int(sura),
            ayah=int(ayah),
            riwayah=riwayah,
            text=text,
            tokens=tuple(stream.tokens),
            words=tuple(stream.word_objects()),
            hints=hints,
            pause_categories=stream.pause_categories,
            source=source,
            hafs_ayahs=tuple(int(x) for x in hafs_ayahs),
            normalization_version=NORMALIZATION_VERSION,
            rule_ops=tuple(rule_ops or ()),
            optional_faces_ops=tuple(optional_faces or ()),
            overlay_id=overlay_id,
        )
        errors = validate_hints(hints, n_letters=len(eff.tokens), layout=LAYOUT_V3)
        if errors:
            raise ValueError(
                f"invalid hints for {riwayah} {sura}:{ayah}: " + "; ".join(errors)
            )
        return eff

    # ------------------------------------------------------------------
    def build(self, sura: int, ayah: int, context: Optional[AyahContext] = None) -> EffectiveAyah:
        profile_id = str(getattr(self.profile, "id", ""))
        text = self.store.effective_text(profile_id, sura, ayah)
        hints = self.store.hints(profile_id, sura, ayah)
        rule_ops = self.store.overlay_ops(profile_id, sura, ayah)
        optional_faces = self.store.optional_faces(profile_id, sura, ayah)
        if self.store.has_pack(profile_id):
            source = "hafs_pack" if profile_id == "hafs" else "pack"
        elif self.store._overlay_for(profile_id) is not None:
            source = "overlay"
        else:
            source = "custom"
        try:
            hafs = self.store.hafs_ayahs_for(profile_id, sura, ayah)
        except Exception:
            hafs = [ayah]
        overlay_id = None
        ov = self.store._overlay_for(profile_id)
        if ov is not None:
            overlay_id = ov.get("id")
        if context is not None and context.carry is not None:
            hints = _apply_carry_to_hints(hints, context)
        stream = self._tokenize(text, ayah_end_pause=True)
        return self._make_effective(
            sura=sura,
            ayah=ayah,
            riwayah=profile_id,
            text=text,
            stream=stream,
            hints=hints,
            source=source,
            hafs_ayahs=hafs,
            rule_ops=rule_ops,
            optional_faces=optional_faces,
            overlay_id=overlay_id,
        )

    def build_custom(
        self,
        text: str,
        riwayah: str,
        context: Optional[AyahContext] = None,
    ) -> EffectiveAyah:
        sura = int(context.sura) if context is not None else 0
        ayah = int(context.ayah) if context is not None else 0
        stream = self._tokenize(text or "", ayah_end_pause=False)
        return self._make_effective(
            sura=sura,
            ayah=ayah,
            riwayah=riwayah,
            text=text or "",
            stream=stream,
            hints=HintsDoc.empty(),
            source="custom",
            hafs_ayahs=(),
        )

    def slice(self, ayah: EffectiveAyah, token_range: Any) -> EffectiveAyah:
        """Slice an EffectiveAyah to a token range; re-index + remap hints."""
        if isinstance(token_range, slice):
            start = 0 if token_range.start is None else int(token_range.start)
            end = len(ayah.tokens) if token_range.stop is None else int(token_range.stop)
        elif (
            isinstance(token_range, (tuple, list))
            and len(token_range) == 2
            and all(isinstance(x, int) for x in token_range)
        ):
            start, end = int(token_range[0]), int(token_range[1])
        else:
            indices = [int(i) for i in token_range]
            if not indices:
                start, end = 0, 0
            else:
                start, end = min(indices), max(indices) + 1
        start = max(0, min(start, len(ayah.tokens)))
        end = max(start, min(end, len(ayah.tokens)))
        stream = slice_token_stream(
            TokenStream(
                tokens=list(ayah.tokens),
                words=[list(range(w.first, w.last + 1)) for w in ayah.words],
                word_texts=[w.text for w in ayah.words],
            ),
            start,
            end,
        )
        # A sliced subtext is not an ayah end: reset the final token's default
        # ayah-end pause to word-boundary unless it carried an explicit glyph.
        tokens = list(stream.tokens)
        if tokens:
            last = tokens[-1]
            if not last.pause_explicit and last.pause_category == 5:
                tokens[-1] = replace(last, pause_category=1)
        hints = slice_hints(ayah.hints, start, end)
        words = tuple(stream.word_objects())
        text = " ".join(w.text for w in words)
        eff = EffectiveAyah(
            sura=ayah.sura,
            ayah=ayah.ayah,
            riwayah=ayah.riwayah,
            text=text,
            tokens=tuple(tokens),
            words=words,
            hints=hints,
            pause_categories=tuple(t.pause_category for t in tokens),
            source=ayah.source,
            hafs_ayahs=ayah.hafs_ayahs,
            normalization_version=ayah.normalization_version,
            rule_ops=(),
            optional_faces_ops=(),
            overlay_id=ayah.overlay_id,
        )
        errors = validate_hints(hints, n_letters=len(eff.tokens), layout=LAYOUT_V3)
        if errors:
            raise ValueError(f"invalid hints after slice: {'; '.join(errors)}")
        return eff


def _apply_carry_to_hints(hints: HintsDoc, context: AyahContext) -> HintsDoc:
    """Carry cross-ayah start-clearing hints into the next ayah (if any).

    ``CrossAyahCarry.next_haraka_overrides`` is consumed by the evaluator; the
    hints document itself is not mutated here.
    """
    return hints


__all__ = ["EffectiveAyahBuilder", "NORMALIZATION_VERSION"]
