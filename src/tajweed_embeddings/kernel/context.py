"""Ayah context and cross-ayah carry helpers (architecture §4.3)."""
from __future__ import annotations

from typing import Optional

from .types import AyahContext, CrossAyahCarry


def context_for(store, riwayah: str, sura: int, ayah: int, carry: Optional[CrossAyahCarry] = None) -> AyahContext:
    """Build AyahContext from the same profile's effective text within a sura.

    At sura edges ``has_prev``/``has_next`` are False.  Cross-ayah context is
    never fabricated from other suras or missing packs.
    """
    prev_text: Optional[str] = None
    next_text: Optional[str] = None
    has_prev = False
    has_next = False
    try:
        prev_text = store.effective_text(riwayah, sura, int(ayah) - 1)
        has_prev = True
    except Exception:
        has_prev = False
    try:
        next_text = store.effective_text(riwayah, sura, int(ayah) + 1)
        has_next = True
    except Exception:
        has_next = False
    return AyahContext(
        sura=int(sura),
        ayah=int(ayah),
        prev_text=prev_text if has_prev else None,
        next_text=next_text if has_next else None,
        has_prev=has_prev,
        has_next=has_next,
        carry=carry,
    )


__all__ = ["AyahContext", "CrossAyahCarry", "context_for"]
