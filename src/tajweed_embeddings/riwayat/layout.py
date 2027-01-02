"""Compatibility re-export of the kernel layouts (architecture §2.4).

The authoritative layout specs live in :mod:`tajweed_embeddings.kernel.layout`.
"""
from __future__ import annotations

from ..kernel.layout import (
    EXTENDED_LAYOUT,
    EXTENDED_RULE_NAMES,
    LAYOUT_EXTENDED,
    LAYOUT_LEGACY,
    LAYOUT_SPECS,
    LAYOUT_V3,
    LAYOUT_VERSION_EXTENDED,
    LAYOUT_VERSION_LEGACY,
    LAYOUT_VERSION_V3,
    LEGACY_LAYOUT,
    LEGACY_RULE_NAMES,
    NEW_RULE_NAMES,
    LayoutSpec,
    extended_layout,
    get_layout,
    layout_for,
    layout_for_v2,
    legacy_layout,
)

__all__ = [
    "LAYOUT_VERSION_V3",
    "LAYOUT_VERSION_LEGACY",
    "LAYOUT_VERSION_EXTENDED",
    "LEGACY_RULE_NAMES",
    "NEW_RULE_NAMES",
    "EXTENDED_RULE_NAMES",
    "LayoutSpec",
    "LEGACY_LAYOUT",
    "EXTENDED_LAYOUT",
    "LAYOUT_V3",
    "LAYOUT_LEGACY",
    "LAYOUT_EXTENDED",
    "LAYOUT_SPECS",
    "legacy_layout",
    "extended_layout",
    "get_layout",
    "layout_for",
    "layout_for_v2",
]
