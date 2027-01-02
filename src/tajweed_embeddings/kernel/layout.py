"""Immutable embedding layouts: v3 unified layout + frozen v2 decode layouts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

LAYOUT_VERSION_V3 = "riwayat-v3-97"
LAYOUT_VERSION_LEGACY = "hafs-legacy-1"
LAYOUT_VERSION_EXTENDED = "riwayat-extended-20"

LEGACY_RULE_NAMES: Tuple[str, ...] = (
    "ghunnah",
    "ghunnah_tafkheem",
    "hamzat_wasl",
    "idghaam_ghunnah",
    "idghaam_mutajanisayn",
    "idghaam_mutaqaribayn",
    "idghaam_no_ghunnah",
    "idghaam_shafawi",
    "ikhfa",
    "ikhfa_shafawi",
    "imala",
    "iqlab",
    "ishmam",
    "lam_shamsiyyah",
    "madd_2",
    "madd_246",
    "madd_6",
    "madd_munfasil",
    "madd_muttasil",
    "optional_seen",
    "qalqalah",
    "silent",
    "tas_heel",
)

NEW_RULE_NAMES: Tuple[str, ...] = (
    "madd_badal",
    "silat_mim_jam",
    "naql",
    "hamza_ibdal",
    "idghaam_kabeer",
    "taqlil",
    "lam_taghliz",
    "sakt",
    "ha_kinaya_sukun",
    "idkhal",
)

EXTENDED_RULE_NAMES: Tuple[str, ...] = (
    LEGACY_RULE_NAMES + NEW_RULE_NAMES + ("ha_kinaya_damma",)
)


@dataclass(frozen=True)
class LayoutSpec:
    """Frozen description of a per-vector embedding layout."""

    version: str
    rule_names: Tuple[str, ...]
    n_rules: int
    embedding_dim: int
    n_letters: int = 41
    n_harakat: int = 13
    n_pause: int = 3
    n_sifat: int = 6
    idx_haraka_start: int = 41
    idx_pause_start: int = 54
    idx_sifat_start: int = 57
    idx_rule_start: int = 63

    @property
    def idx_haraka_end(self) -> int:
        return self.idx_haraka_start + self.n_harakat

    @property
    def idx_pause_end(self) -> int:
        return self.idx_pause_start + self.n_pause

    @property
    def idx_sifat_end(self) -> int:
        return self.idx_sifat_start + self.n_sifat

    @property
    def rule_to_index(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(self.rule_names)}


LEGACY_LAYOUT = LayoutSpec(
    version=LAYOUT_VERSION_LEGACY,
    rule_names=LEGACY_RULE_NAMES,
    n_rules=len(LEGACY_RULE_NAMES),
    embedding_dim=41 + 13 + 3 + 6 + len(LEGACY_RULE_NAMES),
)

EXTENDED_LAYOUT = LayoutSpec(
    version=LAYOUT_VERSION_EXTENDED,
    rule_names=EXTENDED_RULE_NAMES,
    n_rules=len(EXTENDED_RULE_NAMES),
    embedding_dim=41 + 13 + 3 + 6 + len(EXTENDED_RULE_NAMES),
)

LAYOUT_V3 = LayoutSpec(
    version=LAYOUT_VERSION_V3,
    rule_names=EXTENDED_RULE_NAMES,
    n_rules=len(EXTENDED_RULE_NAMES),
    embedding_dim=41 + 13 + 3 + 6 + len(EXTENDED_RULE_NAMES),
)

# Deprecated aliases of the frozen v2 specs (decode-only in v3).
LAYOUT_LEGACY = LEGACY_LAYOUT
LAYOUT_EXTENDED = EXTENDED_LAYOUT

LAYOUT_SPECS: Dict[str, LayoutSpec] = {
    LAYOUT_VERSION_V3: LAYOUT_V3,
    LAYOUT_VERSION_LEGACY: LEGACY_LAYOUT,
    LAYOUT_VERSION_EXTENDED: EXTENDED_LAYOUT,
}


def legacy_layout() -> LayoutSpec:
    """Return the frozen legacy Hafs layout (v2 decode only)."""
    return LEGACY_LAYOUT


def extended_layout() -> LayoutSpec:
    """Return the frozen 20-riwayah extended layout (v2 decode only)."""
    return EXTENDED_LAYOUT


def get_layout(version: str) -> LayoutSpec:
    """Return the layout spec with the given immutable version id."""
    try:
        return LAYOUT_SPECS[version]
    except KeyError as exc:
        raise KeyError(f"unknown layout version {version!r}") from exc


def layout_for(riwayah: str) -> LayoutSpec:
    """Return the v3 layout (identical for all 20 riwayat)."""
    return LAYOUT_V3


def layout_for_v2(riwayah: str) -> LayoutSpec:
    """Return the frozen v2 layout for decoding legacy vectors."""
    return LEGACY_LAYOUT if riwayah == "hafs" else EXTENDED_LAYOUT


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
