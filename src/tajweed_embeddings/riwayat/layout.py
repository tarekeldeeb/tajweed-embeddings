"""Immutable embedding layouts for Hafs legacy and extended riwayat."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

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

# Public aliases required by the contract.
LAYOUT_LEGACY = LEGACY_LAYOUT
LAYOUT_EXTENDED = EXTENDED_LAYOUT


def legacy_layout() -> LayoutSpec:
    """Return the frozen legacy Hafs layout."""
    return LEGACY_LAYOUT


def extended_layout() -> LayoutSpec:
    """Return the extended 20-riwayah layout."""
    return EXTENDED_LAYOUT


def layout_for(riwayah: str) -> LayoutSpec:
    """Return the layout for a canonical riwayah id."""
    return LEGACY_LAYOUT if riwayah == "hafs" else EXTENDED_LAYOUT


__all__ = [
    "LAYOUT_VERSION_LEGACY",
    "LAYOUT_VERSION_EXTENDED",
    "LEGACY_RULE_NAMES",
    "NEW_RULE_NAMES",
    "EXTENDED_RULE_NAMES",
    "LayoutSpec",
    "LEGACY_LAYOUT",
    "EXTENDED_LAYOUT",
    "LAYOUT_LEGACY",
    "LAYOUT_EXTENDED",
    "legacy_layout",
    "extended_layout",
    "layout_for",
]
