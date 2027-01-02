"""Riwayat support: registry, layouts, offline data loading and v3 store API."""
from __future__ import annotations

from typing import Optional

from .registry import (
    CANONICAL_ORDER,
    SUPPORTED_RIWAYAT,
    QIRAAT_REGISTRY,
    RIWAYAT_REGISTRY,
    available_riwayat,
    get_base_info,
    resolve_riwayah,
    UnknownRiwayahError,
    AmbiguousRiwayahError,
)
from .layout import (
    LAYOUT_VERSION_V3,
    LAYOUT_VERSION_LEGACY,
    LAYOUT_VERSION_EXTENDED,
    LAYOUT_V3,
    LAYOUT_LEGACY,
    LAYOUT_EXTENDED,
    LayoutSpec,
    get_layout,
    layout_for,
    layout_for_v2,
    legacy_layout,
    extended_layout,
)
from .data import (
    PackStore,
    OverlayStore,
    load_profile,
    load_profiles,
    load_manifest,
    load_sources,
    get_riwayah_info as _base_get_riwayah_info,
    madd_policy_for,
    hafs_ayahs_for,
    riwayah_ayahs_for_hafs,
    resolve_data_dir,
)


def get_riwayah_info(riwayah: str, data_dir=None) -> dict:
    """Riwayah metadata with v3 engine/layout metadata added (§1.3)."""
    from ..dsl.schema import ENGINE_VERSION, RULE_SET_VERSION
    from ..kernel.store import V3Store

    info = dict(_base_get_riwayah_info(riwayah, data_dir))
    info["rule_set_version"] = RULE_SET_VERSION
    info["engine_version"] = ENGINE_VERSION
    try:
        store = V3Store(data_dir)
        if store.v3_available() and store.has_profile(info.get("id", riwayah)):
            info["layout_version"] = LAYOUT_VERSION_V3
            try:
                profile = store.profile(info.get("id", riwayah))
                if profile.supported_rules:
                    info["supported_rules"] = list(profile.supported_rules)
                if profile.rule_confidence:
                    info["rule_confidence"] = dict(profile.rule_confidence)
                if profile.rule_citations:
                    info["rule_citations"] = dict(profile.rule_citations)
                if profile.optional_faces:
                    info["optional_faces"] = list(profile.optional_faces)
            except Exception:
                pass
    except Exception:
        pass
    return info


__all__ = [
    "CANONICAL_ORDER",
    "SUPPORTED_RIWAYAT",
    "QIRAAT_REGISTRY",
    "RIWAYAT_REGISTRY",
    "available_riwayat",
    "get_base_info",
    "resolve_riwayah",
    "UnknownRiwayahError",
    "AmbiguousRiwayahError",
    "LAYOUT_VERSION_V3",
    "LAYOUT_VERSION_LEGACY",
    "LAYOUT_VERSION_EXTENDED",
    "LAYOUT_V3",
    "LAYOUT_LEGACY",
    "LAYOUT_EXTENDED",
    "LayoutSpec",
    "get_layout",
    "layout_for",
    "layout_for_v2",
    "legacy_layout",
    "extended_layout",
    "PackStore",
    "OverlayStore",
    "load_profile",
    "load_profiles",
    "load_manifest",
    "load_sources",
    "get_riwayah_info",
    "madd_policy_for",
    "hafs_ayahs_for",
    "riwayah_ayahs_for_hafs",
    "resolve_data_dir",
]
