"""Tajweed embeddings package."""
from .embedder import TajweedEmbedder, TajweedEmbedding
from .riwayat import (
    SUPPORTED_RIWAYAT,
    QIRAAT_REGISTRY,
    RIWAYAT_REGISTRY,
    available_riwayat,
    get_riwayah_info,
    resolve_riwayah,
    UnknownRiwayahError,
    AmbiguousRiwayahError,
    LAYOUT_VERSION_LEGACY,
    LAYOUT_VERSION_EXTENDED,
    LAYOUT_LEGACY,
    LAYOUT_EXTENDED,
    LayoutSpec,
    layout_for,
    legacy_layout,
    extended_layout,
)

__version__ = "2.3.0"

__all__ = [
    "TajweedEmbedder",
    "TajweedEmbedding",
    "SUPPORTED_RIWAYAT",
    "QIRAAT_REGISTRY",
    "RIWAYAT_REGISTRY",
    "available_riwayat",
    "get_riwayah_info",
    "resolve_riwayah",
    "UnknownRiwayahError",
    "AmbiguousRiwayahError",
    "LAYOUT_VERSION_LEGACY",
    "LAYOUT_VERSION_EXTENDED",
    "LAYOUT_LEGACY",
    "LAYOUT_EXTENDED",
    "LayoutSpec",
    "layout_for",
    "legacy_layout",
    "extended_layout",
    "__version__",
]
