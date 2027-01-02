"""Tajweed embeddings package (v3 unified engine for all 20 riwayat)."""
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

__version__ = "3.0.0"


def engine_info(riwayah: str = "hafs", data_dir=None) -> dict:
    """Return the v3 engine metadata dict (``tajweed-engine-info/1``)."""
    from .dsl.schema import (
        ENGINE_VERSION,
        HINTS_VERSION,
        NORMALIZATION_VERSION,
        RULE_SET_VERSION,
        SCHEMA_VERSION,
    )
    from .kernel.layout import LAYOUT_V3
    from .kernel.store import V3Store

    store = V3Store(data_dir)
    manifest = store.manifest_or_empty()
    profile = None
    try:
        profile = store.profile(riwayah)
    except Exception:
        profile = None
    rp_sha = str(manifest.get("rulepack_sha256", ""))
    try:
        rp = store.rulepack()
        rp_sha = rp_sha or str(rp.sha256 or "")
    except Exception:
        pass
    return {
        "engine_version": ENGINE_VERSION,
        "rule_set_version": RULE_SET_VERSION,
        "schema_version": SCHEMA_VERSION,
        "profile_version": int(profile.profile_version) if profile is not None else 2,
        "layout_version": LAYOUT_V3.version,
        "profile_id": profile.id if profile is not None else riwayah,
        "hints_version": HINTS_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "rulepack_sha256": rp_sha,
        "data_sha256": str(manifest.get("data_sha256", "")),
    }


def rule_catalog(data_dir=None):
    """Return the list of :class:`RuleCatalogEntry` for the 34 vector rules."""
    from .kernel.catalog import rule_catalog as _rule_catalog
    from .kernel.store import V3Store

    rp = None
    try:
        rp = V3Store(data_dir).rulepack()
    except Exception:
        rp = None
    return _rule_catalog(rulepack=rp)


def rulepack_sha256(data_dir=None) -> str:
    """Return the sha256 of the compiled v3 rulepack (stored or recomputed)."""
    try:
        from .dsl.compiler import rulepack_sha256 as _rp_sha
        from .kernel.store import V3Store

        store = V3Store(data_dir)
        rp = store.rulepack()
        return str(rp.sha256 or _rp_sha(rp))
    except Exception:
        try:
            from .kernel.store import V3Store

            return str(V3Store(data_dir).manifest_or_empty().get("rulepack_sha256", ""))
        except Exception:
            return ""


def validate_rulepack(data_dir=None):
    """Validate the packaged compiled rulepack; return a list of Issues."""
    from .dsl.validator import Issue, lint_rulepack
    from .kernel.store import V3Store

    try:
        store = V3Store(data_dir)
        pack = store.rulepack()
        profiles = {}
        for pid in store.profile_ids():
            try:
                profiles[pid] = store.profile(pid)
            except Exception:
                pass
        tables = store.global_tables()
        return lint_rulepack(
            pack,
            profiles,
            tables,
            catalog=pack.catalog,
            require_fixtures=False,
        )
    except Exception as exc:
        return [Issue("error", "L-16", f"validate_rulepack failed: {exc}", "data/engine")]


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
    "engine_info",
    "rule_catalog",
    "rulepack_sha256",
    "validate_rulepack",
    "__version__",
]
