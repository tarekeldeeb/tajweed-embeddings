# v3 port of legacy `test/test_riwayat_registry.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""A-series registry / metadata / export tests for the 20 riwayat."""
import pytest

import helpers as H

from tajweed_embeddings import (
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
    layout_for,
)
from tajweed_embeddings.riwayat.registry import CANONICAL_ORDER

EXPECTED_ORDER = [
    "qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi",
    "hisham", "ibn_dhakwan", "shubah", "hafs", "khalaf_an_hamza",
    "khallad", "abu_al_harith", "duri_kisai", "ibn_wardan",
    "ibn_jammaz", "ruways", "rawh", "ishaq", "idris",
]


def test_available_order_and_registries():
    assert available_riwayat() == EXPECTED_ORDER
    assert list(CANONICAL_ORDER) == EXPECTED_ORDER
    assert list(SUPPORTED_RIWAYAT) == EXPECTED_ORDER
    assert len(RIWAYAT_REGISTRY) == 20
    assert len(QIRAAT_REGISTRY) == 10
    full = [r for r in EXPECTED_ORDER if RIWAYAT_REGISTRY[r]["support_level"] == "full"]
    overlay = [r for r in EXPECTED_ORDER if RIWAYAT_REGISTRY[r]["support_level"] == "overlay"]
    assert len(full) == 8 and len(overlay) == 12


def test_registry_fields_and_support_counts():
    for rid, reg in RIWAYAT_REGISTRY.items():
        for key in (
            "id", "qiraah", "rawi", "display_name", "arabic", "aliases",
            "support_level", "ayah_count", "classical_ayah_count",
            "ayah_count_conflicts", "numbering_school", "ayah_numbering",
            "tariq", "limitations", "conflicts",
        ):
            assert key in reg, (rid, key)
        assert reg["support_level"] in ("full", "overlay")
        assert reg["ayah_numbering"] in ("riwayah", "hafs")
        if reg["support_level"] == "overlay":
            assert reg["ayah_numbering"] == "hafs"
            assert reg["ayah_count"] == 6236
            assert reg["limitations"]
        else:
            assert reg["ayah_numbering"] == ("hafs" if rid == "hafs" else "riwayah")
    assert RIWAYAT_REGISTRY["warsh"]["ayah_count"] == 6214
    assert RIWAYAT_REGISTRY["bazzi"]["ayah_count"] == 6220
    assert RIWAYAT_REGISTRY["duri_abu_amr"]["ayah_count"] == 6218
    assert RIWAYAT_REGISTRY["susi"]["ayah_count"] == 6218


def test_resolve_aliases_and_errors():
    assert resolve_riwayah("hafs") == "hafs"
    assert resolve_riwayah("Warsh") == "warsh"
    assert resolve_riwayah("ورش") == "warsh"
    assert resolve_riwayah("duri") == "duri_abu_amr"
    assert resolve_riwayah("duri_kisai") == "duri_kisai"
    assert resolve_riwayah("khalaf_an_hamza") == "khalaf_an_hamza"
    with pytest.raises(AmbiguousRiwayahError) as ei:
        resolve_riwayah("khalaf")
    msg = str(ei.value)
    assert "khalaf_an_hamza" in msg and "ishaq" in msg and "idris" in msg
    with pytest.raises(AmbiguousRiwayahError):
        resolve_riwayah("nafi")
    with pytest.raises(AmbiguousRiwayahError):
        resolve_riwayah("kisai")
    with pytest.raises(UnknownRiwayahError) as ue:
        resolve_riwayah("nope")
    assert isinstance(ue.value, ValueError)
    for rid in EXPECTED_ORDER:
        assert rid in str(ue.value)


def test_get_riwayah_info_all_20():
    H.require_full_compiled_data()
    for rid in EXPECTED_ORDER:
        info = get_riwayah_info(rid)
        assert info["id"] == rid
        assert info["support_level"] == RIWAYAT_REGISTRY[rid]["support_level"]
        # v3 unified layout metadata (architecture §1.2/§1.3)
        assert info["layout_version"] == "riwayat-v3-97"
        assert info["rule_set_version"] == "3.0.0"
        assert info["engine_version"] == "3.0.0"
        assert info["madd_policy"]
        assert info["supported_rules"]
        assert info["rule_confidence"]
        assert info["citations"]
        assert info["optional_faces"] is not None
        assert info["profile_version"] == "riwayat-profile-1"
        assert info["text_sha256"] or info.get("pack_sha256") or info.get("overlay_sha256")
        if info["support_level"] == "overlay":
            assert info["ayah_numbering"] == "hafs"
            assert info["limitations"]
            assert info["deferred_rules"]
            assert info["farsh_overlay_coverage"] is not None


def test_public_exports_consistency():
    import tajweed_embeddings as te
    for name in te.__all__:
        assert hasattr(te, name)
    assert LAYOUT_LEGACY.version == LAYOUT_VERSION_LEGACY
    assert LAYOUT_EXTENDED.version == LAYOUT_VERSION_EXTENDED
    # v3: layout_for returns the unified riwayat-v3-97 layout for all 20
    from tajweed_embeddings import LAYOUT_V3, layout_for_v2
    assert layout_for("hafs") is LAYOUT_V3
    assert layout_for_v2("hafs") is LAYOUT_LEGACY
    for rid in EXPECTED_ORDER:
        assert layout_for(rid) is LAYOUT_V3
        if rid != "hafs":
            assert layout_for_v2(rid) is LAYOUT_EXTENDED
