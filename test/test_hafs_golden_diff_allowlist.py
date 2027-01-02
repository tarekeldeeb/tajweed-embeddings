"""v2.4 Hafs golden refresh diff-allowlist tests (architecture §7.3)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "test" / "golden"
BASE_DIR = GOLDEN_DIR / "v2_2_1"
CURRENT_PREFIX = GOLDEN_DIR / "hafs_golden"
MANIFEST_PATH = ROOT / "docs" / "v3" / "v2_4_backport_manifest.json"

V2_2_1_JSON_SHA256 = "05155ff484babb046756d1fd550c0929b0c16c05cd1fa65aa2e914e6ffd2bf06"
V2_2_1_NPZ_SHA256 = "67f4bdf82cc1f597c64716d535b53e2030264bae7a4315dec27e29095dfa4c2a"


def _load_diff_module():
    path = ROOT / "scripts" / "diff_hafs_golden.py"
    spec = importlib.util.spec_from_file_location("diff_hafs_golden", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v2_2_1_golden_reference_immutable_copy():
    assert _sha256(BASE_DIR / "hafs_golden.json") == V2_2_1_JSON_SHA256
    assert _sha256(BASE_DIR / "hafs_golden.npz") == V2_2_1_NPZ_SHA256
    meta = json.loads((BASE_DIR / "hafs_golden.json").read_text(encoding="utf-8"))
    assert meta["version"] == "2.2.1"
    assert meta["embedding_dim"] == 86 and meta["n_rules"] == 23


def test_current_golden_is_2_4_0_and_bound_to_manifest():
    meta = json.loads((CURRENT_PREFIX.with_suffix(".json")).read_text(encoding="utf-8"))
    assert meta["version"] == "2.4.0"
    assert meta["base_reference"] == "v2.2.1"
    assert meta["embedding_dim"] == 86 and meta["n_rules"] == 23
    assert meta["npz_sha256"] == _sha256(CURRENT_PREFIX.with_suffix(".npz"))
    assert meta["change_manifest_sha256"] == _sha256(MANIFEST_PATH)


def test_golden_diff_allowlist_zero_unexplained_and_zero_stale():
    mod = _load_diff_module()
    report = mod.diff_goldens(BASE_DIR, CURRENT_PREFIX)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    al = mod.check_allowlist(report, manifest)
    assert report["changed_fixtures"], "golden refresh should change fixtures"
    assert report["changed_suras"], "golden refresh should change surah hashes"
    assert al["ok"], al
    assert al["unexplained_fixtures"] == {}
    assert al["unexplained_suras"] == []
    assert al["stale_items"] == []


def test_allowlist_detects_unexplained_and_stale(tmp_path):
    mod = _load_diff_module()
    report = mod.diff_goldens(BASE_DIR, CURRENT_PREFIX)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Removing the H-03 item makes āyah-initial hamzat_wasl changes unexplained.
    trimmed = {
        **manifest,
        "items": [it for it in manifest["items"] if it.get("item") != "H-03"],
    }
    al = mod.check_allowlist(report, trimmed)
    assert not al["ok"]
    assert al["unexplained_suras"] or al["unexplained_fixtures"]
    # Adding a fake done item with a never-changed fixture is stale.
    fake = {
        "item": "H-XX",
        "status": "done",
        "vector_fields": ["rules"],
        "fixtures": ["1_4"],
        "suras": [],
    }
    manifest2 = {"items": manifest["items"] + [fake]}
    al2 = mod.check_allowlist(report, manifest2)
    assert not al2["ok"]
    assert any(x["item"] == "H-XX" for x in al2["stale_items"])


def test_manifest_structure_and_h_item_coverage():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema"] == "tajweed-v2-backport-manifest/1"
    assert manifest["base_tag"] == "v2.2.1"
    assert manifest["target_tag"] == "v2.4.0"
    assert manifest["golden"]["old_copy"] == "test/golden/v2_2_1/"
    items = {it["item"]: it for it in manifest["items"]}
    assert set(items) == {f"H-{i:02d}" for i in range(1, 17)}
    backported = ["H-01", "H-02", "H-03", "H-04", "H-05", "H-06", "H-09",
                  "H-10", "H-12", "H-13", "H-14", "H-16"]
    for hid in backported:
        it = items[hid]
        assert it["status"] == "done", hid
        assert it.get("commit") or it.get("followup_commit"), hid
        assert it.get("tests"), hid
    for hid in ("H-07", "H-08", "H-11", "H-15"):
        assert items[hid]["status"] == "v3_only", hid
    # Every backported item's named regression test exists and is defined.
    src = (ROOT / "test" / "test_hafs_backport_fixes.py").read_text(encoding="utf-8")
    for hid in backported:
        for test_ref in items[hid]["tests"]:
            fn = test_ref.split("::")[-1]
            assert f"def {fn}(" in src, (hid, fn)
