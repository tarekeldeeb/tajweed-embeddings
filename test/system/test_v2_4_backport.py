"""v2.4 Hafs backport golden diff / allowlist test skeleton.

Contract: docs/architecture.md §7, §8.2 (v2 backport golden), §8.3 AC-4.
The ``hafs-only`` branch, ``v2.2.1-frozen`` tag, ``test/golden/v2_2_1/``
copy and ``docs/v2_4_backport_manifest.json`` are Dev B / repo-owner
deliverables. Every test here skips cleanly when those artifacts are absent.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import _helpers as H

V24_ROOT = H.v24_root()
MANIFEST = V24_ROOT / "docs" / "v2_4_backport_manifest.json"
V2_2_1_COPY = V24_ROOT / "test" / "golden" / "v2_2_1"
CURRENT_GOLDEN_JSON = V24_ROOT / "test" / "golden" / "hafs_golden.json"
CURRENT_GOLDEN_NPZ = V24_ROOT / "test" / "golden" / "hafs_golden.npz"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(V24_ROOT), *args],
        capture_output=True, text=True, check=False, timeout=30,
    )


def _artifacts_present() -> bool:
    # The v2.2.1-frozen tag / hafs-only branch / golden copy can land
    # incrementally; the machine-readable manifest is the gate for the
    # golden diff/allowlist tests.
    return MANIFEST.exists()


needs_backport_artifacts = pytest.mark.skipif(
    not _artifacts_present(),
    reason=(
        "v2.4 backport artifacts absent (docs/v2_4_backport_manifest.json and "
        "test/golden/v2_2_1/ copy not landed in this worktree yet)"
    ),
)


def _manifest():
    assert MANIFEST.exists(), f"backport manifest missing: {MANIFEST}"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@needs_backport_artifacts
def test_v2_4_manifest_schema_and_items():
    man = _manifest()
    assert man.get("schema") == "tajweed-v2-backport-manifest/1"
    assert man.get("base_tag") == "v2.2.1"
    assert man.get("target_tag") == "v2.4.0"
    items = man.get("items")
    assert isinstance(items, list) and items
    for item in items:
        assert item.get("item"), item
        assert item.get("status") in ("done", "pending", "deferred", "partial", "v3_only"), item
        assert "vector_fields" in item or item.get("status") != "done"
        assert "tests" in item or item.get("status") != "done"
    golden = man.get("golden") or {}
    assert golden.get("path") == "test/golden/hafs_golden.json"
    assert golden.get("version") == "2.4.0"
    assert golden.get("old_copy") == "test/golden/v2_2_1/"


@needs_backport_artifacts
def test_v2_2_1_frozen_tag_and_golden_copy():
    # AC-4: v2.2.1-frozen tag resolves to 60e5f10 and golden copy is byte-identical.
    r = _git("rev-parse", "-q", "--verify", "v2.2.1-frozen^{commit}")
    assert r.returncode == 0, "annotated v2.2.1-frozen tag missing"
    assert r.stdout.strip().startswith("60e5f10"), r.stdout.strip()
    for name in ("hafs_golden.json", "hafs_golden.npz"):
        copy = V2_2_1_COPY / name
        assert copy.exists(), f"missing immutable copy {copy}"
        # The v2.2.1 tag predates the golden file's addition; the frozen
        # v2.2.1 golden bytes are carried by the v2.3.1 base tag (§1.4/§7.3).
        raw = subprocess.run(
            ["git", "-C", str(V24_ROOT), "show", f"v2.3.1:test/golden/{name}"],
            capture_output=True, check=False, timeout=30,
        ).stdout
        assert raw, f"cannot read {name} from tag v2.3.1"
        assert hashlib.sha256(raw).hexdigest() == _sha(copy), f"{name} copy differs from v2.3.1 frozen golden"


@needs_backport_artifacts
def test_v2_4_refreshed_golden_layout_and_manifest_link():
    man = _manifest()
    golden = json.loads(CURRENT_GOLDEN_JSON.read_text(encoding="utf-8"))
    assert golden.get("version") == "2.4.0"
    assert golden.get("embedding_dim") == 86
    assert golden.get("n_rules") == 23
    assert golden.get("layout_version") == "hafs-legacy-1"
    assert golden.get("base_reference") == "v2.2.1"
    assert golden.get("change_manifest_sha256") == _sha(MANIFEST)
    assert golden.get("sura_primary_sha256"), "per-sura hashes must be refreshed"
    assert (V2_2_1_COPY / "hafs_golden.json").exists()


@needs_backport_artifacts
def test_v2_4_diff_golden_allowlist_script():
    script = V24_ROOT / "scripts" / "diff_hafs_golden.py"
    if not script.exists():
        script = H.SCRIPTS / "diff_hafs_golden.py"
    if not script.exists():
        pytest.skip("scripts/diff_hafs_golden.py not present yet (Dev B backport tooling)")
    base = V2_2_1_COPY if (V2_2_1_COPY / "hafs_golden.json").exists() else (H.GOLDEN_DIR / "v2_2_1")
    p = subprocess.run(
        [
            sys.executable, str(script),
            "--base", str(base),
            "--current", str(V24_ROOT / "test" / "golden" / "hafs_golden"),
            "--allowlist", str(MANIFEST),
        ],
        cwd=str(H.ROOT), capture_output=True, text=True, timeout=300,
        env={**os.environ, "PYTHONPATH": str(H.ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")},
    )
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


def test_v2_4_branch_layout_and_no_v3_leak():
    worktree = str(V24_ROOT)
    if not (V24_ROOT / "src" / "tajweed_embeddings").exists():
        pytest.skip("hafs-only worktree not found (set TAJWEED_V24_WORKTREE)")
    code = (
        "import importlib.util; "
        "from tajweed_embeddings import TajweedEmbedder; "
        "e = TajweedEmbedder(); "
        "assert e.embedding_dim == 86 and e.n_rules == 23; "
        "assert importlib.util.find_spec('tajweed_embeddings.dsl') is None; "
        "print('OK')"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        cwd=worktree, capture_output=True, text=True, timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(worktree) / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-1000:]
