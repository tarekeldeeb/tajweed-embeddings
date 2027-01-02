"""v3-vs-v2 golden diff + allowlist acceptance tests.

Contract: docs/architecture.md §6.5, §8.2 (Golden obligations), §8.3 AC-5.
Bounded canary diff runs by default; the full-corpus diff + stale-entry check
is opt-in via ``TAJWEED_V3_FULL_DIFF=1`` (or run ``scripts/diff_v2_v3.py``).
"""
from __future__ import annotations

import json
import os

import pytest

import _helpers as H


pytestmark = [
    H.needs_v3,
    pytest.mark.skipif(
        not H.SNAPSHOT_DIR.exists(),
        reason="v2.3.1 extended snapshot missing",
    ),
]


def _allowlist_paths():
    if not H.ALLOWLIST_DIR.exists():
        return []
    return sorted(H.ALLOWLIST_DIR.glob("allowlist_*.json"))


def _require_allowlists():
    paths = _allowlist_paths()
    if not paths:
        pytest.skip(
            "allowlists not authored yet (docs/allowlist_*.json absent; "
            "expected allowlist_hafs_v3_vs_v2.json + allowlist_v3_vs_v2_3.json)"
        )
    return paths


def test_hafs_golden_reference_resolution():
    j, n, desc = H.dv.find_hafs_golden(None)
    assert j.exists() and n.exists(), (j, n)
    assert "v2.2.1" in desc
    # The v2.3.1 Hafs auxiliary must agree with the immutable golden.
    man = json.loads((H.SNAPSHOT_DIR / "manifest.json").read_text(encoding="utf-8"))
    chk = man["hafs_golden_check"]
    assert chk["checked"] is True
    assert chk["fixtures_match"] is True
    assert chk["sura_hashes_match"] is True


def test_v2_v3_diff_bounded_allowlist():
    paths = _require_allowlists()
    rc, report = H.dv.run_diff(
        "all",
        canaries_only=True,
        snapshot_dir=H.SNAPSHOT_DIR,
        allowlist_paths=paths,
        allow_unavailable=False,
    )
    assert report["status"] == "PASS", (
        f"bounded v3-vs-v2 diff failed: unlisted={report.get('summary', {}).get('unlisted')} "
        f"failed_profiles={report.get('summary', {}).get('profiles_failed')}"
    )
    assert rc == 0
    summary = report["summary"]
    assert summary["unlisted"] == 0
    assert summary["stale_checked"] is False
    # Hafs reference used the immutable v2.2.1 golden (with rich aux if present).
    hafs = report["profiles"].get("hafs", {})
    assert hafs.get("status") == "PASS"
    assert "v2.2.1" in str(hafs.get("reference", ""))
    assert hafs.get("golden_consistency", {}).get("checked") in (True, False)


@pytest.mark.skipif(
    os.environ.get("TAJWEED_V3_FULL_DIFF") != "1",
    reason="full-corpus diff is opt-in: set TAJWEED_V3_FULL_DIFF=1",
)
def test_v2_v3_full_corpus_allowlist_zero_unlisted_zero_stale(tmp_path):
    paths = _require_allowlists()
    out = tmp_path / "v3_diff.json"
    p = H.run_script(
        "diff_v2_v3.py", "--profile", "all", "--out", str(out), timeout=1800
    )
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert report["summary"]["unlisted"] == 0
    assert report["summary"]["stale_entries"] == 0
    assert report["summary"]["stale_checked"] is True
    assert report["snapshot_integrity"]["ok"] is True


def test_diff_report_contains_deterministic_schema():
    paths = _require_allowlists()
    rc, report = H.dv.run_diff(
        "warsh,hafs",
        canaries_only=True,
        snapshot_dir=H.SNAPSHOT_DIR,
        allowlist_paths=paths,
    )
    assert report["schema"] == "tajweed-v2-v3-diff/1"
    assert set(report["profiles"]) == {"warsh", "hafs"}
    for rid, prof in report["profiles"].items():
        if prof.get("status") == "UNAVAILABLE":
            continue
        for key in ("profile", "kind", "events_total", "matched", "unlisted",
                    "unlisted_groups", "stale_entries", "entries_evaluated"):
            assert key in prof, (rid, key)
