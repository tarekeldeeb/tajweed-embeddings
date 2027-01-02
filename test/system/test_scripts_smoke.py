"""Smoke tests for the system-test scripts themselves."""
from __future__ import annotations

import json

import pytest

import _helpers as H


@pytest.mark.parametrize(
    "script",
    ["sweep_v3.py", "verify_v3.py", "diff_v2_v3.py", "capture_v23_snapshot.py"],
)
def test_script_help(script):
    p = H.run_script(script, "--help")
    assert p.returncode == 0, p.stderr
    assert "usage:" in p.stdout.lower()


@H.needs_v3
def test_sweep_cli_bounded_all_profiles(tmp_path):
    out = tmp_path / "sweep.json"
    p = H.run_script(
        "sweep_v3.py", "--profiles", "all", "--surahs", "1", "--json", str(out),
        timeout=180,
    )
    assert p.returncode in (0, 1), p.stderr
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == "tajweed-v3-sweep-report/1"
    assert rep["status"] in ("PASS", "FAIL")
    assert rep["totals"]["profiles"] == 20
    assert rep["totals"]["ayahs"] == 140
    for name in ("zero_errors", "layout", "ayah_counts", "face_audit",
                 "realize_spot_checks", "budgets"):
        assert rep["checks"][name] is True, (name, rep["checks"])
    assert rep["full_scope"] is False
    assert rep["exit_code"] == p.returncode


@H.needs_v3
def test_diff_cli_bounded_smoke(tmp_path):
    if not H.SNAPSHOT_DIR.exists():
        pytest.skip("v2.3.1 snapshot missing")
    out = tmp_path / "diff.json"
    p = H.run_script(
        "diff_v2_v3.py", "--profile", "hafs", "--canaries-only",
        "--allow-unavailable", "--out", str(out), timeout=180,
    )
    assert p.returncode in (0, 1), p.stderr
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == "tajweed-v2-v3-diff/1"
    assert rep["status"] in ("PASS", "FAIL")
    assert "hafs" in rep["profiles"]
    prof = rep["profiles"]["hafs"]
    assert prof["kind"] == "hafs"
    assert prof.get("reference")
    assert "golden_consistency" in prof


@H.needs_v3
def test_verify_cli_help_and_quick_report(tmp_path):
    out = tmp_path / "verify.json"
    p = H.run_script(
        "verify_v3.py", "--skip-build-checks", "--skip-offline", "--json", str(out),
        timeout=240,
    )
    assert p.returncode in (0, 1), p.stderr
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == "tajweed-v3-verify-report/1"
    assert rep["v3_available"] is True
    assert rep["status"] in ("PASS", "PASS_PARTIAL", "FAIL")
    names = {c["name"] for c in rep["checks"]}
    for expected in (
        "v3_surface", "package_hygiene", "runtime_imports_no_yaml",
        "rule_branch_audit", "legacy_retirement", "engine_info",
        "manifest_and_rulepack_lock", "size_budget", "rules_docs_and_schemas",
        "provenance_audit", "emitted_rule_audit", "anti_cosmetic_20x20",
        "trace_goldens",
    ):
        assert expected in names, expected
