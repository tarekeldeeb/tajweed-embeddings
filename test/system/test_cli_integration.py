"""CLI integration tests for the v3 surface + v2-compatible flags.

Contract: docs/architecture.md §1.3 (CLI changes), §8.2 (Package/API/CLI),
§8.3 (AC-7, AC-9).
"""
from __future__ import annotations

import json
import re

import pytest

import _helpers as H


pytestmark = pytest.mark.skipif(
    not (H.ROOT / "src" / "tajweed_embeddings" / "embedder" / "cli.py").exists(),
    reason="CLI module missing",
)

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


# ---------------------------------------------------------------------------
# v2-compatible behaviour (must keep working on v3)
# ---------------------------------------------------------------------------


def test_cli_sura_aya_quiet_runs():
    p = H.run_cli("--sura", "1", "--aya", "1", "--quiet")
    assert p.returncode == 0, p.stderr
    assert "[ 0]" in p.stdout
    assert "Traceback" not in p.stderr


def test_cli_missing_sura_exits_2():
    p = H.run_cli()
    assert p.returncode == 2
    assert "--sura" in p.stderr


def test_cli_bad_riwayah_exits_2():
    p = H.run_cli("--riwayah", "definitely-not-a-riwayah", "--sura", "1")
    assert p.returncode == 2
    assert "error" in p.stderr.lower()


def test_cli_list_riwayat_20_and_honesty():
    p = H.run_cli("--list-riwayat")
    assert p.returncode == 0, p.stderr
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    rid_lines = {}
    for rid in H.CANONICAL_RIWAYAT:
        match = [ln for ln in lines if re.match(rf"^{re.escape(rid)}\b", ln)]
        assert match, f"{rid} missing from --list-riwayat"
        rid_lines[rid] = match[0]
    n_full = sum(1 for ln in rid_lines.values() if re.search(r"\bfull\b", ln))
    n_overlay = sum(1 for ln in rid_lines.values() if re.search(r"\boverlay\b", ln))
    assert n_full == 8 and n_overlay == 12
    assert "20 full" not in p.stdout.lower()


def test_cli_arabic_and_riwayah_alias():
    from tajweed_embeddings.riwayat.registry import resolve_riwayah

    assert resolve_riwayah("warsh") == "warsh"
    assert resolve_riwayah("ورش") == "warsh"
    p = H.run_cli("--riwayah", "warsh", "--sura", "1", "--aya", "1", "--quiet", "--arabic")
    assert p.returncode == 0, p.stderr
    assert _ARABIC_RE.search(p.stdout)
    p2 = H.run_cli("--riwayah", "قالون", "--sura", "1", "--aya", "1", "--quiet")
    assert p2.returncode == 0, p2.stderr


def test_cli_secondary_overlay_rows():
    p = H.run_cli("--sura", "1", "--aya", "1", "--quiet", "-s")
    assert p.returncode == 0, p.stderr
    assert "⏹" in p.stdout or "▶" in p.stdout


# ---------------------------------------------------------------------------
# v3-specific flags
# ---------------------------------------------------------------------------


@H.needs_v3
def test_cli_version_flag():
    p = H.run_cli("--version")
    assert p.returncode == 0, p.stderr
    assert "3.0.0" in (p.stdout + p.stderr)
    # --version must not require --sura
    p2 = H.run_cli("--version", "--quiet")
    assert p2.returncode == 0


@H.needs_v3
def test_cli_engine_info():
    p = H.run_cli("--engine-info")
    assert p.returncode == 0, p.stderr
    out = p.stdout
    for token in (
        "engine_version", "rule_set_version", "layout_version",
        "riwayat-v3-97", "rulepack_sha256", "3.0.0",
    ):
        assert token in out, f"{token} missing from --engine-info output"
    assert re.search(r"[0-9a-f]{64}", out), "rulepack_sha256 hex digest missing"
    # JSON output is accepted if the CLI emits JSON.
    stripped = out.strip()
    if stripped.startswith("{"):
        json.loads(stripped)


@H.needs_v3
def test_cli_list_rules_covers_34_vector_rules():
    p = H.run_cli("--list-rules")
    assert p.returncode == 0, p.stderr
    out = p.stdout
    missing = [r for r in H.VECTOR_RULE_NAMES if r not in out]
    assert not missing, f"vector rules missing from --list-rules: {missing}"
    assert "sakt" in out
    # Catalog output includes categories/descriptions in addition to names.
    assert "Category" in out or "category" in out or "Rule" in out or "rule" in out


@H.needs_v3
def test_cli_explain_json_matches_api_trace():
    from tajweed_embeddings import TajweedEmbedder

    p = H.run_cli(
        "--sura", "2", "--aya", "2", "--quiet",
        "--explain", "--trace-format", "json",
    )
    assert p.returncode == 0, p.stderr
    cli_trace = H.trace_from_cli(p.stdout)
    assert cli_trace.get("schema") == "tajweed-trace/1"
    assert cli_trace.get("sura") == 2 and cli_trace.get("ayah") == 2
    emb = TajweedEmbedder("hafs", trace=True)
    result = emb.text_to_embedding(2, 2, trace="matched")
    api_trace = H.trace_to_dict(getattr(result, "trace", None) or getattr(emb, "last_trace", None))
    assert api_trace is not None
    assert cli_trace == api_trace


@H.needs_v3
def test_cli_explain_full_level_and_text_format():
    p = H.run_cli(
        "--sura", "2", "--aya", "2", "--quiet",
        "--explain", "--trace-level", "full", "--trace-format", "json",
    )
    assert p.returncode == 0, p.stderr
    trace = H.trace_from_cli(p.stdout)
    assert trace.get("schema") == "tajweed-trace/1"
    assert trace.get("level") == "full"
    for key in ("engine_info", "tokens", "events", "result", "summary"):
        assert key in trace
    # Text format is human-readable, not JSON.
    p2 = H.run_cli("--sura", "2", "--aya", "2", "--quiet", "--explain")
    assert p2.returncode == 0, p2.stderr
    assert p2.stdout.strip()
    assert not p2.stdout.lstrip().startswith("{")
    # Invalid trace format rejected by argparse (exit 2).
    p3 = H.run_cli("--sura", "2", "--aya", "2", "--trace-format", "yaml")
    assert p3.returncode == 2


@H.needs_v3
def test_cli_explain_warsh_profile_trace():
    p = H.run_cli(
        "--riwayah", "warsh", "--sura", "1", "--aya", "1", "--quiet",
        "--explain", "--trace-format", "json",
    )
    assert p.returncode == 0, p.stderr
    trace = H.trace_from_cli(p.stdout)
    info = trace.get("engine_info", {})
    assert info.get("profile_id") == "warsh"
    assert info.get("layout_version") == "riwayat-v3-97"
