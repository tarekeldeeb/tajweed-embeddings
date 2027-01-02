"""CLI v3 flags, exit codes, and API/CLI trace equivalence tests (architecture
§1.3, §3.13, §8.1).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import helpers as H


def _cli():
    if not H.has_v3_api():
        pytest.skip("blocked: v3 package exports not landed yet")
    return H.require_module("tajweed_embeddings.embedder.cli")


def _run_main(monkeypatch, capsys, argv):
    cli = _cli()
    monkeypatch.setattr(sys, "argv", ["tajweed-embeddings"] + list(argv))
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _extract_json(text: str):
    start = text.find("{")
    assert start >= 0, f"no JSON object in output: {text[:300]!r}"
    return json.loads(text[start:])


def test_cli_version_list_rules_engine_info_list_riwayat(monkeypatch, capsys):
    code, out, err = _run_main(monkeypatch, capsys, ["--version"])
    assert code == 0 and "3.0.0" in out, (code, out, err)

    code, out, err = _run_main(monkeypatch, capsys, ["--list-rules"])
    assert code == 0, (code, err)
    for name in H.EXTENDED_RULE_NAMES:
        assert name in out, f"--list-rules missing {name}"
    assert "sakt" in out

    H.require_compiled_data()
    code, out, err = _run_main(monkeypatch, capsys, ["--engine-info"])
    assert code == 0, (code, err)
    doc = _extract_json(out)
    assert doc.get("engine_version") == "3.0.0"
    assert doc.get("rule_set_version") == H.RULE_SET_VERSION
    assert doc.get("layout_version") == H.LAYOUT_VERSION_V3

    code, out, err = _run_main(monkeypatch, capsys, ["--list-riwayat"])
    assert code == 0, (code, err)
    for rid in H.PROFILES_20:
        assert rid in out, f"--list-riwayat missing {rid}"


def test_cli_error_exit_codes(monkeypatch, capsys):
    code, out, err = _run_main(monkeypatch, capsys, [])
    assert code == 2, (code, out, err)
    assert err.strip(), "missing-sura error must go to stderr"
    code, out, err = _run_main(monkeypatch, capsys, ["--sura", "1", "--riwayah", "zz_nope"])
    assert code == 2, (code, out, err)
    assert err.strip(), "bad-riwayah error must go to stderr"


def test_cli_explain_json_equals_api_trace(monkeypatch, capsys):
    H.require_compiled_data()
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(2, 2, trace="matched")
    api_doc = getattr(out, "trace", None) or getattr(emb, "last_trace", None)
    assert api_doc is not None
    if not isinstance(api_doc, dict):
        mod = H.require_module("tajweed_embeddings.kernel.trace")
        api_doc = mod.trace_to_dict(api_doc)

    code, stdout, err = _run_main(
        monkeypatch,
        capsys,
        ["--sura", "2", "--aya", "2", "--explain", "--trace-format", "json"],
    )
    assert code == 0, (code, stdout[-500:], err[-500:])
    cli_doc = _extract_json(stdout)
    assert cli_doc.get("schema") == H.TRACE_SCHEMA_VERSION
    assert cli_doc.get("sura") == 2 and cli_doc.get("ayah") == 2
    assert cli_doc.get("level") == api_doc.get("level")
    assert cli_doc.get("engine_info", {}).get("profile_id") == "hafs"
    cli_events = [
        (e.get("stage"), e.get("token_idx"), e.get("rule_id"), e.get("matched"), e.get("suppressed_by"))
        for e in cli_doc.get("events") or []
    ]
    api_events = [
        (e.get("stage"), e.get("token_idx"), e.get("rule_id"), e.get("matched"), e.get("suppressed_by"))
        for e in api_doc.get("events") or []
    ]
    assert cli_events == api_events, "CLI --explain JSON trace differs from API trace"


def test_cli_explain_text_and_trace_levels(monkeypatch, capsys):
    H.require_compiled_data()
    code, out, err = _run_main(
        monkeypatch, capsys, ["--sura", "2", "--aya", "2", "--explain"]
    )
    assert code == 0, (code, err)
    assert out.strip(), "--explain default text output empty"
    code, out_text, _ = _run_main(
        monkeypatch,
        capsys,
        ["--sura", "2", "--aya", "2", "--explain", "--trace-level", "full", "--trace-format", "json"],
    )
    assert code == 0
    full_doc = _extract_json(out_text)
    assert full_doc.get("level") == "full"
    code, out_matched, _ = _run_main(
        monkeypatch,
        capsys,
        ["--sura", "2", "--aya", "2", "--explain", "--trace-level", "matched", "--trace-format", "json"],
    )
    assert code == 0
    matched_doc = _extract_json(out_matched)
    assert matched_doc.get("level") == "matched"
    assert len(full_doc.get("events") or []) >= len(matched_doc.get("events") or [])


def test_cli_existing_flags_preserved(monkeypatch, capsys):
    H.require_compiled_data()
    # default embedding table invocation
    code, out, err = _run_main(monkeypatch, capsys, ["--sura", "1", "--aya", "1"])
    assert code == 0, (code, err[-500:])
    assert out.strip(), "default output empty"
    # Arabic flag + quiet
    code, out, err = _run_main(
        monkeypatch, capsys, ["--sura", "1", "--aya", "1", "--arabic", "-q"]
    )
    assert code == 0, (code, err[-500:])
    assert out.strip()
    # secondary markers
    code, out, err = _run_main(
        monkeypatch, capsys, ["--sura", "1", "--aya", "1", "-s", "-q"]
    )
    assert code == 0
    assert ("⏹" in out) or ("▶" in out), "secondary markers missing with -s"
    # Arabic alias + --subtext + --count
    code, out, err = _run_main(
        monkeypatch,
        capsys,
        ["--riwayah", "ورش", "--sura", "1", "--aya", "1", "--subtext", "قُلْ", "-q"],
    )
    assert code == 0, (code, err[-500:])
    code, out, err = _run_main(
        monkeypatch, capsys, ["--sura", "112", "--aya", "1", "--count", "2", "-q"]
    )
    assert code == 0, (code, err[-500:])


def test_cli_subprocess_module_exit_codes():
    H.require_compiled_data()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(H.SRC_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("HF_HUB_OFFLINE", "1")
    base = [sys.executable, "-m", "tajweed_embeddings.embedder.cli"]
    ok = subprocess.run(
        base + ["--version"], cwd=str(H.REPO_ROOT), env=env, capture_output=True, text=True, timeout=120
    )
    assert ok.returncode == 0 and "3.0.0" in ok.stdout, (ok.returncode, ok.stderr[-500:])
    bad = subprocess.run(
        base + ["--sura", "1", "--riwayah", "zz_nope"],
        cwd=str(H.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert bad.returncode == 2, (bad.returncode, bad.stderr[-500:])
    assert bad.stderr.strip()
    missing = subprocess.run(
        base, cwd=str(H.REPO_ROOT), env=env, capture_output=True, text=True, timeout=120
    )
    assert missing.returncode == 2, missing.returncode
    assert missing.stderr.strip()
