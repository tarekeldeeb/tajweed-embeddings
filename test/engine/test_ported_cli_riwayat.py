# v3 port of legacy `test/test_cli_riwayat.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""CLI riwayat flag tests (A-07/A-16)."""
import subprocess
import sys

import pytest


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "tajweed_embeddings.embedder.cli", *args],
        capture_output=True,
        text=True,
    )


def test_list_riwayat():
    import re

    r = run_cli("--list-riwayat")
    assert r.returncode == 0
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert len(lines) == 20
    rows = [[c.strip() for c in re.split(r" {2,}", ln)] for ln in lines]
    ids = [row[0] for row in rows]
    assert ids[0] == "qalun" and "hafs" in ids and ids[-1] == "idris"
    assert sum(row[2] == "full" for row in rows) == 8
    assert sum(row[2] == "overlay" for row in rows) == 12
    hafs = next(row for row in rows if row[0] == "hafs")
    assert hafs[4] and hafs[3] == "6236"


def test_cli_riwayah_sura_and_errors():
    r = run_cli("--riwayah", "warsh", "--sura", "1", "--aya", "1", "--style", "short", "--quiet")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip()
    r2 = run_cli("--riwayah", "khalaf_an_hamza", "--sura", "1", "--aya", "1", "--style", "short", "--quiet")
    assert r2.returncode == 0, r2.stderr
    r3 = run_cli("--riwayah", "khalaf", "--sura", "1", "--aya", "1", "--quiet")
    assert r3.returncode == 2
    assert "Ambiguous" in r3.stderr or "ambiguous" in r3.stderr
    r4 = run_cli("--riwayah", "nope", "--sura", "1", "--aya", "1", "--quiet")
    assert r4.returncode == 2
    assert "nope" in r4.stderr
    r5 = run_cli("--riwayah", "warsh", "--quiet")
    assert r5.returncode == 2
    assert "--sura" in r5.stderr


def test_cli_help_documents_flags():
    r = run_cli("--help")
    assert r.returncode == 0
    assert "--riwayah" in r.stdout
    assert "--list-riwayat" in r.stdout
    assert "20 canonical" in r.stdout
