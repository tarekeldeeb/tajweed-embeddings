"""Acceptance criteria AC-1..AC-9 mapped to executable system checks.

Contract: docs/architecture.md §8.3 (measurable acceptance criteria).
Each test names the AC it covers; checks that require optional artifacts
(full sweep report, allowlists, v2.4 branch, trace goldens) skip cleanly with
the exact command needed to produce them.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

import _helpers as H


# ---------------------------------------------------------------------------
# AC-1 unified engine
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac1_unified_engine_static_audit():
    check = H.vv.check_rule_branch_audit(True, [])
    assert check["status"] == "PASS", check.get("problems")
    assert check.get("branches") == []
    assert check.get("retired_modules") == [], (
        f"legacy modules still importable: {check.get('retired_modules')}"
    )


@H.needs_v3
def test_ac1_single_engine_class_for_all_20(monkeypatch):
    from tajweed_embeddings import TajweedEmbedder
    from tajweed_embeddings.dsl.evaluator import RuleEngine

    calls = []
    orig = RuleEngine.apply

    def wrapped(self, *args, **kwargs):
        calls.append(type(self).__name__)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(RuleEngine, "apply", wrapped)
    shas = set()
    for rid in H.CANONICAL_RIWAYAT:
        emb = TajweedEmbedder(rid)
        emb.text_to_embedding(1, 1)
        shas.add(emb.engine_info["rulepack_sha256"])
    assert len(calls) >= 20, f"RuleEngine.apply not used for all 20 profiles ({len(calls)} calls)"
    assert set(calls) == {"RuleEngine"}
    assert len(shas) == 1


@H.needs_v3
def test_ac1_legacy_retired():
    check = H.vv.check_legacy_retirement(True, [])
    assert check["status"] == "PASS", check.get("problems")


# ---------------------------------------------------------------------------
# AC-2 formal rules
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac2_rules_docs_and_schema_coverage():
    check = H.vv.check_rules_docs(True, [])
    assert check["status"] == "PASS", check.get("problems")
    info = check.get("info", {})
    assert info.get("rule_doc_count", 0) >= 34


@H.needs_v3
def test_ac2_compiler_check_and_no_yaml_runtime(tmp_path):
    if H.vv._module_exists("tajweed_embeddings.dsl.compiler"):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        p1 = subprocess.run(
            [sys.executable, "-m", "tajweed_embeddings.dsl.compiler", "--check"],
            cwd=str(H.ROOT), capture_output=True, text=True, timeout=600, env=env,
        )
        assert p1.returncode == 0, p1.stdout[-2000:] + p1.stderr[-2000:]
        p2 = subprocess.run(
            [sys.executable, "-m", "tajweed_embeddings.dsl.compiler", "--check"],
            cwd=str(H.ROOT), capture_output=True, text=True, timeout=600, env=env,
        )
        assert p2.returncode == 0
        assert p1.stdout == p2.stdout, "compiler --check output not deterministic"
    else:
        pytest.skip("tajweed_embeddings.dsl.compiler module not implemented yet")
    yaml_check = H.vv.check_runtime_imports_no_yaml(True, [])
    assert yaml_check["status"] == "PASS", yaml_check.get("problems")


@H.needs_v3
def test_ac2_fixture_runner_all_profiles():
    if not H.vv._module_exists("tajweed_embeddings.dsl.fixtures"):
        pytest.skip("tajweed_embeddings.dsl.fixtures not implemented yet")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run(
        [sys.executable, "-m", "tajweed_embeddings.dsl.fixtures", "--check", "--profiles", "all"],
        cwd=str(H.ROOT), capture_output=True, text=True, timeout=900, env=env,
    )
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


# ---------------------------------------------------------------------------
# AC-3 Hafs v3 clean
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac3_hafs_v3_clean_key_locators():
    from tajweed_embeddings import TajweedEmbedder, get_riwayah_info

    emb = TajweedEmbedder("hafs")
    assert emb.layout_version == "riwayat-v3-97"
    assert emb.embedding_dim == 97 and emb.n_rules == 34
    assert len(get_riwayah_info("hafs")["supported_rules"]) == 23
    # H-01/H-03/H-02/H-09/H-10/H-05 locator witnesses
    assert len(emb.text_to_embedding(2, 62).words) == 24
    assert len(emb.text_to_embedding(2, 86).words) == 13
    assert len(emb.text_to_embedding(10, 51).words) == 11
    r12 = H.rows_of(emb, emb.text_to_embedding(1, 2))
    assert "hamzat_wasl" in r12[0]["flags"]
    r37 = H.rows_of(emb, emb.text_to_embedding(2, 37))
    assert any(r["letter"] == "ۥ" and "madd_2" in r["flags"] for r in r37)
    r245 = H.rows_of(emb, emb.text_to_embedding(2, 245))
    assert any("optional_seen" in r["flags"] and "silent" not in r["flags"] for r in r245)
    r8314 = H.rows_of(emb, emb.text_to_embedding(83, 14))
    assert any("sakt" in r["flags"] for r in r8314)
    r86 = H.rows_of(emb, emb.text_to_embedding(2, 86))
    for r in r86:
        if r["letter"] == "و" and r["haraka"] == "sukun":
            assert "madd_2" not in r["flags"], r
    r1141 = H.rows_of(emb, emb.text_to_embedding(11, 41))
    assert any("imala" in r["flags"] and r["letter"] == "ٰ" for r in r1141)
    r25 = H.rows_of(emb, emb.text_to_embedding(2, 4))
    assert any({"ikhfa", "ghunnah_tafkheem"} <= r["flags"] for r in r25)


# ---------------------------------------------------------------------------
# AC-4 v2 backport
# ---------------------------------------------------------------------------


def test_ac4_v2_backport_manifest_and_golden():
    v24 = H.v24_root()
    manifest = v24 / "docs" / "v2_4_backport_manifest.json"
    v2_2_1 = v24 / "test" / "golden" / "v2_2_1" / "hafs_golden.json"
    if not manifest.exists():
        pytest.skip(
            "v2.4 backport manifest not landed in the v2.4 worktree yet "
            "(docs/v2_4_backport_manifest.json)"
        )
    man = json.loads(manifest.read_text(encoding="utf-8"))
    assert man.get("schema") == "tajweed-v2-backport-manifest/1"
    assert man.get("base_tag") == "v2.2.1" and man.get("target_tag") == "v2.4.0"
    assert isinstance(man.get("items"), list) and man["items"]
    r = subprocess.run(
        ["git", "-C", str(v24), "rev-parse", "-q", "--verify", "v2.2.1-frozen^{commit}"],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert r.returncode == 0 and r.stdout.strip().startswith("60e5f10")
    golden = json.loads((v24 / "test" / "golden" / "hafs_golden.json").read_text(encoding="utf-8"))
    assert golden.get("version") == "2.4.0"
    assert golden.get("embedding_dim") == 86 and golden.get("n_rules") == 23


# ---------------------------------------------------------------------------
# AC-5 diff allowlists
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac5_diff_allowlists_zero_unlisted():
    paths = sorted(H.ALLOWLIST_DIR.glob("allowlist_*.json")) if H.ALLOWLIST_DIR.exists() else []
    if not paths:
        pytest.skip("allowlists not authored yet (docs/allowlist_*.json absent)")
    rc, report = H.dv.run_diff(
        "all",
        canaries_only=True,
        snapshot_dir=H.SNAPSHOT_DIR,
        allowlist_paths=paths,
    )
    assert report["status"] == "PASS", report["summary"]
    assert report["summary"]["unlisted"] == 0
    assert rc == 0


# ---------------------------------------------------------------------------
# AC-6 corpus
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac6_full_sweep_report():
    report_path = Path(os.environ.get("TAJWEED_V3_SWEEP_REPORT", "/tmp/v3_sweep.json"))
    if not report_path.exists():
        pytest.skip(
            "full sweep report not found (run scripts/sweep_v3.py --profiles all "
            "--surahs all --json /tmp/v3_sweep.json)"
        )
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep.get("schema") == "tajweed-v3-sweep-report/1"
    assert rep.get("status") == "PASS", rep.get("checks")
    checks = rep.get("checks", {})
    for name, ok in checks.items():
        assert ok is True, f"sweep check failed: {name}"
    totals = rep.get("totals", {})
    assert totals.get("profiles") == 20
    assert totals.get("ayahs") == 124608
    assert totals.get("vectors", 0) > 6_500_000
    profs = rep.get("profiles", [])
    assert len(profs) == 20
    assert all(p["error_count"] == 0 for p in profs)
    assert all(p["emitted_rule_audit"]["pass"] for p in profs)
    hafs = next(p for p in profs if p["profile"] == "hafs")
    assert len(hafs["supported_rules"]) == 23 and "sakt" in hafs["supported_rules"]
    # Ishaq/Idris share base text vectors by design and are distinguished by
    # optional-face signatures; only unresolved duplicate signatures fail.
    assert rep["anti_cosmetic"]["unresolved_duplicate_signatures"] == []
    assert rep["anti_cosmetic"]["non_hafs_equal_hafs"] == []
    assert rep["budget_results"]["sweep_s"]["pass"] is True
    assert rep["budget_results"]["memory_mb"]["pass"] is True


@H.needs_v3
def test_ac6_bounded_cross_ayah_and_lexical_audits():
    from tajweed_embeddings import TajweedEmbedder

    # sakt_between blocks expected idghām (Hafs 83:14 بَلْ ۜ رَانَ).
    hafs = TajweedEmbedder("hafs")
    rows83 = H.rows_of(hafs, hafs.text_to_embedding(83, 14))
    sakt = [r for r in rows83 if "sakt" in r["flags"]]
    assert sakt and not any(f.startswith("idghaam") for f in sakt[0]["flags"])

    # Lexical audit: تراءت (8:48) deferred -> no imāla/taqlīl in all profiles.
    def strip_marks(s: str) -> str:
        return "".join(
            ch for ch in unicodedata.normalize("NFKC", s)
            if not unicodedata.combining(ch) and ch not in "ٰۥۦ۟ٓ"
        ).replace("آ", "ا")

    target = strip_marks("تَرَاءَتِ")
    checked = 0
    for rid in H.CANONICAL_RIWAYAT:
        e = TajweedEmbedder(rid)
        locs = e.riwayah_ayahs_for_hafs(8, 48) or [48]
        res = e.text_to_embedding(8, locs[0])
        rows = H.rows_of(e, res)
        found = False
        for wi in sorted({r["word"] for r in rows if r["word"] is not None}):
            word_rows = [r for r in rows if r["word"] == wi]
            chars = "".join(r["letter"] for r in word_rows)
            if target in strip_marks(chars):
                found = True
                assert all(
                    not ({"imala", "taqlil"} & r["flags"]) for r in word_rows
                ), (rid, word_rows)
        if found:
            checked += 1
    assert checked >= 15, f"lexical audit only checked {checked} profiles"

    # Cross-ayah silent targets: last carrier before next ayah's ٱ (sample).
    # 79:16 ends طُوَىٰ; next ayah 79:17 begins with ٱذْهَبْ -> silent expected.
    for rid in H.CANONICAL_RIWAYAT[:5]:
        e = TajweedEmbedder(rid)
        locs = e.riwayah_ayahs_for_hafs(79, 16)
        if not locs:
            continue
        res = e.text_to_embedding(79, locs[0])
        last = H.rows_of(e, res)[-1]
        assert "silent" in last["flags"] or last["letter"] not in ("ا", "ى", "ي", "ٰ"), (
            rid, last,
        )


# ---------------------------------------------------------------------------
# AC-7 trace / explain
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac7_trace_schema_cli_and_conflicts():
    from tajweed_embeddings import TajweedEmbedder

    emb = TajweedEmbedder("hafs", trace=True)
    res = emb.text_to_embedding(2, 2, trace="matched")
    api = H.trace_to_dict(getattr(res, "trace", None) or emb.last_trace)
    assert api and api["schema"] == "tajweed-trace/1"
    p = H.run_cli("--sura", "2", "--aya", "2", "--quiet", "--explain", "--trace-format", "json")
    assert p.returncode == 0, p.stderr
    assert H.trace_from_cli(p.stdout) == api
    # suppressed conflict recorded somewhere in the representative set
    found = False
    for s, a in ((10, 51), (2, 1), (2, 62), (11, 41)):
        full = H.trace_to_dict(
            getattr(emb.text_to_embedding(s, a, trace="full"), "trace", None) or emb.last_trace
        )
        if any(ev.get("suppressed_by") is not None for ev in full.get("events", [])):
            found = True
            break
    assert found, "no suppressed exclusive-group conflict in traces"


# ---------------------------------------------------------------------------
# AC-8 data / provenance / budgets
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac8_data_provenance_and_budgets():
    size = H.vv.check_size_budget(True, [])
    assert size["status"] == "PASS", size.get("problems")
    prov = H.vv.check_provenance_audit(True, [])
    assert prov["status"] == "PASS", prov.get("problems")
    lock = H.vv.check_manifest_and_lock(True, [])
    assert lock["status"] == "PASS", lock.get("problems")


@H.needs_v3
def test_ac8_honesty_wording_list_riwayat():
    p = H.run_cli("--list-riwayat")
    assert p.returncode == 0
    out = p.stdout.lower()
    assert "20 full" not in out
    assert out.count("full") >= 8 and out.count("overlay") >= 12


# ---------------------------------------------------------------------------
# AC-9 compatibility / migration docs
# ---------------------------------------------------------------------------


@H.needs_v3
def test_ac9_migration_doc_and_cli_compat():
    migration = H.ROOT / "docs" / "MIGRATION.md"
    assert migration.exists(), "docs/MIGRATION.md release deliverable missing (AC-9)"
    text = migration.read_text(encoding="utf-8")
    for token in ("H-01", "H-16", "riwayat-v3-97", "embedding_to_text", "--explain"):
        assert token in text, f"MIGRATION.md missing {token!r}"
    from tajweed_embeddings import TajweedEmbedder, available_riwayat

    assert list(available_riwayat()) == list(H.CANONICAL_RIWAYAT)
    emb = TajweedEmbedder("hafs")
    assert hasattr(emb, "engine_info") and hasattr(emb, "rule_set_version")
    p = H.run_cli("--sura", "1", "--aya", "1", "--quiet")
    assert p.returncode == 0, p.stderr
    p_bad = H.run_cli("--sura", "1", "--riwayah", "unknown-xyz")
    assert p_bad.returncode == 2
