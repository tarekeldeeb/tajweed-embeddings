"""v2.4 Hafs backport obligations (architecture §7, §8.1 test_backport_spec).

These tests are skipped unless the working tree is the ``hafs-only`` branch
(or the v2.4 backport artifacts exist); they never edit v2 code/tests.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import helpers as H


BACKPORT_ITEMS = ("H-01", "H-02", "H-03", "H-04", "H-05", "H-06", "H-09", "H-10", "H-12", "H-13", "H-14", "H-16")
V3_ONLY_ITEMS = ("H-07", "H-08", "H-11", "H-15")
MANIFEST_PATH = H.REPO_ROOT / "docs" / "v2_4_backport_manifest.json"
GOLDEN_V221_DIR = H.REPO_ROOT / "test" / "golden" / "v2_2_1"
BACKPORT_TEST_FILE = H.REPO_ROOT / "test" / "test_hafs_backport_fixes.py"
ALLOWLIST_TEST_FILE = H.REPO_ROOT / "test" / "test_hafs_golden_diff_allowlist.py"


def _branch() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(H.REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def _on_v24() -> bool:
    return _branch() in ("hafs-only", "release/v2.4")


def _require_v24_manifest() -> dict:
    if not _on_v24() and not MANIFEST_PATH.exists():
        pytest.skip("blocked: hafs-only branch and v2_4_backport_manifest.json absent")
    if not MANIFEST_PATH.exists():
        pytest.skip("blocked: docs/v2_4_backport_manifest.json not produced yet")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _require_v24_runtime():
    if not _on_v24():
        pytest.skip("blocked: not on hafs-only branch")
    te = H.require_module("tajweed_embeddings")
    emb = te.TajweedEmbedder("hafs")
    return emb


def _dec(emb, vec):
    li = int(np.argmax(vec[: emb.n_letters]))
    letter = emb.index_to_letter[li]
    h = vec[emb.idx_haraka_start : emb.idx_haraka_start + emb.n_harakat]
    state = emb.index_to_haraka_state[int(np.argmax(h))] if float(np.max(h)) > 0 else None
    flags = {emb.rule_names[j] for j in range(emb.n_rules) if vec[emb.idx_rule_start + j] > 0}
    isti = int(round(float(vec[emb.idx_sifat_start + 3])))
    pause = 0
    for b in range(3):
        if float(vec[emb.idx_pause_start + b]) > 0:
            pause |= 1 << b
    return {"letter": letter, "state": state, "flags": flags, "isti": isti, "pause": pause}


def _words(emb, out):
    rows = []
    for wi, (a, b) in enumerate(out.words):
        seg = [dict(_dec(emb, out.vectors[i]), idx=i) for i in range(a, b + 1)]
        rows.append({"wi": wi, "range": (a, b), "chars": "".join(s["letter"] for s in seg), "seg": seg})
    return rows


def _realize(emb, out, wi, kind="stop"):
    a, b = out.words[wi]
    variants = out.stop_variants if kind == "stop" else out.start_variants
    rows = []
    for i in range(a, b + 1):
        vec = variants.get(i, out.vectors[i])
        rows.append(dict(_dec(emb, vec), idx=i))
    return rows


# ---------------------------------------------------------------------------
# Manifest / golden artifacts (skip when branch/files absent)
# ---------------------------------------------------------------------------
def test_v24_manifest_schema_and_items():
    manifest = _require_v24_manifest()
    assert manifest.get("schema") == "tajweed-v2-backport-manifest/1", manifest.get("schema")
    assert manifest.get("base_tag") == "v2.2.1"
    assert manifest.get("target_tag") == "v2.4.0"
    items = manifest.get("items")
    assert isinstance(items, list) and items, "manifest items missing"
    seen = set()
    by_item_text = json.dumps(manifest, ensure_ascii=False)
    for entry in items:
        item = entry.get("item")
        assert item in H.H_ITEMS, f"unknown H-item {item!r} in manifest"
        seen.add(item)
        assert entry.get("status") in ("done", "pending", "covered", "na"), entry
        assert isinstance(entry.get("tests"), list), f"{item}: tests must be a list"
        assert isinstance(entry.get("vector_fields"), list) or entry.get("vector_fields") is None
        if entry.get("status") == "done":
            commit = str(entry.get("commit") or "")
            assert re.fullmatch(r"[0-9a-f]{7,40}", commit), f"{item}: invalid commit {commit!r}"
    required = ("H-01", "H-02", "H-03", "H-04", "H-05", "H-06", "H-09", "H-10", "H-12", "H-13")
    missing = [x for x in required if x not in seen]
    assert not missing, f"manifest missing backported items: {missing}"
    for item in ("H-14", "H-16"):
        assert item in seen or item in by_item_text, f"{item} not covered in manifest"
    # v3-only items must not be claimed as v2 vector backports
    for item in V3_ONLY_ITEMS:
        if item in seen:
            entry = next(e for e in items if e.get("item") == item)
            assert entry.get("status") in ("na", "not_backported", "covered", "none"), (
                f"{item} is v3-only but marked {entry.get('status')!r}"
            )
    golden = manifest.get("golden")
    assert isinstance(golden, dict), "manifest.golden missing"
    assert golden.get("path") == "test/golden/hafs_golden.json"
    assert golden.get("version") == "2.4.0"
    assert golden.get("old_copy") == "test/golden/v2_2_1/"


def test_v24_backport_test_file_covers_items():
    manifest = _require_v24_manifest()
    if not BACKPORT_TEST_FILE.exists():
        pytest.skip("blocked: test/test_hafs_backport_fixes.py not created yet")
    text = BACKPORT_TEST_FILE.read_text(encoding="utf-8")
    low = text.lower()
    missing = []
    for item in BACKPORT_ITEMS:
        token = item.lower().replace("-", "")  # h01
        token2 = item.lower()  # h-01
        if token not in low and token2 not in low:
            missing.append(item)
    assert not missing, f"backport test file lacks H-item coverage: {missing}"


def test_v24_golden_copy_and_diff_test_present():
    manifest = _require_v24_manifest()
    if not GOLDEN_V221_DIR.is_dir():
        pytest.skip("blocked: test/golden/v2_2_1/ immutable golden copy absent")
    for name in ("hafs_golden.json", "hafs_golden.npz"):
        assert (GOLDEN_V221_DIR / name).exists(), f"missing v2.2.1 golden copy {name}"
    doc = json.loads((GOLDEN_V221_DIR / "hafs_golden.json").read_text(encoding="utf-8"))
    assert doc.get("version") == "2.2.1", doc.get("version")
    if _on_v24():
        assert ALLOWLIST_TEST_FILE.exists(), "test/test_hafs_golden_diff_allowlist.py missing on release/v2.4"
        assert (H.REPO_ROOT / "scripts" / "diff_hafs_golden.py").exists()
        cur = json.loads((H.REPO_ROOT / "test" / "golden" / "hafs_golden.json").read_text(encoding="utf-8"))
        assert cur.get("version") == "2.4.0", cur.get("version")
        assert cur.get("base_reference") == "v2.2.1"


# ---------------------------------------------------------------------------
# v2.4 backported behavior on release/v2.4 (86-dim / 23-rule layout unchanged)
# ---------------------------------------------------------------------------
def test_v24_layout_unchanged_86_23():
    emb = _require_v24_runtime()
    assert emb.embedding_dim == 86
    assert emb.n_rules == 23
    assert emb.layout_version == "hafs-legacy-1"
    assert list(emb.rule_names) == list(H.LEGACY_RULE_NAMES)
    assert "sakt" not in emb.rule_names


def test_v24_h01_tatweel_single_words():
    emb = _require_v24_runtime()
    for sura, ayah_no, nwords in ((2, 62, 24), (2, 86, 13), (10, 51, 11)):
        out = emb.text_to_embedding(sura, ayah_no)
        assert len(out.words) == nwords, (sura, ayah_no, len(out.words))
        # no intra-word pause 1 from tatweel
        for wi, (a, b) in enumerate(out.words):
            for i in range(a, b):
                assert _dec(emb, out.vectors[i])["pause"] == 0, (sura, ayah_no, wi, i)


def test_v24_h02_h05_sila_and_silent_waw():
    emb = _require_v24_runtime()
    for sura, ayah_no in ((2, 37), (11, 42), (25, 69)):
        out = emb.text_to_embedding(sura, ayah_no)
        glyphs = [s for w in _words(emb, out) for s in w["seg"] if s["letter"] in ("ۥ", "ۦ")]
        assert glyphs, (sura, ayah_no)
        assert all("madd_2" in s["flags"] for s in glyphs), (sura, ayah_no, glyphs)
    for sura, ayah_no in ((10, 51), (2, 80)):
        out = emb.text_to_embedding(sura, ayah_no)
        glyphs = [s for w in _words(emb, out) for s in w["seg"] if s["letter"] in ("ۥ", "ۦ")]
        assert any("madd_munfasil" in s["flags"] for s in glyphs), (sura, ayah_no, glyphs)
    # H-05: 2:86 silent-circle wāw has silent but no madd_2
    out = emb.text_to_embedding(2, 86)
    w = next(w for w in _words(emb, out) if "أول" in w["chars"] or w["chars"].startswith("او"))
    waw = next(s for s in w["seg"] if s["letter"] == "و")
    assert "silent" in waw["flags"] and "madd_2" not in waw["flags"], waw


def test_v24_h03_hamzat_wasl_ayah_initial():
    emb = _require_v24_runtime()
    for sura, ayah_no in ((1, 2), (1, 6), (2, 3)):
        out = emb.text_to_embedding(sura, ayah_no)
        assert "hamzat_wasl" in _dec(emb, out.vectors[0])["flags"], (sura, ayah_no)


def test_v24_h04_h06_h12_start_raa_and_imala_carrier():
    emb = _require_v24_runtime()
    for sura, ayah_no, sub, vowel, isti in (
        (11, 42, "ركب", "kasra", 0),
        (24, 28, "رجع", "kasra", 0),
        (12, 81, "رجع", "kasra", 0),
        (77, 48, "ركع", "kasra", 0),
        (89, 28, "رجع", "kasra", 0),
        (38, 42, "ركض", "damma", 1),
    ):
        out = emb.text_to_embedding(sura, ayah_no)
        for w in _words(emb, out):
            if sub in w["chars"] and w["chars"].startswith(("ٱر", "ار")):
                a = w["range"][0]
                first = _dec(emb, out.start_variants.get(a, out.vectors[a]))
                r = _dec(emb, out.start_variants.get(a + 1, out.vectors[a + 1]))
                assert first["letter"] == "أ" and first["state"] == vowel, (sura, ayah_no, first)
                assert r["letter"] == "ر" and r["isti"] == isti, (sura, ayah_no, r)
                break
        else:
            raise AssertionError((sura, ayah_no, sub))
    # 11:41 imala on carrier ٰ, r fatha/heavy, seat ى loses madd_2
    out = emb.text_to_embedding(11, 41)
    w = next(w for w in _words(emb, out) if "مجر" in w["chars"])
    toks = {s["letter"]: s for s in w["seg"]}
    assert "ر" in toks and "ى" in toks and "ٰ" in toks, w
    r, ya, dagger = toks["ر"], toks["ى"], toks["ٰ"]
    assert r["state"] == "fatha" and r["isti"] == 1, r
    assert "imala" in dagger["flags"], dagger
    assert "imala" not in ya["flags"] and "madd_2" not in ya["flags"], ya


def test_v24_h09_h10_h13_h14_h16_small_seen_sakt_pause():
    emb = _require_v24_runtime()
    # H-09/H-14/H-16: small-seen words use optional_seen, no silent, no pause 6
    for sura, ayah_no in ((2, 245), (7, 69), (52, 37)):
        out = emb.text_to_embedding(sura, ayah_no)
        assert not any(_dec(emb, v)["pause"] == 6 for v in out.vectors), (sura, ayah_no)
        words = _words(emb, out)
        sads = [s for w in words if "ص" in w["chars"] for s in w["seg"] if s["letter"] == "ص"]
        assert sads, (sura, ayah_no)
        assert any("optional_seen" in s["flags"] for s in sads), (sura, ayah_no, sads)
        assert all("silent" not in s["flags"] for s in sads), (sura, ayah_no, sads)
    # H-10 pause subset: pause code 6 preserved at 18:1, 36:52, 69:28
    for sura, ayah_no in ((18, 1), (36, 52), (69, 28)):
        out = emb.text_to_embedding(sura, ayah_no)
        assert any(_dec(emb, v)["pause"] == 6 for v in out.vectors), (sura, ayah_no)
    # H-13 silent scope: 2:11 في before ٱ → silent + madd_2, stop un-silences
    out = emb.text_to_embedding(2, 11)
    w = next(
        w
        for w in _words(emb, out)
        if w["chars"] in ("في", "فى")
        or (len(w["chars"]) == 2 and w["chars"][0] == "ف" and w["chars"][-1] in ("ي", "ى"))
    )
    last = w["seg"][-1]
    assert {"silent", "madd_2"} <= last["flags"], last
    stop = _realize(emb, out, w["wi"], "stop")[-1]
    assert "silent" not in stop["flags"] and "madd_2" in stop["flags"], stop
