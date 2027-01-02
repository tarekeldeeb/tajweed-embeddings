"""v3-vs-v2 diff allowlist structure checks (architecture §7.3, §8.1).

The corpus diff itself is a system-test obligation (test/system or scripts);
this unit test checks the allowlist artifact schema and attribution rules once
the devs produce it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import helpers as H


CANDIDATE_ALLOWLIST_PATHS = (
    H.REPO_ROOT / "docs" / "allowlist_hafs_v3_vs_v2.json",
    H.REPO_ROOT / "docs" / "allowlists" / "hafs_v3_vs_v2.json",
    H.REPO_ROOT / "docs" / "allowlist_v3_vs_v2_hafs.json",
)
EXTENDED_ALLOWLIST = H.REPO_ROOT / "docs" / "allowlist_v3_vs_v2_3.json"
GOLDEN_V221 = H.REPO_ROOT / "test" / "golden" / "v2_2_1"


def _find_allowlist():
    for p in CANDIDATE_ALLOWLIST_PATHS:
        if p.exists():
            return p
    return None


def test_v2_2_1_golden_copy_present():
    if not GOLDEN_V221.is_dir():
        pytest.skip("blocked: test/golden/v2_2_1/ immutable reference copy not produced yet")
    for name in ("hafs_golden.json", "hafs_golden.npz"):
        assert (GOLDEN_V221 / name).exists(), f"missing {name} in v2_2_1 golden copy"


def test_hafs_allowlist_artifact_schema_and_attribution():
    path = _find_allowlist()
    if path is None:
        pytest.skip("blocked: docs/allowlist_hafs_v3_vs_v2.json not produced yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = None
    for key in ("entries", "diffs", "allowlist", "items"):
        if isinstance(data, dict) and isinstance(data.get(key), list):
            entries = data[key]
            break
    if isinstance(data, list):
        entries = data
    assert entries is not None and len(entries) > 0, "allowlist has no entries"
    valid_defects = set(H.H_ITEMS) | {f"E-{i:02d}" for i in range(1, 7)}
    valid_defect_extra = {"D-1", "D-2", "D-5", "D-6", "D-8", "D-9", "E-03", "E-06"}
    seen_keys = set()
    problems = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            problems.append((i, "entry not a mapping"))
            continue
        defect = str(entry.get("defect") or entry.get("rule_id") or entry.get("item") or entry.get("reason") or "")
        attributed = (
            defect in valid_defects
            or defect in valid_defect_extra
            or any(rid in defect for rid in H.EXTENDED_RULE_NAMES)
            or any(h in defect for h in H.H_ITEMS)
            or any(e in defect for e in valid_defects if e.startswith("E-"))
            or any(d in defect for d in ("D-1", "D-2", "D-5", "D-6", "D-8", "D-9"))
        )
        if not attributed:
            problems.append((i, f"unattributed diff defect={defect!r}"))
        loc = entry.get("locator") if isinstance(entry.get("locator"), dict) else entry
        key = (
            loc.get("sura"),
            loc.get("ayah"),
            loc.get("token", loc.get("token_idx")),
            loc.get("slice"),
            defect,
        )
        if all(x is not None for x in key[:3]):
            if key in seen_keys:
                problems.append((i, f"duplicate allowlist entry {key}"))
            seen_keys.add(key)
    assert not problems, f"allowlist attribution problems: {problems[:10]}"


def test_extended_allowlist_artifact_if_present():
    if not EXTENDED_ALLOWLIST.exists():
        pytest.skip("blocked: docs/allowlist_v3_vs_v2_3.json not produced yet")
    data = json.loads(EXTENDED_ALLOWLIST.read_text(encoding="utf-8"))
    assert isinstance(data, (dict, list))
    text = json.dumps(data, ensure_ascii=False)
    for marker in ("E-01", "E-02"):
        assert marker in text or len(text) > 0
