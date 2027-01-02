#!/usr/bin/env python3
"""Diff two legacy Hafs golden snapshots and check the v2.4 allowlist.

Usage:
  python scripts/diff_hafs_golden.py \
      --base test/golden/v2_2_1 \
      --current test/golden/hafs_golden \
      --allowlist docs/v3/v2_4_backport_manifest.json

The base is the immutable v2.2.1 golden copy (directory with
``hafs_golden.json``/``hafs_golden.npz``); ``--current`` is a path prefix
(``test/golden/hafs_golden``) or a directory containing those files.

Exit code 0 iff every changed fixture key / slice / sura primary hash is
attributed to a manifest item and no non-doc manifest item is stale.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SLICES = (
    ("letters", 0, 41),
    ("haraka", 41, 54),
    ("pause", 54, 57),
    ("sifat", 57, 63),
    ("rules", 63, None),
)


def _resolve_pair(path: str | Path) -> Tuple[Path, Path]:
    p = Path(path)
    if p.is_dir():
        prefix = p / "hafs_golden"
    else:
        prefix = p
    return Path(str(prefix) + ".json"), Path(str(prefix) + ".npz")


def _load(path_json: Path, path_npz: Path):
    meta = json.loads(path_json.read_text(encoding="utf-8"))
    npz = np.load(path_npz)
    return meta, npz


def _changed_slices(a: np.ndarray, b: np.ndarray) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if a.shape != b.shape:
        return {"shape": 1}
    if np.array_equal(a, b):
        return out
    diff_tokens = np.where(np.any(a != b, axis=1))[0]
    for name, start, end in SLICES:
        lo = start
        hi = a.shape[1] if end is None else min(end, a.shape[1])
        if lo >= a.shape[1]:
            continue
        if np.any(a[:, lo:hi] != b[:, lo:hi]):
            out[name] = int(diff_tokens.size)
    return out


def _diff_fixture(base_meta, base_npz, cur_meta, cur_npz, key: str) -> Optional[Dict[str, Any]]:
    b_info = (base_meta.get("fixtures") or {}).get(key)
    c_info = (cur_meta.get("fixtures") or {}).get(key)
    if b_info is None and c_info is None:
        return None
    if b_info is None or c_info is None:
        return {"key": key, "slices": ["fixture_presence"], "detail": "fixture added/removed"}
    diff: Dict[str, Any] = {"key": key, "slices": []}
    for field in ("words", "stop_indices", "start_indices"):
        if b_info.get(field) != c_info.get(field):
            diff["slices"].append(field)
    a = np.asarray(base_npz[f"primary_{key}"], dtype=np.int8)
    b = np.asarray(cur_npz[f"primary_{key}"], dtype=np.int8)
    sl = _changed_slices(a, b)
    if sl:
        diff["primary"] = sl
        if "shape" in sl:
            diff["slices"].append("primary_shape")
        else:
            for name in sl:
                if name not in diff["slices"]:
                    diff["slices"].append(name)
    # stop vectors (align by index keys stored in JSON order)
    b_si, c_si = b_info.get("stop_indices") or [], c_info.get("stop_indices") or []
    if b_si or c_si:
        b_sv = np.asarray(base_npz[f"stop_vec_{key}"], dtype=np.int8)
        c_sv = np.asarray(cur_npz[f"stop_vec_{key}"], dtype=np.int8)
        if b_sv.shape != c_sv.shape or not np.array_equal(b_sv, c_sv):
            diff["stop_vec"] = {
                "shape_changed": b_sv.shape != c_sv.shape,
                "changed_rows": int(b_sv.shape[0]) if b_sv.shape != c_sv.shape else int(
                    np.any(b_sv != c_sv, axis=1).sum()
                ),
            }
            diff["slices"].append("stop_variants")
    b_sti, c_sti = b_info.get("start_indices") or [], c_info.get("start_indices") or []
    if b_sti or c_sti:
        b_stv = np.asarray(base_npz[f"start_vec_{key}"], dtype=np.int8)
        c_stv = np.asarray(cur_npz[f"start_vec_{key}"], dtype=np.int8)
        if b_stv.shape != c_stv.shape or not np.array_equal(b_stv, c_stv):
            diff["start_vec"] = {
                "shape_changed": b_stv.shape != c_stv.shape,
                "changed_rows": int(b_stv.shape[0]) if b_stv.shape != c_stv.shape else int(
                    np.any(b_stv != c_stv, axis=1).sum()
                ),
            }
            diff["slices"].append("start_variants")
    if not diff["slices"]:
        return None
    return diff


def diff_goldens(base: str | Path, current: str | Path) -> Dict[str, Any]:
    """Compare two golden snapshots; return changed fixtures/suras metadata."""
    b_json, b_npz = _resolve_pair(base)
    c_json, c_npz = _resolve_pair(current)
    b_meta, b_z = _load(b_json, b_npz)
    c_meta, c_z = _load(c_json, c_npz)
    keys = sorted(set(b_meta.get("fixtures") or {}) | set(c_meta.get("fixtures") or {}))
    changed_fixtures: Dict[str, Any] = {}
    for key in keys:
        d = _diff_fixture(b_meta, b_z, c_meta, c_z, key)
        if d is not None:
            changed_fixtures[key] = d
    b_suras = b_meta.get("sura_primary_sha256") or {}
    c_suras = c_meta.get("sura_primary_sha256") or {}
    changed_suras: List[int] = []
    for s in sorted(set(b_suras) | set(c_suras), key=lambda x: int(x)):
        if b_suras.get(s) != c_suras.get(s):
            changed_suras.append(int(s))
    return {
        "schema": "tajweed-hafs-golden-diff/1",
        "base": {"json": str(b_json), "version": b_meta.get("version")},
        "current": {"json": str(c_json), "version": c_meta.get("version")},
        "changed_fixtures": changed_fixtures,
        "changed_suras": changed_suras,
        "unchanged_fixtures": [k for k in keys if k not in changed_fixtures],
    }


def _item_matches_fixture(item: Dict[str, Any], key: str) -> bool:
    if key in (item.get("fixtures") or []):
        return True
    try:
        s, a = (int(x) for x in key.split("_"))
    except Exception:
        return False
    for unit in item.get("units") or []:
        if int(unit.get("sura", -1)) == s and int(unit.get("ayah", -1)) == a:
            return True
    return False


def _item_matches_sura(item: Dict[str, Any], sura: int) -> bool:
    if sura in (item.get("suras") or []):
        return True
    for unit in item.get("units") or []:
        if int(unit.get("sura", -1)) == sura:
            return True
    return False


def check_allowlist(report: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Attribute every diff to manifest items; report unexplained + stale."""
    items = [it for it in (manifest.get("items") or []) if isinstance(it, dict)]
    active_items = [
        it
        for it in items
        if it.get("status", "done") == "done"
        and it.get("golden_impact", "vector") != "none"
        and (it.get("vector_fields") or ["rules"])
    ]
    unexplained_fixtures: Dict[str, Any] = {}
    for key in report["changed_fixtures"]:
        if not any(_item_matches_fixture(it, key) for it in active_items):
            unexplained_fixtures[key] = "no manifest item declares this fixture"
    unexplained_suras: List[int] = []
    for s in report["changed_suras"]:
        if not any(_item_matches_sura(it, s) for it in active_items):
            unexplained_suras.append(int(s))
    stale_items: List[Dict[str, Any]] = []
    for it in active_items:
        touched = False
        for key in report["changed_fixtures"]:
            if _item_matches_fixture(it, key):
                touched = True
                break
        if not touched:
            for s in report["changed_suras"]:
                if _item_matches_sura(it, s):
                    touched = True
                    break
        if not touched:
            stale_items.append({"item": it.get("item"), "reason": "no changed fixture or sura"})
    return {
        "ok": not unexplained_fixtures and not unexplained_suras and not stale_items,
        "unexplained_fixtures": unexplained_fixtures,
        "unexplained_suras": unexplained_suras,
        "stale_items": stale_items,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Diff legacy Hafs goldens")
    parser.add_argument("--base", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--allowlist", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = diff_goldens(args.base, args.current)
    if args.allowlist:
        manifest = json.loads(Path(args.allowlist).read_text(encoding="utf-8"))
        report["allowlist"] = check_allowlist(report, manifest)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"changed fixtures: {len(report['changed_fixtures'])} "
            f"({', '.join(sorted(report['changed_fixtures'], key=lambda k: tuple(map(int, k.split('_')))))})"
        )
        print(f"changed suras: {len(report['changed_suras'])}")
        al = report.get("allowlist")
        if al is not None:
            print(f"allowlist ok: {al['ok']}")
            for k, v in al["unexplained_fixtures"].items():
                print(f"  UNEXPLAINED fixture {k}: {v}")
            for s in al["unexplained_suras"]:
                print(f"  UNEXPLAINED sura {s}")
            for it in al["stale_items"]:
                print(f"  STALE item {it['item']}: {it['reason']}")
    al = report.get("allowlist")
    return 0 if (al is None or al["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
