#!/usr/bin/env python3
"""Capture the v2.3.1 extended baseline snapshot for v3 parity diffing.

Contract: docs/architecture.md §6.5, §8.2, §9.1.
Writes only under ``test/golden/v2_3_1_extended/`` (system-tester owned).

Snapshot layout
---------------
``manifest.json``
    schema ``tajweed-v2-3-1-snapshot/1``; version, layout metadata, canary
    list, source data hashes, captured file hashes, git provenance, and the
    Hafs-auxiliary consistency check against the immutable v2.2.1 golden.
``profiles/<id>.json.gz`` (19 non-Hafs riwayat)
    per-sura primary/stop/start sha256, per-slice sha256 (letters/haraka/
    pause/sifat/rules), per-rule counts (primary/stop/start), canary ayah
    metadata (words, variant indices, optional faces, rule metadata, text).
``profiles/<id>.npz``
    exact int8 primary/stop/start vectors for the canary ayat.
``hafs/hafs.json.gz`` + ``hafs/hafs.npz``
    auxiliary rich baseline of v2.3.1 Hafs (86-dim legacy layout). The v2.3.1
    Hafs output is bit-identical to the immutable v2.2.1 golden; this capture
    verifies that against ``test/golden/hafs_golden.{json,npz}`` and records
    per-sura rule counts/slices that the golden JSON alone does not carry, so
    ``diff_v2_v3.py`` can attribute Hafs v3-vs-v2 differences to rules.

The hash byte format is defined in ``scripts/sweep_v3.py::HASH_SPEC`` and is
shared with the v3 sweep / diff scripts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import sweep_v3 as sv  # noqa: E402

DEFAULT_OUT = ROOT / "test" / "golden" / "v2_3_1_extended"
SNAPSHOT_SCHEMA = "tajweed-v2-3-1-snapshot/1"

PAYLOAD_DATA_DIR = ROOT / "src" / "tajweed_embeddings" / "data"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _normalize_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize_jsonable(v) for v in obj)
    return obj


def _dump_gz_json(obj: Any) -> bytes:
    raw = json.dumps(
        _normalize_jsonable(obj),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return gzip.compress(raw, compresslevel=9, mtime=0)


def save_npz_deterministic(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    """Write a deterministic .npz (fixed zip timestamp, sorted keys)."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, np.ascontiguousarray(arrays[key], dtype=np.int8), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def _git_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        info["branch"] = subprocess.run(
            ["git", "-C", str(ROOT), "branch", "--show-current"],
            capture_output=True, text=True, check=False, timeout=10,
        ).stdout.strip()
        info["commit"] = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False, timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=False, timeout=10,
        ).stdout.strip()
        info["working_tree_dirty"] = bool(status)
    except Exception as exc:  # pragma: no cover
        info["error"] = repr(exc)
    return info


def _source_hashes() -> Dict[str, str]:
    """Hashes of v2 build inputs the snapshot was captured from."""
    out: Dict[str, str] = {}
    files: List[Path] = []
    riwayat = PAYLOAD_DATA_DIR / "riwayat"
    if riwayat.exists():
        files.extend(sorted(riwayat.rglob("*.json")))
        files.extend(sorted(riwayat.rglob("*.json.gz")))
        files.extend(sorted(riwayat.rglob("*.md")))
    for name in ("sifat.json", "quran.json", "tajweed.rules.json"):
        p = PAYLOAD_DATA_DIR / name
        if p.exists():
            files.append(p)
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        out[rel] = _sha256_file(p)
    return out


def _optional_faces_for(emb: Any, result: Any, sura: int, ayah: int) -> Dict[str, Any]:
    faces = getattr(result, "optional_faces", None)
    if not faces:
        method = getattr(emb, "optional_faces", None)
        if callable(method):
            rid = getattr(emb, "riwayah", None)
            for args in ((sura, ayah), (rid, sura, ayah)):
                if args[0] is None:
                    continue
                try:
                    faces = method(*args)
                except Exception:
                    faces = {}
                if faces:
                    break
    return _normalize_jsonable(faces or {})


def capture_profile(
    emb: Any,
    profile: str,
    canaries: Sequence[Tuple[int, int]],
    *,
    include_text: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Capture per-sura hashes/counts + canary vectors for one embedder."""
    layout = sv.layout_from_embedder(emb)
    dim = int(layout["embedding_dim"])
    n_rules = int(layout["n_rules"])
    rule_names = list(layout["rule_names"])
    canary_set = {(int(s), int(a)) for s, a in canaries}

    sura_map = sv.iter_profile_ayats(emb)
    suras_out: Dict[str, Any] = {}
    canary_meta: Dict[str, Any] = {}
    canary_arrays: Dict[str, np.ndarray] = {}

    total_ayahs = 0
    total_vectors = 0
    total_words = 0
    total_stop = 0
    total_start = 0
    totals_primary = np.zeros(n_rules, dtype=np.int64)
    totals_stop = np.zeros(n_rules, dtype=np.int64)
    totals_start = np.zeros(n_rules, dtype=np.int64)
    t_all = time.perf_counter()

    for sura, ayats in sura_map:
        chunks: List[np.ndarray] = []
        sura_counts_primary = np.zeros(n_rules, dtype=np.int64)
        sura_counts_stop = np.zeros(n_rules, dtype=np.int64)
        sura_counts_start = np.zeros(n_rules, dtype=np.int64)
        stop_hasher = hashlib.sha256()
        start_hasher = hashlib.sha256()
        s_vectors = 0
        s_words = 0
        s_stop = 0
        s_start = 0
        for ayah in ayats:
            result = emb.text_to_embedding(sura, ayah)
            _, arr8 = sv.extract_primary_array(result, dim)
            n = arr8.shape[0]
            words = [[int(a), int(b)] for a, b in getattr(result, "words", [])]
            stop_idx, stop_arr = sv.variants_to_arrays(
                getattr(result, "stop_variants", {}) or {}, dim
            )
            start_idx, start_arr = sv.variants_to_arrays(
                getattr(result, "start_variants", {}) or {}, dim
            )
            chunks.append(arr8)
            sv.add_rule_counts(sura_counts_primary, arr8, layout)
            sv.add_rule_counts(sura_counts_stop, stop_arr, layout)
            sv.add_rule_counts(sura_counts_start, start_arr, layout)
            sv.update_variant_hash(stop_hasher, stop_idx, stop_arr)
            sv.update_variant_hash(start_hasher, start_idx, start_arr)
            s_vectors += n
            s_words += len(words)
            s_stop += len(stop_idx)
            s_start += len(start_idx)

            key = f"{sura}_{ayah}"
            if (sura, ayah) in canary_set:
                meta: Dict[str, Any] = {
                    "exists": True,
                    "n_vectors": n,
                    "words": words,
                    "stop_indices": stop_idx,
                    "start_indices": start_idx,
                    "optional_faces": _optional_faces_for(emb, result, sura, ayah),
                    "rule_metadata": _normalize_jsonable(
                        getattr(result, "rule_metadata", {}) or {}
                    ),
                }
                if include_text:
                    try:
                        meta["text"] = emb.get_text(sura, ayah)
                    except Exception:
                        meta["text"] = None
                canary_meta[key] = meta
                canary_arrays[f"primary_{key}"] = arr8
                canary_arrays[f"stop_vec_{key}"] = stop_arr
                canary_arrays[f"start_vec_{key}"] = start_arr

        if chunks:
            sura_arr = np.concatenate(chunks, axis=0)
        else:
            sura_arr = np.zeros((0, dim), dtype=np.int8)
        sura_meta = {
            "ayahs": len(ayats),
            "vectors": s_vectors,
            "words": s_words,
            "stop_vectors": s_stop,
            "start_vectors": s_start,
            "primary_sha256": sv.sha256_primary(sura_arr),
            "slice_sha256": sv.slice_sha256(sura_arr, layout),
            "stop_sha256": stop_hasher.hexdigest(),
            "start_sha256": start_hasher.hexdigest(),
            "rule_counts_primary": sv.counts_to_dict(sura_counts_primary, rule_names),
            "rule_counts_stop": sv.counts_to_dict(sura_counts_stop, rule_names),
            "rule_counts_start": sv.counts_to_dict(sura_counts_start, rule_names),
        }
        suras_out[str(sura)] = sura_meta
        total_ayahs += len(ayats)
        total_vectors += s_vectors
        total_words += s_words
        total_stop += s_stop
        total_start += s_start
        totals_primary += sura_counts_primary
        totals_stop += sura_counts_stop
        totals_start += sura_counts_start

    # Mark canaries that do not exist locally on this profile.
    for s, a in canaries:
        key = f"{s}_{a}"
        if key not in canary_meta:
            canary_meta[key] = {"exists": False}

    elapsed = time.perf_counter() - t_all
    profile_doc = {
        "profile": profile,
        "layout": layout,
        "supported_rules": list(
            (getattr(emb, "riwayah_info", {}) or {}).get("supported_rules", [])
        ),
        "ayahs": total_ayahs,
        "vectors": total_vectors,
        "words": total_words,
        "stop_vectors": total_stop,
        "start_vectors": total_start,
        "rule_counts_primary": sv.counts_to_dict(totals_primary, rule_names),
        "rule_counts_stop": sv.counts_to_dict(totals_stop, rule_names),
        "rule_counts_start": sv.counts_to_dict(totals_start, rule_names),
        "signature": sv.corpus_signature(
            {k: v["primary_sha256"] for k, v in suras_out.items()}
        ),
        "suras": suras_out,
        "canaries": canary_meta,
        "capture_seconds": round(elapsed, 3),
    }
    return profile_doc, canary_arrays


def check_hafs_against_golden(
    hafs_doc: Dict[str, Any],
    hafs_arrays: Dict[str, np.ndarray],
    golden_dir: Path,
) -> Dict[str, Any]:
    """Verify captured v2.3.1 Hafs matches the immutable v2.2.1 golden."""
    json_path = golden_dir / "hafs_golden.json"
    npz_path = golden_dir / "hafs_golden.npz"
    result: Dict[str, Any] = {
        "golden_dir": str(golden_dir.relative_to(ROOT)) if golden_dir.is_relative_to(ROOT) else str(golden_dir),
        "checked": False,
        "fixtures_match": None,
        "sura_hashes_match": None,
        "layout_match": None,
        "mismatches": [],
    }
    if not json_path.exists() or not npz_path.exists():
        result["note"] = "golden files absent; check skipped"
        return result
    golden = json.loads(json_path.read_text(encoding="utf-8"))
    gnpz = np.load(npz_path)
    layout = hafs_doc["layout"]
    result["layout_match"] = (
        int(golden.get("embedding_dim", -1)) == int(layout["embedding_dim"]) == 86
        and int(golden.get("n_rules", -1)) == int(layout["n_rules"]) == 23
        and list(golden.get("rule_names", [])) == list(layout["rule_names"])
    )
    mismatches: List[str] = []
    fixtures = golden.get("fixtures", {})
    for key, meta in fixtures.items():
        cmeta = hafs_doc["canaries"].get(key, {})
        if not cmeta.get("exists"):
            mismatches.append(f"fixture {key}: missing in capture")
            continue
        if list(cmeta.get("words", [])) != [list(w) for w in meta.get("words", [])]:
            mismatches.append(f"fixture {key}: words differ")
        if list(cmeta.get("stop_indices", [])) != list(meta.get("stop_indices", [])):
            mismatches.append(f"fixture {key}: stop_indices differ")
        if list(cmeta.get("start_indices", [])) != list(meta.get("start_indices", [])):
            mismatches.append(f"fixture {key}: start_indices differ")
        primary = hafs_arrays.get(f"primary_{key}")
        stop_vec = hafs_arrays.get(f"stop_vec_{key}")
        start_vec = hafs_arrays.get(f"start_vec_{key}")
        if primary is None or not np.array_equal(primary, np.asarray(gnpz[f"primary_{key}"], dtype=np.int8)):
            mismatches.append(f"fixture {key}: primary vectors differ")
        if stop_vec is None or not np.array_equal(stop_vec, np.asarray(gnpz[f"stop_vec_{key}"], dtype=np.int8)):
            mismatches.append(f"fixture {key}: stop vectors differ")
        if start_vec is None or not np.array_equal(start_vec, np.asarray(gnpz[f"start_vec_{key}"], dtype=np.int8)):
            mismatches.append(f"fixture {key}: start vectors differ")
    sura_mismatch = 0
    for sura, expected in golden.get("sura_primary_sha256", {}).items():
        got = hafs_doc["suras"].get(str(sura), {}).get("primary_sha256")
        if got != expected:
            sura_mismatch += 1
            if len(mismatches) < 40:
                mismatches.append(f"sura {sura}: primary sha256 mismatch")
    result.update(
        {
            "checked": True,
            "golden_version": golden.get("version"),
            "golden_json_sha256": _sha256_file(json_path),
            "golden_npz_sha256": _sha256_file(npz_path),
            "fixtures_match": not any(m.startswith("fixture ") for m in mismatches),
            "sura_hashes_match": sura_mismatch == 0,
            "mismatches": mismatches[:50],
            "sura_mismatch_count": sura_mismatch,
        }
    )
    return result


def _write_profile(
    out_dir: Path,
    subdir: str,
    profile: str,
    doc: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
) -> Tuple[Path, Path]:
    d = out_dir / subdir
    d.mkdir(parents=True, exist_ok=True)
    json_path = d / f"{profile}.json.gz"
    npz_path = d / f"{profile}.npz"
    json_path.write_bytes(_dump_gz_json(doc))
    save_npz_deterministic(npz_path, arrays)
    return json_path, npz_path


def capture_snapshot(
    out_dir: Path = DEFAULT_OUT,
    *,
    update: bool = False,
    include_hafs: bool = True,
    golden_dir: Optional[Path] = None,
    canaries: Sequence[Tuple[int, int]] = sv.CANARY_AYAT,
) -> Tuple[int, Dict[str, Any]]:
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not update:
        print(
            f"Snapshot already exists at {out_dir}; use --update to overwrite.",
            file=sys.stderr,
        )
        return 1, {"status": "EXISTS", "path": str(out_dir)}

    from tajweed_embeddings import TajweedEmbedder
    from tajweed_embeddings.riwayat.registry import available_riwayat

    # Guard: this script captures the v2.3.1 baseline; refuse to overwrite it
    # with v3 (or any other) output if run on a later checkout.
    probe = TajweedEmbedder("warsh")
    if getattr(probe, "layout_version", None) != sv.LAYOUT_VERSION_EXTENDED:
        print(
            "error: capture_v23_snapshot.py must run on the v2.3.1 baseline "
            f"(warsh layout_version={getattr(probe, 'layout_version', None)!r}, "
            f"expected {sv.LAYOUT_VERSION_EXTENDED!r}); refusing to write snapshot",
            file=sys.stderr,
        )
        return 1, {"status": "WRONG_BASELINE"}
    probe_hafs = TajweedEmbedder("hafs")
    if getattr(probe_hafs, "layout_version", None) != sv.LAYOUT_VERSION_LEGACY:
        print(
            "error: capture_v23_snapshot.py expects legacy Hafs layout "
            f"{sv.LAYOUT_VERSION_LEGACY!r}, got {getattr(probe_hafs, 'layout_version', None)!r}",
            file=sys.stderr,
        )
        return 1, {"status": "WRONG_BASELINE"}

    all_ids = list(available_riwayat())
    extended_ids = [r for r in all_ids if r != "hafs"]

    files: Dict[str, str] = {}
    profile_summaries: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    first_layout = None
    for rid in extended_ids:
        emb = TajweedEmbedder(rid)
        if first_layout is None:
            first_layout = sv.layout_from_embedder(emb)
        doc, arrays = capture_profile(emb, rid, canaries)
        json_path, npz_path = _write_profile(out_dir, "profiles", rid, doc, arrays)
        files[json_path.relative_to(out_dir).as_posix()] = _sha256_file(json_path)
        files[npz_path.relative_to(out_dir).as_posix()] = _sha256_file(npz_path)
        profile_summaries.append(
            {
                "profile": rid,
                "ayahs": doc["ayahs"],
                "vectors": doc["vectors"],
                "stop_vectors": doc["stop_vectors"],
                "start_vectors": doc["start_vectors"],
                "signature": doc["signature"],
                "seconds": doc["capture_seconds"],
            }
        )
        print(
            f"captured {rid}: ayahs={doc['ayahs']} vectors={doc['vectors']} "
            f"stop={doc['stop_vectors']} start={doc['start_vectors']} "
            f"({doc['capture_seconds']:.1f}s)",
            flush=True,
        )

    hafs_check: Dict[str, Any] = {"present": False}
    hafs_layout = None
    if include_hafs:
        emb = TajweedEmbedder("hafs")
        hafs_layout = sv.layout_from_embedder(emb)
        hdoc, harrays = capture_profile(emb, "hafs", canaries)
        json_path, npz_path = _write_profile(out_dir, "hafs", "hafs", hdoc, harrays)
        files[json_path.relative_to(out_dir).as_posix()] = _sha256_file(json_path)
        files[npz_path.relative_to(out_dir).as_posix()] = _sha256_file(npz_path)
        gdir = golden_dir if golden_dir is not None else ROOT / "test" / "golden"
        hafs_check = check_hafs_against_golden(hdoc, harrays, gdir)
        hafs_check["present"] = True
        hafs_check["ayahs"] = hdoc["ayahs"]
        hafs_check["vectors"] = hdoc["vectors"]
        hafs_check["signature"] = hdoc["signature"]
        print(
            f"captured hafs(aux): ayahs={hdoc['ayahs']} vectors={hdoc['vectors']} "
            f"golden_checked={hafs_check.get('checked')} "
            f"fixtures_match={hafs_check.get('fixtures_match')} "
            f"sura_hashes_match={hafs_check.get('sura_hashes_match')}",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    manifest = {
        "schema": SNAPSHOT_SCHEMA,
        "version": "2.3.1",
        "description": (
            "v2.3.1 extended-19 baseline snapshot (per-sura primary/stop/start "
            "hashes, slice hashes, rule counts, canary vectors) + rich Hafs "
            "v2.3.1 auxiliary verified against immutable v2.2.1 golden."
        ),
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_kind": "working-tree v2.3.0 + uncommitted v2.3.1 changes",
        "git": _git_info(),
        "package_version": _package_version(),
        "layout_extended": first_layout,
        "layout_hafs": hafs_layout,
        "canaries": [f"{s}_{a}" for s, a in canaries],
        "hash_spec": sv.HASH_SPEC,
        "profiles": extended_ids,
        "hafs_auxiliary": "hafs" if include_hafs else None,
        "hafs_golden_check": hafs_check,
        "source_hashes": _source_hashes(),
        "files": files,
        "totals": {
            "profiles": len(extended_ids),
            "ayahs": sum(p["ayahs"] for p in profile_summaries),
            "vectors": sum(p["vectors"] for p in profile_summaries),
            "capture_seconds": round(elapsed, 2),
        },
        "profile_summaries": profile_summaries,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["_manifest_sha256"] = _sha256_file(manifest_path)
    failed = (
        hafs_check.get("checked")
        and not (
            hafs_check.get("fixtures_match")
            and hafs_check.get("sura_hashes_match")
            and hafs_check.get("layout_match")
        )
    )
    status = "FAIL" if failed else "PASS"
    manifest["status"] = status
    print(
        f"snapshot {status}: {out_dir} "
        f"profiles={len(extended_ids)} ayahs={manifest['totals']['ayahs']} "
        f"vectors={manifest['totals']['vectors']} ({elapsed:.1f}s)"
    )
    return (1 if failed else 0), manifest


def _package_version() -> str:
    try:
        import tajweed_embeddings

        return str(getattr(tajweed_embeddings, "__version__", ""))
    except Exception:
        return ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"output directory (default: {DEFAULT_OUT.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--update", action="store_true", help="overwrite an existing snapshot"
    )
    parser.add_argument(
        "--skip-hafs",
        action="store_true",
        help="do not capture the Hafs auxiliary baseline",
    )
    parser.add_argument(
        "--golden-dir",
        default=None,
        help="directory holding hafs_golden.{json,npz} for the consistency check",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    golden_dir = Path(args.golden_dir).resolve() if args.golden_dir else None
    rc, _ = capture_snapshot(
        out_dir,
        update=args.update,
        include_hafs=not args.skip_hafs,
        golden_dir=golden_dir,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
