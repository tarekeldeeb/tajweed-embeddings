"""Manifest aggregation for compiled v3 data (``tajweed-v3-manifest-1``)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..dsl.schema import (
    ENGINE_VERSION,
    HINTS_VERSION,
    LAYOUT_VERSION_V3,
    MANIFEST_SCHEMA_VERSION,
    NORMALIZATION_VERSION,
    PACKAGE_VERSION,
    PROFILE_VERSION,
    RULE_SET_VERSION,
    SCHEMA_VERSION,
    validate_document,
)
from .hashing import (
    aggregate_digest,
    canonical_json,
    file_digest,
    read_gz_json,
    read_json,
    sha256_bytes,
    write_canonical_json,
)

MANIFEST_FILENAME = "MANIFEST.json"


def _walk_data_files(data_dir: Path) -> List[str]:
    rels: List[str] = []
    if not data_dir.is_dir():
        return rels
    for path in sorted(data_dir.rglob("*")):
        if path.is_dir():
            continue
        if path.name == MANIFEST_FILENAME:
            continue
        rel = path.relative_to(data_dir).as_posix()
        rels.append(rel)
    return rels


def build_manifest(
    data_dir: str | Path,
    *,
    extra_counts: Optional[Mapping[str, Any]] = None,
    write: bool = True,
    overrides: Optional[Mapping[str, bytes]] = None,
) -> Dict[str, Any]:
    """Aggregate hashes/counts for every file under ``data_dir``.

    ``overrides`` maps relative paths to in-memory bytes that replace (or add)
    files on disk — used by ``--check`` dry runs before writing.
    """
    root = Path(data_dir)
    over = dict(overrides or {})
    files: Dict[str, Dict[str, Any]] = {}
    rels = set(_walk_data_files(root)) | set(over.keys())
    for rel in sorted(rels):
        if rel in over:
            data = over[rel]
            files[rel] = {"sha256": sha256_bytes(data), "bytes": len(data)}
        else:
            files[rel] = file_digest(root / rel)

    def _load_gz(rel: str) -> Any:
        if rel in over:
            import gzip as _gzip, io as _io, json as _json

            raw = _gzip.decompress(over[rel]).decode("utf-8")
            return _json.loads(raw)
        return read_gz_json(root / rel)

    rulepack_sha = ""
    rule_set_version = RULE_SET_VERSION
    provenance_digest = ""
    counts: Dict[str, Any] = {"rules": 0, "profiles": 0, "tables": 0, "stages": 0}
    if "rulepack.json.gz" in files:
        rp = _load_gz("rulepack.json.gz")
        rulepack_sha = str(rp.get("sha256", "")) or files["rulepack.json.gz"]["sha256"]
        rule_set_version = str(rp.get("rule_set_version", RULE_SET_VERSION))
        provenance_digest = str(rp.get("provenance_digest", ""))
        counts["rules"] = len(rp.get("rules") or [])
        counts["stages"] = len(rp.get("stages") or [])
    if "profiles.json.gz" in files:
        prof = _load_gz("profiles.json.gz")
        profs = prof.get("profiles", prof)
        counts["profiles"] = len(profs) if isinstance(profs, Mapping) else 0
    if "tables.json.gz" in files:
        tbl = _load_gz("tables.json.gz")
        tables = tbl.get("tables", tbl)
        counts["tables"] = len(tables) if isinstance(tables, Mapping) else 0
    if extra_counts:
        counts.update(dict(extra_counts))

    # data_sha256 aggregates every non-manifest file's sha256 (sorted).
    data_sha = aggregate_digest(files) if files else sha256_bytes(b"")

    manifest: Dict[str, Any] = {
        "schema": MANIFEST_SCHEMA_VERSION,
        "package_version": PACKAGE_VERSION,
        "engine_version": ENGINE_VERSION,
        "rule_set_version": rule_set_version,
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION_V3,
        "hints_version": HINTS_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "profile_version": PROFILE_VERSION,
        "files": files,
        "counts": counts,
        "rulepack_sha256": rulepack_sha,
        "provenance_digest": provenance_digest,
        "data_sha256": data_sha,
        "built_by": "tajweed_embeddings.dsl.compiler",
    }
    if write:
        write_canonical_json(root / MANIFEST_FILENAME, manifest)
    return manifest


def read_manifest(data_dir: str | Path) -> Dict[str, Any]:
    return read_json(Path(data_dir) / MANIFEST_FILENAME)


def verify_manifest(
    data_dir: str | Path,
    manifest: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Verify file sha256/byte counts and data_sha256 against the manifest."""
    root = Path(data_dir)
    man = dict(manifest) if manifest is not None else read_manifest(root)
    errors: List[str] = []
    files = man.get("files") or {}
    if not isinstance(files, Mapping):
        return ["manifest: files must be a mapping"]
    for rel, meta in sorted(files.items()):
        p = root / rel
        if not p.is_file():
            errors.append(f"manifest: missing file {rel}")
            continue
        digest = file_digest(p)
        if isinstance(meta, Mapping):
            if meta.get("sha256") and digest["sha256"] != meta["sha256"]:
                errors.append(
                    f"manifest: sha256 mismatch for {rel} (expected {meta['sha256']}, got {digest['sha256']})"
                )
            if meta.get("bytes") is not None and digest["bytes"] != meta["bytes"]:
                errors.append(
                    f"manifest: size mismatch for {rel} (expected {meta['bytes']}, got {digest['bytes']})"
                )
    # Detect files not listed in the manifest.
    listed = set(files.keys())
    present = set(_walk_data_files(root))
    for extra in sorted(present - listed):
        errors.append(f"manifest: untracked data file {extra}")
    data_sha = man.get("data_sha256")
    if data_sha:
        current = aggregate_digest(files)
        if current != data_sha:
            errors.append("manifest: data_sha256 does not match files table")
    schema_errors = validate_document(man, MANIFEST_SCHEMA_VERSION)
    if schema_errors:
        errors.extend(f"manifest schema: {e}" for e in schema_errors)
    return errors


def manifest_data_sha256(manifest: Mapping[str, Any]) -> str:
    return str(manifest.get("data_sha256", ""))


__all__ = [
    "MANIFEST_FILENAME",
    "build_manifest",
    "read_manifest",
    "verify_manifest",
    "manifest_data_sha256",
]
