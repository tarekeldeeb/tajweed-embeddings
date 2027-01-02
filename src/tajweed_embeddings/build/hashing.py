"""Deterministic hashing, canonical JSON and gzip helpers (build-time only)."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple


def canonical_json(obj: Any) -> bytes:
    """Canonical JSON bytes: sorted keys, compact separators, UTF-8."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj))


def deterministic_gzip(data: bytes, *, compresslevel: int = 9) -> bytes:
    """Gzip bytes with mtime=0 and no embedded filename (byte-deterministic)."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=compresslevel) as gz:
        gz.write(data)
    return buf.getvalue()


def gz_json_bytes(obj: Any, *, compresslevel: int = 9) -> bytes:
    return deterministic_gzip(canonical_json(obj), compresslevel=compresslevel)


def write_gz_json(path: str | Path, obj: Any) -> bytes:
    """Write deterministic gzipped canonical JSON; return the bytes written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = gz_json_bytes(obj)
    p.write_bytes(data)
    return data


def read_gz_json(path: str | Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def write_canonical_json(path: str | Path, obj: Any, *, newline: bool = True) -> bytes:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json(obj)
    if newline:
        data = data + b"\n"
    p.write_bytes(data)
    return data


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def file_digest(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    data = p.read_bytes()
    return {"sha256": sha256_bytes(data), "bytes": len(data)}


def canonical_gzip_sha(obj: Any) -> str:
    return sha256_bytes(gz_json_bytes(obj))


def aggregate_digest(entries: Mapping[str, Any]) -> str:
    """Deterministic aggregate digest over ``{name: sha256}`` entries."""
    return canonical_sha256(
        {str(k): (v.get("sha256") if isinstance(v, Mapping) else v) for k, v in entries.items()}
    )


__all__ = [
    "canonical_json",
    "sha256_bytes",
    "sha256_text",
    "sha256_file",
    "canonical_sha256",
    "deterministic_gzip",
    "gz_json_bytes",
    "write_gz_json",
    "read_gz_json",
    "write_canonical_json",
    "read_json",
    "file_digest",
    "canonical_gzip_sha",
    "aggregate_digest",
]
