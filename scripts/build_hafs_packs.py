#!/usr/bin/env python3
"""Build deterministic compressed Hafs data packs and MANIFEST.json.

Reads the plain workspace files in ``src/tajweed_embeddings/data/``:
  quran.json, tajweed.rules.json, tajweed.rules.version

Writes:
  data/hafs/quran.json.gz
  data/hafs/tajweed.rules.json.gz
  data/hafs/MANIFEST.json

The plain files remain gitignored dev files. Compression is deterministic
(gzip level 9, mtime=0). ``--check`` rebuilds into a temporary directory and
compares bytes/manifest against the committed files.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "src" / "tajweed_embeddings" / "data"

EXPECTED_PLAIN_SHA256 = {
    "quran.json": "98986631e8072e79085d00398c36c251fc554798ede668b9e0110d55af1ed592",
    "tajweed.rules.json": "15c6ba7fe8298fe5ff91c772319aa1028b9da74de5a8fd7783c7171a5fed74af",
    "sifat.json": "aecbb5d22bc4658bc66b599db849b1bb632255be642a83880efaf15eae2933da",
}
EXPECTED_SULAHS = 114
EXPECTED_AYAHS = 6236
EXPECTED_RULE_ENTRIES = 6236
EXPECTED_ANNOTATIONS = 105075
VERSION = "wasl-4"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def build_into(src_dir: Path, out_dir: Path) -> dict:
    quran_path = src_dir / "quran.json"
    rules_path = src_dir / "tajweed.rules.json"
    version_path = src_dir / "tajweed.rules.version"
    for p in (quran_path, rules_path, version_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing plain Hafs data file: {p}")
    quran_bytes = quran_path.read_bytes()
    rules_bytes = rules_path.read_bytes()
    version = version_path.read_text(encoding="utf-8").strip()
    if version != VERSION:
        raise ValueError(f"Unexpected tahweed.rules.version: {version!r} (expected {VERSION!r})")
    quran_sha = _sha256(quran_bytes)
    rules_sha = _sha256(rules_bytes)
    if quran_sha != EXPECTED_PLAIN_SHA256["quran.json"]:
        raise ValueError(
            f"quran.json sha256 mismatch: {quran_sha} != {EXPECTED_PLAIN_SHA256['quran.json']}"
        )
    if rules_sha != EXPECTED_PLAIN_SHA256["tajweed.rules.json"]:
        raise ValueError(
            f"tajweed.rules.json sha256 mismatch: {rules_sha} != {EXPECTED_PLAIN_SHA256['tajweed.rules.json']}"
        )
    quran = json.loads(quran_bytes.decode("utf-8"))
    rules = json.loads(rules_bytes.decode("utf-8"))
    n_surahs = len(quran)
    n_ayahs = sum(len(v) for v in quran.values())
    n_entries = len(rules)
    n_annotations = sum(len(e.get("annotations", [])) for e in rules)
    if (n_surahs, n_ayahs, n_entries, n_annotations) != (
        EXPECTED_SULAHS,
        EXPECTED_AYAHS,
        EXPECTED_RULE_ENTRIES,
        EXPECTED_ANNOTATIONS,
    ):
        raise ValueError(
            "Hafs data counts mismatch: "
            f"{(n_surahs, n_ayahs, n_entries, n_annotations)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    qg = _gz(quran_bytes)
    rg = _gz(rules_bytes)
    (out_dir / "quran.json.gz").write_bytes(qg)
    (out_dir / "tajweed.rules.json.gz").write_bytes(rg)
    manifest = {
        "format": "tajweed-hafs-pack-1",
        "rules_data_version": VERSION,
        "quran": {
            "plain_sha256": quran_sha,
            "plain_bytes": len(quran_bytes),
            "gz_sha256": _sha256(qg),
            "gz_bytes": len(qg),
            "json_sha256": _sha256(quran_bytes),
        },
        "rules": {
            "plain_sha256": rules_sha,
            "plain_bytes": len(rules_bytes),
            "gz_sha256": _sha256(rg),
            "gz_bytes": len(rg),
            "json_sha256": _sha256(rules_bytes),
        },
        "counts": {
            "surahs": n_surahs,
            "ayahs": n_ayahs,
            "rule_entries": n_entries,
            "annotations": n_annotations,
        },
        "layout_version": "hafs-legacy-1",
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", default=str(DATA_DIR))
    parser.add_argument("--out-dir", default=str(DATA_DIR / "hafs"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    if args.check:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build_into(src_dir, tmp)
            for name in ("quran.json.gz", "tajweed.rules.json.gz", "MANIFEST.json"):
                committed = out_dir / name
                rebuilt = tmp / name
                if not committed.exists():
                    raise SystemExit(f"Missing committed Hafs pack file: {committed}")
                if committed.read_bytes() != rebuilt.read_bytes():
                    raise SystemExit(f"Mismatch rebuilding {name}")
        print("Hafs packs are up to date (deterministic rebuild matches).")
        return 0
    manifest = build_into(src_dir, out_dir)
    print(
        f"Wrote Hafs packs to {out_dir}: "
        f"quran.gz={manifest['quran']['gz_bytes']}B "
        f"rules.gz={manifest['rules']['gz_bytes']}B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
