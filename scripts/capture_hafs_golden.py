#!/usr/bin/env python3
"""Capture bit-exact Hafs golden snapshots from the legacy v2.2.1 embedder.

Run this on unmodified v2.2.1 code (plain generated data files present):

    .venv/bin/python scripts/capture_hafs_golden.py

It writes ``test/golden/hafs_golden.npz`` and ``test/golden/hafs_golden.json``.
Re-running is only allowed with ``--update`` (for reviewed intentional changes;
the Hafs legacy layout is frozen, so this should never be needed).

The .npz stores int8 arrays (all embedding values are 0.0/1.0) for:
  - primary vectors, word ranges, stop_variants and start_variants for the
    fixture ayat listed below;
  - per-surah sha256 of the concatenated primary int8 vectors for all 114
    surahs (stored in the JSON manifest, computed from exact int8 bytes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.embedder.tajweed_embedder import TajweedEmbedder  # noqa: E402

FIXTURES = [
    (1, 1), (1, 4), (1, 7), (2, 2), (2, 3), (2, 5), (2, 6), (2, 9),
    (2, 13), (2, 14), (2, 124), (2, 125), (3, 75), (4, 35),
    (11, 41), (12, 11), (18, 1), (23, 1), (41, 44), (52, 37),
    (83, 14), (107, 4),
    (114, 1), (2, 77), (68, 1), (67, 3), (108, 2), (79, 41), (7, 44),
    (25, 69), (39, 7), (3, 81), (17, 72),
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_vectors(vectors) -> str:
    arr = np.asarray(vectors, dtype=np.int8)
    return _sha256_bytes(np.ascontiguousarray(arr).tobytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--golden-version", default="2.4.0")
    parser.add_argument("--base-reference", default="v2.2.1")
    parser.add_argument(
        "--change-manifest",
        default=None,
        help="path to docs/v3/v2_4_backport_manifest.json",
    )
    args = parser.parse_args()

    out_dir = ROOT / "test" / "golden"
    npz_path = out_dir / "hafs_golden.npz"
    json_path = out_dir / "hafs_golden.json"
    if npz_path.exists() and not args.update:
        print(f"Golden snapshot already exists at {npz_path}; use --update to overwrite.")
        return 1

    emb = TajweedEmbedder()
    data_dir = Path(__file__).resolve().parents[1] / "src" / "tajweed_embeddings" / "data"
    quran_sha = _sha256_bytes((data_dir / "quran.json").read_bytes())
    rules_sha = _sha256_bytes((data_dir / "tajweed.rules.json").read_bytes())

    arrays = {}
    fixtures_meta = {}
    for sura, ayah in FIXTURES:
        key = f"{sura}_{ayah}"
        result = emb.text_to_embedding(sura, ayah)
        primary = np.asarray(result, dtype=np.int8)
        if primary.ndim != 2:
            primary = primary.reshape(len(result), emb.embedding_dim)
        arrays[f"primary_{key}"] = primary
        entries = {
            "words": [list(w) for w in result.words],
            "stop_indices": sorted(result.stop_variants),
            "start_indices": sorted(result.start_variants),
        }
        if result.stop_variants:
            arrays[f"stop_vec_{key}"] = np.asarray(
                [result.stop_variants[i] for i in entries["stop_indices"]], dtype=np.int8
            )
        else:
            arrays[f"stop_vec_{key}"] = np.zeros((0, emb.embedding_dim), dtype=np.int8)
        if result.start_variants:
            arrays[f"start_vec_{key}"] = np.asarray(
                [result.start_variants[i] for i in entries["start_indices"]], dtype=np.int8
            )
        else:
            arrays[f"start_vec_{key}"] = np.zeros((0, emb.embedding_dim), dtype=np.int8)
        fixtures_meta[key] = entries

    # Full-corpus per-surah hashes (exact int8 primary vectors).
    sura_hashes = {}
    for sura in range(1, 115):
        result = emb.text_to_embedding(sura)
        primary = np.asarray(result, dtype=np.int8)
        if primary.ndim != 2:
            primary = primary.reshape(len(result), emb.embedding_dim)
        sura_hashes[str(sura)] = _sha256_vectors(primary)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)

    change_manifest_sha = None
    if args.change_manifest:
        manifest_path = Path(args.change_manifest)
        if not manifest_path.is_absolute():
            manifest_path = ROOT / manifest_path
        if manifest_path.exists():
            change_manifest_sha = _sha256_bytes(manifest_path.read_bytes())

    meta = {
        "description": (
            "Bit-exact golden snapshot of legacy Hafs (86-dim/23-rule) embedder"
        ),
        "version": args.golden_version,
        "base_reference": args.base_reference,
        "layout_version": "hafs-legacy-1",
        "embedding_dim": emb.embedding_dim,
        "n_letters": emb.n_letters,
        "n_harakat": emb.n_harakat,
        "n_pause": emb.n_pause,
        "n_sifat": emb.n_sifat,
        "n_rules": emb.n_rules,
        "idx_haraka_start": emb.idx_haraka_start,
        "idx_pause_start": emb.idx_pause_start,
        "idx_sifat_start": emb.idx_sifat_start,
        "idx_rule_start": emb.idx_rule_start,
        "letters": list(emb.letters),
        "rule_names": list(emb.rule_names),
        "plain_quran_sha256": quran_sha,
        "plain_rules_sha256": rules_sha,
        "fixtures": fixtures_meta,
        "sura_primary_sha256": sura_hashes,
        "npz_sha256": _sha256_bytes(npz_path.read_bytes()),
    }
    if change_manifest_sha is not None:
        meta["change_manifest_sha256"] = change_manifest_sha
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {npz_path} ({npz_path.stat().st_size} bytes) and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
