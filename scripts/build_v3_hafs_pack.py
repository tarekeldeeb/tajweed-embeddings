#!/usr/bin/env python3
"""Build (or `--check`) the v3 Hafs effective-text pack.

Outputs ``src/tajweed_embeddings/data/engine/text/hafs.json.gz`` from the pinned
v2 Hafs Quran source (``data/quran.json`` or ``data/hafs/quran.json.gz``).

Usage:
  python scripts/build_v3_hafs_pack.py
  python scripts/build_v3_hafs_pack.py --check
  python scripts/build_v3_hafs_pack.py --json
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.build.hafs_pack import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
