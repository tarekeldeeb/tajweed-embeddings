#!/usr/bin/env python3
"""Build (or `--check`) the 7 v3 non-Hafs full text packs.

Outputs ``src/tajweed_embeddings/data/engine/text/<id>.json.gz`` from the
committed v2.3 pack inputs under ``data/riwayat/packs/``.

Usage:
  python scripts/build_v3_packs.py
  python scripts/build_v3_packs.py --check
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.build.packs import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
