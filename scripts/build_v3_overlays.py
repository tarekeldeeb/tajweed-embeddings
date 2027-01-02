#!/usr/bin/env python3
"""Build (or `--check`) the 12 v3 overlay source/compiled documents.

Outputs:
  * ``rules/overlays/<id>.yaml`` (with ``--write-sources``) from the committed
    v2.3 overlay inputs under ``data/riwayat/overlays/``;
  * ``src/tajweed_embeddings/data/engine/overlays/<id>.json.gz`` compiled and
    validated on the Hafs v3 effective text.

Usage:
  python scripts/build_v3_overlays.py --write-sources
  python scripts/build_v3_overlays.py --check
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.build.overlays import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
