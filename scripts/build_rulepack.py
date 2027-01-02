#!/usr/bin/env python3
"""Build / verify the v3 rulepack.

Usage:
    python scripts/build_rulepack.py            # compile -> src/tajweed_embeddings/data/engine
    python scripts/build_rulepack.py --check    # deterministic compile + lock check
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.dsl.compiler import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
