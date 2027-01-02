"""Pytest configuration for the v3 unit-test suite.

The v3 implementation is developed in parallel with these tests, so modules are
gated cleanly (``pytest.skip`` with an explicit "blocked:" reason) whenever the
module or authored/compiled data does not exist yet.  Once the implementation
lands, the same tests run without changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make ``helpers`` importable regardless of pytest import mode.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


import pytest as _pytest
from tajweed_embeddings.embedder.tajweed_embedder import TajweedEmbedder as _TajweedEmbedder


@_pytest.fixture
def emb():
    """Return a fresh TajweedEmbedder instance (Hafs v3)."""
    return _TajweedEmbedder()


@_pytest.fixture
def emb_riwayah():
    """Factory fixture: build an embedder for a riwayah (and optional data_dir)."""
    def _make(riwayah="hafs", data_dir=None):
        return _TajweedEmbedder(riwayah=riwayah, data_dir=data_dir)
    return _make
