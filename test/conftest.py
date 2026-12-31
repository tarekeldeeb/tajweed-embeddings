"""Shared pytest fixtures for tajweed embedder tests."""
import gzip
from pathlib import Path

import pytest
from tajweed_embeddings.embedder.tajweed_embedder import TajweedEmbedder

_PKG_DATA = Path(__file__).resolve().parents[1] / "src" / "tajweed_embeddings" / "data"


@pytest.fixture(scope="session", autouse=True)
def _ensure_hafs_plain_data():
    """Materialize gitignored plain Hafs files from committed gz packs if missing.

    Existing workspace plain files are left untouched. Writes target only the
    package data directory and happen only when a file is absent (fresh clone).
    """
    hafs_dir = _PKG_DATA / "hafs"
    for plain_name, gz_name in (
        ("quran.json", "quran.json.gz"),
        ("tajweed.rules.json", "tajweed.rules.json.gz"),
    ):
        plain = _PKG_DATA / plain_name
        gz = hafs_dir / gz_name
        if not plain.exists() and gz.exists():
            plain.write_bytes(gzip.decompress(gz.read_bytes()))
    version = _PKG_DATA / "tajweed.rules.version"
    if not version.exists():
        version.write_text("wasl-4", encoding="utf-8")
    yield


@pytest.fixture
def emb():
    """Return a fresh TajweedEmbedder instance."""
    return TajweedEmbedder()


@pytest.fixture
def emb_riwayah():
    """Factory fixture: build an embedder for a riwayah (and optional data_dir)."""
    def _make(riwayah="hafs", data_dir=None):
        return TajweedEmbedder(riwayah=riwayah, data_dir=data_dir)
    return _make
