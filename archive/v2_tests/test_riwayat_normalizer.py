"""D-09/D-12/D-13 normalizer and QD1 canonicalizer tests."""
import json
from pathlib import Path

import pytest

from tajweed_embeddings.riwayat.data import PackStore
from tajweed_embeddings.riwayat.normalize import (
    CANONICAL_ALLOWED,
    CANONICAL_LETTERS,
    FORBIDDEN_IN_CANONICAL,
    normalize_qd1_text,
    qd1_skeleton,
    has_qd1_placeholder,
)

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "test" / "fixtures"


def test_raw_samples_match_built_packs():
    doc = json.loads((FIX / "riwayat_raw_samples.json").read_text(encoding="utf-8"))
    assert doc["normalization_version"] == "riwayat-norm-2"
    assert set(doc["packs"]) == {"warsh", "bazzi", "duri_abu_amr", "qalun", "qunbul", "shubah", "susi"}
    for rid, samples in doc["packs"].items():
        store = PackStore(rid)
        for hafs_ref, sample in samples.items():
            s, a = (int(x) for x in hafs_ref.split(":"))
            local = sample["local_ayah"]
            assert local in store.riwayah_ayahs_for_hafs(s, a)
            text = store.get_ayah_text(s, local)
            assert text.strip() == sample["normalized"].strip(), (rid, hafs_ref)
            hints = store.get_hints(s, local)
            assert (hints or {}) == (sample.get("hints") or {}), (rid, hafs_ref)
            assert not any(ch in text for ch in FORBIDDEN_IN_CANONICAL)
            assert all(ch in CANONICAL_ALLOWED for ch in text), (rid, hafs_ref)


def test_all_pack_charset_zero_unknowns():
    for rid in ("warsh", "qalun", "bazzi", "qunbul", "duri_abu_amr", "susi", "shubah"):
        store = PackStore(rid)
        pack = store.pack
        assert pack["normalization_version"] == "riwayat-norm-2"
        for sk, sdata in pack["surahs"].items():
            for ak, ad in sdata["ayahs"].items():
                text = ad["text"]
                assert all(ch in CANONICAL_ALLOWED for ch in text), (rid, sk, ak)
                assert not any(ch in text for ch in FORBIDDEN_IN_CANONICAL)
                hints = ad.get("hints", {})
                n_letters = sum(1 for ch in text if ch in CANONICAL_LETTERS)
                assert n_letters > 0
                def _check_idx(ii: int, where: str) -> None:
                    assert 0 <= int(ii) < n_letters, (rid, sk, ak, where, ii, n_letters)
                for k, v in hints.items():
                    if k in ("taqlil", "imala", "small_seen"):
                        for idx in v:
                            ii = idx if isinstance(idx, int) else idx.get("letter")
                            _check_idx(ii, k)
                    elif k == "idgham_kabeer_restore":
                        for h in v:
                            _check_idx(h["letter"], k)
                    elif k == "two_hamza":
                        for h in v:
                            if h.get("first") is not None:
                                _check_idx(h["first"], k)
                            if h.get("second") is not None:
                                _check_idx(h["second"], k)
                            if h.get("carrier") is not None:
                                _check_idx(h["carrier"], k)
                for h in hints.get("hamza_ibdal", []):
                    _check_idx(h["letter"], "hamza_ibdal")
                for h in hints.get("naql", []):
                    _check_idx(h["acceptor"], "naql.acceptor")
                    _check_idx(h["hamza"], "naql.hamza")


def test_qd1_samples_canonicalize():
    doc = json.loads((FIX / "qd1_samples.json").read_text(encoding="utf-8"))
    assert doc["not_full_snapshot"] is True
    assert doc["samples"]
    for sample in doc["samples"]:
        s, a = sample["surah"], sample["ayah_kufi"]
        assert qd1_skeleton(sample["hafs_text"])
        for reading in sample["readings"]:
            text_ar = reading["text_ar"]
            if has_qd1_placeholder(text_ar):
                continue
            normalized = normalize_qd1_text(text_ar, s, a)
            assert normalized
            assert all(ch in CANONICAL_ALLOWED for ch in normalized)
            assert qd1_skeleton(normalized)


def test_placeholder_and_known_qd1_tokens():
    assert has_qd1_placeholder("…") is True
    assert has_qd1_placeholder("—") is True
    assert has_qd1_placeholder("مَـٰلِكِ") is False
    assert has_qd1_placeholder("...") is False
    assert has_qd1_placeholder(" placeholder ") is False
    assert normalize_qd1_text("مَـٰلِكِ") == "مَٰلِكِ"
    assert normalize_qd1_text("مَلِكِ") == "مَلِكِ"
    assert normalize_qd1_text("يُضَٰعَفْ") == "يُضَٰعَفْ"
    assert qd1_skeleton("مَـٰلِكِ") == qd1_skeleton("مَٰلِكِ")
