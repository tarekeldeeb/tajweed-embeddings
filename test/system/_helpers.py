"""Shared helpers for tajweed-embeddings v3 system tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import capture_v23_snapshot as cap  # noqa: E402
import diff_v2_v3 as dv  # noqa: E402
import sweep_v3 as sv  # noqa: E402
import verify_v3 as vv  # noqa: E402

SNAPSHOT_DIR = ROOT / "test" / "golden" / "v2_3_1_extended"
V3_GOLDEN_DIR = ROOT / "test" / "golden" / "engine"
V3_TRACE_DIR = V3_GOLDEN_DIR / "trace"
GOLDEN_DIR = ROOT / "test" / "golden"
ALLOWLIST_DIR = ROOT / "docs"
V2_2_1_COPY = ROOT / "test" / "golden" / "v2_2_1"


def v24_root() -> Path:
    """Locate the hafs-only (v2.4) worktree (env override or sibling checkout)."""
    env = os.environ.get("TAJWEED_V24_WORKTREE")
    if env:
        return Path(env).resolve()
    sibling = ROOT.parent / "tajweed-embeddings-hafs-only"
    if (sibling / "src" / "tajweed_embeddings").exists():
        return sibling
    return ROOT

CANONICAL_RIWAYAT = (
    "qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi", "hisham",
    "ibn_dhakwan", "shubah", "hafs", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz", "ruways",
    "rawh", "ishaq", "idris",
)
EXTENDED_RIWAYAT = tuple(r for r in CANONICAL_RIWAYAT if r != "hafs")
VECTOR_RULE_NAMES = sv.EXTENDED_RULE_NAMES


def v3_reasons() -> List[str]:
    return sv.v3_unavailable_reasons()


def v3_available() -> bool:
    return sv.v3_available()


needs_v3 = pytest.mark.skipif(
    not sv.v3_available(),
    reason="v3 surface unavailable (kernel/dsl/data/engine/CLI in progress)",
)


def require_v3() -> None:
    reasons = sv.v3_unavailable_reasons()
    if reasons:
        pytest.skip("v3 surface unavailable: " + "; ".join(reasons[:4]))


def run_cli(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "tajweed_embeddings.embedder.cli", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_script(script: str, *args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Vector decoding helpers
# ---------------------------------------------------------------------------


def flags_for(emb: Any, vec: np.ndarray) -> Set[str]:
    rs = int(emb.idx_rule_start)
    return {
        str(name)
        for j, name in enumerate(emb.rule_names)
        if float(vec[rs + j]) > 0.5
    }


def letter_for(emb: Any, vec: np.ndarray) -> str:
    ls = np.asarray(vec[: int(emb.n_letters)], dtype=float)
    idx = int(np.argmax(ls))
    i2l = getattr(emb, "index_to_letter", None)
    if isinstance(i2l, dict):
        return str(i2l[idx])
    if isinstance(i2l, (list, tuple)):
        return str(i2l[idx])
    return str(list(emb.letters)[idx])


def sifat_for(emb: Any, vec: np.ndarray) -> List[str]:
    ss = int(emb.idx_sifat_start)
    n = int(emb.n_sifat)
    dec = emb.sifat_embedder.decode(np.asarray(vec[ss : ss + n]))
    return [str(x) for x in dec]


def haraka_for(emb: Any, vec: np.ndarray) -> Any:
    hs = int(emb.idx_haraka_start)
    n = int(emb.n_harakat)
    sl = np.asarray(vec[hs : hs + n], dtype=float)
    if sl.sum() == 0:
        return None
    idx = int(np.argmax(sl))
    labels = getattr(emb, "harakat_state_labels", None)
    if labels is not None and idx < len(labels):
        return str(labels[idx])
    return idx


def pause_code(emb: Any, vec: np.ndarray) -> int:
    ps = int(emb.idx_pause_start)
    p = np.asarray(vec[ps : ps + 3], dtype=float)
    return int(round(p[0])) + 2 * int(round(p[1])) + 4 * int(round(p[2]))


def rows_of(emb: Any, result: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    words = list(getattr(result, "words", []) or [])

    def word_of(i: int) -> Optional[int]:
        for wi, pair in enumerate(words):
            if int(pair[0]) <= i <= int(pair[1]):
                return wi
        return None

    for i, v in enumerate(result):
        rows.append(
            {
                "idx": i,
                "letter": letter_for(emb, np.asarray(v)),
                "flags": flags_for(emb, np.asarray(v)),
                "haraka": haraka_for(emb, np.asarray(v)),
                "pause": pause_code(emb, np.asarray(v)),
                "sifat": sifat_for(emb, np.asarray(v)),
                "word": word_of(i),
            }
        )
    return rows


def token_with_flag(emb: Any, result: Any, flag: str) -> List[Dict[str, Any]]:
    return [r for r in rows_of(emb, result) if flag in r["flags"]]


def assert_vector_invariants(emb: Any, result: Any, *, dim: int = 97) -> None:
    """Assert layout/encoding invariants for one ayah embedding result."""
    assert getattr(emb, "embedding_dim", dim) == dim
    arr = np.asarray([np.asarray(v, dtype=float) for v in result], dtype=float)
    if arr.size == 0:
        assert len(result) == 0
        return
    assert arr.shape[1] == dim
    assert np.isfinite(arr).all()
    assert ((arr == 0) | (arr == 1)).all()
    n_letters = int(emb.n_letters)
    ls = arr[:, :n_letters]
    assert (ls.sum(axis=1) == 1).all()
    hs = int(emb.idx_haraka_start)
    nh = int(emb.n_harakat)
    hs_arr = arr[:, hs : hs + nh]
    assert (hs_arr.sum(axis=1) <= 1).all()
    assert ((hs_arr == 0) | (hs_arr == 1)).all()
    ps = int(emb.idx_pause_start)
    ss = int(emb.idx_sifat_start)
    rs = int(emb.idx_rule_start)
    assert ((arr[:, ps : ps + 3] == 0) | (arr[:, ps : ps + 3] == 1)).all()
    assert ((arr[:, ss : ss + 6] == 0) | (arr[:, ss : ss + 6] == 1)).all()
    assert ((arr[:, rs : rs + int(emb.n_rules)] == 0) | (arr[:, rs : rs + int(emb.n_rules)] == 1)).all()
    # words contiguous coverage
    words = [tuple(int(x) for x in w) for w in result.words]
    prev = -1
    for first, last in words:
        assert first == prev + 1, (first, prev)
        assert last >= first
        prev = last
    assert prev == len(result) - 1
    # variants shape/finite
    for var in (result.stop_variants, result.start_variants):
        for idx, vec in var.items():
            assert 0 <= int(idx) < len(result)
            assert np.asarray(vec).shape == (dim,)
            assert np.isfinite(np.asarray(vec, dtype=float)).all()
    # faces schema basic
    for idx, entries in (getattr(result, "optional_faces", {}) or {}).items():
        assert 0 <= int(idx) < len(result)
        for ent in entries:
            assert ent.get("rule")
            assert ent.get("source")
            assert ent.get("confidence") is not None
            names = [f.get("name") for f in ent.get("faces", [])]
            assert ent.get("default_face") in names
    # realize length-preserving
    if words:
        realized = result.realize(stop_words=[0])
        assert len(realized) == len(result)


def trace_to_dict(trace: Any) -> Any:
    return dv._trace_to_dict(trace)


def trace_from_cli(stdout: str) -> Dict[str, Any]:
    text = stdout.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        assert start != -1 and end != -1, f"no JSON object in CLI output: {text[:400]!r}"
        obj = json.loads(text[start : end + 1])
    if isinstance(obj, dict) and "trace" in obj and "schema" not in obj:
        obj = obj["trace"]
    return obj
