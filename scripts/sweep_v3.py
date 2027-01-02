#!/usr/bin/env python3
"""Full 20-profile x 114-sura corpus sweep for tajweed-embeddings v3.

Contract: docs/architecture.md §8.2 (full corpus sweep), §8.3 (AC-6),
§4.7 (performance/size budgets).

What it does
------------
For every requested profile (all 20 canonical riwayat by default) it embeds
every local ayah, and checks:

* zero exceptions / zero non-finite values / zero shape errors
* layout: embedding_dim == 97, n_rules == 34, layout_version == "riwayat-v3-97",
  rule slice order == EXTENDED_RULE_NAMES, offsets 41/54/57/63
* vector invariants: one-hot letter, haraka <= one-hot, pause/sifat/rule bits
  binary, words contiguous and covering all vectors
* rule trigger consistency (qalqalah only on ق ط ب د ج, hamzat_wasl only on ٱ,
  lam_shamsiyyah only on ل, ghunnah only on ن/م, madd_246 never primary,
  pause code 6 only on a word-final token)
* stop/start variant vectors shape/binary/letter invariants
* optional-face basic schema audit (valid flags, duplicate (idx, rule),
  source+confidence present, default_face exists)
* `realize()` spot-checks (length-preserving, only variant indices change)
* emitted-rule audit vs profile `supported_rules` (primary + stop/start union)
* anti-cosmetic 20x20 corpus vector signatures (and face signatures)
* per-profile timings + peak RSS vs §4.7 budgets
* expected ayah / vector counts (124,608 ayat across all 20 x 114)

Exit codes
----------
0  sweep ran and every available check passed
1  at least one check failed (errors, invariant violations, audit/budget failure)
2  usage error (bad profile / surah argument)
3  v3 surface unavailable (no v3 layout / data / kernel+dsl modules yet)
   pass --allow-unavailable to treat 3 as 0 (useful in early CI)

This module also exposes the small, layout-agnostic snapshot/hash helpers used
by ``scripts/capture_v23_snapshot.py`` and ``scripts/diff_v2_v3.py`` so both
v2 and v3 goldens are hashed with the exact same canonical byte format.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

LAYOUT_VERSION_V3 = "riwayat-v3-97"
LAYOUT_VERSION_EXTENDED = "riwayat-extended-20"
LAYOUT_VERSION_LEGACY = "hafs-legacy-1"

LEGACY_RULE_NAMES: Tuple[str, ...] = (
    "ghunnah", "ghunnah_tafkheem", "hamzat_wasl", "idghaam_ghunnah",
    "idghaam_mutajanisayn", "idghaam_mutaqaribayn", "idghaam_no_ghunnah",
    "idghaam_shafawi", "ikhfa", "ikhfa_shafawi", "imala", "iqlab", "ishmam",
    "lam_shamsiyyah", "madd_2", "madd_246", "madd_6", "madd_munfasil",
    "madd_muttasil", "optional_seen", "qalqalah", "silent", "tas_heel",
)
NEW_RULE_NAMES: Tuple[str, ...] = (
    "madd_badal", "silat_mim_jam", "naql", "hamza_ibdal", "idghaam_kabeer",
    "taqlil", "lam_taghliz", "sakt", "ha_kinaya_sukun", "idkhal",
)
EXTENDED_RULE_NAMES: Tuple[str, ...] = LEGACY_RULE_NAMES + NEW_RULE_NAMES + (
    "ha_kinaya_damma",
)

#: Canary ayat used by the v2.3.1/v3 golden snapshots (and Hafs golden check).
#: Includes the 33 immutable Hafs golden fixtures plus the H-01..H-16,
#: E-01..E-06, D5/D6 and 20x20 signature locators from docs/research.md.
CANARY_AYAT: Tuple[Tuple[int, int], ...] = (
    (1, 1), (1, 2), (1, 4), (1, 6), (1, 7),
    (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 9), (2, 13), (2, 14),
    (2, 25), (2, 37), (2, 62), (2, 77), (2, 80), (2, 86), (2, 124), (2, 125),
    (2, 245), (2, 255), (2, 256),
    (3, 16), (3, 75), (3, 81), (3, 184),
    (4, 35), (4, 62),
    (7, 44), (7, 69), (7, 143),
    (9, 109),
    (10, 13), (10, 47), (10, 51),
    (11, 41), (11, 42), (11, 77),
    (12, 11), (12, 21), (12, 81),
    (17, 72), (18, 1), (19, 1), (19, 43), (20, 1), (20, 4), (20, 75),
    (23, 1), (24, 28), (24, 52), (25, 69), (27, 36), (29, 33), (33, 53),
    (34, 12),
    (36, 1), (36, 52), (38, 42), (39, 7), (39, 69), (39, 71), (41, 44),
    (42, 1), (42, 2), (43, 68),
    (52, 37), (67, 3), (68, 1), (69, 28), (75, 16), (75, 27), (77, 48),
    (79, 16), (79, 41), (80, 24),
    (83, 14), (89, 4), (89, 23), (89, 28), (90, 7), (99, 7), (107, 4),
    (108, 2), (114, 1),
)

#: §4.7 budgets
BUDGETS = {
    "constructor_ms": 100.0,
    "sweep_single_s": 900.0,
    "sweep_4workers_s": 450.0,
    "memory_mb": 512.0,
}

HASH_SPEC = (
    "int8 primary vectors hashed per sura: sha256(contiguous int8 bytes of "
    "vectors in ayah order). slice_sha256: sha256 of contiguous int8 bytes "
    "of the slice columns across primary vectors. stop/start hashes: for each "
    "ayah in ascending order append uint32-le count, then for each sorted "
    "variant index uint32-le index + int8 vector bytes."
)

# ---------------------------------------------------------------------------
# Availability probe
# ---------------------------------------------------------------------------


def v3_unavailable_reasons() -> List[str]:
    """Return a list of reasons the v3 surface is not usable yet (empty = ok)."""
    reasons: List[str] = []
    try:
        import tajweed_embeddings as te  # noqa: F401
    except Exception as exc:  # pragma: no cover - import failure
        return [f"cannot import tajweed_embeddings: {exc!r}"]
    if getattr(te, "LAYOUT_VERSION_V3", None) != LAYOUT_VERSION_V3:
        reasons.append(
            "tajweed_embeddings.LAYOUT_VERSION_V3 missing or != "
            f"{LAYOUT_VERSION_V3!r} (got {getattr(te, 'LAYOUT_VERSION_V3', None)!r})"
        )
    data_v3 = ROOT / "src" / "tajweed_embeddings" / "data" / "engine" / "MANIFEST.json"
    if not data_v3.exists():
        reasons.append("packaged data/engine/MANIFEST.json missing")
    for mod in ("tajweed_embeddings.kernel", "tajweed_embeddings.dsl"):
        try:
            if importlib.util.find_spec(mod) is None:
                reasons.append(f"module {mod} missing")
        except Exception as exc:  # pragma: no cover
            reasons.append(f"probing module {mod} failed: {exc!r}")
    try:
        e = te.TajweedEmbedder("hafs")
        if getattr(e, "layout_version", None) != LAYOUT_VERSION_V3:
            reasons.append(
                f"TajweedEmbedder('hafs').layout_version="
                f"{getattr(e, 'layout_version', None)!r}, expected {LAYOUT_VERSION_V3!r}"
            )
        if getattr(e, "embedding_dim", None) != 97:
            reasons.append(
                f"TajweedEmbedder('hafs').embedding_dim={getattr(e, 'embedding_dim', None)!r}, expected 97"
            )
    except Exception as exc:
        reasons.append(f"constructing TajweedEmbedder('hafs') failed: {exc!r}")
    return reasons


def v3_available() -> bool:
    return not v3_unavailable_reasons()


# ---------------------------------------------------------------------------
# Layout / embedding helpers (shared with snapshot + diff scripts)
# ---------------------------------------------------------------------------


def layout_from_embedder(emb: Any) -> Dict[str, Any]:
    """Extract a JSON-serialisable layout description from an embedder."""
    return {
        "layout_version": getattr(emb, "layout_version", None),
        "embedding_dim": int(emb.embedding_dim),
        "n_letters": int(emb.n_letters),
        "n_harakat": int(emb.n_harakat),
        "n_pause": int(emb.n_pause),
        "n_sifat": int(emb.n_sifat),
        "n_rules": int(emb.n_rules),
        "rule_names": [str(r) for r in emb.rule_names],
        "idx_haraka_start": int(emb.idx_haraka_start),
        "idx_pause_start": int(emb.idx_pause_start),
        "idx_sifat_start": int(emb.idx_sifat_start),
        "idx_rule_start": int(emb.idx_rule_start),
    }


def embedder_leter_list(emb: Any) -> List[str]:
    letters = getattr(emb, "letters", None)
    if letters is not None:
        return [str(x) for x in letters]
    i2l = getattr(emb, "index_to_letter", None)
    if isinstance(i2l, dict):
        return [str(i2l[k]) for k in sorted(i2l, key=int)]
    if isinstance(i2l, (list, tuple)):
        return [str(x) for x in i2l]
    raise RuntimeError("embedder exposes neither .letters nor .index_to_letter")


def iter_profile_ayats(emb: Any) -> List[Tuple[int, List[int]]]:
    """Return ``[(sura, [local ayah numbers...]), ...]`` for a profile.

    Uses the embedder's effective-text ``quran`` mapping when available
    (works for v2.3.1 and v3), then falls back to a V3Store-like ``store``
    attribute, then to ``get_riwayah_info`` + Hafs mapping helpers.
    """
    quran = getattr(emb, "quran", None)
    if isinstance(quran, dict) and quran:
        out: List[Tuple[int, List[int]]] = []
        for sura in range(1, 115):
            entry = quran.get(str(sura), quran.get(sura))
            if entry is None:
                continue
            if isinstance(entry, dict):
                ayats = sorted(int(a) for a in entry.keys())
            elif isinstance(entry, (list, tuple)):
                ayats = list(range(1, len(entry) + 1))
            else:
                continue
            out.append((sura, ayats))
        if out:
            return out

    store = getattr(emb, "store", None) or getattr(emb, "_store", None)
    if store is not None and hasattr(store, "surahs") and hasattr(store, "ayah_count"):
        rid = getattr(emb, "riwayah", None) or getattr(emb, "riwayah_id", None)
        out = []
        try:
            suras = sorted(int(s) for s in store.surahs(rid))
        except TypeError:
            suras = sorted(int(s) for s in store.surahs())
        for sura in suras:
            try:
                n = int(store.ayah_count(rid, sura))
            except TypeError:
                n = int(store.ayah_count(sura))
            out.append((sura, list(range(1, n + 1))))
        if out:
            return out

    # Last resort: Hafs base numbering mapped through mapping helpers.
    rid = getattr(emb, "riwayah", None)
    hafs = None
    try:
        from tajweed_embeddings import TajweedEmbedder as _TE

        hafs = _TE("hafs")
    except Exception:
        hafs = None
    out = []
    for sura in range(1, 115):
        ayats: List[int] = []
        if hafs is not None and isinstance(getattr(hafs, "quran", None), dict):
            hafs_ayats = sorted(int(a) for a in hafs.quran[str(sura)].keys())
        else:
            hafs_ayats = []
        for hafs_a in hafs_ayats:
            locs = []
            try:
                if hasattr(emb, "riwayah_ayahs_for_hafs"):
                    locs = emb.riwayah_ayahs_for_hafs(sura, hafs_a)
                elif rid is not None:
                    import tajweed_embeddings as _te

                    fn = getattr(_te, "riwayah_ayahs_for_hafs", None)
                    if callable(fn):
                        locs = fn(rid, sura, hafs_a)
            except Exception:
                locs = []
            for loc in locs or []:
                if int(loc) not in ayats:
                    ayats.append(int(loc))
        if ayats:
            out.append((sura, sorted(ayats)))
    if out:
        return out
    raise RuntimeError("cannot enumerate local ayat for profile")


def extract_primary_array(result: Any, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(raw_float_array, int8_array)`` for a TajweedEmbedding result."""
    vecs = list(result)
    if not vecs:
        return np.zeros((0, dim), dtype=np.float64), np.zeros((0, dim), dtype=np.int8)
    raw = np.asarray(vecs)
    if raw.ndim != 2 or raw.shape[1] != dim:
        raise ValueError(f"primary vectors shape {raw.shape}, expected (*, {dim})")
    # The vectors are expected to be 0/1; keep raw dtype for validation and
    # convert to int8 for canonical hashing (after caller validates).
    return raw.astype(np.float64, copy=False), np.ascontiguousarray(raw.astype(np.int8))


def variants_to_arrays(variants: Dict[int, Any], dim: int) -> Tuple[List[int], np.ndarray]:
    """Return sorted indices and int8 vectors for a variant dict."""
    if not variants:
        return [], np.zeros((0, dim), dtype=np.int8)
    idxs = sorted(int(k) for k in variants.keys())
    raw = np.asarray([variants[i] for i in idxs])
    if raw.ndim != 2 or raw.shape[1] != dim:
        raise ValueError(f"variant vectors shape {raw.shape}, expected ({len(idxs)}, {dim})")
    if not np.isfinite(raw).all():
        raise ValueError("non-finite values in variant vectors")
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError("non-binary values in variant vectors")
    return idxs, np.ascontiguousarray(raw.astype(np.int8))


# ---------------------------------------------------------------------------
# Canonical hashing (identical for snapshot, sweep, diff)
# ---------------------------------------------------------------------------


def sha256_primary(arr_int8: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr_int8, dtype=np.int8).tobytes()).hexdigest()


def slice_sha256(arr_int8: np.ndarray, layout: Dict[str, Any]) -> Dict[str, str]:
    n = int(layout["n_letters"])
    hs = int(layout["idx_haraka_start"])
    ps = int(layout["idx_pause_start"])
    ss = int(layout["idx_sifat_start"])
    rs = int(layout["idx_rule_start"])
    a = np.ascontiguousarray(arr_int8, dtype=np.int8)
    slices = {
        "letters": a[:, 0:n],
        "haraka": a[:, hs:ps],
        "pause": a[:, ps:ss],
        "sifat": a[:, ss:rs],
        "rules": a[:, rs:],
    }
    return {k: sha256_primary(v) for k, v in slices.items()}


def update_variant_hash(
    hasher: "hashlib._Hash", idxs: Sequence[int], arr_int8: np.ndarray
) -> None:
    """Feed one ayah's canonical variant bytes into a running sha256."""
    hasher.update(struct.pack("<I", len(idxs)))
    for pos, idx in enumerate(idxs):
        hasher.update(struct.pack("<I", int(idx)))
        hasher.update(
            np.ascontiguousarray(arr_int8[pos], dtype=np.int8).tobytes()
        )


def rule_counts_from_array(
    arr_int8: np.ndarray, layout: Dict[str, Any], include_zero: bool = False
) -> Dict[str, int]:
    rs = int(layout["idx_rule_start"])
    names = list(layout["rule_names"])
    if arr_int8.size == 0:
        return {n: 0 for n in names} if include_zero else {}
    rules = arr_int8[:, rs : rs + len(names)]
    counts = (rules > 0).sum(axis=0)
    if include_zero:
        return {name: int(counts[i]) for i, name in enumerate(names)}
    return {name: int(counts[i]) for i, name in enumerate(names) if int(counts[i]) > 0}


def add_rule_counts(
    totals: np.ndarray, arr_int8: np.ndarray, layout: Dict[str, Any]
) -> None:
    rs = int(layout["idx_rule_start"])
    n = int(layout["n_rules"])
    if arr_int8.size == 0:
        return
    totals += (arr_int8[:, rs : rs + n] > 0).sum(axis=0)


def counts_to_dict(counts: np.ndarray, rule_names: Sequence[str], include_zero: bool = False) -> Dict[str, int]:
    if include_zero:
        return {str(name): int(counts[i]) for i, name in enumerate(rule_names)}
    return {
        str(name): int(counts[i])
        for i, name in enumerate(rule_names)
        if int(counts[i]) > 0
    }


def corpus_signature(sura_primary_sha256: Dict[str, str]) -> str:
    h = hashlib.sha256()
    for sura in sorted(sura_primary_sha256, key=lambda x: int(x)):
        h.update(str(sura).encode("ascii"))
        h.update(b":")
        h.update(sura_primary_sha256[sura].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Invariants validation
# ---------------------------------------------------------------------------

_QLQ_LETTERS = set("قطبجد")
_GHUNNAH_LETTERS = set("نم")


def validate_words(words: Sequence[Sequence[int]], n: int) -> List[str]:
    issues: List[str] = []
    prev = -1
    for wi, pair in enumerate(words):
        if len(pair) != 2:
            issues.append(f"words[{wi}] malformed: {pair!r}")
            continue
        first, last = int(pair[0]), int(pair[1])
        if first != prev + 1:
            issues.append(f"words[{wi}] first={first} expected {prev + 1}")
        if last < first:
            issues.append(f"words[{wi}] last={last} < first={first}")
        if last >= n:
            issues.append(f"words[{wi}] last={last} out of range n={n}")
        prev = last
    if n == 0 and len(words) != 0:
        issues.append(f"non-empty words for empty ayah: {len(words)}")
    if n > 0 and prev != n - 1:
        issues.append(f"words cover up to {prev}, expected {n - 1}")
    return issues[:12]


def _vector_invariants(
    arr: np.ndarray,
    layout: Dict[str, Any],
    letters: Sequence[str],
    *,
    check_triggers: bool = True,
    check_primary: bool = True,
    word_last_mask: Optional[np.ndarray] = None,
) -> Dict[str, int]:
    """Count vector invariant violations on a (n, dim) array. Empty = ok."""
    out: Dict[str, int] = {}
    if arr.size == 0:
        return out
    n = arr.shape[0]
    n_letters = int(layout["n_letters"])
    hs = int(layout["idx_haraka_start"])
    ps = int(layout["idx_pause_start"])
    ss = int(layout["idx_sifat_start"])
    rs = int(layout["idx_rule_start"])
    n_harakat = int(layout["n_harakat"])
    n_sifat = int(layout["n_sifat"])
    n_rules = int(layout["n_rules"])
    dim = int(layout["embedding_dim"])
    if arr.shape[1] != dim:
        out["shape"] = n
        return out
    if not np.isfinite(arr).all():
        out["non_finite"] = int((~np.isfinite(arr)).any(axis=1).sum())
    finite = np.isfinite(arr)
    binary = ((arr == 0) | (arr == 1)) & finite
    out["non_binary"] = int((~binary.all(axis=1)).sum())

    ls = arr[:, :n_letters]
    bad_letter = (ls.sum(axis=1) != 1) | ((ls != 0) & (ls != 1)).any(axis=1)
    out["letter_not_onehot"] = int(bad_letter.sum())
    hs_arr = arr[:, hs : hs + n_harakat]
    bad_h = (hs_arr.sum(axis=1) > 1) | ((hs_arr != 0) & (hs_arr != 1)).any(axis=1)
    out["haraka_violation"] = int(bad_h.sum())
    ps_arr = arr[:, ps : ps + 3]
    out["pause_non_binary"] = int(((ps_arr != 0) & (ps_arr != 1)).any(axis=1).sum())
    ss_arr = arr[:, ss : ss + n_sifat]
    out["sifat_non_binary"] = int(((ss_arr != 0) & (ss_arr != 1)).any(axis=1).sum())
    rules = arr[:, rs : rs + n_rules]
    out["rules_non_binary"] = int(((rules != 0) & (rules != 1)).any(axis=1).sum())

    if check_primary and check_triggers and not bad_letter.any() and not (~finite).any():
        rule_names = list(layout["rule_names"])
        ridx = {name: i for i, name in enumerate(rule_names)}
        letter_idx = np.argmax(np.where(finite[:, :n_letters], ls, 0), axis=1)
        letter_chars = np.asarray(list(letters), dtype=object)[letter_idx]
        bits = rules > 0.5
        if "hamzat_wasl" in ridx:
            bad = bits[:, ridx["hamzat_wasl"]] & (letter_chars != "ٱ")
            if bad.any():
                out["hamzat_wasl_letter"] = int(bad.sum())
        if "qalqalah" in ridx:
            bad = bits[:, ridx["qalqalah"]] & ~np.isin(letter_chars, list(_QLQ_LETTERS))
            if bad.any():
                out["qalqalah_letter"] = int(bad.sum())
        if "lam_shamsiyyah" in ridx:
            bad = bits[:, ridx["lam_shamsiyyah"]] & (letter_chars != "ل")
            if bad.any():
                out["lam_shamsiyyah_letter"] = int(bad.sum())
        if "ghunnah" in ridx:
            bad = bits[:, ridx["ghunnah"]] & ~np.isin(letter_chars, list(_GHUNNAH_LETTERS))
            if bad.any():
                out["ghunnah_letter"] = int(bad.sum())
        if "madd_246" in ridx:
            bad = bits[:, ridx["madd_246"]]
            if bad.any():
                out["madd_246_primary"] = int(bad.sum())
        # Pause code 6 (sakt/small-seen pause) must never occur intra-word.
        if word_last_mask is not None and n == len(word_last_mask):
            code = (
                ps_arr[:, 0].round().astype(int)
                + 2 * ps_arr[:, 1].round().astype(int)
                + 4 * ps_arr[:, 2].round().astype(int)
            )
            bad6 = (code == 6) & ~word_last_mask
            if bad6.any():
                out["pause6_intra_word"] = int(bad6.sum())
    return out


def _merge_issues(total: Dict[str, int], part: Dict[str, int]) -> None:
    for k, v in part.items():
        if int(v):
            total[k] = total.get(k, 0) + int(v)


def _face_audit(
    result: Any,
    layout: Dict[str, Any],
) -> Dict[str, int]:
    """Optional-face audit counters for one embedding result.

    Checks schema, duplicate ``(idx, rule)`` entries, valid flag names/values,
    source+confidence presence, default_face existence, and that the default
    face flags equal the base vector flags for every rule mentioned by any
    face of the entry.
    """
    out: Dict[str, int] = {}
    faces = getattr(result, "optional_faces", None) or {}
    n = len(result)
    rule_names = list(layout["rule_names"])
    rule_idx = {name: j for j, name in enumerate(rule_names)}
    rs = int(layout["idx_rule_start"])
    try:
        base_arr = np.asarray([np.asarray(v, dtype=float) for v in result], dtype=float)
    except Exception:
        base_arr = None
    seen: set = set()
    for idx, entries in faces.items():
        try:
            idx_i = int(idx)
        except (TypeError, ValueError):
            out["face_bad_index"] = out.get("face_bad_index", 0) + 1
            continue
        if idx_i < 0 or idx_i >= n:
            out["face_index_out_of_range"] = out.get("face_index_out_of_range", 0) + 1
            continue
        if not isinstance(entries, list):
            out["face_entry_not_list"] = out.get("face_entry_not_list", 0) + 1
            continue
        for ent in entries:
            out["face_entries"] = out.get("face_entries", 0) + 1
            if not isinstance(ent, dict):
                out["face_entry_malformed"] = out.get("face_entry_malformed", 0) + 1
                continue
            rule = ent.get("rule")
            if not rule:
                out["face_missing_rule"] = out.get("face_missing_rule", 0) + 1
            key = (idx_i, str(rule))
            if key in seen:
                out["face_duplicate_idx_rule"] = out.get("face_duplicate_idx_rule", 0) + 1
            seen.add(key)
            faces_list = ent.get("faces")
            names = []
            per_face_flags: Dict[Any, Dict[str, Any]] = {}
            if not isinstance(faces_list, list) or not faces_list:
                out["face_empty_faces"] = out.get("face_empty_faces", 0) + 1
            else:
                for f in faces_list:
                    if not isinstance(f, dict):
                        out["face_malformed_face"] = out.get("face_malformed_face", 0) + 1
                        continue
                    fname = f.get("name")
                    names.append(fname)
                    flags = f.get("flags") or {}
                    if not isinstance(flags, dict):
                        out["face_bad_flags"] = out.get("face_bad_flags", 0) + 1
                        per_face_flags[fname] = {}
                        continue
                    per_face_flags[fname] = flags
                    for rk, rv in flags.items():
                        if rk not in rule_idx:
                            out["face_invalid_flag_name"] = out.get("face_invalid_flag_name", 0) + 1
                        if rv not in (0, 1, 0.0, 1.0):
                            out["face_invalid_flag_value"] = out.get("face_invalid_flag_value", 0) + 1
            default_face = ent.get("default_face")
            if not names or default_face not in names:
                out["face_default_missing"] = out.get("face_default_missing", 0) + 1
            if not ent.get("source"):
                out["face_missing_source"] = out.get("face_missing_source", 0) + 1
            if ent.get("confidence") in (None, ""):
                out["face_missing_confidence"] = out.get("face_missing_confidence", 0) + 1
            # Default face flags must equal the base vector flags for all rules
            # mentioned by any face of this entry.
            if base_arr is not None and default_face in per_face_flags:
                union_keys: set = set()
                for flags in per_face_flags.values():
                    union_keys.update(flags.keys())
                default_flags = per_face_flags.get(default_face, {})
                for rk in union_keys:
                    if rk not in rule_idx:
                        continue
                    base_bit = bool(base_arr[idx_i, rs + rule_idx[rk]] > 0.5)
                    face_bit = bool(default_flags.get(rk, 0))
                    if base_bit != face_bit:
                        out["face_default_not_base"] = out.get("face_default_not_base", 0) + 1
    return out


# ---------------------------------------------------------------------------
# Per-profile sweep
# ---------------------------------------------------------------------------


def _parse_surahs(spec: str, available: Sequence[int]) -> List[int]:
    spec = (spec or "all").strip()
    if spec.lower() == "all":
        return sorted(int(s) for s in available)
    result: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            result.extend(range(int(a), int(b) + 1))
        else:
            result.append(int(part))
    allowed = set(int(s) for s in available)
    out = []
    for s in result:
        if s not in allowed:
            raise ValueError(f"sura {s} out of range 1..114")
        if s not in out:
            out.append(s)
    return out


def _resolve_profiles(spec: str) -> List[str]:
    from tajweed_embeddings.riwayat.registry import (
        available_riwayat,
        resolve_riwayah,
    )

    if (spec or "all").strip().lower() == "all":
        return list(available_riwayat())
    out: List[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        rid = resolve_riwayah(part)
        if rid not in out:
            out.append(rid)
    return out


def _peak_rss_mb() -> float:
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS returns bytes; Linux returns KiB.
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return 0.0


def _children_rss_mb() -> float:
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return 0.0


def sweep_profile(
    rid: str,
    surah_spec: str = "all",
    *,
    check_realize_every: int = 97,
    collect_faces: bool = True,
) -> Dict[str, Any]:
    """Run the full sweep checks for one profile and return a report dict."""
    from tajweed_embeddings import TajweedEmbedder

    t0 = time.perf_counter()
    emb = TajweedEmbedder(rid)
    construct_s = time.perf_counter() - t0

    layout = layout_from_embedder(emb)
    letters = embedder_leter_list(emb)
    expected_layout = {
        "layout_version": LAYOUT_VERSION_V3,
        "embedding_dim": 97,
        "n_rules": 34,
        "rule_names": list(EXTENDED_RULE_NAMES),
        "idx_haraka_start": 41,
        "idx_pause_start": 54,
        "idx_sifat_start": 57,
        "idx_rule_start": 63,
    }
    layout_issues: List[str] = []
    for key, exp in expected_layout.items():
        got = layout.get(key)
        if got != exp:
            layout_issues.append(f"{key}: got {got!r}, expected {exp!r}")

    try:
        try:
            from tajweed_embeddings import get_riwayah_info
        except Exception:
            from tajweed_embeddings.riwayat.data import get_riwayah_info

        info = get_riwayah_info(rid)
    except Exception:
        info = dict(getattr(emb, "riwayah_info", {}) or {})
    supported = list(
        info.get("supported_rules")
        or (getattr(emb, "riwayah_info", {}) or {}).get("supported_rules")
        or []
    )
    expected_ayahs_total = int(info.get("ayah_count", 0) or 0)

    sura_map = iter_profile_ayats(emb)
    if not expected_ayahs_total:
        expected_ayahs_total = sum(len(ayats) for _, ayats in sura_map)
    available_suras = [s for s, _ in sura_map]
    selected = set(_parse_surahs(surah_spec, available_suras))
    expected_ayahs = sum(
        len(ayats) for sura, ayats in sura_map if sura in selected
    )

    rule_names = list(layout["rule_names"])
    n_rules = int(layout["n_rules"])
    dim = int(layout["embedding_dim"])
    rule_to_index = {name: i for i, name in enumerate(rule_names)}

    counts_primary = np.zeros(n_rules, dtype=np.int64)
    counts_stop = np.zeros(n_rules, dtype=np.int64)
    counts_start = np.zeros(n_rules, dtype=np.int64)
    violations: Dict[str, int] = {}
    error_count = 0
    errors: List[Dict[str, Any]] = []
    face_totals: Dict[str, int] = {}
    face_hasher = hashlib.sha256()
    sura_hashes: Dict[str, str] = {}
    sura_slice_hashes: Dict[str, Dict[str, str]] = {}
    n_ayahs = 0
    n_vectors = 0
    n_words = 0
    n_stop_vecs = 0
    n_start_vecs = 0
    realize_checked = 0
    realize_failures = 0

    t_sweep = time.perf_counter()
    for sura, ayats in sura_map:
        if sura not in selected:
            continue
        sura_primary_chunks: List[np.ndarray] = []
        for ayah in ayats:
            n_ayahs += 1
            try:
                result = emb.text_to_embedding(sura, ayah)
                raw, arr8 = extract_primary_array(result, dim)
                n = arr8.shape[0]
                n_vectors += n
                words = [tuple(int(x) for x in w) for w in getattr(result, "words", [])]
                n_words += len(words)
                w_issues = validate_words(words, n)
                if w_issues:
                    violations["words"] = violations.get("words", 0) + len(w_issues)
                    if len(errors) < 100:
                        errors.append(
                            {"sura": sura, "ayah": ayah, "kind": "words", "detail": w_issues[:4]}
                        )
                word_last = np.zeros(n, dtype=bool)
                for pair in words:
                    if len(pair) == 2 and 0 <= int(pair[1]) < n:
                        word_last[int(pair[1])] = True
                _merge_issues(
                    violations,
                    _vector_invariants(
                        raw,
                        layout,
                        letters,
                        check_triggers=True,
                        check_primary=True,
                        word_last_mask=word_last if n else None,
                    ),
                )
                add_rule_counts(counts_primary, arr8, layout)
                sura_primary_chunks.append(arr8)

                stop_idx, stop_arr = variants_to_arrays(
                    getattr(result, "stop_variants", {}) or {}, dim
                )
                start_idx, start_arr = variants_to_arrays(
                    getattr(result, "start_variants", {}) or {}, dim
                )
                n_stop_vecs += len(stop_idx)
                n_start_vecs += len(start_idx)
                for var_arr in (stop_arr, start_arr):
                    if var_arr.size:
                        _merge_issues(
                            violations,
                            _vector_invariants(
                                var_arr.astype(np.float64),
                                layout,
                                letters,
                                check_triggers=False,
                                check_primary=False,
                            ),
                        )
                add_rule_counts(counts_stop, stop_arr, layout)
                add_rule_counts(counts_start, start_arr, layout)

                if collect_faces:
                    _merge_issues(face_totals, _face_audit(result, layout))
                    entries = getattr(result, "optional_faces", None) or {}
                    face_hasher.update(
                        json.dumps(
                            {str(k): v for k, v in sorted(entries.items(), key=lambda kv: int(kv[0]))},
                            sort_keys=True,
                            ensure_ascii=False,
                            default=str,
                        ).encode("utf-8")
                    )

                if check_realize_every and n and (n_ayahs % check_realize_every == 1):
                    realize_checked += 1
                    try:
                        realized = result.realize(stop_words=[0])
                        if len(realized) != len(result):
                            realize_failures += 1
                        else:
                            for vi, (orig, new) in enumerate(zip(result, realized)):
                                if not np.array_equal(
                                    np.asarray(orig, dtype=np.int8),
                                    np.asarray(new, dtype=np.int8),
                                ):
                                    allowed = set(int(k) for k in result.stop_variants) | set(
                                        int(k) for k in result.start_variants
                                    )
                                    if vi not in allowed:
                                        realize_failures += 1
                                        break
                    except Exception:
                        realize_failures += 1
            except Exception as exc:  # noqa: BLE001
                error_count += 1
                if len(errors) < 100:
                    errors.append(
                        {
                            "sura": sura,
                            "ayah": ayah,
                            "kind": "exception",
                            "detail": f"{type(exc).__name__}: {exc}",
                        }
                    )

        # Per-sura hashes for corpus signature.
        if sura_primary_chunks:
            sura_arr = np.concatenate(sura_primary_chunks, axis=0)
            sura_hashes[str(sura)] = sha256_primary(sura_arr)
            sura_slice_hashes[str(sura)] = slice_sha256(sura_arr, layout)
        else:
            sura_hashes[str(sura)] = sha256_primary(np.zeros((0, dim), dtype=np.int8))
            sura_slice_hashes[str(sura)] = slice_sha256(
                np.zeros((0, dim), dtype=np.int8), layout
            )
    sweep_s = time.perf_counter() - t_sweep

    emitted_primary = [n for n in rule_names if int(counts_primary[rule_to_index[n]]) > 0]
    emitted_all_set = {
        n
        for n in rule_names
        if int(counts_primary[rule_to_index[n]])
        + int(counts_stop[rule_to_index[n]])
        + int(counts_start[rule_to_index[n]])
        > 0
    }
    emitted_all = [n for n in rule_names if n in emitted_all_set]
    supported_set = set(supported)
    missing = sorted(supported_set - emitted_all_set)
    extra = sorted(emitted_all_set - supported_set)
    emitted_audit_pass = not missing and not extra

    profile_report: Dict[str, Any] = {
        "profile": rid,
        "layout_version": layout["layout_version"],
        "embedding_dim": dim,
        "n_rules": n_rules,
        "layout_issues": layout_issues,
        "expected_ayahs": expected_ayahs,
        "expected_ayahs_profile_total": expected_ayahs_total,
        "ayahs": n_ayahs,
        "vectors": n_vectors,
        "words": n_words,
        "stop_vectors": n_stop_vecs,
        "start_vectors": n_start_vecs,
        "rule_counts_primary": counts_to_dict(counts_primary, rule_names),
        "rule_counts_stop": counts_to_dict(counts_stop, rule_names),
        "rule_counts_start": counts_to_dict(counts_start, rule_names),
        "supported_rules": supported,
        "emitted_rules_primary": emitted_primary,
        "emitted_rules_all": emitted_all,
        "emitted_rule_audit": {
            "pass": emitted_audit_pass,
            "missing": missing,
            "extra": extra,
        },
        "violations": violations,
        "errors": errors,
        "error_count": error_count + sum(int(v) for v in violations.values()),
        "face_audit": face_totals,
        "face_signature": face_hasher.hexdigest(),
        "sura_primary_sha256": sura_hashes,
        "sura_slice_sha256": sura_slice_hashes,
        "corpus_signature": corpus_signature(sura_hashes),
        "realize_checked": realize_checked,
        "realize_failures": realize_failures,
        "timings_s": {
            "construct": round(construct_s, 6),
            "sweep": round(sweep_s, 6),
            "ms_per_ayah": round(1000.0 * sweep_s / max(1, n_ayahs), 4),
            "vectors_per_s": round(n_vectors / sweep_s, 1) if sweep_s > 0 else 0.0,
        },
        "peak_rss_mb": round(_peak_rss_mb(), 2),
    }
    return profile_report


def _sweep_worker(args: Tuple[str, str, int]) -> Dict[str, Any]:
    rid, surah_spec, check_every = args
    return sweep_profile(rid, surah_spec, check_realize_every=check_every)


def run_sweep(
    profiles_spec: str = "all",
    surahs_spec: str = "all",
    *,
    workers: int = 1,
    check_realize_every: int = 97,
    allow_unavailable: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    """Run the sweep and return ``(exit_code, report)``."""
    report: Dict[str, Any] = {
        "schema": "tajweed-v3-sweep-report/1",
        "status": "UNAVAILABLE",
        "unavailable": v3_unavailable_reasons(),
        "budgets": BUDGETS,
        "hash_spec": HASH_SPEC,
        "profiles": [],
        "checks": {},
    }
    if report["unavailable"]:
        report["exit_code"] = 0 if allow_unavailable else 3
        return report["exit_code"], report

    try:
        profile_ids = _resolve_profiles(profiles_spec)
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"cannot resolve --profiles: {exc}"
        report["exit_code"] = 2
        return 2, report

    # validate surah spec early against Hafs/base numbering
    try:
        _parse_surahs(surahs_spec, list(range(1, 115)))
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"cannot parse --surahs: {exc}"
        report["exit_code"] = 2
        return 2, report

    t0 = time.perf_counter()
    profile_reports: List[Dict[str, Any]] = []
    if workers and workers > 1 and len(profile_ids) > 1:
        from concurrent.futures import ProcessPoolExecutor

        tasks = [
            (rid, surahs_spec, check_realize_every) for rid in profile_ids
        ]
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for rep in pool.map(_sweep_worker, tasks):
                profile_reports.append(rep)
    else:
        for rid in profile_ids:
            profile_reports.append(
                sweep_profile(
                    rid, surahs_spec, check_realize_every=check_realize_every
                )
            )
    wall_s = time.perf_counter() - t0

    # Global checks
    all_errors = sum(p["error_count"] for p in profile_reports)
    any_layout = [p for p in profile_reports if p["layout_issues"]]
    emitted_fail = [p["profile"] for p in profile_reports if not p["emitted_rule_audit"]["pass"]]
    realize_fail = sum(p["realize_failures"] for p in profile_reports)
    face_audit_bad = {}
    for p in profile_reports:
        bad_keys = {
            k: v for k, v in (p.get("face_audit") or {}).items()
            if k != "face_entries" and int(v) > 0
        }
        if bad_keys:
            face_audit_bad[p["profile"]] = bad_keys
    sigs: Dict[str, List[str]] = {}
    for p in profile_reports:
        sigs.setdefault(p["corpus_signature"], []).append(p["profile"])
    duplicate_sigs = [v for v in sigs.values() if len(v) > 1]
    hafs_sig = next((p["corpus_signature"] for p in profile_reports if p["profile"] == "hafs"), None)
    non_hafs_equal_hafs = [
        p["profile"]
        for p in profile_reports
        if p["profile"] != "hafs" and hafs_sig is not None and p["corpus_signature"] == hafs_sig
    ]
    # Face signatures distinguish profiles whose base vectors coincide (e.g.
    # Ishaq/Idris khulf faces); a duplicate vector signature is acceptable only
    # when every profile in the group has a distinct face signature.
    face_sigs = {p["profile"]: p["face_signature"] for p in profile_reports}
    unresolved_dups = [
        grp for grp in duplicate_sigs
        if len({face_sigs.get(rid) for rid in grp}) < len(grp)
    ]
    full_scope = (
        set(profile_ids) == set(_resolve_profiles("all")) and surahs_spec.strip().lower() == "all"
    )
    total_ayahs = sum(p["ayahs"] for p in profile_reports)
    total_vectors = sum(p["vectors"] for p in profile_reports)
    expected_total = sum(p["expected_ayahs"] for p in profile_reports)
    ayah_count_ok = all(p["ayahs"] == p["expected_ayahs"] for p in profile_reports)
    canonical_total_ok = True
    if full_scope:
        canonical_total_ok = total_ayahs == 124608
    hafs_supported = next(
        (p["supported_rules"] for p in profile_reports if p["profile"] == "hafs"), None
    )
    hafs_24_ok = (
        hafs_supported is not None
        and len(hafs_supported) == 23
        and "sakt" in hafs_supported
    ) if "hafs" in profile_ids else True

    max_construct_ms = max(
        (p["timings_s"]["construct"] * 1000.0 for p in profile_reports), default=0.0
    )
    peak_mb = max([_peak_rss_mb()] + [_children_rss_mb()] + [
        p.get("peak_rss_mb", 0.0) for p in profile_reports
    ])
    time_budget = BUDGETS["sweep_4workers_s"] if workers > 1 else BUDGETS["sweep_single_s"]
    budgets_ok = {
        "constructor": max_construct_ms <= BUDGETS["constructor_ms"],
        "sweep_time": wall_s <= time_budget,
        "memory": peak_mb <= BUDGETS["memory_mb"],
    }
    # Emitted-rule exactness and 20x20 distinctness are only conclusive on the
    # full 20x114 corpus; filtered/sura-subset runs report them as diagnostics.
    extra_emissions = [
        p["profile"] for p in profile_reports if p["emitted_rule_audit"]["extra"]
    ]
    emitted_ok = (not emitted_fail) if full_scope else (not extra_emissions)
    anti_dups_ok = (not unresolved_dups) if full_scope else True
    non_hafs_hafs_ok = (not non_hafs_equal_hafs) if full_scope else True
    checks = {
        "zero_errors": all_errors == 0,
        "layout": not any_layout,
        "ayah_counts": ayah_count_ok and canonical_total_ok,
        "emitted_rule_audit": emitted_ok,
        "anti_cosmetic_distinct": anti_dups_ok,
        "non_hafs_not_equal_hafs": non_hafs_hafs_ok,
        "face_audit": not face_audit_bad,
        "realize_spot_checks": realize_fail == 0,
        "hafs_supported_24": hafs_24_ok,
        "budgets": all(budgets_ok.values()),
    }
    passed = all(checks.values())
    report.update(
        {
            "status": "PASS" if passed else "FAIL",
            "exit_code": 0 if passed else 1,
            "full_scope": full_scope,
            "totals": {
                "profiles": len(profile_reports),
                "ayahs": total_ayahs,
                "expected_ayahs": expected_total,
                "vectors": total_vectors,
                "wall_s": round(wall_s, 3),
                "max_construct_ms": round(max_construct_ms, 2),
                "peak_rss_mb": round(peak_mb, 2),
            },
            "checks": checks,
            "budget_results": {
                "construct_ms": {
                    "max": round(max_construct_ms, 2),
                    "budget": BUDGETS["constructor_ms"],
                    "pass": budgets_ok["constructor"],
                },
                "sweep_s": {
                    "wall": round(wall_s, 3),
                    "budget": time_budget,
                    "pass": budgets_ok["sweep_time"],
                },
                "memory_mb": {
                    "peak": round(peak_mb, 2),
                    "budget": BUDGETS["memory_mb"],
                    "pass": budgets_ok["memory"],
                },
            },
            "anti_cosmetic": {
                "full_scope": full_scope,
                "duplicate_vector_signatures": duplicate_sigs,
                "unresolved_duplicate_signatures": unresolved_dups,
                "non_hafs_equal_hafs": non_hafs_equal_hafs,
                "face_signatures": face_sigs,
            },
            "emitted_rule_failures": emitted_fail,
            "layout_failures": [p["profile"] for p in any_layout],
            "face_audit_failures": face_audit_bad,
            "profiles": profile_reports,
        }
    )
    return report["exit_code"], report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_summary(report: Dict[str, Any]) -> None:
    status = report.get("status")
    if status == "UNAVAILABLE":
        print("sweep_v3: status=UNAVAILABLE")
        for reason in report.get("unavailable", []):
            print(f"  - {reason}")
        print(
            "  (implementation in progress; pass --allow-unavailable for exit 0)"
        )
        return
    if status == "ERROR":
        print(f"sweep_v3: status=ERROR: {report.get('error')}")
        return
    t = report.get("totals", {})
    print(
        f"sweep_v3: status={status} profiles={t.get('profiles')} "
        f"ayahs={t.get('ayahs')} vectors={t.get('vectors')} "
        f"wall={t.get('wall_s')}s peak_rss={t.get('peak_rss_mb')}MB"
    )
    for name, ok in report.get("checks", {}).items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    for p in report.get("profiles", []):
        tm = p.get("timings_s", {})
        print(
            f"  - {p['profile']}: ayahs={p['ayahs']} vectors={p['vectors']} "
            f"stop={p['stop_vectors']} start={p['start_vectors']} "
            f"sweep={tm.get('sweep', 0):.2f}s sig={p['corpus_signature'][:12]}"
        )
        if p.get("violations"):
            print(f"      violations: {p['violations']}")
        if p.get("errors"):
            print(f"      errors (first): {p['errors'][:2]}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--profiles",
        default="all",
        help="'all' (20 canonical riwayat) or comma-separated ids/aliases",
    )
    parser.add_argument(
        "--surahs",
        default="all",
        help="'all' or comma-separated suras / ranges (e.g. 1,2,10-12)",
    )
    parser.add_argument("--json", metavar="PATH", help="write full JSON report")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes (default 1; budget 450s with >=4 workers)",
    )
    parser.add_argument(
        "--realize-every",
        type=int,
        default=97,
        help="realize() spot-check cadence in ayat (0 disables)",
    )
    parser.add_argument(
        "--allow-unavailable",
        action="store_true",
        help="exit 0 instead of 3 when the v3 surface is not implemented yet",
    )
    args = parser.parse_args(argv)

    rc, report = run_sweep(
        args.profiles,
        args.surahs,
        workers=args.workers,
        check_realize_every=args.realize_every,
        allow_unavailable=args.allow_unavailable,
    )
    _print_summary(report)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
