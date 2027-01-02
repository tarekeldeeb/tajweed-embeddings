#!/usr/bin/env python3
"""Diff v3 against the v2.3.1 extended snapshot and the v2.2.1 Hafs golden.

Contract: docs/architecture.md §6.5, §8.2 (golden diff obligations), §8.3
(AC-5), §9.1.

Modes
-----
Default diff mode
    * 19 non-Hafs profiles: recomputes v3 corpus hashes/slice hashes/rule
      counts + canary vectors and compares them to
      ``test/golden/v2_3_1_extended/``.
    * Hafs: projects v3 97-dim vectors onto the legacy 86-dim/23-rule layout
      and compares against the immutable v2.2.1 Hafs golden
      (``test/golden/v2_2_1/`` when present, else ``test/golden/``), with the
      rich v2.3.1 Hafs auxiliary snapshot used for per-rule attribution after
      verifying it equals the golden.
    * Every difference is matched against allowlist entries read from
      ``docs/allowlist_*.json`` (or explicit ``--allowlist`` paths).
      Unlisted differences and stale allowlist entries (matching nothing) are
      reported; exit 1 if either is non-zero.
    * ``--canaries-only`` restricts the corpus pass to the canary ayat
      (bounded CI); default is the full corpus.
    * ``--surahs``/``--profiles`` restrict the diff scope.

``--capture-v3-golden DIR``
    Writes the v3 golden snapshot (per-profile hashes/counts + canary vectors,
    schema ``tajweed-v3-golden/1``) and Hafs trace golden snapshots
    (``DIR/trace/``) for the six contract ayat. Only writes under DIR
    (normally ``test/golden/engine``).

``--capture-traces DIR``
    Writes only the trace golden snapshots into DIR.

Exit codes
----------
0 pass / capture ok
1 failures (unlisted diffs, stale entries, baseline/golden inconsistency, ...)
2 usage error
3 v3 surface unavailable (or required baseline missing), unless
  ``--allow-unavailable`` (returns 0).
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import capture_v23_snapshot as cap  # noqa: E402
import sweep_v3 as sv  # noqa: E402

SNAPSHOT_DIR = ROOT / "test" / "golden" / "v2_3_1_extended"
GOLDEN_V3_DIR = ROOT / "test" / "golden" / "engine"
GOLDEN_DIR = ROOT / "test" / "golden"
ALLOWLIST_DIR = ROOT / "docs"

TRACE_AYAT: Tuple[Tuple[int, int], ...] = (
    (2, 2), (2, 62), (10, 51), (11, 41), (2, 25), (1, 1),
)
TRACE_LEVELS: Tuple[str, ...] = ("matched", "full")

V2_3_ALLOWLIST_NAME = "allowlist_v3_vs_v2_3.json"
HAFS_ALLOWLIST_NAME = "allowlist_hafs_v3_vs_v2.json"

# Canonical riwayat order (mirrors riwayat.registry.CANONICAL_ORDER).
ALL_RIWAYAT: Tuple[str, ...] = (
    "qalun", "warsh", "bazzi", "qunbul", "duri_abu_amr", "susi", "hisham",
    "ibn_dhakwan", "shubah", "hafs", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz", "ruways",
    "rawh", "ishaq", "idris",
)
EXTENDED_RIWAYAT: Tuple[str, ...] = tuple(r for r in ALL_RIWAYAT if r != "hafs")

_KIND_ALIASES = {
    "vector": "vector_diff",
    "vector_diff": "vector_diff",
    "vector-diff": "vector_diff",
    "token": "vector_diff",
    "sura": "sura_hash",
    "sura_hash": "sura_hash",
    "sura-hash": "sura_hash",
    "hash": "sura_hash",
    "corpus": "sura_hash",
    "face": "face_diff",
    "faces": "face_diff",
    "face_diff": "face_diff",
    "optional_face": "face_diff",
    "optional_faces": "face_diff",
    "metadata": "metadata_diff",
    "metadata_diff": "metadata_diff",
    "meta": "metadata_diff",
    "words": "words_diff",
    "words_diff": "words_diff",
    "word_boundary": "words_diff",
    "variant": "variant_indices_diff",
    "variant_indices": "variant_indices_diff",
    "variant_indices_diff": "variant_indices_diff",
    "shape": "shape",
    "text": "text_diff",
    "text_diff": "text_diff",
    "presence": "canary_presence",
    "canary_presence": "canary_presence",
}


def _norm_kind(value: Any) -> Optional[str]:
    if value is None:
        return None
    return _KIND_ALIASES.get(str(value).strip().lower(), str(value).strip().lower())


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------


def _load_gz_json(path: Path) -> Any:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def _load_npz_map(path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with np.load(path) as data:
        for key in data.files:
            out[key] = np.asarray(data[key], dtype=np.int8)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _short(obj: Any, limit: int = 400) -> Any:
    text = json.dumps(cap._normalize_jsonable(obj), ensure_ascii=False, sort_keys=True)
    if len(text) <= limit:
        return cap._normalize_jsonable(obj)
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "sample": text[:limit]}


# ---------------------------------------------------------------------------
# Snapshot / golden loading
# ---------------------------------------------------------------------------


def load_v2_snapshot(snapshot_dir: Path) -> Tuple[Optional[Dict[str, Any]], str]:
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.exists():
        return None, f"v2.3.1 snapshot manifest missing: {manifest_path}"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"cannot parse snapshot manifest: {exc!r}"
    if manifest.get("schema") != cap.SNAPSHOT_SCHEMA:
        return None, f"unexpected snapshot schema {manifest.get('schema')!r}"
    return manifest, ""


def load_v2_profile(snapshot_dir: Path, rid: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, np.ndarray]]:
    base_dir = snapshot_dir / ("hafs" if rid == "hafs" else "profiles")
    json_path = base_dir / f"{rid}.json.gz"
    npz_path = base_dir / f"{rid}.npz"
    if not json_path.exists():
        return None, {}
    doc = _load_gz_json(json_path)
    arrays = _load_npz_map(npz_path) if npz_path.exists() else {}
    return doc, arrays


def find_hafs_golden(explicit: Optional[Path] = None) -> Tuple[Path, Path, str]:
    """Return (json_path, npz_path, description) preferring v2_2_1 copy."""
    candidates: List[Path] = []
    if explicit is not None:
        p = Path(explicit)
        candidates.append(p / "v2_2_1" if (p / "v2_2_1").is_dir() else p)
        candidates.append(p)
    candidates.extend([GOLDEN_DIR / "v2_2_1", GOLDEN_DIR])
    for d in candidates:
        j = d / "hafs_golden.json"
        n = d / "hafs_golden.npz"
        if j.exists() and n.exists():
            desc = (
                "immutable v2.2.1 golden copy (test/golden/v2_2_1/)"
                if (GOLDEN_DIR / "v2_2_1") in (d, d.parent) or d.name == "v2_2_1"
                else "existing test/golden/hafs_golden.{json,npz} (v2.2.1 frozen content)"
            )
            return j, n, desc
    return GOLDEN_DIR / "hafs_golden.json", GOLDEN_DIR / "hafs_golden.npz", "missing"


def load_hafs_golden(json_path: Path, npz_path: Path) -> Dict[str, Any]:
    golden = json.loads(json_path.read_text(encoding="utf-8"))
    arrays = _load_npz_map(npz_path)
    layout = {
        "layout_version": golden.get("layout_version", sv.LAYOUT_VERSION_LEGACY),
        "embedding_dim": int(golden["embedding_dim"]),
        "n_letters": int(golden.get("n_letters", 41)),
        "n_harakat": int(golden.get("n_harakat", 13)),
        "n_pause": int(golden.get("n_pause", 3)),
        "n_sifat": int(golden.get("n_sifat", 6)),
        "n_rules": int(golden["n_rules"]),
        "rule_names": list(golden["rule_names"]),
        "idx_haraka_start": int(golden["idx_haraka_start"]),
        "idx_pause_start": int(golden["idx_pause_start"]),
        "idx_sifat_start": int(golden["idx_sifat_start"]),
        "idx_rule_start": int(golden["idx_rule_start"]),
    }
    doc = {
        "profile": "hafs",
        "layout": layout,
        "supported_rules": list(golden.get("rule_names", [])),
        "ayahs": None,
        "vectors": None,
        "words": None,
        "suras": {
            str(s): {
                "primary_sha256": h,
                "slice_sha256": {},
                "rule_counts_primary": {},
                "rule_counts_stop": {},
                "rule_counts_start": {},
            }
            for s, h in golden.get("sura_primary_sha256", {}).items()
        },
        "canaries": {},
        "source": "v2.2.1-golden",
    }
    # Build canary meta/arrays from golden fixtures (legacy layout).
    for key, meta in golden.get("fixtures", {}).items():
        doc["canaries"][key] = {
            "exists": True,
            "n_vectors": int(np.asarray(arrays[f"primary_{key}"]).shape[0]),
            "words": meta.get("words", []),
            "stop_indices": meta.get("stop_indices", []),
            "start_indices": meta.get("start_indices", []),
        }
    return {"doc": doc, "arrays": arrays, "golden": golden, "layout": layout}


def load_hafs_auxiliary(snapshot_dir: Path) -> Tuple[Optional[Dict[str, Any]], Dict[str, np.ndarray]]:
    json_path = snapshot_dir / "hafs" / "hafs.json.gz"
    npz_path = snapshot_dir / "hafs" / "hafs.npz"
    if not json_path.exists() or not npz_path.exists():
        return None, {}
    return _load_gz_json(json_path), _load_npz_map(npz_path)


# ---------------------------------------------------------------------------
# Allowlist loading + matching
# ---------------------------------------------------------------------------


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _parse_locator(value: Any) -> List[Tuple[int, int]]:
    """Parse fixture/sura-ayah locators into [(sura, ayah), ...]."""
    out: List[Tuple[int, int]] = []
    for item in _as_list(value):
        if isinstance(item, dict):
            if "sura" in item and "ayah" in item:
                out.append((int(item["sura"]), int(item["ayah"])))
            elif "fixture" in item:
                out.extend(_parse_locator(item["fixture"]))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((int(item[0]), int(item[1])))
        else:
            text = str(item).strip()
            for sep in ("_", ":"):
                if sep in text:
                    a, b = text.split(sep, 1)
                    try:
                        out.append((int(a), int(b)))
                    except ValueError:
                        pass
                    break
    return out


def _rule_family(value: Any) -> Set[str]:
    fams: Set[str] = set()
    for item in _as_list(value):
        if item in (None, ""):
            continue
        text = str(item).strip()
        fams.add(text)
        if "." in text:
            fams.add(text.split(".", 1)[0])
        if "/" in text:  # e.g. "madd_2/madd_munfasil"
            for p in text.split("/"):
                p = p.strip()
                if p:
                    fams.add(p)
                    fams.add(p.split(".", 1)[0])
    return fams


def normalize_allowlist_entry(
    raw: Dict[str, Any],
    *,
    default_profiles: Sequence[str] | str,
    source: str,
    index: int,
) -> Dict[str, Any]:
    profiles_val = raw.get("profile", raw.get("profiles", raw.get("riwayah")))
    if profiles_val is None:
        profiles: Any = default_profiles
    else:
        profiles = profiles_val
    if profiles == "*" or profiles == "all":
        profiles_set = set(ALL_RIWAYAT)
    else:
        profiles_set = {str(p).strip() for p in _as_list(profiles) if str(p).strip()}
        if "extended" in profiles_set:
            profiles_set.discard("extended")
            profiles_set |= set(EXTENDED_RIWAYAT)

    rule_fams = set()
    for key in ("rule", "rules", "rule_id", "rule_ids", "rule_family", "rule_families"):
        rule_fams |= _rule_family(raw.get(key))

    slices: Set[str] = set()
    for key in ("slice", "slices", "field", "fields"):
        for v in _as_list(raw.get(key)):
            if v is not None and str(v).strip():
                slices.add(str(v).strip())
    # Allow a rule name / vector_rule in "slice" to act as a rule constraint.
    for s in list(slices):
        if s in sv.EXTENDED_RULE_NAMES:
            rule_fams.add(s)

    streams: Set[str] = set()
    for key in ("stream", "streams"):
        for v in _as_list(raw.get(key)):
            if v is not None:
                streams.add(str(v).strip().lower())
    if raw.get("variant") in ("stop", "start"):
        streams.add(str(raw["variant"]).lower())

    suras: Set[int] = set()
    for v in _as_list(raw.get("sura", raw.get("suras"))):
        try:
            suras.add(int(v))
        except (TypeError, ValueError):
            pass
    locators: Set[Tuple[int, int]] = set(
        _parse_locator(raw.get("fixture", raw.get("fixtures")))
    )
    if "sura" in raw and "ayah" in raw:
        locators.add((int(raw["sura"]), int(raw["ayah"])))
    for s, _a in locators:
        suras.add(s)

    tokens: Set[int] = set()
    for key in ("token", "tokens", "idx", "token_idx", "filtered_idx"):
        for v in _as_list(raw.get(key)):
            try:
                tokens.add(int(v))
            except (TypeError, ValueError):
                pass
    words: Set[int] = set()
    for key in ("word", "words", "word_idx", "word_index"):
        for v in _as_list(raw.get(key)):
            try:
                words.add(int(v))
            except (TypeError, ValueError):
                pass
    letters: Set[str] = {str(v) for v in _as_list(raw.get("letter", raw.get("letters"))) if v}

    allow_empty = bool(
        raw.get("allow_empty")
        or raw.get("informational")
        or str(raw.get("status", "")).lower() in ("informational", "deferred", "note", "documented")
        or raw.get("kind") in ("note", "info", "informational")
    )
    return {
        "source": source,
        "index": index,
        "raw": raw,
        "profiles": profiles_set,
        "kind": _norm_kind(raw.get("kind", raw.get("type"))),
        "rule_families": rule_fams,
        "slices": slices,
        "streams": streams,
        "suras": suras,
        "locators": locators,
        "tokens": tokens,
        "words": words,
        "letters": letters,
        "allow_empty": allow_empty,
        "defect_id": raw.get("defect_id", raw.get("defect", raw.get("defectId"))),
        "description": raw.get("description", raw.get("note", "")),
    }


def load_allowlists(
    paths: Sequence[Path],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    entries: List[Dict[str, Any]] = []
    files: List[Dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            files.append({"path": str(path), "exists": False, "entries": 0})
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            files.append({"path": str(path), "exists": True, "error": repr(exc), "entries": 0})
            continue
        raw_entries: List[Dict[str, Any]] = []
        if isinstance(obj, list):
            raw_entries = [e for e in obj if isinstance(e, dict)]
        elif isinstance(obj, dict):
            if isinstance(obj.get("entries"), list):
                raw_entries = [e for e in obj["entries"] if isinstance(e, dict)]
            elif isinstance(obj.get("allowlist"), list):
                raw_entries = [e for e in obj["allowlist"] if isinstance(e, dict)]
            elif isinstance(obj.get("profiles"), dict):
                for rid, lst in obj["profiles"].items():
                    for e in _as_list(lst):
                        if isinstance(e, dict):
                            e = dict(e)
                            e.setdefault("profile", rid)
                            raw_entries.append(e)
        name = path.name.lower()
        if "hafs" in name:
            default_profiles: Sequence[str] | str = ("hafs",)
        elif "v2_3" in name or "extended" in name:
            default_profiles = EXTENDED_RIWAYAT
        else:
            default_profiles = "*"
        for i, raw in enumerate(raw_entries):
            entries.append(
                normalize_allowlist_entry(
                    raw, default_profiles=default_profiles, source=str(path), index=i
                )
            )
        files.append({"path": str(path), "exists": True, "entries": len(raw_entries)})
    return entries, files


def _entry_profiles(entry: Dict[str, Any]) -> Set[str]:
    return set(entry["profiles"])


def entry_matches_event(entry: Dict[str, Any], event: Dict[str, Any]) -> Tuple[bool, bool]:
    """Return ``(matches, coarse)`` for an allowlist entry and a diff event.

    ``coarse`` means the entry matched but the event lacked enough detail to
    verify every constraint (e.g. a sura-level hash event matched by a
    fixture-scoped entry, or a rule event matched by a rule-constrained entry
    when the snapshot only carries counts). Coarse matches count as matched
    but are reported separately so reviewers can tighten the allowlist.
    """
    coarse = False
    if entry["kind"] is not None:
        ev_kind = _norm_kind(event.get("kind"))
        if entry["kind"] not in ("any", "*") and ev_kind != entry["kind"]:
            return False, False

    if entry["streams"]:
        ev_stream = event.get("stream")
        if ev_stream is None:
            coarse = True
        elif str(ev_stream).lower() not in entry["streams"]:
            return False, False

    if entry["slices"]:
        ev_slice = event.get("slice")
        if ev_slice is None:
            coarse = True
        elif ev_slice not in entry["slices"]:
            # allow rule name used as slice to match event rule
            if not (event.get("rule") and event.get("rule") in entry["slices"]):
                return False, False

    ev_sura = event.get("sura")
    ev_ayah = event.get("ayah")
    if entry["suras"]:
        if ev_sura is None:
            coarse = True
        elif int(ev_sura) not in entry["suras"]:
            return False, False

    if entry["locators"]:
        if ev_sura is None:
            coarse = True
        elif ev_ayah is None:
            # sura-level event: match if the entry has any locator in this sura
            if int(ev_sura) not in {s for s, _ in entry["locators"]}:
                return False, False
            coarse = True
        elif (int(ev_sura), int(ev_ayah)) not in entry["locators"]:
            return False, False
    elif entry["suras"] and ev_ayah is not None and ev_sura is not None:
        if int(ev_sura) not in entry["suras"]:
            return False, False

    if entry["rule_families"]:
        ev_rule = event.get("rule")
        if ev_rule is None:
            coarse = True
        elif str(ev_rule) not in entry["rule_families"]:
            return False, False

    if entry["tokens"]:
        ev_tok = event.get("token")
        if ev_tok is None:
            coarse = True
        elif int(ev_tok) not in entry["tokens"]:
            return False, False

    if entry["words"]:
        ev_word = event.get("word")
        if ev_word is None:
            coarse = True
        elif int(ev_word) not in entry["words"]:
            return False, False

    if entry["letters"]:
        ev_letters = set()
        for k in ("letter", "letter_v2", "letter_v3"):
            v = event.get(k)
            if v:
                ev_letters.add(str(v))
        for v in _as_list(event.get("letters")):
            if v:
                ev_letters.add(str(v))
        if not ev_letters:
            coarse = True
        elif not (ev_letters & entry["letters"]):
            return False, False

    return True, coarse


# ---------------------------------------------------------------------------
# v3 scanning helpers
# ---------------------------------------------------------------------------


def _find_word(words: Sequence[Sequence[int]], idx: int) -> Optional[int]:
    for wi, pair in enumerate(words or []):
        if len(pair) == 2 and int(pair[0]) <= idx <= int(pair[1]):
            return wi
    return None


def _decode_letter(arr: np.ndarray, i: int, layout: Dict[str, Any], letters: Sequence[str]) -> Optional[str]:
    n = int(layout["n_letters"])
    row = arr[i, :n]
    if row.sum() != 1:
        return None
    idx = int(np.argmax(row))
    return letters[idx] if idx < len(letters) else None


def _haraka_state(arr: np.ndarray, i: int, layout: Dict[str, Any]) -> Optional[int]:
    hs = int(layout["idx_haraka_start"])
    nh = int(layout["n_harakat"])
    row = arr[i, hs : hs + nh]
    if row.sum() == 0:
        return None
    return int(np.argmax(row))


def _pause_code(arr: np.ndarray, i: int, layout: Dict[str, Any]) -> int:
    ps = int(layout["idx_pause_start"])
    row = arr[i, ps : ps + 3]
    return int(round(float(row[0]))) + 2 * int(round(float(row[1]))) + 4 * int(round(float(row[2])))


def compare_arrays_to_events(
    profile: str,
    sura: int,
    ayah: int,
    v2_arr: np.ndarray,
    v3_arr: np.ndarray,
    layout: Dict[str, Any],
    letters: Sequence[str],
    *,
    stream: str = "primary",
    words_v2: Optional[Sequence[Sequence[int]]] = None,
    words_v3: Optional[Sequence[Sequence[int]]] = None,
    variant_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    v2_arr = np.asarray(v2_arr, dtype=np.int8)
    v3_arr = np.asarray(v3_arr, dtype=np.int8)
    if v2_arr.ndim == 1:
        v2_arr = v2_arr.reshape(1, -1)
    if v3_arr.ndim == 1:
        v3_arr = v3_arr.reshape(1, -1)
    if v2_arr.shape != v3_arr.shape:
        events.append(
            {
                "kind": "shape",
                "profile": profile,
                "sura": sura,
                "ayah": ayah,
                "stream": stream,
                "slice": "shape",
                "variant_index": variant_index,
                "v2_shape": list(v2_arr.shape),
                "v3_shape": list(v3_arr.shape),
            }
        )
    n = min(v2_arr.shape[0], v3_arr.shape[0])
    if n == 0:
        return events
    a = v2_arr[:n]
    b = v3_arr[:n]
    n_letters = int(layout["n_letters"])
    hs = int(layout["idx_haraka_start"])
    nh = int(layout["n_harakat"])
    ps = int(layout["idx_pause_start"])
    ss = int(layout["idx_sifat_start"])
    rs = int(layout["idx_rule_start"])
    rule_names = list(layout["rule_names"])
    rn = len(rule_names)

    diff_rows = np.flatnonzero((a != b).any(axis=1))
    for i in diff_rows:
        i = int(i)
        l2 = _decode_letter(a, i, layout, letters)
        l3 = _decode_letter(b, i, layout, letters)
        w2 = _find_word(words_v2 or [], i)
        w3 = _find_word(words_v3 or [], i)
        word = w3 if w3 is not None else w2
        base = {
            "kind": "vector_diff",
            "profile": profile,
            "sura": sura,
            "ayah": ayah,
            "token": i,
            "word": word,
            "stream": stream,
            "letter": l3 if l3 is not None else l2,
            "letter_v2": l2,
            "letter_v3": l3,
        }
        if variant_index is not None:
            base["variant_index"] = int(variant_index)
        if not np.array_equal(a[i, :n_letters], b[i, :n_letters]):
            events.append({**base, "slice": "letters", "before": l2, "after": l3})
        if not np.array_equal(a[i, hs : hs + nh], b[i, hs : hs + nh]):
            events.append(
                {
                    **base,
                    "slice": "haraka",
                    "before": _haraka_state(a, i, layout),
                    "after": _haraka_state(b, i, layout),
                }
            )
        if not np.array_equal(a[i, ps : ps + 3], b[i, ps : ps + 3]):
            events.append(
                {
                    **base,
                    "slice": "pause",
                    "before": _pause_code(a, i, layout),
                    "after": _pause_code(b, i, layout),
                }
            )
        if not np.array_equal(a[i, ss : ss + 6], b[i, ss : ss + 6]):
            events.append(
                {
                    **base,
                    "slice": "sifat",
                    "before": [int(x) for x in a[i, ss : ss + 6]],
                    "after": [int(x) for x in b[i, ss : ss + 6]],
                }
            )
        if not np.array_equal(a[i, rs : rs + rn], b[i, rs : rs + rn]):
            for j, name in enumerate(rule_names):
                if a[i, rs + j] != b[i, rs + j]:
                    events.append(
                        {
                            **base,
                            "slice": "rules",
                            "rule": name,
                            "before": bool(a[i, rs + j]),
                            "after": bool(b[i, rs + j]),
                        }
                    )
    return events


def _extra_rule_events(
    profile: str,
    sura: int,
    ayah: int,
    raw_v3: np.ndarray,
    layout_v3: Dict[str, Any],
    legacy_names: Sequence[str],
    letters: Sequence[str],
    *,
    stream: str = "primary",
    words: Optional[Sequence[Sequence[int]]] = None,
    variant_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Events for v3 rules absent from the legacy 23-rule layout (e.g. sakt)."""
    events: List[Dict[str, Any]] = []
    raw_v3 = np.asarray(raw_v3, dtype=np.int8)
    if raw_v3.ndim != 2 or raw_v3.shape[0] == 0:
        return events
    rs = int(layout_v3["idx_rule_start"])
    names = list(layout_v3["rule_names"])
    legacy = set(legacy_names)
    new_cols = [(j, name) for j, name in enumerate(names) if name not in legacy]
    if not new_cols:
        return events
    for i in range(raw_v3.shape[0]):
        for j, name in new_cols:
            if raw_v3[i, rs + j] > 0:
                l3 = _decode_letter(raw_v3, i, layout_v3, letters)
                events.append(
                    {
                        "kind": "vector_diff",
                        "profile": profile,
                        "sura": sura,
                        "ayah": ayah,
                        "token": i,
                        "word": _find_word(words or [], i),
                        "stream": stream,
                        "letter": l3,
                        "letter_v2": None,
                        "letter_v3": l3,
                        "slice": "rules",
                        "rule": name,
                        "before": False,
                        "after": True,
                        "new_rule": True,
                        **({"variant_index": int(variant_index)} if variant_index is not None else {}),
                    }
                )
    return events


def _sura_events(
    profile: str,
    sura: int,
    v2s: Optional[Dict[str, Any]],
    v3s: Optional[Dict[str, Any]],
    rule_names: Sequence[str],
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    if v2s is None or v3s is None:
        events.append(
            {
                "kind": "shape",
                "profile": profile,
                "sura": sura,
                "slice": "shape",
                "detail": "sura present in only one side",
            }
        )
        return events

    for field in ("ayahs", "vectors", "words", "stop_vectors", "start_vectors"):
        v2v = v2s.get(field)
        v3v = v3s.get(field)
        if v2v is None or v3v is None:
            continue
        if int(v2v) != int(v3v):
            if field == "words":
                events.append(
                    {
                        "kind": "sura_hash",
                        "stream": "primary",
                        "slice": "words",
                        "profile": profile,
                        "sura": sura,
                        "v2_count": int(v2v),
                        "v3_count": int(v3v),
                    }
                )
            else:
                events.append(
                    {
                        "kind": "shape",
                        "profile": profile,
                        "sura": sura,
                        "slice": field,
                        "v2_count": int(v2v),
                        "v3_count": int(v3v),
                    }
                )

    if v2s.get("primary_sha256") != v3s.get("primary_sha256"):
        v2sl = v2s.get("slice_sha256") or {}
        v3sl = v3s.get("slice_sha256") or {}
        changed: List[str] = []
        for sl in ("letters", "haraka", "pause", "sifat", "rules"):
            if sl in v2sl and sl in v3sl:
                if v2sl[sl] != v3sl[sl]:
                    changed.append(sl)
            else:
                changed.append(sl)
        if not changed:
            changed = ["primary"]
        deltas2 = v2s.get("rule_counts_primary") or {}
        deltas3 = v3s.get("rule_counts_primary") or {}
        for sl in changed:
            if sl == "rules" and (v2sl or v3sl):
                attributed = []
                for name in rule_names:
                    d = int(deltas3.get(name, 0)) - int(deltas2.get(name, 0))
                    if d:
                        attributed.append((name, d))
                if attributed:
                    for name, d in attributed:
                        events.append(
                            {
                                "kind": "sura_hash",
                                "stream": "primary",
                                "slice": "rules",
                                "rule": name,
                                "profile": profile,
                                "sura": sura,
                                "delta": d,
                                "v2_count": int(deltas2.get(name, 0)),
                                "v3_count": int(deltas3.get(name, 0)),
                            }
                        )
                else:
                    events.append(
                        {
                            "kind": "sura_hash",
                            "stream": "primary",
                            "slice": "rules",
                            "rule": None,
                            "rule_attribution": "counts_unchanged",
                            "profile": profile,
                            "sura": sura,
                        }
                    )
            else:
                events.append(
                    {
                        "kind": "sura_hash",
                        "stream": "primary",
                        "slice": sl,
                        "profile": profile,
                        "sura": sura,
                    }
                )

    for stream, hkey, ckey in (
        ("stop", "stop_sha256", "rule_counts_stop"),
        ("start", "start_sha256", "rule_counts_start"),
    ):
        if v2s.get(hkey) != v3s.get(hkey):
            c2 = v2s.get(ckey) or {}
            c3 = v3s.get(ckey) or {}
            attributed = []
            for name in rule_names:
                d = int(c3.get(name, 0)) - int(c2.get(name, 0))
                if d:
                    attributed.append((name, d))
            if attributed:
                for name, d in attributed:
                    events.append(
                        {
                            "kind": "sura_hash",
                            "stream": stream,
                            "slice": "rules",
                            "rule": name,
                            "profile": profile,
                            "sura": sura,
                            "delta": d,
                            "v2_count": int(c2.get(name, 0)),
                            "v3_count": int(c3.get(name, 0)),
                        }
                    )
            else:
                events.append(
                    {
                        "kind": "sura_hash",
                        "stream": stream,
                        "slice": f"{stream}_vector",
                        "rule": None,
                        "profile": profile,
                        "sura": sura,
                    }
                )
    return events


def _canary_meta_arrays(
    doc: Dict[str, Any], arrays: Dict[str, np.ndarray], key: str
) -> Dict[str, Any]:
    canaries = doc.get("canaries") or {}
    if key not in canaries:
        return {"recorded": False, "exists": False, "primary": None, "stop": {}, "start": {}, "meta": {}}
    meta = canaries[key] or {"exists": False}
    if not meta.get("exists"):
        return {"recorded": True, "exists": False, "primary": None, "stop": {}, "start": {}, "meta": meta}
    primary = arrays.get(f"primary_{key}")
    stop_idx = list(meta.get("stop_indices", []))
    start_idx = list(meta.get("start_indices", []))
    stop_arr = arrays.get(f"stop_vec_{key}")
    start_arr = arrays.get(f"start_vec_{key}")
    stop = {
        int(idx): np.asarray(stop_arr[pos], dtype=np.int8)
        for pos, idx in enumerate(stop_idx)
        if stop_arr is not None and pos < len(stop_arr)
    }
    start = {
        int(idx): np.asarray(start_arr[pos], dtype=np.int8)
        for pos, idx in enumerate(start_idx)
        if start_arr is not None and pos < len(start_arr)
    }
    return {
        "recorded": True,
        "exists": True,
        "primary": np.asarray(primary, dtype=np.int8) if primary is not None else np.zeros((0, 0), dtype=np.int8),
        "stop": stop,
        "start": start,
        "meta": meta,
    }


def _compare_canaries(
    profile: str,
    v2_doc: Dict[str, Any],
    v2_arrays: Dict[str, np.ndarray],
    v3_doc: Dict[str, Any],
    v3_arrays: Dict[str, np.ndarray],
    layout_v2: Dict[str, Any],
    layout_v3: Dict[str, Any],
    letters_v3: Sequence[str],
    *,
    is_hafs: bool = False,
    raw_v3_arrays: Optional[Dict[str, np.ndarray]] = None,
    raw_layout_v3: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    keys = sorted(set(v2_doc.get("canaries", {})) | set(v3_doc.get("canaries", {})))
    all_rule_names = list(layout_v3["rule_names"])
    for key in keys:
        try:
            sura_s, ayah_s = key.split("_", 1)
            sura, ayah = int(sura_s), int(ayah_s)
        except Exception:
            continue
        a = _canary_meta_arrays(v2_doc, v2_arrays, key)
        b = _canary_meta_arrays(v3_doc, v3_arrays, key)
        if not a.get("recorded") or not b.get("recorded"):
            continue
        if a["exists"] != b["exists"]:
            events.append(
                {
                    "kind": "canary_presence",
                    "profile": profile,
                    "sura": sura,
                    "ayah": ayah,
                    "v2": bool(a["exists"]),
                    "v3": bool(b["exists"]),
                }
            )
            continue
        if not a["exists"]:
            continue
        meta2, meta3 = a["meta"], b["meta"]
        words2 = meta2.get("words", [])
        words3 = meta3.get("words", [])
        extra: List[Dict[str, Any]] = []
        if raw_v3_arrays is not None and raw_layout_v3 is not None:
            legacy_names = list(layout_v2["rule_names"])
            raw_primary = raw_v3_arrays.get(f"primary_{key}")
            if raw_primary is not None and a["primary"].shape[0] == raw_primary.shape[0]:
                # raw v3 primary has 97 dims; project events only for new rules
                extra += _extra_rule_events(
                    profile, sura, ayah, raw_primary, raw_layout_v3, legacy_names,
                    letters_v3, stream="primary", words=words3,
                )
            raw_stop = raw_v3_arrays.get(f"stop_vec_{key}")
            for pos, idx in enumerate(meta3.get("stop_indices", [])):
                if raw_stop is not None and pos < len(raw_stop):
                    extra += _extra_rule_events(
                        profile, sura, ayah, np.asarray(raw_stop[pos], dtype=np.int8),
                        raw_layout_v3, legacy_names, letters_v3, stream="stop",
                        words=words3, variant_index=int(idx),
                    )
            raw_start = raw_v3_arrays.get(f"start_vec_{key}")
            for pos, idx in enumerate(meta3.get("start_indices", [])):
                if raw_start is not None and pos < len(raw_start):
                    extra += _extra_rule_events(
                        profile, sura, ayah, np.asarray(raw_start[pos], dtype=np.int8),
                        raw_layout_v3, legacy_names, letters_v3, stream="start",
                        words=words3, variant_index=int(idx),
                    )

        if a["primary"].ndim != 2 or a["primary"].size == 0:
            pass
        else:
            if b["primary"] is not None and b["primary"].ndim == 2:
                events += compare_arrays_to_events(
                    profile, sura, ayah, a["primary"], b["primary"],
                    layout_v2, letters_v3, stream="primary",
                    words_v2=words2, words_v3=words3,
                )
            else:
                events.append(
                    {
                        "kind": "shape", "profile": profile, "sura": sura, "ayah": ayah,
                        "stream": "primary", "slice": "shape",
                    }
                )

        # words
        if [list(w) for w in words2] != [list(w) for w in words3]:
            events.append(
                {
                    "kind": "words_diff",
                    "profile": profile,
                    "sura": sura,
                    "ayah": ayah,
                    "before": [list(w) for w in words2],
                    "after": [list(w) for w in words3],
                }
            )

        # stop/start variants
        for stream, amap, bmap, idx_key in (
            ("stop", a["stop"], b["stop"], "stop_indices"),
            ("start", a["start"], b["start"], "start_indices"),
        ):
            idx2 = set(amap)
            idx3 = set(bmap)
            if idx2 != idx3:
                events.append(
                    {
                        "kind": "variant_indices_diff",
                        "profile": profile,
                        "sura": sura,
                        "ayah": ayah,
                        "stream": stream,
                        "before": sorted(idx2),
                        "after": sorted(idx3),
                    }
                )
            for idx in sorted(idx2 & idx3):
                events += compare_arrays_to_events(
                    profile, sura, ayah, amap[idx], bmap[idx], layout_v2, letters_v3,
                    stream=stream, words_v2=words2, words_v3=words3, variant_index=idx,
                )
        events += extra

        # optional faces (only when the reference recorded them)
        f2 = meta2.get("optional_faces")
        f3 = meta3.get("optional_faces")
        if f2 is not None and f3 is not None and f2 != f3:
            # Emit per (idx, rule) where possible for precise locators.
            idxs = sorted(set(f2) | set(f3), key=lambda x: int(x) if str(x).isdigit() else 0)
            emitted = False
            for idx_s in idxs:
                e2 = f2.get(idx_s)
                e3 = f3.get(idx_s)
                if e2 == e3:
                    continue
                emitted = True
                try:
                    idx_i = int(idx_s)
                except ValueError:
                    idx_i = None
                letter = None
                if idx_i is not None and b["primary"] is not None and idx_i < b["primary"].shape[0]:
                    letter = _decode_letter(b["primary"], idx_i, layout_v2, letters_v3)
                rules = set()
                for ent in (e2 or []) + (e3 or []):
                    if isinstance(ent, dict) and ent.get("rule"):
                        rules.add(str(ent["rule"]))
                events.append(
                    {
                        "kind": "face_diff",
                        "profile": profile,
                        "sura": sura,
                        "ayah": ayah,
                        "token": idx_i,
                        "letter": letter,
                        "rule": None,
                        "face_rules": sorted(rules),
                        "slice": "faces",
                        "before": _short(e2),
                        "after": _short(e3),
                    }
                )
            if not emitted:
                events.append(
                    {
                        "kind": "face_diff", "profile": profile, "sura": sura, "ayah": ayah,
                        "slice": "faces", "before": _short(f2), "after": _short(f3),
                    }
                )

        # rule metadata (only when the reference recorded it)
        m2 = meta2.get("rule_metadata")
        m3 = meta3.get("rule_metadata")
        if m2 is not None and m3 is not None and m2 != m3:
            keys_m = sorted(set(m2) | set(m3), key=lambda x: int(x) if str(x).isdigit() else 0)
            for idx_s in keys_m:
                d2 = m2.get(idx_s) or {}
                d3 = m3.get(idx_s) or {}
                if d2 == d3:
                    continue
                changed_keys = sorted(
                    k for k in set(d2) | set(d3) if d2.get(k) != d3.get(k)
                )
                try:
                    idx_i = int(idx_s)
                except ValueError:
                    idx_i = None
                letter = None
                if idx_i is not None and b["primary"] is not None and idx_i < b["primary"].shape[0]:
                    letter = _decode_letter(b["primary"], idx_i, layout_v2, letters_v3)
                events.append(
                    {
                        "kind": "metadata_diff",
                        "profile": profile,
                        "sura": sura,
                        "ayah": ayah,
                        "token": idx_i,
                        "letter": letter,
                        "slice": "metadata",
                        "changed_keys": changed_keys,
                        "before": _short(d2),
                        "after": _short(d3),
                    }
                )

        # effective text
        t2, t3 = meta2.get("text"), meta3.get("text")
        if t2 is not None and t3 is not None and t2 != t3:
            ev = {
                "kind": "text_diff",
                "profile": profile,
                "sura": sura,
                "ayah": ayah,
                "slice": "text",
                "before": t2,
                "after": t3,
            }
            if is_hafs:
                ev["informational"] = True
            events.append(ev)
    return events


# ---------------------------------------------------------------------------
# Hafs projection scanner
# ---------------------------------------------------------------------------


def _project_hafs_vectors(
    raw: np.ndarray, layout_v3: Dict[str, Any], layout_legacy: Dict[str, Any]
) -> np.ndarray:
    """Project v3 97-dim Hafs vectors onto the legacy 86-dim layout."""
    raw = np.asarray(raw, dtype=np.int8)
    if raw.ndim != 2 or raw.shape[0] == 0:
        return np.zeros((raw.shape[0] if raw.ndim == 2 else 0, int(layout_legacy["embedding_dim"])), dtype=np.int8)
    proj = np.zeros((raw.shape[0], int(layout_legacy["embedding_dim"])), dtype=np.int8)
    # common letter/haraka/pause/sifat slices (identical offsets in both layouts)
    n_letters = int(layout_legacy["n_letters"])
    hs = int(layout_legacy["idx_haraka_start"])
    ps = int(layout_legacy["idx_pause_start"])
    ss = int(layout_legacy["idx_sifat_start"])
    rs_legacy = int(layout_legacy["idx_rule_start"])
    rs_v3 = int(layout_v3["idx_rule_start"])
    proj[:, :n_letters] = raw[:, :n_letters]
    proj[:, hs:ps] = raw[:, hs:ps]
    proj[:, ps:ss] = raw[:, ps:ss]
    proj[:, ss:rs_legacy] = raw[:, ss:rs_legacy]
    v3_names = list(layout_v3["rule_names"])
    v3_index = {name: i for i, name in enumerate(v3_names)}
    for j, name in enumerate(layout_legacy["rule_names"]):
        if name in v3_index:
            proj[:, rs_legacy + j] = raw[:, rs_v3 + v3_index[name]]
    return proj


def scan_hafs_v3(
    emb: Any,
    canaries: Sequence[Tuple[int, int]],
    layout_v3: Dict[str, Any],
    layout_legacy: Dict[str, Any],
    letters_v3: Sequence[str],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Scan v3 Hafs: projected doc/arrays (legacy 86-dim) + raw 97-dim canaries."""
    canary_set = {(int(s), int(a)) for s, a in canaries}
    sura_map = sv.iter_profile_ayats(emb)
    dim_v3 = int(layout_v3["embedding_dim"])
    dim_legacy = int(layout_legacy["embedding_dim"])
    n_rules_v3 = int(layout_v3["n_rules"])
    n_rules_legacy = int(layout_legacy["n_rules"])
    v3_rule_names = list(layout_v3["rule_names"])
    legacy_names = list(layout_legacy["rule_names"])
    new_rule_names = [n for n in v3_rule_names if n not in set(legacy_names)]
    new_rule_idxs = [v3_rule_names.index(n) for n in new_rule_names]

    suras_out: Dict[str, Any] = {}
    canary_meta: Dict[str, Any] = {}
    proj_arrays: Dict[str, np.ndarray] = {}
    raw_arrays: Dict[str, np.ndarray] = {}
    extra_counts: Dict[str, Dict[str, int]] = {}

    total_ayahs = total_vectors = total_words = total_stop = total_start = 0
    totals_p = np.zeros(n_rules_legacy, dtype=np.int64)
    totals_s = np.zeros(n_rules_legacy, dtype=np.int64)
    totals_t = np.zeros(n_rules_legacy, dtype=np.int64)
    t0 = time.perf_counter()

    for sura, ayats in sura_map:
        prim_chunks: List[np.ndarray] = []
        s_p = np.zeros(n_rules_legacy, dtype=np.int64)
        s_s = np.zeros(n_rules_legacy, dtype=np.int64)
        s_t = np.zeros(n_rules_legacy, dtype=np.int64)
        stop_h = hashlib.sha256()
        start_h = hashlib.sha256()
        s_vecs = s_words = s_stop = s_start = 0
        s_extra = np.zeros(len(new_rule_names), dtype=np.int64)
        for ayah in ayats:
            result = emb.text_to_embedding(sura, ayah)
            raw, raw8 = sv.extract_primary_array(result, dim_v3)
            proj = _project_hafs_vectors(raw8, layout_v3, layout_legacy)
            n = raw8.shape[0]
            words = [[int(a), int(b)] for a, b in getattr(result, "words", [])]
            stop_idx, stop_raw = sv.variants_to_arrays(
                getattr(result, "stop_variants", {}) or {}, dim_v3
            )
            start_idx, start_raw = sv.variants_to_arrays(
                getattr(result, "start_variants", {}) or {}, dim_v3
            )
            stop_proj = _project_hafs_vectors(stop_raw, layout_v3, layout_legacy) if stop_raw.size else np.zeros((0, dim_legacy), dtype=np.int8)
            start_proj = _project_hafs_vectors(start_raw, layout_v3, layout_legacy) if start_raw.size else np.zeros((0, dim_legacy), dtype=np.int8)
            prim_chunks.append(proj)
            sv.add_rule_counts(s_p, proj, layout_legacy)
            sv.add_rule_counts(s_s, stop_proj, layout_legacy)
            sv.add_rule_counts(s_t, start_proj, layout_legacy)
            sv.update_variant_hash(stop_h, stop_idx, stop_proj)
            sv.update_variant_hash(start_h, start_idx, start_proj)
            for i, j in enumerate(new_rule_idxs):
                if n:
                    s_extra[i] += int((raw8[:, int(layout_v3["idx_rule_start"]) + j] > 0).sum())
                if stop_raw.size:
                    s_extra[i] += int((stop_raw[:, int(layout_v3["idx_rule_start"]) + j] > 0).sum())
                if start_raw.size:
                    s_extra[i] += int((start_raw[:, int(layout_v3["idx_rule_start"]) + j] > 0).sum())
            s_vecs += n
            s_words += len(words)
            s_stop += len(stop_idx)
            s_start += len(start_idx)
            key = f"{sura}_{ayah}"
            if (sura, ayah) in canary_set:
                meta = {
                    "exists": True,
                    "n_vectors": n,
                    "words": words,
                    "stop_indices": stop_idx,
                    "start_indices": start_idx,
                    "optional_faces": cap._normalize_jsonable(
                        cap._optional_faces_for(emb, result, sura, ayah)
                    ),
                    "rule_metadata": cap._normalize_jsonable(
                        getattr(result, "rule_metadata", {}) or {}
                    ),
                }
                try:
                    meta["text"] = emb.get_text(sura, ayah)
                except Exception:
                    meta["text"] = None
                canary_meta[key] = meta
                proj_arrays[f"primary_{key}"] = proj
                proj_arrays[f"stop_vec_{key}"] = stop_proj
                proj_arrays[f"start_vec_{key}"] = start_proj
                raw_arrays[f"primary_{key}"] = raw8
                raw_arrays[f"stop_vec_{key}"] = stop_raw
                raw_arrays[f"start_vec_{key}"] = start_raw

        sura_arr = np.concatenate(prim_chunks, axis=0) if prim_chunks else np.zeros((0, dim_legacy), dtype=np.int8)
        suras_out[str(sura)] = {
            "ayahs": len(ayats),
            "vectors": s_vecs,
            "words": s_words,
            "stop_vectors": s_stop,
            "start_vectors": s_start,
            "primary_sha256": sv.sha256_primary(sura_arr),
            "slice_sha256": sv.slice_sha256(sura_arr, layout_legacy),
            "stop_sha256": stop_h.hexdigest(),
            "start_sha256": start_h.hexdigest(),
            "rule_counts_primary": sv.counts_to_dict(s_p, legacy_names),
            "rule_counts_stop": sv.counts_to_dict(s_s, legacy_names),
            "rule_counts_start": sv.counts_to_dict(s_t, legacy_names),
        }
        extra_counts[str(sura)] = {
            name: int(s_extra[i]) for i, name in enumerate(new_rule_names) if int(s_extra[i]) > 0
        }
        total_ayahs += len(ayats)
        total_vectors += s_vecs
        total_words += s_words
        total_stop += s_stop
        total_start += s_start
        totals_p += s_p
        totals_s += s_s
        totals_t += s_t

    for s, a in canaries:
        key = f"{s}_{a}"
        if key not in canary_meta:
            canary_meta[key] = {"exists": False}

    doc = {
        "profile": "hafs",
        "layout": layout_legacy,
        "supported_rules": list(getattr(emb, "riwayah_info", {}).get("supported_rules", []) or []),
        "ayahs": total_ayahs,
        "vectors": total_vectors,
        "words": total_words,
        "stop_vectors": total_stop,
        "start_vectors": total_start,
        "rule_counts_primary": sv.counts_to_dict(totals_p, legacy_names),
        "rule_counts_stop": sv.counts_to_dict(totals_s, legacy_names),
        "rule_counts_start": sv.counts_to_dict(totals_t, legacy_names),
        "signature": sv.corpus_signature(
            {k: v["primary_sha256"] for k, v in suras_out.items()}
        ),
        "suras": suras_out,
        "canaries": canary_meta,
        "extra_rule_counts": extra_counts,
        "capture_seconds": round(time.perf_counter() - t0, 3),
    }
    return doc, proj_arrays, raw_arrays, {}


# ---------------------------------------------------------------------------
# v3 golden + trace capture
# ---------------------------------------------------------------------------


def _trace_to_dict(trace: Any) -> Any:
    if trace is None:
        return None
    if isinstance(trace, dict):
        return cap._normalize_jsonable(trace)
    to_dict = getattr(trace, "to_dict", None)
    if callable(to_dict):
        return cap._normalize_jsonable(to_dict())
    if dataclasses.is_dataclass(trace):
        return cap._normalize_jsonable(dataclasses.asdict(trace))
    try:
        from tajweed_embeddings.kernel.trace import trace_to_dict as _ttd

        return cap._normalize_jsonable(_ttd(trace))
    except Exception:
        pass
    try:
        return cap._normalize_jsonable(dict(trace))
    except Exception:
        return {"unserialisable": repr(trace)}


def capture_trace_goldens(
    out_dir: Path,
    *,
    profile: str = "hafs",
    ayat: Sequence[Tuple[int, int]] = TRACE_AYAT,
    levels: Sequence[str] = TRACE_LEVELS,
) -> Tuple[int, Dict[str, Any]]:
    unavailable = sv.v3_unavailable_reasons()
    if unavailable:
        return 3, {"status": "UNAVAILABLE", "unavailable": unavailable}
    try:
        from tajweed_embeddings import TajweedEmbedder

        emb = TajweedEmbedder(profile, trace=True)
    except Exception as exc:
        return 1, {"status": "FAIL", "error": f"cannot construct trace embedder: {exc!r}"}
    out_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    failures: List[Dict[str, Any]] = []
    for sura, ayah in ayat:
        for level in levels:
            key = f"{sura}_{ayah}"
            try:
                result = emb.text_to_embedding(sura, ayah, trace=level)
                trace = getattr(result, "trace", None)
                if trace is None:
                    trace = getattr(emb, "last_trace", None)
                doc = _trace_to_dict(trace)
                if doc is None:
                    failures.append({"key": key, "level": level, "error": "no trace document"})
                    continue
                payload = {
                    "schema": "tajweed-trace-golden/1",
                    "profile": profile,
                    "sura": sura,
                    "ayah": ayah,
                    "level": level,
                    "trace": doc,
                }
                path = out_dir / f"{key}.{level}.json"
                path.write_text(
                    json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                files[path.name] = _sha256_file(path)
            except Exception as exc:
                failures.append({"key": key, "level": level, "error": repr(exc)})
    manifest = {
        "schema": "tajweed-v3-trace-golden/1",
        "profile": profile,
        "ayat": [f"{s}_{a}" for s, a in ayat],
        "levels": list(levels),
        "files": files,
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }
    try:
        info = getattr(emb, "engine_info", None)
        if isinstance(info, dict):
            manifest["engine_info"] = cap._normalize_jsonable(info)
    except Exception:
        pass
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return (0 if not failures else 1), manifest


def capture_v3_golden(
    out_dir: Path,
    *,
    profiles_spec: str = "all",
    canaries: Sequence[Tuple[int, int]] = sv.CANARY_AYAT,
) -> Tuple[int, Dict[str, Any]]:
    unavailable = sv.v3_unavailable_reasons()
    if unavailable:
        return 3, {"status": "UNAVAILABLE", "unavailable": unavailable}
    from tajweed_embeddings import TajweedEmbedder
    from tajweed_embeddings.riwayat.registry import available_riwayat, resolve_riwayah

    if profiles_spec.strip().lower() == "all":
        ids = [r for r in available_riwayat()]
    else:
        ids = [resolve_riwayah(p.strip()) for p in profiles_spec.split(",") if p.strip()]
    files: Dict[str, str] = {}
    summaries: List[Dict[str, Any]] = []
    layout_v3 = None
    t0 = time.perf_counter()
    for rid in ids:
        emb = TajweedEmbedder(rid)
        if layout_v3 is None:
            layout_v3 = sv.layout_from_embedder(emb)
        doc, arrays = cap.capture_profile(emb, rid, canaries)
        json_path, npz_path = cap._write_profile(out_dir, "profiles", rid, doc, arrays)
        files[json_path.relative_to(out_dir).as_posix()] = _sha256_file(json_path)
        files[npz_path.relative_to(out_dir).as_posix()] = _sha256_file(npz_path)
        summaries.append(
            {
                "profile": rid,
                "ayahs": doc["ayahs"],
                "vectors": doc["vectors"],
                "stop_vectors": doc["stop_vectors"],
                "start_vectors": doc["start_vectors"],
                "signature": doc["signature"],
            }
        )
        print(
            f"captured v3 {rid}: ayahs={doc['ayahs']} vectors={doc['vectors']}",
            flush=True,
        )
    rc_traces, trace_manifest = capture_trace_goldens(out_dir / "trace")
    manifest = {
        "schema": "tajweed-v3-golden/1",
        "version": "3.0.0",
        "description": "v3 golden snapshot (all profiles, per-sura hashes/counts + canary vectors) + Hafs trace goldens",
        "layout": layout_v3,
        "canaries": [f"{s}_{a}" for s, a in canaries],
        "hash_spec": sv.HASH_SPEC,
        "profiles": ids,
        "files": files,
        "trace": {
            "manifest": "trace/manifest.json",
            "status": trace_manifest.get("status"),
            "files": trace_manifest.get("files", {}),
        },
        "profile_summaries": summaries,
        "totals": {
            "profiles": len(ids),
            "ayahs": sum(p["ayahs"] for p in summaries),
            "vectors": sum(p["vectors"] for p in summaries),
            "capture_seconds": round(time.perf_counter() - t0, 2),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    ok = rc_traces == 0
    print(
        f"v3 golden {'PASS' if ok else 'FAIL'}: {out_dir} profiles={len(ids)} "
        f"ayahs={manifest['totals']['ayahs']} vectors={manifest['totals']['vectors']}"
    )
    return (0 if ok else 1), manifest


# ---------------------------------------------------------------------------
# Profile diff + allowlist evaluation
# ---------------------------------------------------------------------------


class ProfileAccumulator:
    def __init__(self, profile: str, kind: str, entries: List[Dict[str, Any]]):
        self.profile = profile
        self.kind = kind
        self.entries = [e for e in entries if profile in _entry_profiles(e)]
        self.entry_hits = [0] * len(self.entries)
        self.entry_coarse_hits = [0] * len(self.entries)
        self.events_total = 0
        self.matched = 0
        self.coarse = 0
        self.unlisted = 0
        self.unlisted_groups: Dict[str, Dict[str, Any]] = {}
        self.samples: List[Dict[str, Any]] = []
        self.matched_samples: List[Dict[str, Any]] = []
        self.event_kinds: Dict[str, int] = {}
        self.info_text_diffs = 0
        self.info_samples: List[Dict[str, Any]] = []

    def add_events(self, events: List[Dict[str, Any]]) -> None:
        for ev in events:
            self.events_total += 1
            kind = str(ev.get("kind"))
            self.event_kinds[kind] = self.event_kinds.get(kind, 0) + 1
            if ev.get("informational"):
                self.info_text_diffs += 1
                if len(self.info_samples) < 10:
                    self.info_samples.append(ev)
                continue
            matched_idx: List[int] = []
            coarse_any = False
            for i, entry in enumerate(self.entries):
                ok, coarse = entry_matches_event(entry, ev)
                if ok:
                    matched_idx.append(i)
                    if coarse:
                        coarse_any = True
            if matched_idx:
                self.matched += 1
                if coarse_any:
                    self.coarse += 1
                for i in matched_idx:
                    self.entry_hits[i] += 1
                    if coarse_any:
                        self.entry_coarse_hits[i] += 1
                if len(self.matched_samples) < 25:
                    self.matched_samples.append(
                        {
                            "event": _short(ev, 300),
                            "matched_entries": [
                                {
                                    "source": self.entries[i]["source"],
                                    "index": self.entries[i]["index"],
                                    "defect_id": self.entries[i]["defect_id"],
                                    "description": self.entries[i]["description"],
                                }
                                for i in matched_idx[:5]
                            ],
                        }
                    )
            else:
                self.unlisted += 1
                sig = self._signature(ev)
                grp = self.unlisted_groups.setdefault(
                    sig, {"count": 0, "sample": _short(ev, 300), "sur": []}
                )
                grp["count"] += 1
                if len(grp["sur"]) < 12:
                    grp["sur"].append(
                        {
                            "sura": ev.get("sura"),
                            "ayah": ev.get("ayah"),
                            "token": ev.get("token"),
                            "letter": ev.get("letter"),
                        }
                    )
                if len(self.samples) < 25:
                    self.samples.append(_short(ev, 400))

    @staticmethod
    def _signature(ev: Dict[str, Any]) -> str:
        return "|".join(
            str(x)
            for x in (
                ev.get("kind"),
                ev.get("stream"),
                ev.get("slice"),
                ev.get("rule"),
                ev.get("before") if not isinstance(ev.get("before"), (dict, list)) else None,
                ev.get("after") if not isinstance(ev.get("after"), (dict, list)) else None,
            )
        )

    def finish(self, *, check_stale: bool = True) -> Dict[str, Any]:
        stale = []
        if check_stale:
            for i, entry in enumerate(self.entries):
                if self.entry_hits[i] == 0 and not entry["allow_empty"]:
                    raw = entry["raw"]
                    stale.append(
                        {
                            "source": entry["source"],
                            "index": entry["index"],
                            "defect_id": entry["defect_id"],
                            "description": entry["description"],
                            "raw": _short(raw, 300),
                        }
                    )
        broad = []
        for i, entry in enumerate(self.entries):
            raw = entry["raw"]
            specific_keys = {
                "fixture", "fixtures", "sura", "suras", "ayah", "token", "idx",
                "word", "letter", "rule", "rule_id", "slice", "slices", "stream",
            }
            if not (set(raw) & specific_keys) and self.entry_hits[i] > 0:
                broad.append(
                    {
                        "source": entry["source"],
                        "index": entry["index"],
                        "defect_id": entry["defect_id"],
                        "hits": self.entry_hits[i],
                        "description": entry["description"],
                    }
                )
        return {
            "profile": self.profile,
            "kind": self.kind,
            "events_total": self.events_total,
            "matched": self.matched,
            "coarse_matched": self.coarse,
            "unlisted": self.unlisted,
            "unlisted_groups": list(self.unlisted_groups.values())[:50],
            "unlisted_group_count": len(self.unlisted_groups),
            "samples": self.samples,
            "matched_samples": self.matched_samples,
            "event_kinds": self.event_kinds,
            "informational_text_diffs": self.info_text_diffs,
            "informational_samples": self.info_samples,
            "entries_evaluated": len(self.entries),
            "stale_entries": stale,
            "stale_check_skipped": not check_stale,
            "broad_entries": broad,
        }


def _diff_extended_profile(
    rid: str,
    v2_doc: Dict[str, Any],
    v2_arrays: Dict[str, np.ndarray],
    acc: ProfileAccumulator,
    *,
    canaries_only: bool,
    selected_suras: Optional[Set[int]],
    canaries: Sequence[Tuple[int, int]],
    letters_v3: Sequence[str],
) -> Dict[str, Any]:
    from tajweed_embeddings import TajweedEmbedder

    emb = TajweedEmbedder(rid)
    layout_v3 = sv.layout_from_embedder(emb)
    layout_v2 = v2_doc.get("layout") or layout_v3
    if layout_v2.get("rule_names") != layout_v3.get("rule_names"):
        acc.add_events(
            [
                {
                    "kind": "shape",
                    "profile": rid,
                    "sura": None,
                    "slice": "layout",
                    "detail": "layout rule_names differ",
                }
            ]
        )
    t0 = time.perf_counter()
    if canaries_only:
        # Embed only canary ayat; still compare canary metadata/vectors.
        v3_doc = {"profile": rid, "canaries": {}, "suras": {}}
        v3_arrays: Dict[str, np.ndarray] = {}
        for sura, ayah in canaries:
            if selected_suras is not None and sura not in selected_suras:
                continue
            key = f"{sura}_{ayah}"
            try:
                result = emb.text_to_embedding(sura, ayah)
            except Exception as exc:
                v3_doc["canaries"][key] = {"exists": False, "error": repr(exc)}
                continue
            raw, arr8 = sv.extract_primary_array(result, int(layout_v3["embedding_dim"]))
            stop_idx, stop_arr = sv.variants_to_arrays(getattr(result, "stop_variants", {}) or {}, int(layout_v3["embedding_dim"]))
            start_idx, start_arr = sv.variants_to_arrays(getattr(result, "start_variants", {}) or {}, int(layout_v3["embedding_dim"]))
            meta = {
                "exists": True,
                "n_vectors": int(arr8.shape[0]),
                "words": [[int(a), int(b)] for a, b in getattr(result, "words", [])],
                "stop_indices": stop_idx,
                "start_indices": start_idx,
                "optional_faces": cap._normalize_jsonable(cap._optional_faces_for(emb, result, sura, ayah)),
                "rule_metadata": cap._normalize_jsonable(getattr(result, "rule_metadata", {}) or {}),
            }
            try:
                meta["text"] = emb.get_text(sura, ayah)
            except Exception:
                meta["text"] = None
            v3_doc["canaries"][key] = meta
            v3_arrays[f"primary_{key}"] = arr8
            v3_arrays[f"stop_vec_{key}"] = stop_arr
            v3_arrays[f"start_vec_{key}"] = start_arr
        events = _compare_canaries(
            rid, v2_doc, v2_arrays, v3_doc, v3_arrays, layout_v2, layout_v3, letters_v3
        )
        acc.add_events(events)
        return {
            "profile": rid,
            "kind": "extended",
            "scope": "canaries",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "events_total": acc.events_total,
            "unlisted": acc.unlisted,
            "matched": acc.matched,
        }

    # Full corpus scan using the shared capture helper (same layout/format).
    v3_doc, v3_arrays = cap.capture_profile(emb, rid, canaries)
    sura_diffs: List[Dict[str, Any]] = []
    n_suras_compared = 0
    for sura in range(1, 115):
        if selected_suras is not None and sura not in selected_suras:
            continue
        skey = str(sura)
        v2s = (v2_doc.get("suras") or {}).get(skey)
        v3s = (v3_doc.get("suras") or {}).get(skey)
        if v2s is None and v3s is None:
            continue
        n_suras_compared += 1
        evs = _sura_events(rid, sura, v2s, v3s, layout_v3["rule_names"])
        if evs:
            acc.add_events(evs)
            if len(sura_diffs) < 300:
                sura_diffs.append(
                    {
                        "sura": sura,
                        "events": evs[:8],
                        "event_count": len(evs),
                    }
                )
    canary_events = _compare_canaries(
        rid, v2_doc, v2_arrays, v3_doc, v3_arrays, layout_v2, layout_v3, letters_v3
    )
    acc.add_events(canary_events)
    return {
        "profile": rid,
        "kind": "extended",
        "scope": "full",
        "suras_compared": n_suras_compared,
        "suras_differing": [d["sura"] for d in sura_diffs],
        "sura_diffs": sura_diffs,
        "canary_events": len(canary_events),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "events_total": acc.events_total,
        "unlisted": acc.unlisted,
        "matched": acc.matched,
    }


def _diff_hafs_profile(
    acc: ProfileAccumulator,
    snapshot_dir: Path,
    *,
    golden_dir: Optional[Path],
    canaries_only: bool,
    selected_suras: Optional[Set[int]],
    canaries: Sequence[Tuple[int, int]],
) -> Dict[str, Any]:
    from tajweed_embeddings import TajweedEmbedder

    t0 = time.perf_counter()
    jpath, npath, golden_desc = find_hafs_golden(golden_dir)
    if not jpath.exists():
        return {
            "profile": "hafs",
            "kind": "hafs",
            "status": "UNAVAILABLE",
            "error": f"Hafs golden snapshot not found ({jpath})",
        }
    golden = load_hafs_golden(jpath, npath)
    layout_legacy = golden["layout"]
    aux_doc, aux_arrays = load_hafs_auxiliary(snapshot_dir)
    reference_doc = golden["doc"]
    reference_arrays = golden["arrays"]
    reference_source = golden_desc
    golden_consistency: Dict[str, Any] = {"checked": False}
    if aux_doc is not None:
        # Verify the rich auxiliary matches the immutable golden.
        consistent = True
        mism: List[str] = []
        for sura, h in golden["golden"].get("sura_primary_sha256", {}).items():
            got = (aux_doc.get("suras") or {}).get(str(sura), {}).get("primary_sha256")
            if got != h:
                consistent = False
                if len(mism) < 20:
                    mism.append(f"sura {sura}")
        golden_consistency = {
            "checked": True,
            "rich_aux_matches_golden_sura_hashes": consistent,
            "mismatches": mism,
            "rich_aux_signature": aux_doc.get("signature"),
        }
        if consistent:
            reference_doc = aux_doc
            reference_arrays = aux_arrays
            reference_source = golden_desc + " + rich v2.3.1 Hafs auxiliary (verified)"
        else:
            # Keep golden as authority; still compare using golden.
            reference_source = golden_desc + " (rich aux INCONSISTENT - using golden only)"

    emb = TajweedEmbedder("hafs")
    layout_v3 = sv.layout_from_embedder(emb)
    letters_v3 = sv.embedder_leter_list(emb)

    if canaries_only:
        # Bypass full scan: build projected canaries by embedding each.
        v3_doc = {"profile": "hafs", "canaries": {}, "suras": {}}
        v3_arrays: Dict[str, np.ndarray] = {}
        raw_arrays: Dict[str, np.ndarray] = {}
        for sura, ayah in canaries:
            if selected_suras is not None and sura not in selected_suras:
                continue
            key = f"{sura}_{ayah}"
            try:
                result = emb.text_to_embedding(sura, ayah)
            except Exception as exc:
                v3_doc["canaries"][key] = {"exists": False, "error": repr(exc)}
                continue
            _, raw8 = sv.extract_primary_array(result, int(layout_v3["embedding_dim"]))
            proj = _project_hafs_vectors(raw8, layout_v3, layout_legacy)
            stop_idx, stop_raw = sv.variants_to_arrays(getattr(result, "stop_variants", {}) or {}, int(layout_v3["embedding_dim"]))
            start_idx, start_raw = sv.variants_to_arrays(getattr(result, "start_variants", {}) or {}, int(layout_v3["embedding_dim"]))
            stop_proj = _project_hafs_vectors(stop_raw, layout_v3, layout_legacy)
            start_proj = _project_hafs_vectors(start_raw, layout_v3, layout_legacy)
            meta = {
                "exists": True,
                "n_vectors": int(raw8.shape[0]),
                "words": [[int(a), int(b)] for a, b in getattr(result, "words", [])],
                "stop_indices": stop_idx,
                "start_indices": start_idx,
                "optional_faces": cap._normalize_jsonable(cap._optional_faces_for(emb, result, sura, ayah)),
                "rule_metadata": cap._normalize_jsonable(getattr(result, "rule_metadata", {}) or {}),
            }
            try:
                meta["text"] = emb.get_text(sura, ayah)
            except Exception:
                meta["text"] = None
            v3_doc["canaries"][key] = meta
            v3_arrays[f"primary_{key}"] = proj
            v3_arrays[f"stop_vec_{key}"] = stop_proj
            v3_arrays[f"start_vec_{key}"] = start_proj
            raw_arrays[f"primary_{key}"] = raw8
            raw_arrays[f"stop_vec_{key}"] = stop_raw
            raw_arrays[f"start_vec_{key}"] = start_raw
        events = _compare_canaries(
            "hafs", reference_doc, reference_arrays, v3_doc, v3_arrays,
            layout_legacy, layout_v3, letters_v3,
            is_hafs=True, raw_v3_arrays=raw_arrays, raw_layout_v3=layout_v3,
        )
        acc.add_events(events)
        return {
            "profile": "hafs",
            "kind": "hafs",
            "scope": "canaries",
            "reference": reference_source,
            "golden_consistency": golden_consistency,
            "events_total": acc.events_total,
            "unlisted": acc.unlisted,
            "matched": acc.matched,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    v3_doc, proj_arrays, raw_arrays, _ = scan_hafs_v3(
        emb, canaries, layout_v3, layout_legacy, letters_v3
    )
    sura_diffs: List[Dict[str, Any]] = []
    n_suras_compared = 0
    rule_names_legacy = list(layout_legacy["rule_names"])
    for sura in range(1, 115):
        if selected_suras is not None and sura not in selected_suras:
            continue
        skey = str(sura)
        ref_s = (reference_doc.get("suras") or {}).get(skey)
        v3_s = (v3_doc.get("suras") or {}).get(skey)
        if ref_s is None and v3_s is None:
            continue
        n_suras_compared += 1
        evs = _sura_events("hafs", sura, ref_s, v3_s, rule_names_legacy)
        # New v3-only rules (e.g. sakt) are absent from the legacy layout.
        for name, cnt in (v3_doc.get("extra_rule_counts", {}).get(skey) or {}).items():
            evs.append(
                {
                    "kind": "sura_hash",
                    "stream": "primary",
                    "slice": "rules",
                    "rule": name,
                    "profile": "hafs",
                    "sura": sura,
                    "v2_count": 0,
                    "v3_count": int(cnt),
                    "new_rule": True,
                }
            )
        if evs:
            acc.add_events(evs)
            if len(sura_diffs) < 300:
                sura_diffs.append({"sura": sura, "events": evs[:8], "event_count": len(evs)})
    canary_events = _compare_canaries(
        "hafs", reference_doc, reference_arrays, v3_doc, proj_arrays,
        layout_legacy, layout_v3, letters_v3,
        is_hafs=True, raw_v3_arrays=raw_arrays, raw_layout_v3=layout_v3,
    )
    acc.add_events(canary_events)
    return {
        "profile": "hafs",
        "kind": "hafs",
        "scope": "full",
        "reference": reference_source,
        "golden_consistency": golden_consistency,
        "suras_compared": n_suras_compared,
        "suras_differing": [d["sura"] for d in sura_diffs],
        "sura_diffs": sura_diffs,
        "canary_events": len(canary_events),
        "events_total": acc.events_total,
        "unlisted": acc.unlisted,
        "matched": acc.matched,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Top-level diff driver
# ---------------------------------------------------------------------------


def _resolve_profiles(spec: str) -> List[str]:
    if (spec or "all").strip().lower() == "all":
        return list(ALL_RIWAYAT)
    from tajweed_embeddings.riwayat.registry import resolve_riwayah

    out: List[str] = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            rid = resolve_riwayah(part)
            if rid not in out:
                out.append(rid)
    return out


def _parse_suras(spec: Optional[str]) -> Optional[Set[int]]:
    if not spec or spec.strip().lower() == "all":
        return None
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def discover_allowlists(allowlist_dir: Path, explicit: Sequence[Path]) -> Tuple[List[Path], List[str]]:
    notes: List[str] = []
    if explicit:
        paths = [Path(p) for p in explicit]
    else:
        paths = sorted(allowlist_dir.glob("allowlist_*.json"))
        if not paths:
            notes.append(
                f"no allowlist files found in {allowlist_dir} (expected {HAFS_ALLOWLIST_NAME} / {V2_3_ALLOWLIST_NAME})"
            )
    return paths, notes


def run_diff(
    profiles_spec: str = "all",
    *,
    surahs_spec: Optional[str] = None,
    canaries_only: bool = False,
    snapshot_dir: Path = SNAPSHOT_DIR,
    golden_dir: Optional[Path] = None,
    allowlist_paths: Sequence[Path] = (),
    allowlist_dir: Path = ALLOWLIST_DIR,
    allow_unavailable: bool = False,
    check_stale: Optional[bool] = None,
) -> Tuple[int, Dict[str, Any]]:
    report: Dict[str, Any] = {
        "schema": "tajweed-v2-v3-diff/1",
        "status": "RUNNING",
        "unavailable": list(sv.v3_unavailable_reasons()),
        "snapshot_dir": str(snapshot_dir),
        "profiles": {},
    }
    if report["unavailable"]:
        report["exit_code"] = 0 if allow_unavailable else 3
        return report["exit_code"], report

    manifest, err = load_v2_snapshot(snapshot_dir)
    if manifest is None:
        report["status"] = "UNAVAILABLE"
        report["unavailable"].append(err)
        report["exit_code"] = 0 if allow_unavailable else 3
        return report["exit_code"], report

    try:
        profile_ids = _resolve_profiles(profiles_spec)
        selected_suras = _parse_suras(surahs_spec)
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"bad arguments: {exc}"
        report["exit_code"] = 2
        return 2, report

    paths, notes = discover_allowlists(allowlist_dir, allowlist_paths)
    all_entries, file_info = load_allowlists(paths)
    report["allowlist_files"] = file_info
    report["allowlist_notes"] = notes
    unknown_profile_entries = []
    for entry in all_entries:
        bad_profiles = sorted(p for p in entry["profiles"] if p not in ALL_RIWAYAT)
        if bad_profiles:
            unknown_profile_entries.append(
                {
                    "source": entry["source"],
                    "index": entry["index"],
                    "profiles": bad_profiles,
                    "defect_id": entry["defect_id"],
                    "raw": _short(entry["raw"], 200),
                }
            )
    report["unknown_profile_entries"] = unknown_profile_entries

    # Snapshot integrity check: file hashes recorded in manifest.
    snap_integrity_errors: List[str] = []
    for rel, expected in (manifest.get("files") or {}).items():
        p = snapshot_dir / rel
        if not p.exists():
            snap_integrity_errors.append(f"missing snapshot file {rel}")
        elif _sha256_file(p) != expected:
            snap_integrity_errors.append(f"snapshot file hash mismatch {rel}")
    report["snapshot_integrity"] = {
        "ok": not snap_integrity_errors,
        "errors": snap_integrity_errors[:20],
    }

    # Letters list for decoding (canonical 41-letter inventory; verified from v3).
    letters_v3: List[str] = []
    try:
        from tajweed_embeddings import TajweedEmbedder

        letters_v3 = sv.embedder_leter_list(TajweedEmbedder("hafs"))
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"cannot construct v3 embedder: {exc!r}"
        report["exit_code"] = 1
        return 1, report

    hafs_golden_paths = None
    do_stale = (
        (not canaries_only and selected_suras is None)
        if check_stale is None
        else bool(check_stale)
    )
    t0 = time.perf_counter()
    stale_total = len(unknown_profile_entries)
    unlisted_total = 0
    matched_total = 0
    coarse_total = 0
    events_total = 0
    failed_profiles: List[str] = []
    profile_results: Dict[str, Any] = {}

    for rid in profile_ids:
        acc = ProfileAccumulator(rid, "hafs" if rid == "hafs" else "extended", all_entries)
        if rid == "hafs":
            detail = _diff_hafs_profile(
                acc,
                snapshot_dir,
                golden_dir=golden_dir,
                canaries_only=canaries_only,
                selected_suras=selected_suras,
                canaries=sv.CANARY_AYAT,
            )
            if detail.get("status") == "UNAVAILABLE":
                profile_results[rid] = detail
                report["status"] = "UNAVAILABLE"
                report["unavailable"].append(detail.get("error", "hafs golden missing"))
                continue
        else:
            v2_doc, v2_arrays = load_v2_profile(snapshot_dir, rid)
            if v2_doc is None:
                profile_results[rid] = {
                    "profile": rid,
                    "kind": "extended",
                    "status": "UNAVAILABLE",
                    "error": f"snapshot profile missing for {rid}",
                }
                report["unavailable"].append(f"snapshot profile missing for {rid}")
                continue
            detail = _diff_extended_profile(
                rid, v2_doc, v2_arrays, acc,
                canaries_only=canaries_only, selected_suras=selected_suras,
                canaries=sv.CANARY_AYAT, letters_v3=letters_v3,
            )
        summary = acc.finish(check_stale=do_stale)
        stale_n = len(summary["stale_entries"])
        stale_total += stale_n
        unlisted_total += summary["unlisted"]
        matched_total += summary["matched"]
        coarse_total += summary["coarse_matched"]
        events_total += summary["events_total"]
        profile_passed = summary["unlisted"] == 0 and stale_n == 0
        if not profile_passed:
            failed_profiles.append(rid)
        merged = dict(detail)
        merged.update(summary)
        merged["status"] = "PASS" if profile_passed else "FAIL"
        if summary["events_total"] == 0 and summary["entries_evaluated"] > 0:
            merged["note"] = "zero diff events; allowlist entries for this profile are stale"
        profile_results[rid] = merged
        print(
            f"diff {rid}: events={summary['events_total']} matched={summary['matched']} "
            f"coarse={summary['coarse_matched']} unlisted={summary['unlisted']} "
            f"stale={stale_n}",
            flush=True,
        )

    report["profiles"] = profile_results
    report["summary"] = {
        "profiles_evaluated": len(profile_results),
        "profiles_failed": failed_profiles,
        "events_total": events_total,
        "matched": matched_total,
        "coarse_matched": coarse_total,
        "unlisted": unlisted_total,
        "stale_entries": stale_total,
        "stale_checked": do_stale,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "snapshot_version": manifest.get("version"),
        "snapshot_signature_profiles": len(manifest.get("profiles", [])),
    }
    if report["unavailable"]:
        report["status"] = "UNAVAILABLE"
        report["exit_code"] = 0 if allow_unavailable else 3
        return report["exit_code"], report
    passed = (
        unlisted_total == 0
        and stale_total == 0
        and not unknown_profile_entries
        and not snap_integrity_errors
        and not failed_profiles
    )
    report["status"] = "PASS" if passed else "FAIL"
    report["exit_code"] = 0 if passed else 1
    return report["exit_code"], report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_report(report: Dict[str, Any]) -> None:
    status = report.get("status")
    if status == "UNAVAILABLE":
        print("diff_v2_v3: status=UNAVAILABLE")
        for reason in report.get("unavailable", []):
            print(f"  - {reason}")
        print("  (pass --allow-unavailable for exit 0)")
        return
    if status == "ERROR":
        print(f"diff_v2_v3: status=ERROR: {report.get('error')}")
        return
    s = report.get("summary", {})
    print(
        f"diff_v2_v3: status={status} profiles={s.get('profiles_evaluated')} "
        f"events={s.get('events_total')} matched={s.get('matched')} "
        f"coarse={s.get('coarse_matched')} unlisted={s.get('unlisted')} "
        f"stale={s.get('stale_entries')} ({s.get('elapsed_s')}s)"
    )
    if report.get("allowlist_notes"):
        for n in report["allowlist_notes"]:
            print(f"  note: {n}")
    for rid, p in report.get("profiles", {}).items():
        if p.get("status") == "UNAVAILABLE":
            print(f"  - {rid}: UNAVAILABLE ({p.get('error')})")
            continue
        print(
            f"  - {rid}: status={p.get('status')} events={p.get('events_total')} "
            f"unlisted={p.get('unlisted')} stale={len(p.get('stale_entries', []))}"
        )
        if p.get("reference"):
            print(f"      reference: {p['reference']}")
        for grp in (p.get("unlisted_groups") or [])[:3]:
            print(f"      unlisted group x{grp['count']}: {grp['sample']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--profile",
        "--profiles",
        dest="profiles",
        default="all",
        help="'all' or comma-separated riwayah ids/aliases",
    )
    parser.add_argument(
        "--surahs",
        default=None,
        help="optional sura filter (comma/ranges); default all",
    )
    parser.add_argument("--out", metavar="PATH", help="write JSON diff report")
    parser.add_argument(
        "--canaries-only",
        action="store_true",
        help="bounded CI mode: compare canary ayat only (no full corpus)",
    )
    parser.add_argument(
        "--v2-snapshot",
        default=str(SNAPSHOT_DIR),
        help="v2.3.1 extended snapshot directory",
    )
    parser.add_argument(
        "--v2-hafs-golden",
        default=None,
        help="directory of hafs_golden.{json,npz} (prefers v2_2_1/ copy; default test/golden)",
    )
    parser.add_argument(
        "--allowlist",
        action="append",
        default=[],
        help="explicit allowlist JSON path (repeatable; default docs/allowlist_*.json)",
    )
    parser.add_argument(
        "--allowlist-dir",
        default=str(ALLOWLIST_DIR),
        help="directory scanned for allowlist_*.json when --allowlist is not given",
    )
    parser.add_argument(
        "--capture-v3-golden",
        metavar="DIR",
        default=None,
        help="capture v3 golden snapshot + trace goldens into DIR",
    )
    parser.add_argument(
        "--capture-traces",
        metavar="DIR",
        default=None,
        help="capture only trace golden snapshots into DIR",
    )
    parser.add_argument(
        "--trace-profile",
        default="hafs",
        help="profile for trace golden capture (default hafs)",
    )
    parser.add_argument(
        "--allow-unavailable",
        action="store_true",
        help="exit 0 instead of 3 when v3/baseline is unavailable",
    )
    args = parser.parse_args(argv)

    if args.capture_v3_golden:
        out = Path(args.capture_v3_golden)
        if not out.is_absolute():
            out = (ROOT / out).resolve()
        rc, manifest = capture_v3_golden(out, profiles_spec=args.profiles)
        if rc == 3 and args.allow_unavailable:
            rc = 0
        return rc
    if args.capture_traces:
        out = Path(args.capture_traces)
        if not out.is_absolute():
            out = (ROOT / out).resolve()
        rc, manifest = capture_trace_goldens(out, profile=args.trace_profile)
        if rc == 3 and args.allow_unavailable:
            rc = 0
        print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2, ensure_ascii=False))
        return rc

    snapshot_dir = Path(args.v2_snapshot)
    if not snapshot_dir.is_absolute():
        snapshot_dir = (ROOT / snapshot_dir).resolve()
    golden_dir = Path(args.v2_hafs_golden).resolve() if args.v2_hafs_golden else None
    allow_paths = [Path(p).resolve() for p in args.allowlist]
    allow_dir = Path(args.allowlist_dir)
    if not allow_dir.is_absolute():
        allow_dir = (ROOT / allow_dir).resolve()

    rc, report = run_diff(
        args.profiles,
        surahs_spec=args.surahs,
        canaries_only=args.canaries_only,
        snapshot_dir=snapshot_dir,
        golden_dir=golden_dir,
        allowlist_paths=allow_paths,
        allowlist_dir=allow_dir,
        allow_unavailable=args.allow_unavailable,
    )
    _print_report(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
