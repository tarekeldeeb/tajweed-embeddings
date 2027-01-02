"""Offline read-only v3 store: manifest, rulepack, profiles, tables, texts.

Resolution order for every file: ``<data_dir>/engine/<rel>`` → ``<data_dir>/<rel>``
→ packaged ``src/tajweed_embeddings/data/engine/<rel>``.  No network, no writes.
"""
from __future__ import annotations

import copy
import gzip
import json
from collections.abc import Mapping as _MappingABC
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .hints import HintsDoc
from .keys import lex_key

PACKAGE_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
V3_DIR = PACKAGE_DATA_DIR / "engine"
PAUSE_ONLY = set("ۖۗۘۚۛۜۙ")


def _data_roots(data_dir: Optional[str | Path]) -> List[Path]:
    roots: List[Path] = []
    if data_dir is not None:
        root = Path(data_dir)
        roots.append(root / "engine")
        roots.append(root)
    roots.append(V3_DIR)
    return roots


def resolve_v3_path(rel: str, data_dir: Optional[str | Path] = None) -> Optional[Path]:
    for root in _data_roots(data_dir):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def resolve_sifat_path(data_dir: Optional[str | Path] = None) -> Optional[Path]:
    cands: List[Path] = []
    if data_dir is not None:
        cands.append(Path(data_dir) / "sifat.json")
    cands.append(PACKAGE_DATA_DIR / "sifat.json")
    for cand in cands:
        if cand.is_file():
            return cand
    return None


@lru_cache(maxsize=16)
def _read_json_cached(path_str: str, mtime_ns: int, size: int) -> dict:
    with open(path_str, "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=32)
def _read_gz_json_cached(path_str: str, mtime_ns: int, size: int) -> dict:
    with gzip.open(path_str, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def read_json(path: Path) -> dict:
    st = path.stat()
    return _read_json_cached(str(path), st.st_mtime_ns, st.st_size)


def read_gz_json(path: Path) -> dict:
    st = path.stat()
    return _read_gz_json_cached(str(path), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=8)
def _load_sifat_cached(path_str: str, mtime_ns: int, size: int) -> dict:
    with open(path_str, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_sifat(data_dir: Optional[str | Path] = None) -> dict:
    path = resolve_sifat_path(data_dir)
    if path is None:
        raise FileNotFoundError("data/sifat.json not found")
    st = path.stat()
    return _load_sifat_cached(str(path), st.st_mtime_ns, st.st_size)


# ---------------------------------------------------------------------------
# CompiledTables
# ---------------------------------------------------------------------------
class CompiledTables(_MappingABC):
    """Read-only view over compiled tables (id -> TableDoc-like dict)."""

    def __init__(self, tables: Mapping[str, Any], action_tables: Optional[Mapping[str, Any]] = None):
        self._tables: Dict[str, Dict[str, Any]] = {}
        for tid, raw in (tables or {}).items():
            body = _normalize_table_raw(str(tid), raw)
            self._tables[str(tid)] = body
        self.action_tables: Dict[str, Any] = copy.deepcopy(dict(action_tables or {}))

    def __contains__(self, tid: object) -> bool:
        return str(tid) in self._tables

    def __getitem__(self, tid: str) -> Dict[str, Any]:
        return self._tables[str(tid)]

    def __iter__(self):
        return iter(self._tables)

    def __len__(self) -> int:
        return len(self._tables)

    def get(self, tid: str, default: Any = None) -> Any:
        return self._tables.get(str(tid), default)

    def keys(self):
        return self._tables.keys()

    def items(self):
        return self._tables.items()

    def ids(self) -> List[str]:
        return sorted(self._tables)

    def kind(self, tid: str) -> Optional[str]:
        t = self._tables.get(str(tid))
        return t.get("kind") if isinstance(t, dict) else None

    def data(self, tid: str) -> Optional[Dict[str, Any]]:
        return self._tables.get(str(tid))

    def merged(self, overrides: Mapping[str, Any]) -> "CompiledTables":
        merged = dict(self._tables)
        for tid, raw in (overrides or {}).items():
            body = _normalize_table_raw(str(tid), raw, keep_id=True)
            merged[str(tid)] = body
        return CompiledTables(merged, self.action_tables)


def _normalize_table_raw(tid: str, raw: Any, keep_id: bool = False) -> Dict[str, Any]:
    if isinstance(raw, Mapping):
        d = dict(raw)
        # Compiled wrapper {id, kind, digest, data: {...}}
        if (
            isinstance(d.get("data"), Mapping)
            and not (set(d) - {"id", "kind", "schema", "digest", "hash", "source_hash", "data"})
        ):
            data = copy.deepcopy(d["data"])
            merged = {
                "kind": d.get("kind") or data.get("kind"),
                "schema": d.get("schema", data.get("schema", "tajweed-table/1")),
                "id": d.get("id", tid),
            }
            merged.update(data)
            return merged
        d.setdefault("id", tid)
        d.setdefault("schema", "tajweed-table/1")
        return d
    return {"id": tid, "schema": "tajweed-table/1", "kind": "", "values": []}


# ---------------------------------------------------------------------------
# Overlay text cleanup (deterministic; v2-compat + v3 locators)
# ---------------------------------------------------------------------------
def _is_pause_only(tok: str) -> bool:
    return bool(tok) and all(ch in PAUSE_ONLY for ch in tok)


def apply_overlay_cleanup(
    base_text: str,
    delete_tokens: Optional[Iterable[dict]] = None,
    word_ops: Optional[Iterable[dict]] = None,
) -> str:
    """Apply overlay delete_tokens / word_ops to a base ayah text."""
    raw_tokens = (base_text or "").split()
    items: List[Tuple[int, str, bool]] = []
    for idx, tok in enumerate(raw_tokens):
        items.append((idx, tok, _is_pause_only(tok)))

    # delete_tokens: two supported forms:
    #  * v2: {token, occurrence} remove the occurrence-th matching token
    #  * v3 locator: {word_key, word_occurrence, token_range:[a,b]} within word
    deleted_positions: set = set()
    for entry in sorted(delete_tokens or [], key=lambda e: int(e.get("occurrence", 1) or 1)):
        if "word_key" in entry and "token_range" in entry:
            wk = lex_key(str(entry["word_key"]))
            occ = int(entry.get("word_occurrence", 0) or 0)
            seen = 0
            target_i = None
            for i, (_, tok, pause) in enumerate(items):
                if pause:
                    continue
                if lex_key(tok) == wk:
                    if seen == occ:
                        target_i = i
                        break
                    seen += 1
            if target_i is None:
                if entry.get("already_removed"):
                    continue
                raise ValueError(f"delete_tokens word_key target not found: {entry}")
            rng = entry.get("token_range") or [0, 1]
            # token_range is within the word's characters; drop the whole word
            # token when the range covers it, else drop nothing (v3 locator
            # granularity is word-token based).
            deleted_positions.add(target_i)
            continue
        tok_target = entry.get("token")
        occ = int(entry.get("occurrence", 1) or 1)
        seen = 0
        removed = False
        for i, (_, tok, pause) in enumerate(items):
            if i in deleted_positions:
                continue
            if tok == tok_target:
                seen += 1
                if seen == occ:
                    deleted_positions.add(i)
                    removed = True
                    break
        if not removed and not entry.get("already_removed", False):
            raise ValueError(f"delete_token target not found: {entry}")

    # Working list of non-pause, non-deleted words with original positions.
    working: List[Tuple[int, str]] = [
        (orig_i, tok)
        for orig_i, tok, pause in items
        if not pause and orig_i not in deleted_positions
    ]
    if not word_ops:
        out_tokens = []
        for orig_i, tok, pause in items:
            if orig_i in deleted_positions:
                continue
            out_tokens.append(tok)
        return " ".join(out_tokens)

    # Convert any v3 locator ops to start_token indexes over `working`.
    converted: List[Tuple[int, Dict[str, Any]]] = []
    for raw_op in word_ops or []:
        op = dict(raw_op)
        if "locator" in op and "start_token" not in op:
            loc = op.get("locator") or {}
            wk = lex_key(str(loc.get("word_key", loc.get("word", ""))))
            occ = int(loc.get("word_occurrence", 0) or 0)
            seen = 0
            start = None
            old = list(op.get("old_tokens") or [])
            for wi, (_, wtok) in enumerate(working):
                if wk and lex_key(wtok) == wk:
                    if seen == occ:
                        start = wi
                        break
                    seen += 1
            if start is None:
                # fall back to old_tokens match if locator word missing
                old_lex = [lex_key(w) for w in old]
                for wi in range(0, len(working) - len(old_lex) + 1):
                    if [lex_key(working[wi + j][1]) for j in range(len(old_lex))] == old_lex:
                        start = wi
                        break
            if start is None:
                raise ValueError(f"word_op locator not resolved: {raw_op!r}")
            op["start_token"] = start
        converted.append((int(op.get("start_token", 0)), op))
    converted.sort(key=lambda x: x[0])

    span_emit: Dict[int, List[str]] = {}
    span_consumed: set = set()
    last_end = -1
    for start, op in converted:
        old = list(op.get("old_tokens") or [])
        new = list(op.get("new_tokens") or [])
        end = start + len(old)
        if start < last_end:
            raise ValueError(f"Overlapping word_ops at start_token {start}")
        last_end = end
        if start < 0 or end > len(working):
            raise ValueError(f"word_op span {start}..{end} out of range")
        actual = [working[j][1] for j in range(start, end)]
        if actual != old:
            raise ValueError(f"word_op old_tokens mismatch at {start}: {old!r} != {actual!r}")
        span_emit[start] = list(new)
        for j in range(start, end):
            span_consumed.add(j)

    out_tokens: List[str] = []
    # Rebuild in original order. Pause tokens are kept in place; deleted words
    # are dropped; a replaced span emits its new_tokens once at its first word.
    working_idx_by_orig = {orig_i: wi for wi, (orig_i, _) in enumerate(working)}
    for orig_i, tok, pause in items:
        if orig_i in deleted_positions:
            continue
        if pause:
            out_tokens.append(tok)
            continue
        wi = working_idx_by_orig.get(orig_i)
        if wi is None:
            continue
        if wi in span_emit:
            out_tokens.extend(span_emit[wi])
        if wi in span_consumed:
            continue
        out_tokens.append(tok)
    return " ".join(out_tokens)


# ---------------------------------------------------------------------------
# V3Store
# ---------------------------------------------------------------------------
class V3Store:
    """Cached offline loader for data/engine + sifat.json."""

    def __init__(self, data_dir: Optional[str | Path] = None):
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self._profile_cache: Dict[str, Any] = {}
        self._profiles_doc: Optional[Dict[str, Any]] = None
        self._tables_doc: Optional[Dict[str, Any]] = None
        self._tables_cache: Dict[Optional[str], CompiledTables] = {}
        self._pack_cache: Dict[str, Optional[dict]] = {}
        self._overlay_cache: Dict[str, Optional[dict]] = {}
        self._rulepack = None
        self._manifest: Optional[Dict[str, Any]] = None

    # -- raw file access ----------------------------------------------------
    def _path(self, rel: str) -> Optional[Path]:
        return resolve_v3_path(rel, self.data_dir)

    def _load_json_rel(self, rel: str) -> Optional[dict]:
        p = self._path(rel)
        if p is None:
            return None
        return read_json(p) if not rel.endswith(".gz") else read_gz_json(p)

    # -- availability -------------------------------------------------------
    def v3_available(self) -> bool:
        return (
            self._path("rulepack.json.gz") is not None
            and self._path("profiles.json.gz") is not None
        )

    def has_profile(self, profile_id: str) -> bool:
        try:
            doc = self.profiles_doc()
        except FileNotFoundError:
            return False
        profiles = doc.get("profiles", doc)
        return isinstance(profiles, Mapping) and profile_id in profiles

    def profile_ids(self) -> List[str]:
        try:
            doc = self.profiles_doc()
        except FileNotFoundError:
            return []
        profiles = doc.get("profiles", doc)
        return sorted(profiles.keys()) if isinstance(profiles, Mapping) else []

    # -- manifest -----------------------------------------------------------
    def manifest(self) -> Dict[str, Any]:
        if self._manifest is None:
            p = self._path("MANIFEST.json")
            if p is None:
                raise FileNotFoundError("data/engine/MANIFEST.json not found")
            self._manifest = read_json(p)
        return self._manifest

    def manifest_or_empty(self) -> Dict[str, Any]:
        try:
            return self.manifest()
        except FileNotFoundError:
            return {}

    # -- rulepack -----------------------------------------------------------
    def rulepack(self):
        if self._rulepack is None:
            from ..dsl.loader import load_compiled_rulepack

            # Prefer an explicit override path when present.
            if self.data_dir is not None:
                for cand in (
                    Path(self.data_dir) / "engine" / "rulepack.json.gz",
                    Path(self.data_dir) / "rulepack.json.gz",
                ):
                    if cand.is_file():
                        self._rulepack = load_compiled_rulepack(cand.parent.parent if cand.parent.name == "engine" else cand.parent)
                        break
            if self._rulepack is None:
                self._rulepack = load_compiled_rulepack(self.data_dir)
        return self._rulepack

    # -- profiles -----------------------------------------------------------
    def profiles_doc(self) -> Dict[str, Any]:
        if self._profiles_doc is None:
            p = self._path("profiles.json.gz")
            if p is None:
                raise FileNotFoundError("data/engine/profiles.json.gz not found")
            self._profiles_doc = read_gz_json(p)
        return self._profiles_doc

    def profile(self, profile_id: str):
        from ..dsl.models import CompiledProfile

        if profile_id in self._profile_cache:
            return self._profile_cache[profile_id]
        doc = self.profiles_doc()
        profiles = doc.get("profiles", doc)
        if profile_id not in profiles:
            raise KeyError(
                f"profile {profile_id!r} not found in compiled profiles "
                f"(available: {sorted(profiles.keys())[:5]}...)"
            )
        raw = profiles[profile_id]
        if isinstance(raw, CompiledProfile):
            prof = raw
        else:
            d = dict(raw)
            d.setdefault("id", profile_id)
            prof = CompiledProfile.from_dict(d)
        self._profile_cache[profile_id] = prof
        return prof

    # -- tables -------------------------------------------------------------
    def tables_doc(self) -> Dict[str, Any]:
        if self._tables_doc is None:
            p = self._path("tables.json.gz")
            if p is None:
                self._tables_doc = {"schema": "tajweed-tables/1", "tables": {}}
            else:
                self._tables_doc = read_gz_json(p)
        return self._tables_doc

    def global_tables(self) -> CompiledTables:
        if None in self._tables_cache:
            return self._tables_cache[None]  # type: ignore[index]
        doc = self.tables_doc()
        tables = doc.get("tables", doc)
        action_tables = {}
        try:
            action_tables = self.rulepack().action_tables
        except Exception:
            pass
        ct = CompiledTables(tables, action_tables=action_tables)
        self._tables_cache[None] = ct
        return ct

    def tables(self, profile_id: Optional[str] = None) -> CompiledTables:
        if profile_id is None:
            return self.global_tables()
        if profile_id in self._tables_cache:
            return self._tables_cache[profile_id]
        base = self.global_tables()
        try:
            prof = self.profile(profile_id)
            resolved = prof.resolved_tables or {}
        except Exception:
            resolved = {}
        ct = base.merged(resolved)
        if not ct.action_tables:
            try:
                ct.action_tables = copy.deepcopy(self.rulepack().action_tables)
            except Exception:
                pass
        self._tables_cache[profile_id] = ct
        return ct

    def sifat(self) -> dict:
        return load_sifat(self.data_dir)

    # -- packs / overlays ---------------------------------------------------
    def _pack_raw(self, profile_id: str) -> Optional[dict]:
        if profile_id in self._pack_cache:
            return self._pack_cache[profile_id]
        p = self._path(f"text/{profile_id}.json.gz")
        pack = read_gz_json(p) if p is not None else None
        self._pack_cache[profile_id] = pack
        return pack

    def has_pack(self, profile_id: str) -> bool:
        return self._pack_raw(profile_id) is not None

    def _overlay_raw(self, overlay_id: str) -> Optional[dict]:
        if overlay_id in self._overlay_cache:
            return self._overlay_cache[overlay_id]
        p = self._path(f"overlays/{overlay_id}.json.gz")
        if p is None:
            p = self._path(f"overlays/{overlay_id}.json")
        if p is None:
            self._overlay_cache[overlay_id] = None
            return None
        doc = read_gz_json(p) if str(p).endswith(".gz") else read_json(p)
        self._overlay_cache[overlay_id] = doc
        return doc

    def _profile_overlay_ref(self, profile_id: str) -> Optional[str]:
        try:
            prof = self.profile(profile_id)
        except Exception:
            return None
        ref = getattr(prof, "overlay_ref", None) or getattr(prof, "overlay", None)
        if ref in ("", None):
            return None
        return str(ref)

    def _pack_text_lookup(self, pack: dict, sura: int, ayah: int) -> Optional[Tuple[str, List[int]]]:
        sk, ak = str(sura), str(ayah)
        # Shape A: surahs[sura] = {ayah: str | {text, hafs_ayahs}} or {ayahs: {...}}
        surahs = pack.get("surahs")
        if isinstance(surahs, Mapping) and sk in surahs:
            s = surahs[sk]
            if isinstance(s, Mapping):
                ayah_map = s.get("ayahs") if isinstance(s.get("ayahs"), Mapping) else s
                if ak in ayah_map:
                    entry = ayah_map[ak]
                    if isinstance(entry, str):
                        hafs = [ayah]
                        top_h = pack.get("hafs_ayahs")
                        if isinstance(top_h, Mapping) and sk in top_h and isinstance(top_h[sk], Mapping):
                            h = top_h[sk].get(ak)
                            if isinstance(h, list):
                                hafs = [int(x) for x in h]
                        return entry, hafs
                    if isinstance(entry, Mapping):
                        text = entry.get("text", "")
                        hafs = entry.get("hafs_ayahs")
                        if hafs is None:
                            hafs = [ayah]
                        return str(text), [int(x) for x in hafs]
        # Shape B: text[sura][ayah] = str
        text_map = pack.get("text")
        if isinstance(text_map, Mapping):
            s = text_map.get(sk)
            if isinstance(s, Mapping) and ak in s:
                entry = s[ak]
                if isinstance(entry, Mapping):
                    hafs = entry.get("hafs_ayahs", [ayah])
                    return str(entry.get("text", "")), [int(x) for x in hafs]
                return str(entry), [ayah]
        return None

    def _pack_surah_ids(self, pack: dict) -> List[int]:
        ids: set = set()
        surahs = pack.get("surahs")
        if isinstance(surahs, Mapping):
            for k in surahs:
                try:
                    ids.add(int(k))
                except (TypeError, ValueError):
                    pass
        text_map = pack.get("text")
        if isinstance(text_map, Mapping):
            for k in text_map:
                try:
                    ids.add(int(k))
                except (TypeError, ValueError):
                    pass
        return sorted(ids)

    def _pack_ayah_ids(self, pack: dict, sura: int) -> List[int]:
        sk = str(sura)
        ids: set = set()
        surahs = pack.get("surahs")
        if isinstance(surahs, Mapping) and sk in surahs:
            s = surahs[sk]
            if isinstance(s, Mapping):
                ayah_map = s.get("ayahs") if isinstance(s.get("ayahs"), Mapping) else s
                for k in ayah_map:
                    try:
                        ids.add(int(k))
                    except (TypeError, ValueError):
                        pass
        text_map = pack.get("text")
        if isinstance(text_map, Mapping) and sk in text_map and isinstance(text_map[sk], Mapping):
            for k in text_map[sk]:
                try:
                    ids.add(int(k))
                except (TypeError, ValueError):
                    pass
        return sorted(ids)

    def _pack_hints_raw(self, pack: dict, sura: int, ayah: int) -> Any:
        sk, ak = str(sura), str(ayah)
        # Embedded per-ayah hints in surahs[..][ayah]["hints"]
        surahs = pack.get("surahs")
        if isinstance(surahs, Mapping) and sk in surahs and isinstance(surahs[sk], Mapping):
            s = surahs[sk]
            ayah_map = s.get("ayahs") if isinstance(s.get("ayahs"), Mapping) else s
            entry = ayah_map.get(ak)
            if isinstance(entry, Mapping) and "hints" in entry:
                return entry.get("hints")
        hints = pack.get("hints")
        if isinstance(hints, Mapping):
            s = hints.get(sk)
            if isinstance(s, Mapping):
                return s.get(ak)
        return None

    def _resolve_source(self, profile_id: str) -> Tuple[Optional[dict], Optional[dict], str]:
        """Return (pack, overlay, base_profile) for a profile."""
        pack = self._pack_raw(profile_id)
        if pack is not None:
            return pack, None, profile_id
        ref = self._profile_overlay_ref(profile_id)
        overlay = None
        base_id = profile_id
        if ref is not None:
            overlay = self._overlay_raw(ref)
            if overlay is None and ref != profile_id:
                overlay = self._overlay_raw(profile_id)
            if overlay is not None:
                base_id = str(overlay.get("base") or "hafs")
        if overlay is None:
            # Overlay profile with same id but overlay file exists
            overlay = self._overlay_raw(profile_id)
            if overlay is not None:
                base_id = str(overlay.get("base") or "hafs")
        base_pack = self._pack_raw(base_id)
        return base_pack, overlay, base_id

    def _ayah_ops(self, overlay: Optional[dict], sura: int, ayah: int) -> Tuple[List[dict], List[dict]]:
        if not overlay:
            return [], []
        dels: List[dict] = []
        wops: List[dict] = []
        for entry in overlay.get("delete_tokens") or []:
            if _overlay_entry_matches(entry, sura, ayah):
                dels.append(entry)
        for entry in overlay.get("word_ops") or []:
            if _overlay_entry_matches(entry, sura, ayah):
                wops.append(entry)
        return dels, wops

    def effective_text(self, profile_id: str, sura: int, ayah: int) -> str:
        pack, overlay, base_id = self._resolve_source(profile_id)
        if overlay is None and pack is not None:
            look = self._pack_text_lookup(pack, sura, ayah)
            if look is not None:
                return look[0]
        if overlay is not None:
            base_pack = self._pack_raw(base_id)
            if base_pack is not None:
                look = self._pack_text_lookup(base_pack, sura, ayah)
                if look is not None:
                    base_text = look[0]
                    dels, wops = self._ayah_ops(overlay, sura, ayah)
                    if dels or wops:
                        return apply_overlay_cleanup(base_text, dels, wops)
                    return base_text
        raise KeyError(f"no effective text for {profile_id!r} at {sura}:{ayah}")

    def hints(self, profile_id: str, sura: int, ayah: int) -> HintsDoc:
        pack = self._pack_raw(profile_id)
        if pack is not None:
            raw = self._pack_hints_raw(pack, sura, ayah)
            return HintsDoc.from_dict(raw)
        # Overlay profiles: hints only if the overlay explicitly carries them.
        ref = self._profile_overlay_ref(profile_id) or profile_id
        overlay = self._overlay_raw(ref) or self._overlay_raw(profile_id)
        if overlay is not None and isinstance(overlay.get("hints"), Mapping):
            sk, ak = str(sura), str(ayah)
            s = overlay["hints"].get(sk)
            if isinstance(s, Mapping) and ak in s:
                return HintsDoc.from_dict(s.get(ak))
        return HintsDoc.empty()

    def _overlay_for(self, profile_id: str) -> Optional[dict]:
        ref = self._profile_overlay_ref(profile_id)
        if ref:
            ov = self._overlay_raw(ref)
            if ov is not None:
                return ov
        return self._overlay_raw(profile_id)

    def overlay_ops(self, profile_id: str, sura: int, ayah: int) -> List[dict]:
        ov = self._overlay_for(profile_id)
        if not ov:
            return []
        out = []
        for op in ov.get("rule_ops") or []:
            if _overlay_entry_matches(op, sura, ayah):
                out.append(copy.deepcopy(op))
        return out

    def optional_faces(self, profile_id: str, sura: int, ayah: int) -> List[dict]:
        out: List[dict] = []
        try:
            prof = self.profile(profile_id)
            for entry in getattr(prof, "optional_faces", []) or []:
                if _face_entry_matches(entry, sura, ayah):
                    out.append(copy.deepcopy(entry))
        except Exception:
            pass
        ov = self._overlay_for(profile_id)
        if ov:
            for entry in ov.get("optional_faces") or []:
                if _face_entry_matches(entry, sura, ayah):
                    out.append(copy.deepcopy(entry))
        return out

    def hafs_ayahs_for(self, profile_id: str, sura: int, ayah: int) -> List[int]:
        pack = self._pack_raw(profile_id)
        if pack is None:
            return [ayah]
        look = self._pack_text_lookup(pack, sura, ayah)
        if look is None:
            return []
        return list(look[1])

    def riwayah_ayahs_for_hafs(self, profile_id: str, sura: int, hafs_ayah: int) -> List[int]:
        pack = self._pack_raw(profile_id)
        if pack is None:
            return [hafs_ayah]
        out: List[int] = []
        for a in self._pack_ayah_ids(pack, sura):
            look = self._pack_text_lookup(pack, sura, a)
            if look is not None and hafs_ayah in look[1]:
                out.append(a)
        return out

    def ayah_count(self, profile_id: str, sura: int) -> int:
        pack, overlay, base_id = self._resolve_source(profile_id)
        p = pack if pack is not None else self._pack_raw(base_id)
        if p is None:
            return 0
        return len(self._pack_ayah_ids(p, sura))

    def surahs(self, profile_id: str) -> List[int]:
        pack, overlay, base_id = self._resolve_source(profile_id)
        p = pack if pack is not None else self._pack_raw(base_id)
        if p is None:
            return []
        return self._pack_surah_ids(p)

    def ayahs(self, profile_id: str, sura: int) -> List[int]:
        pack, overlay, base_id = self._resolve_source(profile_id)
        p = pack if pack is not None else self._pack_raw(base_id)
        if p is None:
            return []
        return self._pack_ayah_ids(p, sura)

    def all_text(self, profile_id: str) -> Dict[str, Dict[str, str]]:
        """Full effective-text mapping ``{sura: {ayah: text}}``."""
        pack, overlay, base_id = self._resolve_source(profile_id)
        p = pack if pack is not None else self._pack_raw(base_id)
        if p is None:
            return {}
        out: Dict[str, Dict[str, str]] = {}
        for sura in self._pack_surah_ids(p):
            out[str(sura)] = {}
            for ayah in self._pack_ayah_ids(p, sura):
                out[str(sura)][str(ayah)] = self.effective_text(profile_id, sura, ayah)
        return out

    def pack(self, profile_id: str) -> Optional[dict]:
        return self._pack_raw(profile_id)

    def overlay(self, overlay_id: str) -> Optional[dict]:
        return self._overlay_raw(overlay_id)


def _overlay_entry_matches(entry: Mapping[str, Any], sura: int, ayah: int) -> bool:
    if "sura" in entry or "ayah" in entry:
        try:
            return int(entry.get("sura", -1)) == int(sura) and int(entry.get("ayah", -1)) == int(ayah)
        except (TypeError, ValueError):
            return False
    loc = entry.get("locator")
    if isinstance(loc, Mapping):
        try:
            return int(loc.get("sura", -1)) == int(sura) and int(loc.get("ayah", -1)) == int(ayah)
        except (TypeError, ValueError):
            return False
    return False


def _face_entry_matches(entry: Mapping[str, Any], sura: int, ayah: int) -> bool:
    if not isinstance(entry, Mapping):
        return False
    loc = entry.get("locator") if isinstance(entry.get("locator"), Mapping) else entry
    try:
        return int(loc.get("sura", -1)) == int(sura) and int(loc.get("ayah", -1)) == int(ayah)
    except (TypeError, ValueError):
        return False


__all__ = [
    "V3Store",
    "CompiledTables",
    "apply_overlay_cleanup",
    "resolve_v3_path",
    "resolve_sifat_path",
    "load_sifat",
    "PACKAGE_DATA_DIR",
    "V3_DIR",
    "read_json",
    "read_gz_json",
]
