"""Offline data loading for Hafs packs, riwayat packs, overlays and profiles.

No network, subprocess, or writes happen here. Package data is read-only;
a ``data_dir`` override is searched first and missing files fall back per-file
to the packaged data directory (documented search order).
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .registry import (
    RIWAYAT_REGISTRY,
    get_base_info,
    resolve_riwayah,
)

PACKAGE_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PAUSE_TOKENS = frozenset("ۖۗۘۚۛۜۙ")
PAUSE_CHARS = set(PAUSE_TOKENS)
INLINE_MARKERS = frozenset("۪ۣۭۢ۬۫")
MARKER_CHARS = set(INLINE_MARKERS)
# Characters that may appear in effective overlay text and canonical pack text.
HARAKA_CHARS = set("ًٌٍََُِّْٓ۠۟ٔ")
EXTRA_LETTER_CHARS = set("ٰٱۥۦ")
# Canonical allowed characters are the 41 letters from sifat plus the 13
# haraka/pause/marker characters accepted by the parser (minus markers/pauses
# for overlay effective text).
CANONICAL_PACK_PAUSE = set("ۖۗۘۚۛۜۙ")
# Markers which must never remain in effective overlay text.
OVERLAY_FORBIDDEN = set("۪ۣۭۢ۬۫ۜۖۗۘۚۛۙـآ")


class UnknownRiwayahDataError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Path resolution and cached file reading
# ---------------------------------------------------------------------------
def resolve_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    """Return the effective data root (override if given else packaged data)."""
    if data_dir is not None:
        return Path(data_dir)
    return PACKAGE_DATA_DIR


def _find_first(root: Path, rels: List[str]) -> Optional[Path]:
    for rel in rels:
        p = root / rel
        if p.exists():
            return p
    for rel in rels:
        p = PACKAGE_DATA_DIR / rel
        if p.exists():
            return p
    return None


@lru_cache(maxsize=128)
def _read_json_cached(path_str: str, mtime_ns: int, size: int):
    path = Path(path_str)
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json(path: Path):
    st = path.stat()
    return _read_json_cached(str(path), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=128)
def _read_gz_json_cached(path_str: str, mtime_ns: int, size: int):
    path = Path(path_str)
    raw = gzip.decompress(path.read_bytes())
    return raw


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=64)
def _verified_gz_json(path_str: str, mtime_ns: int, size: int, manifest_str: str, key: str):
    path = Path(path_str)
    raw = gzip.decompress(path.read_bytes())
    if manifest_str:
        manifest = json.loads(manifest_str)
        expected = manifest.get(key, {}).get("json_sha256")
        if expected and _sha256(raw) != expected:
            raise ValueError(
                f"Corrupt Hafs gzip data {path}: decompressed sha256 mismatch"
            )
    return json.loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# Hafs data
# ---------------------------------------------------------------------------
def _hafs_manifest_text(root: Path) -> str:
    p = _find_first(root, ["hafs/MANIFEST.json", "MANIFEST.json"])
    if p is None:
        return ""
    return p.read_text(encoding="utf-8")


def load_hafs_data(data_dir: Optional[str | Path] = None) -> Tuple[dict, list, str]:
    """Load plain or compressed Hafs quran/rules/version.

    Plain workspace files are preferred when present in the chosen root
    (bit-identical legacy behaviour). Otherwise compressed packs under
    ``hafs/`` are decompressed and sha256-verified against the manifest.
    """
    root = resolve_data_dir(data_dir)
    version_path = root / "tajweed.rules.version"
    if version_path.exists():
        version = version_path.read_text(encoding="utf-8").strip()
        if version != "wasl-4":
            raise ValueError(
                f"Unsupported tajweed.rules.version {version!r} (expected 'wasl-4')"
            )
    else:
        version = "wasl-4"

    quran_plain = root / "quran.json"
    rules_plain = root / "tajweed.rules.json"
    if quran_plain.exists() and rules_plain.exists():
        quran = _read_json(quran_plain)
        rules = _read_json(rules_plain)
        return quran, rules, version

    qgz = None
    rgz = None
    for rel in ("hafs/quran.json.gz", "quran.json.gz"):
        if (root / rel).exists():
            qgz = root / rel
            break
    if qgz is None:
        p = PACKAGE_DATA_DIR / "hafs" / "quran.json.gz"
        if p.exists():
            qgz = p
    for rel in ("hafs/tajweed.rules.json.gz", "tajweed.rules.json.gz"):
        if (root / rel).exists():
            rgz = root / rel
            break
    if rgz is None:
        p = PACKAGE_DATA_DIR / "hafs" / "tajweed.rules.json.gz"
        if p.exists():
            rgz = p
    if qgz is None or rgz is None:
        raise FileNotFoundError(
            "Missing Hafs data (quran/rules plain or gz). "
            "Run scripts/build_hafs_packs.py or restore data/hafs/*.json.gz"
        )
    manifest_text = _hafs_manifest_text(qgz.parent if qgz.parent.name == "hafs" else root)
    q_st = qgz.stat()
    r_st = rgz.stat()
    quran = _verified_gz_json(
        str(qgz), q_st.st_mtime_ns, q_st.st_size, manifest_text, "quran"
    )
    rules = _verified_gz_json(
        str(rgz), r_st.st_mtime_ns, r_st.st_size, manifest_text, "rules"
    )
    if version != "wasl-4":
        raise ValueError(f"Unsupported tajweed.rules.version {version!r}")
    return quran, rules, version


def load_sifat(data_dir: Optional[str | Path] = None):
    root = resolve_data_dir(data_dir)
    p = _find_first(root, ["sifat.json"])
    if p is None:
        raise FileNotFoundError("Missing sifat data file")
    return _read_json(p)


# ---------------------------------------------------------------------------
# Riwayat metadata / profiles / manifest / sources
# ---------------------------------------------------------------------------
def _riwayat_path(rel: str, data_dir: Optional[str | Path] = None) -> Optional[Path]:
    root = resolve_data_dir(data_dir)
    for cand in (root / rel, root / "riwayat" / rel if not rel.startswith("riwayat/") else None):
        if cand is not None and cand.exists():
            return cand
    p = PACKAGE_DATA_DIR / rel
    if p.exists():
        return p
    return None


def load_profiles(data_dir: Optional[str | Path] = None) -> dict:
    p = _riwayat_path("riwayat/profiles.json", data_dir)
    if p is None:
        raise FileNotFoundError("Missing riwayat profiles.json")
    return _read_json(p)


def load_profile(riwayah: str, data_dir: Optional[str | Path] = None) -> dict:
    data = load_profiles(data_dir)
    profiles = data.get("profiles", data)
    return profiles[riwayah]


def load_manifest(data_dir: Optional[str | Path] = None) -> dict:
    p = _riwayat_path("riwayat/MANIFEST.json", data_dir)
    if p is None:
        raise FileNotFoundError("Missing riwayat MANIFEST.json")
    return _read_json(p)


def load_sources(data_dir: Optional[str | Path] = None) -> dict:
    p = _riwayat_path("riwayat/sources.json", data_dir)
    if p is None:
        raise FileNotFoundError("Missing riwayat sources.json")
    return _read_json(p)


def load_curated_ops(data_dir: Optional[str | Path] = None) -> dict:
    p = _riwayat_path("riwayat/curated_ops.json", data_dir)
    if p is None:
        raise FileNotFoundError("Missing riwayat curated_ops.json")
    return _read_json(p)


def madd_policy_for(riwayah_id: str, data_dir: Optional[str | Path] = None) -> dict:
    return copy.deepcopy(load_profile(riwayah_id, data_dir)["madd_policy"])


def get_riwayah_info(riwayah: str, data_dir: Optional[str | Path] = None) -> dict:
    """Return merged registry + profile + manifest metadata for a riwayah."""
    rid = resolve_riwayah(riwayah)
    info = get_base_info(rid)
    try:
        profile = load_profile(rid, data_dir)
    except (FileNotFoundError, KeyError):
        return info
    meta = profile.get("metadata", {})
    for key in (
        "qiraah",
        "qiraah_id",
        "rawi",
        "display_name",
        "arabic",
        "tariq",
        "tariq_detail",
        "support_level",
        "ayah_count",
        "ayah_numbering",
        "classical_ayah_count",
        "numbering_school",
        "ayah_count_conflicts",
        "text_source",
        "license",
        "source_version",
        "text_sha256",
        "limitations",
        "conflicts",
        "basmala_juncture",
    ):
        if key in meta:
            info[key] = copy.deepcopy(meta[key])
    info["citations"] = copy.deepcopy(meta.get("citations", []))
    if isinstance(meta.get("confidence"), dict):
        info["confidence_detail"] = copy.deepcopy(meta["confidence"])
        info["confidence"] = meta["confidence"].get("overall", info.get("confidence"))
    for key in (
        "madd_policy",
        "supported_rules",
        "rule_confidence",
        "optional_faces",
        "deferred_rules",
        "profile_version",
        "features",
        "farsh_overlay_coverage",
    ):
        if key in profile:
            info[key] = copy.deepcopy(profile[key])
    features = profile.get("features", {}) or {}
    for jkey in ("eight_to_nine_faces", "juncture_faces", "basmala_juncture"):
        jval = features.get(jkey)
        if jval is None:
            jval = meta.get(jkey)
        if jval is not None:
            info[jkey] = copy.deepcopy(jval)
    info["layout_version"] = (
        profile.get("layout", {}).get("layout_version")
        or ("hafs-legacy-1" if rid == "hafs" else "riwayat-extended-20")
    )
    manifest = None
    try:
        manifest = load_manifest(data_dir)
    except FileNotFoundError:
        manifest = None
    if manifest:
        entry = manifest.get("entries", {}).get(rid)
        if entry:
            for key in (
                "text_sha256",
                "pack_sha256",
                "overlay_sha256",
                "raw_json_sha256",
                "source_url",
                "farsh_overlay_coverage",
                "overlay_source",
            ):
                if key in entry and (
                    key != "farsh_overlay_coverage" or info.get(key) is None
                ):
                    info[key] = copy.deepcopy(entry[key])
    info["supported"] = True
    return info


# ---------------------------------------------------------------------------
# Full pack store
# ---------------------------------------------------------------------------
class PackStore:
    """Lazy loader for a non-Hafs full Uthmani text pack."""

    def __init__(self, riwayah_id: str, data_dir: Optional[str | Path] = None):
        self.id = riwayah_id
        self._data_dir = data_dir
        self._pack: Optional[dict] = None
        self._reverse: Optional[Dict[str, Dict[int, List[int]]]] = None
        self._quran: Optional[dict] = None

    def _load(self) -> dict:
        if self._pack is None:
            p = None
            root = resolve_data_dir(self._data_dir)
            for cand in (
                root / "riwayat" / "packs" / f"{self.id}.json.gz",
                root / "packs" / f"{self.id}.json.gz",
                PACKAGE_DATA_DIR / "riwayat" / "packs" / f"{self.id}.json.gz",
            ):
                if cand.exists():
                    p = cand
                    break
            if p is None:
                raise FileNotFoundError(f"Missing riwayat pack for {self.id}")
            raw = gzip.decompress(p.read_bytes())
            self._pack = json.loads(raw.decode("utf-8"))
        return self._pack

    @property
    def pack(self) -> dict:
        return self._load()

    def _sura(self, sura) -> dict:
        pack = self._load()
        sk = str(sura)
        if sk not in pack.get("surahs", {}):
            raise ValueError(f"Sura {sk} not found in {self.id} pack")
        return pack["surahs"][sk]

    def get_ayah_text(self, sura, ayah) -> str:
        s = self._sura(sura)
        ak = str(ayah)
        if ak not in s["ayahs"]:
            raise ValueError(f"Ayah {sura}:{ayah} not found in {self.id} pack")
        return s["ayahs"][ak]["text"]

    def get_ayah(self, sura, ayah) -> dict:
        s = self._sura(sura)
        ak = str(ayah)
        if ak not in s["ayahs"]:
            raise ValueError(f"Ayah {sura}:{ayah} not found in {self.id} pack")
        return s["ayahs"][ak]

    def get_hints(self, sura, ayah) -> dict:
        return self.get_ayah(sura, ayah).get("hints", {})

    def hafs_ayahs(self, sura, ayah) -> List[int]:
        return list(self.get_ayah(sura, ayah).get("hafs_ayahs", []))

    def _build_reverse(self) -> Dict[str, Dict[int, List[int]]]:
        if self._reverse is None:
            rev: Dict[str, Dict[int, List[int]]] = {}
            for sk, sdata in self._load().get("surahs", {}).items():
                m: Dict[int, List[int]] = {}
                for ak, adata in sdata["ayahs"].items():
                    local = int(ak)
                    for h in adata.get("hafs_ayahs", []):
                        m.setdefault(int(h), []).append(local)
                for h in m:
                    m[h] = sorted(set(m[h]))
                rev[sk] = m
            self._reverse = rev
        return self._reverse

    def riwayah_ayahs_for_hafs(self, sura, hafs_ayah) -> List[int]:
        rev = self._build_reverse()
        sk = str(sura)
        if sk not in rev:
            return []
        return list(rev[sk].get(int(hafs_ayah), []))

    def quran_dict(self) -> dict:
        if self._quran is None:
            pack = self._load()
            q: dict = {}
            for sk, sdata in pack["surahs"].items():
                q[sk] = {ak: adata["text"] for ak, adata in sdata["ayahs"].items()}
            self._quran = q
        return self._quran

    @property
    def sura_count(self) -> int:
        return len(self._load().get("surahs", {}))

    @property
    def ayah_count(self) -> int:
        return self._load().get("ayah_count", 0)


# ---------------------------------------------------------------------------
# Overlay cleanliness and OverlayStore
# ---------------------------------------------------------------------------
def strip_hafs_inline_markers(token: str) -> str:
    """Strip Hafs inline markers/pause glyphs from a single non-pause token.

    Intra-word small seen (صۜ) strips only the glyph (keeps ص); tatweel is
    removed and the Hafs small high yeh variant maps to the canonical ۦ letter.
    """
    out: List[str] = []
    chars = list(token)
    for i, ch in enumerate(chars):
        if ch in INLINE_MARKERS:
            continue
        if ch == "ۜ":
            continue
        if ch == "ـ":
            continue
        if ch == "ۧ":
            out.append("ۦ")
            continue
        if ch == "ۨ":
            out.append("ن")
            continue
        if ch == "ۭ":
            continue
        out.append(ch)
    text = "".join(out)
    # `آ` is canonical; precomposed آ is forbidden in effective text.
    text = text.replace("آ", "آ")
    return text


def clean_base_ayah(text: str) -> List[Tuple[int, str]]:
    """Return cleaned (original_token_index, token_text) pairs for an ayah."""
    items: List[Tuple[int, str]] = []
    for idx, tok in enumerate(text.split()):
        if tok and all(ch in PAUSE_TOKENS for ch in tok):
            continue
        cleaned = strip_hafs_inline_markers(tok)
        if cleaned:
            items.append((idx, cleaned))
    return items


def apply_cleanup_to_tokens(
    base_text: str,
    delete_tokens: Optional[List[dict]] = None,
    word_ops: Optional[List[dict]] = None,
) -> str:
    """Deterministically apply cleanup, delete_tokens and word_ops."""
    raw_tokens = base_text.split()
    token_text: List[Optional[str]] = []
    for tok in raw_tokens:
        if tok and all(ch in PAUSE_TOKENS for ch in tok):
            token_text.append(None)  # dropped pause token
        else:
            token_text.append(strip_hafs_inline_markers(tok))

    # delete_tokens: remove occurrence-th matching token (after cleanup)
    for entry in sorted(delete_tokens or [], key=lambda e: e.get("occurrence", 1)):
        tok = entry.get("token")
        occ = int(entry.get("occurrence", 1))
        seen = 0
        removed = False
        for i, t in enumerate(token_text):
            if t is None:
                continue
            if t == tok:
                seen += 1
                if seen == occ:
                    token_text[i] = "__DELETE__"
                    removed = True
                    break
        if not removed and not entry.get("already_removed", False):
            raise ValueError(f"delete_token target not found: {entry}")

    # Working list keyed by original base token index (pause tokens dropped).
    working: List[List] = []  # [orig_idx, text]
    for i, t in enumerate(token_text):
        if t is None or t == "__DELETE__":
            continue
        working.append([i, t])
    ops = sorted(word_ops or [], key=lambda e: int(e.get("start_token", 0)))
    out_tokens: List[str] = []
    cursor = 0
    last_end = -1
    for op in ops:
        start = int(op["start_token"])
        old = list(op["old_tokens"])
        new = list(op["new_tokens"])
        end = start + len(old)
        if start < last_end:
            raise ValueError(f"Overlapping word_ops at start_token {start}")
        last_end = end
        while cursor < len(working) and working[cursor][0] < start:
            out_tokens.append(working[cursor][1])
            cursor += 1
        consumed = working[cursor : cursor + len(old)]
        if [w[0] for w in consumed] != list(range(start, start + len(old))):
            raise ValueError(
                f"word_op span {start}..{end} includes pause/deleted token or is out of range"
            )
        actual = [w[1] for w in consumed]
        if actual != old:
            raise ValueError(
                f"word_op old_tokens mismatch at {start}: {old!r} != {actual!r}"
            )
        out_tokens.extend(new)
        cursor += len(old)
    while cursor < len(working):
        out_tokens.append(working[cursor][1])
        cursor += 1
    return " ".join(out_tokens)


class OverlayStore:
    """Lazy loader for a riwayah overlay on the Hafs base."""

    def __init__(self, riwayah_id: str, hafs_quran: dict, data_dir: Optional[str | Path] = None):
        self.id = riwayah_id
        self._hafs_quran = hafs_quran
        self._data_dir = data_dir
        self._overlay: Optional[dict] = None
        self._effective: Optional[dict] = None
        self._word_ops_by_ayah: Optional[dict] = None
        self._delete_by_ayah: Optional[dict] = None

    def _load(self) -> dict:
        if self._overlay is None:
            root = resolve_data_dir(self._data_dir)
            p = None
            for cand in (
                root / "riwayat" / "overlays" / f"{self.id}.json",
                root / "overlays" / f"{self.id}.json",
                PACKAGE_DATA_DIR / "riwayat" / "overlays" / f"{self.id}.json",
            ):
                if cand.exists():
                    p = cand
                    break
            if p is None:
                raise FileNotFoundError(f"Missing overlay for {self.id}")
            self._overlay = _read_json(p)
        return self._overlay

    @property
    def overlay(self) -> dict:
        return self._load()

    def _index_ops(self):
        if self._word_ops_by_ayah is None:
            w: Dict[Tuple[str, str], List[dict]] = {}
            d: Dict[Tuple[str, str], List[dict]] = {}
            for op in self._load().get("word_ops", []):
                w.setdefault((str(op["sura"]), str(op["ayah"])), []).append(op)
            for op in self._load().get("delete_tokens", []):
                d.setdefault((str(op["sura"]), str(op["ayah"])), []).append(op)
            self._word_ops_by_ayah = w
            self._delete_by_ayah = d
        return self._word_ops_by_ayah, self._delete_by_ayah

    def effective_quran(self) -> dict:
        if self._effective is None:
            wo_map, del_map = self._index_ops()
            eff: dict = {}
            for sk, ayat in self._hafs_quran.items():
                eff[sk] = {}
                for ak, text in ayat.items():
                    wo = wo_map.get((sk, ak), [])
                    dt = del_map.get((sk, ak), [])
                    if wo or dt:
                        eff[sk][ak] = apply_cleanup_to_tokens(text, dt, wo)
                    else:
                        eff[sk][ak] = " ".join(t for _, t in clean_base_ayah(text))
            self._effective = eff
        return self._effective

    def effective_ayah(self, sura, ayah) -> str:
        sk, ak = str(sura), str(ayah)
        q = self.effective_quran()
        if sk not in q:
            raise ValueError(f"Sura {sk} not found in overlay base")
        if ak not in q[sk]:
            raise ValueError(f"Ayah {sk}:{ak} not found in overlay base")
        return q[sk][ak]

    def rule_ops(self, sura, ayah) -> List[dict]:
        return [
            op
            for op in self._load().get("rule_ops", [])
            if int(op["sura"]) == int(sura) and int(op["ayah"]) == int(ayah)
        ]

    def optional_faces(self, sura, ayah) -> List[dict]:
        return [
            op
            for op in self._load().get("optional_faces", [])
            if int(op["sura"]) == int(sura) and int(op["ayah"]) == int(ayah)
        ]

    def base_token_to_effective(self, sura, ayah, base_index: int) -> Optional[int]:
        """Map an original base token index (incl. pause convention) to the
        effective-token index after cleanup/word_ops, or None if dropped."""
        hafs_text = self._hafs_quran.get(str(sura), {}).get(str(ayah))
        if hafs_text is None:
            return None
        clean = clean_base_ayah(hafs_text)
        orig_to_clean = {orig: k for k, (orig, _) in enumerate(clean)}
        if int(base_index) not in orig_to_clean:
            return None
        target_clean = orig_to_clean[int(base_index)]
        ops = [
            op
            for op in self._load().get("word_ops", [])
            if int(op["sura"]) == int(sura) and int(op["ayah"]) == int(ayah)
        ]
        # Build effective tokens with base->effective index mapping for clean tokens
        token_map: Dict[int, Optional[int]] = {}
        out_pos = 0
        cur = 0
        ops_sorted = sorted(ops, key=lambda o: int(o.get("start_token", 0)))
        for op in ops_sorted:
            start_orig = int(op["start_token"])
            if start_orig not in orig_to_clean:
                continue
            op_k = orig_to_clean[start_orig]
            while cur < op_k:
                token_map[cur] = out_pos
                out_pos += 1
                cur += 1
            old_len = len(op["old_tokens"])
            new_len = len(op["new_tokens"])
            for off in range(old_len):
                if new_len == 0:
                    token_map[op_k + off] = None
                else:
                    token_map[op_k + off] = out_pos + min(off, new_len - 1)
            out_pos += new_len
            cur = op_k + old_len
        while cur < len(clean):
            token_map[cur] = out_pos
            out_pos += 1
            cur += 1
        return token_map.get(target_clean)

    def rule_ops_with_effective_index(self, sura, ayah) -> List[dict]:
        """Return rule_ops for an ayah augmented with effective word index."""
        out = []
        for op in self.rule_ops(sura, ayah):
            w = dict(op)
            wi = op.get("word_index")
            if wi is not None:
                eff = self.base_token_to_effective(sura, ayah, int(wi))
                if eff is not None:
                    w["effective_word_index"] = eff
            out.append(w)
        return out

    def all_optional_faces(self) -> List[dict]:
        return list(self._load().get("optional_faces", []))

    def hafs_ayahs_for(self, sura, ayah) -> List[int]:
        q = self._hafs_quran
        sk, ak = str(sura), str(ayah)
        if sk in q and ak in q[sk]:
            return [int(ayah)]
        return []

    def riwayah_ayahs_for_hafs(self, sura, hafs_ayah) -> List[int]:
        q = self._hafs_quran
        sk, ak = str(sura), str(hafs_ayah)
        if sk in q and ak in q[sk]:
            return [int(hafs_ayah)]
        return []

    @property
    def coverage(self) -> dict:
        return copy.deepcopy(self._load().get("farsh_overlay_coverage", {}))


# ---------------------------------------------------------------------------
# Mapping helpers (module-level)
# ---------------------------------------------------------------------------
def hafs_ayahs_for(riwayah: str, sura, ayah, data_dir=None) -> List[int]:
    rid = resolve_riwayah(riwayah)
    if rid in ("hafs",) or RIWAYAT_REGISTRY[rid]["support_level"] == "overlay":
        quran, _, _ = load_hafs_data(data_dir)
        sk, ak = str(sura), str(ayah)
        if sk in quran and ak in quran[sk]:
            return [int(ayah)]
        return []
    store = PackStore(rid, data_dir)
    try:
        return store.hafs_ayahs(sura, ayah)
    except ValueError:
        return []


def riwayah_ayahs_for_hafs(riwayah: str, sura, hafs_ayah, data_dir=None) -> List[int]:
    rid = resolve_riwayah(riwayah)
    if rid == "hafs" or RIWAYAT_REGISTRY[rid]["support_level"] == "overlay":
        quran, _, _ = load_hafs_data(data_dir)
        sk, ak = str(sura), str(hafs_ayah)
        if sk in quran and ak in quran[sk]:
            return [int(hafs_ayah)]
        return []
    store = PackStore(rid, data_dir)
    return store.riwayah_ayahs_for_hafs(sura, hafs_ayah)


def validate_manifest(verify_files: bool = True, data_dir=None) -> dict:
    """Validate structure/hashes of riwayat and hafs manifests."""
    manifest = load_manifest(data_dir)
    root = resolve_data_dir(data_dir)
    if manifest.get("format") != "tajweed-riwayat-manifest-1":
        raise ValueError("Bad riwayat manifest format")
    entries = manifest.get("entries", {})
    if set(entries) != set(RIWAYAT_REGISTRY):
        raise ValueError(
            f"Manifest entries mismatch: missing={set(RIWAYAT_REGISTRY)-set(entries)} "
            f"extra={set(entries)-set(RIWAYAT_REGISTRY)}"
        )
    if verify_files:
        hafs_root = _find_first(root, ["hafs/MANIFEST.json"])
        if hafs_root is not None:
            hman = json.loads(hafs_root.read_text(encoding="utf-8"))
            for fname, key in (
                ("quran.json.gz", "quran"),
                ("tajweed.rules.json.gz", "rules"),
            ):
                fp = hafs_root.parent / fname
                if not fp.exists():
                    raise ValueError(f"Missing Hafs pack {fp}")
                data = fp.read_bytes()
                if _sha256(data) != hman[key]["gz_sha256"]:
                    raise ValueError(f"Hafs gz sha256 mismatch for {fname}")
                if _sha256(gzip.decompress(data)) != hman[key]["json_sha256"]:
                    raise ValueError(f"Hafs json sha256 mismatch for {fname}")
        for rid, entry in entries.items():
            if rid == "hafs":
                continue
            if entry["support_level"] == "full":
                fp = None
                for cand in (
                    root / "riwayat" / "packs" / f"{rid}.json.gz",
                    PACKAGE_DATA_DIR / "riwayat" / "packs" / f"{rid}.json.gz",
                ):
                    if cand.exists():
                        fp = cand
                        break
                if fp is None:
                    raise ValueError(f"Missing pack for {rid}")
                if _sha256(fp.read_bytes()) != entry.get("pack_sha256"):
                    raise ValueError(f"Pack sha256 mismatch for {rid}")
            else:
                fp = None
                for cand in (
                    root / "riwayat" / "overlays" / f"{rid}.json",
                    PACKAGE_DATA_DIR / "riwayat" / "overlays" / f"{rid}.json",
                ):
                    if cand.exists():
                        fp = cand
                        break
                if fp is None:
                    raise ValueError(f"Missing overlay for {rid}")
                if _sha256(fp.read_bytes()) != entry.get("overlay_sha256"):
                    raise ValueError(f"Overlay sha256 mismatch for {rid}")
    return manifest


__all__ = [
    "PACKAGE_DATA_DIR",
    "PAUSE_TOKENS",
    "PAUSE_CHARS",
    "INLINE_MARKERS",
    "resolve_data_dir",
    "load_hafs_data",
    "load_sifat",
    "load_profiles",
    "load_profile",
    "load_manifest",
    "load_sources",
    "load_curated_ops",
    "madd_policy_for",
    "get_riwayah_info",
    "PackStore",
    "OverlayStore",
    "clean_base_ayah",
    "strip_hafs_inline_markers",
    "apply_cleanup_to_tokens",
    "hafs_ayahs_for",
    "riwayah_ayahs_for_hafs",
    "validate_manifest",
]
