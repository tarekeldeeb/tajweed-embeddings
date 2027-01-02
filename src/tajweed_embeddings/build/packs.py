"""Build v3 non-Hafs full text packs from the committed v2.3 pack inputs.

Inputs (build-time only, kept in the repository as provenance):
  ``src/tajweed_embeddings/data/riwayat/packs/<id>.json.gz``

Outputs (packaged runtime data):
  ``src/tajweed_embeddings/data/engine/text/<id>.json.gz``
  schema ``tajweed-v3-pack-1``, hints ``tajweed-v3-hints-1``.

The v2.3 normalization is already canonical for the non-Hafs full packs
(strip inline markers/tatweel, keep pause glyphs, ``آ`` -> ``ا`` + maddah),
so the text is carried unchanged.  Raw hints are upgraded to the typed v3
hint record list (``{version: "v3-hints-1", records: [...]}``) with every
index validated against the filtered-letter count of the effective text.

``python scripts/build_v3_packs.py --check`` is byte-deterministic.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .normalize import CANONICAL_LETTERS, HARAKA_MARKS, PAUSE_CHARS, strip_marks

PACKAGE_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_IN_DIR = PACKAGE_DATA_DIR / "riwayat" / "packs"
DEFAULT_OUT_DIR = PACKAGE_DATA_DIR / "engine" / "text"

PACK_SCHEMA = "tajweed-v3-pack-1"
HINTS_SCHEMA = "tajweed-v3-hints-1"
NORMALIZATION_VERSION = "v3-norm-1"
HINTS_VERSION = "v3-hints-1"

FULL_PACK_IDS = (
    "warsh",
    "qalun",
    "bazzi",
    "qunbul",
    "duri_abu_amr",
    "susi",
    "shubah",
)

# Canonical allowed characters in v3 effective text: the 41 canonical
# letters + haraka marks + pause glyphs + space.
_TASHKEEL = set("ًٌٍََُِّْٓ۠")
_ALLOWED_TEXT = (
    set(CANONICAL_LETTERS)
    | set(HARAKA_MARKS)
    | set(PAUSE_CHARS)
    | _TASHKEEL
    | {" ", "\u0653", "\u0654", "۟"}
)


class PackConversionError(ValueError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gzip_bytes(data: bytes) -> bytes:
    """Deterministic gzip (mtime=0, compresslevel 9)."""
    return gzip.compress(data, compresslevel=9, mtime=0)


def canonical_json_bytes(obj: Any) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _check_index(value: Any, n: int, ctx: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PackConversionError(f"{ctx}: expected int index, got {value!r}")
    if not (0 <= value < n):
        raise PackConversionError(f"{ctx}: index {value} out of range (n={n})")
    return value


def _letter_at(letters: str, idx: int, ctx: str) -> str:
    _check_index(idx, len(letters), ctx)
    return letters[idx]


def _anchor(record: Dict[str, Any], n: int, ctx: str) -> int:
    """Choose the token a multi-index hint record anchors on."""
    for key in ("second", "carrier", "acceptor", "letter"):
        val = record.get(key)
        if val is not None:
            return _check_index(int(val), n, f"{ctx}.{key}")
    raise PackConversionError(f"{ctx}: hint record has no anchor index")


def convert_hints(raw_hints: Optional[dict], letters: str, ctx: str) -> Dict[str, Any]:
    """Convert v2 per-ayah hint dict to a v3 ``tajweed-v3-hints-1`` document."""
    records: List[Dict[str, Any]] = []
    n = len(letters)
    raw_hints = raw_hints or {}
    kind_order = sorted(raw_hints.keys())
    for kind in kind_order:
        vals = raw_hints.get(kind) or []
        if kind == "two_hamza":
            for h in vals:
                first = _check_index(int(h["first"]), n, f"{ctx}.two_hamza.first")
                second = h.get("second")
                carrier = h.get("carrier")
                if second is not None:
                    second = _check_index(int(second), n, f"{ctx}.two_hamza.second")
                if carrier is not None:
                    carrier = _check_index(int(carrier), n, f"{ctx}.two_hamza.carrier")
                anchor = second if second is not None else (
                    carrier if carrier is not None else first
                )
                records.append(
                    {
                        "kind": "two_hamza",
                        "letter_index": anchor,
                        "letter": _letter_at(letters, anchor, f"{ctx}.two_hamza"),
                        "first": first,
                        "second": second,
                        "face": h.get("face") or "tahqiq",
                        "idkhal": bool(h.get("idkhal", False)),
                        "carrier": carrier,
                        "madd_rule": h.get("madd_rule"),
                        "madd_count": h.get("madd_count"),
                    }
                )
        elif kind == "hamza_ibdal":
            for h in vals:
                li = _check_index(int(h["letter"]), n, f"{ctx}.hamza_ibdal.letter")
                records.append(
                    {
                        "kind": "hamza_ibdal",
                        "letter_index": li,
                        "letter": letters[li],
                        "ibdal_kind": h.get("kind", "sakin"),
                    }
                )
        elif kind == "naql":
            for h in vals:
                acc = _check_index(int(h["acceptor"]), n, f"{ctx}.naql.acceptor")
                ham = _check_index(int(h["hamza"]), n, f"{ctx}.naql.hamza")
                haraka = h.get("haraka", "fatha")
                for role, idx in (("acceptor", acc), ("hamza", ham)):
                    records.append(
                        {
                            "kind": "naql",
                            "letter_index": idx,
                            "letter": letters[idx],
                            "acceptor": acc,
                            "hamza": ham,
                            "haraka": haraka,
                            "role": role,
                        }
                    )
        elif kind in ("imala", "taqlil"):
            for v in vals:
                li = _check_index(int(v), n, f"{ctx}.{kind}")
                records.append(
                    {
                        "kind": kind,
                        "letter_index": li,
                        "letter": letters[li],
                        "imala_kind": "kubra" if kind == "imala" else "sughra",
                        "carrier": True,
                    }
                )
        elif kind == "ishmam":
            for v in vals:
                li = _check_index(int(v["letter"]), n, f"{ctx}.ishmam.letter")
                records.append(
                    {
                        "kind": "ishmam",
                        "letter_index": li,
                        "letter": letters[li],
                        "ishmam_kind": v.get("kind", "qaf"),
                    }
                )
        elif kind == "idgham_kabeer_restore":
            for h in vals:
                li = _check_index(int(h["letter"]), n, f"{ctx}.idgham_kabeer_restore")
                records.append(
                    {
                        "kind": "idgham_kabeer_restore",
                        "letter_index": li,
                        "letter": letters[li],
                        "haraka": h.get("haraka", "fatha"),
                    }
                )
        elif kind == "small_seen":
            for v in vals:
                if isinstance(v, dict):
                    li = _check_index(int(v["letter"]), n, f"{ctx}.small_seen")
                    default_face = v.get("default_face", "sin")
                    alt_face = v.get("alt_face", "sad")
                else:
                    li = _check_index(int(v), n, f"{ctx}.small_seen")
                    default_face, alt_face = "sin", "sad"
                records.append(
                    {
                        "kind": "small_seen",
                        "letter_index": li,
                        "letter": letters[li],
                        "default_face": default_face,
                        "alt_face": alt_face,
                    }
                )
        elif kind == "sakt":
            for h in vals:
                li = _check_index(int(h["letter"]), n, f"{ctx}.sakt")
                records.append(
                    {
                        "kind": "sakt",
                        "letter_index": li,
                        "letter": letters[li],
                        "sakt_kind": h.get("kind", "sakt"),
                    }
                )
        elif kind == "fixed_flags":
            for h in vals:
                li = _check_index(int(h["letter"]), n, f"{ctx}.fixed_flags")
                src = h.get("source")
                if not src:
                    raise PackConversionError(f"{ctx}: fixed_flags record needs source")
                records.append(
                    {
                        "kind": "fixed_flags",
                        "letter_index": li,
                        "letter": letters[li],
                        "flags": dict(h.get("flags") or {}),
                        "metadata": dict(h.get("metadata") or {}),
                        "source": str(src),
                    }
                )
        else:
            raise PackConversionError(f"{ctx}: unknown v2 hint kind {kind!r}")

    records.sort(
        key=lambda r: (
            r["letter_index"],
            r["kind"],
            json.dumps(r, ensure_ascii=False, sort_keys=True),
        )
    )
    return {"version": HINTS_VERSION, "records": records}


def _sub(r: Dict[str, Any], keys: Sequence[str]) -> Tuple:
    return tuple(r.get(k) for k in keys)


def _audit_text(text: str, ctx: str) -> int:
    for i, ch in enumerate(text):
        if ch not in _ALLOWED_TEXT:
            raise PackConversionError(
                f"{ctx}: non-canonical char U+{ord(ch):04X} {ch!r} at {i}"
            )
    return len(strip_marks(text))


def convert_pack(rid: str, raw: dict) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Convert a v2 ``tajweed-riwayat-pack-1`` object to v3."""
    if raw.get("id") != rid:
        raise PackConversionError(f"pack id mismatch: {raw.get('id')!r} != {rid!r}")
    surahs_out: Dict[str, Any] = {}
    total_ayahs = 0
    total_letters = 0
    hint_counts: Dict[str, int] = {}
    for sk in sorted(raw.get("surahs", {}), key=lambda s: int(s)):
        sdata = raw["surahs"][sk]
        ayahs = sdata.get("ayahs", {})
        nums = sorted(int(k) for k in ayahs)
        if nums != list(range(1, len(nums) + 1)):
            raise PackConversionError(f"{rid} sura {sk}: non-contiguous ayah numbers")
        ayahs_out: Dict[str, Any] = {}
        for ak in sorted(ayahs, key=lambda a: int(a)):
            adata = ayahs[ak]
            text = adata.get("text", "")
            if not text:
                raise PackConversionError(f"{rid} {sk}:{ak}: empty text")
            ctx = f"{rid} {sk}:{ak}"
            nletters = _audit_text(text, ctx)
            total_letters += nletters
            letters = strip_marks(text)
            if len(letters) != nletters:
                raise PackConversionError(f"{ctx}: filtered letter count mismatch")
            hints_doc = convert_hints(adata.get("hints"), letters, ctx)
            for rec in hints_doc["records"]:
                hint_counts[rec["kind"]] = hint_counts.get(rec["kind"], 0) + 1
            entry = {
                "hafs_ayahs": [int(x) for x in adata.get("hafs_ayahs", [])],
                "text": text,
                "hints": hints_doc,
            }
            ayahs_out[ak] = entry
            total_ayahs += 1
        surahs_out[sk] = {"ayah_count": len(ayahs_out), "ayahs": ayahs_out}

    pack = {
        "schema": PACK_SCHEMA,
        "id": rid,
        "normalization_version": NORMALIZATION_VERSION,
        "hints_version": HINTS_VERSION,
        "ayah_count": total_ayahs,
        "sura_count": len(surahs_out),
        "basmala_in_ayah": bool(raw.get("basmala_in_ayah", False)),
        "source": dict(raw.get("source") or {}),
        "surahs": surahs_out,
    }
    if total_ayahs != int(raw.get("ayah_count", total_ayahs)):
        raise PackConversionError(
            f"{rid}: ayah_count {total_ayahs} != source {raw.get('ayah_count')}"
        )
    audit = {
        "id": rid,
        "ayah_count": total_ayahs,
        "sura_count": len(surahs_out),
        "total_letters": total_letters,
        "hint_counts": dict(sorted(hint_counts.items())),
    }
    return pack, audit


def load_v2_pack(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def build_one(rid: str, in_dir: Path = DEFAULT_IN_DIR) -> Tuple[dict, dict]:
    src = Path(in_dir) / f"{rid}.json.gz"
    raw = load_v2_pack(src)
    return convert_pack(rid, raw)


def build_all(
    in_dir: Path = DEFAULT_IN_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    check: bool = False,
) -> Dict[str, Any]:
    """Build (or check) all 7 v3 full packs. Returns a JSON-able report."""
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    report: Dict[str, Any] = {"schema": "tajweed-v3-build-report/1", "packs": {}}
    diffs: List[str] = []
    for rid in FULL_PACK_IDS:
        pack, audit = build_one(rid, in_dir)
        data = canonical_json_bytes(pack)
        gz = gzip_bytes(data)
        target = out_dir / f"{rid}.json.gz"
        report["packs"][rid] = {
            "json_sha256": _sha256(data),
            "gz_sha256": _sha256(gz),
            "json_bytes": len(data),
            "gz_bytes": len(gz),
            **audit,
        }
        if check:
            if not target.exists():
                diffs.append(f"missing {target}")
            elif _sha256(target.read_bytes()) != _sha256(gz):
                diffs.append(f"bytes differ on rebuild: {target}")
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gz)
    report["ok"] = not diffs
    report["diffs"] = diffs
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build v3 non-Hafs full text packs")
    parser.add_argument("--in-dir", default=str(DEFAULT_IN_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", action="store_true", help="print report JSON")
    args = parser.parse_args(argv)
    report = build_all(Path(args.in_dir), Path(args.out_dir), check=args.check)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    if args.check:
        if not report["ok"]:
            for d in report["diffs"]:
                print(f"ERROR: {d}", file=__import__("sys").stderr)
            return 1
        print(
            "v3 packs up to date: "
            + ", ".join(
                f"{r}={report['packs'][r]['gz_bytes']}B"
                for r in FULL_PACK_IDS
            )
        )
    else:
        print(
            "Wrote v3 packs: "
            + ", ".join(
                f"{r}={report['packs'][r]['gz_bytes']}B"
                for r in FULL_PACK_IDS
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
