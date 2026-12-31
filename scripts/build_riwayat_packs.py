#!/usr/bin/env python3
"""Build normalized non-Hafs full text packs from Quranpedia raw dumps.

Raw dumps are build-time inputs (default /tmp; never committed). The script
verifies decompressed-JSON hashes against ``sources.json``, normalizes the 7
non-Hafs packs, audits counts/charset/hints, writes deterministic gzipped pack
files and updates ``MANIFEST.json`` entries.

Examples:
  python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe
  python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check
  python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --write-samples
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.riwayat.normalize import (  # noqa: E402
    CANONICAL_LETTERS,
    PAUSE_CHARS,
    normalize_raw_pack,
    strip_marks,
)
from tajweed_embeddings.riwayat.registry import (  # noqa: E402
    RIWAYAT_REGISTRY,
    available_riwayat,
)

PACKAGE_DATA = SRC / "tajweed_embeddings" / "data"
RIWAYAT_DIR = PACKAGE_DATA / "riwayat"
DUMP_BY_RIWAYAH = {
    "warsh": 4,
    "bazzi": 5,
    "duri_abu_amr": 6,
    "qalun": 7,
    "qunbul": 8,
    "shubah": 9,
    "susi": 10,
}
EXPECTED_COUNTS = {
    "warsh": 6214,
    "bazzi": 6220,
    "duri_abu_amr": 6218,
    "qalun": 6214,
    "qunbul": 6220,
    "shubah": 6236,
    "susi": 6218,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _audit_pack(rid: str, pack: dict, raw_json: dict) -> dict:
    # Canonical charset audit over all normalized text
    total_letters = 0
    for sk, sdata in pack["surahs"].items():
        ayahs = sdata["ayahs"]
        if not ayahs:
            raise ValueError(f"{rid} sura {sk} has no ayahs")
        nums = sorted(int(k) for k in ayahs)
        if nums != list(range(1, len(nums) + 1)):
            raise ValueError(f"{rid} sura {sk} local numbering not contiguous")
        for ak, adata in ayahs.items():
            text = adata["text"]
            for ch in text:
                if ch not in CANONICAL_LETTERS and ch not in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙ ":
                    raise ValueError(
                        f"{rid} {sk}:{ak} bad canonical char U+{ord(ch):04X}"
                    )
            nletters = len(strip_marks(text))
            total_letters += nletters
            for key, vals in adata.get("hints", {}).items():
                for v in vals:
                    if key in ("taqlil", "imala", "small_seen"):
                        if not (0 <= int(v) < nletters):
                            raise ValueError(f"{rid} {sk}:{ak} hint {key} out of range")
                    elif key == "hamza_ibdal":
                        if not (0 <= int(v["letter"]) < nletters):
                            raise ValueError(f"{rid} {sk}:{ak} hamza_ibdal out of range")
                    elif key == "two_hamza":
                        for k2 in ("first", "second", "carrier"):
                            if v.get(k2) is not None and not (0 <= int(v[k2]) < nletters):
                                raise ValueError(f"{rid} {sk}:{ak} two_hamza {k2} out of range")
                    elif key == "naql":
                        for k2 in ("acceptor", "hamza"):
                            if not (0 <= int(v[k2]) < nletters):
                                raise ValueError(f"{rid} {sk}:{ak} naql {k2} out of range")
                    elif key == "idgham_kabeer_restore":
                        if not (0 <= int(v["letter"]) < nletters):
                            raise ValueError(f"{rid} {sk}:{ak} restore out of range")
    if pack["ayah_count"] != EXPECTED_COUNTS[rid]:
        raise ValueError(
            f"{rid}: ayah_count {pack['ayah_count']} != expected {EXPECTED_COUNTS[rid]}"
        )
    if pack["sura_count"] != 114:
        raise ValueError(f"{rid}: expected 114 surahs")
    # Key token presence checks (role-based, normalized text)
    checks = {
        "warsh": [(2, "يُومِنُونَ"), (2, "ءَآنذَر"), (23, "قَدَ"), (41, "ءَآعْجَمِيٌّ")],
        "susi": [(2, "يُومِنُونَ"), (79, "ٱلْمَاوَىٰ"), (2, "فِيه"), (2, "يَعْلَم")],
        "shubah": [(2, "ءَأَنذَر"), (41, "ءَأَعْجَمِيٌّ"), (83, "رَّان")],
        "qalun": [(2, "ءَأَنذَر")],
        "bazzi": [(1, "عَلَيْهِمُۥ"), (2, "ءَأَنذَر"), (36, "ٱلْقُرَانِ")],
        "qunbul": [(1, "سِرَٰطَ"), (2, "ءَأَنذَر")],
        "duri_abu_amr": [(114, "ٱلنَّاسِ"), (3, "يُؤَدِّهْ"), (2, "ءَأَنذَر")],
    }
    for su, token in checks.get(rid, []):
        sdata = pack["surahs"][str(su)]
        found = any(token in adata["text"] for adata in sdata["ayahs"].values())
        if not found:
            raise ValueError(f"{rid} key token {token!r} missing in sura {su}")
    return {"total_letters": total_letters, "surahs": 114, "ayahs": pack["ayah_count"]}


def build_pack(rid: str, raw_dir: Path, sources: dict, hafs_quran: dict) -> tuple[dict, dict]:
    dump_id = DUMP_BY_RIWAYAH[rid]
    dump = sources["quranpedia"]["dumps"][str(dump_id)]
    gz_path = raw_dir / f"mushafs-{dump_id}.json.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing raw dump: {gz_path}")
    raw_bytes = gzip.decompress(gz_path.read_bytes())
    sha = _sha256(raw_bytes)
    if sha != dump["json_sha256"]:
        raise ValueError(
            f"Raw dump {gz_path} decompressed sha256 mismatch: {sha} != {dump['json_sha256']}. "
            "Update sources.json/manifest explicitly if the source changed."
        )
    if len(raw_bytes) != dump["json_bytes"]:
        raise ValueError(f"Raw dump {gz_path} size mismatch")
    raw_json = json.loads(raw_bytes.decode("utf-8"))
    source_info = {
        "provider": "Quranpedia",
        "dump_url": dump["url"],
        "dump_version": dump["internal_version"],
        "manifest_version": sources["quranpedia"]["manifest_version"],
        "raw_json_sha256": sha,
        "raw_json_bytes": len(raw_bytes),
    }
    pack = normalize_raw_pack(rid, raw_json, hafs_quran, source_info)
    audit = _audit_pack(rid, pack, raw_json)
    return pack, audit


def _build_manifest(sources: dict, pack_summaries: dict, existing: dict | None) -> dict:
    hafs_manifest_path = PACKAGE_DATA / "hafs" / "MANIFEST.json"
    hafs_man = json.loads(hafs_manifest_path.read_text(encoding="utf-8"))
    entries = dict((existing or {}).get("entries", {}))
    # Hafs entry
    entries["hafs"] = {
        "id": "hafs",
        "support_level": "full",
        "layout_version": "hafs-legacy-1",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "numbering_school": "kufi",
        "sura_count": 114,
        "ayah_numbering": "hafs",
        "source_url": "https://tanzil.net/",
        "source_version": "wasl-4",
        "license": "see data/riwayat/NOTICE.md",
        "pack_sha256": hafs_man["quran"]["gz_sha256"],
        "rules_pack_sha256": hafs_man["rules"]["gz_sha256"],
        "normalization_version": "hafs-legacy-tanzil",
        "rule_profile_version": "riwayat-profile-1",
        "conflicts_count": 0,
    }
    for rid, summ in pack_summaries.items():
        meta = RIWAYAT_REGISTRY[rid]
        entries[rid] = {
            "id": rid,
            "support_level": "full",
            "layout_version": "riwayat-extended-20",
            "ayah_count": summ["ayah_count"],
            "classical_ayah_count": meta["classical_ayah_count"],
            "numbering_school": meta["numbering_school"],
            "sura_count": summ["sura_count"],
            "ayah_numbering": "riwayah",
            "source_url": summ["source"]["dump_url"],
            "source_version": summ["source"]["dump_version"],
            "license": "see data/riwayat/NOTICE.md",
            "raw_json_sha256": summ["source"]["raw_json_sha256"],
            "pack_sha256": summ.get("gz_sha256", summ["pack_sha256"]),
            "normalization_version": "riwayat-norm-2",
            "rule_profile_version": "riwayat-profile-1",
            "conflicts_count": 0,
        }
    # Ensure all 20 entries exist (overlay placeholders overwritten by overlay build)
    for rid in available_riwayat():
        if rid not in entries:
            meta = RIWAYAT_REGISTRY[rid]
            entries[rid] = {
                "id": rid,
                "support_level": meta["support_level"],
                "layout_version": "riwayat-extended-20",
                "ayah_count": meta["ayah_count"],
                "classical_ayah_count": meta["classical_ayah_count"],
                "numbering_school": meta["numbering_school"],
                "sura_count": 114,
                "ayah_numbering": meta["ayah_numbering"],
                "source_url": "https://github.com/mohcineelharras/qiraat-dataset",
                "overlay_source": "qiraat-dataset Tier B farsh + curated ops",
                "source_version": "overlay-2",
                "license": "see data/riwayat/NOTICE.md",
                "normalization_version": "riwayat-norm-2",
                "rule_profile_version": "riwayat-profile-1",
            }
    manifest = {
        "format": "tajweed-riwayat-manifest-1",
        "version": "2.3.0",
        "generated_at": "2026-12-31",
        "hafs_reference": {
            "plain_quran_sha256": hafs_man["quran"]["plain_sha256"],
            "plain_rules_sha256": hafs_man["rules"]["plain_sha256"],
            "quran_gz_sha256": hafs_man["quran"]["gz_sha256"],
            "rules_gz_sha256": hafs_man["rules"]["gz_sha256"],
            "rules_data_version": "wasl-4",
        },
        "normalization_version": "riwayat-norm-2",
        "rule_profile_version": "riwayat-profile-1",
        "qd1_source": {
            "repo": sources["qiraat_dataset"]["repo"],
            "license": sources["qiraat_dataset"]["license"],
            "snapshot_sha256": sources["qiraat_dataset"]["snapshot_sha256"],
            "stats": sources["qiraat_dataset"]["stats"],
            "missing_snapshot_files": sources["qiraat_dataset"]["missing_snapshot_files"],
        },
        "q2_source": {
            "source": sources["qiraat_json"]["source"],
            "not_bundled": True,
            "internal_version": sources["qiraat_json"]["internal_version"],
            "decompressed_json_sha256": sources["qiraat_json"]["decompressed_json_sha256"],
            "ayahs": sources["qiraat_json"]["ayahs"],
            "surahs": sources["qiraat_json"]["surahs"],
            "rawi_ayah_mentions": sources["qiraat_json"]["rawi_ayah_mentions"],
            "missing_surahs": sources["qiraat_json"]["missing_surahs"],
        },
        "entries": {rid: entries[rid] for rid in available_riwayat()},
        "conflicts": (existing or {}).get("conflicts", []),
        "scholarly_review": {
            "status": "not_reviewed",
            "date": "2026-12-31",
            "open_items": [
                "Conflicts listed in manifest/profiles (Duri/Susi ayah count, Susi 11:41 degree, Warsh 68:1, Qunbul 1:6/1:7, etc.)",
                "Full farsh parity for overlays; full Hamza/Hisham waqf on hamza; general rawm/ishmam stop styles",
                "Kisa'i ha al-ta'nith and Ya'qub ha al-sakt stop details; muqattaat length tables",
                "Legal review of KFGQPC/Quranpedia/QD1 redistribution terms",
            ],
        },
        "audit": {
            "pack_audits": (existing or {}).get("audit", {}).get("pack_audits", {}),
        },
    }
    if existing and "audit" in existing:
        manifest["audit"].update(
            {k: v for k, v in existing["audit"].items() if k != "pack_audits"}
        )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", default=str(RIWAYAT_DIR))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write-samples", action="store_true")
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    sources = json.loads((out_dir / "sources.json").read_text(encoding="utf-8"))
    hafs_quran = json.loads(
        gzip.decompress((PACKAGE_DATA / "hafs" / "quran.json.gz").read_bytes()).decode("utf-8")
    )

    summaries = {}
    pack_objects = {}
    audits = {}
    for rid in DUMP_BY_RIWAYAH:
        pack, audit = build_pack(rid, raw_dir, sources, hafs_quran)
        data = _json_bytes(pack)
        summary = {
            "id": rid,
            "ayah_count": pack["ayah_count"],
            "sura_count": pack["sura_count"],
            "source": pack["source"],
            "pack_sha256": _sha256(data),
            "gz_sha256": _sha256(_gz(data)),
            "gz_bytes": len(_gz(data)),
            "json_bytes": len(data),
        }
        summaries[rid] = summary
        pack_objects[rid] = pack
        audits[rid] = audit

    if args.check:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for rid, summary in summaries.items():
                committed = out_dir / "packs" / f"{rid}.json.gz"
                if not committed.exists():
                    raise SystemExit(f"Missing committed pack: {committed}")
                if _sha256(committed.read_bytes()) != summary["gz_sha256"]:
                    raise SystemExit(f"Pack bytes differ on rebuild: {rid}")
        print("Riwayat full packs are up to date (deterministic rebuild matches: "
              + ", ".join(f"{r}={summaries[r]['gz_bytes']}B" for r in summaries) + ")")
    else:
        packs_dir = out_dir / "packs"
        packs_dir.mkdir(parents=True, exist_ok=True)
        for rid in summaries:
            (packs_dir / f"{rid}.json.gz").write_bytes(_gz(_json_bytes(pack_objects[rid])))
        existing_path = out_dir / "MANIFEST.json"
        existing = (
            json.loads(existing_path.read_text(encoding="utf-8"))
            if existing_path.exists()
            else None
        )
        man = _build_manifest(sources, summaries, existing)
        man.setdefault("audit", {})["pack_audits"] = audits
        existing_path.write_text(
            json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("Wrote packs: " + ", ".join(f"{r}={summaries[r]['gz_bytes']}B" for r in summaries))

    if args.write_samples:
        fixture = {
            "description": "Raw + normalized key verses per full pack for normalizer regression",
            "normalization_version": "riwayat-norm-2",
            "packs": {},
        }
        key_refs = {
            "warsh": [(2, 6), (2, 13), (7, 44), (11, 41), (12, 11), (23, 1), (41, 44), (79, 41), (83, 14)],
            "bazzi": [(1, 7), (2, 6), (2, 13), (41, 44), (68, 1)],
            "duri_abu_amr": [(1, 7), (2, 6), (2, 13), (3, 75), (7, 44), (11, 41), (17, 72), (114, 1)],
            "qalun": [(1, 7), (2, 6), (2, 13), (9, 109), (68, 1)],
            "qunbul": [(1, 7), (2, 6), (2, 13), (41, 44), (52, 37)],
            "shubah": [(2, 6), (2, 13), (17, 72), (41, 44), (83, 14)],
            "susi": [(1, 3), (1, 4), (2, 2), (2, 3), (2, 6), (2, 13), (11, 41), (79, 41), (83, 14)],
        }
        for rid, dump_id in DUMP_BY_RIWAYAH.items():
            raw_json = json.loads(
                gzip.decompress((raw_dir / f"mushafs-{dump_id}.json.gz").read_bytes()).decode(
                    "utf-8"
                )
            )
            pack = pack_objects[rid]
            raw_by_ref = {}
            for s in raw_json["data"]["surahs"]:
                for a in s["ayahs"]:
                    for h in a.get("number_in_hafs", []):
                        raw_by_ref.setdefault((int(s["id"]), int(h)), []).append(a)
            samples = {}
            for su, ha in key_refs[rid]:
                raw_entries = raw_by_ref.get((su, ha), [])
                if not raw_entries:
                    continue
                a = raw_entries[0]
                local = int(a["number"])
                norm_entry = pack["surahs"][str(su)]["ayahs"][str(local)]
                samples[f"{su}:{ha}"] = {
                    "local_ayah": local,
                    "raw": a["text"],
                    "normalized": norm_entry["text"],
                    "hints": norm_entry.get("hints", {}),
                }
            fixture["packs"][rid] = samples
        fix_path = ROOT / "test" / "fixtures" / "riwayat_raw_samples.json"
        fix_path.parent.mkdir(parents=True, exist_ok=True)
        fix_path.write_text(
            json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote raw samples fixture: {fix_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
