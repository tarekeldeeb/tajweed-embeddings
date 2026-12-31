#!/usr/bin/env python3
"""Offline audit for the 20-riwayah package data (no network).

Checks:
  * manifest schema + file hashes for Hafs packs and all riwayat packs/overlays
  * full-pack schema, sura/ayah counts, canonical charset, hint bounds
  * overlay effective text canonical, word/rule ops valid, coverage honest
  * 20 profiles schema, supported rules/citations/confidence, madd policy table
  * size budget (<8 MB new packaged data, <25 MB total packaged data)
  * sources.json / NOTICE.md / golden artifacts present
Exit status 0 on success, 1 on any failure.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.riwayat import data as rdata  # noqa: E402
from tajweed_embeddings.riwayat.registry import RIWAYAT_REGISTRY  # noqa: E402
from tajweed_embeddings.riwayat.normalize import (  # noqa: E402
    CANONICAL_LETTERS,
    HARAKA_MARKS,
    PAUSE_CHARS,
)
from tajweed_embeddings.riwayat.layout import EXTENDED_LAYOUT, LEGACY_LAYOUT  # noqa: E402

DATA = rdata.PACKAGE_DATA_DIR
RIWAYAT = DATA / "riwayat"
OVERLAYS = ["hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
            "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
            "ruways", "rawh", "ishaq", "idris"]
MADD_TABLE = {
    "hafs": ([4, 5], [4, 5], [2], [6], [2, 4, 6], [0]),
    "shubah": ([4, 5], [4, 5], [2], [6], [2, 4, 6], [0]),
    "warsh": ([6], [6], [2, 4, 6], [6], [2, 4, 6], [6]),
    "qalun": ([2, 4], [4], [2], [6], [2, 4, 6], [0, 2, 4]),
    "bazzi": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "qunbul": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "duri_abu_amr": ([2, 4], [4], [2], [6], [2, 4, 6], [0]),
    "susi": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "hisham": ([2, 4], [4], [2], [6], [2, 4, 6], [0]),
    "ibn_dhakwan": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "khalaf_an_hamza": ([6], [6], [2], [6], [2, 4, 6], [0]),
    "khallad": ([6], [6], [2], [6], [2, 4, 6], [0]),
    "abu_al_harith": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "duri_kisai": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "ibn_wardan": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "ibn_jammaz": ([2], [4], [2], [6], [2, 4, 6], [2]),
    "ruways": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "rawh": ([2], [4], [2], [6], [2, 4, 6], [0]),
    "ishaq": ([4], [4], [2], [6], [2, 4, 6], [0]),
    "idris": ([4], [4], [2], [6], [2, 4, 6], [0]),
}
ALLOWED_PACK = set(CANONICAL_LETTERS) | set(HARAKA_MARKS) | set(PAUSE_CHARS) | set("۟ ") | {"\u0653", "\u0654"}
ALLOWED_EFFECTIVE = set(CANONICAL_LETTERS) | set(HARAKA_MARKS) | set("۟ ٰ ٱ ۥ ۦ ٔ")


def fail(errors, msg):
    errors.append(msg)


def audit(errors):
    manifest = rdata.validate_manifest(True)
    assert len(manifest["entries"]) == 20
    # profiles
    profiles_doc = rdata.load_profiles()
    if profiles_doc.get("schema") != "tajweed-riwayat-profiles-1":
        fail(errors, "profiles schema")
    profiles = profiles_doc["profiles"]
    if set(profiles) != set(RIWAYAT_REGISTRY):
        fail(errors, "profiles ids mismatch")
    confs = {"high", "medium", "low", "deferred"}
    for rid, prof in profiles.items():
        sup = prof.get("supported_rules", [])
        rc = prof.get("rule_confidence", {})
        cites = prof.get("rule_citations", {})
        if not sup:
            fail(errors, f"{rid}: empty supported_rules")
        for r in sup:
            if r not in rc or rc[r] not in confs:
                fail(errors, f"{rid}: missing/bad confidence for {r}")
            if not cites.get(r):
                fail(errors, f"{rid}: missing citation for {r}")
        for r in rc:
            if r not in sup:
                fail(errors, f"{rid}: confidence for unsupported {r}")
        mp = prof.get("madd_policy", {})
        row = MADD_TABLE.get(rid)
        if row is None:
            fail(errors, f"{rid}: no madd table row")
        else:
            keys = ("madd_munfasil", "madd_muttasil", "madd_badal", "madd_6", "madd_246", "silat")
            for k, expected in zip(keys, row):
                if list(mp.get(k, {}).get("counts", [])) != expected:
                    fail(errors, f"{rid}: madd counts {k} {mp.get(k)} != {expected}")
        if prof.get("metadata", {}).get("support_level") != RIWAYAT_REGISTRY[rid]["support_level"]:
            fail(errors, f"{rid}: profile support_level mismatch")
        for face in prof.get("optional_faces", []):
            for field in ("rule", "faces", "default_face", "confidence", "source"):
                if field not in face:
                    fail(errors, f"{rid}: optional face missing {field}")
    # layouts
    if len(LEGACY_LAYOUT.rule_names) != 23 or LEGACY_LAYOUT.embedding_dim != 86:
        fail(errors, "legacy layout constants")
    if len(EXTENDED_LAYOUT.rule_names) != 34 or EXTENDED_LAYOUT.embedding_dim != 97:
        fail(errors, "extended layout constants")
    if list(EXTENDED_LAYOUT.rule_names[:23]) != list(LEGACY_LAYOUT.rule_names):
        fail(errors, "extended layout does not preserve legacy rule order")
    # full packs
    for rid, reg in RIWAYAT_REGISTRY.items():
        if reg["support_level"] != "full" or rid == "hafs":
            continue
        ps = rdata.PackStore(rid)
        pack = ps.pack
        if len(pack.get("surahs", {})) != 114:
            fail(errors, f"{rid}: surah count {len(pack.get('surahs', {}))}")
        total = 0
        for sk, sdata in pack.get("surahs", {}).items():
            ayahs = sdata.get("ayahs", {})
            nums = sorted(int(k) for k in ayahs)
            if nums != list(range(1, len(nums) + 1)):
                fail(errors, f"{rid}: non-contiguous ayah numbering sura {sk}")
            total += len(nums)
            for ak, ad in ayahs.items():
                text = ad.get("text", "")
                if not text:
                    fail(errors, f"{rid}: empty ayah {sk}:{ak}")
                bad = [c for c in text if c not in ALLOWED_PACK]
                if bad:
                    fail(errors, f"{rid}: bad chars {set(hex(ord(c)) for c in bad)} at {sk}:{ak}")
                nh = len(ad.get("hafs_ayahs", []))
                for k, v in (ad.get("hints", {}) or {}).items():
                    if isinstance(v, list):
                        for entry in v:
                            if isinstance(entry, int):
                                if not (0 <= entry < 100000):
                                    fail(errors, f"{rid}: hint out of range {k}")
                            elif isinstance(entry, dict):
                                for key in ("letter", "acceptor", "hamza"):
                                    if key in entry and not (0 <= int(entry[key]) < 100000):
                                        fail(errors, f"{rid}: hint {k}.{key} out of range")
        if total != reg["ayah_count"]:
            fail(errors, f"{rid}: ayah count {total} != {reg['ayah_count']}")
        # key ayah presence
        for h in [(1, 4), (2, 125), (3, 75), (41, 44), (83, 14), (114, 1)]:
            if not ps.riwayah_ayahs_for_hafs(*h):
                fail(errors, f"{rid}: missing key hafs ayah {h}")
    # overlays
    hafs_q, _, _ = rdata.load_hafs_data()
    for rid in OVERLAYS:
        ov = rdata.OverlayStore(rid, hafs_q)
        doc = ov.overlay
        if doc.get("support_level") != "overlay":
            fail(errors, f"{rid}: overlay support_level")
        if doc.get("ayah_numbering") != "hafs":
            fail(errors, f"{rid}: overlay ayah_numbering")
        cov = doc.get("farsh_overlay_coverage", {})
        if "matched_base_positions" not in cov:
            fail(errors, f"{rid}: missing coverage")
        eff = ov.effective_quran()
        for sk, ayat in eff.items():
            for ak, text in ayat.items():
                bad = [c for c in text if c not in ALLOWED_EFFECTIVE and c != " "]
                if bad:
                    fail(errors, f"{rid}: effective bad char {[hex(ord(c)) for c in bad]} at {sk}:{ak}")
                if any(ch in text for ch in "۪ۣۭۢ۬۫ۜۖۗۘۚۛۙـ"):
                    fail(errors, f"{rid}: forbidden marker/pause/tatweel in {sk}:{ak}")
        # validate word ops against base clean token list
        base_by_ayah = {}
        for op in doc.get("word_ops", []):
            su, ay = str(op["sura"]), str(op["ayah"])
            info = rdata.clean_base_ayah(hafs_q[su][ay])
            orig_no_pause = {i for i, _ in info}
            start = int(op["start_token"])
            old = op["old_tokens"]
            if any(start + k not in orig_no_pause for k in range(len(old))):
                fail(errors, f"{rid}: word_op out of range {su}:{ay} {start}")
            token_by_idx = dict(info)
            for k, tok in enumerate(old):
                if token_by_idx.get(start + k) != tok:
                    fail(errors, f"{rid}: word_op old mismatch {su}:{ay} {start}")
                    break
        # validate rule op targets
        for op in doc.get("rule_ops", []):
            if op.get("rule") and op["rule"] not in EXTENDED_LAYOUT.rule_names:
                fail(errors, f"{rid}: rule_op unknown rule {op['rule']}")
            eff_ayah = ov.effective_ayah(op["sura"], op["ayah"])
            wi = op.get("word_index")
            if wi is not None:
                eff_i = ov.base_token_to_effective(op["sura"], op["ayah"], int(wi))
                if eff_i is None or eff_i >= len(eff_ayah.split()):
                    fail(errors, f"{rid}: rule_op effective index invalid {op.get('sura')}:{op.get('ayah')}")
                elif op.get("word") and eff_ayah.split()[eff_i] != op["word"]:
                    fail(errors, f"{rid}: rule_op word mismatch {op.get('sura')}:{op.get('ayah')}")
        # optional faces fields
        for face in doc.get("optional_faces", []):
            for field in ("rule", "faces", "default_face", "confidence", "source"):
                if field not in face:
                    fail(errors, f"{rid}: overlay optional face missing {field}")
    # sources, NOTICE, golden, fixtures
    sources = rdata.load_sources()
    if sources.get("schema") != "tajweed-riwayat-sources-1":
        fail(errors, "sources schema")
    if not (RIWAYAT / "NOTICE.md").exists():
        fail(errors, "NOTICE.md missing")
    else:
        notice = (RIWAYAT / "NOTICE.md").read_text(encoding="utf-8")
        for needle in ("Quranpedia", "CC BY 4.0", "KFGQPC", "Tanzil", "legal"):
            if needle.lower() not in notice.lower():
                fail(errors, f"NOTICE missing {needle}")
    for rel in ("test/golden/hafs_golden.npz", "test/golden/hafs_golden.json",
                "test/fixtures/riwayat_raw_samples.json", "test/fixtures/qd1_samples.json",
                "test/fixtures/fixture_provenance.json"):
        if not (ROOT / rel).exists():
            fail(errors, f"missing artifact {rel}")
    # size budget
    new_files = []
    for base in (DATA / "hafs", RIWAYAT):
        if base.exists():
            for p in base.rglob("*"):
                if p.is_file():
                    new_files.append(p)
    new_bytes = sum(p.stat().st_size for p in new_files)
    if new_bytes >= 8 * 1024 * 1024:
        fail(errors, f"new packaged data {new_bytes} bytes >= 8 MB")
    total_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    if total_bytes >= 25 * 1024 * 1024:
        fail(errors, f"total package data {total_bytes} >= 25 MB")
    return new_bytes, total_bytes


def main() -> int:
    errors = []
    try:
        new_bytes, total_bytes = audit(errors)
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"verify_riwayat_packs: audit failed: {exc}", file=sys.stderr)
        return 1
    if errors:
        for e in errors[:50]:
            print("FAIL:", e, file=sys.stderr)
        print(f"verify_riwayat_packs: {len(errors)} failure(s)", file=sys.stderr)
        return 1
    print(f"verify_riwayat_packs: OK (new packaged data {new_bytes/1e6:.2f} MB; total {total_bytes/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
