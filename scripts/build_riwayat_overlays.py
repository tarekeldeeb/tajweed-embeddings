#!/usr/bin/env python3
"""Build the 12 riwayah overlay JSON files from QD1 Tier B farsh data + curated ops.

Raw QD1 snapshot is build-time input under --qd1-dir (never committed).
Overlays are normalized/derived representations on the Hafs base with Hafs
numbering; support_level is always "overlay".

Examples:
  python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds
  python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check
  python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --write-fixtures
"""
from __future__ import annotations

import argparse
import difflib
import glob
import gzip
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tajweed_embeddings.riwayat.data import (  # noqa: E402
    clean_base_ayah,
    strip_hafs_inline_markers,
)
from tajweed_embeddings.riwayat.normalize import (  # noqa: E402
    CANONICAL_LETTERS,
    PAUSE_CHARS,
    audit_text,
    has_qd1_placeholder,
    normalize_qd1_text,
    qd1_skeleton,
)
from tajweed_embeddings.riwayat.registry import (  # noqa: E402
    RIWAYAT_REGISTRY,
    available_riwayat,
)

PACKAGE_DATA = SRC / "tajweed_embeddings" / "data"
RIWAYAT_DIR = PACKAGE_DATA / "riwayat"
OVERLAYS = [
    "hisham", "ibn_dhakwan", "khalaf_an_hamza", "khallad",
    "abu_al_harith", "duri_kisai", "ibn_wardan", "ibn_jammaz",
    "ruways", "rawh", "ishaq", "idris",
]
QD1_KEY = {"khalaf_an_hamza": "khalaf_hamzah", "abu_al_harith": "abu_harith"}
EXPECTED_DIFS = 2270

# Word-level alignment for optional-face text metadata whose raw QD1/source
# string is either a multi-word phrase or uses non-effective hamza-seat
# orthography.  The face text is aligned to the effective target word (the
# first token / Abu Ja'far ibdal orthography) while preserving the distinct
# face names and readings.
FACE_TEXT_ALIGN = {
    "QD1:s059_a007_farsh_005": {
        "face_1": "يَكُونَ", "face_2": "تَكُونَ", "face_3": "يَكُونَ",
    },
    "QD1:s002_a282_farsh_170": {
        "face_1": "يُمِلَّ", "face_2": "يُمِلَّ",
    },
    "QD1:s004_a094_farsh_047": {
        "face_1": "مُومِنًا", "face_2": "مُومَنًا",
    },
    "QD1:s020_a133_farsh_038": {
        "face_1": "تَاتِهِم", "face_2": "يَاتِهِم",
    },
    "QD1:s028_a061_farsh_020": {
        "face_1": "ثُمَّ", "face_2": "ثُمَّ",
    },
    "Q2 4:18 rawi split": {
        "naql": "تُبْتُ", "tahqiq": "تُبْتُ", "other": "تُبْتُ",
    },
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def _load_hafs_quran() -> dict:
    p = PACKAGE_DATA / "quran.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    gz = PACKAGE_DATA / "hafs" / "quran.json.gz"
    return json.loads(gzip.decompress(gz.read_bytes()).decode("utf-8"))


def _verify_qd1(qd1_dir: Path, sources: dict) -> dict:
    hashes = sources["qiraat_dataset"]["snapshot_sha256"]
    for rel, expected in {
        "diff_index.json": hashes["diff_index.json"],
        "ayah_alignment.json": hashes["ayah_alignment.json"],
        "taxonomy.json": hashes["taxonomy.json"],
        "verse_systems.json": hashes["verse_systems.json"],
        "surah_counts.json": hashes["surah_counts.json"],
        "SOURCES_AND_LICENSES.md": hashes["SOURCES_AND_LICENSES.md"],
    }.items():
        p = qd1_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing QD1 snapshot file: {p}")
        if _sha256(p.read_bytes()) != expected:
            raise ValueError(
                f"QD1 snapshot hash mismatch for {rel}: {_sha256(p.read_bytes())} != {expected}. "
                "Update sources.json explicitly if the snapshot changed."
            )
    buf = b""
    files = sorted(glob.glob(str(qd1_dir / "surahs" / "*.json")))
    if len(files) != 114:
        raise ValueError(f"Expected 114 QD1 surah files, got {len(files)}")
    for p in files:
        buf += Path(p).read_bytes()
    if _sha256(buf) != hashes["surahs_concat_sorted"]:
        raise ValueError("QD1 surahs concatenated hash mismatch")
    diffs = []
    ras = 0
    for p in files:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        for diff in d.get("differences", []):
            if diff.get("type") == "farsh":
                diffs.append(diff)
            else:
                ras += 1
    if len(diffs) != EXPECTED_DIFS:
        raise ValueError(f"Expected {EXPECTED_DIFS} farsh differences, got {len(diffs)}")
    return {"farsh_diffs": diffs, "rasm_orthography_count": ras}


# ---------------------------------------------------------------------------
# Base ayah indexing / alignment
# ---------------------------------------------------------------------------
def _base_ayah_info(hafs_quran: dict, sura: int, ayah: int) -> dict:
    text = hafs_quran[str(sura)][str(ayah)]
    raw_tokens = text.split()
    clean = clean_base_ayah(text)
    return {
        "text": text,
        "raw_tokens": raw_tokens,
        "clean_items": clean,  # [(orig_idx, cleaned_token)]
        "orig_to_clean_pos": {i: k for k, (i, _) in enumerate(clean)},
        "clean_skels": [qd1_skeleton(w) for _, w in clean],
    }


def _align_diff_to_base(info: dict, hafs_text: str, word_index: Optional[int]) -> Tuple[Optional[Tuple[int, int]], str]:
    """Return ((orig_start, span_len), status)."""
    if has_qd1_placeholder(hafs_text):
        return None, "placeholder"
    try:
        qnorm = normalize_qd1_text(hafs_text)
    except ValueError:
        return None, "placeholder"
    qtoks = qnorm.split()
    qskels = [qd1_skeleton(w) for w in qtoks]
    if not qskels or any(not s for s in qskels):
        return None, "placeholder"
    base_skels = info["clean_skels"]
    n = len(qskels)
    matches = []
    for k in range(len(base_skels) - n + 1):
        if base_skels[k : k + n] == qskels:
            matches.append(k)
    if not matches:
        return None, "unmatched"
    # tie-break by nearest word_index (base clean word index; prefer exact)
    if len(matches) > 1 and word_index is not None:
        matches.sort(key=lambda k: (abs(k - int(word_index)), k))
    k = matches[0]
    span = info["clean_items"][k : k + n]
    orig_idxs = [i for i, _ in span]
    # Reject spans containing a standalone pause token between tokens.
    if orig_idxs != list(range(orig_idxs[0], orig_idxs[0] + n)):
        return None, "pause_span"
    # Ensure original tokens are not pause tokens
    for i in orig_idxs:
        tok = info["raw_tokens"][i]
        if tok and all(ch in PAUSE_CHARS for ch in tok):
            return None, "pause_span"
    return (orig_idxs[0], n), "matched"


def _working_base(info: dict) -> List[dict]:
    # working token list carrying original base index
    return [[i, w] for i, w in info["clean_items"]]


def _materialize_kisai(info: dict, sura: int, ayah: int) -> List[dict]:
    """Kisa'i deletion of the second hamza in أرأيت forms & سأل imperative forms."""
    ops = []
    for orig_idx, tok in info["clean_items"]:
        # Remove hamza in أَرَءَيْتَ etc (skeleton starts ارءي)
        sk = qd1_skeleton(tok)
        if sk.startswith("ارءي") or sk.startswith("وارءي") or sk.startswith("فارءي"):
            # remove the hamza letter (ء / ئ / أ / إ / ؤ / ٔ) that represents the second hamza
            chars = list(tok)
            # find hamza letter after ر
            out = []
            removed = False
            r_seen = False
            i = 0
            while i < len(chars):
                ch = chars[i]
                if ch == "ر":
                    r_seen = True
                    out.append(ch)
                    i += 1
                    # copy following marks
                    while i < len(chars) and chars[i] not in CANONICAL_LETTERS:
                        out.append(chars[i])
                        i += 1
                    continue
                if r_seen and not removed and ch in ("ء", "ئ", "أ", "إ", "ؤ", "ٔ"):
                    # drop the hamza letter and its marks
                    i += 1
                    while i < len(chars) and chars[i] not in CANONICAL_LETTERS:
                        i += 1
                    removed = True
                    continue
                out.append(ch)
                i += 1
            if removed:
                new_tok = "".join(out)
                if new_tok != tok:
                    ops.append({
                        "sura": sura, "ayah": ayah, "start_token": orig_idx,
                        "old_tokens": [tok], "new_tokens": [new_tok],
                        "rule": "farsh_arayta", "source": "curated/materializer Kisa'i أرأيت deletion",
                        "confidence": "high", "origin": "materializer",
                    })
                    continue
        # سأل imperative: replace سْ + ٔ + vowel with سَ
        if "سْٔ" in tok or "سْـٔ" in tok:
            chars = list(tok)
            # helper: replace sequence س + sukun + ٔ + vowel? by س + fatha
            new_chars = []
            i = 0
            changed = False
            while i < len(chars):
                if chars[i] == "س" and i + 2 < len(chars) and chars[i + 1] == "ْ" and chars[i + 2] in ("ٔ", "ئ", "ء"):
                    j = i + 3
                    # skip hamza vowel mark if present
                    while j < len(chars) and chars[j] in "\u064e\u0650\u064f":
                        j += 1
                    new_chars.extend(["س", "\u064e"])
                    changed = True
                    i = j
                    continue
                new_chars.append(chars[i])
                i += 1
            if changed:
                new_tok = "".join(new_chars)
                if new_tok != tok:
                    ops.append({
                        "sura": sura, "ayah": ayah, "start_token": orig_idx,
                        "old_tokens": [tok], "new_tokens": [new_tok],
                        "rule": "farsh_sala_imperative", "source": "curated/materializer Kisa'i سأل imperative",
                        "confidence": "medium", "origin": "materializer",
                    })
    return ops


_AJ_EXCEPTION_KEYS = {"انبيهم", "نبيهم", "نبينا", "ونبيهم", "أنبئهم"}


def _word_key_hamza(tok: str) -> str:
    letters = []
    marks = set("ًٌٍََُِّْٓ۠۟")
    for ch in tok:
        if ch in marks or ch in PAUSE_CHARS:
            continue
        if ch in ("أ", "إ", "ٱ", "ا"):
            letters.append("ا")
        elif ch in ("ى", "ي", "ۦ", "ئ"):
            letters.append("ي")
        elif ch == "ؤ":
            letters.append("و")
        elif ch in ("ء", "ٔ"):
            continue
        elif ch == "ة":
            letters.append("ه")
        else:
            letters.append(ch)
    return "".join(letters)


def _split_parts(tok: str) -> List[Tuple[str, str]]:
    """Return list of (letter, marks_string) for canonical tokens."""
    marks = set("ًٌٍََُِّْٓ۠۟")
    parts: List[Tuple[str, str]] = []
    for ch in tok:
        if ch in marks:
            if parts:
                l, m = parts[-1]
                parts[-1] = (l, m + ch)
        elif ch in CANONICAL_LETTERS:
            parts.append((ch, ""))
        else:
            # ignore pause/other
            continue
    return parts


def _materialize_abujafar(info: dict, sura: int, ayah: int) -> Tuple[List[dict], List[dict]]:
    """Abu Ja'far materializer: sākin-hamza ibdal + selected moving words."""
    word_ops: List[dict] = []
    rule_ops: List[dict] = []
    vowel_to_letter = {"َ": "ا", "ُ": "و", "ِ": "ي"}
    for orig_idx, tok in info["clean_items"]:
        key = _word_key_hamza(tok)
        if key in _AJ_EXCEPTION_KEYS or any(key.endswith(k) for k in ("انبيهم", "نبيهم", "نبينا")):
            continue
        # special moving word: مُسْتَهْزِءُونَ -> مُسْتَهْزُونَ
        if "هْزِءُ" in tok or "هْزِئُ" in tok:
            new_tok = tok.replace("ءُ", "").replace("ئُ", "")
            # also turn preceding kasra on ز into damma
            new_tok = new_tok.replace("زِ", "زُ")
            if new_tok != tok:
                word_ops.append({
                    "sura": sura, "ayah": ayah, "start_token": orig_idx,
                    "old_tokens": [tok], "new_tokens": [new_tok],
                    "rule": "hamza_ibdal_moving", "source": "Q2 2:14; Abu Ja'far materializer",
                    "confidence": "medium", "origin": "materializer",
                })
            continue
        parts = _split_parts(tok)
        changed = False
        new_parts = []
        flags = []  # (new_letter_idx, kind)
        for idx, (letter, marks) in enumerate(parts):
            if letter in ("ء", "أ", "إ", "ؤ", "ئ", "ٔ"):
                is_sakin = ("ْ" in marks) or ("۟" in marks) or ("۠" in marks) or (
                    marks == "" or all(m in "ْ۟۠" for m in marks)
                )
                if is_sakin and idx > 0:
                    prev_letter, prev_marks = new_parts[-1]
                    v = next((m for m in prev_marks if m in vowel_to_letter), None)
                    if v:
                        repl = vowel_to_letter[v]
                        # drop hamza and its sukun; replace with madd letter no marks
                        new_parts.append((repl, ""))
                        flags.append((len(new_parts) - 1, "sakin"))
                        changed = True
                        continue
            new_parts.append((letter, marks))
        if changed:
            new_tok = "".join(l + m for l, m in new_parts)
            word_ops.append({
                "sura": sura, "ayah": ayah, "start_token": orig_idx,
                "old_tokens": [tok], "new_tokens": [new_tok],
                "rule": "hamza_ibdal_sakin", "source": "Abu Ja'far materializer (usul ibdal)",
                "confidence": "high", "origin": "materializer",
            })
            for li, kind in flags:
                rule_ops.append({
                    "sura": sura, "ayah": ayah, "word_index": orig_idx,
                    "word": new_tok, "letter": li, "rule": "hamza_ibdal", "mode": "set",
                    "haraka": "madd", "metadata": {"ibdal_kind": kind},
                    "source": "Abu Ja'far materializer (usul ibdal)", "confidence": "high",
                    "origin": "materializer",
                })
    return word_ops, rule_ops


def _apply_ops_to_tokens(base_tokens: List[str], ops: List[dict]) -> List[str]:
    ops_sorted = sorted(ops, key=lambda o: int(o["start_token"]))
    out: List[str] = []
    pos = 0
    for op in ops_sorted:
        start = int(op["start_token"])
        old = list(op["old_tokens"])
        new = list(op["new_tokens"])
        while pos < start:
            out.append(base_tokens[pos])
            pos += 1
        if base_tokens[pos : pos + len(old)] != old:
            raise ValueError(f"old_tokens mismatch at {start}: {old!r} != {base_tokens[pos:pos+len(old)]!r}")
        out.extend(new)
        pos += len(old)
    while pos < len(base_tokens):
        out.append(base_tokens[pos])
        pos += 1
    return out


def _spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    a0, al = a
    b0, bl = b
    return a0 < b0 + bl and b0 < a0 + al


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qd1-dir", default="/tmp/tj_qiraatds")
    parser.add_argument("--out-dir", default=str(RIWAYAT_DIR))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write-fixtures", action="store_true")
    args = parser.parse_args()
    qd1_dir = Path(args.qd1_dir)
    out_dir = Path(args.out_dir)
    sources = json.loads((out_dir / "sources.json").read_text(encoding="utf-8"))
    profiles_doc = json.loads((out_dir / "profiles.json").read_text(encoding="utf-8"))
    profiles = profiles_doc["profiles"]
    curated = json.loads((out_dir / "curated_ops.json").read_text(encoding="utf-8"))
    hafs_quran = _load_hafs_quran()
    qd1 = _verify_qd1(qd1_dir, sources)
    diffs = qd1["farsh_diffs"]

    # Base indexing cache for all ayahs referenced
    info_cache: Dict[Tuple[int, int], dict] = {}

    def get_info(su: int, ay: int) -> dict:
        key = (su, ay)
        if key not in info_cache:
            info_cache[key] = _base_ayah_info(hafs_quran, su, ay)
        return info_cache[key]

    # ------------------------------------------------------------------
    # Align all QD1 diffs once; build per-overlay candidates
    # ------------------------------------------------------------------
    coverage_global = {
        "qd1_farsh_positions": len(diffs),
        "matched_base_positions": 0,
        "unmapped_or_placeholder_positions": 0,
        "skipped_pause_span_positions": 0,
    }
    diff_alignments: Dict[str, dict] = {}
    qd1_optional_faces: Dict[str, List[dict]] = defaultdict(list)
    candidates_auto: Dict[str, List[dict]] = defaultdict(list)
    khulf_counts: Counter = Counter()
    auto_letter: Counter = Counter()
    auto_diacritic: Counter = Counter()
    seen_spans: Dict[Tuple[int, int], list] = defaultdict(list)

    for diff in diffs:
        did = diff["id"]
        su = int(diff["surah"])
        ay = int(diff["ayah_kufi"])
        info = get_info(su, ay)
        align, status = _align_diff_to_base(info, diff["hafs_text"], diff.get("word_index"))
        if status == "matched":
            coverage_global["matched_base_positions"] += 1
            diff_alignments[did] = {"start": align[0], "len": align[1], "sura": su, "ayah": ay}
        elif status == "pause_span":
            coverage_global["matched_base_positions"] += 1
            coverage_global["skipped_pause_span_positions"] += 1
            diff_alignments[did] = {"status": "pause_span"}
            continue
        else:
            coverage_global["unmapped_or_placeholder_positions"] += 1
            diff_alignments[did] = {"status": status}
            continue
        start, span_len = align
        old_tokens = [info["clean_items"][info["orig_to_clean_pos"][start + k]][1] for k in range(span_len)]
        base_span_text = " ".join(old_tokens)
        base_span_skel = qd1_skeleton(base_span_text)
        # find QD1 hafs reading canonical text for base policy
        hafs_reading_texts = []
        for r in diff["readings"]:
            if "hafs" in r.get("riwayat", []):
                if not has_qd1_placeholder(r["text_ar"]):
                    try:
                        hafs_reading_texts.append(normalize_qd1_text(r["text_ar"], su, ay))
                    except ValueError:
                        pass
        for rid in OVERLAYS:
            key = QD1_KEY.get(rid, rid)
            primary = [r for r in diff["readings"] if key in r.get("riwayat", [])]
            khulf = [r for r in diff["readings"] if key in r.get("khulf_riwayat", [])]
            if primary:
                # First primary reading; record conflict if multiple distinct
                chosen = primary[0]
                if has_qd1_placeholder(chosen["text_ar"]):
                    continue
                try:
                    new_canon = normalize_qd1_text(chosen["text_ar"], su, ay)
                except ValueError:
                    continue
                if len(primary) > 1:
                    texts = set()
                    for r in primary:
                        if not has_qd1_placeholder(r["text_ar"]):
                            try:
                                texts.add(normalize_qd1_text(r["text_ar"], su, ay))
                            except ValueError:
                                pass
                    if len(texts) > 1:
                        qd1_optional_faces[rid].append({
                            "sura": su, "ayah": ay, "word_index": start, "letter": 0,
                            "rule": "khulf",
                            "faces": [{"name": f"face_{i+1}", "text": t, "flags": {}} for i, t in enumerate(sorted(texts))],
                            "default_face": "face_1", "confidence": "medium",
                            "source": f"QD1:{did} (multiple primary readings)",
                        })
                if new_canon == base_span_text:
                    continue
                new_tokens = new_canon.split()
                is_letter = qd1_skeleton(new_canon) != base_span_skel
                (auto_letter if is_letter else auto_diacritic)[rid] += 1
                candidates_auto[rid].append({
                    "sura": su, "ayah": ay, "start_token": start,
                    "old_tokens": old_tokens, "new_tokens": new_tokens,
                    "rule": f"farsh_{su}_{ay}_{did.split('_')[-1]}",
                    "source": f"QD1:{did}", "nashr_ref": diff.get("nashr_ref", ""),
                    "source_tier": diff.get("source_tier", ""),
                    "origin": "tier_b", "confidence": "medium",
                    "qd1_id": did, "letter_op": is_letter,
                })
            elif khulf:
                khulf_counts[rid] += 1
                faces = []
                canon_faces = []
                for j, r in enumerate(khulf):
                    if has_qd1_placeholder(r["text_ar"]):
                        continue
                    try:
                        c = normalize_qd1_text(r["text_ar"], su, ay)
                    except ValueError:
                        continue
                    canon_faces.append(c)
                    faces.append({"name": f"face_{len(faces)+1}", "text": c, "flags": {}})
                if not faces:
                    continue
                # base face policy
                base_idx = None
                for i, c in enumerate(canon_faces):
                    if c == base_span_text:
                        base_idx = i
                        break
                if base_idx is None:
                    for i, c in enumerate(canon_faces):
                        if c in hafs_reading_texts:
                            base_idx = i
                            break
                if base_idx is None:
                    base_idx = 0
                default_name = faces[base_idx]["name"]
                qd1_optional_faces[rid].append({
                    "sura": su, "ayah": ay, "word_index": start, "letter": 0,
                    "rule": "khulf", "faces": faces, "default_face": default_name,
                    "confidence": "medium", "source": f"QD1:{did}",
                })
                base_canon = canon_faces[base_idx]
                if base_canon != base_span_text:
                    new_tokens = base_canon.split()
                    is_letter = qd1_skeleton(base_canon) != base_span_skel
                    (auto_letter if is_letter else auto_diacritic)[rid] += 1
                    candidates_auto[rid].append({
                        "sura": su, "ayah": ay, "start_token": start,
                        "old_tokens": old_tokens, "new_tokens": new_tokens,
                        "rule": f"farsh_{su}_{ay}_{did.split('_')[-1]}",
                        "source": f"QD1:{did} (khulf base face)", "nashr_ref": diff.get("nashr_ref", ""),
                        "source_tier": diff.get("source_tier", ""),
                        "origin": "tier_b", "confidence": "medium",
                        "qd1_id": did, "letter_op": is_letter,
                    })

    # ------------------------------------------------------------------
    # Build each overlay
    # ------------------------------------------------------------------
    overlay_docs: Dict[str, dict] = {}
    overlay_stats: Dict[str, dict] = {}
    for rid in OVERLAYS:
        profile = profiles[rid]
        # Resolve curated ops applicable to this riwayah
        def applies(entry):
            who = entry.get("applies_to", [])
            if who == "all" or who == ["all"]:
                return True
            return rid in who

        curated_words = [dict(e) for e in curated.get("word_ops", []) if applies(e)]
        curated_rules = [dict(e) for e in curated.get("rule_ops", []) if applies(e)]
        curated_faces = [dict(e) for e in curated.get("optional_faces", []) if applies(e)]
        # materializers
        mat_words: List[dict] = []
        mat_rules: List[dict] = []
        if rid in ("abu_al_harith", "duri_kisai"):
            for su in range(1, 115):
                for ay in hafs_quran[str(su)]:
                    if rid == "abu_al_harith" and int(ay) == 13 and su == 2:
                        pass
                    info = get_info(su, int(ay))
                    mat_words.extend(_materialize_kisai(info, su, int(ay)))
        if rid in ("ibn_wardan", "ibn_jammaz"):
            for su in range(1, 115):
                for ay in hafs_quran[str(su)]:
                    info = get_info(su, int(ay))
                    w, r = _materialize_abujafar(info, su, int(ay))
                    mat_words.extend(w)
                    mat_rules.extend(r)

        auto_words = [dict(e) for e in candidates_auto.get(rid, [])]

        # Priority: curated(3) > materializer(2) > auto(1)
        all_ops = []
        for e in curated_words:
            e["priority"] = 3
            all_ops.append(e)
        for e in mat_words:
            e["priority"] = 2
            all_ops.append(e)
        for e in auto_words:
            e["priority"] = 1
            all_ops.append(e)
        # Validate each op old_tokens against base effective tokens at start_token
        validated = []
        for op in all_ops:
            su, ay, start = int(op["sura"]), int(op["ayah"]), int(op["start_token"])
            info = get_info(su, ay)
            if start not in info["orig_to_clean_pos"]:
                raise ValueError(f"{rid}: op start_token {start} not a clean base token at {su}:{ay}")
            k = info["orig_to_clean_pos"][start]
            span = info["clean_items"][k : k + len(op["old_tokens"])]
            actual = [w for _, w in span]
            if actual != list(op["old_tokens"]):
                raise ValueError(
                    f"{rid}: curated/materializer old_tokens mismatch at {su}:{ay} start {start}: "
                    f"{op['old_tokens']!r} != {actual!r}"
                )
            if [i for i, _ in span] != list(range(start, start + len(op["old_tokens"]))):
                raise ValueError(f"{rid}: op span crosses pause token at {su}:{ay} start {start}")
            validated.append(op)
        # Resolve overlaps by priority
        kept: List[dict] = []
        conflicts = []
        for op in sorted(validated, key=lambda o: (-o["priority"], int(o["sura"]), int(o["ayah"]), int(o["start_token"]))):
            span = (int(op["sura"]), int(op["ayah"]), int(op["start_token"]), len(op["old_tokens"]))
            overlap = None
            for k in kept:
                if int(k["sura"]) != span[0] or int(k["ayah"]) != span[1]:
                    continue
                if _spans_overlap((int(k["start_token"]), len(k["old_tokens"])), (span[2], span[3])):
                    overlap = k
                    break
            if overlap is not None:
                if overlap["priority"] == op["priority"] and int(overlap["start_token"]) == span[2] and overlap["old_tokens"] == op["old_tokens"] and overlap["new_tokens"] == op["new_tokens"]:
                    continue
                if op["priority"] >= 2 or overlap["priority"] >= 2:
                    conflicts.append({
                        "sura": span[0], "ayah": span[1], "start_token": span[2],
                        "kept_rule": overlap.get("rule"), "dropped_rule": op.get("rule"),
                        "reason": "overlapping overlay op; higher-priority op kept",
                    })
                continue
            kept.append(op)
        # Remove priority bookkeeping and auto flags
        final_word_ops = []
        for op in sorted(kept, key=lambda o: (int(o["sura"]), int(o["ayah"]), int(o["start_token"]))):
            e = {k: v for k, v in op.items() if k not in ("priority", "letter_op")}
            final_word_ops.append(e)
        placed_ops = defaultdict(list)
        for op in final_word_ops:
            placed_ops[(int(op["sura"]), int(op["ayah"]))].append(op)

        # Build effective text per ayah (all 6236) and canonical audit
        effective = {}
        for su in range(1, 115):
            effective[str(su)] = {}
            for ay_k, raw_text in hafs_quran[str(su)].items():
                ay = int(ay_k)
                info = get_info(su, ay)
                base_tokens = [w for _, w in info["clean_items"]]
                ops = placed_ops.get((su, ay), [])
                if ops:
                    ops_clean = []
                    for op in ops:
                        k = info["orig_to_clean_pos"][int(op["start_token"])]
                        ops_clean.append(dict(op, start_token=k))
                    eff_tokens = _apply_ops_to_tokens(base_tokens, ops_clean)
                else:
                    eff_tokens = base_tokens
                text = " ".join(eff_tokens)
                for ch in text:
                    if ch in PAUSE_CHARS:
                        raise ValueError(f"{rid} effective text retains pause {su}:{ay}")
                    if ch not in CANONICAL_LETTERS and ch not in "ًٌٍََُِّْٰٓ۠۟ٔ ":
                        raise ValueError(f"{rid} effective bad char U+{ord(ch):04X} at {su}:{ay}")
                effective[str(su)][ay_k] = text

        # base-token -> effective-token mapping helper for rule_ops/validation
        def eff_tokens_for(su: int, ay: int) -> List[str]:
            return effective[str(su)][str(ay)].split()

        def base_to_eff_index(su: int, ay: int, base_idx: int) -> Optional[int]:
            info = get_info(su, ay)
            ops = placed_ops.get((su, ay), [])
            # map original base token index -> effective token index
            if base_idx not in info["orig_to_clean_pos"]:
                return None
            k = info["orig_to_clean_pos"][base_idx]
            # map clean index -> effective token index (handles ops after k)
            token_map: Dict[int, Optional[int]] = {}
            out_pos = 0
            cur = 0
            for op in sorted(ops, key=lambda o: int(o["start_token"])):
                op_k = info["orig_to_clean_pos"].get(int(op["start_token"]))
                if op_k is None:
                    continue
                while cur < op_k:
                    token_map[cur] = out_pos
                    out_pos += 1
                    cur += 1
                old_len = len(op["old_tokens"])
                new_len = len(op["new_tokens"])
                for off in range(old_len):
                    token_map[op_k + off] = None if new_len == 0 else out_pos + min(off, new_len - 1)
                out_pos += new_len
                cur = op_k + old_len
            while cur < len(info["clean_items"]):
                token_map[cur] = out_pos
                out_pos += 1
                cur += 1
            return token_map.get(k)

        # Resolve rule_ops: curated + materializer
        all_rule_candidates = []
        for e in curated_rules:
            all_rule_candidates.append(dict(e, _priority=3))
        for e in mat_rules:
            all_rule_candidates.append(dict(e, _priority=2))
        final_rule_ops = []
        # dedupe by (sura,ayah,word_index,letter,rule)
        seen_rules = set()
        for op in sorted(all_rule_candidates, key=lambda o: (-o["_priority"], int(o["sura"]), int(o["ayah"]), int(o.get("word_index", -1)))):
            su, ay = int(op["sura"]), int(op["ayah"])
            wi = op.get("word_index")
            if wi is None:
                # locate base index by word match
                info = get_info(su, ay)
                found = [i for i, w in info["clean_items"] if w == op.get("word")]
                if not found:
                    # effective text may differ (curated word op)
                    eff_toks = eff_tokens_for(su, ay)
                    raise ValueError(f"{rid}: rule_op word {op.get('word')!r} not found at {su}:{ay}")
                wi = found[0]
            wi = int(wi)
            eff_i = base_to_eff_index(su, ay, wi)
            if eff_i is None:
                raise ValueError(f"{rid}: rule_op base token {wi} maps to no effective token at {su}:{ay}")
            eff_toks = eff_tokens_for(su, ay)
            if eff_i >= len(eff_toks):
                raise ValueError(f"{rid}: rule_op effective index out of range at {su}:{ay}")
            word_actual = eff_toks[eff_i]
            if op.get("word") and word_actual != op["word"]:
                raise ValueError(f"{rid}: rule_op word mismatch {op['word']!r} != {word_actual!r} at {su}:{ay}")
            letter = int(op.get("letter", 0))
            nletters = len([c for c in word_actual if c not in "ًٌٍََُِّْٓ۠۟ "])
            if not (0 <= letter < nletters):
                raise ValueError(f"{rid}: rule_op letter {letter} out of range in {word_actual!r} at {su}:{ay}")
            key = (su, ay, wi, letter, op["rule"])
            if key in seen_rules:
                continue
            seen_rules.add(key)
            clean_op = {k: v for k, v in op.items() if k != "_priority"}
            clean_op["word_index"] = wi
            clean_op["word"] = word_actual
            final_rule_ops.append(clean_op)
        final_rule_ops.sort(key=lambda o: (int(o["sura"]), int(o["ayah"]), int(o["word_index"]), int(o["letter"])))

        # delete_tokens: record Hafs sakt removals (already removed by cleanup)
        delete_tokens = []
        for su, ay in [(18, 1), (36, 52), (75, 27), (83, 14)]:
            raw_toks = hafs_quran[str(su)][str(ay)].split()
            occ = 0
            for tok in raw_toks:
                if "\u06dc" in tok:
                    occ += 1
            if occ == 0:
                occ = 1
            for k in range(1, occ + 1):
                delete_tokens.append({
                    "sura": su, "ayah": ay, "token": "ۜ", "occurrence": k,
                    "reason": "remove Hafs sakt marker; non-Hafs idgham/ikhfa",
                    "source": "curated", "confidence": "high", "already_removed": True,
                })

        # optional faces: QD1 khulf + profile catalog + curated
        # Reconcile QD1 khulf default faces with the final effective base
        # (curated/materializer ops may have replaced the span).
        for e in qd1_optional_faces.get(rid, []):
            su, ay = int(e["sura"]), int(e["ayah"])
            ew = base_to_eff_index(su, ay, int(e["word_index"]))
            if ew is None:
                continue
            effw = eff_tokens_for(su, ay)
            faces = e.get("faces") or []
            if not faces:
                continue
            dn = e.get("default_face")
            dflt = next((f for f in faces if f.get("name") == dn), faces[0])
            nspan = len((dflt.get("text") or "").split())
            actual = " ".join(effw[ew : ew + max(1, nspan)])
            if dflt.get("text") == actual or qd1_skeleton(dflt.get("text") or "") == qd1_skeleton(actual):
                continue
            matched = next(
                (f for f in faces if f.get("text") == actual or qd1_skeleton(f.get("text") or "") == qd1_skeleton(actual)),
                None,
            )
            if matched is not None:
                e["default_face"] = matched["name"]
            else:
                faces.append({
                    "name": "base_effective",
                    "text": actual,
                    "flags": {},
                })
                e["default_face"] = "base_effective"
                e["faces"] = faces
        optional_faces = []
        for e in qd1_optional_faces.get(rid, []):
            optional_faces.append({
                "sura": int(e["sura"]), "ayah": int(e["ayah"]),
                "word_index": int(e["word_index"]), "letter": int(e["letter"]),
                "rule": e["rule"], "faces": e["faces"], "default_face": e["default_face"],
                "confidence": e["confidence"], "source": e["source"],
            })
        for e in profile.get("optional_faces", []):
            optional_faces.append({
                "sura": int(e["sura"]), "ayah": int(e["ayah"]),
                "word_index": 0, "letter": int(e.get("letter", 0)),
                "word": e.get("word", ""), "rule": e["rule"], "faces": e["faces"],
                "default_face": e["default_face"], "confidence": e["confidence"],
                "source": e["source"], "origin": "profile_catalog",
            })
        for e in curated_faces:
            optional_faces.append({
                "sura": int(e["sura"]), "ayah": int(e["ayah"]),
                "word_index": 0, "letter": int(e.get("letter", 0)),
                "word": e.get("word", ""), "rule": e["rule"], "faces": e["faces"],
                "default_face": e["default_face"], "confidence": e["confidence"],
                "source": e["source"], "origin": "curated",
            })
        # Align flagged DQ1/profile face texts to the effective target word
        # (multi-word phrases trimmed; hamza-seat spelling aligned to ibdāl).
        for e in optional_faces:
            align = FACE_TEXT_ALIGN.get(e.get("source"))
            if not align:
                continue
            for face in e.get("faces", []) or []:
                if face.get("name") in align and "text" in face:
                    face["text"] = align[face["name"]]
        # stable sort/dedupe
        dedup_faces = []
        seen_f = set()
        for e in optional_faces:
            k = json.dumps({k: v for k, v in e.items() if k != "word_index"}, ensure_ascii=False, sort_keys=True)
            if k in seen_f:
                continue
            seen_f.add(k)
            dedup_faces.append(e)
        optional_faces = dedup_faces

        curated_word_count = len([o for o in final_word_ops if o.get("origin") == "curated"])
        materialized_word_count = len([o for o in final_word_ops if o.get("origin") == "materializer"])
        auto_final = [o for o in final_word_ops if o.get("origin") == "tier_b"]
        auto_letter_final = len([o for o in auto_final if o.get("letter_op")])
        # classify by skeleton since we stripped flag from final ops
        auto_letter_final = 0
        auto_diacritic_final = 0
        for o in auto_final:
            old_sk = qd1_skeleton(" ".join(o["old_tokens"]))
            new_sk = qd1_skeleton(" ".join(o["new_tokens"]))
            if old_sk != new_sk:
                auto_letter_final += 1
            else:
                auto_diacritic_final += 1
        curated_rule_count = len([o for o in final_rule_ops if o.get("origin") != "materializer"])
        materialized_rule_count = len([o for o in final_rule_ops if o.get("origin") == "materializer"])

        coverage = {
            "format": "tajweed-farsh-coverage-1",
            "qd1_farsh_positions": coverage_global["qd1_farsh_positions"],
            "matched_base_positions": coverage_global["matched_base_positions"],
            "auto_word_ops": len(auto_final),
            "auto_letter_ops": auto_letter_final,
            "auto_diacritic_ops": auto_diacritic_final,
            "curated_word_ops": curated_word_count,
            "curated_rule_ops": curated_rule_count,
            "materialized_word_ops": materialized_word_count,
            "materialized_rule_ops": materialized_rule_count,
            "khulf_optional_positions": int(khulf_counts[rid]),
            "unmapped_or_placeholder_positions": coverage_global["unmapped_or_placeholder_positions"],
            "skipped_pause_span_positions": coverage_global["skipped_pause_span_positions"],
            "source_entries_applied": len(auto_final),
            "note": "Tier B farsh only; usul handled by profile/engine; no full farsh parity claim",
        }
        meta = profile["metadata"]
        conflicts_out = list(meta.get("conflicts", [])) + conflicts
        limitations = list(meta.get("limitations", []))
        doc = {
            "id": rid,
            "format": "tajweed-riwayat-overlay-2",
            "support_level": "overlay",
            "base": "hafs-tanzil",
            "ayah_numbering": "hafs",
            "classical_ayah_count": meta["classical_ayah_count"],
            "numbering_school": meta["numbering_school"],
            "ayah_count_conflicts": meta.get("ayah_count_conflicts", []),
            "profile_version": "riwayat-profile-1",
            "normalization_version": "riwayat-norm-2",
            "word_ops": final_word_ops,
            "delete_tokens": delete_tokens,
            "rule_ops": final_rule_ops,
            "farsh_overlay_coverage": coverage,
            "optional_faces": optional_faces,
            "supported_rules": profile["supported_rules"],
            "deferred_rules": profile["deferred_rules"],
            "limitations": limitations,
            "conflicts": conflicts_out,
            "scholarly_review": {"status": "not_reviewed", "date": "2026-12-31"},
        }
        overlay_docs[rid] = doc
        overlay_stats[rid] = {
            "overlay_sha256": _sha256(_json_bytes(doc)),
            "word_ops": len(final_word_ops),
            "rule_ops": len(final_rule_ops),
            "optional_faces": len(optional_faces),
            "coverage": coverage,
        }

    if args.check:
        with tempfile.TemporaryDirectory() as td:
            for rid, doc in overlay_docs.items():
                p = out_dir / "overlays" / f"{rid}.json"
                if not p.exists():
                    raise SystemExit(f"Missing committed overlay: {p}")
                if _sha256(p.read_bytes()) != _sha256(_json_bytes(doc)):
                    raise SystemExit(f"Overlay bytes differ on rebuild: {rid}")
        print("Riwayat overlays are up to date (deterministic rebuild matches).")
    else:
        odir = out_dir / "overlays"
        odir.mkdir(parents=True, exist_ok=True)
        for rid, doc in overlay_docs.items():
            (odir / f"{rid}.json").write_bytes(_json_bytes(doc))
        # update manifest
        mpath = out_dir / "MANIFEST.json"
        man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        entries = man.setdefault("entries", {})
        for rid in OVERLAYS:
            meta = RIWAYAT_REGISTRY[rid]
            cov = overlay_docs[rid]["farsh_overlay_coverage"]
            entries[rid] = {
                "id": rid,
                "support_level": "overlay",
                "layout_version": "riwayat-extended-20",
                "ayah_count": meta["ayah_count"],
                "classical_ayah_count": meta["classical_ayah_count"],
                "numbering_school": meta["numbering_school"],
                "sura_count": 114,
                "ayah_numbering": "hafs",
                "source_url": "https://github.com/mohcineelharras/qiraat-dataset",
                "source_version": "overlay-2",
                "license": "see data/riwayat/NOTICE.md",
                "overlay_source": "qiraat-dataset Tier B farsh + curated ops + profile/engine usul (modified representation)",
                "overlay_sha256": overlay_stats[rid]["overlay_sha256"],
                "normalization_version": "riwayat-norm-2",
                "rule_profile_version": "riwayat-profile-1",
                "farsh_overlay_coverage": cov,
                "conflicts_count": len(overlay_docs[rid]["conflicts"]),
            }
        for rid in OVERLAYS:
            profiles[rid]["farsh_overlay_coverage"] = overlay_docs[rid]["farsh_overlay_coverage"]
        profiles_doc["profiles"] = profiles
        (out_dir / "profiles.json").write_text(
            json.dumps(profiles_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        man["conflicts"] = overlay_docs["hisham"]["conflicts"]
        man.setdefault("audit", {})["overlay_audit"] = {
            rid: {
                "word_ops": overlay_stats[rid]["word_ops"],
                "rule_ops": overlay_stats[rid]["rule_ops"],
                "optional_faces": overlay_stats[rid]["optional_faces"],
                "coverage": overlay_stats[rid]["coverage"],
            }
            for rid in OVERLAYS
        }
        man["audit"]["coverage_global"] = coverage_global
        man.setdefault("audit", {})["overlay_audit"] = {
            rid: {
                "word_ops": overlay_stats[rid]["word_ops"],
                "rule_ops": overlay_stats[rid]["rule_ops"],
                "optional_faces": overlay_stats[rid]["optional_faces"],
                "coverage": overlay_stats[rid]["coverage"],
            }
            for rid in OVERLAYS
        }
        mpath.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Wrote overlays: " + ", ".join(
            f"{r}(w={overlay_stats[r]['word_ops']},r={overlay_stats[r]['rule_ops']},f={overlay_stats[r]['optional_faces']})"
            for r in OVERLAYS
        ))
        print("Coverage global:", coverage_global)

    if args.write_fixtures:
        # small deterministic QD1 sample fixture for offline normalizer/overlay tests
        sample_ids = [
            "s001_a004_farsh_001", "s002_a006_farsh_001", "s003_a081_farsh_001",
            "s007_a044_farsh_014", "s007_a044_farsh_015", "s033_a053_farsh_001",
            "s041_a044_farsh_001", "s043_a068_farsh_001",
        ]
        by_id = {d["id"]: d for d in diffs}
        chosen = []
        for sid in sample_ids:
            if sid in by_id:
                chosen.append(by_id[sid])
            else:
                # pick first available matching surah/ayah prefix
                prefix = sid.rsplit("_", 1)[0]
                for d in diffs:
                    if d["id"].startswith(prefix) and d not in chosen:
                        chosen.append(d)
                        break
        # ensure at least 10 diffs across surahs
        for d in diffs:
            if len(chosen) >= 12:
                break
            if d not in chosen:
                chosen.append(d)
        fixture = {
            "description": "Small QD1 farsh diff sample with provenance for offline tests",
            "not_full_snapshot": True,
            "provenance": {
                "repo": sources["qiraat_dataset"]["repo"],
                "license": sources["qiraat_dataset"]["license"],
                "modification_statement": sources["qiraat_dataset"]["modification_statement"],
                "snapshot_sha256": sources["qiraat_dataset"]["snapshot_sha256"],
                "source_file": "surahs/001..114.json (differences[type=farsh])",
            },
            "samples": chosen,
        }
        fix = ROOT / "test" / "fixtures" / "qd1_samples.json"
        fix.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote QD1 sample fixture: {fix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
