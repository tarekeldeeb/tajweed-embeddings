"""Fixture runner: executes rule fixtures through the full embedder path."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..kernel.hints import HintsDoc
from ..kernel.keys import lex_key, loose_key
from ..kernel.layout import LAYOUT_V3, LayoutSpec
from .loader import (
    fixtures_from_rule_docs,
    load_compiled_rulepack,
    load_fixture_docs_safe,
    load_profile_docs_safe,
    load_rule_docs_safe,
    load_table_docs_safe,
)
from .models import CompiledProfile, CompiledRulePack, FixtureDoc, RuleDoc, TableDoc
from .predicates import HARAKA_STATES

HARAKA_DECODE_ORDER = list(HARAKA_STATES)


@dataclass
class FixtureCheck:
    id: str
    rule_id: str
    riwayat: str
    status: str  # passed | failed | skipped
    message: str = ""
    checks: List[Dict[str, Any]] = field(default_factory=list)
    expected: Dict[str, Any] = field(default_factory=dict)
    actual: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "rule_id": self.rule_id,
            "riwayat": self.riwayat,
            "status": self.status,
            "message": self.message,
            "checks": self.checks,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass
class FixtureReport:
    results: List[FixtureCheck] = field(default_factory=list)

    @property
    def passed(self) -> List[FixtureCheck]:
        return [r for r in self.results if r.status == "passed"]

    @property
    def failed(self) -> List[FixtureCheck]:
        return [r for r in self.results if r.status == "failed"]

    @property
    def skipped(self) -> List[FixtureCheck]:
        return [r for r in self.results if r.status == "skipped"]

    @property
    def failures(self) -> List[FixtureCheck]:
        return self.failed

    @property
    def ok(self) -> bool:
        return not self.failed

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def counts(self) -> Dict[str, int]:
        return {
            "total": len(self.results),
            "passed": len(self.passed),
            "failed": len(self.failed),
            "skipped": len(self.skipped),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "counts": self.counts,
            "results": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# Vector decoding helpers (full encoder output)
# ---------------------------------------------------------------------------
def _decode_flags(vec: np.ndarray, layout: LayoutSpec) -> List[str]:
    out: List[str] = []
    base = layout.idx_rule_start
    for j, name in enumerate(layout.rule_names):
        idx = base + j
        if idx < len(vec) and float(vec[idx]) > 0.5:
            out.append(name)
    return out


def _decode_haraka(vec: np.ndarray, layout: LayoutSpec) -> Optional[str]:
    sl = vec[layout.idx_haraka_start : layout.idx_haraka_end]
    if sl.size == 0 or float(np.max(sl)) <= 0.0:
        return None
    return HARAKA_DECODE_ORDER[int(np.argmax(sl))]


def _decode_letter(vec: np.ndarray, layout: LayoutSpec, letters: Sequence[str]) -> str:
    sl = vec[: layout.n_letters]
    if sl.size == 0 or float(np.max(sl)) <= 0.0:
        return ""
    i = int(np.argmax(sl))
    return letters[i] if i < len(letters) else ""


# ---------------------------------------------------------------------------
# Locator resolution
# ---------------------------------------------------------------------------
def resolve_fixture_token(ayah, locator: Mapping[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """Resolve a fixture locator to a token index in an EffectiveAyah."""
    loc = dict(locator or {})
    tokens = ayah.tokens
    words = ayah.words
    if not tokens:
        return None, "empty ayah"
    if "letter_index" in loc and loc["letter_index"] is not None:
        try:
            idx = int(loc["letter_index"])
        except (TypeError, ValueError):
            return None, "invalid letter_index"
        if not (0 <= idx < len(tokens)):
            return None, f"letter_index {idx} out of range (n={len(tokens)})"
        if loc.get("letter") and tokens[idx].letter != str(loc["letter"]):
            return None, f"letter mismatch at letter_index {idx}: {tokens[idx].letter!r} != {loc['letter']!r}"
        return idx, None
    # Select word
    word = None
    if loc.get("last_word"):
        word = words[-1] if words else None
    elif loc.get("word_index") is not None:
        try:
            wi = int(loc["word_index"])
        except (TypeError, ValueError):
            return None, "invalid word_index"
        if not (0 <= wi < len(words)):
            return None, f"word_index {wi} out of range (n={len(words)})"
        word = words[wi]
    elif loc.get("word_key") is not None:
        wk_lex = lex_key(str(loc["word_key"]))
        wk_loose = loose_key(str(loc["word_key"]))
        occ = int(loc.get("word_occurrence", 0) or 0)
        seen = 0
        for w in words:
            if w.lex_key == wk_lex:
                if seen == occ:
                    word = w
                    break
                seen += 1
        if word is None:
            seen = 0
            for w in words:
                if w.loose_key == wk_loose:
                    if seen == occ:
                        word = w
                        break
                    seen += 1
        if word is None:
            return None, f"word_key {loc['word_key']!r} not found (occurrence {occ})"
    else:
        return None, "locator requires word_index, word_key or last_word"
    if word is None:
        return None, "word not resolved"
    word_tokens = tokens[word.first : word.last + 1]
    if not word_tokens:
        return None, "word has no tokens"
    idx: Optional[int] = None
    if loc.get("last_letter"):
        idx = word_tokens[-1].idx
        if loc.get("letter") and word_tokens[-1].letter != str(loc["letter"]):
            return None, (
                f"last_letter glyph {word_tokens[-1].letter!r} != expected {loc['letter']!r}"
            )
        return idx, None
    if loc.get("letter_offset") is not None:
        try:
            off = int(loc["letter_offset"])
        except (TypeError, ValueError):
            return None, "invalid letter_offset"
        if not (0 <= off < len(word_tokens)):
            return None, f"letter_offset {off} out of range (word has {len(word_tokens)} letters)"
        tok = word_tokens[off]
        if loc.get("letter") and tok.letter != str(loc["letter"]):
            return None, (
                f"locator letter assertion failed: offset {off} is {tok.letter!r} != {loc['letter']!r}"
            )
        return tok.idx, None
    if loc.get("letter"):
        glyph = str(loc["letter"])
        occ = int(loc.get("letter_occurrence", 0) or 0)
        seen = 0
        for t in word_tokens:
            if t.letter == glyph:
                if seen == occ:
                    return t.idx, None
                seen += 1
        return None, f"letter {glyph!r} not found in word (occurrence {occ})"
    return None, "locator requires letter_offset, letter or last_letter"


def _fixture_profiles(fdoc: FixtureDoc, profile_ids: Sequence[str], profiles_filter, profiles: Mapping[str, Any]) -> List[str]:
    riw = fdoc.riwayat
    if riw == "all" or riw is None:
        ids = list(profile_ids)
    elif isinstance(riw, str):
        ids = [riw]
    else:
        ids = [str(x) for x in riw]
    # resolve aliases when the registry is available
    resolved_ids: List[str] = []
    for rid in ids:
        try:
            from ..riwayat.registry import resolve_riwayah

            rid = resolve_riwayah(rid)
        except Exception:
            pass
        if rid in profiles and rid not in resolved_ids:
            resolved_ids.append(rid)
    if profiles_filter is not None:
        allowed = set(profiles_filter)
        resolved_ids = [r for r in resolved_ids if r in allowed]
    return resolved_ids


def _rule_disabled(fdoc: FixtureDoc, profile: Any, rulepack: CompiledRulePack) -> bool:
    raw = profile.to_dict() if hasattr(profile, "to_dict") else dict(profile)
    if "enabled_rule_ids" not in raw:
        return False
    enabled = set(raw.get("enabled_rule_ids") or [])
    if fdoc.rule_id in rulepack.by_id:
        return fdoc.rule_id not in enabled
    # If rule id unknown, fall back to vector rule family disabled check
    return False


def _eval_profile_for_fixture(
    fdoc: FixtureDoc,
    rulepack: CompiledRulePack,
    profiles: Mapping[str, Any],
    *,
    data_dir=None,
    layout: LayoutSpec = LAYOUT_V3,
    embedder=None,
) -> Optional[FixtureCheck]:
    """Run one fixture for one profile. Returns None if profile must be skipped."""
    from ..embedder.tajweed_embedder import TajweedEmbedder

    pid = str(fdoc.riwayat)
    prof = profiles.get(pid)
    if prof is None:
        return FixtureCheck(
            id=f"{fdoc.id}@{pid}", rule_id=fdoc.rule_id, riwayat=pid,
            status="skipped", message=f"profile {pid!r} not compiled",
        )
    loc = fdoc.locator or {}
    is_custom = "text" in loc and loc.get("text") is not None
    if is_custom:
        if not (loc.get("sura") is not None and loc.get("ayah") is not None):
            # Custom text fixtures use sura/ayah 0:0 unless provided.
            pass
    elif loc.get("sura") is None or loc.get("ayah") is None:
        return FixtureCheck(
            id=f"{fdoc.id}@{pid}", rule_id=fdoc.rule_id, riwayat=pid,
            status="failed", message="fixture locator requires sura and ayah",
        )

    if embedder is None:
        embedder = TajweedEmbedder(riwayah=pid, data_dir=data_dir)
    if not getattr(embedder, "_v3_active", False):
        return FixtureCheck(
            id=f"{fdoc.id}@{pid}", rule_id=fdoc.rule_id, riwayat=pid,
            status="skipped", message="no compiled v3 profile data available",
        )

    if is_custom:
        ayah, result, embedding = embedder._v3_eval_custom(str(loc["text"]))
    else:
        sura, hafs_ayah_n = int(loc["sura"]), int(loc["ayah"])
        # Fixture locators use Hafs/Kufi ayah numbering; map to the profile's
        # local ayah numbering (identity for Hafs).
        local_candidates: List[int] = []
        try:
            mapped = embedder.riwayah_ayahs_for_hafs(sura, hafs_ayah_n)
            if mapped:
                local_candidates = [int(x) for x in mapped]
        except Exception:
            pass
        # Some authored fixtures/table locators use the profile-local ayah
        # numbering directly; try the Hafs→local mapping first, then the raw
        # ayah number as a local fallback.
        if hafs_ayah_n not in local_candidates:
            local_candidates.append(hafs_ayah_n)
        if not local_candidates:
            local_candidates = [hafs_ayah_n]
        chosen = None
        for local_n in local_candidates:
            try:
                eff_c = embedder._v3["builder"].build(sura, local_n, None)
            except Exception:
                continue
            idx_c, err_c = resolve_fixture_token(eff_c, loc)
            if err_c is None:
                chosen = local_n
                break
            if chosen is None:
                chosen = local_n
        ayah_n = chosen if chosen is not None else local_candidates[0]
        try:
            ayah, result, embedding = embedder._v3_eval_ayah(sura, ayah_n)
        except Exception as exc:
            return FixtureCheck(
                id=f"{fdoc.id}@{pid}", rule_id=fdoc.rule_id, riwayat=pid,
                status="failed", message=f"could not evaluate {sura}:{ayah_n}: {exc}",
            )
    idx, err = resolve_fixture_token(ayah, loc)
    if err is not None:
        return FixtureCheck(
            id=f"{fdoc.id}@{pid}", rule_id=fdoc.rule_id, riwayat=pid,
            status="failed", message=err,
            expected=fdoc.expect or {},
        )
    vec = embedding[idx]
    actual_flags = _decode_flags(vec, layout)
    actual_letter = _decode_letter(vec, layout, embedder.letters)
    if not actual_letter:
        actual_letter = ayah.tokens[idx].letter
    actual_haraka = _decode_haraka(vec, layout)
    actual_meta = dict(embedding.rule_metadata.get(idx, {}))
    actual_faces: List[dict] = list(embedding.optional_faces.get(idx, []))
    face_names: List[str] = []
    for entry in actual_faces:
        for face in entry.get("faces", []) or []:
            if isinstance(face, dict) and face.get("name"):
                face_names.append(str(face["name"]))
    actual = {
        "flags": sorted(actual_flags),
        "haraka": actual_haraka,
        "metadata": actual_meta,
        "letter": actual_letter,
        "cross_stop": sorted(result.cross_stop.get(idx, frozenset())) if result is not None else [],
        "cross_start": sorted(result.cross_start.get(idx, frozenset())) if result is not None else [],
        "stop_restore_haraka": result.stop_restore_haraka.get(idx) if result is not None else None,
        "start_restore_haraka": result.start_restore_haraka.get(idx) if result is not None else None,
        "faces": sorted(face_names),
    }
    exp = dict(fdoc.expect or {})
    checks: List[Dict[str, Any]] = []
    failures: List[str] = []

    def _check(name: str, ok: bool, expected_v: Any, actual_v: Any) -> None:
        checks.append({"check": name, "ok": bool(ok), "expected": expected_v, "actual": actual_v})
        if not ok:
            failures.append(f"{name}: expected {expected_v!r}, got {actual_v!r}")

    if fdoc.expect_disabled or exp.get("disabled"):
        forbidden_rule = rulepack.by_id.get(fdoc.rule_id).rule if fdoc.rule_id in rulepack.by_id else None
        if forbidden_rule:
            _check("disabled", forbidden_rule not in actual_flags, [], actual_flags)
    if "flags" in exp:
        want = list(exp.get("flags") or [])
        missing = [f for f in want if f not in actual_flags]
        _check("flags", not missing, want, actual_flags)
    if "no_flags" in exp:
        unwanted = list(exp.get("no_flags") or [])
        present = [f for f in unwanted if f in actual_flags]
        _check("no_flags", not present, [], present)
    if "haraka" in exp:
        _check("haraka", actual_haraka == exp.get("haraka"), exp.get("haraka"), actual_haraka)
    if "metadata" in exp and isinstance(exp.get("metadata"), Mapping):
        for k, v in exp["metadata"].items():
            _check(f"metadata.{k}", actual_meta.get(k) == v, v, actual_meta.get(k))
    if "letter" in exp:
        _check("letter", actual_letter == exp.get("letter"), exp.get("letter"), actual_letter)
    for side, key in (("cross_stop", "cross_stop"), ("cross_start", "cross_start")):
        if key in exp and exp.get(key) is not None:
            want = list(exp.get(key) or [])
            missing = [r for r in want if r not in actual[key]]
            _check(key, not missing, want, actual[key])
    for key in ("stop_restore_haraka", "start_restore_haraka"):
        if key in exp:
            _check(key, actual.get(key) == exp.get(key), exp.get(key), actual.get(key))
    if "faces" in exp:
        want_faces = list(exp.get("faces") or [])
        if want_faces:
            missing = [f for f in want_faces if f not in actual["faces"]]
            _check("faces", not missing, want_faces, actual["faces"])
        else:
            _check("faces", not actual["faces"], [], actual["faces"])

    status = "passed" if not failures else "failed"
    return FixtureCheck(
        id=f"{fdoc.id}@{pid}",
        rule_id=fdoc.rule_id,
        riwayat=pid,
        status=status,
        message="; ".join(failures),
        checks=checks,
        expected=exp,
        actual=actual,
    )


def run_fixtures(
    rulepack: CompiledRulePack,
    profiles: Any,
    tables: Any,
    fixture_docs: Sequence[Any],
    *,
    profiles_filter: Any = None,
    layout: LayoutSpec = LAYOUT_V3,
    data_dir=None,
    rules_dir=None,
) -> FixtureReport:
    """Execute fixtures through the full embedder path and return a report."""
    if isinstance(profiles, Mapping):
        prof_map: Dict[str, Any] = {str(k): v for k, v in profiles.items()}
    else:
        prof_map = {str(getattr(p, "id", p.get("id"))): p for p in (profiles or [])}
    profile_ids = sorted(prof_map)
    if profiles_filter is None or profiles_filter == "all":
        allowed = None
    elif isinstance(profiles_filter, str):
        allowed = [p.strip() for p in profiles_filter.split(",") if p.strip()]
    else:
        allowed = [str(p) for p in profiles_filter]

    docs: List[FixtureDoc] = []
    for f in fixture_docs:
        docs.append(f if isinstance(f, FixtureDoc) else FixtureDoc.from_dict(f))

    from ..embedder.tajweed_embedder import TajweedEmbedder

    embedder_cache: Dict[str, Any] = {}

    def _get_embedder(pid: str):
        if pid not in embedder_cache:
            embedder_cache[pid] = TajweedEmbedder(riwayah=pid, data_dir=data_dir)
        return embedder_cache[pid]

    report = FixtureReport()
    for fdoc in docs:
        targets = _fixture_profiles(fdoc, profile_ids, allowed, prof_map)
        if not targets:
            report.results.append(
                FixtureCheck(
                    id=fdoc.id, rule_id=fdoc.rule_id, riwayat=str(fdoc.riwayat),
                    status="skipped", message="no target profiles selected",
                )
            )
            continue
        for pid in targets:
            prof = prof_map[pid]
            if _rule_disabled(fdoc, prof, rulepack):
                if fdoc.expect_disabled:
                    single = FixtureDoc.from_dict(
                        {**fdoc.to_dict(), "riwayat": pid},
                    )
                    single.expect_disabled = True
                    single.raw["riwayat"] = pid
                    single.riwayat = pid
                    res = _eval_profile_for_fixture(
                        single, rulepack, {pid: prof}, data_dir=data_dir, layout=layout,
                        embedder=_get_embedder(pid),
                    )
                    if res is not None:
                        report.results.append(res)
                else:
                    report.results.append(
                        FixtureCheck(
                            id=f"{fdoc.id}@{pid}", rule_id=fdoc.rule_id, riwayat=pid,
                            status="skipped", message="rule disabled in profile",
                        )
                    )
                continue
            single = FixtureDoc.from_dict({**fdoc.to_dict(), "riwayat": pid})
            single.riwayat = pid
            single.raw["riwayat"] = pid
            res = _eval_profile_for_fixture(
                single, rulepack, {pid: prof}, data_dir=data_dir, layout=layout,
                embedder=_get_embedder(pid),
            )
            if res is not None:
                report.results.append(res)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _default_rules_dir() -> Path:
    from .compiler import default_rules_dir

    return default_rules_dir()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tajweed_embeddings.dsl.fixtures",
        description="Run Tajweed v3 rule fixtures through the full embedder path.",
    )
    parser.add_argument("--check", action="store_true", help="exit non-zero on any failure")
    parser.add_argument("--profiles", default="all", help="all | comma-separated profile ids")
    parser.add_argument("--rule", default=None, help="only run fixtures for this rule id")
    parser.add_argument("--rules-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    rules_dir = Path(args.rules_dir) if args.rules_dir else _default_rules_dir()
    try:
        pack = load_compiled_rulepack(args.data_dir)
    except Exception as exc:
        print(f"ERROR: cannot load compiled rulepack: {exc}", file=sys.stderr)
        return 1
    profile_docs = load_profile_docs_safe(rules_dir / "profiles")
    profiles: Dict[str, Any] = {}
    try:
        from ..kernel.store import V3Store

        store = V3Store(args.data_dir)
        for pid in profile_docs:
            try:
                profiles[pid.id] = store.profile(pid.id)
            except Exception:
                profiles[pid.id] = pid
    except Exception:
        for p in profile_docs:
            profiles[p.id] = p
    table_docs = load_table_docs_safe(rules_dir / "tables")
    tables = {t.id: t for t in table_docs}
    fixtures = load_fixture_docs_safe(rules_dir / "fixtures")
    rule_docs = load_rule_docs_safe(rules_dir / "rules")
    fixtures.extend(fixtures_from_rule_docs(rule_docs))
    # also include inline fixtures compiled into the rulepack
    fixtures.extend(fixtures_from_rule_docs(list(pack.rules)))
    if args.rule:
        fixtures = [f for f in fixtures if f.rule_id == args.rule]

    # dedupe fixtures by (id, rule_id)
    seen = set()
    uniq: List[FixtureDoc] = []
    for f in fixtures:
        key = (f.id, f.rule_id)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(f)
    fixtures = uniq

    report = run_fixtures(
        pack,
        profiles,
        tables,
        fixtures,
        profiles_filter=args.profiles,
        data_dir=args.data_dir,
        rules_dir=rules_dir,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    elif not args.quiet:
        for res in report.results:
            if res.status == "failed":
                print(f"FAIL {res.id}: {res.message}")
            elif res.status == "skipped":
                print(f"SKIP {res.id}: {res.message}")
        counts = report.counts
        print(
            f"fixtures: {counts['passed']} passed, {counts['failed']} failed, "
            f"{counts['skipped']} skipped, {counts['total']} total"
        )
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "FixtureCheck",
    "FixtureReport",
    "resolve_fixture_token",
    "run_fixtures",
    "main",
]
