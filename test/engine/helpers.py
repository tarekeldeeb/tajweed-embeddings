"""Shared helpers and capability gates for the v3 unit-test suite.

Everything here is test-support only (no production imports at module import
time) so that collecting ``test/engine`` never fails while the v3 modules are still
being implemented by the dev agents.
"""
from __future__ import annotations

import copy
import gzip
import importlib
import importlib.util
import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Repository paths / contract constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
RULES_DIR = REPO_ROOT / "rules"
SCHEMA_DIR = RULES_DIR / "schema"
DATA_DIR = SRC_DIR / "tajweed_embeddings" / "data"
DATA_ENGINE_DIR = DATA_DIR / "engine"

SCHEMA_VERSION = "tajweed-rule/1"
RULE_SET_VERSION = "3.0.0"
LAYOUT_VERSION_V3 = "riwayat-v3-97"
LAYOUT_VERSION_LEGACY = "hafs-legacy-1"
LAYOUT_VERSION_EXTENDED = "riwayat-extended-20"
HINTS_VERSION = "v3-hints-1"
NORMALIZATION_VERSION = "v3-norm-1"
TRACE_SCHEMA_VERSION = "tajweed-trace/1"
ENGINE_INFO_SCHEMA = "tajweed-engine-info/1"
MANIFEST_SCHEMA = "tajweed-v3-manifest-1"
RULEPACK_SCHEMA = "tajweed-rulepack/1"
PROFILE_SCHEMA = "tajweed-profile/1"
PROFILE_COMPILED_SCHEMA = "tajweed-profile-compiled/1"
TABLE_SCHEMA = "tajweed-table/1"
FIXTURE_SCHEMA = "tajweed-fixture/1"
OVERLAY_SOURCE_SCHEMA = "tajweed-overlay-source/1"
OVERLAY_COMPILED_SCHEMA = "tajweed-v3-overlay-1"
PACK_SCHEMA = "tajweed-v3-pack-1"
STAGES_SCHEMA = "tajweed-stages/1"

LEGACY_RULE_NAMES = (
    "ghunnah",
    "ghunnah_tafkheem",
    "hamzat_wasl",
    "idghaam_ghunnah",
    "idghaam_mutajanisayn",
    "idghaam_mutaqaribayn",
    "idghaam_no_ghunnah",
    "idghaam_shafawi",
    "ikhfa",
    "ikhfa_shafawi",
    "imala",
    "iqlab",
    "ishmam",
    "lam_shamsiyyah",
    "madd_2",
    "madd_246",
    "madd_6",
    "madd_munfasil",
    "madd_muttasil",
    "optional_seen",
    "qalqalah",
    "silent",
    "tas_heel",
)

EXTRA_RULE_NAMES = (
    "madd_badal",
    "silat_mim_jam",
    "naql",
    "hamza_ibdal",
    "idghaam_kabeer",
    "taqlil",
    "lam_taghliz",
    "sakt",
    "ha_kinaya_sukun",
    "idkhal",
    "ha_kinaya_damma",
)

EXTENDED_RULE_NAMES = LEGACY_RULE_NAMES + EXTRA_RULE_NAMES

HAFS_SUPPORTED_RULES = (
    "ghunnah",
    "ghunnah_tafkheem",
    "hamzat_wasl",
    "idghaam_ghunnah",
    "idghaam_mutajanisayn",
    "idghaam_no_ghunnah",
    "idghaam_shafawi",
    "ikhfa",
    "ikhfa_shafawi",
    "imala",
    "iqlab",
    "ishmam",
    "lam_shamsiyyah",
    "madd_2",
    "madd_246",
    "madd_6",
    "madd_munfasil",
    "madd_muttasil",
    "optional_seen",
    "qalqalah",
    "silent",
    "tas_heel",
    "sakt",
)

HAFS_DISABLED_RULES = (
    "madd_badal",
    "silat_mim_jam",
    "naql",
    "hamza_ibdal",
    "idghaam_kabeer",
    "taqlil",
    "lam_taghliz",
    "ha_kinaya_sukun",
    "idkhal",
    "ha_kinaya_damma",
)

STAGE_ORDER = (
    "hints",
    "hamza_transforms",
    "muqattaat",
    "madd_classification",
    "core_consonants",
    "idgham_detectors",
    "profile_usul",
    "overlay_ops",
    "optional_faces",
    "secondary_stop",
    "secondary_start",
)

PROFILES_20 = (
    "qalun",
    "warsh",
    "bazzi",
    "qunbul",
    "duri_abu_amr",
    "susi",
    "hisham",
    "ibn_dhakwan",
    "shubah",
    "hafs",
    "khalaf_an_hamza",
    "khallad",
    "abu_al_harith",
    "duri_kisai",
    "ibn_wardan",
    "ibn_jammaz",
    "ruways",
    "rawh",
    "ishaq",
    "idris",
)

FULL_PACK_PROFILES = (
    "qalun",
    "warsh",
    "bazzi",
    "qunbul",
    "duri_abu_amr",
    "susi",
    "shubah",
    "hafs",
)

OVERLAY_PROFILES = tuple(p for p in PROFILES_20 if p not in FULL_PACK_PROFILES)

# §3.3 closed predicate vocabulary (leaf names; combinators are all/any/not/one_of).
PREDICATE_NAMES = (
    "letter",
    "letter_in",
    "letter_in_table",
    "letter_class",
    "haraka",
    "haraka_in",
    "has_shadda",
    "has_tanwin",
    "is_sakin",
    "is_moving",
    "is_madd_carrier",
    "is_madd_letter",
    "carrier_role",
    "is_silent_seat",
    "is_tanwin_seat",
    # Documented in architecture §3.2 example 4 (used in silent.bare_long_vowel);
    # absent from the §3.3 table but part of the shipped closed vocabulary.
    "is_word_seat_before_dagger",
    "is_hamza_qat",
    "is_hamzat_wasl",
    "is_hamza_ibr",
    "is_silent_circle",
    "is_nun_sakin_or_tanwin",
    "word_position",
    "pos_in_word",
    "word_letter_count",
    "is_shadda_target",
    "is_letter_variant",
    "pause_category",
    "pause_category_in",
    "sakt_between",
    "prev",
    "next",
    "prev_pronounced",
    "next_pronounced",
    "precedes_hamzat_wasl",
    "follows_hamzat_wasl",
    "next_ayah_starts_with",
    "prev_ayah_ends_with",
    "is_first_in_word",
    "is_last_in_word",
    "profile_flag",
    "profile_table",
    "hint",
    "madd_policy",
    "word_matches",
    "word_matches_affixed",
    "word_in_table",
    "locator_in_table",
    "locator",
    "muqattaat_word",
    "in_muqattaat_surah",
    "is_farq_word",
    "is_allah_word",
    "next_letter_in_table",
    "exception_match",
    "word_prefix",
    "word_suffix",
)

COMBINATORS = ("all", "any", "not", "one_of")

# §3.4 closed effect vocabulary.
EFFECT_NAMES = (
    "set_flag",
    "clear_flag",
    "flag_scope",
    "haraka_override",
    "add_shadda",
    "set_sifat_bit",
    "set_letter",
    "cross_stop",
    "cross_start",
    "stop_restore_haraka",
    "start_restore_haraka",
    "next_cross_start",
    "next_haraka_override",
    "metadata",
    "on_stop",
    "on_start",
    "add_optional_face",
    "suppress",
)

# §3.4 metadata key policy (union of keys enumerated in the contract).
METADATA_KEYS = frozenset(
    {
        "sakt_kind",
        "ishmam_kind",
        "ikhfa_target",
        "iqlab_target",
        "idgham_target",
        "imala_kind",
        "carrier",
        "r_imala",
        "ha_kinaya_kind",
        "idkhal_count",
        "two_hamza_face",
        "two_word_hamza",
        "ibdal_kind",
        "silat_kind",
        "small_seen",
        "rawm_ishmam",
        "qalqalah_kind",
        "madd_kind",
        "naql_role",
        "ha_sakt",
        "ghunnah_kind",
        "farsh_rule",
        "waqf_hamza",
        "stop_imala_ha_tanith",
    }
)

HINT_KINDS = frozenset(
    {
        "two_hamza",
        "hamza_ibdal",
        "naql",
        "imala",
        "taqlil",
        "ishmam",
        "idgham_kabeer_restore",
        "small_seen",
        "sakt",
        "fixed_flags",
    }
)

LEXICAL_FALSE_POSITIVE_CLASS = (
    "هارون",
    "سواء",
    "سوءا",
    "سبلا",
    "بلٰؤا",
    "سترا",
    "لجى",
    "سجى",
    "وجيء",
    "تراءت",
)

TABLE_KINDS = frozenset(
    {
        "letter_set",
        "letter_classes",
        "lexical_set",
        "locator_set",
        "madd_table",
        "word_rule_list",
        "exception_list",
        "sakt_positions",
        "fixed_positions",
        "optional_face_catalog",
        "pause_precedence",
        "wasl_tables",
        "sifat_policy",
        "small_seen",
        # present in rules/schema/table.schema.json (beyond the §3.9 prose list)
        "idgham_pairs",
        "carrier",
    }
)

EXPECTED_SCHEMA_FILES = (
    "rule.schema.json",
    "stages.schema.json",
    "profile.schema.json",
    "profile-compiled.schema.json",
    "table.schema.json",
    "fixture.schema.json",
    "overlay.schema.json",
    "pack.schema.json",
    "hints.schema.json",
    "rulepack.schema.json",
    "trace.schema.json",
    "engine-info.schema.json",
    "manifest.schema.json",
)


# ---------------------------------------------------------------------------
# Capability gates
# ---------------------------------------------------------------------------
def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def require_module(name: str):
    if not module_available(name):
        pytest.skip(f"blocked: module {name!r} is not implemented yet")
    return importlib.import_module(name)


def require_rules_tree() -> Path:
    if not (RULES_DIR / "stages.yaml").exists():
        pytest.skip("blocked: rules/ authoring tree is not present yet")
    return RULES_DIR


def require_schema_dir() -> Path:
    if not SCHEMA_DIR.is_dir():
        pytest.skip("blocked: rules/schema/ is not present yet")
    return SCHEMA_DIR


def require_rule_docs() -> Path:
    files = iter_rule_yaml_files()
    if not files:
        pytest.skip("blocked: rules/rules/ rule documents are not authored yet")
    n = sum(
        1
        for p in files
        for d in load_yaml_docs(p)
        if isinstance(d, dict) and "id" in d and "when" in d
    )
    if n < 34:
        pytest.skip(
            f"blocked: only {n} rule documents authored so far (need >=34 vector-rule docs)"
        )
    return RULES_DIR


def require_profiles() -> Path:
    files = iter_profile_yaml_files()
    if len(files) < 20:
        pytest.skip(
            f"blocked: only {len(files)}/20 profile documents authored so far"
        )
    return RULES_DIR


def require_tables() -> Path:
    files = iter_table_yaml_files()
    if len(files) < 10:
        pytest.skip(
            f"blocked: only {len(files)} table documents authored so far"
        )
    if not list((RULES_DIR / "tables").glob("base/*.yaml")) if (RULES_DIR / "tables").is_dir() else True:
        pytest.skip("blocked: rules/tables/base/ not authored yet")
    if not list((RULES_DIR / "tables").glob("hafs/*.yaml")) if (RULES_DIR / "tables").is_dir() else True:
        pytest.skip("blocked: rules/tables/hafs/ not authored yet")
    return RULES_DIR


def require_overlays() -> Path:
    if not iter_overlay_yaml_files():
        pytest.skip("blocked: rules/overlays/ overlay documents are not authored yet")
    return RULES_DIR


def require_authored_tree() -> Path:
    require_rules_tree()
    require_rule_docs()
    require_profiles()
    require_tables()
    return RULES_DIR


def require_compiled_data() -> Path:
    required = (
        DATA_ENGINE_DIR / "MANIFEST.json",
        DATA_ENGINE_DIR / "rulepack.json.gz",
        DATA_ENGINE_DIR / "profiles.json.gz",
        DATA_ENGINE_DIR / "tables.json.gz",
    )
    missing = [p.name for p in required if not p.exists()]
    if missing:
        pytest.skip(
            "blocked: compiled v3 data missing in data/engine/: " + ", ".join(missing)
        )
    return DATA_ENGINE_DIR


def has_v3_api() -> bool:
    if not module_available("tajweed_embeddings"):
        return False
    te = importlib.import_module("tajweed_embeddings")
    return hasattr(te, "LAYOUT_VERSION_V3") and hasattr(te, "LAYOUT_V3")


def _get_embedder(riwayah: str):
    require_compiled_data()
    te = require_module("tajweed_embeddings")
    if not has_v3_api():
        pytest.skip("blocked: v3 layout exports (LAYOUT_VERSION_V3/LAYOUT_V3) absent")
    return te.TajweedEmbedder(riwayah=riwayah)


_EMBEDDERS: dict[str, Any] = {}


def require_full_compiled_data() -> Path:
    """Gate for tests that need the complete 20-profile / 34-rule data set.

    During parallel development the compiled artifacts can be an incremental
    partial build (e.g. only Hafs rules); those tests skip until the full
    compiled data lands.
    """
    require_compiled_data()
    try:
        rp = load_gz_json(DATA_ENGINE_DIR / "rulepack.json.gz")
        pr = load_gz_json(DATA_ENGINE_DIR / "profiles.json.gz")
        tb = load_gz_json(DATA_ENGINE_DIR / "tables.json.gz")
    except Exception as exc:
        pytest.skip(f"blocked: compiled v3 data unreadable ({exc!r})")
    n_rules = len(rp.get("rules") or []) if isinstance(rp, dict) else 0
    profs = pr.get("profiles", pr) if isinstance(pr, dict) else {}
    if isinstance(profs, dict):
        n_prof = len(profs)
    elif isinstance(profs, list):
        n_prof = len(profs)
    else:
        n_prof = 0
    tables = tb.get("tables", tb) if isinstance(tb, dict) else {}
    n_tables = len(tables) if isinstance(tables, (dict, list)) else 0
    if n_prof < len(PROFILES_20) or n_rules < 34 or n_tables < 10:
        pytest.skip(
            "blocked: compiled v3 data is an incremental partial build "
            f"(profiles={n_prof}/20, rules={n_rules}/34, tables={n_tables})"
        )
    return DATA_ENGINE_DIR


def require_v3_embedder(riwayah: str = "hafs"):
    """Return a cached v3 embedder, or skip if v3 is not available yet.

    Also skips if the compiled profile for ``riwayah`` has not been built yet,
    so the legacy v2 fallback path is never mistaken for v3 output.
    """
    if riwayah in _EMBEDDERS:
        return _EMBEDDERS[riwayah]
    require_compiled_data()
    try:
        store = get_store()
        if not store.has_profile(riwayah):
            pytest.skip(
                f"blocked: compiled v3 profile {riwayah!r} not built yet "
                f"(available: {store.profile_ids()[:5]}...)"
            )
    except BaseException as exc:
        if isinstance(exc, pytest.skip.Exception):
            raise
    emb = _get_embedder(riwayah)
    lv = getattr(emb, "layout_version", None)
    if lv != LAYOUT_VERSION_V3 or getattr(emb, "_v3_active", True) is False:
        pytest.skip(
            f"blocked: embedder layout_version={lv!r}, expected {LAYOUT_VERSION_V3!r} "
            "(v3 embedder path not implemented yet)"
        )
    _EMBEDDERS[riwayah] = emb
    return emb


def require_effective_builder(riwayah: str = "hafs"):
    require_compiled_data()
    store_mod = require_module("tajweed_embeddings.kernel.store")
    eff_mod = require_module("tajweed_embeddings.kernel.effective")
    store = store_mod.V3Store()
    if not store.has_profile(riwayah):
        pytest.skip(
            f"blocked: compiled v3 profile {riwayah!r} not built yet "
            f"(available: {store.profile_ids()[:5]}...)"
        )
    profile = store.profile(riwayah)
    tables = store.tables(riwayah)
    builder = eff_mod.EffectiveAyahBuilder(store, profile, tables)
    return builder, store, profile, tables


def require_layout_v3():
    if has_v3_api():
        te = importlib.import_module("tajweed_embeddings")
        return te.get_layout(LAYOUT_VERSION_V3)
    mod = require_module("tajweed_embeddings.kernel.layout")
    fn = getattr(mod, "get_layout", None)
    if fn is None:
        pytest.skip("blocked: get_layout not implemented yet")
    return fn(LAYOUT_VERSION_V3)


# ---------------------------------------------------------------------------
# Tolerant attribute access / issue-code helpers
# ---------------------------------------------------------------------------
def fget(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def fget_path(obj: Any, dotted: str, default: Any = None) -> Any:
    cur = obj
    for part in dotted.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, default if part == dotted.split(".")[-1] else None)
            if cur is None:
                return default
        else:
            cur = getattr(cur, part, default)
            if cur is None:
                return default
    return cur


CODE_RE = re.compile(r"\bL-\d{2}\b")


def collect_codes(obj: Any) -> set[str]:
    """Recursively collect L-xx lint codes from issues, reports or exceptions."""
    out: set[str] = set()

    def walk(x: Any, depth: int) -> None:
        if x is None or depth > 7:
            return
        if isinstance(x, str):
            out.update(CODE_RE.findall(x))
            return
        if isinstance(x, BaseException):
            out.update(CODE_RE.findall(str(x)))
            if x.args:
                for a in x.args:
                    walk(a, depth + 1)
            return
        if isinstance(x, dict):
            code = x.get("code")
            if isinstance(code, str):
                out.update(CODE_RE.findall(code))
            for v in x.values():
                walk(v, depth + 1)
            return
        if isinstance(x, (list, tuple, set, frozenset)):
            for v in x:
                walk(v, depth + 1)
            return
        code = getattr(x, "code", None)
        if isinstance(code, str):
            out.update(CODE_RE.findall(code))
        for attr in ("issues", "errors", "warnings", "results", "failures", "report"):
            if hasattr(x, attr):
                try:
                    walk(getattr(x, attr), depth + 1)
                except Exception:
                    pass

    walk(obj, 0)
    return out


def extract_issue_list(result: Any) -> list:
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        return list(result)
    if isinstance(result, dict):
        for key in ("issues", "errors"):
            val = result.get(key)
            if isinstance(val, (list, tuple)):
                return list(val)
        return []
    for attr in ("issues", "errors"):
        val = getattr(result, attr, None)
        if isinstance(val, (list, tuple)):
            return list(val)
    return []


def _issue_level(issue: Any) -> str:
    lvl = fget(issue, "level", None)
    if lvl is None:
        lvl = fget(issue, "severity", "error")
    return str(lvl).lower()


def error_issues(result: Any) -> list:
    return [
        i
        for i in extract_issue_list(result)
        if _issue_level(i) not in ("warning", "warn", "info", "note")
    ]


def assert_clean(result: Any, context: str = "") -> None:
    """Assert a validator/lint result carries no error-level issues or L codes."""
    errs = error_issues(result)
    if errs:
        msgs = "; ".join(
            f"{fget(i, 'code', '?')}: {fget(i, 'message', i)}" for i in errs[:12]
        )
        raise AssertionError(f"{context}: {len(errs)} validation error(s): {msgs}")
    codes = collect_codes(errs)
    if codes:
        raise AssertionError(f"{context}: lint codes reported: {sorted(codes)}")


def call_collect_codes(fn, *args, **kwargs) -> tuple[set[str], Optional[BaseException], Any]:
    try:
        res = fn(*args, **kwargs)
    except Exception as exc:  # validator may raise on structural errors
        return collect_codes(exc), exc, None
    return collect_codes(res), None, res


# ---------------------------------------------------------------------------
# YAML / JSON helpers
# ---------------------------------------------------------------------------
def yaml_module():
    try:
        import yaml  # type: ignore
    except Exception:  # pragma: no cover
        pytest.skip("blocked: PyYAML not installed (dev extra)")
    return yaml


_YAML_CACHE: dict = {}


def load_yaml_docs(path: Path) -> list:
    yaml = yaml_module()
    p = Path(path)
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    cached = _YAML_CACHE.get(key)
    if cached is not None:
        return list(cached)
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    text = p.read_text(encoding="utf-8")
    docs = [d for d in yaml.load_all(text, Loader=loader) if d is not None]
    _YAML_CACHE[key] = tuple(docs)
    return list(cached) if cached is not None else docs


def load_yaml_one(path: Path) -> Any:
    docs = load_yaml_docs(path)
    return docs[0] if docs else None


def write_yaml_docs(path: Path, docs: Iterable[Any]) -> None:
    yaml = yaml_module()
    lines = yaml.safe_dump_all(
        list(docs), allow_unicode=True, sort_keys=False, default_flow_style=False
    )
    Path(path).write_text(lines, encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_gz_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def iter_rule_yaml_files() -> list[Path]:
    if not (RULES_DIR / "rules").is_dir():
        return []
    return sorted((RULES_DIR / "rules").rglob("*.yaml"))


def iter_profile_yaml_files() -> list[Path]:
    if not (RULES_DIR / "profiles").is_dir():
        return []
    return sorted((RULES_DIR / "profiles").glob("*.yaml"))


def iter_table_yaml_files() -> list[Path]:
    if not (RULES_DIR / "tables").is_dir():
        return []
    return sorted((RULES_DIR / "tables").rglob("*.yaml"))


def iter_overlay_yaml_files() -> list[Path]:
    if not (RULES_DIR / "overlays").is_dir():
        return []
    return sorted((RULES_DIR / "overlays").glob("*.yaml"))


def iter_fixture_yaml_files() -> list[Path]:
    if not (RULES_DIR / "fixtures").is_dir():
        return []
    return sorted((RULES_DIR / "fixtures").rglob("*.yaml"))


def all_rule_docs() -> list[dict]:
    docs: list[dict] = []
    for path in iter_rule_yaml_files():
        for doc in load_yaml_docs(path):
            if isinstance(doc, dict):
                docs.append(doc)
    return docs


def find_rule_doc(pred=None) -> dict:
    require_rule_docs()
    for doc in all_rule_docs():
        if "id" in doc and "when" in doc and "effects" in doc:
            if pred is None or pred(doc):
                return doc
    pytest.skip("rules/ tree contains no matching rule documents yet")


def first_rule_doc() -> dict:
    return find_rule_doc()


# ---------------------------------------------------------------------------
# Sample documents (for schema / validator negative tests)
# ---------------------------------------------------------------------------
def sample_rule_doc(**overrides: Any) -> dict:
    doc: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "rule_set_version": RULE_SET_VERSION,
        "stage": "core_consonants",
        "id": "unit_test.sample",
        "rule": "qalqalah",
        "priority": 100,
        "flag_scope": "source",
        "when": {
            "all": [
                {"letter_in": ["ق", "ط", "ب", "ج", "د"]},
                {"haraka_in": ["sukun", "sukun_zero"]},
            ]
        },
        "effects": [
            {"set_flag": "qalqalah"},
            {"metadata": {"qalqalah_kind": "sughra"}},
        ],
        "provenance": {
            "citations": ["unit-test sample"],
            "confidence": "high",
            "review": {"status": "ai_drafted", "reviewer": None, "date": None},
            "source_data": ["data/sifat.json"],
        },
        "fixtures": {
            "positive": [
                {
                    "sura": 112,
                    "ayah": 3,
                    "word_key": "يلد",
                    "letter": "د",
                    "expect_flags": ["qalqalah"],
                }
            ],
            "negative": [
                {
                    "sura": 112,
                    "ayah": 1,
                    "word_key": "قل",
                    "letter": "ل",
                    "expect_flags": [],
                }
            ],
        },
    }
    doc.update(overrides)
    return doc


def sample_fixture_doc(**overrides: Any) -> dict:
    doc: dict[str, Any] = {
        "schema": FIXTURE_SCHEMA,
        "id": "unit_test.sample.positive",
        "rule_id": "qalqalah.primary",
        "riwayat": "all",
        "locator": {
            "sura": 112,
            "ayah": 3,
            "word_key": "يلد",
            "letter": "د",
        },
        "expect": {
            "flags": ["qalqalah"],
            "no_flags": [],
        },
    }
    doc.update(overrides)
    return doc


# ---------------------------------------------------------------------------
# Validator / compiler wrappers
# ---------------------------------------------------------------------------
_VALIDATOR_FN = {
    "rule": "validate_rule_doc",
    "profile": "validate_profile_doc",
    "table": "validate_table_doc",
    "overlay": "validate_overlay_doc",
}


def validate_doc(kind: str, doc: Any):
    validator = require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, _VALIDATOR_FN[kind], None)
    if fn is None:
        pytest.skip(f"blocked: validator.{_VALIDATOR_FN[kind]} not implemented")
    return fn(doc)


def schema_validate(doc: Any, names: Iterable[str]):
    """Call dsl.schema.validate_document(doc, name) trying schema-name aliases."""
    schema_mod = require_module("tajweed_embeddings.dsl.schema")
    fn = getattr(schema_mod, "validate_document", None)
    if fn is None:
        pytest.skip("blocked: dsl.schema.validate_document not implemented")
    last_exc: Optional[BaseException] = None
    for name in names:
        try:
            return fn(doc, name)
        except (KeyError, ValueError, LookupError) as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    return None


def schema_assert_ok(doc: Any, names: Iterable[str], context: str = "") -> Any:
    """Assert JSON-Schema validation reports zero errors for ``doc``."""
    schema_mod = require_module("tajweed_embeddings.dsl.schema")
    fn = getattr(schema_mod, "validate_document", None)
    if fn is None:
        pytest.skip("blocked: dsl.schema.validate_document not implemented")
    last_exc: Optional[BaseException] = None
    for name in names:
        try:
            res = fn(doc, name)
        except (KeyError, ValueError, LookupError) as exc:
            last_exc = exc
            continue
        except Exception as exc:  # a real validation failure
            raise AssertionError(f"{context}: validate_document raised {exc!r}")
        if res is False:
            raise AssertionError(f"{context}: validate_document returned False ({name})")
        if isinstance(res, (list, tuple)) and len(res) > 0:
            raise AssertionError(f"{context}: schema errors: {res[:5]}")
        if isinstance(res, str) and res.strip():
            raise AssertionError(f"{context}: schema error: {res}")
        if isinstance(res, dict) and res:
            errs = res.get("errors") or res.get("issues") or res
            if errs:
                raise AssertionError(f"{context}: schema errors: {errs}")
        return res
    if last_exc is not None:
        raise last_exc
    return None


def validate_doc_flex(kind: str, doc: Any, path: Optional[Path] = None):
    """Call validator.validate_<kind>_doc, converting via loader models if needed."""
    validator = require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, _VALIDATOR_FN[kind], None)
    if fn is None:
        pytest.skip(f"blocked: validator.{_VALIDATOR_FN[kind]} not implemented")
    try:
        return fn(doc)
    except (TypeError, AttributeError):
        if path is None:
            raise
    loader = require_module("tajweed_embeddings.dsl.loader")
    if kind == "rule":
        loaded = loader.load_rule_docs(path)
        target_id = doc.get("id") if isinstance(doc, dict) else None
        model = next((m for m in loaded if fget(m, "id") == target_id), loaded[0])
        return fn(model)
    if kind == "profile":
        return fn(loader.load_profile_doc(path))
    if kind == "table":
        return fn(loader.load_table_doc(path))
    if kind == "overlay":
        return fn(loader.load_overlay_doc(path))
    raise ValueError(kind)


def copy_rules_tree(tmp_path: Path) -> Path:
    require_rules_tree()
    dst = Path(tmp_path) / "rules"
    if not dst.exists():
        shutil.copytree(RULES_DIR, dst)
    return dst


def compile_tree(tmp_path: Path, mutator=None):
    """Copy the rules tree, apply mutator(rules_dir), then compile_all."""
    require_rules_tree()
    compiler = require_module("tajweed_embeddings.dsl.compiler")
    rules_dir = copy_rules_tree(tmp_path)
    if mutator is not None:
        mutator(rules_dir)
    out_dir = Path(tmp_path) / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        report = compiler.compile_all(rules_dir, out_dir)
    except Exception as exc:
        return collect_codes(exc), exc, None, rules_dir, out_dir
    return collect_codes(report), None, report, rules_dir, out_dir


def mutate_rule_docs_in_tree(rules_dir: Path, mutator) -> int:
    """Apply ``mutator(doc)`` to every rule YAML doc in the copied tree."""
    changed = 0
    for path in sorted((Path(rules_dir) / "rules").rglob("*.yaml")):
        docs = load_yaml_docs(path)
        hit = False
        for doc in docs:
            if isinstance(doc, dict) and "id" in doc and "when" in doc:
                res = mutator(doc)
                if res is not False:
                    hit = True
                    changed += 1
        if hit:
            write_yaml_docs(path, docs)
    return changed


def mutate_doc_by_id(rules_dir: Path, doc_id: str, mutator) -> bool:
    for path in sorted((Path(rules_dir) / "rules").rglob("*.yaml")):
        docs = load_yaml_docs(path)
        hit = False
        for doc in docs:
            if isinstance(doc, dict) and doc.get("id") == doc_id:
                mutator(doc)
                hit = True
        if hit:
            write_yaml_docs(path, docs)
            return True
    return False


def mutate_yaml_files(paths: Iterable[Path], mutator) -> int:
    changed = 0
    for path in paths:
        docs = load_yaml_docs(path)
        hit = False
        for doc in docs:
            if isinstance(doc, dict):
                res = mutator(doc)
                if res is not False:
                    hit = True
                    changed += 1
        if hit:
            write_yaml_docs(path, docs)
    return changed


def compile_with_mutated_rule(mutator, base_doc: Optional[dict] = None) -> tuple[set[str], Optional[BaseException], Any]:
    """Mutation helper: apply mutator to the first real rule doc in a tmp tree."""
    require_rules_tree()
    base = base_doc if base_doc is not None else first_rule_doc()
    target_id = base.get("id")

    def tree_mut(rules_dir: Path) -> None:
        ok = mutate_doc_by_id(rules_dir, target_id, mutator)
        if not ok:
            raise RuntimeError(f"could not find rule doc id={target_id!r}")

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        codes, exc, report, _rd, _out = compile_tree(Path(td), tree_mut)
    return codes, exc, report


def rule_mutation_codes(mutator, expected_code: Optional[str] = None, base_doc: Optional[dict] = None) -> set[str]:
    """Validate a mutated copy of the first real rule doc (fast paths only).

    Never invokes the full compiler (which validates every table/profile and is
    intentionally covered by the system/verify scripts).  Cross-document lints
    are exercised via ``validator.lint_rulepack`` on in-memory mutations in the
    lint tests.
    """
    base = base_doc if base_doc is not None else first_rule_doc()
    doc = copy.deepcopy(base)
    mutator(doc)
    codes: set[str] = set()
    # Raw JSON-Schema validation (L-01) must see unknown keys before the
    # RuleDoc model normalises/drops them.
    try:
        schema_mod = importlib.import_module("tajweed_embeddings.dsl.schema")
        sfn = getattr(schema_mod, "validate_document", None)
        if sfn is not None:
            for name in ("rule", "rule.schema.json", SCHEMA_VERSION):
                try:
                    errs = sfn(doc, name)
                except (KeyError, ValueError, LookupError):
                    continue
                if errs:
                    codes.add("L-01")
                break
    except Exception:
        pass
    validator = require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "validate_rule_doc", None)
    if fn is not None:
        c, exc, res = call_collect_codes(fn, doc)
        codes |= c
        if res is not None:
            codes |= collect_codes(res)
        if exc is not None:
            codes |= collect_codes(exc)
    return codes


def load_compiled_bundle():
    """Load the compiled rulepack dict + compiled profiles/tables dicts."""
    require_compiled_data()
    raw_pack = load_gz_json(DATA_ENGINE_DIR / "rulepack.json.gz")
    pdata = load_gz_json(DATA_ENGINE_DIR / "profiles.json.gz")
    tdata = load_gz_json(DATA_ENGINE_DIR / "tables.json.gz")
    profiles = pdata.get("profiles", pdata) if isinstance(pdata, dict) else pdata
    tables = tdata.get("tables", tdata) if isinstance(tdata, dict) else tdata
    return raw_pack, profiles, tables


def fast_lint(pack, profiles, tables, **kwargs) -> set[str]:
    """Run validator.lint_rulepack on in-memory docs; return collected codes."""
    validator = require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "lint_rulepack", None)
    if fn is None:
        pytest.skip("blocked: validator.lint_rulepack not implemented")
    kwargs.setdefault("require_fixtures", False)
    kwargs.setdefault("rules_dir", RULES_DIR)
    res = fn(pack, profiles, tables, **kwargs)
    return collect_codes(res)


# ---------------------------------------------------------------------------
# Effective ayah / embedding helpers
# ---------------------------------------------------------------------------
def build_effective(riwayah: str, sura: int, ayah: int, context=None):
    builder, _store, _profile, _tables = require_effective_builder(riwayah)
    return builder.build(sura, ayah, context)


_CUSTOM_CANDIDATES = (
    (112, 4), (113, 1), (114, 1), (111, 1), (110, 1), (109, 1), (108, 1),
    (107, 1), (106, 1), (105, 1), (104, 1), (103, 1), (102, 1), (101, 1),
    (100, 1), (99, 1), (98, 1), (97, 1), (96, 1), (95, 1),
)
_CANDIDATE_LETTERS_CACHE: dict = {}


def _is_contiguous_subseq(sub, seq) -> bool:
    n = len(sub)
    if n == 0:
        return True
    for i in range(len(seq) - n + 1):
        if list(seq[i : i + n]) == list(sub):
            return True
    return False


def embed_custom(emb, text: str):
    """Call text_to_embedding so that ``text`` takes the v3 custom path.

    v3 (§4.3) routes a subtext that matches an āyah slice through the slice
    path (keeping the āyah's punctuation/context).  Legacy tests used
    ``text_to_embedding(1, 1, custom_text)`` to exercise custom text; pick an
    āyah whose filtered letters do not contain ``text`` as a contiguous slice
    so the custom path is exercised.
    """
    riw = getattr(emb, "riwayah", "hafs")
    tok_mod = require_module("tajweed_embeddings.kernel.tokenizer")
    toks = tok_mod.parse_canonical(text or "").tokens
    sub = [t.letter for t in toks]
    if not sub:
        return emb.text_to_embedding(112, 4, text)
    for sura, ayah in _CUSTOM_CANDIDATES:
        cache_key = (riw, sura, ayah)
        seq = _CANDIDATE_LETTERS_CACHE.get(cache_key)
        if seq is None:
            try:
                eff = build_effective(riw, sura, ayah)
            except BaseException as exc:
                if isinstance(exc, pytest.skip.Exception):
                    raise
                continue
            seq = tuple(t.letter for t in eff.tokens)
            _CANDIDATE_LETTERS_CACHE[cache_key] = seq
        if not _is_contiguous_subseq(sub, seq):
            return emb.text_to_embedding(sura, ayah, text)
    return emb.text_to_embedding(112, 4, text)


def build_custom(text: str, riwayah: str = "hafs"):
    builder, _store, _profile, _tables = require_effective_builder(riwayah)
    try:
        return builder.build_custom(text, riwayah)
    except TypeError:
        return builder.build_custom(text, riwayah=riwayah)


def local_ayahs_for_hafs(riwayah: str, sura: int, hafs_ayah: int) -> list[int]:
    emb = require_v3_embedder(riwayah)
    fn = getattr(emb, "riwayah_ayahs_for_hafs", None)
    if fn is not None:
        res = fn(sura, hafs_ayah)
        if res:
            return [int(x) for x in res]
    if module_available("tajweed_embeddings.kernel.store"):
        store = get_store()
        res = store.riwayah_ayahs_for_hafs(riwayah, sura, hafs_ayah)
        if res:
            return [int(x) for x in res]
    return [int(hafs_ayah)]


_STORE = None


def get_store():
    global _STORE
    require_compiled_data()
    store_mod = require_module("tajweed_embeddings.kernel.store")
    if _STORE is None:
        _STORE = store_mod.V3Store()
    return _STORE


def lex_key_fn():
    mod = require_module("tajweed_embeddings.kernel.keys")
    for name in ("lex_key", "_lex_key", "strict_key"):
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    pytest.skip("blocked: kernel.keys.lex_key not implemented")


def loose_key_fn():
    mod = require_module("tajweed_embeddings.kernel.keys")
    for name in ("loose_key", "_key"):
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    pytest.skip("blocked: kernel.keys.loose_key not implemented")


def stem_key_fn():
    mod = require_module("tajweed_embeddings.kernel.keys")
    fn = getattr(mod, "stem_key", None)
    if callable(fn):
        return fn
    pytest.skip("blocked: kernel.keys.stem_key not implemented")


def _strip_diacritics(text: str) -> str:
    return "".join(
        ch
        for ch in text
        if ch
        not in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200dۥۦٰآأإٱٔ"
    )


def _fallback_key(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200dۥۦ۪ۣٔۢ۬۫":
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ", "ى"):
            out.append("ا")
        elif ch == "ة":
            out.append("ه")
        elif ch in ("ئ",):
            out.append("ي")
        elif ch in ("ؤ",):
            out.append("و")
        elif ch == "ء":
            continue
        else:
            out.append(ch)
    key = "".join(out)
    while "اا" in key:
        key = key.replace("اا", "ا")
    return key


def key(text: str) -> str:
    try:
        fn = lex_key_fn()
    except BaseException:
        fn = _fallback_key
    try:
        return fn(text)
    except Exception:
        return _fallback_key(text)


def resolve_word(
    ayah,
    *,
    word_index: Optional[int] = None,
    word_key: Optional[str] = None,
    word_occurrence: int = 0,
    last_word: bool = False,
):
    words = list(ayah.words)
    if last_word:
        return words[-1]
    if word_index is not None:
        return words[word_index]
    if word_key is not None:
        target = key(word_key)
        matches = [w for w in words if key(getattr(w, "text", "")) == target]
        if not matches:
            matches = [w for w in words if getattr(w, "lex_key", None) == target]
        if not matches:
            raise AssertionError(
                f"word_key {word_key!r} (key={target!r}) not found in "
                f"{[getattr(w, 'text', '') for w in words]}"
            )
        return matches[word_occurrence]
    raise ValueError("word locator requires word_index, word_key or last_word")


def word_tokens(ayah, word) -> list:
    return [t for t in ayah.tokens if t.word_idx == word.idx]


def resolve_token(
    ayah,
    *,
    word_index: Optional[int] = None,
    word_key: Optional[str] = None,
    word_occurrence: int = 0,
    last_word: bool = False,
    letter_offset: Optional[int] = None,
    letter: Optional[str] = None,
    last_letter: bool = False,
    letter_index: Optional[int] = None,
):
    if letter_index is not None:
        return ayah.tokens[letter_index]
    word = resolve_word(
        ayah,
        word_index=word_index,
        word_key=word_key,
        word_occurrence=word_occurrence,
        last_word=last_word,
    )
    toks = word_tokens(ayah, word)
    if last_letter:
        tok = toks[-1]
        if letter is not None:
            assert tok.letter == letter, (
                f"last_letter assertion failed: expected {letter!r}, got {tok.letter!r}"
            )
        return tok
    if letter_offset is not None:
        tok = toks[letter_offset]
        if letter is not None:
            assert tok.letter == letter, (
                f"letter assertion failed at offset {letter_offset}: "
                f"expected {letter!r}, got {tok.letter!r}"
            )
        return tok
    if letter is not None:
        for tok in toks:
            if tok.letter == letter:
                return tok
        raise AssertionError(
            f"letter {letter!r} not found in word {getattr(word, 'text', '')!r} "
            f"(tokens={[t.letter for t in toks]})"
        )
    raise ValueError("token locator requires letter_offset, letter or last_letter")


# ---------------------------------------------------------------------------
# Vector decode helpers
# ---------------------------------------------------------------------------
_HARAKA_STATES: Optional[list[str]] = None
_LETTER_BY_INDEX: Optional[dict[int, str]] = None


def _haraka_states() -> list[str]:
    global _HARAKA_STATES
    if _HARAKA_STATES is None:
        from tajweed_embeddings.embedder.harakat_embedder import HarakatEmbedder

        _HARAKA_STATES = list(HarakatEmbedder().harakat_states)
    return _HARAKA_STATES


def _letters_by_index() -> dict[int, str]:
    global _LETTER_BY_INDEX
    if _LETTER_BY_INDEX is None:
        from tajweed_embeddings.embedder.harakat_embedder import HarakatEmbedder
        from tajweed_embeddings.embedder.letters_embedder import LettersEmbedder

        sifat = load_json(DATA_DIR / "sifat.json")
        hh = HarakatEmbedder()
        pause_chars = {"ۖ", "ۗ", "ۘ", "ۚ", "ۛ", "ۜ", "ۙ"}
        marker_chars = {"ۢ", "۬", "۪", "۫", "ۣ"}
        le = LettersEmbedder(
            sifat, pause_chars, hh.diacritic_chars | marker_chars
        )
        _LETTER_BY_INDEX = dict(le.index_to_letter)
    return _LETTER_BY_INDEX


def letter_of(vec, layout=None, embedder=None) -> str:
    n_letters = getattr(layout, "n_letters", 41) if layout is not None else 41
    li = int(np.argmax(vec[:n_letters]))
    if embedder is not None and hasattr(embedder, "index_to_letter"):
        try:
            return embedder.index_to_letter[li]
        except Exception:
            pass
    return _letters_by_index().get(li, "")


def haraka_of(vec, layout=None, embedder=None) -> Optional[str]:
    if layout is not None:
        start = layout.idx_haraka_start
        n = layout.n_harakat
    else:
        start, n = 41, 13
    hs = vec[start : start + n]
    if hs.size == 0 or float(np.max(hs)) <= 0:
        return None
    idx = int(np.argmax(hs))
    if embedder is not None and hasattr(embedder, "index_to_haraka_state"):
        return embedder.index_to_haraka_state.get(idx)
    return _haraka_states()[idx]


def isti_of(vec, layout=None) -> int:
    start = (layout.idx_sifat_start if layout is not None else 57) + 3
    return int(round(float(vec[start])))


def sifat_bits_of(vec, layout=None) -> list[int]:
    start = layout.idx_sifat_start if layout is not None else 57
    return [int(round(float(v))) for v in vec[start : start + 6]]


def pause_of(vec, layout=None) -> int:
    if layout is not None:
        start = layout.idx_pause_start
        n = layout.n_pause
    else:
        start, n = 54, 3
    bits = [int(round(float(v))) for v in vec[start : start + n]]
    return bits[0] | (bits[1] << 1) | (bits[2] << 2)


def flags_of(vec, layout=None, embedder=None) -> set[str]:
    if layout is None and embedder is not None and hasattr(embedder, "rule_names"):
        rule_names = list(embedder.rule_names)
        start = embedder.idx_rule_start
    else:
        rule_names = list(layout.rule_names) if layout is not None else list(EXTENDED_RULE_NAMES)
        start = layout.idx_rule_start if layout is not None else 63
    out = set()
    for j, name in enumerate(rule_names):
        if float(vec[start + j]) > 0:
            out.add(name)
    return out


def madd_flags(flags: Iterable[str]) -> set[str]:
    return set(flags) & {
        "madd_2",
        "madd_246",
        "madd_6",
        "madd_munfasil",
        "madd_muttasil",
        "madd_badal",
    }


def decode_vec(vec, layout=None, embedder=None) -> dict:
    return {
        "letter": letter_of(vec, layout, embedder),
        "haraka": haraka_of(vec, layout, embedder),
        "isti": isti_of(vec, layout),
        "flags": flags_of(vec, layout, embedder),
        "pause": pause_of(vec, layout),
    }


def embedding_words(emb, layout=None, embedder=None) -> list[dict]:
    out = []
    for wi, (a, b) in enumerate(emb.words):
        seg = []
        for idx in range(a, b + 1):
            vec = emb[idx]
            d = decode_vec(vec, layout, embedder)
            d["idx"] = idx
            seg.append(d)
        out.append(
            {
                "wi": wi,
                "range": (a, b),
                "chars": "".join(x["letter"] for x in seg),
                "seg": seg,
                "flags": set().union(*[x["flags"] for x in seg]) if seg else set(),
            }
        )
    return out


def realized_word(emb, wi: int, kind: str = "stop", layout=None, embedder=None) -> list[dict]:
    """Decode word ``wi`` applying stop/start variants (like v2 tests)."""
    a, b = emb.words[wi]
    vectors = list(emb)
    variants = emb.stop_variants if kind == "stop" else emb.start_variants
    for i in range(a, b + 1):
        if i in variants:
            vectors[i] = variants[i]
    out = []
    for i in range(a, b + 1):
        d = decode_vec(vectors[i], layout, embedder)
        d["idx"] = i
        out.append(d)
    return out


def vector_at(emb, idx: int, kind: Optional[str] = None):
    """Return primary or variant vector at token index."""
    if kind == "stop":
        return emb.stop_variants.get(idx, emb[idx])
    if kind == "start":
        return emb.start_variants.get(idx, emb[idx])
    return emb[idx]


def metadata_of(emb, idx: int) -> dict:
    md = getattr(emb, "rule_metadata", {}) or {}
    val = md.get(idx)
    if val is None:
        val = md.get(str(idx))
    if val is None:
        return {}
    if isinstance(val, dict):
        return val
    if hasattr(val, "__dict__"):
        return dict(vars(val))
    return {}


def word_metadata(emb, word_range: tuple[int, int]) -> dict:
    merged: dict[str, Any] = {}
    a, b = word_range
    for i in range(a, b + 1):
        merged.update(metadata_of(emb, i))
    return merged


def find_embedding_word(emb, predicate) -> Optional[dict]:
    """Find first decoded word dict (see embedding_words) satisfying predicate."""
    return None  # kept for API symmetry; callers filter embedding_words()


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------
def load_all_fixture_docs():
    """Load rule docs and every fixture (inline + sidecar) through dsl.loader."""
    require_rule_docs()
    loader = require_module("tajweed_embeddings.dsl.loader")
    rule_docs = loader.load_rule_docs(RULES_DIR / "rules")
    fixtures = list(loader.fixtures_from_rule_docs(rule_docs))
    fdir = RULES_DIR / "fixtures"
    if fdir.is_dir():
        fixtures.extend(loader.load_fixtures(fdir))
    return rule_docs, fixtures


def fixture_is_positive(fx) -> bool:
    exp = fget(fx, "expect") or {}
    if not isinstance(exp, dict):
        return False
    return bool(
        exp.get("flags")
        or exp.get("metadata")
        or exp.get("faces")
        or exp.get("cross_stop")
        or exp.get("cross_start")
    )


def fold_ar(text: str) -> str:
    """Normalisation used only to search fixture texts for control words."""
    import unicodedata

    out = []
    for ch in str(text or ""):
        if ch in "ـ":
            continue
        if unicodedata.category(ch) == "Mn":
            continue
        if ch in "أإآٱ":
            out.append("ا")
        else:
            out.append(ch)
    return "".join(out)


def fixture_entries_from_rule_doc(doc: dict) -> tuple[list[dict], list[dict]]:
    """Return (positive_entries, negative_entries) declared inline on a rule doc."""
    fixtures = doc.get("fixtures") or {}
    pos = list(fixtures.get("positive") or []) if isinstance(fixtures, dict) else []
    neg = list(fixtures.get("negative") or []) if isinstance(fixtures, dict) else []
    return pos, neg


def load_sidecar_fixture_docs() -> list[dict]:
    docs: list[dict] = []
    for path in iter_fixture_yaml_files():
        for doc in load_yaml_docs(path):
            if isinstance(doc, dict):
                docs.append(doc)
    return docs


def all_fixture_records() -> list[dict]:
    """Collect every fixture (inline + sidecar) as normalized dicts.

    Each record: {rule_id, source: "inline"|"sidecar", kind: "positive"|"negative",
    raw: dict, path: str|None}
    """
    require_rules_tree()
    records: list[dict] = []
    for path in iter_rule_yaml_files():
        for doc in load_yaml_docs(path):
            if not isinstance(doc, dict) or "id" not in doc:
                continue
            pos, neg = fixture_entries_from_rule_doc(doc)
            for entry in pos:
                if isinstance(entry, dict):
                    records.append(
                        {
                            "rule_id": doc.get("id"),
                            "source": "inline",
                            "kind": "positive",
                            "raw": entry,
                            "path": str(path),
                        }
                    )
            for entry in neg:
                if isinstance(entry, dict):
                    records.append(
                        {
                            "rule_id": doc.get("id"),
                            "source": "inline",
                            "kind": "negative",
                            "raw": entry,
                            "path": str(path),
                        }
                    )
    for doc in load_sidecar_fixture_docs():
        kind = None
        for k in ("kind", "polarity"):
            v = doc.get(k)
            if isinstance(v, str) and v.lower() in ("positive", "negative"):
                kind = v.lower()
                break
        expect = doc.get("expect") or {}
        if kind is None:
            if isinstance(expect, dict) and (expect.get("flags") or []) and not (
                expect.get("no_flags") or []
            ):
                kind = "positive"
            elif isinstance(expect, dict) and (expect.get("no_flags") or []):
                kind = "negative"
            elif doc.get("expect_flags"):
                kind = "positive"
            else:
                kind = "positive"
        records.append(
            {
                "rule_id": doc.get("rule_id") or doc.get("rule"),
                "source": "sidecar",
                "kind": kind,
                "raw": doc,
                "path": None,
            }
        )
    return records


def fixture_count_by_rule(records: Iterable[dict]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for rec in records:
        rid = rec.get("rule_id")
        if not rid:
            continue
        counts.setdefault(rid, {"positive": 0, "negative": 0})
        counts[rid][rec["kind"]] = counts[rid].get(rec["kind"], 0) + 1
    return counts


def fixture_pairs(records: Iterable[dict]) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for rec in records:
        raw = rec["raw"]
        loc = raw.get("locator") if isinstance(raw, dict) else None
        if not isinstance(loc, dict):
            loc = raw if isinstance(raw, dict) else {}
        s = loc.get("sura", raw.get("sura"))
        a = loc.get("ayah", raw.get("ayah"))
        if s is not None and a is not None:
            out.add((int(s), int(a)))
    return out


def fixture_profile_set(rec: dict) -> set[str]:
    raw = rec["raw"]
    r = raw.get("riwayat")
    if r is None:
        r = raw.get("riwayat_list")
    if r is None or r == "all":
        return set(PROFILES_20)
    if isinstance(r, str):
        return {r}
    return set(r)


# ---------------------------------------------------------------------------
# H-item locator table (research §3.1 / architecture §5.4 / §8.1)
# ---------------------------------------------------------------------------
H_ITEMS = tuple(f"H-{i:02d}" for i in range(1, 17))
BACKPORT_ITEMS = ("H-01", "H-02", "H-03", "H-04", "H-05", "H-06", "H-09", "H-10", "H-12", "H-13", "H-14", "H-16")
V3_ONLY_ITEMS = ("H-07", "H-08", "H-11", "H-15")


def ensure_local_embedding(riwayah: str, sura: int, hafs_ayah: int):
    """Embed the local ayah corresponding to a Hafs locator.

    Returns (embedding, local_ayah, effective_ayah).
    """
    emb = require_v3_embedder(riwayah)
    locals_ = local_ayahs_for_hafs(riwayah, sura, hafs_ayah)
    local = locals_[0]
    embedding = emb.text_to_embedding(sura, local)
    ayah = build_effective(riwayah, sura, local)
    return embedding, local, ayah


# ---------------------------------------------------------------------------
# Pure normalization helpers (ported from retired riwayat.normalize)
# ---------------------------------------------------------------------------
CANONICAL_LETTERS = set("ءأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىئٰٱۥۦ")
HARAKA_MARKS = set("ًٌٍََُِّْٓ۠۟")
PAUSE_CHARS = set("ۖۗۘۚۛۜۙ")


def strip_marks(text: str) -> str:
    """Return only canonical letters (excluding diacritics, pause, spaces)."""
    return "".join(ch for ch in text if ch in CANONICAL_LETTERS)


def fold_skeleton(text: str) -> str:
    """Orthography-insensitive skeleton used for alignment/matching."""
    out = []
    for ch in text:
        if ch in HARAKA_MARKS or ch in PAUSE_CHARS or ch.isspace() or ch == "ـ":
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch in ("ى", "ي", "ے", "ۑ"):
            out.append("ي")
        elif ch in ("ۥ", "ۦ", "ء", "ٔ", "ۧ"):
            continue
        elif ch == "ة":
            out.append("ه")
        elif ch == "ؤ":
            out.append("و")
        elif ch == "ئ":
            out.append("ي")
        else:
            out.append(ch)
    return "".join(out)
