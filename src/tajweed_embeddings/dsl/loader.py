"""Source YAML loader (dev/build only) and compiled JSON loader (runtime)."""
from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .models import (
    CompiledRulePack,
    FixtureDoc,
    OverlayDoc,
    ProfileDoc,
    RuleDoc,
    TableDoc,
)
from .schema import (
    FIXTURE_SCHEMA_VERSION,
    OVERLAY_COMPILED_SCHEMA_VERSION,
    OVERLAY_SOURCE_SCHEMA_VERSION,
    PROFILE_SCHEMA_VERSION,
    RULE_SET_VERSION,
    SCHEMA_VERSION,
    STAGES_SCHEMA_VERSION,
    TABLE_SCHEMA_VERSION,
)

_YAML_SUFFIXES = (".yaml", ".yml")


def _yaml_module():
    try:
        import yaml  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PyYAML is required to load source YAML documents; install the "
            "`tajweed-embeddings[dev]` extra (runtime uses compiled JSON only)."
        ) from exc
    return yaml


def _iter_files(path: str | Path) -> List[Path]:
    p = Path(path)
    if p.is_dir():
        files: List[Path] = []
        for suffix in _YAML_SUFFIXES:
            files.extend(p.rglob(f"*{suffix}"))
        return sorted(set(files))
    if p.is_file():
        return [p]
    return []


@lru_cache(maxsize=512)
def _parse_yaml_content(data: bytes, suffix: str) -> tuple:
    import copy

    yaml = _yaml_module()
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    docs = []
    for raw in yaml.load_all(data.decode("utf-8"), Loader=loader):
        if raw is None:
            continue
        if not isinstance(raw, dict):
            raise ValueError("YAML document must be a mapping")
        docs.append(raw)
    return tuple(docs)


def load_yaml_docs(path: str | Path) -> List[tuple[Dict[str, Any], Path]]:
    """Load all YAML documents under ``path`` as ``(doc, source_path)`` pairs."""
    import copy

    _yaml_module()  # guard: raises a clear error when PyYAML is absent
    out: List[tuple[Dict[str, Any], Path]] = []
    for file in _iter_files(path):
        if file.name.endswith(".schema.json"):
            continue
        data = file.read_bytes()
        try:
            docs = _parse_yaml_content(data, file.suffix)
        except Exception as exc:
            if isinstance(exc, ValueError) and "mapping" in str(exc):
                raise ValueError(f"{file}: {exc}") from exc
            raise
        for raw in docs:
            out.append((copy.deepcopy(raw), file))
    return out


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def load_rule_docs(path: str | Path) -> List[RuleDoc]:
    """Load rule documents from a YAML file or directory (multi-doc allowed)."""
    docs: List[RuleDoc] = []
    for raw, source in load_yaml_docs(path):
        schema = raw.get("schema")
        if schema == FIXTURE_SCHEMA_VERSION:
            continue
        if schema is None:
            # Tolerate source files that omit schema only when clearly a rule.
            if "id" in raw and "effects" in raw and "when" in raw:
                raw = {"schema": SCHEMA_VERSION, **raw}
            else:
                continue
        if raw.get("schema") != SCHEMA_VERSION:
            raise ValueError(
                f"{source}: unexpected rule document schema {raw.get('schema')!r}"
            )
        docs.append(RuleDoc.from_dict(raw, source_path=str(source)))
    return docs


# ---------------------------------------------------------------------------
# Profiles / tables / overlays
# ---------------------------------------------------------------------------
def load_profile_doc(path: str | Path) -> ProfileDoc:
    docs = load_yaml_docs(path)
    if not docs:
        raise ValueError(f"no profile document found at {path}")
    raw, source = docs[0]
    if raw.get("schema") != PROFILE_SCHEMA_VERSION:
        raise ValueError(
            f"{source}: unexpected profile schema {raw.get('schema')!r}"
        )
    return ProfileDoc.from_dict(raw)


def load_profile_docs(path: str | Path) -> List[ProfileDoc]:
    out: List[ProfileDoc] = []
    for raw, source in load_yaml_docs(path):
        if raw.get("schema") != PROFILE_SCHEMA_VERSION:
            raise ValueError(f"{source}: unexpected profile schema {raw.get('schema')!r}")
        out.append(ProfileDoc.from_dict(raw))
    return out


def load_table_doc(path: str | Path) -> TableDoc:
    docs = load_yaml_docs(path)
    if not docs:
        raise ValueError(f"no table document found at {path}")
    raw, source = docs[0]
    if raw.get("schema") != TABLE_SCHEMA_VERSION:
        raise ValueError(f"{source}: unexpected table schema {raw.get('schema')!r}")
    return TableDoc.from_dict(raw)


def load_table_docs(path: str | Path) -> List[TableDoc]:
    out: List[TableDoc] = []
    for raw, source in load_yaml_docs(path):
        if raw.get("schema") != TABLE_SCHEMA_VERSION:
            raise ValueError(f"{source}: unexpected table schema {raw.get('schema')!r}")
        out.append(TableDoc.from_dict(raw))
    return out


def load_overlay_doc(path: str | Path) -> OverlayDoc:
    docs = load_yaml_docs(path)
    if not docs:
        raise ValueError(f"no overlay document found at {path}")
    raw, source = docs[0]
    if raw.get("schema") not in (OVERLAY_SOURCE_SCHEMA_VERSION, OVERLAY_COMPILED_SCHEMA_VERSION):
        raise ValueError(f"{source}: unexpected overlay schema {raw.get('schema')!r}")
    return OverlayDoc.from_dict(raw)


def load_overlay_docs(path: str | Path) -> List[OverlayDoc]:
    out: List[OverlayDoc] = []
    for raw, source in load_yaml_docs(path):
        if raw.get("schema") not in (OVERLAY_SOURCE_SCHEMA_VERSION, OVERLAY_COMPILED_SCHEMA_VERSION):
            raise ValueError(f"{source}: unexpected overlay schema {raw.get('schema')!r}")
        out.append(OverlayDoc.from_dict(raw))
    return out


def load_stages(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load and lightly validate ``rules/stages.yaml``."""
    if path is None:
        here = Path(__file__).resolve()
        for parent in here.parents:
            cand = parent / "rules" / "stages.yaml"
            if cand.is_file():
                path = cand
                break
    if path is None:
        raise FileNotFoundError("rules/stages.yaml not found")
    docs = load_yaml_docs(path)
    if not docs:
        raise ValueError(f"no stages document at {path}")
    raw, source = docs[0]
    if raw.get("schema") != STAGES_SCHEMA_VERSION:
        raise ValueError(f"{source}: unexpected stages schema {raw.get('schema')!r}")
    if str(raw.get("rule_set_version")) != RULE_SET_VERSION:
        raise ValueError(
            f"{source}: rule_set_version {raw.get('rule_set_version')!r} != {RULE_SET_VERSION!r}"
        )
    raw = dict(raw)
    raw.setdefault("exclusive_groups", {})
    raw.setdefault("kernel_defaults", {"on_stop": [], "on_start": []})
    return raw


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _expand_fixture_block(
    raw: Dict[str, Any],
    *,
    source: str,
    default_rule_id: Optional[str] = None,
    default_id: Optional[str] = None,
) -> List[FixtureDoc]:
    out: List[FixtureDoc] = []
    rule_id = raw.get("rule_id") or default_rule_id or raw.get("id") or ""
    base_id = raw.get("id") or default_id or str(rule_id)
    explicit_schema = raw.get("schema")
    if explicit_schema == FIXTURE_SCHEMA_VERSION and ("locator" in raw or "expect" in raw):
        out.append(
            FixtureDoc.from_dict(
                raw,
                default_rule_id=default_rule_id,
                default_id=default_id,
                source_path=source,
            )
        )
        return out
    # Block of positive/negative fixtures (sidecar or inline).
    if "positive" in raw or "negative" in raw:
        for side in ("positive", "negative"):
            entries = raw.get(side) or []
            if not isinstance(entries, list):
                continue
            for i, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    continue
                fid = entry.get("id") or f"{rule_id}.{side}.{i}"
                out.append(
                    FixtureDoc.from_dict(
                        entry,
                        default_rule_id=rule_id or default_rule_id,
                        default_id=fid,
                        source_path=source,
                    )
                )
        return out
    if isinstance(raw.get("fixtures"), dict):
        inner = dict(raw["fixtures"])
        inner.setdefault("rule_id", rule_id)
        inner.setdefault("id", base_id)
        return _expand_fixture_block(
            inner,
            source=source,
            default_rule_id=rule_id or default_rule_id,
            default_id=base_id,
        )
    # Single flat fixture document.
    if "sura" in raw or "locator" in raw or "expect" in raw or "text" in raw:
        out.append(
            FixtureDoc.from_dict(
                raw,
                default_rule_id=rule_id or default_rule_id,
                default_id=base_id,
                source_path=source,
            )
        )
    return out


def load_fixtures(path: str | Path) -> List[FixtureDoc]:
    """Load fixture documents (nested, flat, inline-style blocks or sidecars)."""
    docs: List[FixtureDoc] = []
    for raw, source in load_yaml_docs(path):
        docs.extend(_expand_fixture_block(raw, source=str(source)))
    return docs


def fixtures_from_rule_docs(rule_docs: Sequence[RuleDoc]) -> List[FixtureDoc]:
    """Expand inline ``fixtures: {positive, negative}`` blocks on rule docs."""
    out: List[FixtureDoc] = []
    for rd in rule_docs:
        if not isinstance(rd.fixtures, dict):
            continue
        source = rd.source_path or f"#rules#{rd.id}"
        block = dict(rd.fixtures)
        block.setdefault("rule_id", rd.id)
        block.setdefault("id", rd.id)
        out.extend(_expand_fixture_block(block, source=source))
    return out


# ---------------------------------------------------------------------------
# Compiled rulepack (runtime)
# ---------------------------------------------------------------------------
def _compiled_rulepack_path(data_dir: Optional[str | Path] = None) -> Path:
    candidates: List[Path] = []
    if data_dir is not None:
        root = Path(data_dir)
        candidates.append(root / "engine" / "rulepack.json.gz")
        candidates.append(root / "rulepack.json.gz")
    pkg_data = Path(__file__).resolve().parents[1] / "data"
    candidates.append(pkg_data / "engine" / "rulepack.json.gz")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "compiled v3 rulepack not found; looked in: "
        + ", ".join(str(c) for c in candidates)
    )


@lru_cache(maxsize=8)
def _load_rulepack_cached(path_str: str, mtime_ns: int, size: int) -> CompiledRulePack:
    with gzip.open(path_str, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    return CompiledRulePack.from_dict(data)


def load_compiled_rulepack(data_dir: Optional[str | Path] = None) -> CompiledRulePack:
    path = _compiled_rulepack_path(data_dir)
    st = path.stat()
    return _load_rulepack_cached(str(path), st.st_mtime_ns, st.st_size)


# ---------------------------------------------------------------------------
# Safe directory loaders (build convenience: missing dir -> empty list)
# ---------------------------------------------------------------------------
def _safe_dir(path: str | Path, fn):
    p = Path(path)
    if not p.exists():
        return []
    return fn(p)


def load_rule_docs_safe(path: str | Path) -> List[RuleDoc]:
    return _safe_dir(path, load_rule_docs)


def load_profile_docs_safe(path: str | Path) -> List[ProfileDoc]:
    return _safe_dir(path, load_profile_docs)


def load_table_docs_safe(path: str | Path) -> List[TableDoc]:
    return _safe_dir(path, load_table_docs)


def load_overlay_docs_safe(path: str | Path) -> List[OverlayDoc]:
    return _safe_dir(path, load_overlay_docs)


def load_fixture_docs_safe(path: str | Path) -> List[FixtureDoc]:
    return _safe_dir(path, load_fixtures)


__all__ = [
    "load_yaml_docs",
    "load_rule_docs",
    "load_profile_doc",
    "load_profile_docs",
    "load_table_doc",
    "load_table_docs",
    "load_overlay_doc",
    "load_overlay_docs",
    "load_stages",
    "load_fixtures",
    "fixtures_from_rule_docs",
    "load_compiled_rulepack",
    "load_rule_docs_safe",
    "load_profile_docs_safe",
    "load_table_docs_safe",
    "load_overlay_docs_safe",
    "load_fixture_docs_safe",
]
