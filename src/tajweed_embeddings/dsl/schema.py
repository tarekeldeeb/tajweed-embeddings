"""Schema version constants, JSON schema loader and a small draft-07 validator.

Runtime code never needs PyYAML or third-party JSON-schema packages: schemas
are plain JSON under ``rules/schema/`` and are validated with the lightweight
validator implemented here.  Schemas are build/dev-time artefacts; the compiled
runtime documents live in ``data/engine/``.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

# ---------------------------------------------------------------------------
# Version axes (architecture §1.2)
# ---------------------------------------------------------------------------
PACKAGE_VERSION = "3.0.0"
ENGINE_VERSION = "3.0.0"
RULE_SET_VERSION = "3.0.0"
PROFILE_VERSION = 2

SCHEMA_VERSION = "tajweed-rule/1"
STAGES_SCHEMA_VERSION = "tajweed-stages/1"
PROFILE_SCHEMA_VERSION = "tajweed-profile/1"
PROFILE_COMPILED_SCHEMA_VERSION = "tajweed-profile-compiled/1"
TABLE_SCHEMA_VERSION = "tajweed-table/1"
FIXTURE_SCHEMA_VERSION = "tajweed-fixture/1"
OVERLAY_SOURCE_SCHEMA_VERSION = "tajweed-overlay-source/1"
OVERLAY_COMPILED_SCHEMA_VERSION = "tajweed-v3-overlay-1"
RULEPACK_SCHEMA_VERSION = "tajweed-rulepack/1"
PACK_SCHEMA_VERSION = "tajweed-v3-pack-1"
HINTS_SCHEMA_VERSION = "tajweed-v3-hints-1"
HINTS_VERSION = "v3-hints-1"
NORMALIZATION_VERSION = "v3-norm-1"
TRACE_SCHEMA_VERSION = "tajweed-trace/1"
ENGINE_INFO_SCHEMA_VERSION = "tajweed-engine-info/1"
MANIFEST_SCHEMA_VERSION = "tajweed-v3-manifest-1"

LAYOUT_VERSION_V3 = "riwayat-v3-97"

# Map published schema ids to schema file names.
SCHEMA_FILES: Dict[str, str] = {
    SCHEMA_VERSION: "rule.schema.json",
    STAGES_SCHEMA_VERSION: "stages.schema.json",
    PROFILE_SCHEMA_VERSION: "profile.schema.json",
    PROFILE_COMPILED_SCHEMA_VERSION: "profile-compiled.schema.json",
    TABLE_SCHEMA_VERSION: "table.schema.json",
    FIXTURE_SCHEMA_VERSION: "fixture.schema.json",
    OVERLAY_SOURCE_SCHEMA_VERSION: "overlay.schema.json",
    OVERLAY_COMPILED_SCHEMA_VERSION: "overlay.schema.json",
    RULEPACK_SCHEMA_VERSION: "rulepack.schema.json",
    PACK_SCHEMA_VERSION: "pack.schema.json",
    HINTS_SCHEMA_VERSION: "hints.schema.json",
    TRACE_SCHEMA_VERSION: "trace.schema.json",
    ENGINE_INFO_SCHEMA_VERSION: "engine-info.schema.json",
    MANIFEST_SCHEMA_VERSION: "manifest.schema.json",
}


def _schema_roots() -> List[Path]:
    roots: List[Path] = []
    env = os.environ.get("TAJWEED_SCHEMA_DIR")
    if env:
        roots.append(Path(env).expanduser())
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "rules" / "schema"
        if cand.is_dir():
            roots.append(cand)
            break
    roots.append(here.parents[3] / "rules" / "schema")
    return roots


def schema_dir() -> Optional[Path]:
    for root in _schema_roots():
        if root.is_dir():
            return root
    return None


@lru_cache(maxsize=1)
def load_schemas() -> Dict[str, dict]:
    """Load every schema JSON document; return mapping name -> schema.

    Keys include the file stem (``rule``), file name (``rule.schema.json``)
    and published ``$id`` (``tajweed-rule/1``).
    """
    out: Dict[str, dict] = {}
    root = schema_dir()
    if root is None:
        return out
    for path in sorted(root.glob("*.schema.json")):
        with path.open("r", encoding="utf-8") as fh:
            schema = json.load(fh)
        out[path.name] = schema
        stem = path.name[: -len(".schema.json")]
        out[stem] = schema
        sid = schema.get("$id")
        if sid:
            out[str(sid)] = schema
    return out


# ---------------------------------------------------------------------------
# Lightweight JSON Schema (draft-07 subset) validator
# ---------------------------------------------------------------------------
_TYPES = {
    "object": lambda v: isinstance(v, Mapping),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def _type_ok(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_type_ok(value, t) for t in expected)
    fn = _TYPES.get(expected)
    if fn is None:
        return True
    return bool(fn(value))


def _validate_node(value: Any, schema: Mapping[str, Any], path: str, errors: List[str]) -> None:
    if not isinstance(schema, Mapping):
        return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema:
        if value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")
    if "type" in schema and not _type_ok(value, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']!r}, got {type(value).__name__}")
        # Continue only for structural checks that make sense for the value.
        if not isinstance(value, (Mapping, list)):
            return
    if isinstance(value, str):
        pat = schema.get("pattern")
        if pat and not re.search(pat, value):
            errors.append(f"{path}: string {value!r} does not match pattern {pat!r}")
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, Mapping):
        for req in schema.get("required", []) or []:
            if req not in value:
                errors.append(f"{path}: missing required property {req!r}")
        props = schema.get("properties") or {}
        for key, sub in props.items():
            if key in value:
                _validate_node(value[key], sub, f"{path}.{key}", errors)
        addl = schema.get("additionalProperties", True)
        if addl is not True:
            for key in value:
                if key in props:
                    continue
                if addl is False:
                    errors.append(f"{path}: additional property {key!r} is not allowed")
                elif isinstance(addl, Mapping):
                    _validate_node(value[key], addl, f"{path}.{key}", errors)
    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, Mapping):
            for i, item in enumerate(value):
                _validate_node(item, items, f"{path}[{i}]", errors)
        elif isinstance(items, list):
            for i, item in enumerate(value):
                if i < len(items):
                    _validate_node(item, items[i], f"{path}[{i}]", errors)
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: array shorter than minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: array longer than maxItems {schema['maxItems']}")
    for sub in schema.get("allOf", []) or []:
        _validate_node(value, sub, path, errors)
    if "anyOf" in schema:
        if not any(not _collect_errors(value, s, path) for s in schema["anyOf"]):
            errors.append(f"{path}: value does not match anyOf")
    if "oneOf" in schema:
        matches = sum(1 for s in schema["oneOf"] if not _collect_errors(value, s, path))
        if matches != 1:
            errors.append(f"{path}: value matches {matches} oneOf branches (expected 1)")
    if "not" in schema:
        if not _collect_errors(value, schema["not"], path):
            errors.append(f"{path}: value matches forbidden 'not' schema")


def _collect_errors(value: Any, schema: Mapping[str, Any], path: str) -> List[str]:
    errs: List[str] = []
    _validate_node(value, schema, path, errs)
    return errs


def validate_document(doc: Any, schema_name: str) -> List[str]:
    """Validate ``doc`` against a named schema; return a list of error strings.

    ``schema_name`` accepts the published schema id (``tajweed-rule/1``), the
    file stem (``rule``) or the file name (``rule.schema.json``).
    """
    schemas = load_schemas()
    schema = schemas.get(schema_name)
    if schema is None and isinstance(doc, Mapping):
        sid = doc.get("schema")
        if sid and sid in schemas:
            schema = schemas[sid]
    if schema is None:
        return [f"unknown schema {schema_name!r} (no rules/schema loaded)"]
    return _collect_errors(doc, schema, "$")


__all__ = [
    "PACKAGE_VERSION", "ENGINE_VERSION", "RULE_SET_VERSION", "PROFILE_VERSION",
    "SCHEMA_VERSION", "STAGES_SCHEMA_VERSION", "PROFILE_SCHEMA_VERSION",
    "PROFILE_COMPILED_SCHEMA_VERSION", "TABLE_SCHEMA_VERSION",
    "FIXTURE_SCHEMA_VERSION", "OVERLAY_SOURCE_SCHEMA_VERSION",
    "OVERLAY_COMPILED_SCHEMA_VERSION", "RULEPACK_SCHEMA_VERSION",
    "PACK_SCHEMA_VERSION", "HINTS_SCHEMA_VERSION", "HINTS_VERSION",
    "NORMALIZATION_VERSION", "TRACE_SCHEMA_VERSION",
    "ENGINE_INFO_SCHEMA_VERSION", "MANIFEST_SCHEMA_VERSION",
    "LAYOUT_VERSION_V3", "SCHEMA_FILES", "schema_dir", "load_schemas",
    "validate_document",
]
