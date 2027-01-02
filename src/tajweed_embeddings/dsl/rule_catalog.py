"""Rule catalog loading/validation and metadata-key policy."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .effects import GLOBAL_METADATA_KEYS, METADATA_KEY_TYPES
from .models import RuleDoc
from .schema import RULE_SET_VERSION

VECTOR_RULES: Tuple[str, ...] = (
    "ghunnah", "ghunnah_tafkheem", "hamzat_wasl", "idghaam_ghunnah",
    "idghaam_mutajanisayn", "idghaam_mutaqaribayn", "idghaam_no_ghunnah",
    "idghaam_shafawi", "ikhfa", "ikhfa_shafawi", "imala", "iqlab", "ishmam",
    "lam_shamsiyyah", "madd_2", "madd_246", "madd_6", "madd_munfasil",
    "madd_muttasil", "optional_seen", "qalqalah", "silent", "tas_heel",
    "madd_badal", "silat_mim_jam", "naql", "hamza_ibdal", "idghaam_kabeer",
    "taqlil", "lam_taghliz", "sakt", "ha_kinaya_sukun", "idkhal",
    "ha_kinaya_damma",
)


def _entry_from_any(rule: str, index: int, raw: Any, directions: Mapping[str, str]) -> Dict[str, Any]:
    if isinstance(raw, Mapping):
        allowed = raw.get("allowed_metadata_keys")
        if allowed is None:
            allowed = raw.get("metadata_keys")
        if allowed is None:
            allowed = list(GLOBAL_METADATA_KEYS)
        emitted_by = raw.get("emitted_by") or raw.get("emitted_rules") or []
        return {
            "rule": rule,
            "index": int(raw.get("index", index)),
            "category": str(raw.get("category", "")),
            "description": str(raw.get("description", directions.get(rule, ""))),
            "allowed_metadata_keys": [str(k) for k in allowed],
            "emitted_by": [str(x) for x in emitted_by],
            "never_emitted_by_design": bool(raw.get("never_emitted_by_design", False)),
            "metadata_key_types": dict(raw.get("metadata_key_types") or {}),
        }
    return {
        "rule": rule,
        "index": index,
        "category": "",
        "description": directions.get(rule, ""),
        "allowed_metadata_keys": list(GLOBAL_METADATA_KEYS),
        "emitted_by": [],
        "never_emitted_by_design": False,
        "metadata_key_types": {},
    }


def default_catalog() -> Dict[str, Any]:
    from ..kernel.catalog import RULE_CATALOG_DIRECTIONS

    rules = {
        rule: _entry_from_any(rule, i, {}, RULE_CATALOG_DIRECTIONS)
        for i, rule in enumerate(VECTOR_RULES)
    }
    return {
        "schema": "tajweed-catalog/1",
        "rule_set_version": RULE_SET_VERSION,
        "metadata_keys": list(GLOBAL_METADATA_KEYS),
        "metadata_key_types": dict(METADATA_KEY_TYPES),
        "rules": rules,
    }


def _normalize_catalog(raw: Mapping[str, Any]) -> Dict[str, Any]:
    from ..kernel.catalog import RULE_CATALOG_DIRECTIONS

    base = default_catalog()
    rules_raw = raw.get("rules")
    if isinstance(rules_raw, Mapping):
        for rule, entry in rules_raw.items():
            if rule in base["rules"]:
                merged = dict(base["rules"][rule])
                if isinstance(entry, Mapping):
                    merged.update(
                        {
                            "category": str(entry.get("category", merged["category"])),
                            "description": str(entry.get("description", merged["description"])),
                            "allowed_metadata_keys": [
                                str(k)
                                for k in (
                                    entry.get("allowed_metadata_keys")
                                    or entry.get("metadata_keys")
                                    or merged["allowed_metadata_keys"]
                                )
                            ],
                            "emitted_by": [
                                str(x) for x in (entry.get("emitted_by") or entry.get("emitted_rules") or merged["emitted_by"])
                            ],
                            "never_emitted_by_design": bool(
                                entry.get("never_emitted_by_design", merged["never_emitted_by_design"])
                            ),
                            "metadata_key_types": dict(
                                entry.get("metadata_key_types") or merged.get("metadata_key_types") or {}
                            ),
                        }
                    )
                base["rules"][rule] = merged
    elif isinstance(rules_raw, list):
        for i, entry in enumerate(rules_raw):
            if isinstance(entry, Mapping):
                rule = entry.get("rule") or entry.get("name") or entry.get("id")
                if rule in base["rules"]:
                    base["rules"][rule] = _entry_from_any(rule, i, entry, RULE_CATALOG_DIRECTIONS)
    global_keys = raw.get("metadata_keys")
    if isinstance(global_keys, list):
        base["metadata_keys"] = [str(k) for k in global_keys]
    key_types = raw.get("metadata_key_types")
    if isinstance(key_types, Mapping):
        base["metadata_key_types"].update(key_types)
    return base


def load_catalog(rules_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load ``rules/catalog.yaml`` if present, else return the built-in catalog."""
    candidates: List[Path] = []
    if rules_dir is not None:
        root = Path(rules_dir)
        candidates.extend([root / "catalog.yaml", root / "rules" / "catalog.yaml"])
    else:
        here = Path(__file__).resolve()
        for parent in here.parents:
            cand = parent / "rules" / "catalog.yaml"
            if cand.is_file():
                candidates.append(cand)
                break
    for path in candidates:
        if path.is_file():
            try:
                from .loader import _yaml_module

                yaml = _yaml_module()
                with path.open("r", encoding="utf-8") as fh:
                    raw = yaml.safe_load(fh)
                if isinstance(raw, Mapping):
                    return _normalize_catalog(raw)
            except Exception:
                continue
    return default_catalog()


def allowed_metadata_keys(catalog: Mapping[str, Any], rule: Optional[str]) -> Tuple[str, ...]:
    if not catalog:
        return GLOBAL_METADATA_KEYS
    rules = catalog.get("rules") or {}
    entry = rules.get(rule) if isinstance(rules, Mapping) else None
    if isinstance(entry, Mapping):
        keys = entry.get("allowed_metadata_keys")
        if keys is not None:
            return tuple(str(k) for k in keys)
    global_keys = catalog.get("metadata_keys")
    if isinstance(global_keys, list):
        return tuple(str(k) for k in global_keys)
    return GLOBAL_METADATA_KEYS


def metadata_key_types(catalog: Mapping[str, Any]) -> Dict[str, Any]:
    types = dict(METADATA_KEY_TYPES)
    if catalog and isinstance(catalog.get("metadata_key_types"), Mapping):
        types.update(catalog["metadata_key_types"])
    return types


__all__ = [
    "VECTOR_RULES",
    "default_catalog",
    "load_catalog",
    "allowed_metadata_keys",
    "metadata_key_types",
]
