"""Rule catalog helpers over the compiled rulepack."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .layout import EXTENDED_RULE_NAMES
from .types import RuleCatalogEntry

# One-line semantic direction per vector rule (used for default catalogs and
# CLI/docs rendering).
RULE_CATALOG_DIRECTIONS: Dict[str, str] = {
    "ghunnah": "Ghunnah (nasalization) on shadda nūn/mīm",
    "ghunnah_tafkheem": "Heavy ghunnah (heavy ikhfāʾ / shadda before heavy letters)",
    "hamzat_wasl": "Hamzat waṣl flag on ٱ",
    "idghaam_ghunnah": "Idghām with ghunnah (nūn sākinah/tanwīn before يرملون)",
    "idghaam_mutajanisayn": "Idghām mutajānisayn (same-articulation pairs)",
    "idghaam_mutaqaribayn": "Idghām mutaqāribayn (near-articulation pairs)",
    "idghaam_no_ghunnah": "Idghām without ghunnah (ل ر and pair table)",
    "idghaam_shafawi": "Idghām shafawī (mīm sākinah before mīm)",
    "ikhfa": "Ikhfāʾ (nūn sākinah/tanwīn before ikhfāʾ letters)",
    "ikhfa_shafawi": "Ikhfāʾ shafawī (mīm sākinah before bāʾ)",
    "imala": "Imāla (major/minor vowel inclination)",
    "iqlab": "Iqlāb (nūn sākinah/tanwīn before bāʾ)",
    "ishmam": "Ishmām (lip rounding / word-specific ishmām)",
    "lam_shamsiyyah": "Lām shamsiyyah (assimilated lām of ال)",
    "madd_2": "Natural madd (2 counts)",
    "madd_246": "Madd ʿāriḍ / līn stop counts (2/4/6, stop-only)",
    "madd_6": "Obligatory madd (6 counts: lāzim, muqattaat, farq)",
    "madd_munfasil": "Madd munfaṣil (separated madd before hamza)",
    "madd_muttasil": "Madd muttaṣil (connected madd before hamza)",
    "optional_seen": "Optional small-seen reading",
    "qalqalah": "Qalqalah on sākin ق ط ب ج د",
    "silent": "Silent letters/seats (bare long vowel, tanwīn seat, silent circle)",
    "tas_heel": "Tashīl (two-hamza facilitation)",
    "madd_badal": "Madd badal (hamza + long vowel)",
    "silat_mim_jam": "Ṣilat mīm al-jamʿ",
    "naql": "Naql (transfer of hamza vowel to preceding sākin)",
    "hamza_ibdal": "Hamza ibdāl (hamza replacement)",
    "idghaam_kabeer": "Idghām kabīr (general/whitelist)",
    "taqlil": "Taqlīl (minor vowel inclination)",
    "lam_taghliz": "Lām taghlīẓ (Warsh)",
    "sakt": "Sakt (brief pause)",
    "ha_kinaya_sukun": "Hāʾ kināya sukūn",
    "idkhal": "Idkhāl (two-hamza insertion)",
    "ha_kinaya_damma": "Hāʾ kināya ḍamma",
}


def vector_rule_names() -> Tuple[str, ...]:
    """The 34 vector rule names in layout order."""
    return EXTENDED_RULE_NAMES


def rule_catalog(rulepack=None, data_dir=None) -> List[RuleCatalogEntry]:
    """Return catalog entries for the 34 vector rules.

    Reads the compiled rulepack (``data/engine/rulepack.json.gz``) when available;
    falls back to built-in entries describing the layout names.
    """
    pack = rulepack
    if pack is None:
        try:
            from ..dsl.loader import load_compiled_rulepack

            pack = load_compiled_rulepack(data_dir=data_dir)
        except Exception:
            pack = None
    catalog = {}
    if pack is not None:
        catalog = getattr(pack, "catalog", None) or {}
    rules = catalog.get("rules", catalog) if isinstance(catalog, dict) else {}
    out: List[RuleCatalogEntry] = []
    for i, rule in enumerate(EXTENDED_RULE_NAMES):
        entry_raw = {}
        if isinstance(rules, dict):
            entry_raw = rules.get(rule) or {}
        elif isinstance(rules, list):
            for r in rules:
                if isinstance(r, dict) and r.get("rule") == rule:
                    entry_raw = r
                    break
        if isinstance(entry_raw, dict):
            entry_raw = dict(entry_raw)
            entry_raw.setdefault("rule", rule)
            entry_raw.setdefault("index", i)
            entry_raw.setdefault("description", RULE_CATALOG_DIRECTIONS.get(rule, ""))
            out.append(RuleCatalogEntry.from_dict(entry_raw))
        else:
            out.append(
                RuleCatalogEntry(
                    rule=rule,
                    index=i,
                    category="",
                    description=RULE_CATALOG_DIRECTIONS.get(rule, ""),
                )
            )
    return out


__all__ = ["RULE_CATALOG_DIRECTIONS", "vector_rule_names", "rule_catalog"]
