"""Tajweed embedding module for Quranic text."""
# pylint: disable=too-many-instance-attributes,too-many-statements,too-many-branches,too-many-locals,duplicate-code

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tajweed_embeddings.util.normalization import normalize_superscript_alef

from .embedding import TajweedEmbedding
from .harakat_embedder import HarakatEmbedder
from .labels_ar import (
    haraka_label,
    long_label,
    pause_label,
    rule_label,
    sifat_label,
)
from .letters_embedder import LettersEmbedder
from .secondary_embedder import SecondaryPhonemeEmbedder
from .sifat_embedder import SifatEmbedder
from .sifat_editor import SifatEditor
from .tajweed_rules_embedder import TajweedRulesEmbedder

# Eagerly load the v3 DSL/kernel stack at module import time so constructing
# the first TajweedEmbedder instance does not pay lazy-import latency.
from ..dsl import evaluator as _v3_dsl_evaluator  # noqa: E402,F401
from ..dsl import schema as _v3_dsl_schema  # noqa: E402,F401
from ..kernel import effective as _v3_kernel_effective  # noqa: E402,F401
from ..kernel import encoding as _v3_kernel_encoding  # noqa: E402,F401
from ..kernel import layout as _v3_kernel_layout  # noqa: E402,F401
from ..kernel import store as _v3_kernel_store  # noqa: E402,F401
from ..kernel import types as _v3_kernel_types  # noqa: E402,F401
from ..kernel import sifat as _v3_kernel_sifat  # noqa: E402,F401
from ..kernel import secondary as _v3_kernel_secondary  # noqa: E402,F401
from ..riwayat import get_riwayah_info as _get_riwayah_info  # noqa: E402,F401


def _warm_v3_package_caches() -> None:
    """Populate process-level compiled-data caches at import time.

    Keeps first-instance construction fast (no gzip/JSON parsing on the
    constructor hot path); failures are ignored for data-less environments.
    """
    try:
        _store = _v3_kernel_store.V3Store()
        if _store.v3_available():
            _store.manifest_or_empty()
            _store.rulepack()
            _store.profiles_doc()
            _store.tables()
            _store.sifat()
    except Exception:
        pass


_warm_v3_package_caches()


@dataclass
class TajweedEmbedder:
    """
    Tajwīd-aware text embedder for Qur'ān Uthmānī script.

    Supports all 20 canonical riwayat of the 10 qira'at: 8 full Uthmani text
    packs (hafs legacy + 7 extended) and 12 rule-profile/farsh-overlay
    riwayat (not 20 full texts). Hafs (default) output is bit-identical to
    v2.2.1: 86 dimensions, 23 rules, ``hafs-legacy-1`` layout.

    Data files (offline, package data or ``data_dir`` override):
      - sifat.json           : per-letter ṣifāt
      - quran.json or hafs/quran.json.gz   : Hafs base text
      - tajweed.rules.json or hafs/tajweed.rules.json.gz : Hafs spans
      - riwayat/...          : profiles, packs, overlays, manifest
    """

    # Bump whenever generated rule data changes so stale generated rule files
    # are rebuilt. "wasl-1": spans labeled in continuous recitation across
    # āyah boundaries (no stop forced at āyah ends). "wasl-2": silent tanwīn
    # seats, trigger-letter filters, muttaṣil relabeling. "wasl-3": natural
    # madd (madd_2) on the second lām of لفظ الجلالة. "wasl-4": natural madd
    # (madd_2) on the muqatta'at letters ح ي ط ه ر.
    RULES_DATA_VERSION = "wasl-4"

    # ------------------------------------------------------------------
    # CONSTRUCTOR & DATA LOADING
    # ------------------------------------------------------------------
    def __init__(
        self,
        riwayah: str = "hafs",
        data_dir: Optional[str | Path] = None,
        *,
        trace: bool = False,
    ):
        from tajweed_embeddings.riwayat.registry import resolve_riwayah

        self.riwayah = resolve_riwayah(riwayah)
        self._data_dir_override = Path(data_dir) if data_dir is not None else None
        self._quran_cache: Optional[dict] = None
        self._store = None
        self._profile = None
        self._engine = None
        self._v3_active = False
        self._v3 = None
        self._trace_default = trace
        self.last_trace = None
        self._engine_info_dict: Dict[str, Any] = {}
        from tajweed_embeddings.dsl.schema import RULE_SET_VERSION

        self.rule_set_version = RULE_SET_VERSION

        # v3 unified path for all 20 riwayat.
        if not self._init_v3():
            raise RuntimeError(
                "Compiled v3 engine data is missing; build it with "
                "scripts/build_rulepack.py"
            )

    @property
    def quran(self) -> dict:
        if self._quran_cache is None:
            self._quran_cache = self._v3["store"].all_text(self.riwayah)
        return self._quran_cache

    @quran.setter
    def quran(self, value: dict) -> None:
        self._quran_cache = value

    # ------------------------------------------------------------------
    # INTERNAL HELPERS
    # ------------------------------------------------------------------
    def _load_json(self, name: str):
        """Load JSON from the data root (plain or compressed Hafs pack)."""
        from tajweed_embeddings.riwayat.data import (
            load_hafs_data,
            load_sifat,
        )

        if name == "sifat.json":
            return load_sifat(self._data_dir_override)
        if name == "quran.json":
            return load_hafs_data(self._data_dir_override)[0]
        if name == "tajweed.rules.json":
            return load_hafs_data(self._data_dir_override)[1]
        if name == "tajweed.rules.version":
            return load_hafs_data(self._data_dir_override)[2]
        path = self._data_dir() / name
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _json_type_matches(path: Path, expected_type: type) -> bool:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return isinstance(data, expected_type)
        except Exception:  # pylint: disable=broad-exception-caught
            return False

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Apply shared Quran text normalizations."""
        return normalize_superscript_alef(text or "")

    def _normalize_for_match(self, text: str) -> str:
        """Normalize text for substring matching (ignore tashkeel)."""
        text = self._normalize_text(text).replace("آ", "آ")
        text = text.replace("ٱ", "ا")
        return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")

    def _raw_to_filtered_map(self, chars: List[str]) -> Tuple[List[int], int]:
        """Map raw indices to filtered letter indices for a normalized char list."""
        filtered_len = 0
        raw_to_filtered: List[int] = []
        prev_filtered = -1
        for ch in chars:
            norm_ch = self.char_aliases.get(ch, ch)
            if norm_ch == "آ":
                norm_ch = "ا"
            if norm_ch in self.letters:
                raw_to_filtered.append(filtered_len)
                prev_filtered = filtered_len
                filtered_len += 1
            elif (
                norm_ch in self.diacritic_chars
                or norm_ch in self.marker_chars
                or norm_ch in self.pause_chars
            ):
                raw_to_filtered.append(prev_filtered)
            else:
                raw_to_filtered.append(-1)
                prev_filtered = -1
        return raw_to_filtered, filtered_len

    def _compact_for_match(
        self, chars: List[str], strip_diacritics: bool
    ) -> Tuple[str, List[int]]:
        """Return compacted text and a mapping to raw indices for matching."""
        compact: List[str] = []
        mapping: List[int] = []
        for idx, ch in enumerate(chars):
            if ch.isspace() or ch == "ـ" or ch in self.pause_chars:
                continue
            norm_ch = self.char_aliases.get(ch, ch)
            if strip_diacritics and (
                unicodedata.category(ch) == "Mn"
                or unicodedata.category(norm_ch) == "Mn"
                or ch in self.diacritic_chars
                or norm_ch in self.diacritic_chars
            ):
                continue
            if norm_ch == "ٱ":
                norm_ch = "ا"
            compact.append(norm_ch)
            mapping.append(idx)
        return "".join(compact), mapping

    # ------------------------------------------------------------------
    # HARAKA HELPERS
    # ------------------------------------------------------------------
    def _decode_haraka(self, vec: np.ndarray) -> Tuple[Optional[str], bool]:
        """Return (base, has_shadda) from an embedding haraka slice."""
        slice_start = self.idx_haraka_start
        slice_end = slice_start + self.n_harakat
        h_slice = vec[slice_start:slice_end]
        if h_slice.size != self.n_harakat or np.max(h_slice) <= 0:
            return None, False

        idx = int(np.argmax(h_slice))
        state = self.index_to_haraka_state.get(idx)
        if not state:
            return None, False
        if state.endswith("_shadda"):
            return state.replace("_shadda", ""), True
        if state == "sukun":
            return "sukun", False
        return state, False

    def _encode_pause_bits(self, category: int) -> np.ndarray:
        """Backwards-compatible wrapper for pause encoding."""
        return self.tajweed_rules.encode_pause_bits(category)

    def _pause_vector(self, ch: str) -> np.ndarray:
        """Backwards-compatible wrapper for pause vector."""
        return self.tajweed_rules.pause_vector(ch)

    # ------------------------------------------------------------------
    # TEXT RETRIEVAL (SURA / AYAH / SUBTEXT)
    # ------------------------------------------------------------------
    def get_text(
        self,
        sura,
        ayah: Optional[int] = None,
        subtext: Optional[str] = None,
    ) -> str:
        """
        - If subtext is not None → return subtext as-is (no Quran lookup)
        - Else if ayah is not None → return that āyah from quran.json
        - Else → return full sūrah text (all āyāt concatenated)
        """
        sura_str = str(sura)
        ayah_str = str(ayah) if ayah is not None else None

        if subtext is not None:
            if "ٓ" in subtext:
                return subtext
            return self._normalize_text(subtext)

        q = self.quran
        if sura_str not in q:
            raise ValueError(f"Sura {sura_str} not found in quran.json")
        if ayah_str is not None:
            if ayah_str not in q[sura_str]:
                raise ValueError(f"Ayah {sura_str}:{ayah_str} not found in quran.json")
            return q[sura_str][ayah_str]
        ayat_map = q[sura_str]
        ordered_texts = [ayat_map[k] for k in sorted(ayat_map.keys(), key=int)]
        return "".join(ordered_texts)

    # ------------------------------------------------------------------
    # RIWAYAH PUBLIC HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def available_riwayat() -> List[str]:
        from tajweed_embeddings.riwayat.registry import available_riwayat

        return available_riwayat()

    def madd_count(self, rule: str, wajh: Optional[int] = None) -> int:
        """Return the default (or validated) madd count for a madd rule."""
        key_map = {
            "madd_munfasil": "madd_munfasil",
            "madd_muttasil": "madd_muttasil",
            "madd_badal": "madd_badal",
            "madd_6": "madd_6",
            "madd_246": "madd_246",
            "silat": "silat",
            "silat_mim_jam": "silat",
        }
        if rule not in key_map:
            raise ValueError(f"Unknown madd rule: {rule!r}")
        policy = self.madd_policy.get(key_map[rule])
        if not policy:
            raise ValueError(f"No madd policy for rule {rule!r}")
        counts = list(policy.get("counts", []))
        if wajh is not None:
            if int(wajh) not in counts:
                raise ValueError(
                    f"Invalid wajh {wajh} for {rule}; allowed: {counts}"
                )
            return int(wajh)
        return int(policy["default"])

    def riwayah_ayahs_for_hafs(self, sura, hafs_ayah) -> List[int]:
        """Return local ayah numbers corresponding to a Hafs/Kufi ayah."""
        return self._v3["store"].riwayah_ayahs_for_hafs(self.riwayah, sura, hafs_ayah)

    def hafs_ayahs_for(self, sura, ayah) -> List[int]:
        """Return stored Hafs/Kufi ayah numbers for a local ayah."""
        return self._v3["store"].hafs_ayahs_for(self.riwayah, sura, ayah)

    def optional_faces(self, sura, ayah) -> Dict[int, List[dict]]:
        """Return optional/khulf face entries keyed by filtered letter index."""
        _, rr, _ = self._v3_eval_ayah(sura, ayah)
        return dict(rr.optional_faces)

    def text_to_embedding(
        self,
        sura,
        ayah: Optional[int] = None,
        subtext: Optional[str] = None,
        count: int = 1,
        *,
        trace: Any = None,
    ) -> TajweedEmbedding:
        """Create tajwīd embeddings for a full sūrah, āyah, custom subtext, or count."""
        if count <= 0:
            raise ValueError("count must be a positive integer")
        return self._text_to_embedding_v3(sura, ayah, subtext, count, trace=trace)

    # ------------------------------------------------------------------
    # v3 UNIFIED PATH (all 20 riwayat)
    # ------------------------------------------------------------------
    def _make_v3_sifat_engine(self, tables, helpers, profile):
        from ..kernel.sifat import ProfileSifatEngine

        prof_dict = profile.to_dict() if hasattr(profile, "to_dict") else dict(profile or {})
        return ProfileSifatEngine(
            tables,
            helpers,
            profile=prof_dict,
            profile_id=getattr(profile, "id", None),
        )

    def _make_v3_secondary_engine(self, tables, profile, helpers, sifat_engine):
        from ..kernel.secondary import SecondaryEngine

        return SecondaryEngine(
            profile,
            tables,
            self.layout,
            helpers=helpers,
            sifat_engine=sifat_engine,
        )

    def _init_v3(self) -> bool:
        from ..dsl.schema import (
            ENGINE_VERSION,
            HINTS_VERSION,
            NORMALIZATION_VERSION,
            RULE_SET_VERSION,
            SCHEMA_VERSION,
        )
        from ..kernel.encoding import VectorEncoder
        from ..kernel.effective import EffectiveAyahBuilder
        from ..kernel.layout import LAYOUT_V3
        from ..kernel.store import V3Store

        store = V3Store(self._data_dir_override)
        try:
            if not store.v3_available() or not store.has_profile(self.riwayah):
                return False
            rulepack = store.rulepack()
            profile = store.profile(self.riwayah)
            tables = store.tables(self.riwayah)
            sifat = store.sifat()
        except Exception:
            return False

        self.layout = LAYOUT_V3
        self.layout_version = LAYOUT_V3.version
        self.qiraah = (profile.metadata or {}).get("qiraah", self.riwayah)
        self.ayah_numbering = (profile.metadata or {}).get("ayah_numbering", "hafs")
        self.madd_policy = dict(profile.madd_policy or {})
        self.sifat = sifat
        self.pause_chars = set("ۖۗۘۚۛۜۙ")
        self.marker_rule_map = {
            "ۢ": "iqlab",
            "۬": "tas_heel",
            "۪": "imala",
            "۫": "ishmam",
            "ۣ": "optional_seen",
        }
        self.marker_chars = set(self.marker_rule_map.keys())
        self.char_aliases = {"ۨ": "ن", "ۧ": "ۦ", "ۭ": "ۢ"}
        self.haraka_helper = HarakatEmbedder()
        diacritic_like = self.haraka_helper.diacritic_chars | self.marker_chars
        self.letters_helper = LettersEmbedder(
            self.sifat, self.pause_chars, diacritic_like
        )
        self.sifat_embedder = SifatEmbedder()
        self.isti_la_letters = {
            ch
            for ch, entry in self.sifat.items()
            if isinstance(entry, dict)
            and entry.get("sifat", {}).get("isti'la", 0)
        }
        self.letters = self.letters_helper.letters
        self.letter_to_index = self.letters_helper.letter_to_index
        self.index_to_letter = self.letters_helper.index_to_letter
        self.n_letters = self.letters_helper.n_letters
        self.harakat_states = self.haraka_helper.harakat_states
        self.harakat_state_labels = self.haraka_helper.harakat_state_labels
        self.n_harakat = self.haraka_helper.n_harakat
        self.harakat_vectors = self.haraka_helper.harakat_vectors
        self.index_to_haraka_state = self.haraka_helper.index_to_haraka_state
        self.default_haraka = self.haraka_helper.default_haraka
        self.shadda_char = self.haraka_helper.shadda_char
        self.alt_sukun_char = self.haraka_helper.alt_sukun_char
        self.haraka_base_map = self.haraka_helper.haraka_base_map
        self.diacritic_chars = self.haraka_helper.diacritic_chars
        self.haraka_state_to_chars = self.haraka_helper.haraka_state_to_chars
        self.harakat_chars = self.haraka_helper.harakat_chars
        self.harakat = self.haraka_helper.harakat
        self.long_vowel_defaults = self.haraka_helper.long_vowel_defaults
        self.haraka_symbol = self.haraka_helper.haraka_symbol
        self.n_pause = self.layout.n_pause
        self.pause_default = np.zeros(self.n_pause, dtype=float)
        self.pause_categories = {
            0: "do_not_stop",
            1: "word_boundary_emergency",
            2: "seli",
            3: "jaiz",
            4: "taanoq",
            5: "qeli_or_ayah_end",
            6: "sakta",
            7: "lazem",
        }
        self.pause_category_symbol = {
            0: "-", 1: "!", 2: "↦", 3: "≈", 4: "⋀", 5: "⏹", 6: "˽", 7: "⛔",
        }
        self.pause_char_category = {
            "ۖ": 2, "ۗ": 5, "ۚ": 3, "ۛ": 4, "ۘ": 7, "ۜ": 6, "ۙ": 0,
        }
        self.n_sifat = self.layout.n_sifat
        self.rule_names = list(self.layout.rule_names)
        self.n_rules = self.layout.n_rules
        self.rule_to_index = self.layout.rule_to_index
        self.idx_haraka_start = self.layout.idx_haraka_start
        self.idx_pause_start = self.layout.idx_pause_start
        self.idx_sifat_start = self.layout.idx_sifat_start
        self.idx_rule_start = self.layout.idx_rule_start
        self.embedding_dim = self.layout.embedding_dim
        self.rule_set_version = RULE_SET_VERSION

        helpers = SimpleNamespace(
            letters=self.letters,
            letter_to_index=self.letter_to_index,
            sifat=self.sifat,
            sifat_data=self.sifat,
            haraka_helper=self.haraka_helper,
            sifat_embedder=self.sifat_embedder,
            isti_la_letters=self.isti_la_letters,
            harakat_vectors=self.harakat_vectors,
            harakat_states=self.harakat_states,
            haraka_base_map=self.haraka_base_map,
            harakat=self.harakat,
            long_vowel_defaults=self.long_vowel_defaults,
            decode_haraka=self.haraka_helper.decode_haraka,
            index_to_haraka_state=self.index_to_haraka_state,
            n_harakat=self.n_harakat,
            n_sifat=self.n_sifat,
        )
        sifat_engine = self._make_v3_sifat_engine(tables, helpers, profile)
        secondary_engine = self._make_v3_secondary_engine(
            tables, profile, helpers, sifat_engine
        )

        manifest = store.manifest_or_empty()
        data_sha = str(manifest.get("data_sha256", ""))
        rp_sha = str(rulepack.sha256 or "")
        if not rp_sha:
            try:
                from ..dsl.compiler import rulepack_sha256

                rp_sha = rulepack_sha256(rulepack)
            except Exception:
                rp_sha = ""
        self._engine_info_dict = {
            "engine_version": ENGINE_VERSION,
            "rule_set_version": RULE_SET_VERSION,
            "schema_version": SCHEMA_VERSION,
            "profile_version": int(profile.profile_version),
            "layout_version": LAYOUT_V3.version,
            "profile_id": profile.id,
            "hints_version": HINTS_VERSION,
            "normalization_version": NORMALIZATION_VERSION,
            "rulepack_sha256": rp_sha,
            "data_sha256": data_sha,
        }
        from ..dsl.evaluator import RuleEngine
        from ..kernel.types import EngineInfo

        engine_info_obj = EngineInfo(**self._engine_info_dict)
        builder = EffectiveAyahBuilder(store, profile, tables)
        encoder = VectorEncoder(
            self.layout, helpers, sifat_engine, profile=profile, tables=tables
        )
        engine = RuleEngine(
            rulepack, profile, tables, self.layout, engine_info=engine_info_obj
        )
        self._v3 = {
            "store": store,
            "rulepack": rulepack,
            "profile": profile,
            "tables": tables,
            "builder": builder,
            "encoder": encoder,
            "engine": engine,
            "sifat_engine": sifat_engine,
            "secondary": secondary_engine,
            "engine_info": engine_info_obj,
        }
        self._profile = profile
        self._store = None
        self._engine = None
        self._v3_active = True
        try:
            from tajweed_embeddings.riwayat import get_riwayah_info

            self.riwayah_info = get_riwayah_info(self.riwayah, self._data_dir_override)
        except Exception:
            self.riwayah_info = {}
        return True

    # -- v3 helpers ---------------------------------------------------------
    @property
    def engine_info(self) -> Dict[str, Any]:
        if getattr(self, "_v3_active", False):
            return dict(self._engine_info_dict)
        from ..dsl.schema import (
            ENGINE_VERSION,
            HINTS_VERSION,
            NORMALIZATION_VERSION,
            RULE_SET_VERSION,
            SCHEMA_VERSION,
        )

        manifest: Dict[str, Any] = {}
        try:
            from ..kernel.store import V3Store

            manifest = V3Store(self._data_dir_override).manifest_or_empty()
        except Exception:
            manifest = {}
        return {
            "engine_version": ENGINE_VERSION,
            "rule_set_version": RULE_SET_VERSION,
            "schema_version": SCHEMA_VERSION,
            "profile_version": 2,
            "layout_version": self.layout_version,
            "profile_id": self.riwayah,
            "hints_version": HINTS_VERSION,
            "normalization_version": NORMALIZATION_VERSION,
            "rulepack_sha256": str(manifest.get("rulepack_sha256", "")),
            "data_sha256": str(manifest.get("data_sha256", "")),
        }

    def rule_catalog(self):
        from ..kernel.catalog import rule_catalog

        rp = self._v3["rulepack"] if getattr(self, "_v3_active", False) else None
        return rule_catalog(rulepack=rp)

    def _resolve_trace(self, trace: Any) -> Optional[str]:
        from ..kernel.trace import normalize_trace_level

        raw = self._trace_default if trace is None else trace
        return normalize_trace_level(raw)

    def _compute_secondary(self, embeddings, ayah, result, context):
        if not getattr(self, "_v3_active", False):
            return {}, {}
        engine = self._v3.get("secondary")
        if engine is None:
            return {}, {}
        try:
            variants = engine.compute(embeddings, ayah, result, context=context)
        except TypeError:
            try:
                variants = engine.compute(embeddings, ayah, result)
            except Exception:
                return {}, {}
        except Exception:
            return {}, {}
        if isinstance(variants, tuple) and len(variants) == 2:
            return dict(variants[0] or {}), dict(variants[1] or {})
        stop = getattr(variants, "stop_variants", None)
        start = getattr(variants, "start_variants", None)
        if stop is None and isinstance(variants, dict):
            stop = variants.get("stop_variants")
            start = variants.get("start_variants")
        return dict(stop or {}), dict(start or {})

    def _encode_and_assemble(
        self, ayah, result, *, context=None, add_end_pause: bool = True
    ) -> TajweedEmbedding:
        from ..kernel.encoding import assemble_embedding

        embeddings = self._v3["encoder"].encode(
            ayah, result, add_end_pause=add_end_pause
        )
        stop_v, start_v = self._compute_secondary(embeddings, ayah, result, context)
        return assemble_embedding(
            embeddings,
            ayah=ayah,
            result=result,
            profile=self._profile,
            layout=self.layout,
            engine_info=self._engine_info_dict,
            stop_variants=stop_v,
            start_variants=start_v,
            rule_set_version=self.rule_set_version,
        )

    def _eval_effective(self, ayah, context, level: Optional[str]):
        result = self._v3["engine"].apply(ayah, context, trace=level)
        emb = self._encode_and_assemble(
            ayah, result, context=context, add_end_pause=True
        )
        self.last_trace = result.trace
        return ayah, result, emb

    def _v3_eval_ayah(
        self,
        sura,
        ayah,
        *,
        trace_level: Optional[str] = None,
        carry=None,
    ):
        from ..kernel.context import context_for

        context = context_for(
            self._v3["store"], self.riwayah, int(sura), int(ayah), carry
        )
        eff = self._v3["builder"].build(int(sura), int(ayah), context)
        return self._eval_effective(eff, context, trace_level)

    def _v3_eval_custom(self, text: str, *, sura=None, ayah=None):
        from ..kernel.encoding import assemble_embedding
        from ..kernel.types import AyahContext

        ctx = AyahContext(
            sura=int(sura or 0),
            ayah=int(ayah or 0),
            prev_text=None,
            next_text=None,
            has_prev=False,
            has_next=False,
            carry=None,
        )
        eff = self._v3["builder"].build_custom(text, self.riwayah, context=ctx)
        embeddings = self._v3["encoder"].encode(eff, None, add_end_pause=False)
        stop_v, start_v = self._compute_secondary(embeddings, eff, None, ctx)
        emb = assemble_embedding(
            embeddings,
            ayah=eff,
            result=None,
            profile=self._profile,
            layout=self.layout,
            engine_info=self._engine_info_dict,
            stop_variants=stop_v,
            start_variants=start_v,
            rule_set_version=self.rule_set_version,
        )
        return eff, None, emb

    @staticmethod
    def _slice_rule_result(rr, start: int, end: int):
        from ..kernel.types import RuleResult

        flags = [row.copy() for row in rr.flags[start:end]]
        haraka = {
            int(k) - start: v
            for k, v in (rr.haraka_overrides or {}).items()
            if start <= int(k) < end
        }
        cross_stop = {
            int(k) - start: frozenset(v)
            for k, v in (rr.cross_stop or {}).items()
            if start <= int(k) < end
        }
        cross_start = {
            int(k) - start: frozenset(v)
            for k, v in (rr.cross_start or {}).items()
            if start <= int(k) < end
        }
        stop_restore = {
            int(k) - start: v
            for k, v in (rr.stop_restore_haraka or {}).items()
            if start <= int(k) < end
        }
        start_restore = {
            int(k) - start: v
            for k, v in (rr.start_restore_haraka or {}).items()
            if start <= int(k) < end
        }
        faces = {
            int(k) - start: list(v)
            for k, v in (rr.optional_faces or {}).items()
            if start <= int(k) < end
        }
        meta = {
            int(k) - start: dict(v)
            for k, v in (rr.rule_metadata or {}).items()
            if start <= int(k) < end
        }
        sifat_bits = {
            int(k) - start: dict(v)
            for k, v in (getattr(rr, "sifat_bits", {}) or {}).items()
            if start <= int(k) < end
        }
        n_total = len(rr.flags)
        at_end = end >= n_total
        letters = list(rr.letter_identity[start:end]) if rr.letter_identity else []
        return RuleResult(
            flags=flags,
            haraka_overrides=haraka,
            cross_stop=cross_stop,
            cross_start=cross_start,
            stop_restore_haraka=stop_restore,
            start_restore_haraka=start_restore,
            optional_faces=faces,
            rule_metadata=meta,
            letter_identity=letters,
            next_cross_start=(frozenset(rr.next_cross_start) if at_end else frozenset()),
            next_haraka_overrides=(
                dict(getattr(rr, "next_haraka_overrides", {}) or {}) if at_end else {}
            ),
            action_tables=dict(getattr(rr, "action_tables", {}) or {}),
            sifat_bits=sifat_bits,
        )

    def _text_to_embedding_v3(
        self,
        sura,
        ayah: Optional[int] = None,
        subtext: Optional[str] = None,
        count: int = 1,
        *,
        trace: Any = None,
    ) -> TajweedEmbedding:
        from ..kernel.context import context_for
        from ..kernel.encoding import assemble_embedding
        from ..kernel.types import AyahContext, CrossAyahCarry

        level = self._resolve_trace(trace)
        store = self._v3["store"]
        builder = self._v3["builder"]
        sura_key = str(sura)
        try:
            sura_num = int(sura)
        except (TypeError, ValueError):
            raise ValueError(f"Sura {sura_key} not found in quran.json") from None
        surahs = store.surahs(self.riwayah)
        if sura_num not in surahs:
            raise ValueError(f"Sura {sura_key} not found in quran.json")

        # -- Full sūrah -----------------------------------------------------
        if ayah is None and subtext is None:
            ayat = store.ayahs(self.riwayah, sura_num)
            result_emb = TajweedEmbedding(
                riwayah=self.riwayah,
                layout_version=self.layout_version,
                madd_policy=self.madd_policy,
                rule_set_version=self.rule_set_version,
                engine_info=dict(self._engine_info_dict),
            )
            carry = None
            last_res = None
            for a_num in sorted(ayat):
                context = context_for(
                    store, self.riwayah, sura_num, a_num, carry
                )
                eff = builder.build(sura_num, a_num, context)
                res = self._v3["engine"].apply(eff, context, trace=level)
                seg = self._encode_and_assemble(
                    eff, res, context=context, add_end_pause=True
                )
                result_emb.extend_segment(seg)
                last_res = res
                if res.next_cross_start or res.next_haraka_overrides:
                    carry = CrossAyahCarry(
                        next_cross_start=res.next_cross_start,
                        next_haraka_overrides=res.next_haraka_overrides,
                        source=(sura_num, a_num),
                    )
                else:
                    carry = None
            if level is not None and last_res is not None:
                result_emb.trace = last_res.trace
                self.last_trace = last_res.trace
            else:
                self.last_trace = None
            return result_emb

        # -- Custom text with ayah=None (no Quran lookup / no rules) --------
        if ayah is None:
            _, _, emb = self._v3_eval_custom(subtext, sura=sura_num, ayah=0)
            self.last_trace = None
            return emb

        ayah_num = int(ayah)

        # -- Subtext path (exact / contiguous slice / custom) ---------------
        if subtext is not None:
            context = context_for(store, self.riwayah, sura_num, ayah_num, None)
            full_eff = builder.build(sura_num, ayah_num, context)
            full_res = self._v3["engine"].apply(full_eff, context, trace=level)
            sub_stream = builder._tokenize(str(subtext), ayah_end_pause=False)
            sub_letters = [t.letter for t in sub_stream.tokens]
            full_letters = [t.letter for t in full_eff.tokens]
            if sub_letters == full_letters:
                emb = self._encode_and_assemble(
                    full_eff, full_res, context=context, add_end_pause=False
                )
                self.last_trace = full_res.trace
                return emb
            start_idx = -1
            if sub_letters:
                n_sub = len(sub_letters)
                for i in range(0, len(full_letters) - n_sub + 1):
                    if full_letters[i : i + n_sub] == sub_letters:
                        start_idx = i
                        break
            if start_idx >= 0:
                end_idx = start_idx + len(sub_letters)
                sliced_eff = builder.slice(full_eff, (start_idx, end_idx))
                sliced_res = self._slice_rule_result(full_res, start_idx, end_idx)
                emb = self._encode_and_assemble(
                    sliced_eff, sliced_res, context=context, add_end_pause=False
                )
                self.last_trace = None
                return emb
            # Custom fallback: zero flags, no hints/overlays/context.
            ctx_custom = AyahContext(
                sura=sura_num,
                ayah=ayah_num,
                prev_text=None,
                next_text=None,
                has_prev=False,
                has_next=False,
                carry=None,
            )
            custom_eff = builder.build_custom(
                str(subtext), self.riwayah, context=ctx_custom
            )
            embeddings = self._v3["encoder"].encode(
                custom_eff, None, add_end_pause=False
            )
            stop_v, start_v = self._compute_secondary(
                embeddings, custom_eff, None, ctx_custom
            )
            emb = assemble_embedding(
                embeddings,
                ayah=custom_eff,
                result=None,
                profile=self._profile,
                layout=self.layout,
                engine_info=self._engine_info_dict,
                stop_variants=stop_v,
                start_variants=start_v,
                rule_set_version=self.rule_set_version,
            )
            self.last_trace = None
            return emb

        # -- One or more consecutive āyāt -----------------------------------
        ayat = store.ayahs(self.riwayah, sura_num)
        start = ayah_num
        end = start + int(count) - 1
        for a_num in range(start, end + 1):
            if a_num not in ayat:
                raise ValueError(
                    f"Ayah {sura_key}:{a_num} not found in quran.json"
                )
        result_emb = TajweedEmbedding(
            riwayah=self.riwayah,
            layout_version=self.layout_version,
            madd_policy=self.madd_policy,
            rule_set_version=self.rule_set_version,
            engine_info=dict(self._engine_info_dict),
        )
        carry = None
        last_res = None
        for a_num in range(start, end + 1):
            context = context_for(store, self.riwayah, sura_num, a_num, carry)
            eff = builder.build(sura_num, a_num, context)
            res = self._v3["engine"].apply(eff, context, trace=level)
            seg = self._encode_and_assemble(
                eff, res, context=context, add_end_pause=True
            )
            result_emb.extend_segment(seg)
            last_res = res
            if res.next_cross_start or res.next_haraka_overrides:
                carry = CrossAyahCarry(
                    next_cross_start=res.next_cross_start,
                    next_haraka_overrides=res.next_haraka_overrides,
                    source=(sura_num, a_num),
                )
            else:
                carry = None
        if level is not None and last_res is not None:
            result_emb.trace = last_res.trace
            self.last_trace = last_res.trace
        else:
            self.last_trace = None
        return result_emb

    # ------------------------------------------------------------------
    # EMBEDDING → TEXT (rough reconstruction)
    # ------------------------------------------------------------------
    def embedding_to_text(
        self,
        embeddings: List[np.ndarray],
        *,
        layout_version: Optional[str] = None,
    ) -> str:
        """
        Reconstruct text from embeddings using:
          - letter one-hot
          - haraka one-hot
        Ignores ṣifāt and rule flags. Uses pause bits for word boundaries.

        ``layout_version`` selects the decode layout (default: current layout;
        pass ``"hafs-legacy-1"`` or ``"riwayat-extended-20"`` to decode v2
        vectors).
        """
        from ..kernel.layout import get_layout

        spec = self.layout
        if layout_version is not None:
            spec = get_layout(layout_version)
        dim = spec.embedding_dim
        n_letters = spec.n_letters
        idx_haraka_start = spec.idx_haraka_start
        n_harakat = spec.n_harakat
        idx_pause_start = spec.idx_pause_start
        n_pause = spec.n_pause
        chars: List[str] = []

        for vec in embeddings:
            if vec is None or vec.ndim != 1 or vec.shape[0] != dim:
                continue

            # Letter
            letter_slice = vec[:n_letters]
            if letter_slice.size == 0:
                continue
            li = int(np.argmax(letter_slice))
            letter = self.index_to_letter.get(li, "")
            if not letter:
                continue
            chars.append(letter)

            # Haraka
            haraka_slice = vec[idx_haraka_start : idx_haraka_start + n_harakat]
            if haraka_slice.size == n_harakat and np.max(haraka_slice) > 0:
                hi = int(np.argmax(haraka_slice))
                state = self.index_to_haraka_state.get(hi, "")
                if state:
                    chars.extend(self.haraka_state_to_chars.get(state, []))

            # Pause: insert space for word boundary or ayah end.
            pause_slice = vec[idx_pause_start : idx_pause_start + n_pause]
            if pause_slice.size == n_pause:
                bits = [int(b) for b in pause_slice[:n_pause]]
                pause_category = (bits[0]) | (bits[1] << 1) | (bits[2] << 2)
                if pause_category in (1, 5):
                    chars.append(" ")

        return "".join(chars).rstrip()

    def encoding_to_string(
        self,
        encoding,
        style: str = "short",
        secondary: bool = False,
        arabic: bool = False,
    ) -> str:
        """
        Render embeddings in either compact ("short") or descriptive ("long") form.

        - short: values only, aligned with fixed column widths when rendering sequences.
        - long : labeled, descriptive output (previous default).
        - secondary: when rendering a TajweedEmbedding sequence, also print the
          waqf (⏹) and ibtidāʾ (▶) variant rows beneath their primary row.
        """
        if style not in ("short", "long"):
            raise ValueError("style must be 'short' or 'long'")

        def _format_parts(items: List[tuple[str, str]]) -> str:
            if not items:
                return ""
            label_width = max(len(label) for label, _ in items)
            sep = " \u200e|\u200e " if arabic else " | "
            return sep.join(
                f"{label.rjust(label_width)}: {value}" for label, value in items
            )

        def _extract_values(enc) -> dict:
            """Return decoded components for formatting."""
            enc = np.asarray(enc, dtype=float)
            if enc.ndim != 1 or enc.shape[0] != self.embedding_dim:
                raise ValueError("Encoding must be a 1-D vector matching embedding_dim")

            # Letter
            letter_slice = enc[: self.n_letters]
            letter = ""
            if letter_slice.size:
                idx = int(np.argmax(letter_slice))
                letter = self.index_to_letter.get(idx, "")

            # Haraka
            haraka_slice = enc[
                self.idx_haraka_start : self.idx_haraka_start + self.n_harakat
            ]
            haraka_state = None
            haraka_name = ""
            if haraka_slice.size == self.n_harakat and np.max(haraka_slice) > 0:
                idx = int(np.argmax(haraka_slice))
                haraka_state = self.index_to_haraka_state.get(idx)
                if 0 <= idx < len(self.harakat_state_labels):
                    haraka_name = self.harakat_state_labels[idx]
                else:
                    haraka_name = haraka_state or ""

            # Pause
            pause_slice = enc[
                self.idx_pause_start : self.idx_pause_start + self.n_pause
            ]
            pause_category = None
            pause_value = ""
            if pause_slice.size == self.n_pause:
                bits = [int(b) for b in pause_slice[: self.n_pause]]
                pause_category = (bits[0]) | (bits[1] << 1) | (bits[2] << 2)
                if pause_category in self.pause_categories:
                    pause_value = self.pause_category_symbol.get(
                        pause_category, str(pause_category)
                    )
                    if style != "short":
                        pause_value = self.pause_categories[pause_category]
                elif pause_category > 0:
                    pause_value = f"pause_{pause_category}"

            # Sifat
            sifat_slice = enc[
                self.idx_sifat_start : self.idx_sifat_start + self.n_sifat
            ]
            sifat_values: List[str] = []
            if sifat_slice.size == self.n_sifat:
                sifat_values = self.sifat_embedder.decode(sifat_slice)

            # Rules
            rules_slice = enc[self.idx_rule_start :]
            active_rules: List[str] = []
            if rules_slice.size == self.n_rules and self.n_rules > 0:
                active_rules = [
                    self.rule_names[i]
                    for i, value in enumerate(rules_slice)
                    if value > 0
                ]

            return {
                "letter": letter,
                "haraka_state": haraka_state,
                "haraka_name": haraka_name,
                "pause_category": pause_category,
                "pause_value": pause_value,
                "sifat_values": sifat_values,
                "rules": active_rules,
            }

        def _disp_width(txt: str) -> int:
            """Approximate display width treating combining chars as zero-width."""
            if not txt:
                return 0
            return sum(0 if unicodedata.combining(ch) else 1 for ch in txt)

        ltr_start = "\u2066"  # LTR isolate for bidi-stable terminal output.
        ltr_end = "\u2069"
        lrm = "\u200e"

        def _ljust_disp(txt: str, width: int) -> str:
            pad = max(0, width - _disp_width(txt))
            return txt + (" " * pad)

        def _dim(txt: str) -> str:
            return f"\x1b[90m{txt}\x1b[0m" if txt else txt

        def _isolate_cell(txt: str) -> str:
            # Isolate each cell to prevent RTL runs from reordering columns.
            return f"{ltr_start}{txt}{ltr_end}" if txt else ""

        def _render_short(enc) -> tuple[list[str], bool, bool]:
            decoded = _extract_values(enc)
            letter_val = decoded["letter"] or "-"
            if letter_val and unicodedata.combining(letter_val):
                # Use a blank cell as the combining-mark carrier: keeps the
                # column width without drawing a tatweel underline.
                letter_val = f" {letter_val}"
            haraka_state = decoded["haraka_state"]
            haraka_name = decoded["haraka_name"]
            if haraka_state or haraka_name:
                key = haraka_state or haraka_name
                haraka_val = self.haraka_symbol.get(key, key)
            else:
                haraka_val = ""
            pause_val = decoded["pause_value"] if decoded["pause_value"] else ""
            sifat_vals = decoded["sifat_values"]
            if sifat_vals:
                sifat_val = " ".join(self.sifat_embedder.short_label(s) for s in sifat_vals)
            else:
                sifat_val = ""
            rules = decoded["rules"]
            sep_rules = "، " if arabic else ", "
            rules_val = sep_rules.join(rule_label(r, arabic) for r in rules) if rules else ""
            # Always return fixed columns: Letter, Haraka, Pause, Sifat, Rules
            haraka_missing = not (haraka_state or haraka_name)
            has_dim_rule = any(
                r in {"silent", "hamzat_wasl", "lam_shamsiyyah"} for r in rules
            )
            return [letter_val, haraka_val, pause_val, sifat_val, rules_val], haraka_missing, has_dim_rule

        def _render_long(enc) -> str:
            decoded = _extract_values(enc)
            is_ar = arabic
            lri, pdi = "\u2066", "\u2069"

            def _lbl(name: str) -> str:
                txt = long_label(name, is_ar)
                return f"{lri}{txt}{pdi}" if is_ar else txt

            def _val(txt: str) -> str:
                return f"{lri}{txt}{pdi}" if is_ar else txt

            parts: List[tuple[str, str]] = []
            parts.append((_lbl("Letter"), _val(decoded["letter"] or long_label("(unknown)", is_ar))))

            if decoded["haraka_name"] or decoded["haraka_state"]:
                haraka_raw = decoded["haraka_name"] or decoded["haraka_state"]
                haraka_display = haraka_label(haraka_raw, is_ar)
            else:
                haraka_display = long_label("(none)", is_ar)
            parts.append((_lbl("Haraka"), _val(haraka_display)))

            # If silent, skip remaining details for long style
            if not decoded["haraka_state"] and not decoded["haraka_name"]:
                return _format_parts(parts)

            pause_desc = decoded["pause_value"] or long_label("(none)", is_ar)
            if decoded["pause_value"]:
                pause_desc = pause_label(decoded["pause_value"], is_ar)
            parts.append((_lbl("Pause"), _val(pause_desc)))

            sifat_vals = decoded["sifat_values"]
            if sifat_vals:
                sep = "، " if is_ar else ", "
                parts.append(
                    (_lbl("Sifat"), _val(sep.join(sifat_label(s, is_ar) for s in sifat_vals)))
                )

            rules = decoded["rules"]
            if rules:
                sep = "، " if is_ar else ", "
                parts.append(
                    (_lbl("Rules"), _val(sep.join(rule_label(r, is_ar) for r in rules)))
                )

            if not decoded["haraka_state"] and not decoded["haraka_name"]:
                parts = [
                    (
                        label,
                        value
                        if label not in ("Pause", "Sifat", "Rules")
                        else f"\x1b[90m{value}\x1b[0m",
                    )
                    for label, value in parts
                ]

            return _format_parts(parts)

        # Sequence handling with alignment for short style
        if isinstance(encoding, (list, tuple)):
            if not encoding:
                raise ValueError("Encoding sequence is empty")
            stop_v = getattr(encoding, "stop_variants", {}) if secondary else {}
            start_v = getattr(encoding, "start_variants", {}) if secondary else {}
            if style == "short":
                idx_width = len(str(len(encoding) - 1))
                entries: List[tuple[str, list[str], bool]] = []
                for idx, item in enumerate(encoding):
                    row, _, has_dim_rule = _render_short(item)
                    entries.append(
                        (f"[{str(idx).rjust(idx_width)}]", row, has_dim_rule)
                    )
                    if idx in start_v:
                        row, _, has_dim_rule = _render_short(start_v[idx])
                        entries.append((f"[{'▶'.rjust(idx_width)}]", row, has_dim_rule))
                    if idx in stop_v:
                        row, _, has_dim_rule = _render_short(stop_v[idx])
                        entries.append((f"[{'⏹'.rjust(idx_width)}]", row, has_dim_rule))
                col_widths = [
                    max(1, max(_disp_width(entry[1][i]) for entry in entries))
                    for i in range(len(entries[0][1]))
                ]
                lines = []
                for label, row, has_dim_rule in entries:
                    padded = [
                        _ljust_disp(val, col_widths[i]) for i, val in enumerate(row)
                    ]
                    padded = [_isolate_cell(val) for val in padded]
                    sep = f" {lrm}|{lrm} "
                    line = f"{label} {lrm}" + sep.join(padded)
                    if has_dim_rule:
                        line = _dim(line)
                    lines.append(line)
                return "\n".join(lines)

            formatted = []
            for idx, item in enumerate(encoding):
                formatted.append(
                    f"[{idx}] {self.encoding_to_string(item, style=style, arabic=arabic)}"
                )
                if idx in start_v:
                    formatted.append(
                        f"[{idx}▶] "
                        f"{self.encoding_to_string(start_v[idx], style=style, arabic=arabic)}"
                    )
                if idx in stop_v:
                    formatted.append(
                        f"[{idx}⏹] "
                        f"{self.encoding_to_string(stop_v[idx], style=style, arabic=arabic)}"
                    )
            return "\n".join(formatted)

        # Single encoding
        if style == "short":
            row, haraka_missing, has_dim_rule = _render_short(encoding)
            rows = [row]
            col_widths = [
                max(1, max(_disp_width(row[i]) for row in rows))
                for i in range(len(rows[0]))
            ]
            idx_width = len(str(len(rows) - 1))
            padded = [_ljust_disp(val, col_widths[i]) for i, val in enumerate(row)]
            padded = [_isolate_cell(val) for val in padded]
            sep = f" {lrm}|{lrm} "
            line = f"[{str(0).rjust(idx_width)}] {lrm}" + sep.join(padded)
            if has_dim_rule:
                line = _dim(line)
            return line
        line = _render_long(encoding)
        decoded = _extract_values(encoding)
        if any(r in {"silent", "hamzat_wasl", "lam_shamsiyyah"} for r in decoded["rules"]):
            line = _dim(line)
        return line

    # ------------------------------------------------------------------
    # COMPARISON & SCORE
    # ------------------------------------------------------------------
    @staticmethod
    def _flatten(emb_list: List[np.ndarray]) -> np.ndarray:
        if not emb_list:
            return np.zeros(1, dtype=float)
        return np.concatenate([np.ravel(e) for e in emb_list])

    def compare(self, e1: List[np.ndarray], e2: List[np.ndarray]) -> float:
        """
        Cosine similarity between two embedding sequences.
        Length mismatch is handled by truncating both to the min length.
        """
        v1 = self._flatten(e1)
        v2 = self._flatten(e2)

        if v1.size == 0 or v2.size == 0:
            return 0.0

        min_len = min(v1.size, v2.size)
        v1 = v1[:min_len]
        v2 = v2[:min_len]

        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom == 0.0:
            return 0.0
        return float(np.dot(v1, v2) / denom)

    def score(self, e1: List[np.ndarray], e2: List[np.ndarray]) -> float:
        """
        Similarity score in [0, 100].
        """
        return round(self.compare(e1, e2) * 100.0, 2)
