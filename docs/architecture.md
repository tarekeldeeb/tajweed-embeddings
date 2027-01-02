# Tajweed Embeddings v3 — Architecture & Implementation Contract

- **Repository:** `/Users/tarek/repo/tajweed-embeddings` (branch `twenty-rewaya`, base commit `f0548fc` = v2.3.0, 2026-12-31)
- **Contract date:** 2027-01-02
- **Role:** Architect. This document is the implementation contract for v3.0.0 and the accompanying v2.4.0 Hafs backport. It is written against the working tree (including the uncommitted CLI/Arabic-label/KI-01 changes) without modifying, reverting, or committing any existing file.
- **Authoritative inputs:** `docs/research.md` (inventory, 34-rule catalogue, H-01..H-16, E-01..E-06, DSL evaluation, test obligations, AC-1..AC-9), `docs/riwayat/architecture.md` (v2.3.0 contract), `docs/riwayat/known-issues.md`, `docs/riwayat/hafs-defect-review.md`, `README.md`, `ROADMAP.md`, and the current `src/` / `test/` / `scripts/` tree.
- **Status of this file:** design contract only. No production code is written here. Where research left a decision open, this document **decides** it (with a default and a scholarly-sign-off flag in §5.5 / §10.2) so developers can proceed without blocking.

---

## 0. Contract at a glance

| Topic | v3.0.0 decision |
|---|---|
| Riwayat | All 20 canonical riwayat including Hafs, one engine, one layout |
| Default layout | `riwayat-v3-97` — 97 dims = 41 letters + 13 harakat + 3 pause + 6 sifat + 34 rules (exact `EXTENDED_RULE_NAMES` order) |
| Rules | 34 vector rules declared in YAML DSL (`tajweed-rule/1`), compiled to deterministic `tajweed-rulepack/1`; kernel has no rule-specific branches; no `rules_gen` decision trees at runtime/build |
| Profile data | 20 compiled profiles (`tajweed-profile-compiled/1`) + shared/per-riwayah tables (letter sets, madd tables, locators, lexical lists, exceptions, faces, overlays) |
| Kernel | Tokenizer, carrier model, keys, effective-ayah/hints builder, sifat mechanics, secondary stop/start mechanics, layout/catalog, encoding, trace, offline store |
| Flag scope | Canonical v3 = `source` (target consonant gets `add_shadda` haraka override for idghām; ikhfāʾ/iqlāb target via metadata). No `span` in v3 rulepack. |
| Hafs v3 | 97/34 layout; fixes H-01..H-16 (incl. `sakt` bit; small-seen; single carrier; imāla carrier representation; un-silenced `ٰ`); profile `supported_rules` = 24 |
| Non-Hafs | Same 34-rule engine; intentional fixes E-01..E-06, canonical muqattaat table, farq `madd_6`; diff allowlist vs v2.3.1 snapshot |
| v2.x | `v2.2.1` stays the last frozen reference (tag + annotated `v2.2.1-frozen`). v2.4.0 on `release/v2.4` keeps 86-dim/23 rules and backports H-01..H-13 subset; golden refreshed with a change manifest |
| v3 package | `3.0.0`; runtime depends on `numpy` only; YAML is dev/build-time (`PyYAML` in `[dev]`) |
| Trace | `tajweed-trace/1`, API `trace=True` / `text_to_embedding(..., trace=...)`, CLI `--explain` / `--trace-format json` |
| v3 baseline for diffs | tag `v2.3.1` (after current uncommitted work is committed) for extended 19; immutable copy of `v2.2.1` golden for Hafs |

Non-negotiables:

1. **One engine.** `TajweedEmbedder(riwayah=...)` for all 20 executes the same `dsl.evaluator.RuleEngine` over compiled rules + profile data. No `if riwayah == ...`, no rule-name string switches in `kernel/` or `dsl/` outside layout/catalog definitions, no tree-runtime path.
2. **Data over code.** Every linguistic ruling (34 flags, conditions, effects, lexical lists, madd tables, exceptions, overlay ops, optional faces) is declared in `rules/` YAML and compiled into `src/tajweed_embeddings/data/engine/`. The kernel keeps only tokenizer/harakat/sifat/layout/secondary mechanics and encoding.
3. **Determinism, offline, read-only.** Constructor and embedding do no network, no subprocess, no writes. `build --check` is byte-deterministic. All outputs trace to rule ids + versions + hashes.
4. **The v2.2.1 golden is immutable.** Its tag is never moved; it is copied into `test/golden/v2_2_1/` as the diff baseline for the v2.4 backport. v2.3.1 is committed before v3 branching so the uncommitted work is not lost.
5. **v2 backports never change v2's layout** (86 dims / 23 rules). v3 Hafs is intentionally not bit-identical to v2.

---

## 1. Scope, versioning & branch/release strategy

### 1.1 Scope

**In scope for v3.0.0**

- One unified rule engine (DSL interpreter + kernel) for all 20 riwayat on layout `riwayat-v3-97`.
- Hafs as a normal profile + v3 Hafs pack (normalized canonical text + hints), with H-01..H-16 resolved as specified in §5.
- Migration of all 19 non-Hafs profiles, rules, tables, hints, optional faces and overlays into the DSL/profile model (§6), with an explicit intentional-difference register and diff allowlist against the frozen v2.3.1 snapshot.
- v2.4.0 Hafs backport on `release/v2.4` (86-dim/23-rule layout), golden refresh procedure and change manifest (§7).
- Trace/explain (`--explain`, `trace=True`), rule catalog (`--list-rules`), engine metadata (`--engine-info`), deterministic rulepack compiler + validator + fixture runner.
- New test obligations and measurable acceptance criteria derived from research AC-1..AC-9 (§8).

**Explicitly out of scope for v3.0.0 (unchanged from v2 deferred list)**

- Rawm/ishmām stop-style axis, waqf-on-hamza wajh, hāʾ al-sakt stop additions, Kisa'i hāʾ al-taʾnīth stop imāla, full farsh parity for the 12 overlays, full yāʾāt catalogs, basmala/juncture vector modes, scholarly/ijāza certification, legal review.
- No new vector bits beyond the existing 34; no new layout slice order. Adding rules later appends a new layout version (v4).

### 1.2 Version axes (independent, all recorded on every output)

| Axis | Constant / field | v3.0.0 value | Bump policy |
|---|---|---|---|
| Package | `__version__` / `pyproject.toml` | `3.0.0` | SemVer; major = layout/API break |
| Layout | `LAYOUT_VERSION_V3` / `layout_version` | `riwayat-v3-97` | Immutable per structure; rename only on breaking structural change |
| Engine | `ENGINE_VERSION` / `engine_info.engine_version` | `3.0.0` | Code semantics (kernel + evaluator) |
| Rule set | `RULE_SET_VERSION` / `rule_set_version` | `3.0.0` | Semantic rules; minor = new/changed rule behaviour, patch = fixes, major = incompatible rule semantics |
| DSL schema | `SCHEMA_VERSION` | `tajweed-rule/1` | Breaking DSL structure |
| Profile | `profile_version` (per profile) | `2` | Profile schema/field changes |
| Hints | `HINTS_VERSION` | `v3-hints-1` | Hint record schema |
| Normalization | `NORMALIZATION_VERSION` | `v3-norm-1` | Effective-text charset/normalization |
| Trace | `TRACE_SCHEMA_VERSION` | `tajweed-trace/1` | Trace shape |
| Manifest | `MANIFEST_SCHEMA_VERSION` | `tajweed-v3-manifest-1` | Compiled data manifest |

`TajweedEmbedding.engine_info` (also `TajweedEmbedder.engine_info`) is a dict (`tajweed-engine-info/1`) with:
`{engine_version, rule_set_version, schema_version, profile_version, layout_version, profile_id, hints_version, normalization_version, rulepack_sha256, data_sha256}`.
`TajweedEmbedding` gains additive attributes `.rule_set_version: str`, `.engine_info: dict`, `.trace: TraceDocument | None`.

### 1.3 Layout and public-API changes (breaking; migration notes)

- **Layout:** `riwayat-v3-97` is the only layout selected by `TajweedEmbedder` in v3 for all 20 riwayat (Hafs included). Structurally identical to v2.3's `riwayat-extended-20` (same 34 rule names/order/dims/offsets 41/54/57/63), but with a new version id because rule semantics and Hafs differ. `hafs-legacy-1` and `riwayat-extended-20` remain importable **read-only** `LayoutSpec`s for decoding old vectors (`get_layout("hafs-legacy-1")`, `layout_for_v2(riwayah)`), never used to embed in v3.
- `LAYOUT_VERSION_LEGACY`, `LAYOUT_VERSION_EXTENDED`, `LAYOUT_LEGACY`, `LAYOUT_EXTENDED`, `legacy_layout()`, `extended_layout()` remain exported as deprecated aliases of the frozen v2 specs. New exports: `LAYOUT_VERSION_V3`, `LAYOUT_V3`, `get_layout(version)`, `layout_for(riwayah)` → `LAYOUT_V3` for every riwayah, `layout_for_v2(riwayah)`.
- `TajweedEmbedder(riwayah="hafs", data_dir=None, *, trace=False)`: same positional signature; all 20 use the unified path. Hafs default changes:
  - `embedding_dim` 86 → 97; `n_rules` 23 → 34; `rule_names` fixed `EXTENDED_RULE_NAMES` order (not sorted); `layout_version` `hafs-legacy-1` → `riwayat-v3-97`.
  - Rule-slice indices 0..22 keep the legacy 23 names in the same order; 23..33 are the 11 extended rules. Saved v2 Hafs vectors can be padded with 11 zero rule bits to the new width for structural compatibility, but **semantics differ** (H-01..H-16 + source flag scope + pair mapping); do not treat padded vectors as v3-equivalent.
  - `get_text()` for Hafs returns the v3 canonical effective text (no inline markers, no tatweel, `آ` normalized as `ا` + maddah, pause glyphs retained; see §5.3) instead of the raw Tanzil Hafs string. `get_text(sura, ayah, subtext=...)` behavior unchanged for subtext.
  - `quran` attribute for Hafs is the v3 effective-text mapping (same type: `{sura_str: {ayah_str: text}}`).
  - `optional_faces("hafs", ...)` now returns small-seen/optional entries where applicable (was `{}`); `rule_metadata` is populated (was `{}`).
  - `TajweedEmbedding.words`, `stop_variants`/`start_variants` keys change for the 811 tatweel-split tokens (H-01) and for small-seen/sakt words (§5).
- New methods / exports (all additive):
  - `TajweedEmbedder.engine_info` (property dict), `.rule_set_version`, `.rule_catalog()`, `.last_trace`.
  - `TajweedEmbedder.text_to_embedding(sura, ayah=None, subtext=None, count=1, *, trace=None)`; `trace` accepts `True` (“matched”), `False`/`None`, `"matched"`, `"full"`.
  - `TajweedEmbedder.embedding_to_text(embeddings, *, layout_version=None)` (default `riwayat-v3-97`; pass `"hafs-legacy-1"`/`"riwayat-extended-20"` to decode v2 vectors).
  - Module-level: `engine_info()`, `rule_catalog()`, `rulepack_sha256()`, `validate_rulepack()`.
  - `tajweed_embeddings.riwayat` keeps registry/layout/mapping exports; internal modules `riwayat.engine`, `riwayat.normalize`, `riwayat.secondary`, `riwayat.sifat` are retired (not public API; documented in migration notes).
- CLI (see §2.5): existing flags preserved (`--sura`, `--aya`, `--count`, `--style`, `--subtext`, `--riwayah`, `--arabic`, `--list-riwayat`, `-s/--secondary`, `-q/--quiet`); new `--explain`, `--trace-level {matched,full}`, `--trace-format {text,json}`, `--list-rules`, `--engine-info`, `--version`. `--sura` stays required unless `--list-riwayat`, `--list-rules`, `--engine-info`, or `--version` is used. Exit codes unchanged (bad riwayah / missing sura → stderr + 2).
- `available_riwayat()`, `resolve_riwayah()`, `get_riwayah_info()`, `madd_count()`, `riwayah_ayahs_for_hafs()`, `hafs_ayahs_for()`, `realize()`, `extend_segment()`, `compare()`, `score()` keep their contracts (superset where noted). `get_riwayah_info()` gains `rule_set_version`, `layout_version: "riwayat-v3-97"`, `engine_version`.
- A written migration table (`docs/MIGRATION.md`) is a release deliverable: old vs new behavior per H-xx, per API change, per CLI change.

### 1.4 Branch and tag strategy

| Ref | Commit / base | Purpose |
|---|---|---|
| `v2.2.1` (existing tag) + annotated `v2.2.1-frozen` | `60e5f10` | Immutable frozen reference (86/23 Hafs, 19 extended as of v2.2.1 wasn't present; Hafs bit-exact). Never moved. |
| `twenty-rewaya` | v2.3.0 base + working tree | Commit current uncommitted work as **`v2.3.1`** (CLI Arabic labels, `labels_ar.py`, KI-01, docs). Tag `v2.3.1`. |
| `v3` (integration branch) | branched from `v2.3.1` | All v3 work (§9). Release `v3.0.0-rc.N`, then `v3.0.0`. |
| `release/v2.4` | branched from `v2.3.1` | Hafs backport only (86-dim/23-rule layout). Release `v2.4.0`; then maintenance-only (docs/security). |
| `archive/rules_gen` content (inside v3 branch under `archive/rules_gen/`) | moved from `src/.../rules_gen` | Read-only provenance of the legacy classifier/trees; not packaged, not run. |

Release rules:
- Tags are immutable. `v2.2.1` is labelled the **last frozen reference** (tag `v2.2.1-frozen` + `FROZEN_V2_REFERENCE = "v2.2.1"` note in README/CHANGELOG on v2.x).
- `v2.4.0` is the final v2 feature release carrying Hafs fixes; v2.2.1 remains the no-behavior-change reference.
- v3 baseline for diffs: `v2.3.1` (extended 19 parity snapshot) and the immutable copy of `v2.2.1` golden (Hafs diff allowlist).
- No v3 backports to the v2.4 line after v3.0.0 except docs/security; no new v2 features.

### 1.5 v2 backport tracking & execution

- The v3 rule definitions and fixtures are the specification; v2.4 backport is a **surgical patch of the v2 legacy path** (not the v3 engine), one commit per H-item in the order H-01, H-02, H-03, H-05, H-13, H-09/H-16, H-10 (pause subset), H-04, H-06, H-12 (H-07/H-08/H-11/H-14/H-15 are doc/covered/v3-only; see §7.2).
- A machine-readable manifest `docs/v2_4_backport_manifest.json` is produced incrementally on `release/v2.4`:
  ```json
  {
    "schema": "tajweed-v2-backport-manifest/1",
    "base_tag": "v2.2.1",
    "target_tag": "v2.4.0",
    "items": [
      {"item": "H-02", "commit": "<sha>", "status": "done",
       "vector_fields": ["rules"], "fixtures": ["25_69"],
       "rule_counts": {"madd_2": {"before": 52723, "after": 54563}},
       "suras": [1, 2, "..."],
       "units": [{"sura": 2, "ayah": 37, "kind": "primary", "detail": "madd_2 on ۥ"}],
       "tests": ["test/test_hafs_backport_fixes.py::test_h02_sila_sughra"],
       "reviewer": "TBD"}
    ],
    "golden": {"path": "test/golden/hafs_golden.json", "version": "2.4.0", "old_copy": "test/golden/v2_2_1/"}
  }
  ```
  Every changed golden vector/fixture/sura hash must be attributable to an item entry; the allowlist test (§8.2) reads this manifest.
- Backport commits reference the v3 rule id + fixture id they mirror; the same fixture locators are used in `test/engine/` and `release/v2.4` tests.

### 1.6 Treatment of current uncommitted work (do not lose it)

The working tree currently contains: `README.md`, `docs/riwayat/known-issues.md`, `src/tajweed_embeddings/embedder/cli.py`, `embedder/tajweed_embedder.py`, `riwayat/engine.py` (KI-01: silent includes `ٰ`), `test/test_cli_args.py`, `test/test_cli_riwayat.py`, `test/test_riwayat_independent_acceptance.py`, untracked `embedder/labels_ar.py`, untracked `docs/`.

- **Phase 0 (repo owner, before any branching):** commit all of this as `v2.3.1` on `twenty-rewaya` (no semantic changes), tag `v2.3.1`. This is the v3 baseline.
- v3 carries forward: `labels_ar.py` + `--arabic` in the CLI (Dev C owns v3 CLI), KI-01 silent semantics (DSL `silent` includes `ٰ`), and doc updates.
- The v2.4 backport branch starts from `v2.3.1` so the CLI/Arabic/KI-01 work is already present and not re-litigated.
- This architecture document (`docs/architecture.md`) is the only file written by the Architect role; it is committed with the Phase 0 or v3 setup commit by the repo owner.

---

## 2. Target package/module layout

### 2.1 Source tree (`src/tajweed_embeddings/`)

```
src/tajweed_embeddings/
  __init__.py                 # public exports: embedder, registry/layout/data helpers, v3 metadata helpers
  embedder/
    __init__.py
    embedding.py              # REFACTOR: additive rule_set_version/engine_info/trace; list behavior kept
    tajweed_embedder.py       # REFACTOR: single v3 pipeline for all 20 (no hafs/riwayat branch)
    cli.py                    # REFACTOR: v3 flags + explain/list-rules/engine-info (Dev C)
    labels_ar.py              # KEEP (current uncommitted work); extend labels for new CLI output only
    harakat_embedder.py       # KEEP (kernel helper)
    letters_embedder.py       # KEEP (kernel helper)
    sifat_embedder.py         # KEEP (kernel helper)
    sifat_editor.py           # RETIRE (logic moved to kernel/sifat.py; compatibility shim re-export only)
    secondary_embedder.py     # RETIRE (logic moved to kernel/secondary.py; tables moved to rules/tables/base/wasl)
    tajweed_rules_embedder.py # RETIRE (legacy span applier + pause map -> kernel/tokenizer + layout)
  kernel/                     # NEW: procedural kernel (no rule-specific branches)
    __init__.py
    types.py                  # Token, Word, HarakaState, EffectiveAyah, AyahContext, CrossAyahCarry,
                              # RuleResult, EngineInfo, TraceEvent, TraceDocument, OptionalFace, RuleCatalogEntry
    layout.py                 # LayoutSpec, LAYOUT_V3 / v2 frozen specs, get_layout, layout_for(_v2), layout constants
    tokenizer.py              # parse_canonical, TokenStream, pause encoding helpers
    carrier.py                # single-carrier model (H-12), carrier roles
    keys.py                   # loose_key (_key), lex_key (_lex_key), stem_key, affixed match helper
    hints.py                  # HintsDoc schema/validation/remap, marker->hint helpers (build side)
    store.py                  # V3Store: offline read-only loader for data/engine + sifat.json; mapping helpers
    context.py                # AyahContext, CrossAyahCarry, context_for(...)
    effective.py              # EffectiveAyahBuilder (text + overlay cleanup + hints -> tokens/words)
    sifat.py                  # ProfileSifatEngine: base rāʾ/lām + profile tables (Warsh rāʾ tarqīq/lām taghlīẓ)
    secondary.py              # SecondaryEngine: parameterized stop/start mechanics for all 20
    encoding.py               # VectorEncoder + assemble_embedding (TajweedEmbedding)
    catalog.py                # rule catalog loader from compiled rulepack + RULE_CATALOG_DIRECTIONS
    trace.py                  # TraceCollector, trace serialization/validation
  dsl/                        # NEW: rule DSL loader/validator/compiler/evaluator
    __init__.py
    schema.py                 # schema version constants + JSON Schema documents loader
    models.py                 # RuleDoc, PredicateNode, Effect, Provenance, ProfileDoc, CompiledRulePack, ...
    loader.py                 # YAML -> models (PyYAML; dev/build only), JSON compiled loader (runtime)
    validator.py              # structural + semantic validation + lint L-01..L-22
    compiler.py               # compile rules/profiles/tables -> data/engine/*.json.gz; --check; hashes
    predicates.py             # closed predicate registry (name -> PredicateSpec + evaluator)
    effects.py                # closed effect registry (name -> EffectSpec + apply fn)
    conflicts.py              # exclusive-group/priority resolution, suppression trace
    evaluator.py              # RuleEngine: stage loop, predicate index, trace, RuleResult
    fixtures.py               # fixture runner (used by tests + `python -m tajweed_embeddings.dsl.fixtures`)
    rule_catalog.py           # validates catalog coverage of 34 vector rules
  riwayat/
    __init__.py               # REFACTOR: slim re-exports (registry, layout, v3 store API, mapping helpers)
    registry.py               # KEEP (20 IDs, aliases, qira'at; add rule_set/layout v3 metadata)
    layout.py                 # REFACTOR: thin compatibility re-export of kernel/layout.py
    data.py                   # RETIRE at runtime -> kernel/store.py (v2 loaders moved to build/legacy)
    engine.py                 # RETIRE (replaced by dsl/evaluator + kernel/tokenizer)
    normalize.py              # RETIRE from package -> src/tajweed_embeddings/build/normalize.py (build only)
    secondary.py              # RETIRE (merged into kernel/secondary.py)
    sifat.py                  # RETIRE (merged into kernel/sifat.py)
  build/                      # NEW: build-time-only tooling (not imported at runtime)
    __init__.py
    hashing.py                # sha256 helpers, canonical JSON, deterministic gzip
    rulepack.py               # build_rulepack CLI wrapper (`python -m tajweed_embeddings.build.rulepack --check`)
    normalize.py              # v3 raw -> canonical normalizer, QD1 canonicalizer (from riwayat/normalize.py)
    packs.py                  # build_v3_packs: 7 full packs -> data/engine/text/*.json.gz
    hafs_pack.py              # build_v3_hafs_pack: Hafs source -> data/engine/text/hafs.json.gz + hints
    overlays.py               # build_v3_overlays: rebase 12 overlays onto Hafs v3 -> data/engine/overlays/*.json.gz
    manifest.py               # aggregate hashes/counts -> data/engine/MANIFEST.json
  rules_gen/                  # RETIRE from runtime/package -> move verbatim to archive/rules_gen/ (not packaged)
  util/
    normalization.py          # KEEP (normalize_superscript_alef etc.)
    quran_download.py         # KEEP (dev tooling only)
    tanzil_to_json.py         # KEEP (dev tooling only)
```

### 2.2 Authoring tree (`rules/`, repository root)

```
rules/
  README.md
  schema/
    rule.schema.json          # tajweed-rule/1
    stages.schema.json        # tajweed-stages/1
    profile.schema.json       # tajweed-profile/1 (source)
    profile-compiled.schema.json  # tajweed-profile-compiled/1
    table.schema.json         # tajweed-table/1
    fixture.schema.json       # tajweed-fixture/1
    overlay.schema.json       # tajweed-overlay-source/1 / compiled
    pack.schema.json          # tajweed-v3-pack-1
    hints.schema.json         # tajweed-v3-hints-1
    rulepack.schema.json      # tajweed-rulepack/1
    trace.schema.json         # tajweed-trace/1
    engine-info.schema.json   # tajweed-engine-info/1
    manifest.schema.json      # tajweed-v3-manifest-1
  stages.yaml                 # frozen stage order + exclusive groups (§3.5)
  catalog.yaml                # 34 vector rules: category, description, allowed metadata keys, emitted-by rule ids
  rules/
    base/                     # shared 34-rule documents (owner: Dev C; ported from engine + classifier)
      madd.yaml  madd_farq.yaml  madd_allah.yaml  madd_muqattaat.yaml
      ghunnah.yaml  ghunnah_tafkheem.yaml  qalqalah.yaml  hamzat_wasl.yaml
      lam_shamsiyyah.yaml  silent.yaml  iqlab.yaml  ikhfa.yaml  ikhfa_shafawi.yaml
      idghaam_ghunnah.yaml  idghaam_no_ghunnah.yaml  idghaam_shafawi.yaml
      idghaam_mutajanisayn.yaml  idghaam_mutaqaribayn.yaml  idghaam_kabeer.yaml
      imala.yaml  taqlil.yaml  tas_heel.yaml  ishmam.yaml  sakt.yaml
      naql.yaml  hamza_ibdal.yaml  idkhal.yaml  silat_mim_jam.yaml
      ha_kinaya.yaml  lam_taghliz.yaml  optional_seen.yaml  optional_faces.yaml
    hafs/                     # Hafs-only rule documents (e.g. tasheel 41:44, imala 11:41, ishmam 12:11)
  profiles/
    hafs.yaml                 # owner: Dev B
    warsh.yaml qalun.yaml bazzi.yaml qunbul.yaml duri_abu_amr.yaml susi.yaml shubah.yaml
    hisham.yaml ibn_dhakwan.yaml khalaf_an_hamza.yaml khallad.yaml abu_al_harith.yaml
    duri_kisai.yaml ibn_wardan.yaml ibn_jammaz.yaml ruways.yaml rawh.yaml ishaq.yaml idris.yaml
  tables/
    base/                     # shared letter classes/sets, allah words, muqattaat, farq, pause precedence, wasl
    hafs/                     # sakt_positions, small_seen, imala_11_41, ishmam_12_11, tas_heel_41_44
    <riwayah>/                # per-riwayah lexical/madd/exception/sakt/face tables (19)
  overlays/                   # 12 overlay source docs (word_ops/delete_tokens/rule_ops/optional_faces)
  fixtures/
    <rule_id>.yaml            # or per-rule inline fixtures; sidecars validated by compiler
    hafs/                     # H-01..H-16 and Hafs profile fixtures (owner: Dev B)
    non_hafs/                 # 19-profile migration/fixture sets (owner: Dev C)
  rulepack.lock.json          # generated by compiler: rule_set_version, schema, hashes, counts, compiled artifact sha
```

### 2.3 Packaged runtime data (`src/tajweed_embeddings/data/`)

```
data/sifat.json               # KEEP (runtime table used by kernel sifat/letters/harakat)
data/engine/
  MANIFEST.json               # tajweed-v3-manifest-1: versions, file hashes, counts, provenance digests
  rulepack.json.gz            # compiled DSL: rules, stage order, predicate index, catalog, rule_id lock, sha
  profiles.json.gz            # 20 compiled profiles (features, enablement, madd policy, metadata, supported_rules,
                              #   optional-face catalog, overlay refs, conflicts, deferred, provenance)
  tables.json.gz              # compiled shared + per-riwayah tables (letter classes, lexical sets, locators, madd tables)
  text/hafs.json.gz           # v3 Hafs pack (tajweed-v3-pack-1)
  text/warsh.json.gz qalun.json.gz bazzi.json.gz qunbul.json.gz duri_abu_amr.json.gz susi.json.gz shubah.json.gz
  overlays/hisham.json.gz ... idris.json.gz   # 12 compiled overlays (tajweed-v3-overlay-1)
  NOTICE.md  sources.json     # provenance/legal (carried/updated from v2.3)
```

- The v2.3 `data/hafs/*.json.gz`, `data/riwayat/**`, and `rules_gen/rule_trees/*` stay in the repository as **build inputs/provenance**, but are excluded from the v3 wheel's `package-data` (replace globs in `pyproject.toml` with `data/sifat.json`, `data/engine/**`). Runtime reads only `data/sifat.json` + `data/engine/**`.
- `V3Store.resolve_data_dir`: override root first (`<data_dir>/engine/...` or `<data_dir>/...`), fallback per-file to packaged `data/engine/...` and `data/sifat.json`; never writes.

### 2.4 Existing-file disposition map

**`src/tajweed_embeddings/riwayat/`**

| File | Disposition | Target / notes |
|---|---|---|
| `__init__.py` | REFACTOR | Slim re-exports (registry, layout shim, v3 store/mapping helpers); keep public names used today |
| `registry.py` | KEEP | Add v3 engine/layout metadata to `get_base_info`; alias logic unchanged |
| `layout.py` | REFACTOR/MOVE | Core moves to `kernel/layout.py`; file becomes compat re-export; add `riwayat-v3-97` + frozen v2 specs + `get_layout`/`layout_for_v2` |
| `data.py` | SPLIT/RETIRE (runtime) | v3 loaders → `kernel/store.py`; `load_sifat`, `resolve_data_dir`, mapping helpers kept; v2 pack/overlay loaders → `build/legacy_v2.py` (build only) |
| `engine.py` | RETIRE | `Token`/`parse_canonical` → `kernel/types.py`/`kernel/tokenizer.py`; `_key`/`_lex_key` → `kernel/keys.py`; rule logic → `rules/rules/base/**` + `dsl/evaluator.py`; `RiwayahRulesProvider` deleted |
| `normalize.py` | MOVE | → `src/tajweed_embeddings/build/normalize.py` (build only); not packaged |
| `secondary.py` | RETIRE | Merged into `kernel/secondary.py` (parameterized; start-variant sifat re-eval applies to all 20 incl. Hafs) |
| `sifat.py` | RETIRE | Merged into `kernel/sifat.py` (profile-table-driven); `_stem_key` → `kernel/keys.py` |

**`src/tajweed_embeddings/embedder/`**

| File | Disposition | Target / notes |
|---|---|---|
| `embedding.py` | REFACTOR | Add `rule_set_version`, `engine_info`, `trace`; keep list behavior, `extend_segment`, `realize`, `words`, variants |
| `tajweed_embedder.py` | REFACTOR | Single v3 pipeline for all 20; remove `_is_legacy_hafs`/`_init_legacy_hafs`/`_init_riwayah` split and `_embed_segment` rule logic; keep public methods + add §1.3 ones |
| `cli.py` | REFACTOR | Keep all flags/exit codes + Arabic; add `--explain`, `--trace-level`, `--trace-format`, `--list-rules`, `--engine-info`, `--version` |
| `labels_ar.py` | KEEP | Current uncommitted work; extend rule/metadata labels if new CLI output needs them |
| `harakat_embedder.py` | KEEP | Kernel helper unchanged |
| `letters_embedder.py` | KEEP | Kernel helper unchanged |
| `sifat_embedder.py` | KEEP | Kernel helper unchanged |
| `sifat_editor.py` | RETIRE | Logic → `kernel/sifat.py`; keep a deprecated re-export shim only if external importers need it |
| `secondary_embedder.py` | RETIRE | Logic → `kernel/secondary.py`; constants → `rules/tables/base/wasl.yaml` etc. |
| `tajweed_rules_embedder.py` | RETIRE | Legacy span applier/pause map → `kernel/tokenizer.py` + `kernel/layout.py`; pause encoding in `kernel/encoding.py` |

**Other**

| Path | Disposition | Notes |
|---|---|---|
| `src/tajweed_embeddings/rules_gen/**` | RETIRE (move) | Move to `archive/rules_gen/`; exclude from package-data; no runtime/build path (history only) |
| `src/tajweed_embeddings/data/hafs/**`, `data/riwayat/**` | KEEP in repo, not packaged | v2 sources for v3 builds; v2.3 branch still ships them |
| `src/tajweed_embeddings/data/sifat.json` | KEEP | Runtime packaged table |
| `src/tajweed_embeddings/util/**` | KEEP | `normalization.py` reused; downloaders dev-only |
| `scripts/build_hafs_packs.py`, `build_riwayat_packs.py`, `build_riwayat_overlays.py`, `verify_riwayat_packs.py` | RETIRE on v3 (kept on v2 branches) | Replaced by `build/packs.py`, `build/hafs_pack.py`, `build/overlays.py`, `scripts/verify_v3.py` |
| `scripts/capture_hafs_golden.py` | KEEP on `release/v2.4` | Add `--update --change-manifest`; v3 uses it only to copy v2.2.1 baseline |
| `test/golden/hafs_golden.{json,npz}` | FROZEN v2.2.1 artifact (copy) | On v3 branch keep under `test/golden/v2_2_1/`; v3 goldens live under `test/golden/engine/` |

### 2.5 New module responsibilities (signatures)

| Module | Public names |
|---|---|
| `dsl/schema.py` | constants §1.2; `load_schemas()`; `validate_document(doc, schema_name)` |
| `dsl/models.py` | `RuleDoc`, `PredicateNode`, `Effect`, `Provenance`, `ReviewStatus`, `ProfileDoc`, `CompiledRulePack`, `CompiledProfile`, `TableDoc`, `OverlayDoc`, `FixtureDoc` |
| `dsl/loader.py` | `load_rule_docs(path) -> list[RuleDoc]`, `load_profile_doc(path) -> ProfileDoc`, `load_table_doc(path)`, `load_overlay_doc(path)`, `load_fixtures(path)`, `load_compiled_rulepack(data_dir=None) -> CompiledRulePack`; YAML import guarded (dev/build extra) |
| `dsl/validator.py` | `validate_rule_doc(doc) -> list[Issue]`, `validate_profile_doc(doc) -> list[Issue]`, `validate_table_doc(doc)`, `validate_overlay_doc(doc)`, `lint_rulepack(pack, profiles, tables) -> list[Issue]`, `Issue(level, code, message, path)` |
| `dsl/compiler.py` | `compile_all(rules_dir, out_dir) -> CompileReport`, `compile_rulepack(...)`, `compile_profiles(...)`, `compile_tables(...)`, `rulepack_sha256(pack) -> str`, `main(argv)` (`python -m tajweed_embeddings.dsl.compiler --check`) |
| `dsl/predicates.py` | `PREDICATES: dict[str, PredicateSpec]`, `PredicateSpec(name, arg_schema, fn, needs_selector=False)`, `SelectorSpec(same_word, skip_silent_seats, skip_pause, cross_ayah)` |
| `dsl/effects.py` | `EFFECTS: dict[str, EffectSpec]`, `EffectSpec(name, arg_schema, fn)`; `ValueExpr` resolution (`from_hint`, `from_profile`, `from_token`, `from_next_pronounced`) |
| `dsl/conflicts.py` | `resolve_stage(candidates, stage_spec) -> Resolution(winners, suppressed)`, `ExclusiveGroupSpec` |
| `dsl/evaluator.py` | `RuleEngine(rulepack, profile, tables, layout)`; `.apply(ayah: EffectiveAyah, context: AyahContext \| None = None, *, trace: str \| None = None) -> RuleResult`; `evaluate_stage(...)`; `RuleEvalState` |
| `dsl/fixtures.py` | `run_fixtures(rulepack, profiles, tables, fixture_docs, *, profiles_filter=None) -> FixtureReport`; `main(argv)` |
| `kernel/store.py` | `V3Store(data_dir=None)` methods: `manifest()`, `rulepack()`, `profile(id)`, `tables(id)`, `effective_text(id, sura, ayah)`, `hints(id, sura, ayah)`, `overlay_ops(id, sura, ayah)`, `optional_faces(id, sura, ayah)`, `hafs_ayahs_for(id, sura, ayah)`, `riwayah_ayahs_for_hafs(id, sura, hafs_ayah)`, `ayah_count(id, sura)`, `surahs(id)`, `sifat()`; all cached, offline/read-only |
| `kernel/effective.py` | `EffectiveAyahBuilder(store, profile, tables).build(sura, ayah, context=None) -> EffectiveAyah`; `.build_custom(text, riwayah, context=None)`; `.slice(ayah, token_range) -> EffectiveAyah` |
| `kernel/encoding.py` | `VectorEncoder(layout, helpers, sifat_engine).encode(ayah, result, *, add_end_pause=True) -> list[np.ndarray]`; `assemble_embedding(...) -> TajweedEmbedding` |
| `kernel/sifat.py` | `ProfileSifatEngine(tables, helpers).apply(embeddings, tokens, layout, *, word_last_indices=None, wasl_embeddings=None, stage="primary")` |
| `kernel/secondary.py` | `SecondaryEngine(profile, tables, layout).compute(embeddings, ayah, result, *, context=None) -> SecondaryVariants(stop_variants, start_variants)` |
| `kernel/trace.py` | `TraceCollector(level)`, `TraceDocument`, `trace_to_dict`, `validate_trace` |
| `kernel/catalog.py` | `rule_catalog() -> list[RuleCatalogEntry]`, `vector_rule_names()` |

---

## 3. Formal rule DSL contract

### 3.1 Documents and schema versions

All source documents are YAML in `rules/`; all runtime documents are compiled canonical JSON (gzipped, sorted keys, `mtime=0`) in `data/engine/`. Every document carries `schema:` matching a JSON Schema under `rules/schema/` with `additionalProperties: false` (except explicitly typed open maps such as `metadata` values).

| Document | `schema` | Notes |
|---|---|---|
| Rule document | `tajweed-rule/1` | One YAML document per rule (multiple `---` docs per file allowed) |
| Stages | `tajweed-stages/1` | Single `rules/stages.yaml` |
| Profile source | `tajweed-profile/1` | `profile_version: 2` |
| Profile compiled | `tajweed-profile-compiled/1` | In `data/engine/profiles.json.gz` |
| Table | `tajweed-table/1` | `kind` discriminates schema |
| Fixture | `tajweed-fixture/1` | Sidecar or inline |
| Overlay source/compiled | `tajweed-overlay-source/1` / `tajweed-v3-overlay-1` | 12 overlays |
| Pack | `tajweed-v3-pack-1` | 8 text packs |
| Hints | `tajweed-v3-hints-1` | Embedded in pack `hints` |
| Rulepack compiled | `tajweed-rulepack/1` | In `data/engine/rulepack.json.gz` |
| Trace | `tajweed-trace/1` | API/CLI output |
| Engine info | `tajweed-engine-info/1` | On embedder/embedding |
| Manifest | `tajweed-v3-manifest-1` | `data/engine/MANIFEST.json` |

Every rule document also carries `rule_set_version: "3.0.0"`; compilation fails if any document's `rule_set_version` differs from `rules/stages.yaml`.

### 3.2 Rule document format

Fields (schema `tajweed-rule/1`):

| Field | Type | Required | Meaning |
|---|---|---|---|
| `schema` | string | yes | `tajweed-rule/1` |
| `rule_set_version` | string | yes | `3.0.0` |
| `id` | string | yes | Stable unique rule id `<family>.<variant>` (e.g. `qalqalah.primary`); immutable once released |
| `stage` | enum | yes | One of the frozen stage ids in `stages.yaml` |
| `rule` | string | yes | Primary emitted vector rule name (must exist in layout `rule_names`); may be `null` for pure-metadata/hint rules |
| `priority` | int | no (0) | Higher wins inside an exclusive group; deterministic tie-break `id` ascending after compile check |
| `exclusive_group` | string / null | no | Group name declared in `stages.yaml` |
| `overrides` | list[string] | no | Rule ids this rule explicitly suppresses when both match in the same group (required to resolve equal-priority/declared conflicts) |
| `flag_scope` | `source` \| `span` | required when any `set_flag` | v3 rulepack accepts only `source` (lint L-11); `span` is reserved for the v2-compat compiler target |
| `when` | predicate AST | yes | Boolean `all`/`any`/`not`/`one_of` combinators over leaf predicates (§3.3); `{}` matches every token |
| `effects` | list[effect] | yes | At least one effect; closed vocabulary (§3.4) |
| `on_stop` / `on_start` | action map / null | no | Secondary macro actions compiled into stop/start effect tables (§3.7) |
| `provenance` | object | yes | `citations` (≥1), `confidence` (`high`/`medium`/`low`), `review` `{status, reviewer, date}`, `source_data` (list of hashes/paths), optional `layer` |
| `fixtures` | object / null | recommended | `{positive: [...], negative: [...]}`; sidecar may be used; lint requires ≥1 each (§3.11) |
| `deprecated_in` / `replaced_by` | string / null | no | Rule-id lifecycle (R-9) |
| `notes` | string | no | Review notes |

Rule ids are **not** per-riwayah. Riwayah differences are expressed via profile features/tables consumed by predicates (`profile_flag`, `profile_table`, `hint`, `word_in_table`, `locator_in_table`) and by `rule_enablement` in profiles. `riwayah_in` is not a rule predicate (lint L-21).

**Example 1 — qalqalah (core, explicit sukun):**

```yaml
schema: tajweed-rule/1
rule_set_version: "3.0.0"
stage: core_consonants
id: qalqalah.primary
rule: qalqalah
priority: 100
flag_scope: source
when:
  all:
    - letter_in_table: base/qalqalah_letters      # [ق, ط, ب, ج, د]
    - haraka_in: [sukun, sukun_zero]
effects:
  - set_flag: qalqalah
  - metadata: {qalqalah_kind: sughra}
provenance:
  citations: ["Shatibiyyah/Durrah; classical tajweed: qalqalah on sākin ق ط ب ج د"]
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
  source_data: ["data/sifat.json"]
fixtures:
  positive:
    - {sura: 112, ayah: 3, word_key: "يلد", letter: "د", expect_flags: [qalqalah]}   # يَلِدْ: د
    - {sura: 112, ayah: 3, word_key: "يولد", letter: "د", expect_flags: [qalqalah]}  # يُولَدْ: د
  negative:
    - {sura: 112, ayah: 1, word_key: "قل", letter: "ل", expect_flags: []}   # قُلْ: ل (no qalqalah)
    - {sura: 112, ayah: 1, word_key: "احد", letter: "د", expect_flags: []}  # أَحَدٌ primary; stop adds kubra
```

**Example 2 — idghām with source scope, target shadda, cross stop/start, metadata:**

```yaml
schema: tajweed-rule/1
rule_set_version: "3.0.0"
stage: idgham_detectors
id: idghaam_ghunnah.nun_tanwin
rule: idghaam_ghunnah
priority: 100
exclusive_group: nun_tanwin_target
flag_scope: source
when:
  all:
    - any:
        - {letter: ن, is_sakin: true}
        - {has_tanwin: true}
    - not: {sakt_between: true}
    - next_pronounced:
        same_word: false
        letter_in: [ي, ن, م, و]
        skip_silent_seats: true
effects:
  - set_flag: idghaam_ghunnah
  - add_shadda: {target: next_pronounced}
  - metadata: {idgham_target: {from_next_pronounced: letter}}
  - cross_stop: idghaam_ghunnah
  - cross_start: idghaam_ghunnah
  - on_stop:
      clear_flag: [idghaam_ghunnah]
      clear_metadata: [idgham_target]
  - on_start:
      clear_flag: [idghaam_ghunnah]
provenance:
  citations: ["All 20: nūn sākinah/tanwīn before يرملون with ghunnah; v3 source flag scope"]
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
fixtures:
  positive:
    - {sura: 99, ayah: 7, word_key: "خيرا", letter: "ر", riwayat: [hafs], expect_flags: [idghaam_ghunnah]}   # tanwīn before ي (next word)
  negative:
    - {sura: 2, ayah: 2, word_key: "هدى", letter: "د", riwayat: [hafs], expect_no_flags: [idghaam_ghunnah]}  # emits idghaam_no_ghunnah instead
```

**Example 3 — madd munfasil (priority chain, `on_stop` macro, profile madd policy):**

```yaml
schema: tajweed-rule/1
rule_set_version: "3.0.0"
stage: madd_classification
id: madd_munfasil.carrier
rule: madd_munfasil
priority: 80
exclusive_group: madd_class
flag_scope: source
when:
  all:
    - is_madd_carrier: true
    - word_position: last
    - next_pronounced:
        same_word: false
        letter_in_table: base/qat_hamza_letters
        allow_next_ayah_context: true
effects:
  - set_flag: madd_munfasil
  - cross_stop: madd_munfasil
  - on_stop: {clear_flag: [madd_munfasil], set_flag: [madd_2]}
  - metadata: {madd_kind: munfasil}
provenance:
  citations: ["All 20: madd munfaṣil; counts in profile madd_policy"]
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
fixtures:
  positive:
    - {sura: 2, ayah: 4, word_key: "بما", letter: "ا", expect_flags: [madd_munfasil]}   # بِمَا -> أُنزِلَ
  negative:
    - {sura: 2, ayah: 2, word_key: "فيه", letter: "ي", expect_no_flags: [madd_munfasil]}   # فِيهِ (next word has no hamza)
```

(In `stages.yaml`, `madd_class` lists the priority order `madd_6 > madd_muttasil > madd_munfasil > madd_badal > madd_2`; the compiler checks that declared priorities are unique and consistent with that order.)

**Example 4 — silent bare long vowel before hamzat waṣl (unified scope incl. `ي/ٰ` and next-āyah):**

```yaml
schema: tajweed-rule/1
rule_set_version: "3.0.0"
stage: core_consonants
id: silent.bare_long_vowel
rule: silent
priority: 100
flag_scope: source
when:
  all:
    - letter_in: [ا, ى, ي, ٰ]
    - haraka: null
    - not: {is_tanwin_seat: true}
    - not: {is_word_seat_before_dagger: true}      # single carrier model: seat before ٰ is not a carrier
    - next_pronounced:
        same_word: false
        letter: ٱ
        skip_silent_seats: true
        skip_pause: true
        allow_next_ayah_context: true
effects:
  - set_flag: silent
  - cross_stop: silent
  - on_stop: {clear_flag: [silent], set_flag: [madd_2]}
provenance:
  citations: ["Hafs/20 riwayat: long vowel before hamzat waṣl is silent in waṣl, natural madd at waqf"]
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
fixtures:
  positive:
    - {sura: 2, ayah: 11, word_index: 5, letter_offset: 1, expect_flags: [silent, madd_2]}
    - {sura: 2, ayah: 256, word_index: 2, letter_offset: 1, expect_flags: [silent, madd_2]}
    - {sura: 79, ayah: 16, riwayat: [ibn_wardan, ibn_jammaz, ruways, rawh], word_key: "طوى", letter_offset: 3, expect_flags: [silent, madd_2]}
  negative:
    - {sura: 2, ayah: 2, word_index: 5, letter_offset: 1, expect_no_flags: [silent]}   # tanwīn seat rule
```

**Example 5 — Hafs four-sakt position (table-gated; profile data; blocks cross-word idghām):**

```yaml
schema: tajweed-rule/1
rule_set_version: "3.0.0"
stage: profile_usul
id: sakt.four_hafs
rule: sakt
priority: 100
flag_scope: source
when:
  all:
    - profile_flag: {path: features.sakt.four_hafs, eq: true}
    - locator_in_table: {table: hafs/sakt_positions, kind: four_hafs}
effects:
  - set_flag: sakt
  - metadata: {sakt_kind: four_hafs}
provenance:
  citations: ["Hafs ʿan ʿĀṣim: sakt at 18:1, 36:52, 75:27, 83:14"]
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
fixtures:
  positive:
    - {sura: 18, ayah: 1, last_word: true, last_letter: true, riwayat: [hafs], expect_flags: [sakt], expect_metadata: {sakt_kind: four_hafs}}
    - {sura: 83, ayah: 14, word_key: "بل", letter: "ل", riwayat: [hafs], expect_flags: [sakt]}
  negative:
    - {sura: 2, ayah: 2, word_key: "هدى", letter: "ى", riwayat: [hafs], expect_no_flags: [sakt]}
```

(`last_word: true` / `last_letter: true` resolve to the last word / last filtered letter of the ayah or word — see fixture schema §3.11. All locators are resolved and asserted against effective text at compile time.)

**Example 6 — hint-driven rule (naql acceptor + hamza; cross stop/start restore maps):**

```yaml
schema: tajweed-rule/1
rule_set_version: "3.0.0"
stage: hamza_transforms
id: naql.acceptor
rule: naql
priority: 90
flag_scope: source
when:
  all:
    - hint: {kind: naql, field: role, eq: acceptor}
effects:
  - set_flag: naql
  - haraka_override: {value: {from_hint: haraka}, target: source}
  - cross_stop: naql
  - stop_restore_haraka: sukun
  - metadata: {naql_role: acceptor}
  - on_stop: {clear_flag: [naql], clear_metadata: [naql_role]}
provenance:
  citations: ["Warsh ʿan Nāfiʿ (Azraq/Shatibiyyah): naql of hamza vowel to preceding sākin"]
  confidence: medium
  review: {status: ai_drafted, reviewer: null, date: null}
fixtures:
  positive:
    - {sura: 23, ayah: 1, riwayat: [warsh], word_key: "قد", letter: "د", expect_flags: [naql], expect_haraka: "fatha"}
  negative:
    - {sura: 23, ayah: 1, riwayat: [hafs], word_key: "قد", letter: "د", expect_no_flags: [naql]}
```

### 3.3 Predicate vocabulary (closed; `dsl/predicates.py`)

Combinators: `all: [P...]`, `any: [P...]`, `not: P`, `one_of: [P...]` (exactly one true). A predicate leaf is a mapping `{name: arg}` or a typed object; the validator rejects unknown names/keys (L-06). Every leaf evaluated during a trace records its boolean result.

**Token predicates**

| Predicate | Argument | Semantics |
|---|---|---|
| `letter` / `letter_in` | glyph / list | Token letter equals / is in set |
| `letter_in_table` | table id | Token letter ∈ compiled letter set |
| `letter_class` | class name | Token letter ∈ class table (heavy, qalqalah, ikhfa, idgham_ghunnah, idgham_no_ghunnah, sun, throat, isti_la, …) |
| `haraka` / `haraka_in` | state or `null` / list | Base haraka state (shadda handled separately) |
| `has_shadda` / `has_tanwin` | bool | Shadda / tanwīn present |
| `is_sakin` / `is_moving` | bool | Base in {sukun, sukun_zero} / has short vowel or tanwīn |
| `is_madd_carrier` | bool | Kernel carrier predicate under profile carrier policy (single carrier: dagger alif primary; `ى/ي` seat before ٰ is not a carrier) |
| `is_madd_letter` | bool | Letter is in `{ا, و, ي, ى, ٰ, ۥ, ۦ}` per carrier table |
| `carrier_role` | `primary`\|`seat`\|`silah_glyph` | Role assigned by `kernel/carrier.py` |
| `is_silent_seat` / `is_tanwin_seat` | bool | Kernel-marked silent/tanwīn seat (`ا/ى` after fatḥatān) |
| `is_hamza_qat` / `is_hamzat_wasl` / `is_hamza_ibr` | bool | Hamza class membership |
| `is_silent_circle` | bool | Letter followed by `۟` (sukun-zero circle) |
| `is_nun_sakin_or_tanwin` | — | Convenience composite (validated expansion in compiler) |
| `word_position` | `first`\|`last`\|int | Position in word (0-based; negative from end allowed? no: use `first`/`last`) |
| `pos_in_word` | int or `{min,max}` | Integer position |
| `word_letter_count` | int or `{min,max}` | Letters in word |
| `is_shadda_target` | bool | Target received `add_shadda` earlier in the pipeline |
| `is_letter_variant` | `small_seen` etc. | Kernel letter-variant tag (from hints/tables) |
| `pause_category` / `pause_category_in` | int / list | Encoded pause category after this token (precedence table, §5) |
| `sakt_between` | bool | Profile sakt table has a break between this token and the next pronounced token (evaluated from profile data, stage-independent) |

**Context/selector predicates** — a selector object accepts any token predicates plus `same_word` (default `false`), `skip_silent_seats` (default `true`), `skip_tanwin_seats` (default `true`), `skip_pause` (default `true`), `allow_next_ayah_context` (default `false`; requires `cross_ref` lint flag), `offset` (int, for non-pronounced token addressing):

| Predicate | Argument | Semantics |
|---|---|---|
| `prev` / `next` | selector | Nearest token matching selector relative to source token; skips non-pronounced seats/pause by defaults; crosses words unless `same_word: true`; crosses āyah boundary only if `allow_next_ayah_context: true` |
| `prev_pronounced` / `next_pronounced` | selector | Same, restricted to pronounced tokens (skips silent seats, tanwīn seats, pause glyphs; aliases with documented defaults) |
| `precedes_hamzat_wasl` / `follows_hamzat_wasl` | bool | Immediate boundary relation to `ٱ` |
| `next_ayah_starts_with` / `prev_ayah_ends_with` | list of glyphs | Cross-ayah context from `AyahContext` |
| `is_first_in_word` / `is_last_in_word` | bool | Word boundary flags |

**Profile/hints predicates**

| Predicate | Argument | Semantics |
|---|---|---|
| `profile_flag` | path or `{path, eq}` | Compiled profile feature value at dotted path (e.g. `features.badal.enabled`) |
| `profile_table` | `{table, contains}` | Membership/lookup in a compiled profile table |
| `hint` | `{kind, ...match}` | Current token has a matching typed hint (`role`, `field`, `eq`, or `has`) |
| `madd_policy` | `{rule, includes: n}` | Profile madd policy permits count (rare; metadata validation) |

**Lexical/special predicates**

| Predicate | Argument | Semantics |
|---|---|---|
| `word_matches` | list of words | Exact strict `lex_key` match (never substring). Loader normalizes every entry through `_lex_key` |
| `word_matches_affixed` | `{words, prefix_table, suffix_table}` | Strict `lex_key` with closed prefix (و ف ب ل ك) + closed suffix/pronominal set from tables (mirrors `_key_matches`); no fuzzy matching |
| `word_in_table` | table id | Strict lexical set compiled to a hash set |
| `locator_in_table` | `{table, kind?}` | Current `(sura, ayah)` + resolved `(word, letter_offset)` matches a compiled locator row |
| `locator` | `"sura:ayah[:word]"` | Inline locator (allowed for rules; fixtures prefer this) |
| `muqattaat_word` / `in_muqattaat_surah` | bool | Muqattaat table membership / surah guard from table |
| `is_farq_word` / `is_allah_word` | bool | Table-backed special-word predicates |
| `next_letter_in_table` | table id | Next pronounced letter ∈ table (e.g. ikhfāʾ set; Abu Jaʿfar غ/خ) |
| `exception_match` | `{table, stem: bool}` | Profile exception table match (strict key or consonantal `stem_key`) |
| `word_prefix` / `word_suffix` | list | Closed affix match through `kernel/keys.py` (no arbitrary substring) |

**Selector semantics (normative):**
- `next_pronounced` defaults: `same_word: false`, `skip_silent_seats: true`, `skip_tanwin_seats: true`, `skip_pause: true`, `allow_next_ayah_context: false`. Crossing an āyah boundary without `allow_next_ayah_context: true` returns `no match` (predicate false).
- "Pronounced" means a token that is not a tanwīn seat, is not marked `silent` by kernel seat detection before rule evaluation, and is not a pause glyph. Nūn sākinah/tanwīn rules address the consonant carrying the tanwīn; the tanwīn seat is skipped.
- When a rule matches a cross-ayah transition, the evaluator requires `ayah_context.has_next` and reads `next_text`; if absent (surah end / custom text), the predicate is false (no fabricated context).
- `sakt_between` reads the profile's resolved sakt table for the pair `(prev_token, next_pronounced)` and is available before `profile_usul` so idghām rules can use `not: {sakt_between: true}`.

### 3.4 Effect vocabulary (closed; `dsl/effects.py`)

Every effect accepts optional `target:` = `source` (default) | `next_pronounced` | `prev_pronounced` | `{offset: n}` (same word; out-of-range → compile error) | `span` (only in v2-compat target). Shorthand single-key mapping `set_flag: ghunnah` is normalized to `{op: set_flag, rule: ghunnah, target: source}`.

| Effect | Argument | Semantics |
|---|---|---|
| `set_flag` | rule name | Set rule bit at target token (`1.0`). Rule must exist in layout (L-03) |
| `clear_flag` | rule name | Clear rule bit at target token (explicit, trace-recorded) |
| `flag_scope` | `source`\|`span` | Required on rules with `set_flag`; v3 only `source`; `span` rejected by v3 compiler (L-11) |
| `haraka_override` | state or `null` (or `ValueExpr`) | Replace target haraka slice (state names from `HarakatEmbedder.states` + composed shadda states; `null` = zero vector) |
| `add_shadda` | `{target: next_pronounced}` | Compose target haraka into its `_shadda` state via kernel table (idghām target). Trace records both source flag and target override |
| `set_sifat_bit` | `{bit: isti_la, value: 0\|1}` | Only `isti_la` mutable in v3; applied at sifat stage (Warsh lām taghlīẓ / rāʾ). Prefer kernel sifat tables |
| `set_letter` | glyph | **Build-time only** (normalize stage docs); validator rejects inside runtime rulepack |
| `cross_stop` / `cross_start` | rule name | Add rule to `RuleResult.cross_stop`/`cross_start` sets at target token (converted to indices by kernel for secondary) |
| `stop_restore_haraka` / `start_restore_haraka` | state or `{from_hint: field}` | Record restore haraka for stop/start variants (§3.7) |
| `next_cross_start` / `next_haraka_override` | rule name / state\|null | Cross-āyah carry into next ayah (`RuleResult.next_cross_start`, `.next_haraka_overrides`) |
| `metadata` | `{key: ValueExpr}` | Add `rule_metadata[target][key]`; keys closed per catalog (`sakt_kind`, `ishmam_kind`, `ikhfa_target`, `iqlab_target`, `idgham_target`, `imala_kind`, `carrier`, `r_imala`, `ha_kinaya_kind`, `idkhal_count`, `two_hamza_face`, `two_word_hamza`, `ibdal_kind`, `silat_kind`, `small_seen`, `rawm_ishmam`, `qalqalah_kind`, `madd_kind`, `naql_role`, `ha_sakt`, `ghunnah_kind`, `farsh_rule`, `waqf_hamza`, `stop_imala_ha_tanith`, `sakt_kind`). Values typed by schema |
| `on_stop` / `on_start` | action map `{clear_flag: [], set_flag: [], haraka_override: ..., metadata: {...}, clear_metadata: []}` | Compiles into secondary-stage action tables; evaluated on variants in word order; trace emits `stage: secondary_stop/secondary_start` |
| `add_optional_face` | face entry (schema §3.8) | Adds an optional face entry at target token; engine dedupes per `(idx, rule)` keeping engine-canonical first |
| `suppress` | `{rule_id, mode: clear\|block}` | Dynamic suppression of another rule id at same token |
| `ValueExpr` | literal \| `{from_hint: field}` \| `{from_profile: path}` \| `{from_token: field}` \| `{from_next_pronounced: field}` \| `{from_prev_pronounced: field}` | Typed value resolution for metadata/haraka overrides |

**Metadata key policy:** keys are enumerated in `rules/catalog.yaml` per vector rule; the compiler rejects unknown keys/type mismatches (L-10). Existing v2.3 metadata keys remain valid; `iqlab_target` and `ghunnah_kind`, `madd_kind`, `naql_role`, `ha_sakt` are additive.

### 3.5 Ordered stages (frozen in `rules/stages.yaml`)

Kernel pre-stages (not DSL): `normalize` → `parse` (build-time normalization + runtime tokenization, carrier/seat marking, hint attachment).

| Order | Stage id | Purpose | Mode / notes |
|---:|---|---|---|
| 0 | `hints` | Apply typed hints: non-madd flags, haraka, cross/restore, metadata, faces; hint-driven `set_letter` never at runtime | accumulate |
| 1 | `hamza_transforms` | two-hamza faces (tashīl/idkhāl/ibdāl), hamza ibdāl, naql, two-word hamza | accumulate; exclusive groups per policy |
| 2 | `muqattaat` | Muqattaat detection/sakt flags; madd flags are decided in stage 3 via `muqattaat_word` | accumulate |
| 3 | `madd_classification` | Single winning madd class per carrier; exclusive group `madd_class`; all madd flags (incl. hint-triggered Allāh, farq, silah, badal, two-hamza ibdāl) decided here | exclusive group `madd_class` |
| 4 | `core_consonants` | Ghunnah/ghunnah_tafkheem, qalqalah, hamzat_wasl, lam_shamsiyyah, silent variants, tanwīn seat, mīm/nūn sākinah core (iqlab, idghām ghunnah/no-ghunnah, ikhfāʾ, izhār) | accumulate; exclusive group `nun_tanwin_target` / `mim_sakin_target` |
| 5 | `idgham_detectors` | Pair-table idghām (mutajānisayn/mutaqāribayn), lam-rā, Susi kabīr, Yaʿqub whitelist, fixed positions, sakt-blocked | accumulate |
| 6 | `profile_usul` | silat mīm, hāʾ kināya (sukun/damma), ishmām, sakt features, lām taghlīẓ flag, rāʾ tarqīq flag | accumulate |
| 7 | `overlay_ops` | Overlay `rule_ops` data layer (`set`/`clear`/`override_haraka`), explicit locators, provenance layer | data_layer |
| 8 | `optional_faces` | Profile/overlay face catalog merge + dedupe `(idx, rule)`, engine-canonical first | accumulate |
| 9 | `secondary_stop` | Stop-variant mechanics + `on_stop` actions (§3.7) | secondary |
| 10 | `secondary_start` | Start-variant mechanics + `on_start` actions | secondary |

Kernel post-stages: `sifat_eval` (`kernel/sifat.py`) → `vector_encoding` (`kernel/encoding.py`).

Compilation rejects: stage not declared; rule order dependency outside declared stages; `set_flag` with missing `flag_scope`; `span` scope in v3; `set_letter` outside normalize/build docs; madd priority order inconsistent with stage exclusive group.

### 3.6 Priority, exclusive groups, conflicts, layering

- Within a stage, matching rules **accumulate** effects unless they share an `exclusive_group` declared in `stages.yaml`.
- Inside an exclusive group: the matching rule with the highest `priority` wins; if a tie exists, the compiler requires that one rule declares `overrides: [other_rule_id]` for each tied competitor, otherwise compile error. The losing match is recorded in the trace as `matched: true, suppressed_by: <winner_rule_id>` and its effects are not applied.
- `overrides` also resolves declared semantic conflicts across groups within a stage (`suppress: {rule_id, mode: clear|block}`). `clear_flag` is always explicit and trace-recorded; cross-stage flag effects never silently overwrite earlier stages. Later `set_flag` on an already-set bit is a no-op recorded as `already_set`.
- **Layering order** is strict: base rules → qira'ah/riwayah profile (features, enablement, tables) → tariq/overlay data (`overlay_ops` stage) → optional faces. Every overlay op carries `mode` and `layer` provenance; no implicit last-write wins.
- `madd_class` canonical priority order (enforced at compile): `madd_6` (100) > `madd_muttasil` (90) > `madd_munfasil` (80) > `madd_badal` (70) > `madd_2` (10). `madd_badal` may co-set `madd_2` in the same winner's effects; `madd_246` is secondary-stop only.
- Deterministic application order inside a stage: rules sorted by `(priority desc, id asc)`; tokens iterated by filtered index; set-valued results sorted.

### 3.7 Cross-word stop/start, restore maps, cross-āyah carry

- `cross_stop: R` at token i means: when reciting the stop variant of the word containing i, rule R is removed from that token (base secondary mechanic) and the rule's `on_stop` actions run. `cross_start: R` at token i means the word containing i is affected when starting there (clear flags/shadda).
- Restore maps: `stop_restore_haraka` / `start_restore_haraka` fill `RuleResult.stop_restore_haraka` / `.start_restore_haraka`, consumed by `kernel/secondary.py` in order: base stop mechanics → restore haraka/clear flags → profile/tables patch (naql, idghām kabīr, silat mīm, hāʾ ṣila, un-silence `ا/ى/ي/ٰ`) → sifat re-eval → start vocalization → start restore → start sifat re-eval (all 20, fixes H-04).
- `on_stop`/`on_start` macros compile into `data/engine/rulepack.json.gz` action tables keyed by rule id; the secondary engine applies them deterministically. Base stop mechanics (9 steps from `SecondaryPhonemeEmbedder._stop_word`) and start mechanics (2 steps from `_start_word`) remain kernel mechanics, parameterized by profile tables (`wasl_kasra_nouns`, `wasl_damma_exceptions`, `wasl_lam_verbs`, `qalqalah_letters`, `waqf_tarqeeq_raa_words`, `silat_mim`, `hamzat_wasl_vowels`, `pause_precedence`).
- Cross-āyah: `RuleResult.next_cross_start` and `.next_haraka_overrides` are carried in `CrossAyahCarry` only within one sequential `text_to_embedding` call chain (single ayah / count / full surah); calls are stateless. Start-variant clearing of a written idghām shadda uses `cross_start`; stop clears `cross_stop`. Cross-ayah context is read from the profile's effective text (`AyahContext.prev_text/next_text`), never fabricated.
- `madd_246` is declared only via `on_stop`/secondary mechanics; never set in primary.

### 3.8 Optional faces, metadata, hints

**Optional face entry** (identical schema in profile catalog, overlay, effect, and `TajweedEmbedding.optional_faces`):

```yaml
optional_faces:
  - locator: {sura: 2, ayah: 6, word: "ءَامَن", letter_offset: 0}
    rule: two_hamza
    faces:
      - {name: ibdal_single, madd: 6, flags: {hamza_ibdal: 1, madd_6: 1}, haraka: null, text: null, metadata: {two_hamza_face: ibdal_single}}
      - {name: tashil, madd: 0, flags: {tas_heel: 1}, haraka: null, text: null, metadata: {two_hamza_face: tashil}}
    default_face: ibdal_single
    confidence: high
    source: "Q1 raw + QD1; Shatibiyyah"
    layer: overlay
```
Rules: face flags must be valid layout rule names; `default_face` must exist; the default face's flags must equal the base vector flags at that token; face `text` skeleton must equal the effective word skeleton; entries dedupe by `(resolved_token_idx, rule)` with engine-canonical first; `source` and `confidence` required. Compiled entries store resolved `(sura, ayah, word_idx, letter_offset, token_idx)` locators (no fuzzy catalog matching — `_catalog_match_quality` is retired, E-06).

**Hints** (`tajweed-v3-hints-1`, per āyah, indices are 0-based filtered-letter indices of the effective text, validated in range at build and load):
`{version: "v3-hints-1", records: [{kind, letter_index, ...}]}`. Kinds:

| kind | fields | consumed by |
|---|---|---|
| `two_hamza` | `first, second (or null), face, idkhal, carrier (or null), madd_rule (or null), madd_count (or null)` | `hamza_transforms` rules |
| `hamza_ibdal` | `letter, kind: sakin\|moving` | `hamza_transforms` |
| `naql` | `acceptor, hamza, haraka, role` | `hamza_transforms` / hints |
| `imala` / `taqlil` | `letter`, optional `carrier`, `kind` | `imala`/`taqlil` rules |
| `ishmam` | `letter, kind: qaf\|sad_zay\|word_12_11` | `profile_usul` |
| `idgham_kabeer_restore` | `letter, haraka` | `profile_usul` (restore map) |
| `small_seen` | `letter, default_face, alt_face` | `optional_seen` + faces |
| `sakt` | `letter, kind` (only where text-invisible) | `sakt` rules |
| `fixed_flags` | `{letter, flags: {rule: 1}, metadata, source}` | pre-validated facts applied in `hints` stage as `pre_asserts` (validator checks flags exist in layout and source is non-empty); rules may clear/suppress them |
| `fix` | (build-time resolver metadata) | build only; not present in runtime packs |

`hint` predicate matches records by kind + fields. Hints are **data**; no hint→effect logic lives in kernel except schema validation and pre-assert plumbing.

### 3.9 Profile and table schemas

**Profile source (`tajweed-profile/1`, `profile_version: 2`)** fields:

| Field | Description |
|---|---|
| `schema`, `profile_version`, `rule_set_version`, `id`, `layout_version` | Header (`layout_version: riwayat-v3-97`) |
| `metadata` | qiraah/rawi/tariq/support_level/ayah_count/ayah_numbering/text_source/license/citations/confidence/limitations/conflicts/source_version/text_sha256 |
| `madd_policy` | `{madd_munfasil, madd_muttasil, madd_badal, madd_6, madd_246, silat}` each `{counts: [...], default: int, scope?: str}`; farq uses `madd_6`; optional additive `farq` note allowed |
| `features` | Typed feature map: `two_hamza`, `badal`, `naql`, `ibdal`, `sakt`, `ishmam`, `idgham`, `silat_mim`, `ha_kinaya`, `imala`, `lam_taghliz`, `ra_tarqiq`, `small_seen`, `muqattaat`, `farq`, `ghunnah_tafkheem`, `pause_map`, `basmala_policy`, `juncture_mode`, `secondary_features`, `juncture_faces`, `eight_to_nine_faces`, `basmala_juncture` |
| `rule_enablement` | `{default: true or false, enable: [rule_id], disable: [rule_id], table_overrides: {rule_id: {table override refs}}}` — explicit rule gating; compiled to `enabled_rule_ids` |
| `tables` | List/refs of table ids from `rules/tables/**` (resolved at compile; missing/unused table = error) |
| `optional_faces` | Profile face catalog (locators; §3.8) |
| `overlay` | Overlay file ref (12 overlay profiles) or null (full packs/Hafs) |
| `supported_rules` | **Derived at compile** (emitted-rule audit + enabled rule doc coverage); hand-written list in source is forbidden (lint) — source may omit; compile writes the computed list to compiled profile |
| `rule_confidence`, `rule_citations`, `conflicts`, `deferred_rules`, `provenance`, `farsh_overlay_coverage` | Provenance/honesty fields; every emitted rule must have confidence + ≥1 citation |

Compiled profile (`tajweed-profile-compiled/1`) adds `hash` (sha256 of canonical source resolution), `enabled_rule_ids`, `resolved_tables` (id → digest + inlined values), `supported_rules` computed, `overlay_ref` + hash.

**Example — Hafs profile (excerpt; full file owned by Dev B):**

```yaml
schema: tajweed-profile/1
profile_version: 2
rule_set_version: "3.0.0"
layout_version: riwayat-v3-97
id: hafs
metadata:
  qiraah: asim
  rawis: [hafs]
  tariq: shattibiyyah
  support_level: full
  ayah_count: 6236
  ayah_numbering: hafs
  text_source: hafs-uthmani-v3
  license: "see NOTICE.md"
  citations: [{source: "Tanzil Hafs ʿan ʿĀṣim (Uthmani)", note: "v3 canonical normalization"}]
madd_policy:
  madd_munfasil: {counts: [4, 5], default: 4}
  madd_muttasil: {counts: [4, 5], default: 4}
  madd_badal: {counts: [2], default: 2}
  madd_6: {counts: [6], default: 6}
  madd_246: {counts: [2, 4, 6], default: 2}
  silat: {counts: [0], default: 0}
features:
  two_hamza: {policy: tahqiq, exceptions: [], two_word: tahqiq}   # 41:44 tas_heel handled by hafs/tas_heel_41_44
  badal: {enabled: false}
  naql: {enabled: false}
  ibdal: {sakin: none, moving_words: [], exceptions: []}
  sakt: {four_hafs: true, sakin_before_hamza: false, al: false, shay: false, muqattaat: false}
  ishmam: {word_12_11: true, qaf_enabled: false, sad_zay_words: [], sad_before_dal: false}
  idgham: {lam_ra: true, dhal_ta: true, lam_ta: false, dhal_jim: false, general_kabeer: false}
  silat_mim: {mode: none, counts: [0]}
  ha_kinaya: {damma_policy: none}
  imala: {enabled: true, kind: kubra, word_rules: [{locator: "11:41", kind: kubra, r_imala: true}]}
  lam_taghliz: {enabled: false}
  ra_tarqiq: {enabled: false}
  small_seen: {enabled: true}
  muqattaat: {policy: canonical}
  farq: {enabled: true}
  ghunnah_tafkheem: {heavy_ikhfa: true, shadda_heavy: false}
tables:
  - base/qalqalah_letters
  - base/ikhfa_letters
  - base/idgham_ghunnah_letters
  - base/idgham_no_ghunnah_letters
  - base/heavy_letters
  - base/allah_words
  - base/muqattaat
  - base/farq_positions
  - base/pause_precedence
  - base/wasl
  - base/sifat_policy.base
  - hafs/sakt_positions
  - hafs/small_seen
  - hafs/imala_11_41
  - hafs/ishmam_12_11
  - hafs/tas_heel_41_44
rule_enablement:
  default: true
  disable:
    - ghunnah_tafkheem.shadda_heavy
    - madd_badal.warsh
    - naql.acceptor
    - naql.hamza
    - idghaam_kabeer.susi_general
    - lam_taghliz.warsh
    - silat_mim_jam.always_2
    - silat_mim_jam.before_hamza
    - ha_kinaya_damma.three_words
    - ha_kinaya_damma.after_sakin_ya
    - idkhal.two_hamza
    - taqlil.carrier_hint
```

**Table kinds (`tajweed-table/1`)**: `letter_set`, `letter_classes`, `lexical_set` (strict `lex_key` values), `locator_set` (sura/ayah + word key + `letter_offset` + expected `letter` + optional `kind`/`rule`/`metadata`; compiled per profile to token indices and asserted at build), `madd_table` (`{letter: rule}` or patterns with profile overrides), `word_rule_list`, `exception_list`, `sakt_positions` (`kind: four_hafs|sakin_before_hamza|al|shay|muqattaat`), `fixed_positions`, `optional_face_catalog`, `pause_precedence`, `wasl_tables`, `sifat_policy`, `small_seen`.

Locator rows resolve **per profile at compile time** against that profile's effective text: fields `{sura, ayah, word_key (strict lex key), word_occurrence (default 0), letter_offset (0-based within word), letter (asserted glyph), …}`. If the assertion fails for a profile that includes the table, compilation fails with a precise locator error (no silent guessing). Tables may restrict rows by profile (`profiles: [warsh]`) or be included only by specific profiles.

**Example — canonical muqattaat table (decision §5.2):**

```yaml
schema: tajweed-table/1
id: base/muqattaat
kind: madd_table
letters:
  "2": [ح, ي, ط, ه, ر]
  "6": [ل, م, ص, ك, ع, س, ق, ن]
  "0": [ا]
notes: "Canonical Hafs convention; profiles may override by table."
```

**Example — Hafs sakt locators:**

```yaml
schema: tajweed-table/1
id: hafs/sakt_positions
kind: locator_set
entries:
  - {sura: 18, ayah: 1, word_key: "عوجا", word_occurrence: 0, letter_offset: 3, letter: "ا", kind: four_hafs}
  - {sura: 36, ayah: 52, word_key: "مرقدنا", word_occurrence: 0, letter_offset: 5, letter: "ا", kind: four_hafs}
  - {sura: 75, ayah: 27, word_key: "من", word_occurrence: 0, letter_offset: 1, letter: "ن", kind: four_hafs}
  - {sura: 83, ayah: 14, word_key: "بل", word_occurrence: 0, letter_offset: 1, letter: "ل", kind: four_hafs}
```

### 3.10 Overlays / farsh schema

Source `tajweed-overlay-source/1` (compiled `tajweed-v3-overlay-1` in `data/engine/overlays/<id>.json.gz`):

```yaml
schema: tajweed-overlay-source/1
id: hisham
base: hafs
profile_ref: hisham
word_ops:                       # materialized at EffectiveAyah build time (build-time semantics)
  - locator: {sura: 2, ayah: 125, word_key: "ابرهم", word_occurrence: 0}
    old_tokens: [...]
    new_tokens: [...]
    provenance: {source: "QD1 ...", confidence: high}
delete_tokens:
  - {sura: 1, ayah: 1, word_key: "بسم", word_occurrence: 0, token_range: [0, 3], source: "QD1"}
rule_ops:                       # applied as data at stage overlay_ops (set | clear | override_haraka)
  - {locator: {sura: 2, ayah: 13, word_key: "ولا", word_occurrence: 0, letter_offset: 0},
     rule: hamza_ibdal, mode: set, metadata: {two_word_hamza: ibdal_waw},
     layer: overlay, source: "Q2 2:13", confidence: high}
optional_faces: [...]           # exact locator entries (§3.8)
conflicts: [...]
limitations: [...]
```

- `word_ops`/`delete_tokens` apply to the **Hafs v3 effective text** at build/load (`kernel/effective.py`), validated token-by-token (`old_tokens` must match); unmatchable ops fail the build (`build_v3_overlays --check`).
- `rule_ops` modes: `set` (set flag + optional metadata), `clear` (clear flag), `override_haraka` (state/null). Each op validated against layout rule names, locator resolution, and allowed metadata keys. No implicit last-write: multiple ops on the same `(locator, rule)` require distinct modes or explicit `overrides`.
- Overlay source is generated from v2.3 overlays + `curated_ops.json` (converted to explicit locators) by `build/overlays.py`; the converted source is committed under `rules/overlays/` and is the reviewable truth. `_catalog_match_quality` heuristics are not ported.

### 3.11 Fixtures & runner

Fixture document (`tajweed-fixture/1`; inline `fixtures:` block or sidecar `rules/fixtures/<rule_id>.yaml`):

```yaml
id: madd_munfasil.positive.2_3
rule_id: madd_munfasil.carrier
riwayat: all                 # or [hafs, warsh]; all = every profile where rule is enabled
locator:
  sura: 2
  ayah: 4
  word_index: 0              # or word_key + word_occurrence (strict lex key) or last_word: true
  letter_offset: 2           # 0-based filtered letter offset within word (or letter: glyph assertion)
  # alternatives: last_letter: true (with letter or offset within word),
  #               letter_index (0-based filtered ayah index; for tests only)
expect:
  flags: [madd_munfasil]
  no_flags: [madd_6]
  haraka: null
  metadata: {madd_kind: munfasil}
  cross_stop: [madd_munfasil]
  faces: []                  # optional face names expected at token
  letter: "ا"
```

- Locator resolution rules: `word_index` is 0-based within the āyah's effective words; `word_key` is normalized through the strict `lex_key` at compile/load and `word_occurrence` selects the nth match (default 0); `last_word: true` selects the final word; `last_letter: true` selects the last filtered letter of the selected word. At least one of `word_index`, `word_key`, `last_word` plus one of `letter_offset`, `letter`, `last_letter` is required. If both `letter` and `letter_offset` are given, they must agree. `letter_index` (ayah filtered index) is accepted for legacy/fixture compatibility but should be avoided in new fixtures.
- Positive and negative fixtures are mandatory per rule (lint L-05: ≥1 each; recommended ≥2 each per rule; negative controls must include the lexical false-positive classes from research §5.1: `هارون`, `سواء`, `سوءا`, `سبلا`, `بلٰؤا`, `سترا`, `لجى`, `سجى`, `وجيء`, `تراءت` and true-positive controls: Ibn Dhakwan 10:13/10:47/3:184/4:62/39:71/19:43; Warsh 2:2/11:41/17:72/9:109; 83:14 `ران`; Abu al-Harith/Duri Kisai qaf ishmam 11:77/29:33/39:69/89:23; Khalaf 7:143 `ترىٰنى`).
- Runner (`python -m tajweed_embeddings.dsl.fixtures --check --profiles all --rule <id>`) executes fixtures in raw-text mode through the full `TajweedEmbedder` path (not a predicate shortcut) and reports `expected vs actual` for flags, haraka, cross maps, faces, metadata, letter. Profiles where the rule is disabled must not emit the rule (fixtures marked `riwayat: all` skip disabled profiles with an explicit skip record, unless `expect_disabled: true`).
- Fixture results are part of the compile check (`build_rulepack --check` runs the fixture suite before writing the lock).

### 3.12 Provenance and review status

- Rule-level: `citations` (non-empty strings with source/edition), `confidence` ∈ `{high, medium, low}`, `review.status` ∈ `{unreviewed, ai_drafted, scholar_reviewed}` with `reviewer`/`date` required iff `scholar_reviewed`, `source_data` references hashes/paths.
- Profile/table/overlay/face level: per-entry `source`, `confidence`; conflicts recorded explicitly (`conflicts: [...]`), never silently resolved; `deferred_rules` honest.
- `source_version`/`text_sha256`/`pack_sha256` pinned in manifest. The compiler writes `provenance_digest` into the rulepack; trace events carry `rule_id` + `provenance_ref` (path#id).
- No field may claim `scholar_reviewed` without reviewer + date (lint L-04); combined with the scholarly sign-off register (§5.5) this keeps review status honest.

### 3.13 Trace / explain output (`tajweed-trace/1`)

```json
{
  "schema": "tajweed-trace/1",
  "engine_info": {"engine_version": "3.0.0", "rule_set_version": "3.0.0", "layout_version": "riwayat-v3-97",
                  "profile_id": "hafs", "rulepack_sha256": "…", "engine_info_schema": "tajweed-engine-info/1"},
  "sura": 2, "ayah": 2,
  "level": "matched",
  "tokens": [{"idx": 0, "letter": "ه", "haraka": "damma", "word_idx": 0, "pos_in_word": 0, "raw": "هُ"}],
  "events": [
    {"stage": "core_consonants", "order": 4, "rule_id": "qalqalah.primary", "vector_rule": "qalqalah",
     "token_idx": 19, "letter": "د", "matched": true,
     "predicates": {"letter_in_table": true, "haraka_in": true},
     "effects": [{"op": "set_flag", "rule": "qalqalah", "target": 19, "applied": true}],
     "suppressed_by": null, "priority": 100, "provenance_ref": "rules/rules/base/qalqalah.yaml#qalqalah.primary"}
  ],
  "result": {
    "flags": {"19": ["qalqalah"]},
    "haraka_overrides": {"12": null},
    "metadata": {"19": {"qalqalah_kind": "sughra"}},
    "cross_stop": {}, "cross_start": {}, "stop_restore_haraka": {}, "start_restore_haraka": {},
    "optional_faces": {}
  },
  "summary": {"tokens": 28, "rules_evaluated": 14, "matched": 6, "suppressed": 0}
}
```
- Levels: `matched` records every matched/selected event + suppressed conflicts; `full` also records failed predicate evaluations per token (`predicates: false`) and candidate rules considered. `summary` level (default when `trace=True`) emits matched events only with summary counts. `trace=False/None` records nothing (no overhead).
- Order: events sorted by `(stage order, token_idx, rule id)`; deterministic JSON.
- API: `TajweedEmbedder(trace=True)` or `text_to_embedding(..., trace="matched"|"full")` → `TajweedEmbedding.trace` and `.last_trace`; CLI `--explain` prints `trace-format text` (human table) or `json` (same document as API). Golden trace snapshots for 2:2, 2:62, 10:51, 11:41, 2:25, 1:1 live in `test/golden/engine/trace/`.

### 3.14 Validation & lint rules (compiler `--check` must report zero errors)

| Code | Rule |
|---|---|
| L-01 | Every YAML/JSON document validates against its JSON Schema (`additionalProperties: false`); schema/version headers consistent |
| L-02 | Rule `id` unique and immutable (lock file `rules/rulepack.lock.json`); renames require deprecation entry (`deprecated_in`/`replaced_by`) |
| L-03 | `rule` and every `set_flag`/`clear_flag`/face flag exists in layout `rule_names`; `rule` matches emitted flag family |
| L-04 | Every rule has ≥1 citation, `confidence`, `review.status`; `scholar_reviewed` requires reviewer+date |
| L-05 | Every rule has ≥1 positive and ≥1 negative fixture; fixture locators resolve; expectations use valid rules/states/metadata keys; lexical false-positive controls present for lexical rules |
| L-06 | Closed predicate/effect/metadata vocabulary; no unknown keys; arg schemas validated |
| L-07 | Stage exists in `stages.yaml`; `set_letter` only in normalize-stage/build docs; rejected in runtime rulepack |
| L-08 | Profile references resolve (tables/rules/features/overlays); every included table exists and is used; `supported_rules` derived (hand-written source list rejected) |
| L-09 | Exclusive-group priorities unique and consistent with declared priority order; equal-priority conflicts require `overrides` |
| L-10 | Metadata keys ∈ catalog allowed set for the rule; value types match; no empty keys |
| L-11 | `flag_scope` present on flag-emitting rules; v3 rulepack accepts only `source` |
| L-12 | Lexical predicates use strict `lex_key` (or closed affix tables) only; no substring/fuzzy predicates; tables normalized through `lex_key` |
| L-13 | Overlay/face locators resolve on the profile's effective text (sura/ayah/word/letter assertion); no overlapping conflicting ops without explicit mode/overrides |
| L-14 | Hint records in range (`0 <= letter_index < n_letters`), kinds known, schema valid; fixed_flags reference valid rules + non-empty source |
| L-15 | All fixtures pass for every profile where the rule is enabled; disabled profiles do not emit the rule |
| L-16 | Compile is deterministic: canonical JSON sorted keys, gzip `mtime=0`, same sha256 across runs; lock file matches output; runtime has no YAML dependency |
| L-17 | Rule reachability: every compiled rule id is enabled in ≥1 profile or marked `build_only`; every enabled rule has a positive fixture |
| L-18 | Every `cross_stop` rule has an `on_stop` action or a declared kernel default; every `cross_start` has `on_start` or a declared default |
| L-19 | Optional faces: valid rule flags, `default_face` exists, confidence/source present, dedupe `(idx, rule)` deterministic, skeleton equality checked at compile |
| L-20 | Version headers consistent across rules, stages, profiles, tables, manifest, lock; `rule_set_version` matches |
| L-21 | No `riwayah_in`/profile-id branching in rule predicates (fixtures may use `riwayat` expectations); rule conditions must be data-driven (`profile_flag`/`profile_table`/`hint`/tables) |
| L-22 | Every 34 vector rule has ≥1 rule doc, ≥1 positive fixture and ≥1 emitted occurrence in the corpus sweep OR an explicit `never_emitted_by_design` entry in catalog (e.g. `optional_seen` for non-Hafs profiles is per-profile support, not global) |

---

## 4. Kernel interfaces & data model

### 4.1 Core types (`kernel/types.py`)

```python
HarakaState = Optional[str]   # canonical states from HarakatEmbedder (base + _shadda compositions + "madd"); None = zero haraka

@dataclass(frozen=True)
class Token:
    idx: int                 # 0-based filtered letter index within ayah
    letter: str
    haraka: HarakaState      # base haraka state (shadda composed, e.g. "fatha_shadda"); None if bare
    base_haraka: HarakaState # base without shadda
    shadda: bool
    tanwin: bool
    sakin: bool
    word_idx: int
    pos_in_word: int
    word_len: int
    raw: str                 # raw source slice for this token (for diagnostics)
    pause_category: int      # 0..7 encoded after this token (precedence table, §5)
    is_tanwin_seat: bool
    is_silent_seat: bool
    is_silent_circle: bool
    is_hamzat_wasl: bool
    is_hamza_qat: bool
    carrier_role: Optional[str]   # "primary" | "seat" | "silah_glyph" | None (kernel/carrier.py)

@dataclass(frozen=True)
class Word:
    idx: int
    first: int               # first token idx
    last: int                # last token idx
    text: str
    lex_key: str             # strict key (kernel/keys.py)
    loose_key: str           # loose key for muqattaat/basmala/catalog lookup

@dataclass(frozen=True)
class EffectiveAyah:
    sura: int
    ayah: int
    riwayah: str
    text: str
    tokens: tuple[Token, ...]
    words: tuple[Word, ...]
    hints: HintsDoc
    pause_categories: tuple[int, ...]    # per-token pause category
    source: str                          # "pack" | "overlay" | "hafs_pack" | "custom"
    hafs_ayahs: tuple[int, ...]
    normalization_version: str

@dataclass(frozen=True)
class AyahContext:
    sura: int
    ayah: int
    prev_text: Optional[str]
    next_text: Optional[str]
    has_prev: bool
    has_next: bool
    carry: Optional[CrossAyahCarry] = None

@dataclass(frozen=True)
class CrossAyahCarry:
    next_cross_start: frozenset[str]
    next_haraka_overrides: Mapping[int, HarakaState]
    source: tuple[int, int]

@dataclass
class RuleResult:
    flags: list[np.ndarray]                       # n_tokens x n_rules (uint8 0/1)
    haraka_overrides: dict[int, HarakaState]
    cross_stop: dict[int, frozenset[str]]
    cross_start: dict[int, frozenset[str]]
    stop_restore_haraka: dict[int, str]
    start_restore_haraka: dict[int, str]
    optional_faces: dict[int, list[dict]]
    rule_metadata: dict[int, dict[str, Any]]
    letter_identity: list[str]
    next_cross_start: frozenset[str] = frozenset()
    next_haraka_overrides: dict[int, HarakaState] = field(default_factory=dict)
    trace: Optional[TraceDocument] = None
    engine_info: Optional[EngineInfo] = None

@dataclass(frozen=True)
class EngineInfo:
    engine_version: str
    rule_set_version: str
    schema_version: str
    profile_version: int
    layout_version: str
    profile_id: str
    hints_version: str
    normalization_version: str
    rulepack_sha256: str
    data_sha256: str
```

`RuleResult` is field-compatible with the v2.3 `riwayat.engine.RuleResult` plus `trace`/`engine_info`; `flags` uses the layout's 34-rule order.

### 4.2 Tokenizer, carrier, keys

- `kernel/tokenizer.py::parse_canonical(text, *, letters, aliases=None, diacritic_chars=None, pause_chars=None, marker_chars=None, normalize=True) -> TokenStream` — ported from `riwayat/engine.py:parse_canonical`; v3 rules:
  - `normalize_text`: `normalize_superscript_alef`, `آ` → `آ`? No: canonical v3 always stores `ا` + U+0653 (maddah) as two codepoints; tokenizer yields one letter token `ا` with base haraka `madd` (matches v2 behavior for `آ`).
  - Tatweel `ـ` is always ignored inside words (never splits a word, never emits a token).
  - Inline markers (`ۢ ۭ ۬ ۪ ۫ ۣ`) are build-time metadata only; they are stripped from effective text. If a residual marker reaches the tokenizer, it is stripped defensively and a `kernel_warning` trace event is emitted (never in valid data; build lint L-14 prevents).
  - Pause glyphs (`ۖ ۗ ۘ ۚ ۛ ۜ ۙ`) attach a pause event to the preceding word; multiple pause tokens after one word are merged through the `pause_precedence` table (default: `ۜ(6) > ۗ(5) > ۖ(2) > ۚ(3) > ۛ(4) > ۘ(7) > ۙ(0)`; ayah-end default 5 only when no explicit pause glyph; word-boundary default 1).
  - Word breaks: whitespace and any character not in letters/diacritics/markers/pause/`ٔ` closes a word. `ٔ` (U+0654) is a letter token in the 41-letter alphabet.
  - Token marks: `is_tanwin_seat` (`ا/ى` after fatḥatān), `is_silent_circle` (letter followed by `۟`), `is_hamzat_wasl`, `is_hamza_qat`, `carrier_role`.
- `kernel/carrier.py::classify_carriers(stream, policy) -> None` (mutates token marks at parse) implements the **single-carrier model** (H-12): in a long-ā run, the dagger alif `ٰ` is the carrier when present; the preceding `ى/ي` seat is marked `seat` and receives no madd flag; `ى` without `ٰ` (or `ا/ي/و` as appropriate) is `primary`; silah glyphs `ۥ/ۦ` after `ه` are `silah_glyph`; `ى` with `sukun` (diphthong) is not a carrier; `ى` with shadda is a consonant. `is_madd_carrier` predicate reads this mark.
- `kernel/keys.py`: `loose_key` (`_key`), `lex_key` (`_lex_key` — strict, preserves hamza/ة, folds `ى` after kasra), `stem_key` (consonantal skeleton), `match_affixed(text, words, prefix_table, suffix_table)` (closed و/ف/ب/ل prefixes + pronominal suffix table; never substring). These are language mechanics, not rules.

### 4.3 Effective-ayah, hints, context, subtext, count, stop/start

**Build pipeline** (`EffectiveAyahBuilder.build(sura, ayah, context=None)`):

1. **Load text + hints:** for packs (`data/engine/text/<id>.json.gz`) read normalized text + hints. For overlays: load Hafs v3 text + overlay `delete_tokens`/`word_ops` for the ayah, apply deterministically (`apply_cleanup_to_tokens` semantics with v3 token validation), get effective text; merge overlay hints/rule_ops (rule_ops stored separately for stage 7). For custom subtext: use raw text, empty hints.
2. **Normalize + tokenize** (`kernel/tokenizer.py`): produce tokens/words, pause categories (precedence table), carrier marks.
3. **Validate hints:** indices in range, kinds known, remap from build indices if text was sliced; attach `HintsDoc` to `EffectiveAyah`.
4. **Context:** `context_for(store, riwayah, sura, ayah, carry)` reads `prev_text`/`next_text` from the same profile's effective text within the sura only; at sura edges has_prev/has_next false. `carry` is passed from the previous ayah only within one `text_to_embedding` call chain.

**`text_to_embedding(sura, ayah=None, subtext=None, count=1, *, trace=None)` behavior:**
- Validation: `count <= 0` raises `ValueError` (unchanged).
- `ayah is None` → full surah: iterate local ayahs in numeric order, each with cross-ayah context + carry; concatenate with `extend_segment`.
- `count > 1` → consecutive local ayahs starting at `ayah`, same sequential carry.
- `subtext is None` → `EffectiveAyahBuilder.build` → `RuleEngine.apply` → `VectorEncoder.encode` → `SecondaryEngine.compute` → `assemble_embedding`.
- `subtext` given:
  - If `ayah` is given, compute the full-ayah `EffectiveAyah` + `RuleResult`; compare the subtext's filtered letter sequence (canonicalized) to the ayah's filtered sequence. If it matches exactly → use as-is (with hints/context as normal). If it matches a contiguous slice → slice `EffectiveAyah` + `RuleResult` to that token range (flags/overrides/metadata/faces/cross sets sliced; letter_identity sliced; cross-boundary rules keep only indices inside the slice; secondary recomputed on the slice for edge words). If no match → custom path.
  - Custom path: `build_custom` (no hints/overlays/context; profile tables only), `RuleEngine.apply` is skipped (`apply_rules=False` equivalent): zero flags, empty metadata/faces, kernel encoding + secondary mechanics on zero flags. Never raises for markup-free text.
- Stop/start: output `TajweedEmbedding.stop_variants`/`start_variants` keys are word-boundary based as today; stop variant of a word applies the 9 stop mechanics + `on_stop`; start variant applies vocalization + `on_start` + start sifat re-eval. `realize(stop_words, start_words)` unchanged; no `stop_style` axis in v3.0.
- Determinism: cross-ayah carry is scoped to the call (`text_to_embedding`); two calls with the same args produce identical results regardless of prior calls.

### 4.4 Encoding, sifat, secondary mechanics

- **Encoding order** (`kernel/encoding.py::VectorEncoder.encode`): build base vector slices (letter one-hot, haraka state, pause bits, sifat bits) → apply `RuleResult.haraka_overrides` (zero slice if `None`, else state vector) → apply rule flags (from `RuleResult.flags`; index mapped through layout) → apply `set_sifat_bit` effects → `ProfileSifatEngine.apply` (contextual rāʾ/lām/Allāh + profile tables `ra_tarqiq`/`lam_taghliz`, stop re-eval with `wasl_embeddings`) → pause word-boundary promotion (1) / ayah-end (5) rules consistent with precedence table. Hafs and non-Hafs use the same code.
- **`kernel/sifat.py::ProfileSifatEngine`**: generic base algorithm from `SifatEditor.apply` (Allāh lām, rāʾ own vowel, sākin rāʾ chain with `wasl_embeddings` tie-break, `waqf_tarqeeq_raa_words`) plus table-driven extras (`sifat_policy` table with `ra_tarqiq` and `lam_taghliz` entries: letter sets, context predicates as declarative policy fields, exception stem lists, disputed-word metadata). No riwayah-id branches. `lam_taghliz` also sets the `isti_la` bit when active (table-driven). Only `isti_la` bit (bit 3) is mutable.
- **`kernel/secondary.py::SecondaryEngine.compute`**: base stop mechanics (cross-word undo, hāʾ ṣila, tāʾ marbūṭa, madd al-ʿiwaḍ, un-silence `ا/ى/ي/ٰ` before `ٱ`, sukūn ʿāriḍ, qalqalah kubrā, madd ʿāriḍ→`madd_246`, sifat re-eval), base start mechanics (clear cross_start + drop target shadda, hamzat-waṣl vocalization via profile `wasl` tables, sākin-hamza ibdāl, start sifat re-eval for all 20) plus rule-action tables (`on_stop`/`on_start`), restore maps, restore clearing, and profile-dependent patches (naql restore, idghām kabīr restore, silat mīm stop, silat mīm/silah glyph silencing) driven by tables/metadata, not profile id checks. Returns `SecondaryVariants`.

### 4.5 DSL engine interface

```python
class RuleEngine:
    def __init__(self, rulepack: CompiledRulePack, profile: CompiledProfile,
                 tables: CompiledTables, layout: LayoutSpec): ...
    def apply(self, ayah: EffectiveAyah, context: AyahContext | None = None,
              *, trace: str | None = None) -> RuleResult: ...
```

- Compiled rulepack contains: schema/version headers, rule docs (normalized), stage order + group specs, **predicate index** keyed by `(stage, anchor)` where anchor ∈ `{letter, word_key, locator, hint_kind, all_tokens}` plus `(stage, token-independent)` for word/ayah-level rules (muqattaat, locators); pre-resolved `rule_index` per layout; catalog + allowed metadata keys; `on_stop`/`on_start` action tables; `sha256`.
- Evaluation: iterate stages in order; for each stage iterate tokens in index order; evaluate candidate rules from the index (letter anchor = current token letter; word rules at word start; locator rules for `(sura, ayah)`; hint rules for tokens with hints); evaluate predicate AST with access to `EvalContext` (token stream, word, profile, tables, hints, `AyahContext`, current `RuleEvalState`); collect matched rules; resolve exclusive groups/conflicts; apply effects through `RuleEvalState`; record trace events when enabled.
- `EvalContext` exposes helpers used by predicates: `token(i)`, `next_pronounced(i, selector)`, `prev_pronounced(i, selector)`, `word_of(i)`, `sakt_between(i, j)`, `locator_match(table, kind)`, `profile_flag(path)`, `hint_match(token, spec)`.
- `li`/`import`: `dsl/evaluator.py` imports only `kernel/types`, `dsl/predicates`, `dsl/effects`, `dsl/conflicts`, `dsl/models`; no `riwayat` imports; no I/O.

### 4.6 Determinism, offline, read-only

- Constructor for any riwayah: loads manifest + profile/rulepack/tables via `V3Store` caches; no pack parse until an ayah is requested; no network/subprocess/writes/mkdir. `data_dir` override search order: `<data_dir>/engine/...` then packaged `data/engine/...`; `sifat.json` from `<data_dir>/sifat.json` then packaged.
- All sets converted to sorted tuples before iteration; canonical JSON `sort_keys=True`, `separators=(",",":")`; gzip `mtime=0`, compresslevel 9; no locale/hash-random dependence; byte-identical builds (`build_rulepack --check`, `build_v3_hafs_pack --check`, `build_v3_packs --check`, `build_v3_overlays --check`).
- Runtime package imports only stdlib + `numpy` (+ lazy internal modules). `PyYAML` lives in `[project.optional-dependencies] dev` for `dsl/loader.py`/compiler/tests only.
- Corrupt/missing data raises clear errors (incl. sha256 mismatch against `MANIFEST.json`); no silent fallbacks.

### 4.7 Performance and size budgets

| Metric | Budget |
|---|---|
| Constructor (any riwayah) | ≤ 100 ms; cached rulepack/profile/tables load ≤ 5 ms warm |
| Rulepack cold load | ≤ 200 ms process-wide (lru_cache keyed on path+mtime/size) |
| Engine evaluation per ayah | ≤ 1.5× v2.3.1 `RiwayahRuleEngine` baseline (measured on M0 corpus sample); index by `(stage, letter/word/locator/hint)`; no full per-ayah scan of 34×N rules where an index applies |
| Trace overhead | off ≤ 5% vs no-trace; `matched` ≤ 2×; `full` ≤ 5× |
| Full 20×114 sweep (≈124.6k āyāt, ≈6.8M vectors) | ≤ 900 s single-process, ≤ 450 s with 4 workers on reference dev machine; bounded CI corpus ≤ 90 s |
| Memory | ≤ 512 MB during full sweep; per-ayah alloc O(tokens × 34 uint8) |
| Package data | `data/engine/` ≤ 12 MB gz; total package-data ≤ 25 MB; rulepack ≤ 2 MB gz; profiles ≤ 0.5 MB gz; tables ≤ 2 MB gz |
| No per-riwayah span JSON | 20×9 MB span tables forbidden (v3 removes the 9 MB Hafs spans from package) |

---

## 5. Hafs v3 profile

### 5.1 Profile representation

Hafs is a normal profile (`rules/profiles/hafs.yaml`) + Hafs v3 pack (`data/engine/text/hafs.json.gz`) + Hafs tables (`rules/tables/hafs/*.yaml`) on layout `riwayat-v3-97`. No special engine code.

- **Enabled emitted rules (24, computed `supported_rules`):** the 23 legacy rule names plus `sakt`: `ghunnah, ghunnah_tafkheem, hamzat_wasl, idghaam_ghunnah, idghaam_mutajanisayn, idghaam_mutaqaribayn, idghaam_no_ghunnah, idghaam_shafawi, ikhfa, ikhfa_shafawi, imala, iqlab, ishmam, lam_shamsiyyah, madd_2, madd_246, madd_6, madd_munfasil, madd_muttasil, optional_seen, qalqalah, silent, tas_heel, sakt`. Disabled (never emitted by Hafs): `madd_badal, silat_mim_jam, naql, hamza_ibdal, idghaam_kabeer, taqlil, lam_taghliz, ha_kinaya_sukun, idkhal, ha_kinaya_damma`.
- Profile features/tables as the §3.9 example; key Hafs tables: `base/qalqalah_letters`, `base/ikhfa_letters`, `base/idgham_ghunnah_letters`, `base/idgham_no_ghunnah_letters`, `base/heavy_letters`, `base/allah_words`, `base/muqattaat`, `base/farq_positions`, `base/pause_precedence`, `base/wasl`, `base/agreement/sifat_policy.base`, `hafs/sakt_positions`, `hafs/small_seen`, `hafs/imala_11_41`, `hafs/ishmam_12_11`, `hafs/tas_heel_41_44`.
- Hafs madd policy unchanged from v2 (munfasil [4,5]→4; muttasil [4,5]→4; badal [2]→2; madd_6 [6]; madd_246 [2,4,6]→2; silat [0]→0).

### 5.2 Decisions for research open questions

| # | Open question (research) | v3 decision (default) | Encoded where | Sign-off |
|---:|---|---|---|---|
| D-1 | Flag extent (R-2 / D1 / E-03) | **`source` scope for all 20.** Target consonant gets `add_shadda` haraka override for idghām (where target lacks shadda); `ikhfa`/`iqlab`/`idgham` target recorded via metadata (`ikhfa_target`, `iqlab_target`, `idgham_target`). Hafs v2→v3 drops target flags (allowlist E-03). | `stages.yaml` + L-11; rule docs | Architect decided |
| D-2 | `ghunnah_tafkheem` (R-3 / H-11 / E-02) | Two named rule ids sharing the `ghunnah_tafkheem` bit: `ghunnah_tafkheem.heavy_ikhfa` (nūn sākinah/tanwīns before `{ص ض ط ق ظ}`; co-emits `ikhfa`; **enabled all 20** — fixes E-02 missing case in 19) and `ghunnah_tafkheem.shadda_heavy` (shadda n/m followed by heavy in same word; **enabled 19 non-Hafs, disabled for Hafs**). Hafs heavy-ikhfāʾ semantics preserved (v2 parity). | two rule docs + `rule_enablement` | HS-2 pending; default as stated |
| D-3 | Allāh natural madd (E-01) | `madd_2.allah_lam` rule for all 20: second lām of `لِلَّه/ٱللَّه/ٱللَّهُمَّ` word table; Hafs matches v2; 19 gain `madd_2` (allowlist E-01). | `madd_allah.yaml`, `base/allah_words` | Architect decided; HS-7 pending |
| D-4 | Muqattaat convention (D5) | Canonical per-letter table for all 20: `{ح,ي,ط,ه,ر}` → `madd_2`; standalone alif → none; other muqattaat letters → `madd_6` (Hafs convention). Profiles may supply an explicit override table (e.g. `all_six`) with citation; none override in v3.0 → 19 profiles change from all-`madd_6` (allowlist D5). Abu Jaʿfar muqattaat `sakt` stays profile feature; muqattaat imala/taqlil stays profile table. | `base/muqattaat`, `madd_muqattaat.yaml`, `features.muqattaat` | HS-3 pending; default canonical |
| D-5 | Madd farq 10:51 / before-waṣl (R-4 / H-07 / H-08) | Farq modeled explicitly: `base/farq_positions` locator table (starts with 10:51 `ءالٰن` first alif) → `madd_6` winner in `madd_class` for **all 20** (Warsh drops `madd_badal` there; 19 gain `madd_6`; Hafs unchanged on flags). Long vowel before hamzat waṣl stays `silent` + `madd_2` in waṣl, `madd_2` at stop; no `madd_6` (embedding has no count field; count policy documented in `madd_policy`). | `madd_farq.yaml`, `base/farq_positions`, `madd_2.allah` etc. | HS-4 pending; default as stated |
| D-6 | Silent scope (H-13) | Unified `silent` rules: (a) `silent.bare_long_vowel` — bare `{ا,ى,ي,ٰ}` before `ٱ` across words/pause glyphs/next āyah (skip seats); (b) `silent.tanwin_seat` — fatḥatān seat; (c) `silent.silent_circle` — letter with `۟` (e.g. `أُو۟لَٰٓئِكَ` wāw), flag only (no `madd_2`, H-05); (d) small-seen is never silent (H-16). Stop un-silences final `ا/ى/ي/ٰ` for all 20. | `silent.yaml`, tokenizer marks | Architect decided |
| D-7 | Sakt & small-seen (R-5 / R-6 / H-09/H-10/H-14/H-15) | **Sakt:** `hafs/sakt_positions` four `four_hafs` locators → `sakt` bit + `sakt_kind: four_hafs` on letter before break; `sakt_between` blocks cross-word idghām; 69:28 hāʾ al-sakt word gets pause category 6 + metadata `ha_sakt: true` on hāʾ (no sakt bit). Pause precedence `ۜ` highest → pause code 6 at 18:1, 36:52, 75:27, 83:14, 69:28 (no ayah-end overwrite of ۜ); intra-word `ۜ` stripped, never pause. **Small-seen:** keep letter `ص`; set `optional_seen` + metadata `small_seen: true` + optional face sin/sad for 2:245, 7:69, 52:37; default faces: 2:245 `sin`, 7:69 `sin`, 52:37 `sad`; no pause 6, no `silent`; Qunbul/Susi/Duri retain their pack text (س where materialized) with optional face as in catalog. | `sakt.yaml`, `optional_seen.yaml`, `hafs/*` tables, `pause_precedence` | HS-5/HS-6 pending; default as stated |
| D-8 | 11:41 imāla / H-06 (R-1) | Keep Hafs imāla kubrā at 11:41 (classical Shāṭibiyyah Hafs contract). Unified carrier representation: carrier = dagger alif `ٰ` (single carrier model), `imala` flag on carrier, `r_imala: true`, `imala_kind: kubra`; rāʾ haraka `fatha`, `istiʿlāʾ = 1` (heavy, per unified carrier rule used by Warsh/Susi/Duri in v2.3). `ى` seat gets no `madd_2` (H-12). | `hafs/imala_11_41`, `imala.yaml`, `kernel/carrier.py` | HS-1 pending; default as stated |
| D-9 | Carrier model `ىٰ` (H-12) | Single carrier: dagger alif `ٰ` is primary carrier when present; `ى/ي` seat before it carries no madd/imala flag; `ى` without `ٰ` is carrier; `ى`+sukun non-carrier; `ى`+shadda consonant. Corpus impact: 1,850 `(seat,ٰ)` pairs have both `madd_2` in v2 Hafs (measured on working tree); v3 drops seat flag. Applies to all 20 (fixes overlay false `madd_muttasil` on sākin `ى` via `is_madd_carrier`). | `kernel/carrier.py`, `imala.yaml`, `madd_*.yaml` | Architect decided; include in allowlist H-12 |

Additional Hafs v3 decisions (not open in research but needed):

- **Hafs v3 text/hints:** canonical v3 normalization (`v3-norm-1`): strip tatweel; strip inline markers after converting to hints (`۬` 41:44 → `tas_heel` locator/hint; `۪` 11:41 → `imala`; `۫` 12:11 → `ishmam word_12_11` on legacy target letter; `ۣ` 52:37 → `small_seen`; `ۢ/ۭ` iqlab markers stripped — core predicate handles nūn/tanwīn before ب); strip intra-word `ۜ` (2:245, 7:69 → `small_seen` locators; not pauses); keep word-final/standalone pause glyphs (pause categories + precedence); `آ` → `ا`+maddah; keep `ٰ`, `ٱ`, `ٔ`, `ۥ/ۦ`, `۟`; no runtime marker handling.
- **Hafs `get_text`:** returns this canonical effective text (breaking; migration note §1.3).
- **`is_hamzat_wasl` flag:** every `ٱ` primary (H-03; 13,819 vs 13,599).
- **Ṣila flags (H-02):** `madd_2.silah_sughra` on `ۥ/ۦ` after hāʾ before non-hamza (1,840 glyphs) and `madd_munfasil.silah_kubra` on those before hamza qatʿ (77 missing cases; total 244+77); metadata `ha_kinaya_kind: silah`; stop silences glyph + hāʾ sukūn (existing). Hafs profile `madd_policy.silat = [0]` remains metadata (Hafs has no khulf in count; flag class emitted regardless).
- **Start-variant sifat re-eval (H-04):** shared kernel for all 20 → Hafs start `ٱر...` kasra rāʾ light (20/21 words), 38:42 damma heavy preserved.
- **Tatweel (H-01):** strip → 2:62 24 words, 2:86 13, 10:51 11; no word-boundary pause 1 at tatweel; letters/harakāt unchanged; `words`/variant keys/stop-start indices change.

### 5.3 Hafs v3 pack build (`build/hafs_pack.py`)

Inputs: v2 Hafs plain/gz `quran.json` (sha pinned), Hafs tables. Steps: normalize text (`v3-norm-1`: strip `ـ`, strip markers after hint extraction + marker→hint/locator mapping, strip intra-word `ۜ`, canonicalize `آ`), tokenize with same kernel tokenizer (no rule evaluation), assert canonical charset (41 letters + 13 haraka chars + pause glyphs + space), record hints (`two_hamza`/`tas_heel` at 41:44, `imala` 11:41, `ishmam` 12:11, `small_seen` at 3 locators, `fixed_flags` only if text-invisible; none expected), compute counts (letters, words, ayahs, pause categories, hint counts, word-merge count = 811 token splits removed), write `data/engine/text/hafs.json.gz` (schema `tajweed-v3-pack-1`, `normalization_version: v3-norm-1`, `source` metadata, `hafs_ayahs: [ayah]` identity, `basmala_in_ayah: true` as legacy text includes basmala prefix in 1:1 and surah starts — preserve v2 Hafs text quirks), audit report in manifest. `--check` is deterministic.

### 5.4 H-item resolution summary (implemented by §5.2/§5.3)

| ID | v3 Hafs resolution |
|---|---|
| H-01 | Tatweel stripped; single words; no split pause; Hafs pack build |
| H-02 | `madd_2.silah_sughra` / `madd_munfasil.silah_kubra` rules + metadata `ha_kinaya_kind: silah`; 1,917 glyphs |
| H-03 | `hamzat_wasl.every_wasl` flags every `ٱ` incl. āyah-initial (13,819) |
| H-04 | Shared `SecondaryEngine` start sifat re-eval for all 20 |
| H-05 | `silent.silent_circle` emits `silent` only (no `madd_2`) on `۟` letters |
| H-06 | D-8: imāla on carrier `ٰ`, r fatha/heavy, metadata `{imala_kind, carrier, r_imala}` |
| H-07 | D-5: farq `madd_6` via `farq_positions`; before-waṣl stays `silent`+`madd_2`; documented |
| H-08 | Covered by H-01 + H-07 |
| H-09 | Small-seen: letter `ص`, `optional_seen` + metadata + optional face; pause 6/silent removed; intra-word `ۜ` stripped |
| H-10 | `sakt` bit + `four_hafs` metadata at 18:1, 36:52, 75:27, 83:14; pause precedence keeps 6; 69:28 `ha_sakt` metadata + pause 6; no idghām across sakt |
| H-11 | D-2: Hafs unchanged (heavy-ikhfāʾ enabled; shadda-heavy disabled); 19 aligned |
| H-12 | D-9: single-carrier model (1,850 Hafs pairs lose seat `madd_2`) |
| H-13 | D-6: unified silent `{ا,ى,ي,ٰ}` before `ٱ`, cross-pause/cross-āyah |
| H-14 | H-09 small-seen uses `optional_seen` for all three words + metadata/faces |
| H-15 | `sakt` bit in v3 layout (`sakt.four_hafs`); pause 6 no longer conflated (intra-word ۜ removed) |
| H-16 | Small-seen never `silent` |

### 5.5 Scholarly sign-off register (defaults ship unless overridden before v3.0.0 tag)

| ID | Item | Default decision | Change surface if review disagrees |
|---|---|---|---|
| HS-1 | Hafs 11:41 imāla representation & rāʾ heaviness | Imāla kubrā retained; carrier `ٰ`; rāʾ fatha + isti 1; metadata `r_imala` | `hafs/imala_11_41` + fixtures (r haraka/sifat change) |
| HS-2 | `ghunnah_tafkheem` triggers | heavy-ikhfāʾ all 20; shadda-heavy 19 only (Hafs off) | rule_enablement per profile + fixtures |
| HS-3 | Muqattaat lengths | canonical mixed (Hafs convention) all 20 | `base/muqattaat` or per-profile table |
| HS-4 | Farq `madd_6` at 10:51 | all 20 `madd_6`; Warsh badal dropped there | `base/farq_positions` / madd rule priority |
| HS-5 | Small-seen defaults & letter identity | keep ص; `optional_seen`; faces sin/sin/sad for Hafs (2:245, 7:69, 52:37) | `hafs/small_seen` + rule fixtures |
| HS-6 | Sakt model & pause precedence | four_hafs + 69:28 hāʾ sakt; sakt blocks idghām; ۜ highest pause priority | `hafs/sakt_positions`, `base/pause_precedence`, `sakt_between` |
| HS-7 | Allāh madd all 20 | add `madd_2.allah_lam` | rule doc + fixtures |

If review is incomplete at release: keep defaults, document status `ai_drafted`/`reviewed pending`, never mark `scholar_reviewed`.

---

## 6. 19 non-Hafs migration

### 6.1 `RiwayahRuleEngine.apply()` stage → DSL mapping

| Current engine stage / branch (research §1.3) | v3 stage & rule docs (`rules/rules/base/**`) | Profile features/tables |
|---|---|---|
| 0 parse/context/fatḥatān seat remap | kernel `tokenizer.py`/`effective.py` (no rule doc) | `base/wasl`, `base/pause_precedence` |
| 1-2 hints (`two_hamza`, `hamza_ibdal`, `taqlil`/`imala`, `naql`, `ishmam`, `small_seen`, `idgham_kabeer_restore`) | `hints` stage rules (`hint:` predicates) + `hamza_transforms` / `madd_classification` / `imala.yaml` / `taqlil.yaml` / `ishmam.yaml` / `optional_seen.yaml`; restore maps | `two_hamza.*`, `ibdal.*`, `naql.*`, `sakt.*`, `features.*`; hint records |
| 3 two-hamza policy (incl. 2:13 two-word, exceptions, ayah overrides) | `hamza_transforms`: `two_hamza.{tashil,idkhal,tahqiq,ibdal_single,hisham_faces,warsh_ibdal_base}`, `idkhal.two_hamza`, `hamza_ibdal.two_word` | `features.two_hamza` + table `two_hamza_exceptions`/`ayah_overrides` |
| 4a muqattaat detection | `muqattaat` stage guards + `madd_muqattaat.yaml`, `imala.muqattaat`, `sakt.muqattaat`; predicates `muqattaat_word`, `in_muqattaat_surah` | `base/muqattaat`, `features.imala.muqattaat`, `features.sakt.muqattaat` |
| 4b madd classification | `madd_classification`: `madd_6.{lazim,muqattaat,farq,two_hamza_ibdal}`, `madd_muttasil.carrier`, `madd_munfasil.carrier`, `madd_badal.warsh`, `madd_2.{natural,allah_lam,silah_sughra,two_hamza_ibdal,sakin_ibdal,muqattaat_2}`, exclusive group `madd_class` | `base/muqattaat`, `base/farq_positions`, `base/allah_words`, `madd_policy`, `features.badal` |
| 4c imala/taqlil (profile words, muqattaat table, Duri final-kasra-rāʾ) | `imala.{carrier_hint,profile_word,muqattaat,final_kasra_ra}`, `taqlil.{carrier_hint,profile_word,muqattaat}`, carrier rules | `features.imala.*`, per-riwayah word tables (`rules/tables/<id>/imala*.yaml`) |
| 4d dynamic optional faces (Warsh 17:72, Susi 11:41, Qunbul small_seen) | `optional_faces` stage + `add_optional_face` effects; `optional_faces.yaml` | profile face catalog with exact locators |
| 5 core consonants | `core_consonants`: `ghunnah.shadda`, `ghunnah_tafkheem.{heavy_ikhfa,shadda_heavy}`, `qalqalah.primary`, `hamzat_wasl.every_wasl`, `lam_shamsiyyah.lam_after_wasl`, `silent.{bare_long_vowel,tanwin_seat,silent_circle}`, `idghaam_shafawi.mim_sakin`, `ikhfa_shafawi.mim_sakin`, `iqlab.nun_tanwin`, `idghaam_ghunnah.nun_tanwin`, `idghaam_no_ghunnah.{nun_tanwin,khalaf_ya_waw}`, `ikhfa.{nun_tanwin,abu_jafar_ghayn_kha}` | `base/letter_classes`, `base/ikhfa_letters`, `base/idgham_*`, `features.ghunnah_tafkheem`, `features.idgham.ikhfa_ghayn_kha` + exceptions |
| 6 extended idghām | `idgham_detectors`: `idghaam_mutajanisayn.pair`, `idghaam_mutaqaribayn.pair`, `idghaam_mutaqaribayn.fixed_*`, `idghaam_kabeer.{susi_general,whitelist_word}`, `idghaam_no_ghunnah.lam_ra` (pair table entry), sakt-blocked via `not: {sakt_between: true}` | `features.idgham.{pairs,fixed_positions,general_kabeer,whitelist_word_idgham,lam_ra,...}`; `base/idgham_pairs` |
| 7 profile-gated usul | `profile_usul`: `silat_mim_jam.{always_2,before_hamza,optional}`, `ha_kinaya_sukun.{word,group}`, `ha_kinaya_damma.{three_words,after_sakin_ya}`, `ishmam.{word_12_11,qaf_words,sad_zay_words,sad_before_dal}`, `sakt.{sakin_before_hamza,al,shay,muqattaat,four_hafs}`, `lam_taghliz.warsh` (flag) | `features.silat_mim`, `features.ha_kinaya`, `features.ishmam`, `features.sakt`, `features.lam_taghliz`, `features.ra_tarqiq`; per-riwayah tables (qaf words, sad_zay, sukun_words, damma exceptions, sakt positions, ra/lam exceptions) |
| 8 overlay rule ops | `overlay_ops` data layer from `data/engine/overlays/<id>.json.gz` (`set`/`clear`/`override_haraka`) | `rules/overlays/<id>.yaml` (exact locators) |
| 9 optional-face catalog | `optional_faces` stage: merge profile + overlay entries; dedupe `(idx, rule)` engine-canonical first; exact locators | profile `optional_faces` + overlay entries + `add_optional_face` rules |
| 10 return/RuleResult | `kernel/types.py::RuleResult` + `dsl/evaluator.py` | — |
| secondary wrapper (`riwayat/secondary.py`) | `kernel/secondary.py` + `on_stop`/`on_start` tables + profile `secondary_features`/`wasl` tables | `base/wasl`, `features.secondary_features`, `deferred_rules` |
| sifat wrapper (`riwayat/sifat.py`) | `kernel/sifat.py` `ProfileSifatEngine` (table-driven `sifat_policy` + `ra_tarqiq`/`lam_taghliz` tables) | `<riwayah>/sifat_policy` (ra tarqīq/lām taghlīẓ exceptions/disputed) |
| lexical helpers (`_key`, `_lex_key`, `_key_matches`, `_catalog_match_quality`) | `kernel/keys.py` strict/affix helpers; optional faces use exact locators (E-06 heuristic retired) | tables normalized through `lex_key` |
| constants in `engine.py:21-41` | tables (`base/letter_classes`, `base/muqattaat`, `base/qalqalah_letters`, `base/allah_words`, `base/idgham_pairs`, ...) | `rules/tables/base/**` |

Notes:
- `lam→rā` vector-rule assignment is unified to `idghaam_no_ghunnah` for all 20 (pair table `target_rule`); Hafs legacy emitted it under `idghaam_mutaqaribayn` in its classifier data. This is an intentional v3 change for Hafs (`D24` allowlist) and matches the 19 profiles.
- `idghaam_mutajanisayn`/`idghaam_mutaqaribayn` pair coverage is enumerated in `base/idgham_pairs` and driven by `profile.features.idgham` flags; the compiler asserts the pairs claimed by profile `supported_rules` have tests/fixtures (E-04 emitted-rule audit).
- `optional_seen` remains in the layout for index compatibility; Hafs emits it (3 small-seen words); non-Hafs profiles emit only where their small_seen feature/table is enabled (Qunbul/Susi/Duri as in v2.3), otherwise never.
- `sakt` for non-Hafs stays as in v2.3 (`sakin_before_hamza`, `al`, `shay`, `muqattaat`); `four_hafs` is Hafs-only profile data.

### 6.2 Vector rule → DSL rule-id families (34 rules)

| # | Vector rule | DSL rule-id prefixes / files |
|---:|---|---|
| 0 | `ghunnah` | `ghunnah.shadda` (`ghunnah.yaml`) |
| 1 | `ghunnah_tafkheem` | `ghunnah_tafkheem.heavy_ikhfa`, `.shadda_heavy` |
| 2 | `hamzat_wasl` | `hamzat_wasl.every_wasl` |
| 3 | `idghaam_ghunnah` | `idghaam_ghunnah.nun_tanwin` (pair/khulf via table) |
| 4 | `idghaam_mutajanisayn` | `idghaam_mutajanisayn.pair` (pair table target_rule) |
| 5 | `idghaam_mutaqaribayn` | `idghaam_mutaqaribayn.pair`, `.fixed_36_sin_waw`, `.fixed_68_nun_waw` |
| 6 | `idghaam_no_ghunnah` | `idghaam_no_ghunnah.nun_tanwin`, `.lam_ra`, `.khalaf_ya_waw` |
| 7 | `idghaam_shafawi` | `idghaam_shafawi.mim_sakin` |
| 8 | `ikhfa` | `ikhfa.nun_tanwin`, `.abu_jafar_ghayn_kha` |
| 9 | `ikhfa_shafawi` | `ikhfa_shafawi.mim_sakin` |
| 10 | `imala` | `imala.{carrier_hint,profile_word,muqattaat,final_kasra_ra,hafs_11_41}` |
| 11 | `iqlab` | `iqlab.nun_tanwin` |
| 12 | `ishmam` | `ishmam.{word_12_11,qaf_words,sad_zay_words,sad_before_dal}` |
| 13 | `lam_shamsiyyah` | `lam_shamsiyyah.lam_after_wasl` |
| 14 | `madd_2` | `madd_2.{natural,allah_lam,silah_sughra,muqattaat_2,two_hamza_ibdal,sakin_ibdal}` |
| 15 | `madd_246` | secondary-stop only (`on_stop` of madd_2/madd_badal/madd_muttasil/madd_munfasil rules; kernel stop mechanics) |
| 16 | `madd_6` | `madd_6.{lazim,muqattaat_6,farq,two_hamza_ibdal}` |
| 17 | `madd_munfasil` | `madd_munfasil.carrier`, `.silah_kubra` |
| 18 | `madd_muttasil` | `madd_muttasil.carrier` |
| 19 | `optional_seen` | `optional_seen.small_seen` (locator table/faces) |
| 20 | `qalqalah` | `qalqalah.primary` (+ stop kubra kernel) |
| 21 | `silent` | `silent.{bare_long_vowel,tanwin_seat,silent_circle}` |
| 22 | `tas_heel` | `tas_heel.two_hamza`, `.hafs_41_44` |
| 23 | `madd_badal` | `madd_badal.warsh` |
| 24 | `silat_mim_jam` | `silat_mim_jam.{always_2,before_hamza,optional}` |
| 25 | `naql` | `naql.{acceptor,hamza}` |
| 26 | `hamza_ibdal` | `hamza_ibdal.{sakin_hint,moving_hint,two_word,overlay}` |
| 27 | `idghaam_kabeer` | `idghaam_kabeer.{susi_general,whitelist_word}` |
| 28 | `taqlil` | `taqlil.{carrier_hint,profile_word,muqattaat}` |
| 29 | `lam_taghliz` | `lam_taghliz.warsh` |
| 30 | `sakt` | `sakt.{four_hafs,sakin_before_hamza,al,shay,muqattaat}` |
| 31 | `ha_kinaya_sukun` | `ha_kinaya_sukun.{word,group}` |
| 32 | `idkhal` | `idkhal.two_hamza` |
| 33 | `ha_kinaya_damma` | `ha_kinaya_damma.{three_words,after_sakin_ya}` |

(The exact rule-id list is locked in `rules/rulepack.lock.json`; catalog lint L-22 verifies every vector rule has docs/fixtures/emission claims.)

### 6.3 Profile feature → data mapping

| `profiles.json` feature (v2.3) | v3 profile source (`tajweed-profile/1`) |
|---|---|
| `two_hamza.{policy,exceptions,two_word,optional_faces,ayah_overrides}` | `features.two_hamza` + tables `two_hamza_exceptions`, `two_hamza_ayah_overrides`, face catalog |
| `badal.{enabled,exceptions}` | `features.badal` + table `badal_exceptions` |
| `naql.enabled` | `features.naql` + hints (`naql` records) |
| `ibdal.{sakin,moving_words,exceptions}` | `features.ibdal` + table `ibdal_words` |
| `sakt.{sakin_before_hamza,al,shay,muqattaat,four_hafs,khulf,positions}` | `features.sakt` + table `sakt_positions` (profile) |
| `ishmam.{qaf_words,qaf_enabled,sad_zay_words,sad_before_dal,word_12_11,stop}` | `features.ishmam` + tables |
| `idgham.{lam_ra,lam_ta,dhal_ta,dhal_jim,lam_dhal_phrase,general_kabeer,fixed_positions,whitelist_word_idgham,ikhfa_ghayn_kha,ikhfa_ghayn_kha_exceptions,nun_waw_ya_no_ghunnah}` | `features.idgham` + `base/idgham_pairs` + `fixed_positions`/`whitelist` tables |
| `silat_mim.{mode,counts}` | `features.silat_mim` + `madd_policy.silat` |
| `ha_kinaya.{sukun_words,word_overrides,silah_after_sakin,damma_policy,damma_exceptions,rawi_overrides}` | `features.ha_kinaya` + tables `ha_kinaya_sukun_words`, `ha_kinaya_damma_*` |
| `imala.{enabled,kind,word_rules,muqattaat,final_kasra_ra,r_imala_words,taqlil_word_rules}` | `features.imala` + per-riwayah tables `imala_words`, `taqlil_words`, `muqattaat_imala` |
| `lam_taghliz.{enabled,exceptions}` | `features.lam_taghliz` + `sifat_policy` table |
| `ra_tarqiq.{enabled,exceptions,disputed_words}` | `features.ra_tarqiq` + `sifat_policy` table |
| `small_seen.{enabled,words}` | `features.small_seen` + table `small_seen` |
| `pause_map`, `basmala_policy`, `juncture_mode`, `secondary_features`, `juncture_faces`, `eight_to_nine_faces`, `basmala_juncture` | same names under `features`; pause map compiled into effective-text pause handling; juncture/basmala remain metadata (no vector mode) |

Tables are authored per riwayah under `rules/tables/<riwayah>/` and merged with `rules/tables/base/` at compile; all lists are normalized through strict `lex_key`; no fuzzy matching.

### 6.4 Packs, hints, overlays in v3

- **7 full packs** (`warsh, qalun, bazzi, qunbul, duri_abu_amr, susi, shubah`): v3 build converts existing pack JSON (normalized text unchanged; `v2.3` normalization already canonical for non-Hafs) into `tajweed-v3-pack-1` with hints upgraded to `tajweed-v3-hints-1` (index-validated; `fixed_flags` → `pre_asserts` with source; hint kinds coerced to the v3 schema). No raw dumps required; `data/riwayat/packs/*.json.gz` are the build inputs (kept in repo, not packaged).
- **12 overlays**: rebased onto **Hafs v3 effective text**. `build/overlays.py` converts v2 overlay `word_ops`/`delete_tokens`/`rule_ops`/`optional_faces` + `curated_ops.json` into `rules/overlays/<id>.yaml` with **exact locators** (sura/ayah/word_key/letter_offset/asserted letter) and then compiles to `data/engine/overlays/<id>.json.gz`. H-01 tatweel word merges and H-09 small-seen/marker stripping change Hafs base tokens, so every overlay op is validated against v3 Hafs tokens; unmatchable ops fail the build and must be resolved explicitly (recorded in the overlay source + migration notes; not silently dropped). `word_ops`/`delete_tokens` are applied at `EffectiveAyah` build time; `rule_ops` at stage `overlay_ops`; faces via catalog/`add_optional_face`.
- **Hafs v3 pack**: §5.3.
- **Hints**: all 8 packs include validated `tajweed-v3-hints-1` hints; overlays contribute rule_ops/faces, not hints (except where a v2 overlay relied on materialized text ops, which are `word_ops`).

### 6.5 Parity strategy vs v2.3.1 and intentional-difference register

1. **Baseline:** tag `v2.3.1` (all 19 extended profiles + Hafs legacy). System tester captures `test/golden/v2_3_1_extended/` (per-profile, per-sura primary + stop/start hashes + rule counts + owner canaries) and copies the `v2.2.1` Hafs golden to `test/golden/v2_2_1/`.
2. **Dual-run harness:** `scripts/diff_v2_v3.py` runs v2.3.1 code (checked-out worktree or captured snapshot) vs v3 for a requested profile/sura/ayah and reports per-slice diffs with rule ids. v3-vs-v2.3.1 allowlist file (`docs/allowlist_v3_vs_v2_3.json`, owned by Dev C) enumerates every permitted difference with `{profile, scope, rule_id, defect_id, description, fixture}`; system test fails on unlisted diff and on stale allowlist entry.
3. **Intentional differences (19 profiles):**
   - **E-01** Allāh natural `madd_2` added (`madd_2.allah_lam`) — all 19.
   - **E-02** `ghunnah_tafkheem.heavy_ikhfa` added; existing `shadda_heavy` retained — all 19.
   - **D5** muqattaat canonical per-letter table (was all-`madd_6`); e.g. `حيطهر` letters now `madd_2`, alif none — all 19.
   - **D6** madd farq 10:51 now `madd_6` (Warsh: `madd_badal` superseded there) — all 19.
   - **E-06** optional-face catalog matching replaced with exact locators; only differences where the heuristic over/under-attached will appear (must be individually listed with evidence; otherwise parity).
   - **D-1** flag scope: unchanged for 19 (already source); Hafs changes.
   - **D-9** carrier model: fixes overlay false `madd_muttasil` on sākin `ى` (already fixed in v2.3.1; no new diff expected) and unifies single carrier `ىٰ` (already carrier in extended `_find_carrier`); confirm parity or list per-profile `madd_2` differences.
   - Already-fixed v2.3.1 items (KI-01 `ٰ` silent, item 7/8/start-r, strict lexer, cross-ayah silent) are baseline, not v3 diffs.
   - Any other observed difference must be fixed to parity (preferred) or added to the allowlist with rule id + evidence + scholarly flag.
4. **Ledger/overlay honesty:** support levels unchanged (8 full + 12 overlay); overlays still use Hafs/Kufi numbering; wording rules (§README) unchanged. No new claims.
5. **Emitted-rule audit:** for every profile, emitted rules (primary + secondary) exactly equal computed `supported_rules`; profile confidence/citations cover the same set; regenerate after E-02/D5/D6/Allāh changes.

### 6.6 Retired heuristics

- `_catalog_match_quality` (edit distance/prefix/suffix) is deleted; all optional faces carry compiled exact locators.
- `_key_matches` loose prefix/suffix logic becomes `word_matches_affixed` with closed tables (prefix و/ف/ب/ل/ك + pronominal suffix table); `_key` substring/folding is only used for muqattaat/basmala/loose keys where tables explicitly opt in; `lex_key` remains strict.
- `_find_carrier` (`engine.py:421-439`) replaced by `kernel/carrier.py` single-carrier model.

---

## 7. v2 backport contract

### 7.1 Split of fixes

- **Group A — output-preserving / CLI / docs (landed as v2.3.1 before v3 branching):** `labels_ar.py`, CLI `--arabic`, README/known-issues updates, KI-01 patch (`silent` includes `ٰ` in extended engine; affects 4 overlays, already in working tree), test updates. No Hafs vector change.
- **Group B — v2.4.0 Hafs vector-changing fixes (branch `release/v2.4`, 86-dim/23-rule layout):** one commit per H-item in order: H-01, H-02, H-03, H-05, H-13, H-09/H-16, H-10 (pause subset), H-04, H-06, H-12. Each commit: minimal legacy-path change + unit test mirroring the v3 fixture + golden diff entry.
- **Group C — v3-only:** `sakt` bit (H-15), shadda-heavy `ghunnah_tafkheem` (H-11), farq 19-profile change (H-07), all DSL/engine rework.

### 7.2 H-01..H-16 backport disposition

| ID | v3 handling | v2.4 backport | v2 vector fields | v2 golden impact |
|---|---|---|---|---|
| H-01 | Hafs v3 pack strips tatweel; single word | **Yes** — legacy tokenizer ignores `ـ` inside words; no pause 1 at tatweel | pause slice; `words`; stop/start keys | fixtures `2_124, 2_125, 3_75, 3_81, 17_72` + suras with tatweel (811 tokens) |
| H-02 | `madd_2.silah_sughra` / `madd_munfasil.silah_kubra` + metadata | **Yes** — add flags on `ۥ/ۦ` after `ه` (sughra `madd_2`, kubra `madd_munfasil` before hamza qatʿ); metadata additive | rules on 1,840 + 77 glyphs; `madd_2`/`madd_munfasil` counts | fixture `25_69`; sura hashes |
| H-03 | `hamzat_wasl.every_wasl` on every `ٱ` | **Yes** — flag āyah-initial `ٱ` (13,599 → 13,819) | primary rule on 220 vectors | suras with ayah-initial `ٱ` |
| H-04 | Shared start sifat re-eval (all 20) | **Yes** — re-run sifat editor in legacy `_start_word` (shared `SecondaryPhonemeEmbedder`) | start-variant sifat on 20 `ٱر` words (11:42, 24:28, 12:81, 77:48, 89:28; 38:42 unchanged) | fixture `11_41` start vectors |
| H-05 | `silent.silent_circle` only on `۟` letters | **Yes** — drop ambiguous `madd_2` on silent-circle `و/ي` (audit all 255 `و۟`) | rule slice on ≥204 vectors; `madd_2` count decrease | sura hashes (e.g. 2) |
| H-06 | 11:41 imāla on carrier `ٰ`, r fatha/heavy, metadata | **Yes** — move `imala` to carrier; r haraka `fatha`, isti 1; metadata additive | primary: 1 word (flags/haraka/sifat) | fixture `11_41` primary |
| H-07 | farq table `madd_6` all 20; before-waṣl unchanged | **No Hafs vector change** — document policy; 10:51 split fixed by H-01 | none (Hafs) | none (doc) |
| H-08 | H-01 + H-07 | Covered | — | — |
| H-09 | letter `ص` + `optional_seen` + metadata + face; no pause 6/silent | **Yes** — strip intra-word `ۜ`; remove pause 6 and `silent` on `ص`; `optional_seen` on 2:245/7:69 (52:37 already); metadata additive | pause slice; `silent`; `optional_seen` (2 vectors) | fixture/sura hashes for 2, 7, 52 if fixtures present |
| H-10 | `sakt` bit + four_hafs; pause precedence; 69:28 ha_sakt | **Pause subset only** — keep pause code 6 at 18:1, 36:52, 69:28 (don't let ayah-end 5 overwrite ۜ; ۜ precedence over ۗ); no intra-word pause (H-09). `sakt` bit is v3-only | pause slice on 18:1, 36:52, 69:28 | fixture `18_1`; sura hashes |
| H-11 | heavy_ikhfa all 20; shadda_heavy 19 only (Hafs off) | **No** — Hafs definition unchanged (legacy classical); 19 fix is v3 E-02 | none | none |
| H-12 | Single-carrier model, all 20 | **Yes** — drop seat `madd_2` when `ى/ي` immediately followed by `ٰ` (1,850 pairs); seat not carrier | `madd_2` on 1,850 tokens; `madd_246` stop variants for those pairs | corpus-wide sura hashes; audit count in manifest |
| H-13 | Unified silent `{ا,ى,ي,ٰ}` before `ٱ` | **Yes** — extend legacy fallback to `ي/ٰ` + cross-pause/next-āyah context where legacy data misses | likely few/no Hafs vectors; audit + fixtures | include in allowlist if any |
| H-14 | small-seen all 3 words with `optional_seen`/metadata/faces | **Yes** via H-09 (52:37 already flagged) | `optional_seen` on 2:245/7:69 | suras 2, 7 |
| H-15 | `sakt` bit (34-rule layout) | **No** — not in 23-rule layout; pause-code part in H-10 | — | — |
| H-16 | small-seen never silent | **Yes** via H-09 | `silent` cleared on 2 vectors | suras 2, 7 |

Backport scope summary: H-01, H-02, H-03, H-04, H-05, H-06, H-09, H-10 (pause), H-12, H-13, H-14/H-16 (via H-09); H-07/H-08/H-11/H-15 are v3-only/doc.

### 7.3 v2 golden refresh procedure

1. **Preserve reference:** copy current `test/golden/hafs_golden.{json,npz}` to `test/golden/v2_2_1/` unchanged (byte-identical; sha pinned in manifest). The `v2.2.1` tag stays untouched (+ annotated `v2.2.1-frozen`).
2. **Per-item diffing:** after each H-item commit on `release/v2.4`, run `scripts/diff_hafs_golden.py --base test/golden/v2_2_1/ --current test/golden/hafs_golden.{json,npz} --allowlist docs/v2_4_backport_manifest.json` (or compare live output to the v2.2.1 golden). Every changed fixture key/field and every changed `sura_primary_sha256` must be explained by the current item's vector fields; the script reports unexplained diffs as errors.
3. **Refresh:** when all H-items land, run `scripts/capture_hafs_golden.py --update --golden-version 2.4.0 --change-manifest docs/v2_4_backport_manifest.json`. Regenerate `hafs_golden.json` (`version: "2.4.0"`, add `change_manifest_sha256`, `base_reference: "v2.2.1"`) and `.npz`; update `test/test_quran_data_rules.py` pinned annotation and stop/start counts (recompute; document before/after per rule in manifest).
4. **Flip frozen tests to fix assertions (not delete):**
   - `test/test_riwayat_hafs_review_fixes.py::test_hafs_legacy_frozen_characterization` → assert fixed behavior (e.g. 2:62 24 words, 2:37 `madd_2` on `ۥ`, 1:2 `hamzat_wasl`, 11:41 carrier).
   - `test/test_riwayat_independent_acceptance.py::test_hafs_review_hafs_legacy_frozen` and `test_hafs_review_docs_frozen_honesty` → update to v2.4 fix statements.
   - README "Frozen Hafs legacy observations" paragraph + `docs/riwayat/known-issues.md` §2 → mark fixed in v2.4.0 (keep v2.2.1 historical note).
5. **New regressions on v2.4:** one named test per H-item with locators from research §5.1 (`test/test_hafs_backport_fixes.py`), plus `test/test_hafs_golden_diff_allowlist.py`.
6. **Release:** run full suite (existing 320 adapted), golden tests, diff allowlist; tag `v2.4.0`; publish CHANGELOG + manifest.

### 7.4 Compatibility / tag policy

- `v2.2.1` + `v2.2.1-frozen`: immutable **last frozen reference**; its golden copy lives in `test/golden/v2_2_1/` on both v2.4 and v3.
- `v2.3.1`: current 20-riwayah baseline with uncommitted CLI/Arabic/KI-01 work committed; baseline for v3 extended diff.
- `v2.4.0`: final v2 feature release; 86-dim/23-rule Hafs with fixes; supported for docs/security only after `v3.0.0`.
- `v3.0.0-rc.N` → `v3.0.0`: unified engine; layout `riwayat-v3-97`.
- Never move tags; never publish v3 under v2 tags; v2.4 and v3.0 branches share no runtime code beyond copied tables/tests.

---

## 8. Verification & acceptance

### 8.1 Unit-test obligations (`test/engine/`, owned by unit tester; fixture data owned by devs)

| Test module | Obligation |
|---|---|
| `test/engine/test_schema_validation.py` | Every `rules/**` document validates against its JSON Schema; unknown predicate/effect/metadata/top-level keys rejected; version headers consistent; `rules/rulepack.lock.json` matches; L-01..L-22 lint suite passes (and negative tests for each lint code) |
| `test/engine/test_predicates.py` | Unit tests for every predicate in §3.3, including selector defaults (`same_word`, skip seats/pause, `allow_next_ayah_context`), `sakt_between`, strict `lex_key` false-positive class (`هارون`, `سواء`, `سوءا`, `سبلا`, `بلٰؤا`, `سترا`, `لجى`, `سجى`, `وجيء`, `تراءت`) and true positives (Ibn Dhakwan 10:13/10:47/3:184/4:62/39:71/19:43; Warsh 2:2/11:41/17:72/9:109; 83:14 `ران`; Abu al-Harith/Duri Kisai qaf ishmam 11:77/29:33/39:69/89:23; Khalaf 7:143 `ترىٰنى`) |
| `test/engine/test_effects_conflicts.py` | Every effect unit-tested; exclusive group priority/suppression trace; madd chain `6 > muttasil > munfasil > badal > madd_2`; tie requires `overrides`; `clear_flag` explicit; layering base→profile→overlay→faces; `set_letter` rejected at runtime; `flag_scope` source only |
| `test/engine/test_rule_fixtures.py` | Runs the fixture runner over all rules/profiles: every rule ≥1 positive + ≥1 negative fixture; expected flags/haraka/metadata/cross/restore/faces/letter match; negative controls per lexical class; disabled-profile non-emission; fixture counts per rule reported (minimum 34×2; recommended ≥120 total) |
| `test/engine/test_rulepack_compiler.py` | Deterministic compile (same sha256 across two clean builds), predicate index structure, layout rule-index mapping, lock content, `python -m tajweed_embeddings.dsl.compiler --check` returns 0, `--check` fails on tampered input; runtime imports no YAML |
| `test/engine/test_tokenizer_effective.py` | Tokenizer/carrier/keys: tatweel, markers, `ۜ` intra-word/standalone, `آ`→`ا`+maddah, pause precedence, single carrier model (H-12 pairs, `ى` sukun/shadda), hints validation/remap, overlay word_ops/delete_tokens, context prev/next, subtext exact/slice/custom paths, count/full-sura carry, determinism |
| `test/engine/test_hafs_profile_fixes.py` | Named H-01..H-16 tests with exact locators (2:62 24 words; 2:86 13; 10:51 11; 2:37/11:42 `ۥ` madd_2; 10:51 `ۦ` madd_munfasil vs 2:80; 1:2/1:6 `hamzat_wasl`; 11:42/24:28/12:81/77:48/89:28 start r light; 38:42 heavy; 2:86 silent waw no madd_2; 11:41 carrier/metadata/r heavy; 2:245/7:69/52:37 small-seen; 18:1/36:52/75:27/83:14 sakt + 69:28 ha_sakt; **83:14 sakt blocks idghām**; 2:25 ghunnah_tafkheem heavy_ikhfa for 19 / shadda_heavy policy; 1:1 Allāh madd for 19) |
| `test/engine/test_hafs_v3_vs_v2_allowlist.py` | Compares v3 Hafs vs immutable v2.2.1 golden (and v2.4 output): every differing token/vector slice must match an allowlist entry `{sura, ayah, token, slice, rule_id/H-x, defect}`; zero unlisted diffs; zero stale entries |
| `test/engine/test_profiles_tables.py` | Profile/table schemas; madd policy table all 20 (unchanged values except documented); per-riwayah tables normalized/strict; locator resolution per profile; overlay source/compiled validation; optional-face schema/default/base/skeleton/dedupe; supported_rules computed = emitted audit; conflicts/deferred honesty |
| `test/engine/test_secondary_sifat.py` | All 9 stop + 2 start mechanics; cross maps; restore maps; `madd_246` stop-only; un-silence `ا/ى/ي/ٰ`; silat mīm stop; naql stop/start; idghām kabīr restore; start sifat re-eval all 20; Warsh rāʾ tarqīq/lām taghlīẓ (exceptions, disputed) and base rāʾ/lām chain cases (3:16, 2:20, 2:40/77:48/24:28 primary heavy, 12:21/2:61 `مصر`, 34:12 `القطر`, 89:4 `يسر`); only istiʿlāʾ bit mutable |
| `test/engine/test_trace.py` | Trace schema validates; levels summary/matched/full; predicate truth values; suppressed conflicts recorded; deterministic ordering; golden trace snapshots (2:2, 2:62, 10:51, 11:41, 2:25, 1:1); CLI `--explain` JSON equals API trace; `trace=False` no overhead observable |
| `test/engine/test_cli_v3.py` | `--explain`, `--trace-level`, `--trace-format`, `--list-rules`, `--engine-info`, `--version`, `--list-riwayat`, `--riwayah` (incl. Arabic/alias), `--arabic`, `-s`, `-q`; exit codes 2 on errors; existing CLI invocations/default banner unchanged except v3 metadata |
| `test/engine/test_api_compat.py` | Public API surface preserved (signatures, list behavior, `realize`, `extend_segment`, `compare`, `score`, `madd_count`, mapping helpers, `available_riwayat` order); additive attrs `engine_info`, `rule_set_version`, `trace`; v2 layout decode via `embedding_to_text(layout_version=...)`; migration errors/messages; deprecated aliases behave |
| `test/engine/test_invariants_props.py` | Property/invariant checks on representative corpus: flags only valid rule names; one-hot letter; haraka ≤ one-hot; pause bits ∈ {0,1}; row shape 97; `realize()` length-preserving and only variant indices changed; `extend_segment` offsets; trigger consistency (qalqalah only on ق ط ب ج د, madd flags only on carriers, hamzat_wasl only on ٱ, silent only on silent seats, etc.); no `riwayah ==` branches in kernel/dsl (AST/grep audit); random-Unicode subtext never raises |
| `test/engine/test_backport_spec.py` | (unit tester on `release/v2.4`) `test_hafs_backport_fixes.py` per H-item, updated golden, diff allowlist test, refreshed `test_quran_data_rules.py` counts |

### 8.2 System-test obligations (`test/system/`, `scripts/`, owned by system tester)

| Check | Obligation / expected |
|---|---|
| Full corpus sweep | `scripts/sweep_v3.py --profiles all --surahs all --json report.json`: all 20 profiles × all local āyāt (Hafs 6,236; full packs local counts; overlays 6,236 identity) ≈ 124.6k āyāt / ~6.8M vectors; zero errors; finite vectors; shape `embedding_dim==97`; words cover all vectors; `realize` spot checks; per-profile timings recorded; within §4.7 budget |
| Golden — v3 Hafs vs v2 | Lookup table of v3 Hafs vs v2.2.1 (and v2.4) outputs; every diff maps to allowlist entry; counts per H-item; zero unexplained; allowlist reviewed and signed in report |
| Golden — v3 extended vs v2.3.1 | Same per profile; covers E-01/E-02/D5/D6/E-06 and any carrier/face changes; zero unlisted diff; zero stale entries |
| v2 backport golden | On `release/v2.4`: refreshed golden passes; diff vs `test/golden/v2_2_1/` matches `docs/v2_4_backport_manifest.json` exactly; all legacy tests updated not deleted; `test_quran_data_rules` counts recomputed |
| Emitted-rule audit | For each of 20 profiles, emitted rule set (primary + stop/start, full sweep) exactly equals computed `supported_rules`; confidence/citations cover the same set; no stale overclaim. Hafs = 24 rules incl. `sakt` |
| Anti-cosmetic 20×20 | All 20 profiles have pairwise-distinct corpus vector signatures; no non-Hafs equals Hafs; per-rule slice witnesses (research 20×20 witnesses) hold |
| Cross-āyah checks | `silent` cross-āyah target count exact (v2.3.1 695 non-Hafs targets incl. 4 dagger-alif; Hafs target count computed from v3 pack); madd munfasil across āyāt; idghām crosses; `next_cross_start` propagation; no stop-side cross leak; `sakt_between` blocks expected idghām |
| Optional-face audit | Full sweep: 0 invalid flags; 0 duplicate `(idx, rule)`; 0 default-not-base mismatches; 0 text-skeleton mismatches; all `source`/`confidence` present; exact locators resolve |
| Lexical audit | 0 false-class imala/taqlil vectors; positives intact; `تراءت` (8:48) deferred in all profiles |
| Determinism / offline / read-only | `build_rulepack --check`, `build_v3_hafs_pack --check`, `build_v3_packs --check`, `build_v3_overlays --check` all RC 0 byte-identical; constructor no network/subprocess/writes; read-only `data_dir` test all 20; size budget (`data/engine` ≤ 12 MB, total ≤ 25 MB) |
| Package/API/CLI | package-data globs contain only `sifat.json` + `data/engine/**`; `available_riwayat()` 20 order; alias/Arabic resolution; `madd_count` validation; `optional_faces`; `--list-riwayat` format; `--explain`; `--list-rules`; `--engine-info`; `--version`; honesty wording (8 full + 12 overlay) |
| Trace/explain | Trace golden snapshots stable; CLI/API equivalence; suppressed conflicts present in trace; trace schema validated by system script |
| Performance | Sweep + constructor + trace-overhead budgets measured and recorded in report; no regression > budget |
| Regression guardrails | Existing v3-updated tests pass; frozen-defect characterization tests rewritten to fix assertions; independent acceptance tests adapted with documented changes |

### 8.3 Acceptance criteria (measurable; derived from research AC-1..AC-9)

| AC | Criterion (measurable) |
|---|---|
| **AC-1 unified engine** | Single `dsl.evaluator.RuleEngine` path executes for all 20 profiles; AST/grep audit (`rg 'riwayah\s*==\|is_legacy_hafs\|if.*riwayah' src/tajweed_embeddings/{dsl,kernel,embedder/tajweed_embedder.py}`) finds 0 rule branches; no `RiwayahRuleEngine`, no `rules_gen` runtime/build import; 20 profiles embed through the same call path (instrumented test asserts same `RuleEngine` class + compiled rulepack sha) |
| **AC-2 formal rules** | 34/34 vector rules have ≥1 DSL doc, ≥1 citation, confidence, review status, ≥1 positive + ≥1 negative fixture (0 missing); all docs validate against schema; lint 0 errors; `build_rulepack --check` exit 0 with identical sha256 across two clean runs; runtime wheel imports no YAML |
| **AC-3 Hafs v3 clean** | H-01..H-16 named tests pass with locators; Hafs emits exactly the 24 supported rules on corpus; Hafs layout = 97/34; zero legacy frozen-defect assertions remain |
| **AC-4 v2 backport** | `release/v2.4` keeps dim 86/23 rules; backported items (H-01..H-06, H-09, H-10 pause, H-12, H-13, H-14/16) verified by named tests; refreshed golden's every changed hash/fixture maps to a manifest item; unexplained diffs = 0; all updated legacy tests pass; `v2.2.1-frozen` tag resolves to `60e5f10` |
| **AC-5 diff allowlists** | v3-vs-v2 Hafs allowlist and v3-vs-v2.3.1 extended allowlist pass with 0 unlisted and 0 stale entries; each entry has rule_id or defect id (H-xx/E-xx/D-x) |
| **AC-6 corpus** | Full 20×114 sweep 0 errors / 0 non-finite / 0 shape errors; emitted-rule audit 20/20 exact; anti-cosmetic 20×20 distinct; cross-āyah silent target set matches expected count; optional-face audit 0 mismatches; lexical audit 0 false positives; sweep within §4.7 time budget |
| **AC-7 trace/explain** | `tajweed-trace/1` schema validation passes; golden trace snapshots for 2:2, 2:62, 10:51, 11:41, 2:25, 1:1 match; CLI `--explain --trace-format json` reproduces API trace; suppressed conflicts are recorded for every exclusive-group loss |
| **AC-8 data/provenance** | Every profile/overlay/table/face/rule has source + confidence; conflicts recorded; `scholar_reviewed` never appears without reviewer+date; offline/read-only tests pass for all 20; size budget met; no unlicensed content introduced |
| **AC-9 compat** | All v2 public methods/signatures retained (tested); additive `engine_info`/`rule_set_version`/`trace` present; `docs/MIGRATION.md` documents old→new per H-xx/API/CLI; CLI existing invocations unchanged in behavior (except v3 metadata/source label); aliases/mapping helpers/`madd_count`/`realize` unchanged; `embedding_to_text` decodes v2 layouts via `layout_version` |

### 8.4 Standard commands

```bash
# v3 development
.venv/bin/python -m pytest -q                              # full suite (v3 + adapted legacy)
.venv/bin/python -m pytest test/engine -q                      # unit obligations
.venv/bin/python -m tajweed_embeddings.dsl.compiler --check  # schema + lint + deterministic compile
.venv/bin/python -m tajweed_embeddings.dsl.fixtures --check --profiles all
python scripts/verify_v3.py                                # offline manifest/schema/fixture/size audit
python scripts/sweep_v3.py --profiles all --surahs all --json /tmp/v3_sweep.json
python scripts/diff_v2_v3.py --profile all --out /tmp/v3_diff.json

# v2.4 backport branch
.venv/bin/python -m pytest -q
python scripts/diff_hafs_golden.py --base test/golden/v2_2_1 --current test/golden/hafs_golden --allowlist docs/v2_4_backport_manifest.json
```

---

## 9. Developer work breakdown — 3 parallel developers

### 9.1 Strict file/directory ownership (no cross-owner edits; requests go to the owner)

| Owner | Owned paths (write) | Explicitly not owned |
|---|---|---|
| **Dev A** — kernel + DSL + compiler + embedder core | `src/tajweed_embeddings/dsl/**`; `src/tajweed_embeddings/kernel/**` except `kernel/secondary.py`, `kernel/sifat.py` (owned by C); `src/tajweed_embeddings/embedder/{embedding.py,tajweed_embedder.py}`; `src/tajweed_embeddings/__init__.py`, `embedder/__init__.py`, `riwayat/__init__.py`, `riwayat/layout.py`; `src/tajweed_embeddings/build/{__init__,hashing,rulepack,manifest}.py`; `scripts/build_rulepack.py`; `rules/schema/**`; `rules/stages.yaml`; `rules/rulepack.lock.json`; `src/tajweed_embeddings/data/engine/{rulepack.json.gz,MANIFEST.json}`; `src/tajweed_embeddings/data/engine/profiles.json.gz`, `tables.json.gz` (generated by A's compile; sources owned by B/C) | `rules/rules/**`, `rules/profiles/**`, `rules/tables/**`, `rules/fixtures/**`, `rules/overlays/**`; `kernel/secondary.py`, `kernel/sifat.py`; `embedder/cli.py`, `embedder/labels_ar.py`; data/engine/text, data/engine/overlays; `tests/**` |
| **Dev B** — Hafs v3 profile + v2 backport | `rules/profiles/hafs.yaml`; `rules/tables/hafs/**`; `rules/rules/hafs/**`; `rules/fixtures/hafs/**`; `src/tajweed_embeddings/build/hafs_pack.py`; `scripts/build_v3_hafs_pack.py`; `src/tajweed_embeddings/data/engine/text/hafs.json.gz`; on branch `release/v2.4`: `src/tajweed_embeddings/embedder/{tajweed_embedder.py,tajweed_rules_embedder.py,secondary_embedder.py,sifat_editor.py}` (legacy v2 files), `scripts/capture_hafs_golden.py`, `scripts/diff_hafs_golden.py`, `test/golden/hafs_golden.*`, `test/golden/v2_2_1/**`, `docs/v2_4_backport_manifest.json`, `docs/MIGRATION.md` (H-item table) | v3 `embedder/tajweed_embedder.py`; `rules/rules/base/**`; `rules/profiles/<19>.yaml`; `dsl/**`; `kernel/**`; CLI |
| **Dev C** — 19-riwayat migration, profiles, secondary/sifat data+kernels, CLI | `rules/rules/base/**`; `rules/profiles/<19>.yaml`; `rules/tables/base/**`, `rules/tables/<19>/**`; `rules/overlays/**`; `rules/fixtures/non_hafs/**`; `rules/catalog.yaml` (base catalog); `src/tajweed_embeddings/kernel/{secondary.py,sifat.py}`; `src/tajweed_embeddings/build/{normalize,packs,overlays}.py`; `scripts/build_v3_packs.py`, `scripts/build_v3_overlays.py`; `src/tajweed_embeddings/data/engine/text/<7 full>.json.gz`; `src/tajweed_embeddings/data/engine/overlays/*.json.gz`; `src/tajweed_embeddings/embedder/cli.py`, `embedder/labels_ar.py`; `docs/allowlist_v3_vs_v2_3.json`; retire moves of legacy `riwayat/{engine,normalize,secondary,sifat}.py` after parity | `kernel/{types,tokenizer,effective,hints,encoding,layout,catalog,store,trace}.py`; `dsl/**`; `embedder/tajweed_embedder.py`; `rules/profiles/hafs.yaml`; `hafs` pack; `test/**` |
| **Unit tester** | `test/engine/**`; adapted legacy tests on both branches | production/data paths |
| **System tester** | `test/system/**`; `scripts/sweep_v3.py`, `scripts/verify_v3.py`, `scripts/diff_v2_v3.py`, `scripts/capture_v23_snapshot.py`; `test/golden/v2_3_1_extended/**`, `test/golden/engine/**` | production/data paths |
| **Repo owner / Architect** | Phase 0 commits/tags; review/merge; this document | — |

`rules/schema/**`, `rules/stages.yaml` and the predicate/effect registries (`dsl/predicates.py`, `dsl/effects.py`) are frozen at **M1 exit**; vocabulary changes after that are Dev A-only edits with a change note, and B/C adapt their docs.

### 9.2 Dev A — Kernel + DSL (tasks, interfaces, handoff)

| Task | Output | Depends on |
|---|---|---|
| A1 schema + stages + models + loader | `rules/schema/**`, `rules/stages.yaml`, `dsl/{schema,models,loader}.py`; example rule doc validates | — |
| A2 predicates + effects + conflicts + validators | `dsl/{predicates,effects,conflicts,validator}.py` with full §3.3/§3.4 vocabulary and L-01..L-22 skeleton | A1 |
| A3 kernel core | `kernel/{types,layout,keys,carrier,tokenizer,hints,store,context,effective,trace}.py`; `V3Store`, `EffectiveAyahBuilder`, tokenizer/carrier | A1 |
| A4 compiler + catalog | `dsl/{compiler,rule_catalog}.py`, `build/{hashing,rulepack,manifest}.py`, `scripts/build_rulepack.py`; deterministic `rulepack.json.gz` + lock + `--check`; fixture runner `dsl/fixtures.py` | A1–A3 |
| A5 evaluator | `dsl/evaluator.py` (`RuleEngine`), predicate index, trace collection, `RuleResult` | A2–A4 |
| A6 encoding + embedder refactor | `kernel/encoding.py`; `embedder/{embedding,tajweed_embedder}.py` single v3 path; public API additions; retire legacy imports in v3 files (deletion coordinated with C after parity) | A3, A5, C's `kernel/{secondary,sifat}.py` |
| A7 trace/explain API + migration decode | trace API on embedder, `--explain` hooks for CLI, `embedding_to_text(layout_version=...)`, engine info, `LAYOUT_V3` exports | A6, C CLI |
| A8 performance + package integration | index tuning, caches, constructor/perf budgets, manifest aggregation, package-data globs | A4, A6 |

**Handoffs**
- At M1 to B/C: `rules/schema/*`, `rules/stages.yaml`, `dsl/models.py`, full predicate/effect vocabulary signatures, `kernel/types.py`, `EffectiveAyah`/`RuleResult`/`CompiledProfile`/`CompiledRulePack` shapes, compile commands, fixture format, example rule/profile docs (from §3). This is the blocking handoff.
- At M2 to B/C: `RuleEngine.apply` callable against compiled packs, `EffectiveAyahBuilder.build`, `V3Store` schema, `build_rulepack --check`.
- At M3 to C/testers: trace API + `TajweedEmbedder` v3 surface, `engine_info`, fixture runner CLI, compiled rulepack + lock, performance numbers.
- To unit tester: schema documents, DSL vocab table (§3.3/3.4), predicate/effect semantics, trace schema, fixture runner CLI, public API list; to system tester: build/compile commands, manifest schema, trace goldens.

### 9.3 Dev B — Hafs v3 profile + v2 backport (tasks, interfaces, handoff)

| Task | Output | Depends on |
|---|---|---|
| B1 v2.4 branch hygiene (with system tester) | `release/v2.4` from `v2.3.1`; `test/golden/v2_2_1/` copy; first diff script skeleton | Phase 0 |
| B2 Hafs v3 pack builder (early delivery) | `build/hafs_pack.py`, `scripts/build_v3_hafs_pack.py`, `data/engine/text/hafs.json.gz` + audit (normalization, marker→hint/locator, tatweel strip, small-seen, pause categories) — **deliver by M1 exit** so C can rebase overlays | A3 schema; A1 hint schema |
| B3 Hafs profile + tables + fixtures | `rules/profiles/hafs.yaml`, `rules/tables/hafs/**`, `rules/rules/hafs/**`, `rules/fixtures/hafs/**` (H-01..H-16 locators; two-hamza 41:44, imala 11:41, ishmam 12:11, small-seen, sakt, pause precedence, muqattaat/farq/allah enablement, disable list; supported_rules expectation 24) | A1/A4, B2 |
| B4 v2.4 backport items | commits H-01, H-02, H-03, H-05, H-13, H-09/H-16, H-10 (pause), H-04, H-06, H-12 on `release/v2.4`, each with test + diff entry; `v2_4_backport_manifest.json` | Phase 0; this doc §7 |
| B5 v2 golden refresh | `scripts/capture_hafs_golden.py --update` integration, diff allowlist test, refreshed counts tests + flipped frozen tests, `hafs_golden.{json,npz}` v2.4.0, tag candidate | B4 |
| B6 migration notes + v2 diff data | H-item table in `docs/MIGRATION.md`; Hafs v3 vs v2.2.1 diff/allowlist data `docs/allowlist_hafs_v3_vs_v2.json` | B3, B5 |
| B7 v2.4 release candidate | full v2 suite + manifest review; `v2.4.0` tag candidate | B5, B6 |

**Handoffs**
- Early (M1) to Dev C: Hafs v3 pack + locator conventions + pause precedence + small-seen word treatment (for overlay rebase).
- M2 to Dev A: Hafs profile/table source files for compilation (A compiles; B never hand-edits compiled artifacts).
- M3 to unit tester: Hafs fixtures (H-01..H-16), Hafs profile expected `supported_rules` (24), rule enablement/disable list, Hafs pack build command.
- M3–M4 to system tester: `release/v2.4` branch, backport manifest, golden refresh artifacts, v2 golden diff allowlist data, Hafs v3 diff allowlist data; `docs/MIGRATION.md` table.

### 9.4 Dev C — 19-riwayat migration, profiles, secondary/sifat, CLI (tasks, interfaces, handoff)

| Task | Output | Depends on |
|---|---|---|
| C1 base rule docs (34 vector rules) | `rules/rules/base/**`, `rules/catalog.yaml` — ported from `RiwayahRuleEngine.apply` stages + legacy classifier post-processing (Allāh, muqattaat, farq, tanwīn seat, trigger tables); every rule has fixtures/negative controls (shared with B's Hafs fixtures where applicable) | A1 schema (blocking); can draft while A builds |
| C2 19 profiles + tables | `rules/profiles/<19>.yaml`; `rules/tables/base/**` (letter classes, ikhfa/idgham sets, allah words, muqattaat, farq, pause precedence, wasl, sifat base, idgham pairs) and `rules/tables/<19>/**` (lexical lists, muqattaat imala, qaf ishmam, sakt, ra/lam exceptions, faces) | A1, C1, B2 (for Hafs-base locators) |
| C3 secondary + sifat kernels | `kernel/secondary.py` (9 stop + 2 start mechanics, restore maps, `on_stop`/`on_start` application, profile tables, start sifat re-eval all 20), `kernel/sifat.py` (base + table-driven Warsh rāʾ/lām) | A3 `kernel/types`; interface §4.4 |
| C4 v3 packs + overlays build | `build/normalize.py`, `build/packs.py`, `build/overlays.py`; `scripts/build_v3_packs.py`, `scripts/build_v3_overlays.py`; `data/engine/text/<7>.json.gz`; `data/engine/overlays/*.json.gz`; rebase + validate all overlay ops on Hafs v3 | B2, A1/A3, C2 |
| C5 CLI v3 integration | `embedder/cli.py`, `labels_ar.py`; `--explain`, `--trace-level`, `--trace-format`, `--list-rules`, `--engine-info`, `--version`; keep existing flags/exit codes/Arabic support | A6/A7 API, C1 |
| C6 19-profile parity + allowlist | `scripts`-assisted diff vs v2.3.1 snapshot; fix to parity or document intentional differences (E-01/E-02/D5/D6/E-06); `docs/allowlist_v3_vs_v2_3.json` | C1–C4, system tester snapshot |
| C7 legacy retirement + docs | after parity: remove `riwayat/{engine,normalize,secondary,sifat}.py`, move `rules_gen` → `archive/rules_gen` (with A), update README/architecture references (review coordination) | C6, A6 |
| C8 evaluator perf tuning with A | index choice, rule lookup; sweep time within budget | A5, C1 |

**Handoffs**
- At M1 to A: predicate/effect needs beyond §3.3/3.4 via issue (A owns registry); base rule doc structure feedback.
- At M2 to A: `kernel/{secondary,sifat}.py` matching §4.4; base rule docs + fixtures for compile; 7 pack/overlay sources.
- At M2–M3 to B: Hafs applicability notes on base rules (heavy_ikhfa/shadda_heavy enablement, small-seen, sakt, pair table `lam_ra`).
- At M3 to unit tester: base rule docs + fixtures, 19 profile/table source, secondary/sifat behavior matrix, overlay source, CLI flag matrix.
- At M3–M4 to system tester: parity allowlist data, 19-profile diff report, emitted-rule audit expectations, CLI commands.

### 9.5 Interface delivery schedule (blocking gates)

```
M0  Phase 0: v2.3.1 commit/tag; branches v3 + release/v2.4; v2.2.1 golden copy; v2.3.1 extended snapshot.
M1  A → schema/stages/models/vocab/types (freeze)       [blocks B3, C1, C2]
    A → kernel tokenizer/store/effective skeleton (types)
    B → Hafs v3 pack + hints/locator conventions         [blocks C4 overlays]
    B → v2 backport batch 1 (H-01, H-02, H-03)
    C → normalize/build skeleton + first base rules (core_consonants, madd_classification)
M2  A → compiler + evaluator + encoding + embedder path (single engine, Hafs + fixtures)
    B → Hafs profile/tables/fixtures; backport H-04..H-13 batch
    C → all base rules + 19 profiles/tables + secondary/sifat + 7 packs + overlays
M3  A → trace API + perf + fixture runner; C → CLI v3 + parity allowlist; B → v2 golden refresh + diff data
M4  Verification (sweep, invariants, allowlists, audits, budgets); fix defects; migration docs
M5  RC → v2.4.0 + v3.0.0 tags
```

### 9.6 Suggested order & integration cadence

- Week 1 (M1): A lands schema/vocab/types first (days 1–2). B builds Hafs pack and starts v2 backport (independent). C ports core/madd rules and secondary/sifat interfaces. Daily contract sync on predicate/effect gaps; A-only vocab edits.
- Week 2 (M2 first half): A compiler/evaluator/encoding + embedder; C all rules/profiles/overlays; B Hafs profile + remaining backport. Integration checkpoint: Hafs 1:1/2:2/2:62/10:51/11:41/2:245/18:1 embed via unified engine; v2.4 backport green on `release/v2.4` fixtures.
- Week 3 (M2 second half–M3): parity diff harness on full fixture corpus; fix or allowlist every difference; trace + CLI; fixture runner; perf measurement.
- Week 4 (M4): full sweep, audits, performance, read-only/offline, documentation (`docs/MIGRATION.md`, README/CHANGELOG), RC.
- Merge discipline: each dev works on own branch off `v3` (B's v2 work on `release/v2.4`); PRs only touch owned paths; A owns `v3` integration merges; system tester runs sweep nightly on `v3` after M2.

---

## 10. Risks, open questions, phases & milestones

### 10.1 Risk register

| # | Risk / open question | Status / mitigation | Owner |
|---:|---|---|---|
| R-1 | Hafs 11:41 imāla contract (H-06) | **Decided** D-8 (keep imāla, carrier `ٰ`, r fatha/heavy, metadata); HS-1 scholarly sign-off; change is table/fixture-local | Architect + Scholarly review |
| R-2 | Flag extent (D1) | **Decided** D-1: `source` all 20; v3 Hafs diff allowlisted; `span` reserved for v2-compat compile only | Architect |
| R-3 | `ghunnah_tafkheem` definition (H-11/E-02) | **Decided** D-2: two named rule ids; `heavy_ikhfa` all 20, `shadda_heavy` 19 only (Hafs off); HS-2 sign-off | Tajweed review |
| R-4 | Madd farq / before-waṣl (H-07) | **Decided** D-5: farq table all-20 `madd_6` (10:51); before-waṣl `silent`+`madd_2`; count policy metadata; HS-4 | Product/tajweed + Architect |
| R-5 | Small-seen reading (H-09) | **Decided** D-7: keep `ص` + `optional_seen` + metadata + face (sin/sin/sad Hafs defaults); HS-5 | Tajweed/data owner |
| R-6 | Sakt model (H-10) | **Decided** D-7: four_hafs + 69:28 ha_sakt; sakt blocks idghām; pause precedence ۜ highest; HS-6 | Architect + tajweed |
| R-7 | Sifat/carrier kernel boundary | **Decided**: kernel `ProfileSifatEngine` + `carrier.py`; profile tables for Warsh rāʾ/lām; DSL emits flag only; chain-vowel tie-break stays kernel (needs `wasl_embeddings`) | Architect |
| R-8 | DSL performance/determinism | Compiled index by `(stage, anchor)` + caches; budgets §4.7; benchmark at M3–M4; trace off ≤5% overhead | Dev A + system tester |
| R-9 | Rule-id stability/schema evolution | Rule ids immutable (lock file); deprecation fields; schema versions independent; compiled-hash pinning (L-02/L-16) | Architect |
| R-10 | Data licensing/legal | Open product/legal item; unchanged: NOTICE/sources/manifest pinned; no new unlicensed data; KFGQPC/QD1/Quranpedia caveats remain | Product/legal |
| R-11 | Source conflicts (`تراءت`, Susi 11:41, Qunbul ṣirāṭ, Warsh 68:1, etc.) | Encoded as conflicts/optional faces, never silently resolved; review statuses honest; HS register | Scholarly review |
| R-12 | Overlay quality / rebase on Hafs v3 | Explicit locators only (no heuristics); rebase validation fails on unmatchable ops; diff allowlist; honesty wording | Dev C + data owner |
| R-13 | Backport scope (H-06/H-12/H-07/H-11) | **Decided** §7.2: backport H-01..H-06, H-09, H-10 pause, H-12, H-13, H-14/16; v3-only H-11/H-15; H-07 doc; v2.4.0 final v2 feature release | Product/architect |
| R-14 | Uncommitted working tree | **Resolved process**: Phase 0 commits as v2.3.1 before branching; nothing lost; baseline tags defined | Repo owner |
| R-15 | Test runtime/volume (~350 s v2 sweep) | Bounded CI corpus ≤ 90 s; full sweep nightly/opt-in with workers; trace golden snapshots small | System tester |
| R-16 | Consumer migration (86→97 Hafs, layout ids) | New layout id `riwayat-v3-97`; v2 specs decode-only; `MIGRATION.md`; padding helper note; tests for migration errors | Architect/product |
| R-17 | Pause precedence changes (v3 Hafs) | `base/pause_precedence` explicit table; corpus audit of multi-pause sequences; Hafs diff allowlist entries per changed vector; HS-6 | Dev B + system tester |
| R-18 | Hafs `get_text()` breaking change | Documented in §1.3/MIGRATION; canonical v3 effective text; raw text available from v2 branch; tests assert new behavior | Architect/Dev B |
| R-19 | Runtime YAML dependency | Compiled JSON only at runtime; PyYAML in dev extra; lint/test asserts runtime imports no YAML | Dev A |
| R-20 | Muqattaat / farq changes for 19 profiles | Intentional-difference register (D5/D6) + scholarly sign-off HS-3/HS-4; per-profile override tables available if review reverses | Dev C + scholarly |
| R-21 | Golden churn in v2.4 (H-12 1,850 tokens, H-01 811 tokens) | Machine-readable change manifest + diff allowlist; review required before tag; v2.2.1 copy immutable | Dev B + system tester |
| R-22 | Overlay token drift from H-01/H-09 | Overlay rebase build fails loudly on unmatchable ops; curated resolution documented | Dev C |
| R-23 | Scope creep (rawm/ishmām, waqf-on-hamza, stop styles) | Explicitly out of scope §1.1; listed in `deferred_rules`/README; not claimed in `supported_rules` | Architect |

### 10.2 Open questions / scholarly sign-off (defaults ship)

See §5.5 HS-1..HS-7; none block development. Additional open questions tracking:
- Legal review of KFGQPC/Quranpedia/QD1 redistribution (R-10) — product/legal; not a v3 code blocker.
- Whether any profile should explicitly override the canonical muqattaat table (`all_six` etc.) after review — one-table change, fixture/golden update.
- Whether Hafs should enable `ghunnah_tafkheem.shadda_heavy` after HS-2 — one-line `rule_enablement` change + fixtures, allowlist entry.
- Whether 11:41 review chooses heavy-r/no-imāla alternative — change `hafs/imala_11_41` + fixtures.
- `تراءت` (8:48) remains deferred; no rule doc/fixture expects it.

### 10.3 Phases & milestones (exit criteria)

| Phase | Window | Exit criteria (all must hold) |
|---|---|---|
| **M0 — Baseline** | Day 0–1 | Current working tree committed as `v2.3.1` + tag; `v2.2.1-frozen` tag added on `60e5f10`; `v3` and `release/v2.4` branches created; `test/golden/v2_2_1/` copy created; `test/golden/v2_3_1_extended/` snapshot captured; no existing file reverted |
| **M1 — DSL foundation & pack schemas** | Week 1 | A1/A2/A3 schema/stages/models/vocab/types frozen and published; example rule validates; B2 Hafs v3 pack builds deterministically + audit; B backport H-01..H-03 tests green on `release/v2.4`; C build skeleton + core_consonants/madd_classification rule docs compile; unit tester has schema + fixture format |
| **M2 — Rules, profiles, kernels, embedder** | Weeks 2–3 | Single v3 `TajweedEmbedder` path embeds Hafs + all 19 on fixture corpus; 34 rule docs + 20 profiles + tables + 7 packs + 12 overlays compiled; secondary/sifat kernels all 20; all H-item tests pass (v3 + v2.4); fixture runner green for all rules; `build_rulepack --check` deterministic |
| **M3 — Parity, trace, CLI, v2 golden** | Weeks 3–4 | v3-vs-v2 Hafs allowlist and v3-vs-v2.3.1 extended allowlist complete with zero unlisted differences; trace API + CLI `--explain`/`--list-rules`/`--engine-info` working; v2.4 golden refreshed + manifest + diff allowlist test green; `v2.4.0` tag candidate; `docs/MIGRATION.md` complete |
| **M4 — Verification & hardening** | Weeks 4–5 | AC-1..AC-9 all satisfied; full 20×114 sweep zero errors within budgets; emitted-rule audit 20/20; anti-cosmetic 20×20; optional-face/lexical/cross-ayah audits clean; offline/read-only/size/determinism checks pass; performance report recorded; unit + system suites green; legacy retirement complete; docs updated |
| **M5 — RC & release** | Weeks 5–6 | `v3.0.0-rc.N` passes full verification with no P0/P1 defects; `v2.4.0` tagged; final `v3.0.0` tag; CHANGELOG + migration notes published; archive `rules_gen` committed; `rules/rulepack.lock.json` and data hashes frozen |

### 10.4 Definition of done for v3.0.0

1. AC-1..AC-9 verified with attached command outputs (system report).
2. `v3` branch: `pip install -e .[dev]` clean; runtime install (`[test]` only) imports numpy only; `pytest` green; `build_rulepack --check` / pack/overlay builds deterministic; package-data budget met.
3. Every H-01..H-16 has a named test in v3 (`test/engine/test_hafs_profile_fixes.py`) and the backported subset has a named test on `release/v2.4`.
4. Every intentional v3-vs-v2 difference has an allowlist entry with rule id/defect id and evidence.
5. `docs/MIGRATION.md`, README (v3 layout/API/CLI/20-riwayat wording), CHANGELOG, and `docs/riwayat/known-issues.md` updates merged; HS defaults documented with review status.
6. Tags `v2.4.0` and `v3.0.0` cut; `v2.2.1-frozen` untouched.

---

## Appendix A — Quick reference

### A.1 Constants and names

| Constant | Value |
|---|---|
| `__version__` / package | `3.0.0` |
| `ENGINE_VERSION` | `3.0.0` |
| `RULE_SET_VERSION` | `3.0.0` |
| `SCHEMA_VERSION` | `tajweed-rule/1` |
| `STAGES_SCHEMA_VERSION` | `tajweed-stages/1` |
| `PROFILE_SCHEMA_VERSION` | `tajweed-profile/1` |
| `PROFILE_COMPILED_SCHEMA_VERSION` | `tajweed-profile-compiled/1` |
| `TABLE_SCHEMA_VERSION` | `tajweed-table/1` |
| `FIXTURE_SCHEMA_VERSION` | `tajweed-fixture/1` |
| `RULEPACK_SCHEMA_VERSION` | `tajweed-rulepack/1` |
| `PACK_SCHEMA_VERSION` | `tajweed-v3-pack-1` |
| `OVERLAY_SCHEMA_VERSION` | `tajweed-v3-overlay-1` |
| `HINTS_VERSION` | `v3-hints-1` |
| `NORMALIZATION_VERSION` | `v3-norm-1` |
| `TRACE_SCHEMA_VERSION` | `tajweed-trace/1` |
| `MANIFEST_SCHEMA_VERSION` | `tajweed-v3-manifest-1` |
| `LAYOUT_VERSION_V3` | `riwayat-v3-97` |
| `LAYOUT_VERSION_LEGACY` (deprecated; v2 read-only) | `hafs-legacy-1` |
| `LAYOUT_VERSION_EXTENDED` (deprecated; v2 read-only) | `riwayat-extended-20` |
| Layout dims / offsets | 97 = 41+13+3+6+34; offsets 41 / 54 / 57 / 63 |
| Hafs v3 `supported_rules` | 24 (23 legacy + `sakt`) |
| Slug rule-id conventions | `<vector_rule>.<variant>` (e.g. `madd_2.allah_lam`, `ghunnah_tafkheem.heavy_ikhfa`, `sakt.four_hafs`) |

### A.2 v3 vs v2.3.1 surface deltas (summary)

| Surface | v2.3.1 | v3.0.0 |
|---|---|---|
| `TajweedEmbedder("hafs")` layout | `hafs-legacy-1`, 86, 23 | `riwayat-v3-97`, 97, 34 |
| Rule order | legacy sorted 23 | `EXTENDED_RULE_NAMES` 34 |
| `get_text("hafs")` | raw Tanzil Hafs (markers/tatweel) | v3 canonical effective text |
| `rule_metadata`/`optional_faces` Hafs | `{}` | populated (sakt, small-seen, imala, etc.) |
| Rule scope | legacy span; extended source | source for all 20 |
| Rule source | classifier data + 1650-line engine | YAML DSL + compiled rulepack |
| Profile data | `data/riwayat/profiles.json` + packs + overlays | compiled `data/engine/{rulepack,profiles,tables,text,overlays}.json.gz` + manifest |
| Trace | none | `trace=True` / `--explain` (`tajweed-trace/1`) |
| CLI | `--riwayah`, `--arabic`, `--list-riwayat` | + `--explain`, `--trace-level`, `--trace-format`, `--list-rules`, `--engine-info`, `--version` |
| Hafs golden reference | `test/golden/hafs_golden` (v2.2.1) | `test/golden/v2_2_1/` immutable; v3 goldens in `test/golden/engine/` |
| Backport | — | v2.4.0 (`release/v2.4`, 86/23) |

### A.3 Key commands per phase

```bash
# M0
git -C /Users/tarek/repo/tajweed-embeddings switch twenty-rewaya   # commit working tree as v2.3.1
# branches: v3, release/v2.4 (from v2.3.1); tags: v2.3.1, v2.2.1-frozen (on 60e5f10)

# M1
.venv/bin/python -m pytest test/engine/test_schema_validation.py -q
python scripts/build_v3_hafs_pack.py --check
.venv/bin/python -m tajweed_embeddings.dsl.compiler --check

# M2
.venv/bin/python -m pytest test/engine -q
.venv/bin/python -m tajweed_embeddings.dsl.fixtures --check --profiles all
python scripts/build_v3_packs.py --check
python scripts/build_v3_overlays.py --check

# M3/M4
python scripts/sweep_v3.py --profiles all --surahs all --json /tmp/v3_sweep.json
python scripts/diff_v2_v3.py --profile all --out /tmp/v3_diff.json
python scripts/verify_v3.py
```

---

*End of architecture contract.*
