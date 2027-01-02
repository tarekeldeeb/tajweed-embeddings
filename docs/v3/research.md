# Tajweed Embeddings v3 — Research: Unified Formal Rule System for the 20 Riwayat

- **Repository:** `/Users/tarek/repo/tajweed-embeddings` (branch `twenty-rewaya`, base commit `f0548fc` = v2.3.0, 2026-12-31)
- **Snapshot date:** 2027-01-02
- **Working-tree state:** the working tree carries uncommitted user changes (`README.md`, `docs/riwayat/known-issues.md`, `embedder/cli.py`, `embedder/tajweed_embedder.py`, `riwayat/engine.py`, CLI/acceptance tests, and untracked `embedder/labels_ar.py`). This research was performed on that working tree without modifying, reverting, or committing anything. Semantically relevant differences from the base commit: the KI-01 patch is present (`riwayat/engine.py:1129` silent rule now includes `ٰ`) and CLI Arabic-label support exists in `embedder/labels_ar.py` (display-only). All other line numbers refer to the working tree.
- **Role:** Researcher (input for the v3 architect; no production code written).
- **Inputs read:** `README.md`, `ROADMAP.md`, `TODO.md`, `docs/riwayat/architecture.md`, `research.md`, `implementation-report.md`, `test-report.md`, `known-issues.md`, `hafs-defect-review.md`, all of `src/tajweed_embeddings/{embedder,riwayat,rules_gen,util}` and the packaged data, tests/golden fixtures, `scripts/`.

## Agreed v3 direction (context, not re-opened here)

- v2.x stays Hafs-only / 86-dim / 23 legacy rules; **v2.2.1 is the frozen reference** (current v2.3.0 added the 20-riwayah overlay on top, keeping Hafs `hafs-legacy-1` bit-identical).
- Hafs fixes made for v3 must also be **backported to v2**, keeping v2's 86-dim / 23-rule layout and refreshing the v2 golden intentionally.
- v3.x = **all 20 canonical riwayat including Hafs on the extended 97-dim / 34-rule layout, one unified engine**. v3 Hafs is clean (fixes legacy defects), not bit-identical to v2.
- Rules move from procedural code (and the legacy decision-tree classifier) to a **formal, reviewable, maintainable format** — typed predicate/effect rule DSL in versioned data + per-riwayah profile tables/overlays, with a small procedural kernel for tokenizer / harakat / sifat / layout / secondary mechanics.

---

## 0. Executive summary

1. **There are two fully disjoint rule implementations today.**
   - **Hafs legacy** (`hafs-legacy-1`, 86 dims, 23 sorted rules): precomputed 105,075-span JSON (`data/tajweed.rules.json`, produced offline by 19 start/end decision-tree pairs in `rules_gen/rule_trees/*.json`) + a 980-line classifier with hard-coded post-processing (`rules_gen/tajweed_classifier.py`) + runtime inline-marker application (`embedder/tajweed_embedder.py:101-108, 973-981, 1059-1063`) + a hard-coded `silent` fallback (`embedder/tajweed_rules_embedder.py:246-259`) + base `SecondaryPhonemeEmbedder` / `SifatEditor`.
   - **All 19 non-Hafs** (`riwayat-extended-20`, 97 dims, 34 rules): a single 1,650-line procedural engine `RiwayahRuleEngine.apply()` (`riwayat/engine.py:456-2108`) fed by build-time hints in full packs, `profiles.json` feature tables, overlay `word_ops`/`rule_ops`/`optional_faces`, plus thin wrappers `RiwayahSecondaryEmbedder` / `RiwayahSifatEditor` over the untouched legacy base classes.
   - The two paths share only the vector layout slices (letters 41 / harakat 13 / pause 3 / sifat 6), `TajweedEmbedding`, the base pause encoding, base `SifatEditor` (rāʾ/lām), base `SecondaryPhonemeEmbedder` (waqf/ibtidāʾ), and `parse_canonical` mirroring of `_embed_segment` tokenization.

2. **Drift between the paths is real and material**, not only the four frozen Hafs defects. Confirmed examples (section 1.4): rule **flag extent** (legacy flags the full assimilation span incl. seat and target; extended flags the source token only), `ghunnah_tafkheem` semantics (legacy = nūn sākinah/tanwīn before heavy ikhfāʾ letters; extended = shadda n/m before heavy), extended engine **omits the Allāh natural madd** on `لِلَّه/ٱللَّه` that legacy adds at `tajweed_classifier.py:489-535`, tatweel splitting lives in the legacy tokenizer while extended texts strip tatweel at build time, muqattaat madd conventions differ, ayah-initial `hamzat_wasl` differs, etc. Any v3 "unified engine" must pick one canonical semantics per rule and run a documented diff allowlist against both v2 Hafs and v2.3 non-Hafs.

3. **Every Hafs legacy defect/quirk is now characterized with locators** (section 3): tatweel word splitting (811 tokens / 812 chars / 741 āyāt), missing ṣila madd flags (1,840 sughra + 77 kubra), ayah-initial `hamzat_wasl` (220/13,819), start-variant rāʾ heaviness (20/21 `ٱر…` words), 2:86 silent-wāw `madd_2` (204 `أُو۟لَٰٓئِكَ` in 187 āyāt; 255 `و۟` total), 11:41 imāla/rāʾ representation, farq/silent-before-hamzat-waṣl policy, plus **newly observed** legacy defects not in the defect review: intra-word small-seen `ۜ` (`2:245`, `7:69`) is encoded as pause code 6 + `silent` on `ص` instead of the sīn reading/metadata, and sakt pause 6 at `18:1`, `36:52`, `69:28` is overwritten to code 5 by the following pause mark / āyah-end. All of these are expressible with v2's 23-rule layout except a dedicated `sakt` bit (v2 can still fix the pause-code/`silent` semantics).

4. **Format recommendation: typed predicate/effect rule DSL in versioned YAML (compiled to validated JSON) + per-riwayah profile tables/overlays + small procedural kernel** (section 4). Rejected: legacy decision trees (opaque, generated, un-reviewable), Datalog (over-constrained for ordered stages/cross-token mutation, poor provenance ergonomics), FSTs (great for surface transliteration, poor for lexical/hints/khulf/secondary), tables-only (cannot express context predicates). The DSL directly mirrors what `RiwayahRuleEngine` already does procedurally, makes each rule reviewable with citations + fixtures, and gives a natural compile/explain path and schema version.

5. **Test obligations** (section 5) include: per-rule positive/negative fixtures from the DSL, schema + trace tests, Hafs-v2 golden refresh for the backported fixes, a **v3-vs-v2 Hafs diff allowlist** (every changed vector must map to a named defect fix), corpus sweep 20×114 (124,608 āyāt / ~6.8M vectors), emitted-rule audit vs `supported_rules`, anti-cosmetic 20×20 signatures, optional-face/provenance audits, deterministic rebuilds, offline/read-only.

---

## 1. Current implementation inventory

### 1.1 Repository & data snapshot

| Artifact | Path / stats |
|---|---|
| Hafs text | `src/tajweed_embeddings/data/quran.json` 1,429,392 B; packaged gz `data/hafs/quran.json.gz` (~284 KB); 6,236 āyāt, basmala prefixes; inline markers present (`ۢ` 510, `ۭ` 99, `ۧ` 38, `ۨ` 1, `۪` 1 @11:41, `۫` 1 @12:11, `۬` 1 @41:44, `ۣ` 1 @52:37, `ۜ` 7 @2:245, 7:69, 18:1, 36:52, 69:28, 75:27, 83:14; `ـ` tatweel 812; `ٰ` 9838; `ٓ` 5376) |
| Hafs spans | `src/tajweed_embeddings/data/tajweed.rules.json` 9,363,697 B (gitignored; packaged gz `data/hafs/tajweed.rules.json.gz` ~493 KB); 105,075 annotations across 6,236 entries; version `wasl-4`; counts pinned in `test/test_quran_data_rules.py:33-66` |
| Hafs rule trees | `src/tajweed_embeddings/rules_gen/rule_trees/*.start.json` + `*.end.json` (19 rules × 2 = 38 files; rules: ghunnah, ghunnah_tafkheem, hamzat_wasl, idghaam_ghunnah, idghaam_mutajanisayn, idghaam_mutaqaribayn, idghaam_no_ghunnah, idghaam_shafawi, ikhfa, ikhfa_shafawi, iqlab, lam_shamsiyyah, madd_2, madd_246, madd_6, madd_munfasil, madd_muttasil, qalqalah, silent) |
| Ṣifāt | `src/tajweed_embeddings/data/sifat.json` 21,305 B (41-letter inventory incl. multi-codepoint `هـ` key never hit; 6 bits) |
| Profiles | `src/tajweed_embeddings/data/riwayat/profiles.json` 356 KB, schema `tajweed-riwayat-profiles-1`, 20 profiles (`features` with 20 fixed keys, `madd_policy`, `supported_rules`, `rule_confidence`, `rule_citations`, `optional_faces`, `deferred_rules`, `metadata`) |
| Full packs | `data/riwayat/packs/{warsh,qalun,bazzi,qunbul,duri_abu_amr,susi,shubah}.json.gz` (schema `tajweed-riwayat-pack-1`, norm `riwayat-norm-2`); hints found across packs: `two_hamza` 139, `hamza_ibdal` 2907, `taqlil` 3092, `imala` 827, `naql` 939, `idgham_kabeer_restore` 1193, `small_seen` 52 |
| Overlays | `data/riwayat/overlays/*.json` (12; schema `tajweed-riwayat-overlay-2`); e.g. `hisham.json`: 547 `word_ops` (525 tier_b + 22 curated), 43 `optional_faces`, 0 `rule_ops`, 4 `delete_tokens`, 26 conflicts; Abu Jaʿfar overlays: 1,136 `rule_ops`, ~1,775 `word_ops` each |
| Curated ops | `data/riwayat/curated_ops.json` (schema `tajweed-curated-ops-1`; 74 `word_ops`, 3 `rule_ops`, 2 `optional_faces`) |
| Manifest/sources | `data/riwayat/MANIFEST.json`, `sources.json`, `NOTICE.md`; total packaged data 17.71 MB (new 6.90 MB) |
| Golden | `test/golden/hafs_golden.json` + `.npz` (`npz_sha256 67f4bd…`): layout metadata, 33 fixture āyāt (`primary`, `stop_vec`, `start_vec`, `words`, `stop_indices`, `start_indices`), per-surah primary sha256 for all 114 suras |
| Tests | 27 test modules under `test/`; `known-issues.md` records **320 passed, 0 xfailed** on the base commit; independent acceptance module 46 tests |

### 1.2 Hafs legacy path (exact map)

| Role | File / symbol | Lines | Notes |
|---|---|---|---|
| Constructor dispatch | `embedder/tajweed_embedder.py:TajweedEmbedder.__init__` | 56-70 | resolves riwayah; `_is_legacy_hafs = riwayah == "hafs"` (65); Hafs → `_init_legacy_hafs` |
| Legacy init | `_init_legacy_hafs` | 75-226 | loads `quran`, `sifat`, `rules` via `riwayat.data.load_hafs_data/load_sifat`; sets pause chars (99), `marker_rule_map` (101-107), `char_aliases` (110-114), helpers, `SifatEditor` (129), `TajweedRulesEmbedder` (130-138), offsets (176-187), `SecondaryPhonemeEmbedder` (190-205), metadata (208-226) |
| Legacy rule-name/layout | `embedder/tajweed_rules_embedder.py:SPAN_RULE_NAMES` | 16-36 | 19 span names; `rule_names` built by union with annotations and marker-map values, sorted (54-66) → 23 |
| Pause model | `tajweed_rules_embedder.py:78-126` | 78-126 | 8 categories; char→category map (`ۖ`2, `ۗ`5, `ۚ`3, `ۛ`4, `ۘ`7, `ۜ`6, `ۙ`0); 3-bit LSB-first; word boundary default code 1 |
| Rule application | `tajweed_rules_embedder.py:apply_rule_spans_ex` | 134-260 | maps raw→filtered indices (incl. `آ`→`ا` two-codepoint remap 182-192); applies annotation spans (204-224); adds cross-word `cross_stop`/`cross_start` for spans crossing word or āyah boundaries using `continues`/`continued` flags (225-244); adds **runtime silent fallback** for `ا/ى` followed by `ٱ` across spaces only (246-259) |
| Legacy tokenizer/embed | `tajweed_embedder.py:_embed_segment` | 857-1153 | normalize (867-870); tokenize into words (878-903) — any char not letter/diacritic/marker/pause closes the word (`ـ` therefore splits); rule flags from `apply_rule_spans_ex` (949-952); per-char loop (967-1068) applies markers (`ۢ`→last letter iqlab; `۬`→tas_heel; `۪`→imala; `ۣ`→optional_seen; **`۫` ishmam is queued for the following letter** — 973-981, 1055-1063), diacritics, pause bits (1011-1019); haraka overrides (non-legacy only, 1070-1083); `SifatEditor.apply` (1085-1092); pause promotion to word boundary code 1 (1094-1106); āyah end overwrite to code 5 (1108-1111); secondary variants (1121-1142) |
| Marker-only rules | `tajweed_embedder.py:101-108` | 101-108 | `ۢ iqlab`, `۬ tas_heel`, `۪ imala`, `۫ ishmam`, `ۣ optional_seen`; aliases `ۨ→ن`, `ۧ→ۦ`, `ۭ→ۢ` (110-114) |
| Classifier | `rules_gen/tajweed_classifier.py` | 980 lines | offline span generator (never run at runtime; `rules_gen/README.md`) |
| Classifier predicate layer | `attributes_for` | 109-396 | per-rule attribute extractors (boolean features from a character/letter window) |
| Classifier exemplar layer | `exemplars_for` | 399-477 | per-rule (lookbehind, lookahead) windows; emits flat attribute dicts `-N_attr`/`0_attr`/`+N_attr` + `+N_exists` |
| Decision-tree runtime | `rules_gen/tree.py:run_tree/json2tree` | 1-42 | binary split `attr >= value`; leaves `label 0/1` |
| Classifier post-processing | `label_ayah` | 562-839 | waṣl continuation by appending next āyah text (574-581); muqattaat madd cleanup (623-667); munfaṣil→muttaṣil relabel (669-679); madd priority drop (681-705); fatḥatān seat: drop `madd_2`, add `silent` (707-732); trigger-letter filter (734-758); clip/carry-over to next āyah (`continues`/`continued`, 764-806); `allah_madd_annotations` (811, fn 489-535); muqattaat natural madd `حيطهر` (813-825, fn 538-559) |
| Sifat editor | `embedder/sifat_editor.py:SifatEditor.apply` | 20-150 | lām of Allāh heavy/light (83-93); rāʾ fatha/damma heavy, kasra light (98-104); sākin rāʾ: prev vowel (112-126), after `ٱ` heavy (128-131), after `ي` light (137-139), chain-vowel tie-break with `wasl_embeddings` (140-150) |
| Secondary waqf/ibtidāʾ | `embedder/secondary_embedder.py` | 518 lines | constants 58-86; `compute` 178-204; `_stop_word` 219-403 (9 numbered rules); `_reapply_sifat` 405-429; `_start_word` 434-488 (hamzat-waṣl vocalization/ibdāl, idghām shadda drop, cross-start flag clearing); `_hamzat_wasl_haraka` 490-518 (noun/damma exception prefix tables 78-83) |
| Container | `embedder/embedding.py:TajweedEmbedding` | 9-135 | list subclass; `words`, `stop_variants`, `start_variants`, additive `riwayah/layout_version/madd_policy/optional_faces/rule_metadata`; `realize`, `extend_segment`, `word_index_of` |
| Harakat/letters/sifat encoders | `harakat_embedder.py` 156 lines; `letters_embedder.py` 29; `sifat_embedder.py` 115 | — | 13 haraka states; 41-letter sorted set from `sifat.json`; 6-bit sifat |
| Golden fixtures | `test/golden/hafs_golden.{json,npz}`; `test/test_hafs_golden.py` | 27-82 | bit-exact v2.2.1 snapshot |

**Legacy data flow (per āyah):** `quran.json` text → `_normalize_text` (`normalize_superscript_alef`) + `آ`→`آ` → `_embed_segment` tokenizes/filters letters → `apply_rule_spans_ex(sura, ayah, chars)` returns `flags[filtered], cross_stop, cross_start` from precomputed annotations → per-char embedding + inline markers + haraka/pause/sifat → `SifatEditor` → pause word-boundary promotion / āyah-end 5 → `SecondaryPhonemeEmbedder.compute` → `TajweedEmbedding`. Non-Hafs branches in `text_to_embedding` compute a `RuleResult` per āyah instead (640-708).

### 1.3 Non-Hafs extended path (19 riwayat, exact map)

| Role | File / symbol | Lines | Notes |
|---|---|---|---|
| Constructor dispatch | `tajweed_embedder.py:_init_riwayah` | 231-372 | loads profile/layout, builds `RiwayahSifatEditor` (280-286), `RiwayahRuleEngine` (320-327), `RiwayahRulesProvider` (334-338, stub that raises on `apply_rule_spans_ex` 2144-2148), pack or overlay store (346-351), base `SecondaryPhonemeEmbedder` + `RiwayahSecondaryEmbedder` (353-372) |
| Layouts | `riwayat/layout.py` | 7-115 | `LEGACY_RULE_NAMES` 10-34 (23); `NEW_RULE_NAMES` 36-47 (10); `EXTENDED_RULE_NAMES` 49-51 (34 = 23 + 10 + `ha_kinaya_damma`); frozen `LayoutSpec` 54-96 (`hafs-legacy-1` 86, `riwayat-extended-20` 97; offsets 41/54/57/63); `layout_for` 113-115 |
| Engine | `riwayat/engine.py:RiwayahRuleEngine` | 344-2108 | constants 21-41; lexical keys 44-153; token model & `parse_canonical` 156-326; `RuleResult` 329-341; helpers 369-453; `apply` 456-2108 |
| Engine stages (inside `apply`) | — | — | see stage table below |
| Engine result | `RuleResult` | 329-341 | `flags` (per token), `haraka_overrides`, `cross_stop`, `cross_start`, `stop_restore_haraka`, `start_restore_haraka`, `optional_faces`, `rule_metadata`, `letter_identity`, `next_cross_start`, `next_haraka_overrides` |
| Secondary wrapper | `riwayat/secondary.py:RiwayahSecondaryEmbedder` | 22-206 | calls base `compute` (81-83); patches stop restore (87-93), start restore (96-102), silat-mīm stops (104-154), stop un-silencing of final `ا/ى/ي` at word end / before `ٱ` (156-178), re-runs sifat editor on start variants (180-204) |
| Sifat wrapper | `riwayat/sifat.py:RiwayahSifatEditor` | 31-239 | delegates base `apply` (113-122); Warsh rāʾ tarqīq (151-208), lām taghlīẓ (210-239); exceptions matching by `_stem_key` (17-28, 81-96) |
| Normalizer (build-time) | `riwayat/normalize.py` | 1356 lines | canonical alphabet 25-33; `normalize_raw_word` 159-742; `normalize_raw_ayah` 860-1140 (alignment-based hints: imala/taqlil/naql/hamza_ibdal/ishmam/two_hamza/idgham_kabeer_restore/small_seen); `normalize_raw_pack` 1142-1259; QD1 canonicalizer 1261-1356 |
| Data loaders | `riwayat/data.py` | 814 lines | offline `load_hafs_data` 112-171 (plain or sha256-verified gz); `get_riwayah_info` 234-320; `PackStore` 322-421 (`get_hints`, `hafs_ayahs`, mapping); overlay cleanup 424-534 (`strip_hafs_inline_markers` 424-451 removes `ـ` + inline markers and `ۜ`; `apply_cleanup_to_tokens` 466-534 applies `delete_tokens` + `word_ops`); `OverlayStore` 537-701 (`effective_quran`, `rule_ops`, `optional_faces`, `base_token_to_effective`); mapping helpers 704-729; `validate_manifest` 731-814 |
| Registry | `riwayat/registry.py` | 754 lines | `CANONICAL_ORDER` 17-38 (20 IDs); 10-qiraat registry; alias/Arabic resolution 57-654, `resolve_riwayah` 659-685; `_build_registry` 692-738 |
| Profiles | `data/riwayat/profiles.json` | 356 KB | schema `tajweed-riwayat-profiles-1`; 20 profiles; 20 feature keys: `two_hamza, badal, naql, ibdal, sakt, ishmam, idgham, silat_mim, ha_kinaya, imala, lam_taghliz, ra_tarqiq, small_seen, pause_map, basmala_policy, juncture_mode, secondary_features, juncture_faces, eight_to_nine_faces, basmala_juncture` (first 13 are consumed by the engine; the rest are metadata/deferred markers) |
| Full packs | `data/riwayat/packs/*.json.gz` | 7 files | effective canonical text + `hafs_ayahs` mapping + `hints` keyed by 0-based filtered-letter indices; per-pack hint keys: warsh `{two_hamza, hamza_ibdal, naql, taqlil}`, qalun `{two_hamza, hamza_ibdal, taqlil}`, bazzi `{two_hamza, hamza_ibdal}`, qunbul `{two_hamza, hamza_ibdal, small_seen}`, duri_abu_amr `{two_hamza, hamza_ibdal, imala, small_seen}`, susi `{two_hamza, hamza_ibdal, idgham_kabeer_restore, small_seen, taqlil}`, shubah `{imala}` |
| Overlays | `data/riwayat/overlays/*.json` | 12 files | `word_ops` (Hafs base materialization, `old_tokens`/`new_tokens` + provenance + `start_token`), `delete_tokens`, `rule_ops` (`{sura,ayah,word,word_index,letter,rule,mode,haraka,metadata}`; modes `set`/`clear`/`override_haraka`), `optional_faces` (khulf/farsh/ha_kinaya/two_hamza/imala), `conflicts`, `deferred_rules`, `limitations`, `supported_rules` |
| Curated ops | `data/riwayat/curated_ops.json` | 36 KB | hand-curated word/rule/face ops feeding the overlay builder |

**Engine stages inside `RiwayahRuleEngine.apply` (order as executed):**

| # | Stage | Lines | What it does |
|---:|---|---|---|
| 0 | parse + context | 471-527 | `parse_canonical(text)`; parse prev/next āyah text; remap fatḥatān from a silent seat `ا/ى` to preceding consonant (509-527) |
| 1-2 | build-time hints | 555-674 | `two_hamza` (ibdāl single / tashīl / idkhāl / taḥqīq metadata + optional tashīl face), `hamza_ibdal` (sākin → haraka `madd` + `madd_2`, except madd_6 carrier; moving keeps vowel), `taqlil`/`imala` hints (with `taqlil_as_imala_words`), `naql` (acceptor haraka + hamza silent, cross maps, restore maps), `ishmam`, `small_seen` (metadata), `idgham_kabeer_restore` map |
| 3 | two-hamza policy | 676-750 | canonical `ءَأ` pattern + profile `policy` (`tashil_idkhal`, `tashil_no_idkhal`, `hisham_two_faces`, `warsh_ibdal_base`, `tahqiq`), `exceptions`, `ayah_overrides`, 2:13 two-word ibdāl |
| 4a | muqattaat detection | 752-790 | sura/ayah guard `MUQATTAAT_SURAHS`, leading basmala skip, word-shape inventory (`MUQATTAAT_WORD_KEYS`), 42:1/2 special |
| 4b | madd classification | 792-937 | muqattaat `madd_6`; lam/sukūn lāzim; `_is_carrier_token` (825-876; excludes ى sukun, tanwin seat, yāʾ final long-ā, ۥ/ۦ); muttasil (next same-word hamza), munfasil (next word/ayah hamza + cross_stop), badal (Warsh feature, exceptions), natural `madd_2`; priority `madd_6 > muttasil > munfasil > badal(+madd_2) > madd_2` (923-937) |
| 4c | imala/taqlil | 939-1015 | profile `imala.muqattaat` table; profile `word_rules`/`taqlil_word_rules` via strict `_key_matches` + `_find_carrier`; Duri-Kisāʾī `final_kasra_ra` |
| 4d | dynamic optional faces | 1016-1071 | Warsh 17:72 taqlil/fatḥ face; Susi 11:41 taqlil/imala conflict face; Qunbul `small_seen` sin/sad face |
| 5 | core consonants | 1075-1234 | shadda `ن/م` → `ghunnah` / `ghunnah_tafkheem` (if next same-word heavy); `qalqalah` on explicit sukun; `hamzat_wasl` on every `ٱ`; `lam_shamsiyyah`; `silent` (`ا/ى/ي/ٰ` bare before `ٱ`, incl. next-āyah; tanwin seat); mīm sākinah (`ikhfa_shafawi` before ب, `idghaam_shafawi` before م); nūn sākinah/tanwīn core (`iqlab` before ب, `idghaam_ghunnah` before ينمو or `idghaam_no_ghunnah` for Khalaf, `idghaam_no_ghunnah` before لر, `ikhfa` before 15 letters, izhār otherwise; Abu Jaʿfar `ikhfa` at غ/خ with exceptions); cross maps + `stop_restore_haraka`; target shadda via `_add_shadda` (1138-1157) |
| 6 | extended idghām | 1236-1488 | `lam_ra` → `idghaam_no_ghunnah`; `lam_ta` → `idghaam_mutaqaribayn`; `dhal_ta` → `idghaam_mutajanisayn`; `dhal_jim` → `idghaam_mutaqaribayn`; `lam_dhal_phrase`; fixed positions 68:1 (`68_nun_waw`), 36:1 (`36_sin_waw`); Susi general `idghaam_kabeer` (with core-flag clearing 1421-1428); Yaʿqub whitelist (`ba_ba`, `nun_nun`, `ta_ta`, `kaf_kaf`, 1449-1488) |
| 7 | profile-gated usul | 1490-1781 | `silat_mim_jam` modes `always_2` / `before_hamza` / `optional` + optional faces (1493-1555); `ha_kinaya` (silah glyph metadata, `sukun_words` → `ha_kinaya_sukun`, `damma_policy` `three_words`/`after_sakin_ya` → `ha_kinaya_damma` + haraka override) (1557-1628); `ishmam` (12:11 word, qāf words, ṣād/zāy words, ṣād before dāl) (1630-1671); `sakt` (`sakin_before_hamza`, `al`, `shay`, `muqattaat`, Khallad optional faces) (1673-1749); Warsh `lam_taghliz` (1751-1781) |
| 8 | overlay rule ops | 1783-1831 | locate word by effective index/lexical match; `set`/`clear`/`override_haraka`; metadata; `hamza_ibdal` special-casing |
| 9 | optional-face catalog | 1833-2091 | merge profile + overlay `optional_faces` catalog; fuzzy-ish `_catalog_match_quality` (1849-1883); target selection by rule type (1859-2064); dedupe by `(idx, rule)` (2075-2091) |
| 10 | return | 2093-2108 | clean empty metadata; `RuleResult` |

### 1.4 Shared concepts and where the two paths diverge/drift

**Shared:** 41-letter alphabet from `sifat.json`; 13 haraka states; 3-bit pause codes (same 8-category map; `RiwayahRulesProvider` duplicates it at `engine.py:2121-2132`); 6-bit ṣifāt; vector slice offsets 41/54/57/63; `TajweedEmbedding` container (`embedding.py`); `SifatEditor` rāʾ/lām rules (used directly by Hafs, wrapped by `RiwayahSifatEditor`); `SecondaryPhonemeEmbedder` stop/start mechanics (used directly by Hafs, wrapped by `RiwayahSecondaryEmbedder`); character alias table; `parse_canonical` mirrors `_embed_segment` tokenization; `normalize_superscript_alef`; cross-word `cross_stop`/`cross_start` concept; `madd_246` only in stop variants in both.

| ID | Area | Hafs legacy | 19 non-Hafs extended | Evidence |
|---|---|---|---|---|
| D1 | **Rule-flag extent** | span flags cover the whole annotation range: source, tanwīn seat and target (e.g. 2:2 `هُدًى لِّلْمُتَّقِينَ`: `د`, `ى`, `ل` all `idghaam_no_ghunnah`) | flags on the **source token only**; target gets a shadda haraka override instead (`_add_shadda`); 2:2 Warsh: only `د` flagged | probe 2:2; `tajweed_rules_embedder.py:204-224`; `engine.py:1201-1220, 1138-1157` |
| D2 | **`ghunnah_tafkheem` semantics** | nūn sākinah/tanwīn before heavy ikhfāʾ letters `{ص ض ط ق ظ}`; co-occurs with `ikhfa` (e.g. 2:4 index 31 `ن` = `ikhfa, ghunnah_tafkheem`; 612 spans) | shadda `ن/م` followed in the same word by `{ص ض ط ق ظ}`; does **not** co-set `ikhfa` and does **not** fire for nūn sākinah before heavy (e.g. 2:4 Warsh `ن` = `ikhfa` only; 2:25 Hisham `مُّطَهَّرَةٌ` `م` = `ghunnah_tafkheem`) | probe 2:4/2:25; `tajweed_classifier.py:208-245`; `engine.py:1105-1111, 1221-1226`; `rule_trees/ghunnah_tafkheem.*.json` |
| D3 | **Allāh natural madd** | post-processing adds `madd_2` on the second lām of `لِلَّه/ٱللَّه/ٱللَّهُمَّ` (`allah_madd_annotations`) — e.g. 1:1 index 5 `ل` | **not implemented**: 1:1 Warsh `لِلَّهِ` letters 5-7 carry no `madd_2` | probe 1:1; `tajweed_classifier.py:489-535, 811`; extended engine has no analogue |
| D4 | **Tatweel tokenization** | `ـ` is not in letters/diacritics/markers/pause → closes the word (`_embed_segment:871-900`); 811 tokens split, pause code 1 inserted at the split point | effective pack/overlay text strips `ـ` at build time (`normalize.py:30-31`; `data.py:437-438`), so words stay whole; `parse_canonical` would split if a tatweel reached it | probe 2:62/2:86/10:51; `hafs-defect-review.md` item 9 |
| D5 | **Muqattaat madd** | natural `madd_2` for `حيطهر`, `madd_6` for the rest; alif gets none (2:1 `الم`: ل/م `madd_6`; 19:1 `كهيعص`: ك/ع/ص `madd_6`, ه/ي `madd_2`) | **all** muqattaat letters `madd_6` (incl. alif and `حيطهر`), plus Abu Jaʿfar `sakt`; no `sakt` bit in Hafs | probes; `tajweed_classifier.py:73, 538-559, 813-825`; `engine.py:802-804, 1746-1749` |
| D6 | **Madd farq 10:51** | `ءال` first alif `madd_6` (data-backed legacy; word split by tatweel) | single word; first alif `madd_2` (Warsh `madd_badal`), not `madd_6` | probe 10:51; `known-issues.md` KI-08 |
| D7 | **`silent` scope** | classifier tree (`ا/ى` before `ٱ`) + runtime fallback only `ا/ى` followed by spaces then `ٱ`; no `ي`/`ٰ`, no cross-āyah fallback beyond classifier `continues` | `ا/ى/ي/ٰ` bare before `ٱ` in-āyah **or** next āyah (`next_ctx`), plus tanwīn seat `ا/ى` after fatḥatān | `tajweed_rules_embedder.py:246-259`; `engine.py:1128-1137` (incl. KI-01 `ٰ` patch at 1129); `hafs-defect-review.md` items 8/12/13/KI-01 |
| D8 | **Ayah-initial `hamzat_wasl`** | 13,599 flagged out of 13,819 total `ٱ`; exactly 220/220 āyah-initial `ٱ` missing (e.g. 1:2, 1:6) | flags every `ٱ` (`engine.py:1116-1117`) | count probe; `known-issues.md` KI-04 |
| D9 | **Ṣila madd flags** | primary lacks `madd_2` on 1,840 sughra `ۥ/ۦ` glyphs and `madd_munfasil` on 77 kubra glyphs (244 have it); stop variant silences glyph + hāʾ sukūn | primary sets `madd_2`/`madd_munfasil` on the glyph carrier (glyph or hāʾ) and stop silences it | probe 2:37/11:42/25:69/10:51; `known-issues.md` KI-03 |
| D10 | **Start-variant rāʾ heaviness** | `_start_word` vocalizes `ٱ`→`أ` but does not re-run sifat; 20/21 `ٱر…` kasra starts keep `istiʿlāʾ=1` (11:42, 24:28, 12:81, 77:48, 89:28); 38:42 damma is correctly heavy | wrapper re-runs profile-aware sifat editor on start variants (`secondary.py:180-204`): light rāʾ for all 19 | probe; `secondary_embedder.py:469-488`; `riwayat/secondary.py:180-204`; KI-05 |
| D11 | **2:86 silent wāw `madd_2`** | `أُو۟لَٰٓئِكَ` wāw `sukun` carries `silent` **and** `madd_2` | extended Warsh/Qalun `أولٰئك` wāw has neither | probe 2:86; KI-06 |
| D12 | **Inline markers** | applied at runtime from `marker_rule_map` (101-108, 973-981, 1059-1063); `ۜ` is a pause char (category 6) | effective text strips all markers incl. `ۜ` (`data.py:424-451`); `parse_canonical` skips marker chars (`engine.py:274-275`); equivalent information arrives via hints/profile features/optional faces | D4/D12 probe |
| D13 | **Imāla/taqlīl carrier** | marker `۪` attaches flag to the preceding letter: 11:41 flag is on **ر** (`('ر', None, 0, ['imala'])`), r haraka is `None`, `ى` and `ٰ` both `madd_2` | flag on a long-ā carrier token chosen by `_find_carrier` (first `ا/ى/ٰ`; Warsh 11:41 flags dagger `ٰ`, Susi flags `ى`), + metadata `imala_kind`, `carrier`, `r_imala` | probe 11:41; `engine.py:421-439, 617-638` |
| D14 | **`optional_seen` / small-seen** | `ۣ` marker at 52:37 → `optional_seen` flag on `ص`; intra-word `ۜ` at 2:245/7:69 → pause code 6 + `silent` on `ص` (no letter change) | `optional_seen` never emitted; Qunbul `small_seen` is metadata + dynamic sin/sad optional face | probe 2:245/7:69/52:37; `engine.py:1044-1071, 664-670` |
| D15 | **Cross-āyah context** | precomputed `continues` (1112 spans) / `continued` (1100) annotations + carry-over in classifier; runtime reads them from JSON | runtime `context={prev_text,next_text,has_prev,has_next}` parsed on demand; `next_cross_start`/`next_haraka_overrides` propagated across āyāt in `text_to_embedding` (1166-1186, 1302-1319); `_next_token_after_word`/`_prev_token_before_word` (441-453) | `tajweed_rules_embedder.py:225-244`; `engine.py:486-493, 1100-1101`; probes 20:4 / 79:16 |
| D16 | **Rule representation** | 105k precomputed spans + 38 decision-tree JSONs + 980-line classifier post-processing + runtime marker/fallback logic | one procedural 1,650-line `apply()` + profile feature tables + build-time hints + overlay ops + optional-face catalog matcher | whole files |
| D17 | **Farsh** | none (Hafs base only) | 12 overlay `word_ops`/`delete_tokens` materialized into effective text at build time; Abu Jaʿfar `rule_ops` (1,136 each) applied at runtime | `data.py:466-534, 537-701`; `engine.py:1783-1831` |
| D18 | **Lexical matching** | none (spans) | `_key` (loose, muqattaat/basmala/catalog) vs `_lex_key` (strict, profile word rules) + `_key_matches` with prefix `وفبل` + closed suffix set; catalog uses `_catalog_match_quality` (edit distance/prefix/suffix, 1849-1883) | `engine.py:44-153, 1849-1883`; `test_report.md` §10-11 (overmatch history) |
| D19 | **`ishmam`** | inline `۫` at 12:11 applies to the **following** letter (`pending_rule_indices`) | profile features: `word_12_11`, `qaf_words`, `sad_zay_words`, `sad_before_dal`, hints `ishmam`; metadata `ishmam_kind` | `tajweed_embedder.py:973-981, 1055-1063`; `engine.py:1630-1671` |
| D20 | **`qalqalah` sukun predicate** | decision tree (`0_has_explicit_sukoon` + implicit-sukūn branch + maddah exclusion) | explicit `base in ("sukun","sukun_zero")` only | `rule_trees/qalqalah.*.json`; `engine.py:1113-1114` |
| D21 | **Hafs profile unused** | `_init_legacy_hafs` never consults `profiles.json` features; only `riwayah_info`/`madd_policy` metadata (212-225) | every non-Hafs path is profile-driven | `tajweed_embedder.py:75-226` |
| D22 | **Marker-vs-overlay precedence** | markers always applied (single-char rules) | overlay ops run after engine stages, can `set`/`clear`/`override_haraka` any token; optional faces deduped engine-first | `engine.py:1783-1831, 2075-2091` |

Additional observations from this research (not previously recorded in the docs):

- **Extended Allāh madd gap (D3)** affects every `لِلَّه / ٱللَّه / ٱللَّهُمَّ` token in all 19 non-Hafs; it is a defect of the extended engine relative to the legacy classifier and must be fixed in v3 (and arguably in v2.3.x for non-Hafs).
- **Extended flag extent (D1)** makes `idghaam_*`/`ikhfa`/`iqlab` vectors incomparable between Hafs legacy and the 19 extended riwayat; v3 must define per-rule `flag_scope` (`source` | `span`) explicitly and migrate either way deliberately.
- **Extended `ghunnah_tafkheem` (D2)** both loses the classical heavy-ikhfāʾ case and adds a shadda-before-heavy case; Hafs legacy only has the former.
- **Legacy small-seen/sakt representation** is broken in two separate ways (section 3, H-09/H-10).

---

## 2. Complete rule catalogue

### 2.1 Rule layouts

| Layout | Dims | Slice offsets | Rule names (index order) | Rule count |
|---|---:|---|---|---:|
| `hafs-legacy-1` | 86 | 41 / 54 / 57 / 63 | alphabetical legacy 23: `ghunnah(0), ghunnah_tafkheem(1), hamzat_wasl(2), idghaam_ghunnah(3), idghaam_mutajanisayn(4), idghaam_mutaqaribayn(5), idghaam_no_ghunnah(6), idghaam_shafawi(7), ikhfa(8), ikhfa_shafawi(9), imala(10), iqlab(11), ishmam(12), lam_shamsiyyah(13), madd_2(14), madd_246(15), madd_6(16), madd_munfasil(17), madd_muttasil(18), optional_seen(19), qalqalah(20), silent(21), tas_heel(22)` | 23 |
| `riwayat-extended-20` | 97 | 41 / 54 / 57 / 63 | legacy 23 in the same order (0-22) + `madd_badal(23), silat_mim_jam(24), naql(25), hamza_ibdal(26), idghaam_kabeer(27), taqlil(28), lam_taghliz(29), sakt(30), ha_kinaya_sukun(31), idkhal(32), ha_kinaya_damma(33)` | 34 |

Locations: `riwayat/layout.py:10-51, 84-96`; legacy runtime names sorted from `TajweedRulesEmbedder` (`embedder/tajweed_rules_embedder.py:16-66`).

**Legacy emission channels:** 18 rules appear in `tajweed.rules.json` (105,075 annotations): `ghunnah, ghunnah_tafkheem, hamzat_wasl, idghaam_ghunnah, idghaam_mutajanisayn, idghaam_mutaqaribayn, idghaam_no_ghunnah, idghaam_shafawi, ikhfa, ikhfa_shafawi, iqlab, lam_shamsiyyah, madd_2, madd_6, madd_munfasil, madd_muttasil, qalqalah, silent`; `madd_246` is emitted only by the shared stop-variant code (`secondary_embedder.py:389-395`); four rules come only from inline markers: `tas_heel` (`۬` 41:44), `imala` (`۪` 11:41), `ishmam` (`۫` 12:11, attached to the following letter), `optional_seen` (`ۣ` 52:37, attached to the preceding letter); `iqlab` is additionally set by `ۢ`/`ۭ` markers.

**Extended emission:** all non-Hafs rule flags come from `RiwayahRuleEngine.apply` (lines above) except `madd_246` (shared stop-variant code). `optional_seen` is in the extended layout for index compatibility and is always 0.

### 2.2 All 34 rules — conditions, effects, emitters, Hafs-v3 applicability

Rows 0-22 are the legacy 23 (alphabetical `hafs-legacy-1` order; indices 0-22 in both layouts). Rows 23-33 are the 11 new `riwayat-extended-20` rules (indices 23-33).

Effect legend: **F** = set flag (`flags[idx][rule]=1`); **H** = haraka override; **CS/CE** = `cross_stop`/`cross_start` entry; **RS/RR** = stop/start restore haraka; **OF** = optional face; **M** = `rule_metadata`. Default is a single F on the letter(s) covered by the annotation.

| Idx | Rule | Cat. | Legacy emission (condition → effect) | Extended emission (`engine.py`) | Riwayat emitting in extended (`profiles.json supported_rules`) | Hafs-v3 applicability |
|---:|---|---|---|---|---|---|
| 0 | `ghunnah` | ghunnah | tree: shadda ن/م (with lookbehind/tanween context) → F over span | shadda `ن/م` not followed by heavy same-word letter → F | all 20 (`engine.py:1105-1111`) | Keep; adopt unified predicate; decide span vs source scope (D1) |
| 1 | `ghunnah_tafkheem` | ghunnah | tree: nūn sākinah/tanwīn before `{ص ض ط ق ظ}` → F, co-set with `ikhfa` | shadda `ن/م` before same-word `{ص ض ط ق ظ}` → F (no `ikhfa`) | all 20 (`1105-1111`) | Keep; unify semantics (D2); Hafs v3 should retain heavy-ikhfāʾ case and decide shadda case |
| 2 | `hamzat_wasl` | other | tree: `ٱ` with a previous char → F (13,599; ayah-initial 220 missed) | every `ٱ` → F (13,819) | all 20 (`1116-1117`) | Keep; **fix ayah-initial** (H-03) |
| 3 | `idghaam_ghunnah` | idghām | tree: nūn sākinah/tanwīn before `{ي ن م و}` → F over span | source before `{ي ن م و}` (Khalaf: `idghaam_no_ghunnah` for و/ي) → F + target shadda H + CS/CE + RS | all 20 (`1201-1213`) | Keep; unify flag scope (D1) |
| 4 | `idghaam_mutajanisayn` | idghām | tree over attributes `base_is_nateeyah_a/b` (`تط`/`تد`), `base_is_lathaweeyah_a/b` (`ثذ`/`ظذ`), `base_is_meem` (`م`), `base_is_noon` (`ب`); see `tajweed_classifier.py:157-167` + tree JSON → F over span | `dhal_ta` (ذْ→ت) → F + shadda H + CS/CE + RS; `whitelist` events; not all legacy pairs implemented as detectors (`engine.py:1289-1312`) | 17 (not bazzi/qunbul/ibn_wardan/ibn_jammaz) | Keep; enumerate pairs explicitly in DSL; align pair coverage between engines |
| 5 | `idghaam_mutaqaribayn` | idghām | tree: qāf/kāf, lām/rā (with qāf/kāf context) → F over span | `lam_ta`; `dhal_jim`; `lam_dhal_phrase`; 36:1 `sin_waw`; Yaʿqub whitelist (`1289-1374, 1455-1488`) | 15 (all except qalun/bazzi/qunbul/ibn_wardan/ibn_jammaz) | Keep; enumerate pairs; legacy `lam_ra` currently emitted as `idghaam_no_ghunnah` in extended (D1/pair mapping) |
| 6 | `idghaam_no_ghunnah` | idghām | tree: nūn sākinah/tanwīn before `{ل ر}` → F over span; also lām→rā handled by mutaqaribayn tree (75:27 etc.) | nūn/tanwīn before `{ل ر}` → F; Khalaf nūn before و/ي → F; `lam_ra` → F (`1214-1220, 1262-1271`) | all 20 | Keep; unify pair assignment |
| 7 | `idghaam_shafawi` | idghām | tree: mīm sākinah before م → F over span | mīm sākinah before م → F (+ shadda H, CS/CE, RS) (`1186-1192`) | all 20 | Keep |
| 8 | `ikhfa` | ikhfa | tree: nūn sākinah/tanwīn before 15 letters → F over span | nūn sākinah/tanwīn before 15 letters → F; Abu Jaʿfar adds غ/خ with exceptions; M `ikhfa_target` (`1221-1233`) | all 20 | Keep; metadata target |
| 9 | `ikhfa_shafawi` | ikhfa | tree: mīm sākinah before ب → F over span | mīm sākinah before ب → F; M `ikhfa_target` (`1179-1185`) | all 20 | Keep |
| 10 | `imala` | imala | marker `۪` (11:41) → F on preceding ر, no carrier rule | hints (`imala`) + profile lexical/muqattaat tables + Duri final-kasra-rāʾ; F on carrier; M `imala_kind=kubra`, `carrier`, optional `r_imala`; OF | 14 (duri_abu_amr, susi, hisham, ibn_dhakwan, shubah, hafs, khalaf_an_hamza, khallad, abu_al_harith, duri_kisai, ruways, rawh, ishaq, idris) | Keep; **v3 fix representation** (carrier + metadata; H-06) |
| 11 | `iqlab` | iqlab | tree: tanwīn/small high noon before small meem `ۢ/ۭ` (has_small_meem) → F over span; marker `ۢ`/`ۭ`→`ۢ` also sets iqlab on previous letter | nūn sākinah/tanwīn before ب → F; M `ikhfa_target` (`1195-1200`) | all 20 | Keep; note legacy condition relies on small-meem glyph/Hafs-specific tree; v3 predicate: nūn sākinah/tanwīn before ب |
| 12 | `ishmam` | ishmam | marker `۫` (12:11) queued to following letter → F | hints + profile: 12:11, qāf words, ṣād/zāy words, ṣād before dāl; M `ishmam_kind`, `rawm_ishmam` (`1630-1671`) | 16 (not warsh, susi, ibn_wardan, ibn_jammaz) | Keep; `ishmam_kind=word_12_11`; stop-style ishmām deferred |
| 13 | `lam_shamsiyyah` | lam | tree: lām after `ٱ` with next shadda & sun letter / Allāh word start → F | `ل` preceded by ٱ same word with next same-word shadda sun letter → F (`1119-1127`) | all 20 | Keep |
| 14 | `madd_2` | madd | tree natural madd + post-processing (Allāh lām, muqattaat `حيطهر`, tanwīn seat removal) → F | natural carrier fallback; co-set with `madd_badal`; two-hamza ibdal; muqattaat excluded (all madd_6); **Allāh missing (D3)** (`878-937`) | all 20 | Keep; add Allāh rule; unify muqattaat convention; fix ṣila flags (H-02) |
| 15 | `madd_246` | madd | never in primary; stop variants: madd/leen before stopped final → F | identical (shared `secondary_embedder.py:376-395`) | all 20 | Keep (waqf-only) |
| 16 | `madd_6` | madd | tree: maddah + shadda/sukūn lāzim contexts (149 spans); muqattaat non-`حيطهر` letters via tree/maddah | muqattaat all letters; carrier before same-word shadda; two-hamza ibdal carrier (`802-823`) | all 20 | Keep; reconcile muqattaat convention (D5) |
| 17 | `madd_munfasil` | madd | tree: carrier at word end before hamza qatʿ (3054 spans) → F + CS/CE | word-final carrier before next-word/āyah hamza qatʿ → F + CS (`890-897, 928-930`) | all 20 | Keep; policy counts in `madd_policy` |
| 18 | `madd_muttasil` | madd | tree + post-processing munfaṣil→muttaṣil same-word relabel (2000 spans) | carrier before same-word hamza qatʿ → F (`885-889`) | all 20 | Keep |
| 19 | `optional_seen` | lexical | marker `ۣ` 52:37 → F on ص | never emitted in extended (layout placeholder); Qunbul uses `small_seen` metadata + OF | only hafs (profile) | Hafs v3: use for all three small-seen words (2:245, 7:69, 52:37) + metadata/OF (H-09) |
| 20 | `qalqalah` | qalqalah | tree: ق ط ب ج د with explicit/implicit sukūn → F | ق ط ب ج د with `base in {sukun,sukun_zero}` → F; stop adds kubra (base secondary 370-375) | all 20 | Keep; unify sukun predicate (D20) |
| 21 | `silent` | silent | tree + fallback: `ا/ى` before `ٱ`, tanwīn seat, `۟` circle, wāw/ي etc.; see tree attrs | `ا/ى/ي/ٰ` bare before `ٱ` (incl. next āyah); tanwīn seat; stop un-silences `ا/ى/ي` (KI-01 patch covers `ٰ`) (`1128-1137`; `secondary.py:156-178`) | all 20 | Keep; fix `ي`/`ٰ`/cross-ayah coverage and small-seen false silent (H-09, H-13) |
| 22 | `tas_heel` | hamza | marker `۬` 41:44 → F on preceding letter (ء) | two-hamza hints/policies (`tashil`, `idkhal`) → F on second hamza; OF; M `two_hamza_face` | 11 (qalun, warsh, bazzi, qunbul, duri_abu_amr, susi, ibn_dhakwan, hafs, ibn_wardan, ibn_jammaz, ruways) | Keep (Hafs 41:44 only; profile `two_hamza.policy = tahqiq`) |
| 23 | `madd_badal` | madd | — | Warsh only: carrier immediately after same-word hamza, not after ṣaḥīḥ sākin, profile exceptions; co-sets `madd_2` (`899-918`) | warsh | **Not in Hafs v3** (no badal); keep rule in layout for parity |
| 24 | `silat_mim_jam` | silah | — | profile `silat_mim.mode`: `always_2` (Bazzi/Qunbul/Abu Jaʿfar), `before_hamza` (Warsh), `optional` (Qalun faces); co-sets `madd_2`/`madd_munfasil`; CS; OF (`1493-1555`) | 6 (qalun, warsh, bazzi, qunbul, ibn_wardan, ibn_jammaz) | **Not in Hafs v3** (`silat_mim.mode = none`, policy `[0]`); keep rule index |
| 25 | `naql` | hamza | — | Warsh hints: acceptor F + haraka H + CS(stop) + RS `sukun`; hamza F + `silent` + CE(start) + RR vowel; haraka override None (`639-656`) | warsh | **Not in Hafs v3**; keep rule index |
| 26 | `hamza_ibdal` | hamza | — | hints (sākin: F + haraka `madd` + `madd_2`, moving: F only), two-hamza `ibdal_single` carrier (F + `madd_6`), overlay rule_ops, 2:13 two-word (`599-615, 566-587, 1822-1831`) | 9 (qalun, warsh, bazzi, qunbul, duri_abu_amr, susi, ibn_wardan, ibn_jammaz, ruways) | **Not in Hafs v3**; keep rule index |
| 27 | `idghaam_kabeer` | idghām | — | Susi general (same-letter, nūn→ل/ر, mīm→mīm, hinted pairs) with core-flag clearing, CS/CE, stop restore; Yaʿqub/Hamza whitelist events (`1376-1488`) | 5 (susi, khalaf_an_hamza, khallad, ruways, rawh) | **Not in Hafs v3**; keep rule index |
| 28 | `taqlil` | imala | — | hints (`taqlil`), profile taqlil word rules & muqattaat table; M `imala_kind=sughra`, `carrier`; optional faces Warsh 17:72/Susi 11:41 (`616-638, 954-1015`) | 3 (qalun, warsh, susi) | **Not in Hafs v3** (Hafs has imāla, not taqlīl); keep rule index |
| 29 | `lam_taghliz` | sifat/lexical | — | Warsh profile: ل with fatḥa/fatḥatān after ص/ط/ظ in same word, exceptions; M `carrier` (`1751-1781`); also `RiwayahSifatEditor` sets istiʿlāʾ bit (`sifat.py:210-239`) | warsh | **Not in Hafs v3**; keep rule index |
| 30 | `sakt` | sakt | — | profile `sakt` features: `sakin_before_hamza` (word-final sākin before hamza qatʿ, CS), `al`, `shay`, `muqattaat` (Abu Jaʿfar); Khallad OF; M `sakt_kind` (`1673-1749`) | 4 (khalaf_an_hamza, khallad, ibn_wardan, ibn_jammaz) | **YES for Hafs v3**: four Hafs places 18:1, 36:52, 75:27, 83:14 with `sakt_kind="four_hafs"` plus hāʾ-sakt/69:28 resolution (H-10); not emitted in v2 legacy (pause code 6 only) |
| 31 | `ha_kinaya_sukun` | ha kinaya | — | profile `ha_kinaya.sukun_words` (exact strict match) with no silah glyph and hāʾ sukun/bare → F + M `ha_kinaya_kind=sukun` (`1575-1588`) | 8 (duri_abu_amr, susi, hisham, shubah, khalaf_an_hamza, khallad, ibn_wardan, ibn_jammaz) | **Not in Hafs v3**; Hafs ṣila glyphs handled via `silent`/madd fixes (H-02) |
| 32 | `idkhal` | hamza | — | two-hamza policy (`tashil_idkhal`, `hisham_two_faces`, `tashil_idkhal_except`) + hints; co-set with `tas_heel`; M `idkhal_count=2`; OF (`588-598, 709-736`) | 6 (qalun, duri_abu_amr, susi, hisham, ibn_wardan, ibn_jammaz) | **Not in Hafs v3** (Hafs 41:44 has tashīl without idkhāl); keep index |
| 33 | `ha_kinaya_damma` | ha kinaya | — | profile `ha_kinaya.damma_policy`: `three_words` (Hamza), `after_sakin_ya` (Yaʿqub); F + haraka H `damma` + M `ha_kinaya_kind` (`1589-1628`) | 4 (khalaf_an_hamza, khallad, ruways, rawh) | **Not in Hafs v3**; keep index |

**Rule-use notes (effects shared across many rules):**
- `cross_stop`/`cross_start` are per-letter sets of rule names (legacy: rule **indices**); Extended `RuleResult` carries rule **names** and the embedder converts to indices when building the embedding (`tajweed_embedder.py:917-948`).
- Haraka overrides in extended: `haraka_overrides[idx] = state | None` (used for `hamza_ibdal` `madd`, `naql` acceptor vowel, `idghaam_*` source `None` + target shadda, `ha_kinaya_damma` `damma`); applied at `tajweed_embedder.py:1070-1083` before sifat.
- Restore maps: `stop_restore_haraka` (naql acceptor → `sukun`, idghām source → original vowel, Susi hāʾ → `sukun`), `start_restore_haraka` (naql hamza → vowel) consumed by `RiwayahSecondaryEmbedder.compute` (87-102).
- Optional faces schema: `{rule, faces:[{name, madd?, flags?, text?, haraka?, metadata?}], default_face, confidence, source}` keyed by filtered letter index; deduped per `(idx, rule)` (`engine.py:2075-2091`; `embedding.py:61-63`).
- `rule_metadata` keys in use: `sakt_kind`, `ishmam_kind`, `rawm_ishmam`, `ikhfa_target`, `idgham_target`, `imala_kind`, `carrier`, `r_imala`, `ha_kinaya_kind`, `idkhal_count`, `two_hamza_face`, `two_word_hamza`, `ibdal_kind`, `silat_kind`, `small_seen` (documented contract in `docs/riwayat/architecture.md:228`).

### 2.3 Secondary waqf / ibtidāʾ handling

**Shared base (`embedder/secondary_embedder.py`, used by all 20):**

Stop (`_stop_word`, 219-403), ordered as implemented:
1. **Cross-word undo (8):** clear flags in `cross_stop` (238-257); `madd_munfasil` cleared → set `madd_2`; assimilated nasal with no vowel reverts to `sukun`. Then clear word-final `ikhfa/ikhfa_shafawi/ghunnah_tafkheem/iqlab` on the final letter (and the letter before a tanwīn seat `ا/ى`) (259-269); strip trailing `madd_munfasil` on final madd run → `madd_2` (270-278).
2. **Hāʾ ṣila (6):** trailing `ۥ/ۦ` after `ه` → haraka None, clear all madd rules (`madd_2, madd_6, madd_246, madd_muttasil, madd_munfasil`), set `silent`; preceding `ه` → `sukun` (286-300).
3. **Tāʾ marbūṭa (3):** `ة` → letter `ه`, haraka `sukun` (301-307).
4. **Madd al-ʿiwaḍ (2):** final seat `ا/ى` after fatḥatān → preceding consonant `fatha`, seat `silent` cleared, `madd_2` set (308-318); seatless fatḥatān → letter haraka `madd` + `madd_2` (319-324).
5. **Un-silence (7):** final `ا/ى` haraka None + `silent` + next word starts `ٱ` → clear `silent`, set `madd_2` (325-335).
6. **Sukūn ʿāriḍ (1):** final fatḥa/kasra/ḍamma/kasratān/ḍammatān → `sukun`; except final `ي/ى/ۦ` after kasra or `و/ۥ` after ḍamma → haraka `madd` + `madd_2` (336-362); shadda+vowel → `sukun_shadda` (363-365); already-sākin tracked (366-368).
7. **Qalqalah kubrā (4):** ended sākin on `ق ط ب ج د` and no existing `qalqalah` → set (370-375).
8. **Madd ʿāriḍ (5):** madd/leen carrier immediately before the stopped final (and not `silent`) → clear `madd_2`, set `madd_246` (376-395).
9. **Sifat (9):** re-run `SifatEditor` on the word window with `wasl_embeddings` (397-403, `_reapply_sifat` 405-429); special `WAQF_TARQEEQ_RAA_WORDS={"يسر"}` sets istiʿlāʾ=0 (86, 400-402).

Start (`_start_word`, 434-488):
1. Clear rules in `cross_start` (454-461) and drop written idghām shadda on the first letter when it is in `cross_start` (462-467).
2. **Hamzat waṣl vocalization (1):** first letter `ٱ` → letter `أ`, haraka from `_hamzat_wasl_haraka` (490-518: samāʿī kasra nouns `ٱسم ٱبن ٱمرؤ ٱمرأ ٱثن ٱيم`, damma exceptions `ٱمشو ٱبنو ٱقضو ٱئتو`, definite-article lām → fatḥa except `ٱلتق/ٱلتم`, doubled second letter → its vowel, third-letter permanent damma → damma, else kasra); clear `hamzat_wasl`/`silent` flags; following sākin hamza → matching madd letter `ي/و/ا` + haraka None + `madd_2` (469-486).

**Extended wrapper patches (`riwayat/secondary.py:66-206`):** stop restore haraka + clear `naql`/`idghaam_kabeer` (87-93); start restore haraka + clear `silent`/`naql` (96-102); `silat_mim_jam` stop: clear silat + madd rules, mīm → `sukun`, trailing glyph `silent` (104-154); stop-side un-silencing for `ا/ى/ي` at word end / before `ٱ` (156-178); re-run profile-aware sifat on start variants (180-204). Not modeled anywhere: rawm/ishmām stop styles, full waqf-on-hamza, Kisa'i hāʾ al-taʾnīth stop imāla, hāʾ al-sakt stop additions (`profiles.json secondary_features`, `known-issues.md` §3).

**Hafs-v3 secondary implications:** base rules unchanged conceptually; must fix start-variant rāʾ re-evaluation (H-04), add `ي/ٰ` un-silencing consistency (the wrapper covers `ي` only for non-Hafs; v3 unified wrapper applies to all), keep stop-side sakt/hāʾ-sakt semantics explicit (H-10), and treat `madd_246` as the only waqf-only rule in both layouts.

### 2.4 Ṣifāt handling

- **Intrinsic 6-bit sifat** from `sifat.json` per letter (bit 0 jahr/hams, bits 1-2 rikhwa/tawassuṭ/shidda, bit 3 istiʿlāʾ/istifāl, bit 4 infitāḥ/iṭbāq, bit 5 idhlāq/iṣmāt) — `sifat_embedder.py`; encoded identically in both paths (`tajweed_embedder.py:1045-1049`).
- **Base `SifatEditor.apply` (`embedder/sifat_editor.py:20-150`), shared by all 20:**
  - lām of Allāh (shadda + followed by `ه` + prev short vowel): fatḥa/ḍamma → istiʿlāʾ=1, kasra → 0 (83-93);
  - rāʾ own vowel: fatḥa/ḍamma → 1, kasra → 0 (98-104);
  - rāʾ sākin: prev fatḥa/ḍamma → 1 (112-115); prev kasra → 0 unless non-final and next letter is istiʿlāʾ letter without kasra → 1 (116-126); prev `ٱ` → 1 (128-131); prev `ي` → 0 (137-139); else chain vowel with `wasl_embeddings` tie-break for `مِصْر/ٱلْقِطْر` (140-150).
- **`RiwayahSifatEditor` extras (`riwayat/sifat.py:101-239`, 19 non-Hafs only):** Warsh `ra_tarqiq` (moving rāʾ after kasra / sākin yāʾ / sākin-non-istiʿlāʾ with kasra before; exceptions by stem; `حيران` special) and Warsh `lam_taghliz` (fatḥa lām after ص/ط/ظ; exceptions). Settings live in profile `features.ra_tarqiq` / `features.lam_taghliz` (e.g. warsh exceptions `إِبْرَاهِيم, إِسْمَاعِيل, …`, disputed `ذِكْرًا…`).
- **Where applied:** primary embedding (`tajweed_embedder.py:1085-1092`); stop variants via `_reapply_sifat` with `wasl_embeddings` (397-429); start variants only via `RiwayahSecondaryEmbedder` re-run (19 non-Hafs; Hafs legacy frozen → H-04).
- **Hafs-v3:** keep base rules; Hafs has no extra rāʾ/lam profile features; start-variant re-run added; document §3-bit semantics (istiʿlāʾ contextual bit is the only mutable ṣifāt bit today; the DSL should not expect sifat edits elsewhere).

### 2.5 Per-riwayah rule support (from `profiles.json:supported_rules`)

All 20 (including Hafs profile) list: `ghunnah, ghunnah_tafkheem, hamzat_wasl, idghaam_ghunnah, idghaam_no_ghunnah, idghaam_shafawi, ikhfa, ikhfa_shafawi, iqlab, lam_shamsiyyah, madd_2, madd_246, madd_6, madd_munfasil, madd_muttasil, qalqalah, silent` (17 common). Additional per rule (count → riwayat):

| Rule | n | Riwayat |
|---|---:|---|
| `idghaam_mutajanisayn` | 17 | all except bazzi, qunbul, ibn_wardan, ibn_jammaz |
| `ishmam` | 16 | all except warsh, susi, ibn_wardan, ibn_jammaz |
| `idghaam_mutaqaribayn` | 15 | all except qalun, bazzi, qunbul, ibn_wardan, ibn_jammaz |
| `imala` | 14 | duri_abu_amr, susi, hisham, ibn_dhakwan, shubah, hafs, khalaf_an_hamza, khallad, abu_al_harith, duri_kisai, ruways, rawh, ishaq, idris |
| `tas_heel` | 11 | qalun, warsh, bazzi, qunbul, duri_abu_amr, susi, ibn_dhakwan, hafs, ibn_wardan, ibn_jammaz, ruways |
| `hamza_ibdal` | 9 | qalun, warsh, bazzi, qunbul, duri_abu_amr, susi, ibn_wardan, ibn_jammaz, ruways |
| `ha_kinaya_sukun` | 8 | duri_abu_amr, susi, hisham, shubah, khalaf_an_hamza, khallad, ibn_wardan, ibn_jammaz |
| `silat_mim_jam` | 6 | qalun, warsh, bazzi, qunbul, ibn_wardan, ibn_jammaz |
| `idkhal` | 6 | qalun, duri_abu_amr, susi, hisham, ibn_wardan, ibn_jammaz |
| `idghaam_kabeer` | 5 | susi, khalaf_an_hamza, khallad, ruways, rawh |
| `ha_kinaya_damma` | 4 | khalaf_an_hamza, khallad, ruways, rawh |
| `sakt` | 4 | khalaf_an_hamza, khallad, ibn_wardan, ibn_jammaz |
| `taqlil` | 3 | qalun, warsh, susi |
| `lam_taghliz` | 1 | warsh |
| `madd_badal` | 1 | warsh |
| `naql` | 1 | warsh |
| `optional_seen` | 1 | hafs (only) |

Feature-level activation (from `features`): `badal.enabled` warsh; `naql.enabled` warsh; `ibdal.sakin` warsh/susi/ibn_wardan/ibn_jammaz (Abu Jaʿfar materialized into effective text via overlays); `sakt`: khalaf_an_hamza `sakin_before_hamza+al+shay`, khallad `al+shay`, ibn_wardan/ibn_jammaz `muqattaat`; `idgham`: `lam_ra` all 20 (Hafs profile flag is descriptive; legacy path does not run the engine), `lam_ta` 7 (duri_abu_amr, susi, hisham, khalaf_an_hamza, khallad, abu_al_harith, duri_kisai), `dhal_ta` 16 (qalun, warsh, duri_abu_amr, susi, hisham, ibn_dhakwan, shubah, khalaf_an_hamza, khallad, abu_al_harith, duri_kisai, ibn_wardan, ibn_jammaz, rawh, ishaq, idris), `dhal_jim` 3 (duri_abu_amr, susi, hisham), `general_kabeer` susi, `whitelist_word_idgham` ruways (6) + rawh (2) + khalaf_an_hamza (1) + khallad (1), `ikhfa_ghayn_kha` ibn_wardan/ibn_jammaz; `silat_mim.mode`: optional qalun, before_hamza warsh, always_2 bazzi/qunbul/ibn_wardan/ibn_jammaz; `imala.enabled` 13 (all except bazzi, qunbul, shubah, hafs, ibn_wardan, ibn_jammaz, rawh; the Hafs profile lists `imala` in `supported_rules` but its legacy path emits it from the inline marker; extended engine profile check is not consulted for Hafs); `lam_taghliz.enabled` warsh; `ra_tarqiq.enabled` warsh; `small_seen.enabled` susi/qunbul (metadata/OF only); `two_hamza.policy` per profile (table in `docs/riwayat/architecture.md:196-210`).

---

## 3. Hafs legacy defect / quirk register (v3 fixes + v2 backport)

Sources: `docs/riwayat/hafs-defect-review.md` §1-4, `known-issues.md` §2, `test_riwayat_hafs_review_fixes.py`, probes of this working tree. **Backport rule:** every Hafs fix below lands in v2.x (86-dim/23-rule layout, e.g. 2.4.0) with an explicitly refreshed `hafs_golden.{json,npz}` and updated rule-count tests; v3 consumes the same rule definitions and is not bit-identical to v2.

### 3.1 Register

| ID | Defect / quirk | Evidence & locators (current tree) | Current legacy behavior | Expected v3 | Changes vectors? | v2 backport impact |
|---|---|---|---|---|---|---|
| **H-01** | Tatweel `ـ` splits words (KI-02) | 741 āyāt / 811 word tokens / 812 `ـ`; 2:62 `وٱلصٰب`+`ٔين` (26 words vs 24), 2:86 `بٱل`+`ٔاخرة` (14 vs 13), 10:51 `ءال`+`ٰٔن` (12 vs 11), also 2:4/8/31/33/34/35/39/41/61; `tajweed_embedder.py:871-900`; golden fixtures `2_124, 2_125, 3_75, 3_81, 17_72` pin split `words`/stop/start | tatweel not in letter/diacritic/marker/pause sets → closes word; inserts word-boundary pause code 1 at split; splits rule flags via raw→filtered mapping; splits stop/start variant keys | ignore `ـ` inside a word (strip at normalization, as extended effective texts do); single word; no pause bit at tatweel; keep letters/harakāt; word-alignment/variant keys now match extended | **Yes** — pause slice on 811 tokens (code 1→0), `words` list, `stop_variants`/`start_variants` keys, cross-word maps; primary hash changes in affected suras; letter/haraka/sifat slices unchanged | **Yes**; backport normalization/tokenizer fix in v2; refresh golden fixtures + per-sura hashes; no new rule bits |
| **H-02** | Missing primary ṣila madd flags (KI-03) | 1,840 non-hamza sughra `ۥ/ۦ` lack `madd_2` (2:37 `إنهۥ`, 11:42 `ابنهۥ`, 25:69 `فيهۦ`, 2:86 etc.); 77 hamza kubra glyphs lack `madd_munfasil` (10:51 `بهۦ`, 2:80 `عهدهۥ`, 2:109 `بأمرهۦ`); 244 kubra do have it (27:9 `إنهۥٓ أنا`); 2 cross-ayah cases (75:16, 80:24); stop variants correct (`silent` on glyph + hāʾ `sukun`); legacy rules data/classifier lacks a hāʾ-ṣila madd rule; golden `25_69`; counts `madd_2 52723`, `madd_munfasil 3054` | glyph letters present, state None, no madd flags in primary | sughra glyph → `madd_2`; kubra glyph before hamza qatʿ → `madd_munfasil` (policy count from `madd_policy.silat` = 0 for Hafs: still a flag class, count metadata); stop silences; add metadata `ha_kinaya_kind="silah"`; optional face only if product wants (Hafs no khulf here) | **Yes** — primary rule slice on 1,917 glyphs (+ cross-ayah cases); rule counts change (`madd_2 +1840`, `madd_munfasil +77`); golden `25_69` + sura hashes | **Yes**; add rule in v2 layout (reuses existing bits); refresh `test_quran_data_rules` primary counts and stop/start counts if stop vectors unchanged (recompute) |
| **H-03** | Ayah-initial `hamzat_wasl` flag omitted (KI-04) | 220/220 āyah-initial `ٱ` primary vectors lack `hamzat_wasl`: 1:2 w0, 1:6 w0, 1:6 w1 (`ٱلصرٰط` is flagged because not first char), 1:3, 2:3, 2:15; total `ٱ` in text 13,819 vs flagged 13,599; `rules_gen/tajweed_classifier.py` tree misses char 0; `test_quran_data_rules.py:36` pins 13,599; start variants correct (fatḥa 169, kasra 33, ḍamma 18) | no `hamzat_wasl` flag at āyah start; start variant has correct `أ` vowel | flag every `ٱ` in primary (0/13,819 missed), consistent with extended | **Yes** — primary rule slice on 220 vectors; rule count 13,599 → 13,819; sura hashes; no change to start variants (already clear flag) | **Yes**; regenerate `tajweed.rules.json` via classifier post-fix or add runtime fallback; refresh count |
| **H-04** | Start-variant rāʾ heaviness after kasra `ٱر…` (KI-05) | 20/21 Hafs `ٱر` start words keep `istiʿlāʾ=1` with kasra start: 11:42 `ٱركب` (golden fixture 11_41 start variant `ٱركبوا`), 24:28 `ٱرجعوا`, 12:81 `ٱرجعوا`, 77:48 `ٱركعوا`, 89:28 `ٱرجعى`; 38:42 `ٱركض` damma correctly heavy; root `secondary_embedder.py:469-488` never re-runs sifat; shared by all 20 in base (extended wrapper fixed at `riwayat/secondary.py:180-204`) | start variants keep r `isti=1` | re-run sifat after hamzat-waṣl vocalization for start variants in the shared kernel (all riwayat incl. Hafs v3) → kasra r light, damma heavy | **Yes (start variants only)** — sifat slice on the r token of 20 words; primary vectors unchanged; golden `11_41` start vectors + `start_indices` unaffected in count | **Yes**; move the wrapper's re-eval into shared `SecondaryPhonemeEmbedder`/kernel for v2; refresh golden fixture 11_41 start vectors; no rule counts change |
| **H-05** | 2:86 silent wāw also carries `madd_2` (KI-06) | 2:86 `أُو۟لَٰٓئِكَ` wāw `sukun`, flags `madd_2,silent`; 204 occurrences of `أُو۟لَٰٓئِكَ` in 187 āyāt; 255 `و۟` total; extended Warsh/Qalun `أولٰئك` has neither | silent wāw carries spurious `madd_2` from tree | silent wāw (silent-circle `۟`) must not carry `madd_2`; silent letter only | **Yes** — primary rule slice on ≥204 vectors (audit all 255 `و۟`); rule count `madd_2` decreases; sura hashes; golden presumably not among fixtures | **Yes**; fix in v2 post-processing (drop `madd_2` on `silent`+`madd_2` conflict for `و`/`ي` with silent circle); refresh counts/golden |
| **H-06** | 11:41 `مَجْرَىٰهَا` imāla contract & representation (KI-07) | golden fixture `11_41`; legacy `ر None, isti=0, imala` and `ى madd_2`, `ٰ madd_2` (probe); external report expects heavy r/no imāla; repo contract (`research.md:435,453,455`) says Hafs imāla at 11:41; extended: Warsh flags taqlil on `ٰ` (carrier) with r `fatha, isti=1`; Susi flags taqlil on `ى` with r `fatha, isti=1`; `_find_carrier` picks first `ا/ى/ٰ` (`engine.py:421-439`) | flag on rāʾ; r haraka None; both `ى` and `ٰ` madd_2; no metadata | **decision required**: (a) keep Hafs imāla (recommended: it is the classical Hafs reading) but encode cleanly on the long-ā carrier (`imala_kind="kubra"`, `r_imala=true`) with rāʾ haraka `fatha`/tafkhīm per unified carrier rule; single carrier (`ٰ` dagger alif is the madd carrier; `ى` seat handling documented) — or (b) change contract to fatḥ/heavy r. Either way record in profile/fixtures | **Yes** — flag/haraka/sifat on 1 word; golden `11_41`; if carrier-model change applies corpus-wide (`ىٰ` double-carrier words) audit all `ى`+`ٰ` occurrences | **Backport only representation-level fixes that don't move flags off existing bits**; v2 cannot add metadata? metadata is additive in v2.3; v2 golden refresh required if haraka/r flag changes. Keep v2 contract flagged as decision |
| **H-07** | Madd before hamzat waṣl / farq / 6-count model (KI-08) | 2:11/2:256 `فِى ٱلْأَرْضِ`: primary `ى None, madd_2, silent`; stop `madd_2`; 10:51 `ءال` first alif `madd_6`, second `ٰ madd_2`; extended 19 use `madd_2`/`madd_badal` on first alif (no `madd_6`); research `research.md:1198` farq out of MVP; layout has no numeric counts | silent+madd_2 (no madd_6) before `ٱ`; farq `madd_6` in Hafs legacy | **v3 decision**: model madd farq explicitly (`madd_6` on first alif, for all riwayat) and keep long-vowel-before-waṣl as `silent` + `madd_2` (documenting the count policy via `madd_policy`), or add a distinct policy; fix extended 19 farq (`madd_6` instead of / in addition to `madd_2`) | Hafs 10:51 flag already `madd_6` (no change unless carrier/letter fix); extended 19 change if farq unified; 2:11 no change if kept | **No v2 vector change for Hafs unless contract changes**; v2 layout has `madd_6` bit available; document policy |
| **H-08** | 10:51 tatweel split + farq | 10:51 w6 `ءال` + w7 `ٰٔن` (12 words); probe | split due H-01; `madd_6` present | H-01 fixes split; H-07 decides flags | covered by H-01/H-07 | covered |
| **H-09** | Intra-word small-seen `ۜ` modeled as pause code 6 + `silent` on `ص` | 2:245 `وَيَبْصُۜطُ` (ص index 58: pause 6, `silent`); 7:69 `بَصْۜطَةً` (ص index 85: pause 6, `silent`); 52:37 `ٱلْمُصَۣيْطِرُونَ` (ص index 22: `optional_seen`, no pause); 7 total `ۜ`; legacy pause map `tajweed_rules_embedder.py:106`; silent tree attr `precedes_high_seen` (`tajweed_classifier.py:373`); `_embed_segment:1011-1019` applies pause char to last letter; letter remains `ص` | intra-word `ۜ` acts as sakt pause (code 6, inside a word!) + `silent` flag on ص; the small-sīn reading is not represented; 52:37 uses `optional_seen` differently | strip intra-word `ۜ` at normalization; read `س` (as extended effective texts do) **or** keep `ص` + `optional_seen` + metadata `small_seen` + optional-face (sin/sad) consistently for all three words; remove pause 6 and spurious `silent` | **Yes** — letter identity (`ص`→`س` if chosen), pause slice (6→0), `silent` flag removal, `optional_seen`/metadata; golden sura hashes; rule count `silent` decreases by 2 | **Yes**; v2 can represent small-seen with existing `optional_seen` bit + metadata/OF (no new rule bit) and remove pause 6/silent; golden refresh |
| **H-10** | Hafs sakt places not represented as sakt (pause 6 overwritten) | 18:1 `عِوَجَا ۜ` → last ا pause 5 (ayah-end overwrites, `tajweed_embedder.py:1108-1111`); 36:52 `مَّرْقَدِنَا ۜ ۗ` → ا pause 5 (following `ۗ` overwrites code 6); 69:28 `مَالِيَهْ ۜ` → ه pause 5; only 75:27 `مَن ۜ رَاقٍ` (ن pause 6) and 83:14 `بَلْ ۜ رَانَ` (ل pause 6) retain code 6; four classical Hafs sakt: 18:1, 36:52, 75:27, 83:14; 69:28 is hāʾ al-sakt word; extended `sakt` feature `four_hafs` exists but is unused (`profiles.json` hafs profile; `architecture.md:174`) | pause code 6 only at 75:27/83:14 and wrongly intra-word at 2:245/7:69; 18:1/36:52/69:28 lost; no `sakt` bit | v3: emit `sakt` flag with `sakt_kind ∈ {four_hafs, ha_sakt}` on the letter before break for 18:1, 36:52, 75:27, 83:14 (+ resolve 69:28 hāʾ al-sakt separately); keep pause code consistent (pause 6 only when genuine pause glyph at word end, never intra-word) | **Yes** — pause slice on 18:1/36:52/69:28 (5→6 or explicit), `sakt` flag on 18:1/36:52/75:27/83:14 (v3 extended layout); v2 cannot set `sakt` bit (not in 23 rules) | **v2**: fix pause-code preservation (don't overwrite code 6 with 5; don't treat 2:245/7:69 as pause) — vectors change, golden refresh; `sakt` bit itself is v3-only |
| **H-11** | `ghunnah_tafkheem` semantic drift (vs extended) | legacy: nūn sākinah/tanwīn before heavy `{ص ض ط ق ظ}` + co-set `ikhfa` (2:4 `ن`), 612 spans; extended: shadda `ن/م` before heavy (2:25 `مُّطَهَّرَةٌ` Hisham) and misses 2:4 | legacy classical heavy-ikhfāʾ behavior | **v3 unified definition** (recommend: keep classical heavy-ikhfāʾ case AND decide whether shadda-before-heavy is a second named trigger; if kept, define both explicitly with fixtures); fix extended 19 to match | Hafs: **unchanged if** v3 adopts legacy definition (recommended); extended 19 vectors change (add missing nūn/tanwīn heavy; drop/keep shadda case per decision); no backport-to-v2 change | **No v2 change** (legacy already classical); document and align v3 extended engine; add cross-engine fixtures |
| **H-12** | Double `madd_2` on `ىٰ` / carrier ambiguity | 11:41 `ى` and `ٰ` both `madd_2`; 69:28 `ى`+`ٰ`; legacy `madd_2` count includes both; `_find_carrier` first-match differs by spelling (Susi `ى` vs Warsh `ي`+`ٰ`) | both alif-maqṣūra and dagger alif carry `madd_2`; imāla/taqlīl carrier ambiguous | define a single carrier model for Uthmani `ىٰ`/`يٰ` (e.g. carrier = long-ā letter, dagger alif as a mark or seat; consistent metadata `carrier=true` on exactly one token) and apply uniformly | **Yes** if carrier model changes (corpus-wide; quantify `ى`+`ٰ` tokens); otherwise document | **High-impact decision**; avoid backport unless carrier rules are fixed only for metadata (v2 has no metadata in primary vectors? additive `rule_metadata` exists only non-Hafs; Hafs legacy leaves `{}`); flag for architect |
| **H-13** | Legacy `silent` fallback limited to `ا/ى` | `tajweed_rules_embedder.py:246-259` only `{"ا","ى"}` before `ٱ` (spaces only, no pause glyphs); classifier same scope; extended fixed to `ا/ى/ي/ٰ` incl. next-āyah (`engine.py:1128-1137`, KI-01) | `ي`/`ٰ` before `ٱ` not caught by fallback; classifier handles some via tree (`ہ` etc.?) | unified `silent` rule: bare carriers `ا/ى/ي/ٰ` before `ٱ` (same word skip silent seats; across pause glyphs; next āyah context); tanwīn seat separate rule id | Hafs corpus impact to audit (Hafs Uthmani mostly uses `ى`; 79:16 `طُوَىٰ` in overlays only; Hafs 36 targets in cross-ayah audit) — likely few/no Hafs changes; extended already fixed | Backport fallback extension (no expected Hafs corpus change, but add fixtures); low risk |
| **H-14** | Legacy `optional_seen` only via marker at 52:37 | 52:37 `ٱلْمُصَۣيْطِرُونَ` index 22 `ص` `optional_seen`; 2:245/7:69 handled via H-09; legacy profile `small_seen.words = ["صراط","المصيطرون"]` (enabled false for hafs) | 1 flag total; no metadata/face | unify all three small-seen words under one rule id + metadata `small_seen` + optional sin/sad face (extended Qunbul pattern, `engine.py:1044-1071`) | **Yes** if 2:245/7:69 and 52:37 representations change (adds flags/metadata; letter identity if H-09 chooses س) | H-09 backport covers; 52:37 flag already present in v2 |
| **H-15** | Hafs has no `sakt` bit; pause code 6 conflates sakt/small-seen | see H-09/H-10; legacy 23 rules have no `sakt`; extended 34 rule has `sakt` index 30 | pause-code-only model | v3 Hafs uses `sakt` bit + `sakt_kind` metadata, matching extended | covered by H-09/H-10 (v3 only) | v3-only (per agreed layout unification) |
| **H-16** | `silent` on small-seen `ص` | 2:245 index 58, 7:69 index 85 flags include `silent` (from tree `precedes_high_seen`) | spurious `silent` on pronounced `ص/س` | remove; small-seen reading is pronounced | **Yes** (2 vectors) | **Yes** (v2 rule fix; count/golden refresh) |

**Items verified correct / not defects in the legacy path** (from `hafs-defect-review.md` §1, §4): 3:16 stop rāʾ heavy (46/46), 2:20 stop rāʾ light (178/178), sākin-chain stop rules (14/14, incl. `يسر` tarqīq), `ى` shadda consonant (205 vectors), `ى` sukun diphthong (220 vectors), muqattaat convention (items 10), 2:2 waqf/madd al-ʿiwaḍ and `realize()` length-preserving design (item 14), 2:40/77:48/24:28 primary rāʾ after elided hamzat-waṣl heavy. Item 4 (11:41) is the H-06 decision; item 8 is H-07; item 9/11 split is H-01/H-08; item 12 is H-02; item 13 flag is H-03.

### 3.2 Golden/test contract impact (v2 backport)

- **Golden fixtures touched by fixes:** `2_124, 2_125, 3_75, 3_81, 17_72` (tatweel: `words`, `stop_indices`, `start_indices`, pause slice); `11_41` (imāla representation H-06 + start-rāʾ H-04 + any `ىٰ` model); `25_69` (ṣila glyph primary H-02); possibly `2_2, 2_3, 2_5, 2_6, 2_9, 2_13, 2_14, 4_35, 12_11, 18_1, 23_1, 41_44, 52_37, 83_14, 107_4, 114_1, 2_77, 68_1, 67_3, 108_2, 79_41, 7_44, 39_7` depending on which contain tatweel/small-seen/sila/sakt (audit per fixture; the golden file stores exact expected arrays so any change is visible).
- **Per-surah primary sha256:** all 114 will likely change once H-01/H-02/H-03/H-05 land (tatweel/sila/ayah-start span most suras). Regenerate via `scripts/capture_hafs_golden.py` after review; bump golden `version` metadata (currently `2.2.1`).
- **Rule-count tests:** `test/test_quran_data_rules.py:16-66` pins annotation counts in `tajweed.rules.json` (`hamzat_wasl 13599`→`13819` if classifier regenerated; `madd_2 52723` check whether data spans or runtime flags change; `silent 7347`; `continues 1112`, `continued 1100`; `105075`); line 69-98 pins stop/start variant counts (`stop_vectors 84838`, `start_vectors 18528`, `madd_2 8650`, `madd_246 24772`, `madd_6 23`, `madd_muttasil 925`, `qalqalah 4098`, `silent 2164`; start `madd_2 16`) — recompute after fixes (e.g. adding `hamzat_wasl` on āyah-initial vectors that also have stop variants may add `hamzat_wasl` to stop counts; small-seen silent removal changes `silent`; ṣila flags in primary are cleared in stop variants so stop `madd_2` counts may stay or drop depending on glyph handling).
- **Freeze-characterization tests that must flip to fix-assertions:** `test/test_riwayat_hafs_review_fixes.py::test_hafs_legacy_frozen_characterization` (148-198) currently asserts the defects; `test_riwayat_independent_acceptance.py::test_hafs_review_hafs_legacy_frozen` (1787+) and `test_hafs_review_docs_frozen_honesty` (1849); README "Frozen Hafs legacy observations" paragraph; `docs/riwayat/known-issues.md` §2 table (KI-02..KI-06) and implementation report §9 rows.
- **New regressions required for each H-item** in v2 and v3 (locators above) plus a `test_hafs_diff_allowlist_v2_v3` system test (5.2).
- **No-change tests to keep passing:** all 184 original legacy tests not touching the above (haraka/sifat/pause conventions, subtext, compare/score, `realize`, muqattaat, 2:2 secondary semantics, secondary counts for unaffected rules), `test_hafs_golden` metadata/layout invariants (dim 86, 23 names, offsets).

### 3.3 Extended-engine gaps that v3 unification must also fix (found during this research; not in Hafs legacy scope)

| ID | Issue | Evidence | v3 action |
|---|---|---|---|
| **E-01** | Allāh natural madd missing in extended engine (D3) | 1:1 Warsh `لِلَّه` letters 5-7 no `madd_2`; legacy 1:1 index 5 `madd_2`; `tajweed_classifier.py:489-535` only legacy | move `allah_madd` into DSL rule (letter context: second lām of Allāh word with shadda+fatḥa + hāʾ-final / `ٱللَّهُمَّ`); applies to all 20; changes extended 19 vectors (adds `madd_2`), Hafs unchanged |
| **E-02** | `ghunnah_tafkheem` semantics (D2/H-11) | 2:4 legacy vs Warsh; 2:25 Hisham vs Hafs | unify rule definition; align engine |
| **E-03** | Flag extent (D1) | 2:2 `د, ى, ل` legacy vs `د` extended | add explicit `flag_scope` per rule; choose `source` for v3 (migration decision) or `span`; document Hafs-v3 vs v2 diff impact |
| **E-04** | `ghunnah_tafkheem` list audit: profile `supported_rules` claims 20/20 exact emitted-rule audit from `test-report.md` §11, but engine only sets it on shadda-before-heavy; when fixed E-02 the emitted audit must be regenerated | `engine.py:1105-1111` | rerun emitted-rule audit after E-02 |
| **E-05** | `siqla`? no; `madd_muttasil` on `ى` sukun was fixed; `silent` KI-01 fixed in working tree; ensure v3 DSL carries those semantics | `engine.py:836-837, 1129` | incorporate as rule cases/fixtures |
| **E-06** | `optional_faces` catalog matcher heuristic `_catalog_match_quality` (edit distance/prefix/suffix) is a second lexical matcher besides `_key_matches`; risk of over/under-attachment (history: 10 face-text mismatches) | `engine.py:1849-1883`; `test_report.md` §10-11 | replace with explicit `(sura, ayah, word_key, letter)` locators + skeleton check in v3 face schema; keep strict `_lex_key` for word rules |

---

## 4. Formal rule format evaluation & recommendation

### 4.1 Requirements (from the agreed direction + current pain points)

1. **Reviewable by non-implementers/scholars**: each rule readable with its predicate, effects, citations, confidence, review status.
2. **Expressiveness**: letter, haraka (incl. shadda, tanwīn, madd, sukun_zero, None), word position (first/last/pos_in_word), previous/next token (with skip-silent-seat, same-word vs cross-word), next pronounced token, word/āyah boundary and next-āyah context, pause glyph/code, profile feature switches, build-time hints, lexical word key (strict `_lex_key` + `_key_matches`), Sura:Ayah/word locator (fixed positions), muqattaat membership, carrier predicate.
3. **Effect vocabulary**: `set_flag`/`clear_flag`, `haraka_override` (state or null), `add_shadda` (haraka state change), `set_letter` (build-time only — runtime engine must never mutate letter identity), `cross_stop`/`cross_start`, `stop_restore_haraka`/`start_restore_haraka`, `add_optional_face`, `metadata` key/value, `next_cross_start`/`next_haraka_override` (cross-āyah propagation), `flag_scope` (`source`/`span`), `suppress` (clear competing rules).
4. **Ordered stages + priority/conflict handling**: deterministic stage order (mirrors `research.md` §2.15); multiple rules may fire on one token unless declared exclusive; explicit madd priority chain `madd_6 > madd_muttasil > madd_munfasil > madd_badal(+madd_2) > madd_2`; declared conflict resolution (e.g. `overrides_rule`, `requires_not`, per-stage `first_match` vs `accumulate`), and optional profile `rule_overrides` layer.
5. **Provenance**: citations per rule and per profile (Shatibiyyah/Durrah, Q2, QD1 IDs, eshia refs), confidence (`high|medium|low`), conflicts, `review_status` (`unreviewed|ai_drafted|scholar_reviewed`, reviewer/date), source version/hash.
6. **Per-rule positive/negative fixtures**: locators (sura:ayah, optional word/letter index, expected flags/haraka/metadata/cross/faces) stored with the rule or in a fixture registry; CI runner executes them in both raw-text and rule-trace modes; positive+negative controls per rule per profile (override layer).
7. **End-to-end trace/explain**: per token/stage, which rules were evaluated, predicate truth values, effects applied, conflicts resolved, provenance id; CLI `--explain` and API `trace=True`; stable machine-readable format.
8. **Schema versioning**: separate `schema_version` for the DSL, `rule_set_version` (semantic rules), `layout_version` (frozen vector layout), `profile_version`; JSON-Schema validation in CI; immutable published versions; compatibility/migration policy; deterministic compiled artifact hash.
9. **Performance**: compile rules to indexed Python/JSON lookups (per-rule `(stage, letter)` prefilter) so runtime stays near current ~O(tokens); avoid full materialized per-āyah span tables (9 MB) for all 20.
10. **Overlays/profile layering**: base rules → qira'ah → riwayah profile → tariq/overlay (word_ops, rule_ops, optional_faces, exceptions); strict merge semantics and conflict visibility (never silent last-write except explicit `mode`).

### 4.2 Candidate comparison

| Candidate | Expressiveness | Reviewability | Trace/provenance | Determinism / perf | Fit to current artifacts & migration | Verdict |
|---|---|---|---|---|---|---|
| **Legacy decision trees** (`rule_trees/*.start/end.json`) | Boolean attribute splits over a fixed window; predicates are pre-computed opaque attribute names | **Poor**: 38 generated JSON trees, numeric thresholds, no rule name/effects/citations; post-processing lives in 500 lines of Python | None beyond tree path | Fast, but tree predicate names are ad hoc (`0_has_implicit_sukoon`, `-1_in_rule`) | Current Hafs only; would need one tree pair per rule per riwayah | **Reject** as target format; retain only as a historical source to translate from |
| **Typed predicate/effect DSL (YAML source → validated JSON)** | High: boolean AST over typed token predicates; effects constrained to the effect vocabulary; works for all 34 rules and secondary/profile entries | **High**: each rule is a small typed record with id, stage, predicate, effects, provenance, fixtures; diff-friendly | Excellent: rule ids in trace; citations/confidence/review per rule; fixtures co-located | Compiled to indexed lookups; deterministic; ~same as current engine; no eval needed if compiled to straight predicates | Direct mapping from `RiwayahRuleEngine` branches and from tree attribute semantics; overlays become data tables in same schema | **Recommend** |
| **Datalog / relational rules** | Good for set-of-tokens relations (word, next, same_word); harder for ordered stages, haraka mutation, cross-āyah propagation, optional faces, and priority; several engines (Soufflé/ddlog) heavy or absent in pure-Python env | Medium: rules are declarative but joins/derived predicates obscure review for scholars; recursion/negation subtleties | Good provenance if annotated, but trace is engine-specific | Needs a Datalog engine (dependency!) or a custom evaluator; overkill for ≤34 rules | Poor fit: current engine is imperative over ordered stages; secondary wrappers mutate vectors | **Reject** |
| **Finite-state transducers** | Strong for character-level transliteration/normalization (e.g. pause/imala marker parsing, tatweel, small-seen); weak for lexical word lists, hints, khulf faces, cross-word/āyah context, metadata, and effects beyond surface rewrite | Medium (state graphs hard to review at scale); great for normalizer | Trace = path; provenance less natural | Very fast, composable | Could cover only normalize.py, not rule semantics; handoff between FST and rule engine complicates tracing | **Reject** as primary; optional implementation for normalizer later |
| **Tables-only** (CSV/JSON keyed by words/letters) | Only enumerable mappings (lexical word lists, letter trigger sets, madd counts, fixed positions) | High for tables | High for table rows | Excellent | Cannot express predicates like "sākin before hamzat waṣl", "next word hamza", cross-āyah; would explode into word × position tables | **Reject** as primary; use as profile data tables inside the DSL/profile model |

### 4.3 Recommended architecture

**Typed predicate/effect DSL (versioned YAML source → compiled JSON) + per-riwayah profile tables/overlays + a small procedural kernel.** The kernel keeps only:
- tokenizer/normalizer (`parse_canonical`, aliases, markers, tatweel, pause glyph handling) and build-time hint schema;
- harakat/sifat encoders, `SifatEditor`/`RiwayahSifatEditor` mechanics (contextual sifat as rules? keep kernel for chain-vowel tie-break with `wasl_embeddings`; expose parameters as profile tables);
- vector layout (`LayoutSpec`), `TajweedEmbedding`, pause encoding, `realize`/`extend_segment`;
- secondary stop/start mechanics (the base algorithm) parameterized by rule effect maps (cross maps, restore maps, stop-only rules like `madd_246`, `silent` un-silencing, `hamzat_wasl` vowel tables, qalqalah/madd-ʿāriḍ, tāʾ marbūṭa);
- optional-face/meta plumbing and trace collector;
- cross-āyah context propagation.

**Everything that is a linguistic ruling** (34 flags, all conditions, madd classifier, nūn/mīm/tanwīn core, idghām detectors, profile usul, special positions, overlay ops semantics, exceptions, lexical tables) is declared in DSL YAML + profile data. The engine is a generic interpreter over compiled rule stages; it has no rule-specific `if letter == …` branches.

#### 4.3.1 Rule document schema (concrete)

```yaml
schema: tajweed-rule/1            # DSL schema version
rule_set_version: 3.0.0           # semantic rule-set version (independent of layout_version)
stage: core_consonants            # one of the ordered stage ids (4.3.3)
priority: 100                     # higher wins within a stage when conflict resolution asks
id: qalqalah_primary              # stable rule id (trace, fixtures, provenance)
rule: qalqalah                    # emitted vector flag name (must exist in layout)
when:                             # typed predicate AST (and/or/not/all/any + leaf predicates)
  all:
    - letter_in: [ق, ط, ب, ج, د]
    - haraka_in: [sukun, sukun_zero]
    - not: {is_tanwin: true}
effects:
  - set_flag: qalqalah
  - flag_scope: source            # source | span (explicit; see D1)
  - metadata: {qalqalah_kind: sughra}
provenance:
  citations:
    - "Shatibiyyah/Durrah; standard tajweed: qalqalah on sākin ق ط ب ج د"
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
  source_data: ["data/sifat.json"]
fixtures:
  positive:
    - {sura: 112, ayah: 3, word: "يَلِدْ", letter_index: 2, expect_flags: [qalqalah]}
    - {sura: 112, ayah: 3, word: "يُولَدْ", letter_index: 3, expect_flags: [qalqalah]}
  negative:
    - {sura: 112, ayah: 1, word: "قُلْ", letter_index: 0, expect_flags: []}
    - {sura: 112, ayah: 1, word: "أَحَدٌ", letter_index: 2, expect_flags: []}  # primary; stop adds kubra
```

```yaml
schema: tajweed-rule/1
rule_set_version: 3.0.0
stage: core_consonants
priority: 90
id: silent_bare_long_vowel_before_wasl
rule: silent
when:
  all:
    - letter_in: [ا, ى, ي, ٰ]
    - haraka: null                       # bare carrier (no short vowel/tanwīn/shadda)
    - not: {is_tanwin_seat: true}        # tanwīn seat is a separate rule id
    - next_pronounced:
        letter: ٱ
        same_word: false                 # may cross pause glyph(s) and āyah boundary
        allow_next_ayah_context: true
effects:
  - set_flag: silent
  - cross_stop: silent                   # dropped when stopping on this word
provenance:
  citations: ["Hafs/20-riwayah silent long vowel before hamzat waṣl; README secondary rules"]
  confidence: high
  review: {status: scholar_reviewed, reviewer: "pending", date: null}
fixtures:
  positive:
    - {sura: 2, ayah: 11, word: "فِى", letter_index: 1, expect_flags: [silent, madd_2]}
    - {sura: 2, ayah: 256, word: "فِى", letter_index: 1, expect_flags: [silent, madd_2]}
    - {sura: 79, ayah: 16, riwayat: [ibn_wardan, ibn_jammaz, ruways, rawh], word: "طُوَىٰ", letter_index: 3, expect_flags: [silent, madd_2]}
  negative:
    - {sura: 2, ayah: 2, word: "هُدًى", letter_index: 1, expect_flags: []}  # tanwīn seat rule, not this
```

```yaml
schema: tajweed-rule/1
rule_set_version: 3.0.0
stage: madd_classification
# stage-level priority chain (highest first):
#   madd_6 > madd_muttasil > madd_munfasil > madd_badal > madd_2
id: madd_munfasil
rule: madd_munfasil
priority: 80
when:
  all:
    - is_madd_carrier: true
    - word_position: last
    - next_pronounced: {letter_in_qat_hamza: true, same_word: false}
effects:
  - set_flag: madd_munfasil
  - cross_stop: madd_munfasil
  - on_stop: {clear_flag: madd_munfasil, set_flag: madd_2}   # kernel macro executed in stop stage
provenance:
  citations: ["All 20: madd munfaṣil (counts from profile madd_policy)"]
  confidence: high
  review: {status: ai_drafted, reviewer: null, date: null}
fixtures:
  positive:
    - {sura: 2, ayah: 3, word: "بِمَا", letter_index: 2, expect_flags: [madd_munfasil]}
  negative:
    - {sura: 2, ayah: 2, word: "ٱلْمُتَّقِينَ", letter_index: -1, expect_flags: []}
---
id: madd_badal_warsh
rule: madd_badal
priority: 70
when:
  all:
    - is_madd_carrier: true
    - prev_pronounced: {letter_in_qat_hamza: true, same_word: true}
    - not: {prev_prev_is_sahih_sakin: true}
    - not: {word_matches: [ٱلْقُرْءَانُ, يُؤَاخِذْكُمْ]}     # strict _lex_key + _key_matches
    - profile_flag: features.badal.enabled
effects:
  - set_flag: madd_badal
  - set_flag: madd_2
fixtures:
  positive: [{sura: 2, ayah: 13, word: "ءَامِنُوا", letter_index: 1, riwayat: [warsh], expect_flags: [madd_badal, madd_2]}]
  negative: [{sura: 2, ayah: 13, word: "ءَامِنُوا", letter_index: 1, riwayat: [qalun], expect_not_flags: [madd_badal]}]
```

Compiled JSON keeps the same fields (plus `compiled_hash`, `predicate_index` by `(stage, letter)` and resolved `rule_index` per layout).

#### 4.3.2 Vocabulary

**Predicates (leaf leaves typed; combinators `all`, `any`, `not`):**
- Token: `letter: X | letter_in: [...]`, `haraka: state|null`, `haraka_in`, `has_shadda`, `has_tanwin`, `is_sakin`, `is_moving`, `is_madd_carrier` (kernel-defined carrier predicate, per-profile carrier model), `is_madd_letter`, `is_silent_seat`, `is_tanwin_seat`, `is_hamza_qat`, `is_hamzat_wasl`, `word_position: first|last|N`, `pos_in_word`, `word_letter_count`, `is_shadda_target`, `is_hamza_ibr`, `letter_variant` (e.g. small seen).
- Context: `prev`/`next` token selector with `same_word: true|false`, `skip_silent_seats`, `skip_pause`, `skip_markers`; `next_pronounced` (already handles silent tanwīn seat), `prev_pronounced`, `precedes_hamzat_wasl`, `follows_hamzat_wasl`, `word_boundary`, `ayah_boundary`, `next_ayah_starts_with`, `prev_ayah_ends_with`, `within_word`, `same_word_prev/next`.
- Profile/hints: `profile_flag: features.<path>`, `profile_table: <table>`, `hint: hints.<kind>` (membership/value), `two_hamza_policy`, `madd_policy.<rule>`, `riwayat_in: [...]`, `support_level`.
- Lexical/special: `word_matches: [list]` (strict `_lex_key` + `_key_matches`; never substring), `word_in_table: <name>`, `locator: "sura:ayah[:word]"`, `muqattaat`, `in_muqattaat_surah`, `word_prefix`, `word_suffix` (closed suffixes), `carrier_position`, `next_letter_in_set` (profile trigger table, e.g. ikhfāʾ set / Abu Jaʿfar ghayn-khāʾ), `exception_match` (profile exceptions tables).
- Boundary/clause: `all`, `any`, `not`, `exists`, `one_of`.
- Every predicate has a typed schema (enums/lists), so a YAML typo fails validation at load/build time.

**Effects:**
- `set_flag: <rule>` / `clear_flag: <rule>`
- `haraka_override: state|null` (e.g. `madd`, `damma`, null)
- `add_shadda` (target haraka → `_shadda` state via kernel)
- `flag_scope: source|span` (engine expands span when annotation/word-role requires; legacy compat switch for v2 migration)
- `cross_stop: <rule>` / `cross_start: <rule>`
- `stop_restore_haraka: state` / `start_restore_haraka: state`
- `next_cross_start: <rule>` / `next_haraka_override: state` (āyah propagation)
- `set_letter: <letter>` — **build-time only** (normalizer/overlay materialization), rejected at runtime validation
- `add_optional_face: {rule, faces, default_face, confidence, source}` / `add_face_flag`
- `metadata: {key: value}` (keys enumerated per rule in schema: `sakt_kind`, `ishmam_kind`, `ikhfa_target`, `idgham_target`, `imala_kind`, `carrier`, `r_imala`, `ha_kinaya_kind`, `idkhal_count`, `two_hamza_face`, `silat_kind`, `small_seen`, `ibdal_kind`, `rawm_ishmam`)
- `on_stop: {clear_flag…, set_flag…}` / `on_start: {...}` macros for secondary stages
- `suppress: {rule: <id>, mode: clear|block}` / `overrides: <rule_id>` for conflict control.

#### 4.3.3 Ordered stages & conflict handling

Stages are frozen in the DSL (`stages:` list with ids and ordering; each rule declares its stage):

1. `normalize` (kernel; build-time: strip markers/tatweel, canonicalize, apply overlay word_ops/delete_tokens; runtime: parse)
2. `hints` (apply build-time hints → flags/haraka/cross/restore/meta/faces)
3. `hamza_transforms` (two-hamza policy, hamza ibdāl/naql, idkhāl)
4. `muqattaat` (detection + madd_6/sakt/imala table)
5. `madd_classification` (priority chain: `madd_6 > madd_muttasil > madd_munfasil > madd_badal(+madd_2) > madd_2`; carriers; badal; muqattaat)
6. `core_consonants` (shadda ghunnah/ghunnah_tafkheem, qalqalah, hamzat_wasl, lam_shamsiyyah, silent, tanwīn seats, nūn/mīm/tanwīn core, ikhfāʾ targets)
7. `idgham_detectors` (standard + extended pairs, Susi kabīr, Yaʿqub whitelist, fixed positions; `sakt` blocks idghām where required)
8. `profile_usul` (silat mīm, hāʾ kināya, ishmām, sakt features, lām taghlīẓ, rāʾ tarqīq flags)
9. `overlay_ops` (overlay rule_ops, profile exceptions/word overrides — explicit set/clear/override)
10. `optional_faces` (profile + overlay catalog; dedupe per `(idx, rule)`, engine-canonical first)
11. `secondary_stop` / `secondary_start` (base mechanics + effect maps; rule-level `on_stop`/`on_start`; stop-only `madd_246`, silent un-silencing, start vocalization/shadda drop)

**Conflict rules:** within a stage, rules accumulate unless `exclusive_group` is declared; if two rules in the same exclusive group fire for the same token, higher `priority` wins and the loser is recorded as a suppressed conflict in the trace (build-time validation rejects equal-priority exclusive conflicts without an explicit `overrides`); cross-stage effects are last-stage-wins for flags only if declared `overwrites`; `clear_flag` is always explicit; madd exclusive group enforced; optional-face dedupe deterministic; profile/overlay layering strictly ordered (base → qiraah → riwayah → tariq/overlay) with `mode` on every op (`set`, `clear`, `override_haraka`) and a `layer` field in provenance.

#### 4.3.4 Provenance, fixtures, trace, versioning

- **Provenance block per rule** (citations array, confidence, `review.status`, reviewer, date, source data hashes) and per profile entry (citations per supported rule, conflicts, limitations). CI requires every rule in `rule_set_version` to have ≥1 citation, ≥1 positive and ≥1 negative fixture, and `review.status != null`.
- **Fixtures:** stored as sidecar `fixtures/*.yaml` or inline `fixtures:`; runner supports `riwayat`, `word`+`letter_index` or filtered index, `expect_flags`, `expect_haraka`, `expect_metadata`, `expect_cross`, `expect_faces`, `expect_letter`; negative controls include lexical false-positive classes from `test_report.md` §10 (`هارون`, `سواء`, `ترى`, `لجى`, `وجيء`, `تراءت`). Fixture compile step runs in CI and in `scripts/build_* --check`.
- **Trace/explain:** `RuleResult` gains `trace: list[TraceEvent]` with `{stage, rule_id, token_idx, letter, predicate_results, matched, effects_applied, suppressed_by}`; CLI `--explain` and `TajweedEmbedder(..., trace=True)`; trace versioned alongside schema; golden trace snapshots for representative āyāt (e.g. 2:2, 2:62, 10:51, 11:41, 2:25, 1:1).
- **Versioning:** `schema` (DSL structural), `rule_set_version` (semantic), `layout_version` (vector), `profile_version` (profile schema), `hints_version` (pack hint schema / `normalization_version`). Published immutable; changes require version bump + migration notes; compiled artifact carries sha256; `scripts/build_rulepack.py --check` determinism.

#### 4.3.5 Profile / table example

```yaml
schema: tajweed-profile/1
profile_version: 2
id: warsh
layout: riwayat-extended-20
madd_policy:
  madd_munfasil: {counts: [6], default: 6}
  madd_muttasil: {counts: [6], default: 6}
  madd_badal:   {counts: [2, 4, 6], default: 2}
  madd_6:       {counts: [6], default: 6}
  madd_246:     {counts: [2, 4, 6], default: 2}
  silat:        {counts: [6], default: 6, scope: before_hamza}
features:
  two_hamza: {policy: warsh_ibdal_base, exceptions: ["ءَامَن"], two_word: ibdal_waw}
  badal:     {enabled: true, exceptions: ["ٱلْقُرْءَانُ", "يُؤَاخِذْكُمْ"]}
  naql:      {enabled: true}
  ibdal:     {sakin: warsh, moving_words: ["مُؤَذِّن", "مُؤَجَّلًا", "مُؤَلَّفَة", "يُؤَيِّد", "يُؤَلِّف", "يُؤَدِّه", "يُؤَاخِذ", "تَأْمَن"], exceptions: ["ٱلْمَأْوَىٰ", "مَأْوَىٰ", "فَأْوَوْا", "يُؤَاخِذْكُمْ"]}
  idgham:
    lam_ra: true
    dhal_ta: true
    fixed_positions:
      - {ayah: "68:1", rule: idghaam_ghunnah, event: 68_nun_waw, khulf: raw_base}
      - {ayah: "36:1", rule: idghaam_mutaqaribayn, event: 36_sin_waw}
  silat_mim: {mode: before_hamza, counts: [6]}
  imala:
    enabled: true
    kind: sughra
    word_rules: [{word: "هار", kind: taqlil}]
    muqattaat: {"10:1": {taqlil: [ر]}, "19:1": {taqlil: [ه, ي]}, "20:1": {taqlil: [ه]}}
    taqlil_word_rules: ["هدى", "الهوى", "الدنيا", "موسى", "عيسى", "يحيى", "بلى", "الهدى", "الأولى", "القرى", "النصارى", "يتامى", "سوى", "أعمى", "الكافرين"]
  lam_taghliz: {enabled: true, exceptions: ["سَيَصْلَىٰ", "فَصَالًا", "فَطَالَ"]}
  ra_tarqiq: {enabled: true, exceptions: ["إِبْرَاهِيم", "إِسْمَاعِيل", "إِسْحَاق", "مِدْرَار", "فِرَار", "ذِكْرًا", "سِتْرًا", "حِجْرًا", "أَمْرًا", "وِزْرًا", "صِهْرًا", "حِيرَان"], disputed_words: ["ذِكْرًا", "سِتْرًا", "حِجْرًا", "أَمْرًا", "وِزْرًا", "صِهْرًا"]}
  small_seen: {enabled: false}
tables:
  wasl_kasra_nouns: [ٱسم, ٱبن, ٱمرؤ, ٱمرأ, ٱثن, ٱيم]          # moved out of secondary_embedder constants
  wasl_damma_exceptions: [ٱمشو, ٱبنو, ٱقضو, ٱئتو]
  wasl_lam_verbs: [ٱلتق, ٱلتم]
  qalqalah_letters: [ق, ط, ب, ج, د]
  waqf_tarqeeq_raa_words: [يسر]
  ikhfa_letters: [ت, ث, ج, د, ذ, ر, ز, س, ش, ص, ض, ط, ظ, ف, ق, ك]
  idgham_ghunnah_letters: [ي, ن, م, و]
  idgham_no_ghunnah_letters: [ل, ر]
  heavy_letters: [ص, ض, ط, ق, ظ]
overlay_ops:                       # provenance kept per op; layered after profile usul
  - {sura: 2, ayah: 13, word: "وَلَآ", letter: 0, rule: hamza_ibdal, mode: set,
     metadata: {two_word_hamza: ibdal_waw}, source: "Q2 2:13", confidence: high}
optional_faces:
  - {sura: 2, ayah: 6, rule: two_hamza, default_face: ibdal_single,
     faces: [{name: ibdal_single, madd: 6, flags: {hamza_ibdal: 1, madd_6: 1}},
             {name: tashil, madd: 0, flags: {tas_heel: 1}}],
     confidence: high, source: "Q1 raw + QD1"}
conflicts: [...]
deferred_rules: [...]
```

Tables (CSV/JSON) are used wherever data is enumerable: letter trigger sets, madd counts, lexical word lists, fixed positions, exceptions, optional faces, overlay word/rule ops, qiraah/riwayah registry metadata. Tables participate in the same layered profile merge and schema validation.

### 4.4 Migration path from the current code (no production code now)

1. **Freeze v2 reference**: capture `hafs_golden` as done; add `v23-extended-snapshot` hashes for all 19 profiles (per-surah hashes) so v3 diffs are reviewable.
2. **Port legacy Hafs rules to DSL** mechanically from `rule_trees/*.json` (attributes → typed predicates; trees → ordered clauses with `span` scope) plus classifier post-processing rules (muqattaat cleanup, muttasil relabel, madd priority, tanwīn seat, trigger filter, Allāh madd, muqattaat natural madd) and marker rules; verify bit-identical v2 output via compile-and-run against golden.
3. **Port `RiwayahRuleEngine` branches** to DSL stages (madd, core, idghām, usul, faces, overlay ops), express profile `features` as typed profile tables and feature flags; express overlay `rule_ops`/`optional_faces` as data records validated against rule ids.
4. **Move hard-coded constants** (`secondary_embedder.py:58-86`, `engine.py:21-41`, classifier `MUQATTAAT_*`, `SIFAT` exceptions) into tables; parameterize secondary stop/start mechanics; unify sifat editor extras (Warsh rāʾ/lām taghlīẓ) as profile-driven contextual rules with the chain-vowel kernel.
5. **Unify Hafs onto the 34-rule extended layout** with Hafs profile (including Hafs-only entries: `sakt` four places, `optional_seen` small-seen, `imala` 11:41, `ishmam` 12:11, `tas_heel` 41:44, muqattaat `حيطهر` table as profile table, farq policy) and the H-01…H-16 fixes; run the v2-vs-v3 diff allowlist test.
6. **Backport Hafs fixes to v2** (86-dim) using the same rule definitions compiled for `hafs-legacy-1` (DSL supports layout-indexed rule names; v2 layout has no `sakt`/new rules — guard rules with `rule_in_layout` so H-09/H-10 v2 backport uses pause-code/`optional_seen`/`silent` fixes only); refresh golden/counts.
7. **Retire** `rules_gen/tajweed_classifier.py` trees from runtime and build; keep `rules_gen` only as an archive/regression comparator; delete dead 9 MB span JSON from packaging (replaced by DSL + hints).

---

## 5. Test obligations, acceptance criteria, risks

### 5.1 Unit-tester obligations

| Area | Obligation |
|---|---|
| Schema validation | Every rule/profile/overlay/curated op/hint document validates against the typed JSON Schema; unknown predicate/effect/metadata keys rejected; layout rule names validated per `layout_version`; compiled artifact hash stable. |
| Rule fixtures | Every rule has ≥1 positive and ≥1 negative fixture; fixture runner checks flags, haraka overrides, cross_stop/cross_start, restore maps, optional faces, metadata, letter identity where applicable; positive+negative per profile override layer; `_lex_key` false-positive class tests (`هارون`, `سواء`, `سوءا`, `سبلا`, `بلٰؤا`, `سترا`, `لجى`, `سجى`, `وجيء`, `تراءت`) and true-positive controls (Ibn Dhakwan 10:13 `جاءتهم`, 10:47 `جاء`, 3:184 `جاءو`, 4:62 `جاءوك`, 39:71 `جاءوها`, 19:43 `جاءنى`; Warsh 2:2 `هدى`, 11:41, 17:72, 9:109; 83:14 `ران`; Abu al-Harith/Duri Kisai qaf ishmam 11:77/29:33/39:69/89:23; Khalaf 7:143 `ترىٰنى`). |
| Stages/priority | Madd priority chain tests (`madd_6`/`muttasil`/`munfasil`/`badal`/`madd_2`), exclusive-group suppression trace, cross-stage overwrite rules, layer ordering base→qiraah→riwayah→tariq/overlay, `set`/`clear`/`override_haraka` semantics, deterministic face dedupe. |
| Trace/explain | Trace schema tests; per-event predicate evaluation matches; suppressed conflicts recorded; golden trace snapshots for representative āyāt; CLI `--explain` output snapshot. |
| Hafs fixes (v3 and v2 backport) | One regression per H-01…H-16 with locators (2:62 24 words; 2:86 13; 10:51 11; 2:37/11:42 `ۥ` madd_2; 10:51 `ۦ` madd_munfasil vs 2:80; 1:2/1:6 `hamzat_wasl` primary; 11:42/24:28/12:81/77:48/89:28 start r light; 38:42 heavy; 2:86 silent waw no madd_2; 11:41 carrier/meta; 2:245/7:69 small-seen; 18:1/36:52/69:28/75:27/83:14 sakt; 2:25 ghunnah_tafkheem; 1:1 Allāh madd extended). |
| Normalizer/hints | Raw→canonical idempotence, charset audit, hint index alignment to filtered letters, tatweel/marker/`ۜ` stripping, two-hamza encodings, `small_seen` hints, naql/ibdal/imala/taqlil hints, cross-ayah hint carryover. |
| Sifat | Base editor cases (3:16, 2:20, 2:40/77:48/24:28 primary heavy, sākin chain incl. 12:21/2:61 `مصر`, 34:12 `القطر`, 89:4 `يسر`), start-variant re-eval, Warsh rāʾ tarqīq exceptions, lām taghlīẓ cases, istiʿlāʾ bit only mutable. |
| Secondary | All 9 stop + 2 start mechanics; cross maps; restore maps; `madd_246` only in stop; stop un-silencing for `ا/ى/ي` (and `ٰ`); silat-mīm stops; naql stop/start; idghām kabīr restore; Hafs-compat `realize()`; start-variant re-eval. |
| Optionals/faces | Face schema valid flags only, target letter per rule, default face flags match base flags, text skeleton equal to effective word, no duplicate `(idx, rule)`, provenance source present; Qunbul small_seen sin/sad; Warsh 2:6; Hisham 2:6/3:75; Qalun silat; Khallad sakt. |
| Lexical/overlay ops | Word-op old/new token validation, `start_token` ranges, delete-token occurrence, mapping `base_token_to_effective`, `overlay rule_ops` targets, effective-ayah text cleanliness (no markers/tatweel/آ), determinism. |
| Properties/invariants | Flags only on valid rule names; one-hot letter/haraka; pause bits ∈{0,1}; row shapes = `embedding_dim`; `realize()` length-preserving; `extend_segment` offsets; rule triggers consistency (qalqalah only on ق ط ب ج د, madd flags only on carriers, hamzat_wasl only on ٱ, silent only on silent seats, etc.). |

### 5.2 System-tester obligations

| Check | Obligation / expected |
|---|---|
| Full corpus sweep | All 20 profiles × 114 suras: 124,608 āyāt / ~6.8M vectors, zero errors, finite vectors, words coverage, `realize` spot checks; runtime budget recorded. |
| v2 golden (Hafs legacy) | After backport: refresh `test/golden/hafs_golden.{json,npz}` intentionally; verify against a reviewed change list (H-01…H-16 only); all legacy tests updated; `test_quran_data_rules` refreshed; zero unexplained hash changes. |
| **v3-vs-v2 Hafs diff allowlist** | Enumerate every differing vector/token between v2-after-backport and v3 Hafs; each diff must cite a rule id/defect ID (H-xx or layout scope change such as flag extent D1, carrier model H-12, sakt bit H-10); fail on any unlisted diff. |
| v3-vs-v2.3 extended diff | Same allowlist per non-Hafs profile for intended fixes (E-01 Allāh madd, E-02 ghunnah_tafkheem, E-03 flag scope, farq H-07). |
| Emitted-rule audit | For each profile, emitted rule set (primary + stop/start secondary) exactly equals `supported_rules`; profile confidence/citations cover exactly the same set; no stale overclaim. |
| Anti-cosmetic 20×20 | All 20 profiles pairwise distinct vector signatures; no profile equals Hafs; non-Hafs differ from Hafs on rule slices as expected. |
| Cross-āyah checks | `silent` 695 targets (incl. 4 dagger-alif `طُوَىٰ` 79:16 overlays, and Hafs 36 targets after fix); madd munfaṣil across āyāt; idghām crosses; `next_cross_start` propagation; no stop-side cross leak. |
| Optional-face audit | Full sweep: 0 invalid flags, 0 duplicates, 0 default-not-base, 0 text-skeleton mismatches, all source/confidence present. |
| Lexical audit | 0 false-class imala/taqlil vectors; positives intact; `تراءت` (8:48) deferred in all profiles. |
| Determinism/size/offline | `build_hafs_packs --check`, `build_riwayat_packs --check`, `build_riwayat_overlays --check`, new `build_rulepack --check` all deterministic; packaged size < 25 MB (and no 9 MB spans duplicated per riwayah); constructor no network/subprocess/writes; `data_dir` override read-only test for all 20. |
| API/CLI | `available_riwayat()` 20 order; alias/Arabic resolution incl. ambiguous `khalaf`/qira'ah IDs; `madd_count` validation; `optional_faces(riwayah, sura, ayah)`; `--riwayah`, `--list-riwayat`, `--explain`, `--sura` required handling; `riwayah_info` fields; wording honesty (8 full + 12 overlay; no "20 full texts"). |
| Secondary matrix | S-series high gates per rule (naql, idghām kabīr restore, silat mīm stop, start rāʾ, stop un-silence `ا/ى/ي/ٰ`, stop hamza/vowel restore), including start-variant re-eval for all 20 (now Hafs too). |
| Provenance/fixtures CI | Every rule has citations/confidence/review status and positive+negative fixtures; fixture results match expected per profile; schema versions embedded in outputs; trace tests. |
| Regression guardrails | Existing 320 tests: those asserting frozen Hafs defects are rewritten to fix-assertions (not deleted); 46 independent acceptance tests adapted to v3 semantics with documented changes. |

### 5.3 Acceptance criteria (proposed)

- **AC-1 (unified engine):** one rule interpreter executes the same rule-set JSON for all 20 riwayat on `riwayat-extended-20`; no `if riwayat == …` or rule-specific branches in engine code (grep-audited); riwayah differences are data (profiles/tables/hints/overlays).
- **AC-2 (formal rules):** all 34 rules + secondary effects + profile rules are declared in versioned DSL YAML/JSON validating against schema; every rule has ≥1 citation, confidence, review status, ≥1 positive and ≥1 negative fixture; `build_rulepack --check` deterministic.
- **AC-3 (Hafs v3 clean):** H-01…H-16 verified by named tests with locators; no legacy defect remains; v3 Hafs uses 97-dim/34-rule layout with `sakt`/small-seen/madd per H-09/H-10/H-07.
- **AC-4 (v2 backport):** v2.x keeps 86-dim/23-rule layout; backported H-01…H-05 (+H-09/H-10 pause-code/H-14/H-16 expressible subset) verified; golden refreshed with a written change manifest; all other legacy outputs unchanged.
- **AC-5 (v3-vs-v2 diff):** allowlist test passes with zero unlisted differences; v3-vs-v2.3 extended allowlist passes.
- **AC-6 (corpus):** full 20×114 sweep zero errors; emitted-rule audit exact; anti-cosmetic 20×20; cross-āyah 695/695 silent; optional-face audit zero mismatches; lexical audit zero false positives.
- **AC-7 (trace/explain):** trace schema versioned and golden-snapshotted; CLI `--explain` reproduces expected effects for representative fixtures.
- **AC-8 (data/provenance):** every profile/overlay/curated op has source/confidence; conflicts recorded; legal/scholarly review status fields present (not silently marked reviewed); offline read-only; size budget.
- **AC-9 (compat):** public API additions backward-compatible; removed/changed v2 Hafs outputs documented in a migration table (old vs new behavior per H-xx); CLI/`madd_count`/aliases/mapping helpers unchanged or superset.

### 5.4 Risks and open questions

| # | Risk / question | Owner / decision needed |
|---:|---|---|
| R-1 | **Hafs 11:41 imāla contract** (H-06): keep imāla + clean carrier vs adopt report's heavy-r/fatḥ; carrier model for `ىٰ` (H-12) affects corpus-wide tokens. | Architect + scholarly review; explicit versioned contract. |
| R-2 | **Flag extent** (D1): v3 `source` vs `span`; impacts every idghām/ikhfāʾ/iqlāb vector and v2/v3 comparison; decide migration + whether Hafs v3 changes scope. | Architect; document as layout semantic v3. |
| R-3 | **`ghunnah_tafkheem` canonical definition** (D2/H-11): heavy-ikhfāʾ only vs also shadda-before-heavy; affects 19 extended profiles and Hafs if changed. | Tajweed review; prefer classical heavy-ikhfāʾ + explicit optional second trigger. |
| R-4 | **Madd farq / before-waṣl counts** (H-07): model `madd_6` farq for all 20? update `madd_policy`; `farq` at 10:51 and other farq words; document numeric-count policy (flags vs metadata). | Product/tajweed + architect. |
| R-5 | **Small-seen reading** (H-09): letter `س` replacement vs `ص` + optional face; consistency with 52:37; Qunbul sin/sad overlay faces; Qalaf ishmām etc. | Tajweed/data owner. |
| R-6 | **Sakt model** (H-10): four places + 69:28 hāʾ al-sakt; whether sakt blocks idghām (research §2.15); pause-code alignment; 2:245/7:69 must not be sakt. | Architect + tajweed. |
| R-7 | **Sifat/carrier kernel boundary**: how much of chain-vowel rāʾ logic and Warsh rāʾ tarqīq/lām taghlīẓ should be DSL rules vs parameterized kernel (needs `wasl_embeddings` tie-break). | Architect. |
| R-8 | **DSL engine performance/determinism**: interpreted predicates vs compiled Python; predicate indexing by `(stage, letter)`; trace overhead; corpus sweep time (~350 s already in independent test); caching across āyāt. | Developer + system tester. |
| R-9 | **Schema evolution & rule id stability**: trace/fixtures/reviews reference rule ids; changing ids breaks provenance; need deprecation policy and compiled-hash pinning. | Architect. |
| R-10 | **Data licensing/legal**: Quranpedia/KFGQPC/QD1 redistribution open (`known-issues.md` §5); v3 rule data derives from same sources; scholarly review not complete. | Product/legal. |
| R-11 | **Conflicts in sources** (Susi 11:41, Qunbul ṣirāṭ, Warsh 68:1, Duri 39:7, Ibn Dhakwan 9:109, Hisham/Ibn Dhakwan counts, Abu Jaʿfar 6,217 vs 6,214, `تراءت`, 90:7): DSL must encode conflicts/optional faces rather than resolve silently; review statuses must be honest. | Scholarly review; data owner. |
| R-12 | **Overlay quality**: 12 overlays are not full texts; `_catalog_match_quality` heuristic and Tier B auto ops may contain errors; migrating to explicit locators is part of v3 work; cannot overclaim farsh parity. | Data owner; architectural honesty in README. |
| R-13 | **Backport scope**: which fixes are safe for v2 86-dim (all H-01…H-05 + H-09/H-10 pause-code/H-14/H-16; H-06/H-12/H-07/H-11 need decisions; `sakt` bit v3-only); v2 version number (2.4.0 vs 2.3.1); golden refresh review. | Product/architect. |
| R-14 | **Uncommitted working tree**: CLI changes + `labels_ar.py` + KI-01 patch are uncommitted; v3 branch/commit strategy must land/commit or preserve them first (do not lose them); baseline for diffing must be the committed v2.3.0 or a tagged snapshot. | Repo owner. |
| R-15 | **Test runtime/volume**: full 20×114 sweep ~350 s; adding trace/fixtures/DSL compile could slow CI; need bounded corpus fixtures + optional full-sweep job. | System tester. |
| R-16 | **Documentation/migration consumers**: downstream code expects 86-dim Hafs and 97-dim non-Hafs; v3 Hafs changes dimension to 97 and semantics — need migration guide, versioned layout ids (`hafs-v2-86`, `riwayat-v3-97`), and deprecated aliases. | Architect/product. |

---

## Appendix A — Key file/line quick reference

| Topic | Location |
|---|---|
| Legacy constructor/init | `src/tajweed_embeddings/embedder/tajweed_embedder.py:56-226` |
| Legacy tokenizer/embedding | `tajweed_embedder.py:857-1153` (words 878-903; markers 973-981, 1059-1063; sifat 1085-1092; pauses 1094-1111; secondary 1121-1142) |
| Legacy rule spans/cross maps/fallback | `embedder/tajweed_rules_embedder.py:134-260` |
| Legacy classifier | `src/tajweed_embeddings/rules_gen/tajweed_classifier.py` (attributes 109-396; exemplars 399-477; allah 489-535; muqattaat 538-559; post-proc 562-839) |
| Legacy trees | `rules_gen/rule_trees/*.start.json` / `*.end.json`; `rules_gen/tree.py:1-42` |
| Sifat base | `embedder/sifat_editor.py:20-150` |
| Secondary base | `embedder/secondary_embedder.py:58-86, 178-518` |
| Container | `embedder/embedding.py:9-135` |
| Layouts | `riwayat/layout.py:7-115` |
| Extended engine | `riwayat/engine.py` (constants 21-41; keys 44-153; token/parse 156-326; apply 456-2108; provider 2111-2158) |
| Extended secondary | `riwayat/secondary.py:22-206` |
| Extended sifat | `riwayat/sifat.py:31-239` |
| Normalizer/hints | `riwayat/normalize.py` (canonical 25-33; raw word 159-742; raw ayah 860-1140; pack 1142-1259; QD1 1261-1356) |
| Data loaders/overlay store | `riwayat/data.py` (load_hafs 112-171; info 234-320; PackStore 322-421; cleanup 424-534; OverlayStore 537-701; manifest 731-814) |
| Registry | `riwayat/registry.py:17-38, 659-738` |
| Profiles/overlays/curated ops | `data/riwayat/profiles.json`, `data/riwayat/overlays/*.json`, `data/riwayat/curated_ops.json` |
| Golden | `test/golden/hafs_golden.{json,npz}`; `test/test_hafs_golden.py:27-82` |
| Rule counts | `test/test_quran_data_rules.py:16-98` |
| Frozen-defect characterization | `test/test_riwayat_hafs_review_fixes.py:148-198`; `test/test_riwayat_independent_acceptance.py:1787+` |
| Docs register | `docs/riwayat/hafs-defect-review.md`, `known-issues.md`, `architecture.md:150-260`, `research.md:109-196, 642-676, 1086-1102`, `implementation-report.md`, `test-report.md` §11 |

## Appendix B — Evidence probes used in this research (read-only)

All probes were run with `PYTHONPATH=src .venv/bin/python` against the working tree (no files modified):
- `TajweedEmbedder()` vs `TajweedEmbedder("warsh"/"hisham"/"susi")` on 1:1, 2:2, 2:4, 2:8, 2:25, 2:62, 2:86, 2:245, 2:256, 7:69, 10:51, 11:41, 11:42, 12:11, 18:1, 25:69, 36:52, 41:44, 52:37, 69:28, 75:27, 79:16, 83:14.
- Corpus counts from `data/quran.json`: `ٱ` 13,819 (220 āyah-initial), `أُو۟لَٰٓئِكَ` 204 in 187 āyāt, `و۟` 255, tatweel `ـ` 812, marker counts listed in §1.1.
- Rule-count and per-rule `supported_rules` mapping computed from `data/tajweed.rules.json`, `data/riwayat/profiles.json`, and pack hints.
