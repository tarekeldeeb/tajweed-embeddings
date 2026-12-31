# Independent Test Report — Riwayat v2.3.0

- **Role:** independent verification tester (not the developer)
- **Date:** 2026-12-31
- **Tree:** `/Users/tarek/repo/tajweed-embeddings`, branch `main`, uncommitted v2.3.0 working tree
- **Scope verified against:** `docs/riwayat/research.md`, `docs/riwayat/architecture.md`, and the orchestrator-approved 20-riwayah scope. Developer claims in `docs/riwayat/implementation-report.md` were treated as claims only and re-tested independently.
- **Constraints observed:** no production code, data packs/overlays/profiles/manifest, existing tests, README/ROADMAP, implementation report, research, architecture, or archive files were modified. Only `test/test_riwayat_independent_acceptance.py` and this report were added. No git commits were made.
- **Environment:** `.venv/bin/python` (Python 3.14), `.venv/bin/pytest`, offline only; no network, no subprocess helper at runtime. `/tmp/tj_probe` and `/tmp/tj_qiraatds` were used only as read-only provenance spot-check inputs.

## 1. Verdict

**FAIL — not ready to ship.**

The registry, layouts, packaging, provenance, offline/read-only behavior, Hafs golden compatibility, deterministic rebuilds, data integrity, 20×20 differentiation, most M-series rule fixtures, and most secondary stop/start gates are genuinely implemented and pass independent checks. However, multiple **High/core** gates fail on real corpus vectors and metadata:

- tanwīn-on-seat handling is systematically wrong for Warsh/Qalun full packs (3,092 / 3,078 vectors) and for all 12 overlays at 18:1 (M7/I-08);
- muqattaat detection misses initial `أ` in 13 Qalun/Warsh surahs, misses 42:2 for Shubah + all 12 overlays, and swallows `ما` in merged 20:1 for six full packs (M18/M29/I-08);
- Susi general idghām kabīr misclassifies nūn→lām/rā at 4:115 and 22:39 and restores the wrong stop vowel (M8);
- long-ā `ي` carrier hints are misplaced onto consonants in Susi/Warsh (I-08);
- `supported_rules` claims rules never emitted and omits emitted rules; README/ROADMAP still contain stale self-bootstrap/Tanzil/QUL claims (A-14/D-11/P-02/P-06);
- optional faces have wrong target indices, invalid flag names, and base/default mismatches (A-09/I-13);
- Hisham 9:109, Ibn Dhakwan 10:13, 27:36 second-word yāʾ for Abu Ja'far/Hamza/Ya'qub, and Ya'qub 72:4 false-positive hāʾ ḍamma fail (M26/M30/S-12).

A developer test suite of 260 tests is green, but it contains tautological/weak assertions and does not exercise these cases. The new independent module adds 26 tests: 11 pass and 15 are strict xfails encoding confirmed defects. Fixing the defects should turn those xfails into XPASS (and then into passed tests).

## 2. Commands and recorded results

| Command | Result | Time |
|---|---|---|
| `.venv/bin/pytest -q` (developer suite before adding the independent module) | **260 passed** | 35.98 s |
| `.venv/bin/pytest -q` (final tree including independent module) | **271 passed, 15 xfailed** (286 collected) | 51.10 s (52.08 s wall) |
| `.venv/bin/pytest -q test/test_hafs_golden.py` | **4 passed** | 4.76 s |
| `.venv/bin/pytest --collect-only -q` on the 13 legacy test files (excluding new riwayat/golden/CLI/module files) | **184 tests collected**, unchanged | 0.04 s |
| `.venv/bin/python scripts/verify_riwayat_packs.py` | **OK** — new packaged data 6.84 MB; total 17.66 MB | 3.27 s |
| `.venv/bin/python scripts/build_hafs_packs.py --check` | **RC 0** — deterministic rebuild matches | 0.74 s |
| `.venv/bin/python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check` | **RC 0** — deterministic rebuild matches | 13.83 s |
| `.venv/bin/python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check` | **RC 0** — deterministic rebuild matches | 2.88 s |
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py` | **11 passed, 15 xfailed** | 15.01 s |
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail --tb=line` | **15 failed, 11 passed** — all 15 fail on their intended assertion, no TypeError/errors | 14.4 s |
| Independent full sweep: 20 riwayat × 114 suras (read-only probe) | **2,280 sura embeddings, 6,803,145 vectors, 0 exceptions**; 13.62–17.32 s per riwayah; 321.1 s total | — |
| Independent package-data size check | new files: 27 files, 6,844,478 bytes (6.53 MiB); all data: 31 files, 17,658,878 bytes (16.84 MiB); within 8 MB/25 MB budgets | — |
| CLI checks (`--list-riwayat`, `--riwayah warsh/khalaf_an_hamza`, invalid/ambiguous values, `--help`) | 20 list rows with required columns; valid runs success; invalid/ambiguous exit 2; help documents flags | — |

### 2.1 Key metrics

- **20 selectable riwayat** in the required order; **10 qira'at**, 2 riwayat each; **8 full** (`hafs`, `shubah`, `warsh`, `qalun`, `bazzi`, `qunbul`, `duri_abu_amr`, `susi`) and **12 overlay**.
- **Layouts:** `hafs-legacy-1` 86 dims / 23 rules; `riwayat-extended-20` 97 dims / 34 rules in exact specified order (legacy 23 + 10 + `ha_kinaya_damma`). Hafs golden arrays/slices/full-corpus hashes pass; 184 legacy tests unchanged and green.
- **Data:** manifest 20 entries (8 full packs + 12 overlays) with validated hashes; full-pack counts 6236 (Hafs/Shubah), 6214 (Warsh/Qalun), 6220 (Bazzi/Qunbul), 6218 (Duri/Susi observed); overlay effective text and `word_ops`/`rule_ops` targets validated; all 12 overlays differ from Hafs; NOTICE/sources attribution present; no raw downloads or `thetenqiraaat` data committed; QD1 snapshot hashes matched the read-only `/tmp/tj_qiraatds` spot check; Q2 stats 3,456 āyāt / 111 suras / 116,919 mentions and missing suras 95/103/113 recorded, Q2 not bundled.
- **20×20 anti-cosmetic:** 20 distinct full signatures over 37 independent fixture and non-fixture refs; 19 distinct vector signatures because Ishaq/Idris share base vectors, but their optional khulf faces differ at 7:138, 8:59, 22:39 and 24:57 (accepted per §5.6.4). Every non-Hafs differs from Hafs; Hafs is unique.
- **Invariants sweep:** zero exceptions; vector shapes/one-hot/haraka/pause/sifat/rules binary; word coverage and vector counts match `get_text`; no pause6 on non-Hafs; no optional_seen in primary extended vectors; metadata/face indices in range; optional-face target/flag defects are separately enumerated below. The sweep's raw `imala_noncarrier` counter also counts intentional muqattaat-letter imala; true carrier-placement defects are quantified in DEF-04.
- **Offline/read-only:** all 20 construct and embed samples from a copied temp data directory with all files/directories chmod 555/444 and `socket.socket`/`subprocess.run` patched to raise; zero network/subprocess calls and no writes; two constructions produce identical vectors; text matches package.
- **Determinism:** all three build scripts report deterministic rebuild equality against the committed packs/overlays.

## 3. Acceptance matrix

Legend: **PASS** = independently verified; **FAIL** = a required behavior fails; **GAP** = partial implementation or metadata gap; **DEFERRED** = explicitly documented and not claimed as implemented (honest deferral). A `*` means the listed fixture subset passes but a general/carrier or metadata defect is recorded elsewhere.

### 3.1 A-series (API / registry / metadata / layout)

| ID | Status | Evidence / note |
|---|---|---|
| A-01 | PASS | Default Hafs: `.riwayah=="hafs"`, `.qiraah=="asim"`, 86 dims, 41/13/3/6, 23 sorted rules, exact legacy layout, `hafs-legacy-1`; golden passes. |
| A-02 | FAIL | All 20 IDs, normalization, Arabic names (except plain `دوري`), aliases, ambiguity errors and `duri`→`duri_abu_amr` work; plain Arabic `دوري` raises `UnknownRiwayahError` instead of resolving (registry.py:479–486; DEF-12). |
| A-03 | PASS | `UnknownRiwayahError(ValueError)` lists all 20 IDs; ambiguous `khalaf`/qira'ah IDs raise `AmbiguousRiwayahError` listing alternatives; no silent fallback to Hafs. |
| A-04 | PASS | Exactly 20 IDs in §1.3 order; `QIRAAT_REGISTRY` 10 entries × 2; registry required fields present for all 20; support-level counts 8/12. |
| A-05 | PASS | `riwayah_info` has all required fields, citations, confidence, madd policy, optional_faces, profile/layout versions, hashes, overlay limitations/numbering/classical counts. |
| A-06 | PASS | Legacy/extended layout constants, rule order, dims and per-instance layout versions verified. |
| A-07 | PASS | `--list-riwayat` 20 rows; warsh/Khalaf an Hamza CLI runs; invalid/ambiguous exit 2; existing CLI tests pass. |
| A-08 | PASS | All 20 madd-policy tables match §1.4 (including Hamza 6/6, Kisa'i/Khalaf 4/4, Abu Ja'far/Ya'qub 2/4, silat values); `madd_count` validates membership. |
| A-09 | FAIL | Optional faces API/schema exists and no face is asserted mandatory, but Qunbul/Qalun/Susi/Khalaf/Duri/Hisham entries have wrong target indices, invalid `small_seen` flag names, or base/default mismatches (DEF-06). |
| A-10 | PASS | Additive embedding attributes and `extend_segment` offsetting verified. |
| A-11 | PASS | `rule_metadata` keys/indices valid; Hafs returns empty metadata; sakt/ikhfa/idgham/imala/ha-kinaya metadata present where applicable. |
| A-12 | PASS | Overlays use Hafs numbering/effective text, identity mapping, classical counts/school metadata, and reported coverage; no invented Shami/Basri maps. |
| A-13 | PASS | Public exports, `__version__=="2.3.0"`, layout helpers and registry exports verified. |
| A-14 | FAIL | `supported_rules` lists rules never emitted and omits emitted rules for multiple profiles; README also claims rules are "not overclaimed" (DEF-05, DEF-11). |
| A-15 | PASS | Independent read-only temp data_dir + blocked socket/subprocess test passed for all 20, deterministic, no writes/network. |
| A-16 | PASS | `--list-riwayat` distinguishes full/overlay; help documents `--riwayah`; invalid values exit 2 with message. |

### 3.2 D-series (data integrity / provenance)

| ID | Status | Evidence / note |
|---|---|---|
| D-01 | PASS | Manifest 20 entries, full/overlay hashes, source/license/counters/normalization/profile versions all present and matching files. |
| D-02 | PASS | Offline/read-only/data_dir test passed; no subprocess/network/writes. |
| D-03 | PASS | Full-pack counts, 114 surahs, contiguous numbering, basmala flags and key verses verified; Duri/Susi 1:1 unmapped as recorded. |
| D-04 | PASS | Hafs plain hashes, compressed hashes, `wasl-4`, counts and golden remain unchanged. |
| D-05 | PASS | All 12 overlays: word_ops old_tokens match exact base, rule_ops targets valid, effective text clean/canonical, markers stripped, each overlay differs from Hafs. Minor face-target issues are D-13/I-13. |
| D-06 | PASS | Full-pack many-to-many mapping audited (78/78/79/79/72/72/0 merged groups), contiguous coverage, no bad refs; helper mappings consistent; conflicts recorded. |
| D-07 | PASS | New 6.53 MiB / total 16.84 MiB (decimal 6.84/17.66 MB) within 8/25 MB budgets; compressed packs used. |
| D-08 | PASS | Every supported_rules entry has citation(s) and confidence and cited IDs resolve; sources/NOTICE attribution, version, license and modification notes present; no unlicensed data. (Accuracy of rule lists is A-14/P-02.) |
| D-09 | PASS | Canonical charset audit zero unknown codepoints; raw normalized samples committed and key verses present. Semantic carrier bug is I-08/DEF-04. |
| D-10 | PASS | All 20 profiles have required metadata/features/madd policy/confidence/citations/limitations/deferred rules/overlay fields; overlay support/numbering/Hafs declarations correct. |
| D-11 | FAIL | Coverage arithmetic reconciles (`auto + curated + materialized = len(word_ops)`; IW/IJ materialized fields are present), deferred/full-farsh limitations are recorded, but `supported_rules` does not match implemented features (DEF-05). |
| D-12 | PASS | Q2 version/hash/stats/missing suras recorded; Q2 not bundled; QD1 hash spot-check matched; Q2 citations carry confidence/source. |
| D-13 | FAIL | Effective text round-trip and canonical charset pass, but optional faces do not always correspond to real target indices/rules (DEF-06). |

### 3.3 I-series (corpus invariants)

| ID | Status | Evidence / note |
|---|---|---|
| I-01 | PASS | Every vector shape `(embedding_dim,)`, finite. |
| I-02 | PASS | Letter slice exactly one-hot. |
| I-03 | PASS | Haraka slice binary and at most one 1.0 (semantic tanwīn placement defect is DEF-01/I-08). |
| I-04 | PASS | Pause bits binary 0..7; no non-Hafs pause6. |
| I-05 | PASS | Sifat binary; contextual Warsh rāʾ/lām and other profiles verified on targeted and sweep refs. |
| I-06 | PASS | Rules binary, stable names/indices; `rule_to_index` consistent. |
| I-07 | PASS | Vector count matches filtered canonical letter count of effective/get_text text; no vectors for diacritics/pause markers. |
| I-08 | FAIL | Tanwīn flags/madd on silent seats; carrier hints misplaced on consonants in Susi/Warsh; muqattaat `madd_6` on ordinary `ما`; Susi nūn→lām/rā misclassification (DEF-01/02/03/04). |
| I-09 | PASS | Words contiguous/non-overlapping/cover; `word_index_of` and `extend_segment` verified; `realize` length-preserving. |
| I-10 | PASS | Determinism/offline/read-only/no network/no subprocess verified. |
| I-11 | PASS | Base-letter round-trip passes for non-Hafs; Hafs legacy round-trip differs only in frozen small-yeh glyph aliasing (`ۧ`→`ۦ`) and tatweel, ignored as legacy-compatible. |
| I-12 | PASS | 20 distinct full signatures; 19 distinct vector signatures with Ishaq/Idris distinguished by differing khulf faces (7:138, 8:59, 22:39, 24:57); every non-Hafs differs from Hafs. |
| I-13 | FAIL | Invalid face flag `small_seen` (52 sweep occurrences), wrong face target indices, and base/default mismatches (DEF-06). |
| I-14 | PASS | Mappings/manifest/numbering consistent; no out-of-range/empty refs; local numbering valid; Duri/Susi 1:1 recorded. |
| I-15 | PASS | No audio dependency; metadata optional fields degrade; all 20 construct/embed samples without full text. |

### 3.4 M-series (rule × riwayah vectors)

| ID | Status | Evidence / note |
|---|---|---|
| M1 | PASS | Warsh 2:9 `madd_badal`+`madd_2`; others negative; 2:185 exception; 1:1 negative. |
| M2 | PASS | Munfasil/muttasil flags and policies for all 20; 2:5/2:13 cross negatives; Warsh stop reverts to `madd_2`. |
| M3 | PASS | Silat mīm groups 1:7/2:6/2:216; Qalun optional faces; Warsh 2:6 munfasil; 2:216 negative. |
| M4 | PASS | Warsh 23:1 naql flags/harakat/6-letter count; all others negative; stop/start clears. |
| M5 | PASS | Warsh/Susi/Abu Ja'far 2:3/2:14/7:44/16:33 ibdāl and 79:41 exception/general; negatives verified. |
| M6 | PASS* | Two-hamza 2:6/41:44 splits, Warsh ibdāl, Hisham idkhal, 2:13 two-word hamza table all verified; optional-face target metadata issues are recorded under A-09/I-13. |
| M7 | FAIL | 75:27/83:14/36:52, no four-place sakt, Hafs pause6 at 75:27/83:14, and 83:14 imala/idghām pass; 18:1 ikhfāʾ is attached to silent seat alif for Warsh/Qalun and all 12 overlays instead of `ج` (DEF-01). |
| M8 | FAIL | Susi 1:3→1:4, 2:77, 2:2, 2:185 work and Duri is negative; nūn→lām/rā sources at 4:115 and 22:39 get `idghaam_no_ghunnah` instead of `idghaam_kabeer` and stop restores sukūn rather than fatḥa (DEF-03). |
| M9 | PASS* | Listed 11:41, 2:2, 114:1, 17:72, 83:14, 33:53 and 2:24/7:44/9:109 reader splits verified; general carrier-placement bug is DEF-04/I-08. |
| M10 | PASS | Warsh rāʾ tarqīq/tafkhīm, lām taghlīz positives/negatives, 108:2, 52:37 ṣād; non-Warsh negative; Khalaf/Hamza 52:37 ishmam behavior verified. |
| M11 | PASS* | 3:75/4:115/25:69/39:7/24:52/7:111/20:75/99:7/90:7 forms and rawi splits match research groups; Duri 39:7 base/default face mismatch is recorded under I-13/DEF-06. |
| M12 | PASS | 3:81 dhāl→tā, 68:1 nūn, 67:3 lām→tā+imala, 36:1 sīn→wāw+imala, 2:125 dhāl→jīm sets verified. |
| M13 | PASS | 1:4 mālik/malik groups, 2:125 khāʾ/فatha and Ibrāhām splits, numbering counts verified. |
| M14 | PASS | 184 legacy tests unchanged, golden pass, Hafs plain/hash/version unchanged. |
| M15 | PASS | Policies and carrier flags for Hamza/Kisa'i/Abu Ja'far/Ya'qub/Khalaf verified; negatives. |
| M16 | PASS | Abu Ja'far silat mīm 2 at 1:7/2:6, negative 2:216; others negative/other. |
| M17 | PASS | Abu Ja'far ikhfāʾ khāʾ/ghayn positives 10:15/11:103/20:101; exceptions 4:135/17:51/5:3; all others negative. |
| M18 | GAP | Listed six muqattaat (2:1/10:1/19:1/20:1/36:1/68:1) sakt+madd6 and negatives pass across Abu Ja'far; 42:2 `عسق` gets no sakt for Abu Ja'far and no madd6 for Shubah/overlays (DEF-02). |
| M19 | PASS | Sākin-hamza ibdāl 2:3/2:14/7:44/16:33, exceptions 2:33/54:28, negatives. |
| M20 | PASS | Abu Ja'far rawi splits 24:52/39:7/7:111/20:75/3:91/4:18 verified. |
| M21 | PASS* | Khalaf/Khallad sakt positions/kinds (2:6, 10:50, 10:51, 12:51), no four-place sakt, Khallad al/shay optional verified; catalog sakt face target bug is DEF-06. |
| M22 | PASS | Khalaf no-ghunnah before wāw/yāʾ at 2:125/3:75/41:44/14:19; all other profiles ghunnah; negatives. |
| M23 | PASS* | Listed carrier/imala reader splits and muqattaat table core verified; general long-ā `ي` carrier defect is DEF-04/I-08; 20:1/42:2/initial-أ muqattaat issues are DEF-02/M29. |
| M24 | PASS | Kisa'i 10:50 deletion, 7:44 نَعِمْ, 2:85/2:231/25:68 Abu Harith lām→dhāl vs Duri izhar, 2:24/2:34/7:44/9:109 Duri-only imala, 52:37 ṣād+tafkhīm, 67:3/83:14 idghām+imala, 2:6/41:44 taḥqīq, 68:1 idghām verified. |
| M25 | PASS | Ishaq/Idris 1:4 mālik, imala core, 52:37 ṣād, taḥqīq, idghām, 67:3 izhar+imala, 3:75 ṣilah, 7:138/8:59/22:39/24:57 khulf face differences, Idris sakt route metadata verified. |
| M26 | FAIL | 1:7/2:6/2:13/75:27/3:81/68:1/83:14/ha kinaya/hā damma/2:185/5:53/90:7/43:68 pass; 27:36 second word lacks proven yāʾ/idgham for Ya'qub both (DEF-08), 72:4 `سَفِيهُنَا` false-positive hāʾ ḍamma under Ruways (DEF-09), and only `ba_ba` whitelist events are implemented while profile `nun_nun`/`ta_ta`/`kaf_kaf` entries are ignored (DEF-10). |
| M27 | DEFERRED | Waqf-on-hamza explicitly deferred in profiles/limitations; not claimed as implemented. |
| M28 | PASS* | `basmala_policy`/`juncture_mode` metadata matches C10 groups for all 20; minor gap: 8→9 three faces not explicitly enumerated in metadata (DEF-13). |
| M29 | FAIL | Core imala table, Abu Ja'far sakt on listed six, and Hafs legacy `حيطهر` exclusion pass; muqattaat detection fails Qalun/Warsh initial `أ` (13 suras), 42:2 (Shubah+overlays), and 20:1 spurious `ما` (6 full packs) — DEF-02. |
| M30 | FAIL | Most farsh splits (2:184/185, 3:91, 4:18, 5:53, 7:138, 8:59, 9:109, 22:39, 24:57, 25:69, 33:53, 90:7, 99:7, 114:1) verified; Hisham 9:109 base/default face mismatch (DEF-06), Ibn Dhakwan 10:13 imala missing (DEF-07), and 90:7 QD1-vs-research/Abu Ja'far bāʾ shadda conflict is undocumented (DEF-13). |

### 3.5 S-series (secondary waqf/ibtidāʾ)

| ID | Status | Evidence / note |
|---|---|---|
| S-01 | PASS | Warsh 2:13 stop on `كما` removes `madd_munfasil`, uses `madd_2`. |
| S-02 | PASS | Warsh 23:1 stop restores d sukūn/no naql; start restores أ fatha/no naql/silent. |
| S-03 | PASS | Susi 1:3→1:4 and 2:77 stop/start restore source haraka and clear target shadda; Duri negative. (Other Susi nūn→lām/rā sources fail under M8/DEF-03.) |
| S-04 | PASS | 2:2 hā silah stop/Bazzi; Susi idghām cleared; glyph silenced with no madd flags. |
| S-05 | PASS | Warsh 2:2/11:41 taqlīl preserved at stop. |
| S-06 | PASS | Warsh 4:35 rāʾ, 2:3 lām taghlīz and 108:2 negative re-evaluated at stop. |
| S-07 | PASS | Silat mīm cleared at stop for 1:7/2:6 group readers; Qalun optional faces documented. |
| S-08 | PASS | Khalaf/Khallad sakt cleared at stop/start; no sakt at four Hafs places. |
| S-09 | PASS* | Listed 11:41/17:72/83:14/33:53 reader imala/taqlīl preserved at stop; general carrier bug is DEF-04. |
| S-10 | DEFERRED | Hamza hāʾ al-sakt stop explicitly deferred/documented; not claimed implemented. |
| S-11 | DEFERRED | Ya'qub hāʾ al-sakt stop explicitly deferred/documented. |
| S-12 | FAIL | 43:68 Ruways proves/rawh deletes and 27:36 first word `ءاتىٰن`/`ءاتيٰني` groups pass; 27:36 second word `أتمدونن` lacks proven yāʾ/idgham for Ya'qub both (also Abu Ja'far/Hamza) — DEF-08. |
| S-13 | DEFERRED | Kisa'i hāʾ al-taʾnīth stop (stretch) documented; not claimed in supported_rules. |
| S-14 | DEFERRED | Abu Ja'far rare stop words/hāʾ documented deferred. |
| S-15 | DEFERRED | Khalaf al-Ashir hāʾ al-sakt stop documented deferred. |
| S-16 | PASS* | Hisham/Ibn Dhakwan stop silah and optional faces tested (7:111, 3:75, 39:7); Hisham 9:109 face mismatch is DEF-06. |
| S-17 | PASS | All 20 83:14/75:27 stop clears cross idghām/restores source; Hafs pause6 stays; no non-Hafs sakt. |
| S-18 | PASS | Shared stop/start invariants and shapes for all 20 sample words and `realize`; no crashes on overlay words. |

### 3.6 P-series (provenance / confidence / honesty)

| ID | Status | Evidence / note |
|---|---|---|
| P-01 | PASS | Every `supported_rules` entry has ≥1 citation and confidence; cited IDs resolve; metadata has citations for all 20. |
| P-02 | FAIL | `supported_rules` overclaims rules not emitted and omits emitted rules (DEF-05); this is a rule-honesty gate failure. |
| P-03 | PASS* | Face entries have required provenance fields (`rule`, `faces`, `default_face`, `confidence`, `source`); semantic target/flag correctness fails A-09/I-13/DEF-06. |
| P-04 | PASS | Profile schema/fields/features/overlay declarations/deferred/coverage verified. |
| P-05 | PASS | Manifest/sources/NOTICE cover all 20 with URLs/versions/hashes, Quranpedia attribution/version/link, QD1 CC BY 4.0, KFGQPC/Tanzil notes, derived/modified statement; no unlicensed data. |
| P-06 | FAIL | No "20 full texts"/"20 qira'at" wording in metadata, but README lines 20/97/409/411/426 and ROADMAP lines 16/114 still claim self-bootstrapping Tanzil downloads/subprocess/regeneration/writable package data and Warsh/Qalun from Tanzil/QUL; README line 43 says supported rules are "not overclaimed" (DEF-05/DEF-11). |
| P-07 | PASS* | Main conflicts recorded (Duri/Susi counts, Susi 11:41 degree, Qunbul ṣirāṭ, Warsh 68:1, Duri 39:7, Khallad/Hisham 24:52, Ibn Dhakwan 9:109, Hisham/Ibn Dhakwan 6,226, Abu Ja'far counts); minor omissions: explicit 79:41 Susi conflict text, 90:7 QD1-vs-research/Abu Ja'far bāʾ shadda note, 8→9 three-face juncture (DEF-13). |
| P-08 | PASS | No raw dumps/`thetenqiraaat`/unlicensed downloads committed; package contains normalized packs/overlays plus manifest/NOTICE/sources/profiles. |
| P-09 | PASS | Manifest `scholarly_review.status=="not_reviewed"` with date/open_items; NOTICE and profiles mark legal/scholarly caveat; tester makes no ijāza claim. |
| P-10 | GAP | `fixture_provenance` has 41 entries and resolves M-series locations, but has a duplicate M2 id and lacks explicit M14/M27/M28 entries (M14 is golden, M27 deferred, M28 metadata; DEF-13). |

## 4. Confirmed defects (detailed triage)

All commands below can be run offline from the repository root. The strict xfail node is the automated reproduction; direct probes are also described.

### DEF-01 — [HIGH] Tanwīn on seat alif/yāʾ is attached to the silent seat instead of the consonant
- **Gates:** M7, I-08; affects Warsh/Qalun full packs and all 12 overlays.
- **Repro (automated):** `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail -k tanwin_seat`
- **Warsh/Qalun:** Warsh `2:2` (local 2:1) word `هُدًى`; Qalun same. Expected: fatḥa/tanwīn source is the preceding consonant `د`, and `idghaam_no_ghunnah` is on `د` before `ل`; the seat `ى` is silent and carries no `madd_2`. Actual: `د` has no state/flags; `ى` has `fathatan` plus `idghaam_no_ghunnah`, `madd_2`, and (Warsh) `taqlil` flags.
- **Corpus count:** Warsh 3,092 and Qalun 3,078 vectors have `fathatan` on `ا`/`ى` with flags on that seat: Warsh `idghaam_ghunnah` 1408, `ikhfa` 730, `idghaam_no_ghunnah` 289, `madd_2` 2665, `madd_munfasil` 427, `madd_badal` 14, `taqlil` 62; Qalun corresponding 1408/730/289/2651/427/0/0.
- **Overlays:** All 12 overlays at Hafs `18:1` `عوجًا` show `ج` with no state/flags and seat `ا(fathatan)` carrying `ikhfa` + `madd_2`; expected ikhfāʾ on `ج` before `ق`. Root includes curated `farsh_18_1_tanwin` replacing `عِوَجَا` with `عِوَجاً` (`overlays/*.json` word_ops), plus the engine tanwīn core assuming tanwīn is on the source token.
- **Location:** `src/tajweed_embeddings/riwayat/engine.py:974–1049` (`source_kind == "tanwin"` uses the token that has tanwīn without remapping a seated alif/yāʾ to the previous consonant); curated ops in `src/tajweed_embeddings/data/riwayat/overlays/*.json`.
- **Expected vs actual:** expected flags/haraka on consonant / seat silent; actual flags on silent seat and consonant unvowelled; Bazzi/Qunbul/Duri/Susi/Shubah full packs are correct at 18:1, so this is pack/overlay text + engine handling.

### DEF-02 — [HIGH] Muqattaat detection: initial `أ`, 42:2, and greedy word swallowing
- **Gates:** M18, M29, I-08.
- **Repro (automated):** `--runxfail -k 'muqattaat_initial or muqattaat_20_1 or muqattaat_42_2'`
- **(a) Qalun/Warsh initial `أ`:** 13 surahs with `ألم`/`ألر`/`ألمص`/`ألمر` (2, 3, 7, 10–15, 29–32) have no `madd_6` on the muqattaat word because `MUQATTAAT_LETTERS` at `engine.py:25` omits `أ` and detection requires all letters in that set. Expected every muqattaat letter has `madd_6` for non-Hafs; actual no `madd_6` on the initial `أ` word (e.g. Qalun 2:1 `ألٓمّٓ`).
- **(b) 42:2 `عسق`:** Shubah + all 12 overlays have `عسق` in local/Hafs ayah 2 and get no `madd_6`; Abu Ja'far profiles get no `sakt` on its letters. Detection is hard-coded to `if ayah == 1` (`engine.py:624`), so 42:2 is skipped. Merged packs that put 42:1+2 in local ayah 1 pass, and Hafs legacy has `madd_6` from legacy data; Shubah/overlays fail.
- **(c) 20:1 greedy swallowing:** Warsh/Qalun/Bazzi/Qunbul/Duri/Susi merged local ayah 1 contains `طه ما…`; `while k < len(words)` with `all(letter in MUQATTAAT_LETTERS) and len(wtoks) <= 5` (`engine.py:631–639`) accepts the ordinary word `ما` (all letters are in the muqattaat set), giving it spurious `madd_6`. Expected `madd_6` only on `ط`/`ه`; actual also on `ما`.
- **Location:** `engine.py:25`, `engine.py:624–640`.

### DEF-03 — [HIGH] Susi general idghām kabīr misclassifies nūn→lām/rā and restores wrong stop vowel
- **Gates:** M8 (general idghām kabīr; High/core).
- **Repro (automated):** `--runxfail -k susi_kabeer_nun_lam`; direct: Susi Hafs refs `4:115` `نُوَلِّهِ`/`تَبَيَّن لَّهُ` and `22:39` `أُذِنَ لِلَّذِينَ` (effective text words `تبين` + `له`, `أذن` + `للذين`).
- **Expected:** `idghaam_kabeer` on the final nūn source, metadata target `ل`/`ر`, no `idghaam_no_ghunnah`; stop variant restores source fatḥa (from `idgham_kabeer_restore` hint).
- **Actual:** the earlier nūn/tanwīn core (`engine.py:1016–1035`) classifies the bare nūn→ل/ر as `idghaam_no_ghunnah`; the general Susi detector at `engine.py:1191–1233` never runs for those sources (its pair check accepts raw bare source + target shadda or short-vowel source; the raw source lacks a matching short-vowel shape). Stop restores sukūn rather than fatḥa. Audit observed ~162 extra `idghaam_no_ghunnah` flags for Susi relative to Duri.
- **Location:** `engine.py:1016–1035` runs before `engine.py:1191–1233`; stop restoration at `engine.py:1222–1229`.

### DEF-04 — [HIGH] Warsh/Susi long-ā `ي` carrier markers resolve to the previous consonant
- **Gates:** I-08, §2.8.2 carrier rule; affects M9/M23 general carrier behavior.
- **Repro (automated):** `--runxfail -k susi_marker_carrier`; direct Susi `18:17` word `وتري` (local text), `2:54` `نري`, `9:30` `النصٰري`, `9:106` `فسيري`; Warsh `33:4`/`58:2` `ٱلي` and `65:4` `والي`.
- **Expected:** `taqlil`/`imala` on the final long-ā carrier `ي` (the normalized text represents the long ā with `ي`), with metadata `carrier`; no flag on the consonant.
- **Actual:** flag is on the preceding consonant (`ر` in Susi `وتري`/`نري`/`النصٰري`, `ل` in Warsh `ٱلي`/`والي`) because `LONG_VOWEL_CARRIERS` is `set("اىٰ")` (`normalize.py:31`) and marker resolution searches only those carriers then falls back to `prev_idx` (`normalize.py:686–703`).
- **Counts observed:** 26 Susi non-muqattaat vectors and 4 Warsh non-muqattaat vectors with flags on `ر`/`ل` instead of `ي` (plus muqattaat-letter imala by design); audit also noted several missing natural-madd flags on final bare `ي` (e.g. Warsh 87/92, Susi 2:3203). The same resolution path is the root for carrier-placement failures seen in the sweep.

### DEF-05 — [HIGH] `supported_rules` is inaccurate (overclaim + omission)
- **Gates:** A-14, D-11, P-02; contradicts README line 43 ("not overclaimed").
- **Repro (automated):** `--runxfail -k supported_rules_honesty`; direct load of `src/tajweed_embeddings/data/riwayat/profiles.json`.
- **Verified mismatches:** Shubah omits `imala` (emits imala); Susi omits `taqlil` (emits taqlil) and `idghaam_mutajanisayn`; Ibn Dhakwan omits `tas_heel` (41:44 face/emission); Rawh omits `imala` (36:1) and claims `ha_kinaya_sukun` (not emitted); Ruways claims `ha_kinaya_sukun` and `taqlil` (not emitted); Qalun omits `idghaam_mutajanisayn` and `hamza_ibdal` (2:13 two-word) while claiming `idghaam_mutaqaribayn`; Bazzi/Qunbul/Ibn Wardan/Ibn Jammaz claim `idghaam_mutaqaribayn` not emitted and omit `hamza_ibdal`; Qalun/Bazzi/Qunbul/Duri/Ruways emit `hamza_ibdal` on 2:13 two-word; Hisham's `tas_heel` appears only as an optional face while claimed as implemented (nuance).
- **Location:** `src/tajweed_embeddings/data/riwayat/profiles.json` (single-line profile entries), engine emission paths in `engine.py`, README:43.

### DEF-06 — [HIGH] Optional-face targets, flags, and base/default faces are inconsistent
- **Gates:** A-09, I-13, P-03, D-13, M30.
- **Repro (automated):** `--runxfail -k 'optional_faces_targets or optional_face_invalid'`; direct `TajweedEmbedder(rid).optional_faces(...)`.
- **Qunbul 1:6/1:7/52:37:** `optional_faces(1,6)` has catalogue entry at index 0 on `ٱهدنا` (hamzat_wasl alif) instead of `ٱلسِّرَٰط`; dynamic/catalogue `small_seen` faces use `flags={"small_seen":1}`, which is not a rule name in `rule_to_index` (52 sweep occurrences of `face_unknown_flag`, e.g. 1:6, 1:7, 52:37).
- **Qalun 19:1:** `taqlil_ha_ya` face is attached at index 0 (letter `ك` of `كهيعص`) instead of `ه`/`ي`.
- **Susi 79:41:** `hamza_ibdal` face attaches at index 0 of the ayah instead of the replacement alif/hamza in `ٱلْمَأْوَىٰ`.
- **Khalaf/Khallad 10:51:** catalogue `sakt` face (single `sakt` face, default `sakt`) attaches at index 25 (last nūn) while the base sakt is on lām index 22; face target does not meet base metadata.
- **Duri 39:7:** optional `ha_kinaya` face at index 0, default `damma_no_silah`, while base word is `يرضهۥ` (silah glyph) with no matching silah face; base/default mismatch.
- **Hisham 9:109:** optional `khulf` at index 59 has `default_face="face_1"` text `جُرُفٍ` while effective/base text is `جُرْفٍ`; face entries have empty `flags`, and the optional `imala` face at 63 does not justify the base/default mismatch. QD1 source `QD1:s009_a109_farsh_037`.
- **Root/locations:** `engine.py:878–889` (dynamic Qunbul `small_seen` face and invalid flag), `engine.py:1635–1685` (word fallback `target_word = 0`, rule-specific target selection: sakt→last token, imala→carrier, hamza_ibdal→first letter fallback), overlay/profile face catalogs.

### DEF-07 — [MEDIUM] Ibn Dhakwan 10:13 `جاءتهم` imala missing
- **Gates:** Ibn Amir MVP must-have, M30/P-02; profile lexical rule exists but word matching fails.
- **Repro (automated):** `--runxfail -k ibn_dhakwan_10_13_imala`; direct Ibn Dhakwan Hafs `10:13` word `وجاءتهم`.
- **Expected:** imala on the `جاء`/alif carrier per Q2 (10:13); **actual:** no imala or `madd_muttasil`-only flags because `_key_matches` (`engine.py:69–77`) checks exact/one-letter-prefix/`endswith(rule_key)` and `وجاءتهم` does not end with profile key `جاءت`; Hafs 10:47 `جاء` matches.

### DEF-08 — [HIGH] 27:36 second word `أَتُمِدُّونَنِ` missing proven yāʾ/idghām for Abu Ja'far, Hamza, and Ya'qub
- **Gates:** M26 core, S-12 High/Medium.
- **Repro (automated):** `--runxfail -k '27_36_second_word_ya'`; direct 27:36 words for `ibn_wardan`, `ibn_jammaz`, `khalaf_an_hamza`, `khallad`, `ruways`, `rawh`.
- **Expected (research §2.11 / Q2 27:36):** Qalun/Warsh/Bazzi/Qunbul/Duri/Susi prove yāʾ (currently `أتمدوننۦ`); Hafs/Shubah/Kisa'i both/Hisham/Ibn Dhakwan/Khalaf al-Ashir delete (currently `أتمدونن`); Hamza both and Ya'qub both read with proven yāʾ / idghām nūn+yāʾ sākin; Abu Ja'far both prove yāʾ.
- **Actual:** Abu Ja'far both, Hamza both, and Ya'qub both have `أتمدونن` with no yāʾ/glyph/idghām; only first word `ءاتىٰن` has the expected proven/deleted yāʾ split. Hafs regression on 27:36 is preserved.

### DEF-09 — [MEDIUM] Ya'qub hāʾ ḍamma false positive on root hāʾ in 72:4 `سَفِيهُنَا`
- **Gates:** M26 rule semantics; affects Ruways (profile `after_sakin_ya` condition applies to Rawh as well).
- **Repro (automated):** `--runxfail -k yaqub_72_4_false_ha_damma`; direct Ruways 72:4 word `سفيهنا`.
- **Expected:** `ha_kinaya_damma` only for the three classical words and pronoun hāʾ after sākin yāʾ; `سفيهنا` has root hāʾ (not a pronoun) and should not carry the flag. **Actual:** flag `ha_kinaya_damma` on the hāʾ (`engine.py:1361–1379` checks only prev `ي` sākin and next letter `م`/`ن`, without pronoun/suffix semantics). Its haraka happens to be damma from base text, but rule metadata/flag is falsely asserted.

### DEF-10 — [MEDIUM] Ya'qub whitelist word-idghām events beyond `ba_ba` are ignored
- **Gates:** M26 Medium/verify, architecture §2.9 (`whitelist_word_idgham`); not a High gate beyond listed 27:36/43:68, but profile advertises entries.
- **Repro:** inspect `profiles.json` Ruways/Rawh `features.whitelist_word_idgham`: entries include `27:36 nun_nun`, `34:46 ta_ta`, `53:12 ta_ta`, `20:130 kaf_kaf` (and `4:36`/`23:101` `ba_ba`); direct embedding 27:36/34:46/53:12/20:130 shows only `ba_ba` is implemented in `engine.py:1235–1253`; all non-`ba_ba` events are silently skipped. Expected profile events applied or explicitly removed/deferred; actual ignored while listed in profiles (related to DEF-08).

### DEF-11 — [MEDIUM] README/ROADMAP stale self-bootstrap, Tanzil/QUL, and overclaim statements
- **Gates:** P-06, G-17.
- **Repro (automated):** `--runxfail -k readme_stale_bootstrap_claims`; direct `grep -n`.
- **Actual:** README:20 "Self-bootstrapping data: downloads the Tanzil text…"; README:97 "first run downloads/generates data"; README:409 regenerates `tajweed.rules.json`/downloads cached Tanzil text; README:411 says installed package directory must be writable; README:426 "first run downloads and generates it"; ROADMAP:16 says `_ensure_data_ready()` → tanzil.net download + subprocess, ROADMAP:114 "Warsh/Qālūn from Tanzil or QUL"; README:43 "Supported rules … are not overclaimed" contradicted by DEF-05.
- **Expected:** offline/read-only data-pack wording and accurate rule support claims as implemented in v2.3.0.

### DEF-12 — [LOW] Plain Arabic alias `دوري` not resolved
- **Gates:** A-02.
- **Repro (automated):** `--runxfail -k duri_arabic_alias`; direct `resolve_riwayah("دوري")`.
- **Expected:** plain `دوري` resolves to `duri_abu_amr` (architecture §1.2); ASCII `duri` and `الدوري` work and `duri_kisai` stays distinct. **Actual:** `UnknownRiwayahError`; `_ALIASES_RAW["duri_abu_amr"]` at `registry.py:479–486` includes `الدوري` but not `دوري`.

### DEF-13 — [LOW/MEDIUM] Conflicts, juncture, and test-vector provenance gaps
- **Gates:** P-07, P-10, M28, M30.
- **Actual:** manifest/profiles conflicts lack an explicit `79:41` Susi conflict entry and do not record the 90:7 QD1-vs-research split/Abu Ja'far bāʾ shadda question; `8→9` three basmala/juncture faces are not explicitly recorded; `test/fixtures/fixture_provenance.json` has a duplicate M2 id and lacks M14/M27/M28 entries (M14 is golden, M27 deferred, M28 metadata). Main conflicts and citations are present, so this is a documentation/provenance gap rather than a data-integrity failure.

## 5. Developer test-quality assessment

The 260-test developer suite passes, but several assertions are tautological or do not exercise the reported contract. These let the defects above pass. No developer tests were modified by the tester.

| File:line | Issue |
|---|---|
| `test/test_riwayat_rules_matrix.py:583` | `assert all(... == {} or True for _ in [0])` is always true; optional-face empty check never fails. |
| `test/test_riwayat_secondary.py:205` | Hafs 27:36 "regression" compares `TajweedEmbedder("hafs").get_text(27, 36)` to a second fresh embedder — always equal; does not pin the golden/pre-change value. |
| `test/test_riwayat_secondary.py:233` | Skips Susi stop-vowel assertion (`if rid not in ("susi",)`), allowing Susi stop restoration bugs to pass. |
| `test/test_riwayat_secondary.py:257` | `assert len(emb.stop_variants) >= 0 and len(emb.start_variants) >= 0` is always true for any lengths. |
| `test/test_riwayat_secondary.py:273` | Dead `if False else` branch in deferred-rule assertion (tests literal strings only). |
| `test/test_riwayat_invariants.py:106–107` | `if "ihmam" in flags: pass` makes no assertion; typo also avoids the intended ishmam check. |
| `test/test_riwayat_invariants.py:123–125` | `if "idghaam_no_ghunnah" in flags:` comment then `pass`; no check of target letters or Khalaf polarity. |
| `test/test_riwayat_invariants.py:164` | `6 if rid in (...) else 6` is constant 6 (likely intended a different local ayah branch). |
| `test/test_riwayat_invariants.py:189` | Recomputes `e.text_to_embedding(s, a)` inside the per-face loop instead of using the embedding under test; also no face-target letter assertion. |
| `test/test_riwayat_normalizer.py:52–58` | Hint index bounds use `< 1000` instead of actual letter/word length. |
| `test/test_riwayat_normalizer.py:79` | `assert has_qd1_placeholder(" placeholder ") or has_qd1_placeholder("...") in (True, False)` is tautological. |
| `test/test_riwayat_normalizer.py:85` | `assert isinstance(has_qd1_placeholder("—"), bool)` does not assert behavior. |
| `test/test_riwayat_data_integrity.py:151` | `start_token >= 0` only; does not validate index < base token count or old_tokens equality (independent audit does). |
| `test/test_riwayat_data_integrity.py:172` | `assert sources["not_used"]["tenqiraat"] if "tenqiraat" in ... else True` passes if the key is absent. |

Additional coverage gaps in the developer suite: no corpus test for tanwīn-on-seat remapping; no muqattaat tests for Qalun/Warsh initial `أ`, 42:2, or 20:1 swallowing; no Susi 4:115/22:39 nūn→lām/rā tests; no carrier-rule test for final long-ā `ي` in Susi/Warsh; no `supported_rules` vs emitted-rule audit; no optional-face target-letter/base-default test; no Hisham 9:109 base/default test; no Ibn Dhakwan 10:13 imala test; no 27:36 second-word test; no 72:4 false-positive test; M30 is covered mostly by a signature rather than per-verse farsh assertions. The independent module closes these gaps.

## 6. Independent test module

File: `/Users/tarek/repo/tajweed-embeddings/test/test_riwayat_independent_acceptance.py` (1,599 lines, 26 tests).

- Does not import developer riwayat test modules or fixture helpers; exercises public API, data stores, layout constants, vectors, metadata, secondary variants, and engine internals only for diagnostic locators where necessary (`_normalize_text`, `char_aliases` in one invariant helper).
- Module-scoped fixture constructs all 20 embedders once.
- **11 passing tests** cover: registry/aliases/errors/exports (except known `دوري` defect), layout/madd-policy/attrs, manifest/sources/size/no-raw files, offline read-only temp data_dir with socket/subprocess blocked, full-pack and overlay integrity/profiles, corpus invariants and round-trip over 43 refs, 20×20 signatures, M1–M7, M8–M14 (excluding known defects), M15–M30 working vectors, and secondary high gates S-01..S-18.
- **15 strict-xfail tests** encode confirmed defects:
  1. `test_defect_duri_arabic_alias`
  2. `test_defect_qalun_warsh_muqattaat_initial_alef_madd6`
  3. `test_defect_muqattaat_20_1_spurious_ma`
  4. `test_defect_muqattaat_42_2`
  5. `test_defect_tanwin_seat_source`
  6. `test_defect_susi_kabeer_nun_lam`
  7. `test_defect_susi_marker_carrier`
  8. `test_defect_ibn_dhakwan_10_13_imala`
  9. `test_defect_hisham_9_109_base_face`
  10. `test_defect_optional_faces_targets_and_flags`
  11. `test_defect_optional_face_invalid_small_seen_flag`
  12. `test_defect_supported_rules_honesty`
  13. `test_defect_27_36_second_word_ya`
  14. `test_defect_yaqub_72_4_false_ha_damma`
  15. `test_defect_readme_stale_bootstrap_claims`
- All 15 were checked with `--runxfail`: each fails on its intended assertion, no fixture/TypeError harness errors. After developer fixes, strict xfail will produce XPASS and flag the tests for promotion to normal passing assertions.

## 7. Deferred-scope honesty and residual risks

**Honest deferrals verified:** M27 waqf-on-hamza, rawm/ishmam stop styles, S-10/S-11/S-14/S-15 hāʾ al-sakt/rare stop rules, S-13 Kisa'i hāʾ al-taʾnīth stop, full farsh/idghām/imala/muqattaat-length/yāʾāt catalogs, and scholarly/legal review are documented in profiles' `deferred_rules`/`limitations`, manifest `scholarly_review.status="not_reviewed"`, and NOTICE. They are not claimed in `supported_rules` (no S-10/S-11/S-13/S-14/S-15 claims), and the 12 overlays are clearly marked `support_level="overlay"` with Hafs numbering, classical-count conflicts, and "no full farsh parity" limitations. This part is honest.

**Not honest/needs correction:** `supported_rules` is not a reliable implemented-feature list (DEF-05), README/ROADMAP retain stale network/self-bootstrap claims and "not overclaimed" wording (DEF-11), and the unresolved High/core implementation failures above are not all deferred in metadata (notably 42:2, tanwīn seats, Susi nūn→lām/rā, carrier placement, 27:36 second word, optional faces, 10:13, 72:4). Therefore the deferred-honesty assessment is **partial: explicit deferrals are good; implementation-claim honesty fails**.

**Residual risks/known legacy observations:**
- Hafs legacy 18:1/36:52 lack pause code 6 in vectors because pre-existing legacy ayah-end/duplicate-pause overwrite behavior is frozen by golden; architecture explicitly accepts this legacy quirk. Hafs round-trip normalizes legacy small-yeh glyph `ۧ` to `ۦ` and drops tatweel; treated as frozen legacy alias, not a new defect.
- Overlays are Tier-B curated farsh overlays over Hafs text; they are not full Uthmani texts and cannot be advertised as such. QD1 snapshot lacks separate provenance/LICENSE beyond pinned hashes; legal redistribution review remains open (NOTICE/manifest record this).
- QD1/Q2 coverage limits (Q2 missing 95/103/113; Duri/Susi 1:1 unmapped; classical ayah-count uncertainties for Shami/Abu Ja'far/Ya'qub) remain data risks and are recorded.
- Hafs golden depends on the pre-refactor frozen corpus; future changes must keep it untouched.

## 8. Recommendation / orchestrator action list

**Do not ship v2.3.0 as complete. Fix the following before re-review (ordered by release impact):**

1. **Tanwīn seat remapping (DEF-01):** in the engine token/nūn-tanwīn core, when fatḥatān sits on a silent seat `ا`/`ى` (and equivalent overlay text), move the tanwīn source/state to the preceding consonant, keep the seat silent without `madd_2`/idghām/ikhfāʾ flags, and preserve legitimate carrier taqlīl. Fix curated `farsh_18_1_tanwin` token ordering (`عِوَجاً` seat vs `عِوَجًا` canonical) in all 12 overlays. Rebuild packs/overlays and add corpus gates for Warsh/Qalun and all overlays at 18:1.
2. **Muqattaat detection (DEF-02):** add `أ` to muqattaat letters/detection, detect opening muqattaat at ayah 2 (`42:2`) and merged ayah 1+2, stop at ordinary words (`ما`) rather than greedily swallowing short words, and apply `madd_6`/Abu Ja'far `sakt` consistently; keep Hafs legacy `حيطهر` exclusion.
3. **Susi idghām kabīr (DEF-03):** ensure bare nūn→lām/rā sources are classified as `idghaam_kabeer` before the generic nūn core and restore hinted fatḥa on stop; verify 4:115/22:39 and negative Duri/others.
4. **Carrier resolution (DEF-04):** include final long-ā `ي` in `LONG_VOWEL_CARRIERS` (or resolve Warsh/Susi markers to the correct long-ā carrier) and fix missing natural madd on bare final `ي`; keep muqattaat-letter imala table semantics documented.
5. **Metadata honesty (DEF-05/DEF-11):** regenerate `supported_rules`, `rule_confidence`, citations and manifest/profile contracts from actual emitted features; fix README/ROADMAP stale self-bootstrap/Tanzil/QUL/writable-dir claims and remove the "not overclaimed" sentence until true.
6. **Optional faces (DEF-06):** fix target resolution for Qunbul (1:6/1:7/52:37), Qalun 19:1, Susi 79:41, Khalaf/Khallad 10:51, Duri 39:7 and Hisham 9:109; replace invalid `small_seen` face flag with a valid rule/metadata representation; make base vector agree with `default_face`; fix base/default for Hisham 9:109 and add flags to faces.
7. **Farsh/rawi fixes (DEF-07/08/09/10/13):** Ibn Dhakwan 10:13 suffix matching; 27:36 second-word proven yāʾ/idghām for Abu Ja'far/Hamza/Ya'qub; exclude root hāʾ `سفيهنا` from Ya'qub hāʾ ḍamma; implement or remove profile whitelist events (`nun_nun`, `ta_ta`, `kaf_kaf`); document/record 79:41, 90:7, 8→9 faces and fix fixture provenance; resolve `دوري` alias.
8. **Re-run verification:** after fixes, run the independent module (all strict xfails should XPASS; promote them to normal assertions), full pytest, golden, verifier, deterministic rebuild checks, offline/read-only test and full 20×114 sweep.

**Release recommendation:** **block release / FAIL** until at least DEF-01 through DEF-09 and DEF-11 are fixed and re-verified; DEF-12/DEF-13 may be handled as documented low-severity follow-ups if the orchestrator accepts them, but DEF-05/P-02 and DEF-06/I-13 are explicit honesty/integrity gates and should not be waived silently.

---

# 9. Re-verification after developer fix round (2026-12-31, later same day)

The first-round report above is preserved as the historical baseline. This section records an independent re-verification of the current working tree after the developer fix round for DEF-01..DEF-13 and the weak test assertions. The developer's fix report was treated as claims only; every fix was re-probed from the public API/data, and adversarial probes were run for regressions.

## 9.1 Fresh verdict

**FAIL — still not ready to ship (substantial progress; several High/core issues remain).**

Seven of the thirteen original defect groups are fully fixed (DEF-02, DEF-05, DEF-09, DEF-10, DEF-11, DEF-12, and most of DEF-06/DEF-13's original findings), and the previously flagged 15 strict-xfail tests now pass. However, six original defect groups are only partially fixed, and the re-verification uncovered additional lexical-rule overmatch bugs:

- **DEF-01 partial (High/common tanwīn semantics):** Warsh/Qalun still have **143 vectors each** with fatḥatān and idghām/ikhfāʾ/madd flags on the silent seat after yāʾ/wāw (`وَلِيًّا`, `عَدُوًّا`, `مَثْوًى`, etc.). 18:1 and ordinary-consonant tanwīn are fixed; overlays are clean.
- **DEF-07 partial + remaining lexical overmatch (High):** Ibn Dhakwan 10:13 is fixed, but `_key` strips hamza and `_key_matches` matches rule keys `جا`/`جات` as suffixes/prefixes, producing **188 false imala vectors / 50 unique words** (e.g. `عوجا`, `أزوٰجا`, `درجٰت`, `حرجا`, `سراجا`, `فوجا`). Separately the lexical rule `ران` matches unrelated words ending `ران` in six profiles (Khalaf/Khallad/Abu al-Harith/Duri Kisai/Ishaq/Idris): Khalaf alone has **73 false imala vectors / 19 unique words** (`ٱلقرءان` 43, `وٱلقرءان` 5, `عمرٰن` 3, `ٱلخسران` 2, etc.). The positive 83:14 `ران` remains correct.
- **DEF-08 partial (Hamza 27:36):** all six overlays now carry the yāʾ glyph `ۦ`; Ruways/Rawh have correct nūn idghām/shadda. Khalaf ʿan Hamza and Khallad still show separate unmerged nūns (`أتمدوننۦ`) with no nūn shadda/idghām, whereas Q2 27:36 gives `أَتُمِدُّونِّى` (one shadda nūn + yāʾ sākin).
- **DEF-03 partial:** Susi 4:115/22:39 nūn→lām/rā are fixed (`idghaam_kabeer`, stop fatḥa), but moving mīm→mīm still also sets `idghaam_shafawi` (e.g. 2:125 `إبرٰهۦم` before `مصلى`; 1:3→1:4 `ٱلرحيم` before `مٰلك`). 973 Susi vectors carry both `idghaam_kabeer` and `idghaam_shafawi` (some are legitimate sākin mīm; moving-mīm cases are misflagged).
- **DEF-04 partial/regression:** intended Susi/Warsh long-ā `ي` carrier fixes pass, but the normalizer's new final-`ي` carrier rule also catches Duri 06EA markers on `أرني` (2:260, 7:143) and `إني` (27:29), producing `imala` (+ `madd_2`/`madd_munfasil`) on final long-ī yāʾ (3 vectors). Q2 reads Duri `أَرِنِي` with rāʾ ikhtilās/tarqīq and `إني` with hamza tashīl, not imala.
- **DEF-06 partial (medium + low):** target/index/flag fixes for Qunbul/Qalun/Susi/Khalaf/Duri/Hisham pass, invalid `small_seen` flags are gone, and Hisham 9:109 base/default now match (`جُرُفٍ`). Remaining: Susi local ayah 79:41 (`text_to_embedding(79, 41)`, Hafs 79:42 context) and whole-sura embedding get a spurious `hamza_ibdal` optional face at index 12/global 729 on `الساعة` because catalog Hafs ayah 41 is also compared to local ayah 41; Qunbul 1:6 face `text` is article-less `سِرَٰطَ` vs effective `ٱلسرٰط` (not skeleton-equal despite the developer residual note) and has duplicate `(7, small_seen)` entries; duplicate optional-face entries also occur in Qalun 4, Warsh 1, Qunbul 3, Duri 1, Susi 1, Hisham 1, Khallad 2, Idris 4.
- **DEF-13 partial (low):** conflict entries (79:41, 90:7, 8→9) and fixture provenance (44 unique fixtures, `M2b`, M14/M27/M28) are fixed. However `riwayah_info` exposes only `basmala_juncture`; it does not expose `eight_to_nine_faces` or `juncture_faces` (developer claim "exposed via riwayah_info" overstated), and the Hafs profile lacks these juncture fields entirely.
- **Additional low residual:** Qalun/Warsh 9:12 `أَئِمَّة` (normalized `أيمة`) has a `taqlil` flag on the internal yāʾ from raw 065C (1 vector each), while Q2 reports two-hamza tashīl without taqlīl. The developer residual Qunbul note is incomplete; see DEF-06 above.

## 9.2 Re-verification commands and results

| Command | Result | Time |
|---|---|---|
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail` (after developer fixes, before adding unresolved tests) | **26 passed** | 14.57 s |
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail` (after promoting 15 xfails and adding 9 unresolved-defect tests) | **26 passed, 9 failed** (all 9 fail on intended assertions) | 15.34 s |
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py` (final module, unresolved defects marked strict xfail) | **26 passed, 9 xfailed** | 14.81 s |
| `.venv/bin/pytest -q test --ignore=test/test_riwayat_independent_acceptance.py` | **262 passed** | 37.83 s |
| `.venv/bin/pytest -q` (full tree) | **288 passed, 9 xfailed** | 50.21 s |
| `.venv/bin/pytest -q test/test_hafs_golden.py` | **4 passed** | 4.61 s |
| `.venv/bin/python scripts/verify_riwayat_packs.py` | **OK — new packaged data 6.88 MB; total 17.70 MB** | 3.23 s |
| `.venv/bin/python scripts/build_hafs_packs.py --check` | **RC 0** — deterministic | 0.75 s |
| `.venv/bin/python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check` | **RC 0** — deterministic (warsh=332888B, duri=311627B, susi=326770B, etc.) | 13.93 s |
| `.venv/bin/python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check` | **RC 0** — deterministic | 2.85 s |
| Independent full sweep 20 riwayat × 114 suras (new tree) | **2,280 sura embeddings, 6,803,151 vectors, 0 errors**, 14.76–19.89 s per riwayah, 366.1 s total | — |
| Independent emitted-rule audit (full sweep primary + secondary rules vs `profiles.json`) | **20/20 exact match** — zero claimed-not-emitted or emitted-not-claimed rules | — |
| Independent offline/read-only test (inside module) | PASS — all 20 construct/embed with chmod 555/444 temp `data_dir`, socket/subprocess blocked, no writes | — |
| Independent 20×20 signature and corpus invariant tests | PASS (20 distinct full signatures; 19 vector signatures with Ishaq/Idris khulf faces; all invariants structural pass) | — |

The full sweep found zero exceptions and clean structural invariants; the remaining failures are semantic rule/face/target defects listed above (not sweep crashes or shape errors). Fixed-rule audit confirms developer claim for supported_rules; import/package/golden/offline/rebuild/determinism claims are independently confirmed.

## 9.3 Per-DEF re-verification status

| Defect | Fresh status | Evidence / remaining issue |
|---|---|---|
| DEF-01 tanwin-on-seat | **PARTIAL** | Ordinary-consonant fatḥatān, stop madd al-ʿiwaḍ, 2:2, and all-overlay 18:1 fixed (ikhfāʾ on `ج`; seat silent/no `madd_2`). Remaining 143 Warsh + 143 Qalun vectors on words ending y/w (4:45 `وليا`, etc.): tanwin/flag still on silent seat. Strict xfail `test_unresolved_tanwin_after_ya_waw`. |
| DEF-02 muqattaat | **FIXED** | Qalun/Warsh initial `أ` 13 surahs get `madd_6`; 42:2 `عسق` gets `madd_6` for Shubah + overlays and Abu Ja'far `sakt`; merged 42:1+2 works; 20:1 `ما` has no `madd_6`; 42:1/42:2 correct; old tests pass. |
| DEF-03 Susi nūn→lām/rā | **PARTIAL** | 4:115, 22:39 now `idghaam_kabeer` with no `idghaam_no_ghunnah`; stop restores fatḥa; 2:2/2:185/1:3→1:4/2:77 preserved. Remaining moving mīm→mīm also carries `idghaam_shafawi` (2:125 `إبرٰهۦم`, 1:3→1:4 `ٱلرحيم`; 973 vectors with both flags). Strict xfail `test_unresolved_susi_shafawi_duplicate`. |
| DEF-04 carrier | **PARTIAL** | Intended Susi 18:17/2:54-type words and Warsh 33:4/58:2/65:4 target final `ي` (28 Susi + 4 Warsh word-final long-ā vectors; internal/ muqattaat cases separate); Shubah 19:1 unaffected. Regression: Duri 2:260/7:143 `أرني` and 27:29 `إني` get `imala` on final yāʾ (3 vectors). Strict xfail `test_unresolved_duri_final_ya_imala`. Low residual Qalun/Warsh 9:12 `أيمة` taqlīl on internal y. |
| DEF-05 supported_rules honesty | **FIXED** | Full emitted-rule audit 20/20 exact; profile confidence/citation key sets match supported_rules; README removed "not overclaimed"; stale overclaims removed. Test passes. |
| DEF-06 optional faces | **PARTIAL** | Qunbul targets/flags, Qalun 19:1/9:109/silat mim, Susi 79:41, Khalaf/Khallad 10:51, Duri 39:7, Hisham 9:109 base/default (`جُرُفٍ`) pass; invalid `small_seen` flag gone. Remaining Susi local 79:41/whole-sura spurious `hamza_ibdal` face on `الساعة` (global 729); Qunbul 1:6 face text article-less and duplicate `small_seen`; duplicate face entries across 8 profiles. Strict xfails `test_unresolved_susi_local_41_spurious_face`, `test_unresolved_qunbul_face_text_duplicate`. |
| DEF-07 Ibn Dhakwan 10:13 | **PARTIAL** | 10:13 `وجاءتهم` and 10:47 `جاء` imala fixed. Lexical matching now over-applies across corpus: Ibn Dhakwan 188 imala vectors/50 unique words (false: `عوجا` 7, `أزوٰجا` 14, `درجٰت` 12, `حرجا` 2, etc.); `ران` rule false imala in 6 profiles (Khalaf 73/19 unique; e.g. `القرءان` 43, `عمرٰن` 3), positive 83:14 retained. Strict xfails `test_unresolved_ibn_dhakwan_false_imala`, `test_unresolved_ran_rule_false_imala`. |
| DEF-08 27:36 second word | **PARTIAL** | Six overlays (Ibn Wardan/Ibn Jammaz/Khalaf/Khallad/Ruways/Rawh) now carry `ۦ`; deletion readers unchanged; Ruways/Rawh have idghaam_kabeer + nūn shadda. Khalaf/Khallad lack nūn shadda/idghām required by Q2 `أَتُمِدُّونِّى`. Strict xfail `test_unresolved_hamza_27_36_idgham`. |
| DEF-09 Ya'qub 72:4 false hā | **FIXED** | Ruways/Rawh 72:4 `سفيهنا` no `ha_kinaya_damma`; sample corpus hā-damma words (49/50 unique) are third-person pronoun forms; test passes. |
| DEF-10 Ya'qub whitelist | **FIXED** | Profile refs corrected (`53:55`, `20:33`); engine implements `ba_ba`/`nun_nun`/`ta_ta`/`kaf_kaf`; Ruways 4:36/23:101/27:36/34:46/53:55/20:33 and Rawh 4:36/27:36 emit `idghaam_kabeer`; tests pass. |
| DEF-11 README/ROADMAP | **FIXED** | Stale self-bootstrap/Tanzil runtime/writable/QUL/not-overclaimed claims removed; offline/read-only wording verified; test passes. |
| DEF-12 Arabic alias | **FIXED** | Plain `دوري` resolves to `duri_abu_amr`; `الدوري`, `duri`, `duri_kisai` remain distinct; test passes. |
| DEF-13 conflicts/juncture/provenance | **PARTIAL (low)** | Manifest/profile conflicts 79:41, 90:7, 8→9 added; 8→9 fields exist in 19 non-Hafs profiles; fixture provenance 44 unique (`M2b`, M14/M27/M28). Remaining API gap: `riwayah_info` lacks `eight_to_nine_faces`/`juncture_faces` (only `basmala_juncture`), and Hafs profile lacks juncture fields. Strict xfail `test_unresolved_juncture_metadata_exposure`. |

## 9.4 Updated test-quality assessment

Developer fixes substantially strengthened the previously weak tests: `test_riwayat_rules_matrix.py`, `test_riwayat_secondary.py`, `test_riwayat_invariants.py`, `test_riwayat_normalizer.py`, `test_riwayat_data_integrity.py` no longer contain the earlier no-op `or True`, `>= 0`, `< 1000`, `6 if … else 6`, or recomputed-embedding assertions; the Hafs 27:36 regression is pinned to frozen text; post-fix regression tests were added.

Remaining minor test-quality notes:
- `test/test_riwayat_profiles_provenance.py:106` still contains a dead `if False else` branch reducing the conflict needle from `"ibn dhakwan 9:109"` to `"9:109"`.
- `test/test_riwayat_invariants.py:220` exempts `warsh`/`susi` from the imala target-letter check entirely (`or rid in ("warsh","susi")`), which is broader than the documented final-long-ā carrier rule and could hide carrier regressions.
- `test/conftest.py` now has an autouse fixture that writes plain `quran.json`/`tajweed.rules.json`/version into package data when absent; harmless in this workspace but a test-time write to package data on a fresh clone (test harness only, not runtime).
- The new or strengthened developer tests do not cover any of the remaining issues above (post-y/w tanwīn, Duri final-`ي`, Ibn Dhakwan lexical overmatch, `ران` overmatch, Hamza 27:36 idghām, Susi local ayah face collision, Susi m→m duplicate shafawi, Qunbul face text/duplicates, juncture metadata exposure); the independent module adds strict-xfail repros for all.

## 9.5 Residual risk and recommendation

**Deferred-scope honesty remains good:** explicit deferrals (M27 waqf-on-hamza, rawm/ishmam, hāʾ al-sakt, Kisa'i hāʾ al-taʾnīth, full farsh/idghām/imala/yāʾāt, scholarly/legal review) are still documented and not claimed; supported_rules now matches emitted rules exactly; README/ROADMAP are accurate. The developer's fix report is **overstated** in claiming all DEF-01..DEF-13 fixed: DEF-01, DEF-03, DEF-04, DEF-06, DEF-07, DEF-08 and DEF-13 have material residual issues, and the Qunbul face-text residual is described as "skeleton-equal" when the article is missing.

**Ship recommendation: NO-SHIP / FAIL.** Required before release:

1. Finish tanwīn remapping for words whose tanwīn seat follows yāʾ/wāw (`وليًّا`, `عدوًّا`, `مثوى`, etc.; 143 Warsh + 143 Qalun vectors), while preserving ordinary-consonant and 18:1 fixes.
2. Fix lexical matching/folding: do not strip hamza in a way that makes `جاء`→`جا` and `جاءت`→`جات` match unrelated words; restrict `ران` matching to the actual word (fixes Ibn Dhakwan 188 false vectors and six-profile `القرءان`/`عمرٰن` false imala; keep 10:13 and 83:14 positives).
3. Add nūn shadda/idghām for Khalaf/Khallad 27:36 (Q2 `أَتُمِدُّونِّى`); keep Ruways/Rawh and deletion groups as fixed.
4. Restrict final-`ي` carrier rule to true long-ā contexts; do not apply Duri 06EA markers on final long-ī yāʾ (`أرني` 2:260/7:143, `إني` 27:29); fix Qalun/Warsh `أئمة` marker if appropriate.
5. Avoid double setting `idghaam_shafawi` on moving mīm→mīm in Susi (keep only `idghaam_kabeer` for moving sources; retain shafawi for sākin mīm).
6. Scope optional-face catalog matching to mapped local ayah / Hafs ref set correctly (remove Susi 79:41 local-41 spurious face), fix Qunbul 1:6 face text to full effective word, deduplicate face entries.
7. Expose/record the promised juncture metadata (`eight_to_nine_faces`, `juncture_faces`, `basmala_juncture`) for all 20 including Hafs if the report's claim is maintained.
8. Promote/expand independent xfail tests as fixes land, rerun full pytest (currently 288 passed, 9 xfailed), golden, verifier, rebuild checks, offline/read-only and full 20×114 sweep.

**Overall:** the fix round is a genuine, large improvement and resolves most previously reported defects, but multiple High/core defects remain; v2.3.0 still fails independent acceptance.

---

# 10. Final re-verification after round 2 and Hafs-review follow-up (2026-12-31, final)

The historical rounds above are preserved unchanged. This section records the final independent re-verification of the developer's round-2 fixes and Hafs-review follow-up after promoting all nine remaining strict-xfail tests in `test/test_riwayat_independent_acceptance.py` and adding independent coverage for the new fixes. Snapshot: 2026-12-31 ~17:55 EET; no production/data/README/research/architecture/implementation-report files were changed by the tester; only the independent test module, this report, and a short appended status note to `docs/riwayat/hafs-defect-review.md`.

## 10.1 Fresh verdict

**FAIL — NO-SHIP.** All nine previously unresolved defect tests now pass as normal assertions, and the Hafs-review extended fixes (item 7, item 8 in-ayah, start-variant rāʾ, frozen-Hafs documentation) are independently verified. However, the final independent sweep uncovered two residual extended-engine defects and one overstated documentation claim:

- **High — residual lexical overmatch** in `riwayat/engine.py:_key`/`_key_matches` (`riwayat/engine.py:44–98`): **162 firm false imala/taqlil vectors across 11 profiles** (up to 170 including the additional `تراءت` matches). The round-2 fix stopped the specifically named `عوجا/أفواجا/درجٰت` and `القرآن/عمرٰن` examples but introduced/retained broad prefix/suffix and key-folding collisions: e.g. rule `هار` matches all 19 forms of `هٰرون/وهٰرون` in Qalun, Warsh, Duri Abu Amr, Susi, Abu al-Harith and Duri Kisai; Warsh rule `سوى` matches 27 `سواء`/`وسواء` + 6 `سوءا`, rule `بلى` matches 4 `سبلا` + 1 `بلٰؤا`; rule `ترى` matches `سترا` in eight profiles; Ibn Dhakwan rule `جاء` matches `لجى` (24:40) and `سجىٰ` (93:2).
- **Medium — extended cross-ayah `silent` gap:** 216 vectors across all 19 non-Hafs profiles lack `silent` at ayah-ending long-vowel `ى/ي` before the next ayah's hamzat waṣl (`riwayat/engine.py:1067–1073` checks only immediate tokens and does not use `next_ctx`; Hafs legacy/Hafs regression test `test_cross_ayah_silent_alif` has `silent`).
- **Low — residual optional-face text metadata mismatches:** 10 face-text entries remain non-skeleton-equal to their word (Hisham 1, Ibn Wardan 5, Ibn Jammaz 4; phrase-level/orthographic forms). Optional-face duplicates, invalid flags, and default-not-base mismatches are all 0 after fixes.
- **Documentation honesty:** README frozen-Hafs limitations and extended-farq limitations are accurate; profiles' limitations cover frozen Hafs items and farq for all 19 non-Hafs; no raw dumps/unlicensed data are bundled. `docs/riwayat/implementation-report.md` §8 DEF-07 states lexical matching was rewritten to stop overmatch, which is now contradicted by the 162 residual false vectors; it needs correction once fixed. (The §9 note that the nine strict xfails were still awaiting tester promotion is superseded by this final promotion.)

## 10.2 Final commands and results

| Command / check | Final result | Time |
|---|---|---|
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py` (43 tests: 41 normal + 2 new residual strict xfails) | **41 passed, 2 xfailed** | 16.01 s |
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail` | **41 passed, 2 failed** (both are the new residual assertions) | 15.04 s |
| `.venv/bin/pytest -q test --ignore=test/test_riwayat_independent_acceptance.py` / developer suite | **268 passed** | — |
| `.venv/bin/pytest -q` (full tree, 311 tests) | **309 passed, 2 xfailed** (0 failed) | 54.21 s |
| `.venv/bin/pytest -q test/test_hafs_golden.py` | **4 passed** | 4.73 s |
| `.venv/bin/python scripts/verify_riwayat_packs.py` | **OK — new packaged data 6.89 MB; total 17.70 MB** | — |
| `.venv/bin/python scripts/build_hafs_packs.py --check` | **RC 0 — deterministic** | — |
| `.venv/bin/python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check` | **RC 0 — deterministic** (warsh=332887B, bazzi=305208B, duri_abu_amr=311437B, qalun=303835B, qunbul=305328B, shubah=301821B, susi=327052B) | — |
| `.venv/bin/python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check` | **RC 0 — deterministic** | — |
| Independent full sweep 20 profiles × 114 suras | **2,280 sura embeddings; 6,803,151 vectors; 0 errors**; 365.16 s | — |
| Independent actual local-ayah count (`sum(len(e.quran[s]))`) | **124,608** (118,372 non-Hafs + 6,236 Hafs) | — |
| Independent emitted-rule audit (primary + stop/start secondary vs `supported_rules`) | **20/20 exact** (19 non-Hafs plus Hafs legacy; no emitted-minus-supported or supported-minus-emitted rules) | — |
| Hafs default vs `hafs` profile primary vectors (all 114 suras) | **bit-identical**; golden 4/4 | — |
| Sweep invariant/rule checks | tanwin-seat anomalies 0; overlay sākin `ى` madd 0; Susi `idghaam_shafawi`+`idghaam_kabeer` both 0; Duri yāʾ imala 0; face duplicates 0; face default-not-base 0; `ya_wasl_stop_bad` 0; Hafs/other structural invariants clean | — |

The independent module now has 43 tests. All 26 tests promoted in §9 plus the 9 newly promoted tests and 6 new fix/frozen-Hafs tests pass normally. The two new strict-xfail tests are `test_unresolved_residual_lexical_overmatch` and `test_unresolved_cross_ayah_silent_extended`; their exact failures are the false imala/taqlil flags and missing cross-ayah `silent` described below.

## 10.3 Resolution of the nine previous unresolved items (all listed tests now pass)

| Prior item | Final status | Independent evidence |
|---|---|---|
| DEF-01 partial: Warsh/Qalun tanwīn after yāʾ/wāw | **FIXED** | 4:45 `وليا`: `ي` has `fathatan`+`idghaam_ghunnah`; seat `ا` is state `None`, `silent`, no `madd_2`/idghaam/ikhfa. Full sweep non-Hafs tanwin-seat anomalies **0**. `test_unresolved_tanwin_after_ya_waw` passes. |
| DEF-04 regression: Duri final-yā imala on `أرني/إني` | **FIXED** | Duri 2:260/7:143 `أرني` and 27:29 `إني` have no `imala`/`taqlil`; sweep `duri_ya_imala` list **0**. Positive 114:1 `الناس` still `imala`. `test_unresolved_duri_final_ya_imala` passes. |
| DEF-07: Ibn Dhakwan 10:13 / lexical false imala | **FIXED for named words; PARTIAL family** | 18:1 `عوجا`, 110:2 `أفواجا`, 58:11 `درجٰت` have no imala; 10:13 `وجاءتهم` and 10:47 `جاء` have `imala`. `test_unresolved_ibn_dhakwan_false_imala` passes; however residual `جاء`-rule overmatch on `لجى`/`سجىٰ` remains (see §10.5). |
| Lexical `ران` overmatch on `القرآن/عمرٰن` | **FIXED** | Six profiles 83:14 `ران` has `imala`; 2:185 `ٱلقرءان` and 3:33 `عمرٰن` have no imala; full imala-word audit of those profiles shows only `ران` from this rule. `test_unresolved_ran_rule_false_imala` passes. |
| DEF-08 partial: Khalaf/Khallad 27:36 nūn idghām | **FIXED** | 27:36 both profiles: source nūn index21 has `idghaam_kabeer`, target nūn index22 has `kasra_shadda`; six overlays carry `ۦ`; Ruways/Rawh retain `idghaam_kabeer`; `test_unresolved_hamza_27_36_idgham` passes. |
| DEF-06 Susi local 79:41 spurious face | **FIXED** | Local `text_to_embedding(79,41)` faces `{}`; whole-sura `ٱلساعة` word (indices 726–731) has no optional faces; mapped Hafs 79:41 retains `hamza_ibdal` at index 13. Test strengthened to assert the whole-sura word is actually located and face-free (the old substring match would have missed `ٱلساعة`); passes. |
| DEF-03 Susi moving mīm→mīm shafawi duplicate | **FIXED** | 2:125 `إبرٰهۦم` mīm index47 has `idghaam_kabeer` only; 1:3 `ٱلرحيم` mīm has `idghaam_kabeer` only; sākin mīm 2:10 `قلوبهم` index7 has `idghaam_shafawi` only. Sweep Susi: 833 `idghaam_shafawi` vectors all `no_kabeer`; both flags **0**. Test passes. |
| DEF-06 low: Qunbul 1:6 face text/duplicates | **FIXED** | Qunbul 1:6 face index7 text is `ٱلسِّرَٰطَ`/`ٱلصِّرَٰطَ`, matching effective word skeleton; sweep face duplicates **0** all 20 profiles; Qunbul face-text mismatches **0** (was 49); default-not-base **0**. Test passes. |
| DEF-13 low: juncture metadata exposure | **FIXED** | `get_riwayah_info` returns `eight_to_nine_faces == ["waqf","sakt","wasl"]`, `juncture_faces`, and `basmala_juncture` for all 20 including Hafs; `test_unresolved_juncture_metadata_exposure` passes. |
| Extra residual from §9: Qalun/Warsh 9:12 `أئمة` | **FIXED** | `ئ` has `tas_heel` (Qalun also `idkhal`), no `taqlil`/`imala`; independent positive-control test passes. |

## 10.4 Hafs-review extended items and frozen legacy status

| Hafs-review item | Final status | Independent evidence |
|---|---|---|
| Item 7: overlay sākin `ى` diphthong false `madd_muttasil` | **FIXED** | All 12 overlays at 2:20/18:23 have no `madd_muttasil`/`madd_2` on sākin `ى`; Hafs/full packs clean; Khalaf/Khallad retain `sakt` on `شىء`/`لشاىء` sākin `ى` (2:20 index97, 18:23 index11). Sweep overlay sākin-ى madd anomalies **0**. New independent test passes. |
| Item 8: full-pack final long-vowel `ي` before `ٱ` | **FIXED (in-ayah); PARTIAL cross-ayah** | 7 full packs at 2:11/2:256: `في` final `ي` state `None`, flags `silent`+`madd_2`; stop variant drops `silent` and has `madd_2`; non-wasl control 2:10 `في` has `madd_2` and no `silent`; Hafs/overlays `فى` unchanged. However cross-ayah occurrences remain missing `silent` in all 19 non-Hafs (see §10.5). New independent test passes for in-ayah cases. |
| Items 3/13 related: start-variant rāʾ heaviness | **FIXED for 19 non-Hafs; Hafs frozen** | All 19 non-Hafs: 11:42/24:28/77:48/12:81/89:28 start with `أ kasra` and following r `sukun, isti=0`; 38:42 `أ damma` + r `isti=1`. Hafs default legacy retains `أ kasra` + r `isti=1` on those five and `damma`/heavy on 38:42, unchanged. New independent test covers both. |
| Frozen Hafs legacy documentation/characterization | **DOCUMENTED; legacy unchanged** | README `Frozen Hafs legacy observations` lists tatweel (811/812), ṣila (1,840 sughra/77 kubra), ayah-initial `hamzat_wasl` 220/220, 2:86 silent-wāw `madd_2`, extended farq. Hafs profile limitations list the four frozen items; all 19 non-Hafs profile limitations state the 10:51 farq scope. Implementation-report §9 documents fixes/limitations. Golden 4/4 and default Hafs vectors bit-identical across all 114 suras; prior frozen items remain as characterized (new test passes). |
| Extended madd farq 10:51 | **DOCUMENTED known limitation** | Hafs legacy first alif `madd_6`; 19 non-Hafs first alif `madd_2`/`madd_badal` (Warsh `madd_badal`); README and every non-Hafs profile limitation state out-of-MVP/no `madd_6`. No behavior change. |

## 10.5 Remaining defects and risks (final evidence)

### High — residual lexical overmatch in extended engine
`riwayat/engine.py:44–70` (`_key`) folds `ٰ`/`ى` to alif and deletes hamza; `riwayat/engine.py:73–98` (`_key_matches`) strips any single prefix in `"وفبلكس"` (lines 78–81) and accepts any suffix in `("هم","كم","تم",...,"ون","ات","ان","وا","ت")` starting at the stem (lines 82–98). This still produces **162 firm false imala/taqlil vectors across 11 profiles** (firm count excludes the 8 suspect `تراءت` matches noted below):

| Profile | Firm false vectors | False words / rules |
|---|---:|---|
| qalun | 19 | `هٰرون` 11 + `وهٰرون` 8 (rule `هار` -> false `imala`; e.g. local 2:246, pack hints None) |
| warsh | 57 | `هٰرون` 11 + `وهٰرون` 8 (rule `هار`); `سواء` 26 + `وسواء` 1 + `سوءا` 6 (rule `سوى` key collision); `سبلا` 4 + `بلٰؤا` 1 (rule `بلى` prefix/suffix; e.g. local 3:63, 4:109, 71:20, 44:32 with no taqlil hint) |
| duri_abu_amr | 20 | `هٰرون` 11 + `وهٰرون` 8; `سترا` 1 (local 18:87, hints None) |
| susi | 20 | `هٰرون` 11 + `وهٰرون` 8; `سترا` 1 (local 18:87) |
| abu_al_harith | 20 | `هٰرون` 11 + `وهٰرون` 8; `سترا` 1 (18:90) |
| duri_kisai | 20 | `هٰرون` 11 + `وهٰرون` 8; `سترا` 1 (18:90) |
| khalaf_an_hamza | 1 | `سترا` 1 (18:90) |
| khallad | 1 | `سترا` 1 (18:90) |
| ishaq | 1 | `سترا` 1 (18:90) |
| idris | 1 | `سترا` 1 (18:90) |
| ibn_dhakwan | 2 | `لجى` 1 (24:40), `سجىٰ` 1 (93:2) (rule `جاء`, prefix `ل/س` stripping) |
| **Total** | **162** | **11 profiles** |

Additional suspect matches requiring scholarly review: `تراءت` (8:48/8:49, 8 profiles with rule `ترى`) matches via suffix `ت`; adding it gives 170. Concrete failing examples: Qalun 2:246 `هٰرون` flags `{'imala','madd_2'}`; Warsh 3:63 `سواء` `taqlil` with hints None; Warsh 4:109 `سوءا` with hints None; Warsh 71:20 `سبلا` hints None; Duri 18:87 `سترا` hints None; Ibn Dhakwan 24:40 `لجى`. New strict-xfail test `test_unresolved_residual_lexical_overmatch` encodes representative cases and fails on these flags under `--runxfail`.

Root cause and fix direction: stop matching by indiscriminate prefix/suffix and hamza/ى/ٰ folding; require exact anchor/word skeleton or explicit attested inflection table, and do not let `_key` collapse `سواء/سوءا` into `سوى`, `هارون` into `هار` + `ون`, `سترا` into س+`ترى`, or `لجى/سجى` into ل/س+`جا`. The developer's round-2 tests and `test/test_riwayat_hafs_review_fixes.py` do not cover these residual collisions. `docs/riwayat/implementation-report.md` §8 DEF-07 wording ("removed generic suffix/substring matching ... stops ...") overstates the result.

### Medium — extended cross-ayah `silent` before next-ayah hamzat waṣl
`riwayat/engine.py:1067–1073` sets `silent` only when `ti + 1 < n` and the immediate token is `ٱ`; it does not consult `next_ctx`/`_next_token_after_word` (unlike `madd_munfasil` at `:829–835`). Since ayahs are computed with `next_text` context and the tokens list is per-ayah, all **19 non-Hafs** profiles miss `silent` on final long-vowel `ى/ي` at 10–12 ayah-end positions each (216 vectors total; e.g. Qalun/Warsh Hafs 20:4 source local 20:3 `ٱلعلى` -> next `ٱلرحمٰن`, flags `madd_2` only; Hafs single/whole 20:4 has `madd_2,silent` and test `test_cross_ayah_silent_alif` expects it; Warsh 87:1 `ٱلاعلي` -> 87:2 `ٱلذى`; 92:15 etc.). Stop variants already retain `madd_2`, so this is a primary waṣl-context omission; Hafs legacy has the expected `silent` (its 2:178/47:25 pause-mark cases are a separate pause-barrier behavior; 79:16 `طوى` is a tanwin seat with `silent` only, expected). New strict-xfail test `test_unresolved_cross_ayah_silent_extended` fails on all 19 non-Hafs. Fix by using next-ayah first token in the silent rule when at ayah end (mirroring madd_munfasil context); secondary stop un-silencing already handles `ا/ى/ي` (verified for in-ayah item 8).

### Low — optional-face metadata text residual
After Qunbul face-text/duplicate fixes, 10 face-text entries still differ from the effective word skeleton: Hisham 1 (59:137 `يكون` vs `يَكُونَ دُولَةً`), Ibn Wardan 5 (2:5901 `يمل` vs `يُمِلَّ هُوَ`, 4:461 `تبت` vs `تُبْتُ لَانَ`, 4:2124 `مومنا` vs `مُؤْمِنًا`, 20:1303 `تاتهم` vs `تَأْتِهِم`, 28:989 `ثم` vs `ثُمَّ هُوَ`), Ibn Jammaz 4 (same except 20:1303). These are phrase-level/orthographic source strings; no duplicate entries, invalid flags, or default-not-base mismatch remain. Treat as low-priority metadata provenance cleanup, not a release blocker compared with the two extended defects above.

### Documentation and provenance check
README/profiles/implementation-report accurately document frozen Hafs legacy items and extended farq limitations; protected files were not modified by the tester. No raw/unlicensed data is in the packaged tree (only normalized gz/json packs, overlays, manifest/NOTICE/sources; `git status --ignored` shows only plain Hafs test-materialized files from the legacy harness, not raw dumps). Legal/scholarly review remains not completed; QD1 snapshot provenance/licensing gaps are recorded in NOTICE/sources as before. Update implementation-report §8 DEF-07 overclaim after fixing the lexical matcher.

## 10.6 Recommendation

**NO-SHIP / FAIL until the residual lexical overmatch is fixed** (High; 162 false imala/taqlil vectors across 11 profiles, plus scholarly review of `تراءت`); fix the cross-ayah `silent` gap for extended profiles before release as well (Medium; 216 vectors across 19 non-Hafs). After fixes: re-run the independent module (`--runxfail`), promote/remove the two new strict xfails, rerun full pytest, golden, verifier, deterministic rebuild checks, and the full 20-riwayah sweep/audit. The 9 previously unresolved items and the Hafs-review extended fixes are verified; frozen Hafs legacy items and extended farq are documented and should remain versioned-contract decisions rather than silent changes.

---

# 11. Final sign-off after round 3 (2026-12-31, final)

The historical sections above are preserved unchanged. This section records the final independent re-verification of the developer's round-3 fixes after promoting the two §10 strict-xfail tests and adding independent round-3 coverage. Snapshot: 2026-12-31 ~19:15 EET. Only `test/test_riwayat_independent_acceptance.py`, this report, and a short appended status note to `docs/riwayat/hafs-defect-review.md` were modified by the tester; no production/data/README/research/architecture/implementation-report files changed by the tester.

## 11.1 Fresh verdict

**PASS WITH ISSUES — SHIP v2.3.0 with one low-severity documented residual edge case; no High/Medium defects remain.**

All nine round-2/§9 items and all §10 residuals except one low edge case are independently verified fixed. The single remaining defect is a 4-target cross-ayah `silent` omission for the final dagger alif `ٰ` in the farsh form `طُوَىٰ` (79:16 → 79:17 `ٱذْهَبْ`) in four overlays (Ibn Wardan, Ibn Jammaz, Ruways, Rawh). The developer's stated cross-ayah audit "691 targets, 0 missing" is incomplete: the independent audit finds **695 targets (659 non-Hafs + 36 Hafs), 691 passing and 4 missing** (all four dagger-alif targets); the 691 figure equals the passing count, indicating the 4 `ٰ` targets were not enumerated.

## 11.2 Final commands and results

| Command / check | Final result | Time |
|---|---|---|
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py` (46 tests) | **45 passed, 1 xfailed** (new low-residual strict xfail) | 18.85 s |
| `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail` | **45 passed, 1 failed** (only the new low-residual assertion) | 18.79 s |
| `.venv/bin/pytest -q test --ignore=test_riwayat_independent_acceptance.py` / developer suite | **271 passed** | — |
| `.venv/bin/pytest -q` (full tree, 317 tests) | **316 passed, 1 xfailed** (0 failed) | 59.72 s |
| `.venv/bin/pytest -q test/test_hafs_golden.py` | **4 passed** | 4.73 s |
| `.venv/bin/python scripts/verify_riwayat_packs.py` | **OK — new packaged data 6.90 MB; total 17.71 MB** | — |
| `.venv/bin/python scripts/build_hafs_packs.py --check` | **RC 0 — deterministic** | — |
| `.venv/bin/python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check` | **RC 0 — deterministic** | — |
| `.venv/bin/python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check` | **RC 0 — deterministic** | — |
| Independent full sweep 20 profiles × 114 suras | **2,280 sura embeddings; 6,803,151 vectors; 0 errors**; 354.56 s | — |
| Independent actual local-ayah count (`sum(len(e.quran[s]))`) | **124,608** (118,372 non-Hafs + 6,236 Hafs) | — |
| Independent emitted-rule audit (primary + stop/start secondary vs `supported_rules`) | **20/20 exact** (19/19 non-Hafs plus Hafs; no diffs) | — |
| Independent imala/taqlil audit | **5,237 non-Hafs vectors** (2,073 `imala` + 3,164 `taqlil`), **0 false-class vectors** | — |
| Independent cross-ayah silent audit | **695 targets (659 non-Hafs + 36 Hafs); 691 pass; 4 missing (all dagger-alif `طُوَىٰ` overlays); 0 stop-bad** | — |
| Optional-face audit (full sweep) | face text skeleton mismatches **0**, duplicate entries **0**, default-not-base **0**, invalid flags/schema **0** | — |
| Other invariants | tanwin-seat anomalies **0**; overlay sākin-ى madd **0**; Susi both `idghaam_shafawi`+`idghaam_kabeer` **0**; Duri yāʾ imala **0**; Hafs golden 4/4 and default vectors bit-identical | — |

## 11.3 Resolution of §10 residuals

| §10 issue | Final status | Independent evidence |
|---|---|---|
| **High** residual lexical overmatch (162 false vectors / 11 profiles) | **FIXED** | `_lex_key`/`_key_matches` strict skeleton (`riwayat/engine.py:73–153`). Sweep emits 0 false-class vectors (`هارون/وهٰرون`, `سواء/وسواء`, `سوءا`, `سبلا`, `بلٰؤا`, `سترا`, `لجى/سجىٰ`, `وجيء` all absent). Structural rule scan shows exactly intended matches: Harun gone (rule `هار` matches only `هار` 1); Warsh `سوى` only سوى/فسوى (no سواء/سوء), `بلى` only بلى (22); `ترى` no سترا/تراءت; Ibn Dhakwan `جاء`/`جاءت`/`جاءو` only جاء-family forms. True positives retained: Ibn Dhakwan 10:13 `وجاءتهم`, 10:47 `جاء`, 3:184 `جاءو`, 4:62 `جاءوك`, 39:71 `جاءوها`, 19:43 `جاءنى`; Warsh 2:2 `هدى`, 11:41 `مجريٰها`, 17:72 `أعمىٰ`, 9:109 `هار`; 83:14 `ران` (six profiles); Abu al-Harith/Duri Kisai qaf ishmam `سىء` (11:77/29:33) and `وجاىء` (39:69/89:23); Khalaf `ترىٰنى` 7:143. Scholarly-suspect `تراءت` not emitted in any profile and recorded in all 19 non-Hafs profile limitations (`pending review`). |
| **Medium** extended cross-ayah `silent` (216 missing vectors) | **FIXED for 691/695 targets; low residual 4** | Engine now consults next-ayah context (`engine.py:1128–1137`). All 19 non-Hafs 20:4 `ٱلعلى` primary have `silent`+`madd_2`; stop variants clear `silent`/keep `madd_2`. Independent ayah-boundary audit: 695 targets, 691 pass, 0 stop-bad; only four dagger-alif `طُوَىٰ` targets remain (below). Whole-sura `ya_wasl_missing_silent` sweep has no unexpected misses (only tanwin-seat `طوى` silent-only rows in profiles where that is expected). |
| **Low** optional-face text metadata mismatches (10 entries) | **FIXED** | Full sweep optional-face text skeleton mismatches **0**, duplicates **0**, default-not-base **0**; prior 10 entries (Hisham 59; Ibn Wardan/Jammaz 2/4/20/28) aligned; independent test scans those suras and passes. |
| **Docs** §8 DEF-07 overclaim | **FIXED (except §10 target-count note)** | §8 row corrected to "Partially fixed in round 2; completed in §10"; old "removed generic suffix/substring matching" claim absent; §10 added with evidence/residuals. README frozen-Hafs and profiles farq/`تراءت` limitations accurate. §10's "691 targets, 0 missing" should be corrected to 695 targets / 4 missing dagger-alif cases. |
| **Qalun supported_rules honesty** | **FIXED** | Qalun `supported_rules`, `rule_confidence`, `rule_citations` are equal 24-entry sets without `imala`; sweep Qalun primary `imala_vectors` **0** (only `taqlil` vectors 3: `هار` plus 2 raw forms). Qalun 9:109 primary `هار` is `taqlil`; optional face exists with `taqlil` default + `imala`/`fath`; emitted-rule audit 19/19 non-Hafs exact (20/20 with Hafs). |

## 11.4 Remaining defect (not deferred) and explicitly deferred/scholarly items

**Remaining low-severity defect (fix in next patch; not a core blocker):**
- **Cross-ayah `silent` on final dagger alif `ٰ` in four overlay farsh forms:** 79:16 local word `طُوَىٰ` (Ibn Wardan, Ibn Jammaz, Ruways, Rawh) ends with tokens `ى` and `ٰ`; the final vector (letter `ٰ`, state `None`) carries `madd_2` but no `silent`, followed by 79:17 `ٱذْهَبْ` (hamzat waṣl). Sibling overlays/full packs carry `silent` (or tanwin-seat `silent`) on 79:16. Root: `riwayat/engine.py:1128–1137` only checks `t.letter in ("ا","ى","ي")`, omitting `ٰ`; the developer's target audit also omitted these four `ٰ` targets (695 vs 691). Evidence: `test_unresolved_cross_ayah_silent_dagger_overlays` (strict xfail); 4 of 695 cross-ayah targets; stop variants are fine (`madd_2`, no `silent`). Fix: include `ٰ` (and review dagger-alif carrier/tanwin context) in silent/target enumeration; update implementation-report §10 count.

**Explicitly deferred/scholarly/contract items (documented, not defects):**
- Frozen Hafs legacy items by v2.2.1 bit-identical contract: tatweel word splitting, missing primary ṣila madd flags, missing ayah-initial `hamzat_wasl`, 2:86 silent-wāw `madd_2`, Hafs start-variant rāʾ frozen; extended madd farq 10:51 remains out-of-MVP (`madd_2`/`madd_badal` vs Hafs `madd_6`) — documented in README/profile limitations/implementation-report §9.
- Scholarly-suspect `تراءت` (8:48–49) intentionally not emitted pending review, documented in all 19 non-Hafs profile limitations.
- Deferred scope unchanged: full Hamza/Hisham waqf-on-hamza, general rawm/ishmām stop styles, full farsh/idghām/imala/muqattaat-length/yāʾāt catalogs, hāʾ al-sakt stop additions, Kisa'i hāʾ al-taʾnīth stop, scholarly sign-off, and legal review (QD1 snapshot provenance gaps recorded in NOTICE/sources). Optional-face source phrase distinctions are recoverable from QD1 IDs; no skeleton mismatches/duplicates/default mismatches remain.
- No raw/unlicensed data in packaged tree; protected files untouched; no remaining High/Medium defects found.

## 11.5 Recommendation

**SHIP v2.3.0 (PASS WITH ISSUES).** The release has no High/Medium correctness blockers; all prior defects and the round-3 lexical/cross-ayah/face/Qalun/docs items are verified. Track the four-vector dagger-alif cross-ayah `silent` gap as a low-severity follow-up patch (include `ٰ` in the silent rule/target audit and correct the §10 target count), and complete legal/scholarly review before redistribution or commercial use as documented.
