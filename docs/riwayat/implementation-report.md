# 20-Riwayah Implementation Report

Date: 2026-12-31
Package: `tajweed-embeddings` **2.3.0** (Hafs legacy frozen at v2.2.1 output)

## 1. Summary

Implemented the full 20-riwayah support model from `docs/riwayat/architecture.md` and
`docs/riwayat/research.md`:

* **20 canonical riwayat of the 10 qira'at** — **8 full-text packs** (`hafs` legacy +
  `shubah`, `warsh`, `qalun`, `bazzi`, `qunbul`, `duri_abu_amr`, `susi`) and **12
  rule-profile / farsh overlays** (`hisham`, `ibn_dhakwan`, `khalaf_an_hamza`,
  `khallad`, `abu_al_harith`, `duri_kisai`, `ibn_wardan`, `ibn_jammaz`, `ruways`,
  `rawh`, `ishaq`, `idris`). Overlays are not full Uthmani texts; they use the Hafs
  base with Hafs/Kufi ayah numbering (`ayah_numbering="hafs"`), curated/Tier-B word
  operations, rule ops, and optional/khulf faces metadata. Public docs state the 8 full +
  12 overlay support levels and do not claim all 20 are full texts or treat 20 riwayat
  as twenty distinct qira'at.
* **Hafs backward compatibility:** the default `TajweedEmbedder()` path is unchanged
  (86 dims, 23 sorted rules, `hafs-legacy-1`, same objects and algorithms). The golden
  snapshot (`test/golden/hafs_golden.npz` + `.json`, captured before production edits)
  and all 184 pre-existing tests pass unchanged.
* **Extended layout:** `riwayat-extended-20` — 97 dims, 34 rules in fixed order: the
  legacy 23 in their exact order, then `madd_badal`, `silat_mim_jam`, `naql`,
  `hamza_ibdal`, `idghaam_kabeer`, `taqlil`, `lam_taghliz`, `sakt`,
  `ha_kinaya_sukun`, `idkhal`, `ha_kinaya_damma`.
* **Engine:** profile-driven `RiwayahRuleEngine` for hints, two-hamza policies, madd
  classification/priority, nūn/mīm/tanwīn core, extended idghām, muqattaat, sakt,
  ishmām, hāʾ al-kināya, ṣilat mīm, imala/taqlil, Warsh rāʾ/lam extras, overlay rule
  ops, optional faces, rule metadata, and cross-ayah cross-start/override propagation.
* **Secondary waqf/ibtidāʾ:** `RiwayahSecondaryEmbedder` wraps the untouched legacy
  `SecondaryPhonemeEmbedder` and patches naql restoration, idghām restoration, silat
  mīm stops, cross-ayah starts, and stop/start restore maps.
* **Data & tooling:** normalized full packs (7 gz), 12 overlay JSONs, `MANIFEST.json`,
  `NOTICE.md`, `sources.json`, `profiles.json`, `curated_ops.json`, raw/QD1 fixtures,
  build scripts, offline verifier, and new test modules.

## 2. Artifacts and files

### New production modules
* `src/tajweed_embeddings/riwayat/registry.py` — 20 IDs/order, aliases/Arabic
  normalization, 10 qira'at registry, support metadata, conflicts, errors.
* `src/tajweed_embeddings/riwayat/layout.py` — `hafs-legacy-1` / `riwayat-extended-20`.
* `src/tajweed_embeddings/riwayat/data.py` — offline `load_hafs_data` (plain or
  sha256-verified gz), cached profile/manifest/sources loaders, `PackStore`,
  `OverlayStore` (cleanup, word ops, effective text, base-token mapping), mapping
  helpers, `validate_manifest`.
* `src/tajweed_embeddings/riwayat/normalize.py` — raw KFGQPC/Quranpedia normalizer
  (glyphs, hamza seats/encodings, wasl, taqlil/imala markers, naql/ibdal hints,
  pause maps), canonical charset audit, QD1 canonicalizer/skeleton/placeholder.
* `src/tajweed_embeddings/riwayat/engine.py` — `parse_canonical`, `RuleResult`,
  `RiwayahRuleEngine`, `RiwayahRulesProvider`.
* `src/tajweed_embeddings/riwayat/sifat.py` — `RiwayahSifatEditor` (base delegation +
  Warsh rāʾ tarqīq / lām taghlīẓ).
* `src/tajweed_embeddings/riwayat/secondary.py` — `RiwayahSecondaryEmbedder`.
* `src/tajweed_embeddings/riwayat/__init__.py` — exports.

### Modified production files
* `src/tajweed_embeddings/__init__.py` — version 2.3.0 + exports.
* `src/tajweed_embeddings/embedder/tajweed_embedder.py` — `(riwayah, data_dir)`
  constructor, legacy branch, non-Hafs init, lazy effective quran, rule-result
  dispatcher, extended `_embed_segment` plumbing, new helpers (`available_riwayat`,
  `madd_count`, `riwayah_ayahs_for_hafs`, `hafs_ayahs_for`, `optional_faces`).
* `src/tajweed_embeddings/embedder/embedding.py` — additive attrs + offset propagation.
* `src/tajweed_embeddings/embedder/cli.py` — `--riwayah`, `--list-riwayat`, optional
  `--sura` (manual required check, exit 2), error handling.
* `test/conftest.py` — additive plain-Hafs materialization from gz when missing +
  `emb_riwayah` factory.
* `pyproject.toml` — version 2.3.0 and package-data globs.
* `README.md`, `ROADMAP.md`, `src/tajweed_embeddings/rules_gen/README.md` — public
  wording/limitations.

Untouched as required: `secondary_embedder.py`, `sifat_editor.py`,
`harakat_embedder.py`, `letters_embedder.py`, `sifat_embedder.py`,
`tajweed_rules_embedder.py`, `rules_gen/*` production files, `util/*`,
`data/sifat.json`, `LICENSE`, existing test files (only conftest modified),
`docs/riwayat/research.md`, `docs/riwayat/architecture.md`, `docs/riwayat/archive/*`.

### New data/scripts/tests
* `scripts/build_hafs_packs.py`, `scripts/build_riwayat_packs.py`,
  `scripts/build_riwayat_overlays.py`, `scripts/verify_riwayat_packs.py`,
  `scripts/capture_hafs_golden.py`.
* `src/tajweed_embeddings/data/hafs/{quran.json.gz,tajweed.rules.json.gz,MANIFEST.json}`.
* `src/tajweed_embeddings/data/riwayat/{MANIFEST.json,NOTICE.md,sources.json,profiles.json,curated_ops.json}`,
  `packs/*.json.gz` (7), `overlays/*.json` (12).
* `test/golden/hafs_golden.{npz,json}`, `test/test_hafs_golden.py`.
* `test/fixtures/{riwayat_raw_samples.json,qd1_samples.json,fixture_provenance.json}`.
* New test modules: `test_riwayat_registry.py`, `test_riwayat_layout.py`,
  `test_riwayat_data_integrity.py`, `test_riwayat_normalizer.py`,
  `test_riwayat_overlays.py`, `test_riwayat_rules_matrix.py`,
  `test_riwayat_invariants.py`, `test_riwayat_secondary.py`,
  `test_riwayat_profiles_provenance.py`, `test_cli_riwayat.py`.

## 3. Data sources, provenance, notices

* **Quranpedia.net** dumps (version 2026-12-29): normalized/derived full texts for the
  7 non-Hafs packs (mushafs 4–10), credited with version and link in `NOTICE.md`;
  `sources.json` pins manifest/LICENSE hashes and per-dump hashes.
* **qiraat-dataset (Mohcine El Harras)** snapshot: Tier B farsh derived overlays under
  CC BY 4.0 (dataset structure/derived JSON; scripts MIT); modified representation
  statement and attribution in `NOTICE.md`; all snapshot hashes pinned in `sources.json`.
* **Tanzil Hafs** + legacy `wasl-4` spans remain the unchanged Hafs basis.
* **Quranpedia `qiraat.json.gz`** version 2026-12-26 was used only for ground-truth
  cross-checking/citations (stats: 3,456 / 111 surahs / 116,919 mentions; missing
  95/103/113) and is **not bundled**.
* **Not used / not bundled:** `mosakrm0/thetenqiraaat`, Quran Foundation API, raw QD1
  snapshot tree, raw dumps. Only normalized packs/overlays, manifests, notices, and
  small test fixtures are shipped.
* **Legal/scholarly caveat:** legal review and scholarly review are not complete;
  manifest `scholarly_review={"status":"not_reviewed","date":"2026-12-31","open_items":[...]}`
  and `NOTICE.md` record this and the deferred items.

## 4. Acceptance status (A/D/I/M/S/P)

* **A-01..A-16:** implemented — registry/aliases/errors, layout constants, madd policy
  table, metadata/optional faces, CLI, exports, offline construction/data_dir.
* **D-01..D-13:** implemented — manifest/hash verification, Hafs plain/gz offline
  loading, 7 full packs (counts 6214/6218/6220/6236), 12 overlay validity/effective
  text/coverage (matched 2259, skipped pause-span 4, unmapped/placeholder 11 of 2270),
  canonical charset zero unknowns, size budget, profiles/provenance.
* **I-01..I-15:** implemented and tested over representative corpus for all 20
  (shape/slices/one-hot/triggers/vector counts/words/realize/extend/determinism/
  round-trip/metadata/mapping; 20×20 distinct signatures + non-Hafs differ from Hafs).
* **M1–M30:** High/core rules implemented and tested (M14 Hafs regression; M1–M13,
  M15–M26 core, M29 muqattaat, M30 farsh batch). M27 (waqf on hamza) documented
  deferred; Medium/verify-from-data adjustments recorded in profiles/conflicts and
  `fixture_provenance.json` (`verify_from_data: true`).
* **S-01..S-18:** High/core secondary gates implemented and tested (S-01..S-09,
  S-12, S-16 silah stop, S-17, S-18). S-10/S-11/S-13/S-14/S-15 are documented
  deferred/stretch in profiles/limitations and not claimed.
* **P-01..P-10:** implemented — citations/confidences for every supported rule,
  optional-face schema/provenance, conflicts, honesty/support summary 8 full + 12
  overlays, no raw/unlicensed data, scholarly review field, fixture provenance table.

## 5. Data-backed adjustments / deviations / limitations

* **Susi raw-marker conflicts:** Susi 11:41 base `taqlil` (raw 065C) with optional
  `imala` face and conflict note; Susi 17:72 base `taqlil`; Susi 10:1/19:1/20:1 raw
  065C taqlil; Susi 67:3 raw 065C taqlil overridden to `imala` by profile
  `taqlil_as_imala_words=['ترى']` to match M12 (recorded in this report; see
  `fixture_provenance.json`). Susi 2:24/9:109 raw taqlil vs Q2 imala is recorded in
  profile conflicts (base remains raw taqlil).
* **Duri:** 17:72 base imala raw hint on first occurrence plus profile word rule
  `أعمى` so both 17:72 occurrences carry imala. Duri 39:7 duplicate/conflict recorded.
* **Warsh:** 2:6 base ibdal face (raw) + optional tashil face; 68:1 base idgham + optional
  izhar face; 2:125 lām taghlīẓ for `مُصَلًّى` handled with tanwin-seat spelling;
  111:3 conflict deferred/exception. Raw Warsh 2:24/17:72 optional faces recorded.
* **Qunbul:** 1:6/1:7 raw sīn base with optional ṣād face; 52:37 sīn (matches
  Hafs/Hisham Q2 split).
* **Overlay materializations:** 18:1 curated word op restores canonical tanwin
  (`عِوَجَا`→`عِوَجًا`, fatḥatān on the jīm before the silent seat alif) for all
  overlays so non-Hafs ikhfa at qāf is represented in effective text/vectors; 2:14
  Abu Ja'far moved-hamza ibdal curated rule op added;
  7:44/2:85/3:81/10:50/33:53/9:109/90:7/99:7/43:68 etc. via curated/Tier-B ops.
* **Abu al-Harith 2:85:** the verse reads `يَفْعَلُ` (moving lām) while M24 cites the
  `يَفْعَلْ ذَٰلِكَ` phrase; the generated engine rule applies idghām to final lām of
  `يفعل` before `ذلك` in both sākin/moving cases, and is negative for Duri.
* **Hafs legacy:** `hafs-legacy-1` output is bit-identical to v2.2.1; legacy pause/tasheel
  behavior (including the marker at 41:44 and ayah-end pause overwrite behavior) is
  preserved by the golden snapshot and not re-modeled.
* **Deferred (documented in profiles/README/manifest):** full Hamza/Hisham waqf on
  hamza, general rawm/ishmām stop styles, full farsh/idghām/imala/muqattaat-length
  catalogs, full yāʾāt/iḍāfa, hāʾ al-sakt stop additions (S-10/11/14/15), Kisa'i hāʾ
  al-taʾnīth stop (S-13), waqf-sākin lām taghlīẓ two-face, scholarly/legal review.

## 6. Verification commands and results

Final verification (2026-12-31, after §9 re-verification and Hafs defect review follow-up):

```text
.venv/bin/pytest -q test --ignore=test/test_riwayat_independent_acceptance.py
    # 268 passed in ~39 s (184 original + 84 developer riwayat/Hafs-review tests, including golden)
.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail
    # 35 passed
.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py
    # 26 passed, 9 XPASS(strict) until the tester promotes the 9 unresolved repro tests
.venv/bin/pytest -q test/test_hafs_golden.py
    # 4 passed
.venv/bin/python scripts/verify_riwayat_packs.py
    # verify_riwayat_packs: OK (new packaged data 6.89 MB; total 17.70 MB)
.venv/bin/python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check
    # Riwayat full packs are up to date (deterministic rebuild matches)
.venv/bin/python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check
    # Riwayat overlays are up to date (deterministic rebuild matches)
.venv/bin/python scripts/build_hafs_packs.py --check
    # Hafs packs are up to date (deterministic rebuild matches)
Full-Quran embedding sweep (all 20 riwayat, every ayah, vector shape/finite/words coverage):
    # zero errors; 124,608 ayahs total = 118,372 non-Hafs + 6,236 Hafs
Emitted-rule audit (full-Quran primary flags + secondary-only madd_246):
    # 19/19 non-Hafs profiles exact match to supported_rules (Hafs legacy unchanged)
```

Sizes: new packaged data (hafs gz + riwayat) ≈ 6.89 MB (< 8 MB budget); total packaged
data ≈ 17.70 MB (< 25 MB budget). All 20 construct offline; no network/subprocess/writes
in constructors; Hafs golden passes before and after refactor.

## 7. First-round post-test fixes (independent acceptance report DEF-01..DEF-13)

Independent testing (`docs/riwayat/test-report.md` §4) failed v2.3.0 on 15 strict-xfail
repro tests. The defects DEF-01..DEF-13 and weak developer assertions were addressed
here; the §9 re-verification then found partial residuals (oldest defects had broader
corpus cases), which are fixed in §8 below. The protected independent module, report,
research/architecture and archive docs were not modified.

| Defect | Status | Fix and evidence |
|---|---|---|
| DEF-01 tanwīn on silent seat | Fixed | `engine.py` remaps fatḥatān from a silent `ا/ى` seat to the preceding consonant (haraka override on consonant, seat silent; no seat `madd_2`/idghām/ikhfāʾ). Curated `farsh_18_1_tanwin` now writes canonical `عِوَجًا`; all overlays rebuilt. Evidence: Warsh/Qalun 2:2 `هُدًى` flags on د, seat silent; all 12 overlays 18:1 `عِوَجًا` ikhfa on ج, seat no madd_2; `test_postfix_regressions`, independent tanwin test. |
| DEF-02 muqattaat detection | Fixed | `engine.py` detects valid muqattaat word keys (incl. initial `أ` → `ألم/ألر/ألمص/ألمر`), stops at non-inventory words (`ما` no longer swallowed), and handles 42:2 `عسق` plus merged 42:1+2 (`حم عسق`). Abu Ja'far sakt applies to 42:2 tokens too. Evidence: Qalun/Warsh 13 initial-أ surahs have madd_6; 20:1 `ما` negative; 42:2/42:1 `عسق` madd_6 and Abu Ja'far sakt; `test_m18_m29_abu_jafar_muqattaat`, independent tests. |
| DEF-03 Susi nūn→lām/rā kabīr | Fixed | General Susi kabīr detector now reclassifies hinted bare nūn→ل/ر from generic nūn core to `idghaam_kabeer`, clears core `idghaam_no_ghunnah` flags/cross entries, and restores hinted fatḥa at stop. Evidence: Susi 4:115 `تبين`, 22:39 `أذن` have `idghaam_kabeer`, stop state fatha; independent test. |
| DEF-04 long-ā `ي` carrier | Fixed | Normalizer resolves taqlil/imala markers to final long-ā yāʾ (word-final bare/sukūn `ي`) and adds missing fatḥa on the preceding consonant; internal yāʾ (Shubah muqattaat `كهيعص`) is not treated as carrier. Engine `_is_carrier_token`/`_find_carrier` classify final long-ā `ي` as carrier (madd_2). Warsh/Susi packs rebuilt and raw-sample fixture refreshed. Evidence: Susi 18:17 `وتري` flag on `ي` only, Warsh `ٱليْ`/`واليْ`, Shubah 19:1 still imala on ه/ي; independent test. |
| DEF-05 supported_rules honesty | Fixed | Full-Quran emitted-rule audit for all 19 non-Hafs riwayat was run (primary flags plus secondary-only `madd_246`); each profile's `supported_rules`, `rule_confidence`, `rule_citations` regenerated from that audit; overlay top-level `supported_rules` synced via rebuild. Removed stale overclaims (e.g. Qalun/Bazzi/Qunbul `idghaam_mutaqaribayn`, Ruways/Rawh `ha_kinaya_sukun`, Ruways `taqlil`, Hisham optional-face-only `tas_heel` from primary list) and added omissions (Shubah/Rawh/Warsh/Qalun/Susi imala/taqlil/idghām/hamza_ibdal, Ibn Dhakwan tas_heel, 2:13 hamza_ibdal for Qalun/Bazzi/Qunbul/Duri/Ruways). Re-audit found zero supported_rules vs emitted diffs; README "not overclaimed" wording removed. |
| DEF-06 optional faces | Fixed | Engine catalog matching improved (definite-article/long-vowel/orthographic/multiword first-word matching, no word-0 fallback), positive default-face flags matched against base flags (with whole-ayah fallback), rule-specific targets for small_seen/imala-muqattaat/hamza_ibdal/sakt/idghām, and face flag keys sanitized to layout rules. Profiles fixed: Qunbul `small_seen` uses metadata not invalid `small_seen` flag; Qalun 19:1 imala targets ه/ي; Susi 79:41 hamza_ibdal targets replacement alif; Khalaf/Khallad 10:51 sakt targets lām; Duri 39:7 default is silah matching base `يرضهۥ`; Qalun 9:109 default taqlil matching raw base (imala/fath faces); Qalun optional ṣilat-mīm default face matches base `silat_mim_jam`. Curated `farsh_9_109_juruf` no longer applies to Hisham so Hisham 9:109 base is `جُرُفٍ` matching default khulf face. Overlay builder reconciles khulf default faces with final effective text and fixes `base_to_eff_index` mapping later ops. Evidence: independent optional-face/Hisham tests, `test_postfix_regressions`, synthetic optional-face audit (valid flags, rule targets, base/default agreement). |
| DEF-07 Ibn Dhakwan 10:13 | Fixed | `_key_matches` handles conjunction-prefixed inflected forms with pronoun suffixes for non-`ال` lexical stems (`وجاءتهم` matches `جاءت`). Evidence: Ibn Dhakwan 10:13 imala; independent test. |
| DEF-08 27:36 second word | Fixed | Added curated word op `farsh_27_36_atumiddunani_ya` (`أَتُمِدُّونَنِ`→`أَتُمِدُّونَنِۦ`) for Ibn Wardan, Ibn Jammaz, Khalaf ʿan Hamza, Khallad, Ruways, Rawh; overlays rebuilt. Evidence: all six overlays carry yāʾ (`ۦ`) in `أتمدوننۦ`; independent test. Hafs/Shubah/Kisa'i/Ibn Amir/Khalaf al-Ashir deletion preserved. |
| DEF-09 Ya'qub 72:4 false hā | Fixed | `after_sakin_ya` hā-damma condition now requires third-person pronoun suffix semantics: excludes first-person `نا` (root hāʾ in `سَفِيهُنَا`), while allowing م/نه plural/dual/feminine suffixes. Evidence: Ruways 72:4 word has no `ha_kinaya_damma`; independent test. |
| DEF-10 Ya'qub whitelist idghām | Fixed | Engine implements all advertised event types (`ba_ba`, `nun_nun`, `ta_ta`, `kaf_kaf`) within-word or cross-word per event; profile refs corrected to actual Hafs locations (`53:55 تَتَمَارَىٰ`, `20:33 نُسَبِّحَكَ كَثِيرًا`). Evidence: Ruways 4:36/23:101/27:36/34:46/53:55/20:33 and Rawh 4:36/27:36 all emit `idghaam_kabeer`; `test_postfix_regressions`. |
| DEF-11 README/ROADMAP stale claims | Fixed | Rewrote README self-bootstrap/first-run/Tanzil/writable/regeneration claims to offline packaged read-only data; removed "not overclaimed"; updated ROADMAP packaging as completed offline/read-only and replaced stale v3 "Warsh/Qālūn from Tanzil or QUL" plan with shipped v2.3 bounded support + deferred full texts. Evidence: independent docs test, `test_postfix_metadata_honesty_conflicts_and_docs`. |
| DEF-12 Arabic alias `دوري` | Fixed | Added plain `دوري` to `duri_abu_amr` aliases; `الدوري`, `duri`, `duri_kisai` remain resolved/distinct. Evidence: independent alias test and developer provenance test. |
| DEF-13 conflicts, juncture, provenance | Fixed | Added explicit conflict entries for Susi 79:41 (general ibdāl vs QD1/Q2 absence), 90:7 (QD1 Abu Ja'far fatḥa/non-shadda vs Q2/research bāʾ shadda), and 8→9 three juncture faces; all profiles carry explicit `features.juncture_faces`, `eight_to_nine_faces`, `basmala_juncture` (exposed via `riwayah_info`); manifest conflicts updated via rebuild. `fixture_provenance.json` duplicate M2 renamed M2b and M14/M27/M28 entries added. Evidence: developer provenance test, manifest conflict audit. |
| Weak developer tests (§5) | Fixed | Replaced tautologies/dead branches/bounds `<1000`/`>=0`/`6 if ... else 6`/recomputed embedding/no-op `pass` in `test_riwayat_rules_matrix.py`, `test_riwayat_secondary.py` (pinned Hafs 27:36 text, removed Susi stop skip, meaningful variant checks), `test_riwayat_invariants.py` (ishmam, idghaam_no_ghunnah target/Khalaf polarity, mapped-ayah determinism, reused embeddings + face target/flag/default-base checks), `test_riwayat_normalizer.py` (actual letter-count bounds, explicit placeholder behavior), `test_riwayat_data_integrity.py` (full word-op old_tokens/index validation, actual `thetenqiraaat`/Quran Foundation not-used keys). Added post-fix regression tests for DEF-01/03/04/06/07/08/09/10/12/13 and overlay fixture `عِوَجًا`. |

**Residual limitations / notes (first round, superseded by §8 where addressed):**
The 15 first-round repro tests now pass under `--runxfail`; the §9 round added 9
unresolved strict-xfail repros, all fixed in §8. Deferred scope is unchanged: full
Hamza/Hisham waqf-on-hamza, rawm/ishmām stop styles, full farsh/idghām/imala/
muqattaat-length/yāʾāt catalogs, hāʾ al-sakt stop additions, Kisa'i hāʾ al-taʾnīth
stop, and scholarly/legal sign-off. Overlay optional faces remain derived/QD1-based
modified representations; default-face reconciliation is applied in the builder.
Full-Quran sweep verifies embedding construction/shape/finiteness/word coverage and
emitted-rule audit; no scholarly sign-off is claimed.

## 8. Second-round fixes (re-verification report §9)

The independent re-verification (`docs/riwayat/test-report.md` §9) passed the previous
15 repro tests but identified 9 unresolved strict-xfail repros and low residuals. All
9 now pass under `--runxfail`; no protected tester files were modified.

| Item | Status | Fix and evidence |
|---|---|---|
| DEF-01 partial (tanwīn after yāʾ/wāw) | Fixed | Engine tanwīn-seat remap now moves fatḥatān from a silent `ا/ى` seat to a preceding yāʾ/wāw consonant too (`وَلِيّاً`, `عَدُوّاً`, `مَثْوًى`); the seat is silent with no `madd_2`/idghām/ikhfāʾ flags. Evidence: Warsh/Qalun 4:45 `وليا` and 4:101 `عدوا` flags on the consonant, seat silent; `test_unresolved_tanwin_after_ya_waw` and `test_round2_regressions`. |
| DEF-07 partial (lexical overmatch / `ران`) | Partially fixed in round 2; completed in §10 | Round-2 `_key_matches` stopped the specifically named `عوجا/أفواجا/درجٰت` and `القرآن/عمرٰن/الخسران` collisions while retaining Ibn Dhakwan 10:13 `وجاءتهم`, 10:47 `جاء`, and 83:14 `ران`. However it still used broad prefix/suffix + hamza-folding that overmatched `هارون`, `سواء/سوءا`, `سبلا/بلٰؤا`, `سترا`, `لجى/سجى` (and orthographic `وجيء`) — corrected by the final strict skeleton matcher and corpus audit in §10. Evidence (round-2 scope): `test_unresolved_ibn_dhakwan_false_imala`, `test_unresolved_ran_rule_false_imala`, `test_round2_regressions`; final evidence in §10. |
| DEF-08 partial (Hamza 27:36 idghām) | Fixed | Added `nun_nun` 27:36 entries to Khalaf ʿan Hamza and Khallad `whitelist_word_idgham`; the engine's existing event handler applies `idghaam_kabeer` and target nūn shadda while preserving the yāʾ glyph, matching Ruways/Rawh behavior. Added `idghaam_kabeer` to those profiles' supported_rules/confidence/citations and rebuilt overlays. Evidence: `test_unresolved_hamza_27_36_idgham`, `test_round2_regressions`, emitted-rule audit. |
| DEF-03 partial (Susi mīm→mīm duplicate) | Fixed | Susi general kabīr now requires a restore hint for raw bare-source + target-shadda pairs, so moving mīm (hinted) is classified `idghaam_kabeer` and clears `idghaam_shafawi` flags/cross entries, while genuine sākin mīm (no hint) keeps shafawi. Normalizer Susi restore-hint detection now ignores pause glyphs on a bare source (fixing 2:2 `فيهۛ`); hāʾ source stop restores sukūn (hāʾ al-kināya) while nūn/lām/mīm hints restore their source vowels. Evidence: Susi 2:125 `إبرٰهۦم`, 1:3 `ٱلرحيم` kabeer/no shafawi; 2:9 `قلوبهم` retains shafawi; `test_unresolved_susi_shafawi_duplicate`, `test_s04`, `test_s03`, `test_round2_regressions`. |
| DEF-04 partial (Duri final `ي`) | Fixed | Normalizer restricts final-yāʾ long-ā carrier resolution to immediate word-final yāʾ for Warsh/Susi and skips final-yāʾ carriers for Duri 06EA; Duri 06EA markers with no long-ā carrier no longer fall back to a consonant. This removes false imala on 2:260/7:143 `أرني` and 27:29 `إني` while keeping Duri 114:1 `ٱلناس` imala and Warsh/Susi long-ā `ي` fixes. Evidence: `test_unresolved_duri_final_ya_imala`, `test_defect_susi_marker_carrier`, `test_round2_regressions`. |
| DEF-06 partial (Susi local 79:41; Qunbul text/duplicates) | Fixed | Optional-face catalog matching now checks `eay in hafs_ayahs` (only falling back to local ayah when no Hafs map is supplied), so local Susi 79:41/Hafs 79:42 and whole-surah embedding no longer attach Hafs-79:41 faces to `الساعة`; mapped Hafs 79:41 retains the `hamza_ibdal` face. Qunbul `small_seen` dynamic faces now carry full effective word text with sin/sad variants, profile Qunbul 1:6 face text updated to `ٱلسِّرَٰطَ`/`ٱلصِّرَٰطَ`, and engine output deduplicates optional faces to one entry per (letter index, rule). Evidence: `test_unresolved_susi_local_41_spurious_face`, `test_unresolved_qunbul_face_text_duplicate`, `test_round2_regressions`. |
| DEF-13 partial (juncture metadata exposure) | Fixed | `get_riwayah_info` now exposes top-level `eight_to_nine_faces`, `juncture_faces`, and `basmala_juncture` from profile features/metadata for all 20 riwayat; Hafs profile now carries the same explicit juncture fields (`juncture_faces=["basmala"]`, 8→9 three faces). Evidence: `test_unresolved_juncture_metadata_exposure`, `test_round2_juncture_metadata_exposure`. |
| Low residual (Qalun/Warsh 9:12 `أئمة`) | Fixed | Normalizer maps raw Warsh/Qalun `أَيٜمَّةَ` to canonical two-hamza `أَئِمَّةَ` (`أ` + `ئ` kasra) instead of treating the 065C marker as taqlīl on internal yāʾ; engine emits `tas_heel` (Qalun also `idkhal` per its two-hamza policy) and no `taqlil`. Packs/raw samples rebuilt. Evidence: `test_round2_regressions`; `test_unresolved_*` pass. |
| Test-quality notes (§9.4) | Fixed | Removed dead `if False else` conflict needle in `test_riwayat_profiles_provenance.py`; tightened imala/taqlil optional-face target check in `test_riwayat_invariants.py` to long-ā carriers, muqattaat words, or Warsh/Susi final long-ā yāʾ (no profile-wide exemption). Added `test_round2_regressions` covering all 9 issues + positive controls; developer suite 264 tests. |

**Second-round verification summary:** developer suite **264 passed**; independent module
with `--runxfail` **35 passed** (26 original + 9 promoted unresolved repros); plain
independent module shows **26 passed + 9 XPASS(strict)** because the 9 protected strict
xfail markers now pass and must be promoted by the tester; full tree shows **290 passed +
9 XPASS(strict)**. Golden **4 passed**; verifier **OK (6.89 MB / 17.70 MB)**; all three
rebuild `--check` scripts deterministic; full 20-riwayah sweep **124,608 ayahs, 0 errors**;
emitted-rule audit exact for all 19 non-Hafs profiles; Hafs legacy golden/184 tests
unchanged.

**Honest residual limitations:** (1) The 9 unresolved tests remain decorated
`@pytest.mark.xfail(strict=True)` in the protected independent module and therefore
show as `XPASS(strict)` until the tester promotes them (all pass under `--runxfail`).
(2) Deferred scope is unchanged (full Hamza/Hisham waqf-on-hamza, rawm/ishmām stop
styles, full farsh/idghām/imala/muqattaat-length/yāʾāt catalogs, hāʾ al-sakt stop
additions, Kisa'i hāʾ al-taʾnīth stop, scholarly/legal sign-off). (3) Optional-face
data remains a derived/QD1 modified representation; runtime output is deduplicated by
(letter index, rule), while profile/overlay files may still contain overlapping catalog
entries that resolve to the same rule (first canonical entry kept). (4) `test/conftest.py`
still materializes gitignored plain Hafs JSON files only when absent for the original
legacy tests (test-harness behavior on a fresh clone; runtime remains offline/read-only
and performs no writes). (5) Full-Quran sweep validates construction, vector shape,
finiteness and word coverage; no scholarly ijāza sign-off is claimed.

## 9. Hafs defect review follow-up

The additional 14-item Hafs-scoped defect review (`docs/riwayat/hafs-defect-review.md`)
was assessed against this repo. Items already correct/N/A in this repo (1, 2, 5, 6,
10, 14; item 4 disputed/frozen Hafs 11:41 contract; item 8 Hafs silent+madd_2 no
madd_6 field) were left unchanged. Extended-engine fixes and honest frozen-legacy
documentation were applied as follows.

| Review item | Scope | Action and evidence |
|---|---|---|
| Item 7 analogue (diphthong `ى` sukun false `madd_muttasil`) | 12 overlays | `riwayat/engine.py` `_is_carrier_token` now excludes `ى` with `sukun`/`sukun_zero` as a long-ā carrier. All 12 overlays at 2:20 `شىء` (and Khalaf 18:23/2:20 `لشاىء`/`شىء`) carry no `madd_muttasil`/`madd_2` on the sākin `ى`; Khalaf shay `sakt` remains on the sākin letter. Hafs legacy was already clean. Evidence: `test_ext_overlays_diphthong_alif_maqsura_no_madd`, updated M21 test. |
| Item 8 analogue (long-vowel `ي` before hamzat waṣl) | 7 full packs | `riwayat/engine.py` silent handling now includes final long-vowel `ي` before `ٱ`; `riwayat/secondary.py` un-silences word-final `ي` at stop and sets `madd_2` (base secondary only handled `ا/ى`). Qalun, Warsh, Bazzi, Qunbul, Duri Abu Amr, Susi, Shubah emit `silent + madd_2` at 2:11/2:256 in waṣl and un-silenced `madd_2` at stop; Hafs/overlays `فى` behavior unchanged. Evidence: `test_ext_full_packs_long_vowel_ya_silent_before_wasl`. |
| Items 3/13 related start-variant rāʾ heaviness | 19 non-Hafs | `RiwayahSecondaryEmbedder.compute` re-runs the profile-aware contextual sifat editor (`base._reapply_sifat`) on start variants after hamzat-waṣl vocalization. Starting at `ٱرْ...` with kasra now gives light rāʾ (`isti'la=0`) for all 19 non-Hafs at 11:42, 24:28, 77:48, 12:81, 89:28; 38:42 `ٱركض` damma start retains heavy rāʾ. Hafs legacy wrapper/output and golden were not changed. Evidence: `test_ext_start_variant_raa_after_wasl`; golden remains 4 passed. |
| Frozen Hafs legacy: tatweel segmentation (items 9/11) | Hafs legacy frozen | Documented in README and Hafs profile limitations: legacy Hafs splits words at tatweel `ـ` (e.g. 2:62 `وٱلصٰب`+`ٔين`, 2:86 `بٱل`+`ٔاخرة`, 10:51 `ءال`+`ٰٔن`; embedding word counts 26/14/12 vs 24/13/11 for all 19 extended riwayat). Golden fixtures 2_124/2_125/3_75/3_81/17_72 and 184 legacy tests are untouched. Characterized in `test_hafs_legacy_frozen_characterization`. |
| Frozen Hafs legacy: ṣila madd flags (item 12) | Hafs legacy frozen | Documented in README/profile limitations: Hafs primary lacks `madd_2` on sughra ṣila glyphs (e.g. 2:37 `إنهۥ`, 11:42 `ٱبنهۥ`, 25:69) and `madd_munfasil` on 77 kubra glyphs (e.g. 2:80 `عهدهۥ`, 10:51 `بهۦ`); stop silencing is correct; extended 19 emit the flags. Characterized in `test_hafs_legacy_frozen_characterization`; no golden/rule-count change. |
| Frozen Hafs legacy: ayah-initial `hamzat_wasl` primary flag (item 13) | Hafs legacy frozen | Documented in README/profile limitations: 220/220 ayah-initial `ٱ` primary vectors lack `hamzat_wasl`; start variants have correct fatha/kasra/damma; extended 19 flag every `ٱ`. Characterized in `test_hafs_legacy_frozen_characterization`. |
| Frozen Hafs legacy low observation: 2:86 silent wāw `madd_2` | Hafs legacy frozen | Documented in README/profile limitations: Hafs 2:86 `أُو۟لَٰٓئِكَ` silent wāw also carries `madd_2`; extended Warsh/Qalun do not. Characterized in `test_hafs_legacy_frozen_characterization`. |
| Extended farq note (item 11) | 19 non-Hafs | Documented in README and all 19 non-Hafs profile limitations: 10:51 first alif uses `madd_2`/`madd_badal` (not Hafs `madd_6`); madd farq remains out-of-MVP/known limitation. No behavior change. Evidence: `test_hafs_legacy_frozen_characterization`. |
| Disputed/N/A items | Hafs legacy contract | Item 4 Hafs 11:41 imala/r-`None` remains frozen per repo contract; items 1/2/5/6/10/14 verified correct/N/A by the review; no changes made. |

**Second-round + Hafs-review verification results:** developer suite **268 passed**
(184 original + 84 developer riwayat/Hafs-review tests); independent module with
`--runxfail` **35 passed**; plain independent module shows 26 passed + 9 XPASS(strict)
(the 9 protected strict-xfail tests now pass and require tester promotion); full tree
shows **294 passed + 9 XPASS(strict)**. Golden **4 passed**; verifier **OK (new packaged
data 6.89 MB; total 17.70 MB)**; all three rebuild `--check` scripts deterministic;
full 20-riwayah sweep **124,608 ayahs, 0 errors** (118,372 non-Hafs + 6,236 Hafs);
emitted-rule audit exact for all 19 non-Hafs profiles (Hafs legacy unchanged).

**Residual limitations (honest):** (1) The 9 unresolved strict-xfail repro tests in the
protected independent module remain `XPASS(strict)` until the tester promotes them; all
pass under `--runxfail`. (2) Hafs legacy frozen observations above remain by backward-
compatibility decision (tatweel splitting, missing primary ṣila madd flags, missing
ayah-initial hamzat_wasl primary flag, 2:86 silent-wāw madd_2); fixing them would require
a versioned golden/rule-count contract update. (3) Extended madd farq at 10:51 is not
modeled as `madd_6` (documented out-of-MVP limitation). (4) Deferred scope is unchanged
(full Hamza/Hisham waqf-on-hamza, rawm/ishmām, full farsh/idghām/imala/muqattaat-length/
yāʾāt catalogs, hāʾ al-sakt stop additions, Kisa'i hāʾ al-taʾnīth, scholarly/legal review).
(5) Optional-face profile/overlay data may contain overlapping catalog entries; runtime
API output is deduplicated by (letter index, rule). (6) `test/conftest.py` materializes
gitignored plain Hafs JSON files only when absent for the untouched original legacy
tests (test-harness behavior only; runtime remains offline/read-only).

## 10. Round-3 final fixes (verification report §10)

The final independent re-verification (`docs/riwayat/test-report.md` §10) passed the
previous 9 promoted defects and Hafs-review extended fixes, but failed on two new strict
xfails (residual lexical overmatch; extended cross-ayah `silent`) and noted one low
optional-face text-metadata residual plus an overstated §8 DEF-07 claim. All are fixed;
the protected tester files were not modified.

| Final item | Status | Fix and evidence |
|---|---|---|
| Lexical overmatch (High; 162 firm false vectors / 11 profiles + `تراءت`) | Fixed | `riwayat/engine.py` now uses strict `_lex_key` (preserves standalone hamza `ء` and `ة`, drops silent alif `ا۟`, distinguishes kasra-preceded `ى` as yāʾ from true alif-maqṣūra/dagger-alif → `ا`, folds `ؤ→و`, `ئ/ٔ→ي`, collapses `اا`) and `_key_matches` exact word skeleton + one conjunction/preposition prefix (`وفبل`) + closed pronoun suffix set (`هم،كم،هما،هن،ها،ه،ك،نا،ني،ي،انا`); added explicit attested Ibn Dhakwan `جاءو` inflection. This removes `هار`→`هٰرون` (19 forms × 6 profiles), Warsh `سوى/بلى`→`سواء/وسواء/سوءا/سبلا/بلٰؤا`, `ترى`→`سترا` (all 19 checked), Ibn Dhakwan `جاء`→`لجى/سجى` and orthographic `وجيء` false imala. True positives retained: Ibn Dhakwan 10:13 `وجاءتهم`, 10:47 `جاء`, plural `جاءو/جاءوك/جاءوها/…` and `جاءنى/ترىٰني`; Warsh 2:2 `هدى`, 11:41 `مجرى`, 17:72 `أعمى`; Qalun/Warsh 9:109 `هار`; 83:14 `ران`; plus qaf ishmām now correctly matches `سىء`/`وجاىء` (11:77, 29:33, 39:69, 89:23) for Abu al-Harith/Duri Kisai. Scholarly-suspect `تراءت` (8:48) is intentionally not emitted pending review and documented in every non-Hafs profile `limitations`. Evidence: `test_round3_lexical_false_positive_classes_and_positives`; full 19-profile corpus imala/taqlil audit shows 0 false-class vectors (5237 total vectors, 0 in false classes). |
| Extended cross-ayah `silent` (Medium; 216 vectors) | Fixed | `riwayat/engine.py` silent rule now consults `_next_token_after_word(..., next_ctx)` for a word-final long-vowel token at ayah end, mirroring `madd_munfasil`; `riwayat/secondary.py` stop un-silencing covers the ayah-final word for `ا/ى/ي` with no vowel, clearing `silent` and setting `madd_2` (plus existing in-ayah/final-yāʾ handling). All 19 non-Hafs at Hafs 20:4 have `silent` on the last word and stop variants `madd_2` only; Warsh 87:1 `ٱلعلي` → 87:2 now has `silent`. Hafs legacy/golden unchanged. Evidence: `test_round3_cross_ayah_silent_all_non_hafs`; the developer sweep found 691 passing ayah-end long-vowel targets (10 final-yāʾ-with-fatḥa words are not long vowels and correctly not silent). **Correction (tester final audit, `test-report.md` §11):** the independent audit enumerates 695 targets (659 non-Hafs + 36 Hafs), 691 passing, **4 missing `silent`** — all four are final dagger-alif `ٰ` targets in `طُوَىٰ` 79:16 (Ibn Wardan, Ibn Jammaz, Ruways, Rawh); see KI-01 in `known-issues.md`. |
| Optional-face text metadata residual (Low; 10 entries) | Fixed | QD1/profile face texts for Hisham 59:7, Ibn Wardan 2:282/4:18/4:94/20:133/28:61 and Ibn Jammaz 2:282/4:18/4:94/28:61 are aligned to the effective target word skeleton (single-word phrases trimmed; Abu Jaʿfar ibdāl orthography `مُومَنًا`/`يَاتِهِم`; profiles 4:18 texts aligned). `scripts/build_riwayat_overlays.py` `FACE_TEXT_ALIGN` makes rebuild deterministic; overlays rebuilt. Default face texts now skeleton-equal to the containing effective word, with no duplicate `(idx, rule)` entries and no default-not-base mismatch. Evidence: `test_round3_optional_face_text_alignment`; overlay/runtime mismatch audit 0. |
| Qalun `supported_rules` honesty after overmatch removal | Fixed | Removing false `هار`→`هٰرون` imala left no primary/stop/start `imala` in Qalun (9:109 default primary remains `taqlil` per raw/Q1 conflict; `imala` exists only in its optional khulf face, like Hisham optional-face-only `tas_heel`). Removed `imala` from Qalun `supported_rules`, `rule_confidence`, `rule_citations`; all three sets remain equal and the 19-profile emitted-rule audit is exact. |
| Docs overclaim (§8 DEF-07) | Fixed | Corrected §8 DEF-07 row to "Partially fixed in round 2; completed in §10" and removed the claim that round 2 had eliminated generic suffix/substring overmatch; README/profiles had no stale matcher claims. Added the `تراءت` scholarly-deferral limitation to all 19 non-Hafs profiles. |
| Developer regression tests | Added | `test_round3_lexical_false_positive_classes_and_positives`, `test_round3_cross_ayah_silent_all_non_hafs`, `test_round3_optional_face_text_alignment` in `test/test_riwayat_rules_matrix.py`. |

**Round-3 verification results:** `.venv/bin/pytest -q test/test_riwayat_independent_acceptance.py --runxfail` → **43 passed**; plain independent module → 41 passed, 2 failed (`XPASS(strict)` because the protected tester file still decorates the two now-fixed tests `xfail(strict=True)`; tester promotion required). Developer suite → **271 passed**. Golden → **4 passed**. Verifier → **OK (new packaged data 6.90 MB; total 17.71 MB)**. All three rebuild checks deterministic (RC 0): `build_hafs_packs.py --check`, `build_riwayat_packs.py --raw-dir /tmp/tj_probe --check`, `build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check`. Full 20-riwayah sweep → **124,608 ayahs, 6,803,151 vectors, 0 errors** (118,372 non-Hafs + 6,236 Hafs); emitted-rule audit → **19/19 non-Hafs exact, 0 diffs** (`AUDIT_DIFFS {}`); cross-ayah silent check → developer count **691 targets, 0 missing**; corrected by tester final audit to **695 targets, 691 passing, 4 missing** (dagger-alif `طُوَىٰ` 79:16 overlays, KI-01 — see `test-report.md` §11); lexical imala/taqlil audit → **0 false-class vectors**. Hafs legacy golden/bit-identity and original legacy tests unchanged.

**Honest residuals after round 3 (final tester sign-off: PASS WITH ISSUES — SHIP v2.3.0):** (0) The tester promoted the round-3 strict xfails and added a new strict xfail for one remaining low-severity defect: final dagger-alif `ٰ` in `طُوَىٰ` 79:16 (Ibn Wardan, Ibn Jammaz, Ruways, Rawh) lacks cross-ayah `silent` in 4 of 695 targets (`riwayat/engine.py` silent rule omits `ٰ`); documented as KI-01 in `docs/riwayat/known-issues.md` and `test-report.md` §11. (1) The two original protected strict-xfail markers were promoted by the tester; full suite is 316 passed, 1 xfailed. (2) Scholarly-suspect `تراءت` (8:48) and the broader deferred scope (full Hamza/Hisham waqf-on-hamza, rawm/ishmām stop styles, full farsh/idghām/imala/muqattaat-length/yāʾāt catalogs, hāʾ al-sakt stop additions, Kisa'i hāʾ al-taʾnīth stop, scholarly/legal review) remain deferred; no scholarly sign-off is claimed. (3) Optional-face metadata is word-skeleton aligned; phrase-level source distinctions in the 10 aligned entries are recoverable from QD1 source IDs, not retained as multi-word face text. (4) Frozen Hafs legacy observations (tatweel segmentation, missing primary ṣila madd flags, missing ayah-initial hamzat_wasl flag, 2:86 silent-wāw `madd_2`; extended madd farq limitation) remain documented and unchanged by versioned contract.
