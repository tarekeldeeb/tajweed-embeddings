# Known Issues and Limitations — v2.3.0 (20 Riwayat)

- **Scope:** `tajweed-embeddings` v2.3.0 on branch `twenty-rewaya` — 20 canonical riwayat of the 10 qira'at (8 full text packs + 12 rule-profile/farsh-overlay riwayat), Hafs legacy frozen at `hafs-legacy-1`.
- **Status:** independent tester final verdict **PASS WITH ISSUES — SHIP v2.3.0** (`docs/riwayat/test-report.md` §11). KI-01 has since been fixed: full suite: **320 passed, 0 xfailed**. No active defects, and no High or Medium defects remain.
- **Purpose:** single consolidated register of every remaining defect, known limitation, frozen legacy behavior, deferred feature, and review/licensing caveat — including low-priority items. Details and reproduction evidence live in the linked reports.
- **Authoritative reports:** `docs/riwayat/test-report.md` (§11 final sign-off), `docs/riwayat/implementation-report.md` (§9–§10), `docs/riwayat/hafs-defect-review.md` (Hafs 14-item review), `docs/riwayat/research.md`, `docs/riwayat/architecture.md`.

---

## 1. Resolved follow-up defects

### KI-01 — Fixed: cross-ayah `silent` missing on final dagger alif `ٰ` in four overlays

| Field | Detail |
|---|---|
| **Severity** | Low (follow-up patch; no High/Medium defects remain) |
| **Affected riwayat** | `ibn_wardan`, `ibn_jammaz`, `ruways`, `rawh` (4 overlay vectors out of 695 cross-ayah targets audited) |
| **Example** | 79:16 `طُوَىٰ` → 79:17 `ٱذْهَبْ` (hamzat waṣl at next-ayah start) |
| **Actual** | The final vector (letter `ٰ`, state `None`) carries `madd_2` but lacks `silent`; the developer's cross-ayah audit also under-counted targets (reported 691/0 missing; independent audit found 695 targets, 691 passing, 4 missing). |
| **Expected** | Primary: `silent` + `madd_2` on the final dagger alif (as sibling overlays/full packs do). Stop variant: `madd_2`, no `silent` (already correct; stop-bad = 0). |
| **Root cause** | `riwayat/engine.py` silent rule only checks `t.letter in ("ا", "ى", "ي")`, omitting `ٰ`; target audit likewise omitted the four `ٰ` targets. |
| **Evidence / repro** | `test/test_riwayat_independent_acceptance.py::test_unresolved_cross_ayah_silent_dagger_overlays` (strict xfail); `docs/riwayat/test-report.md` §11.4. |
| **Next patch** | Include `ٰ` (and review dagger-alif carrier/tanwin context) in the silent rule and target enumeration; update the `implementation-report.md` §10 count; remove/promote the strict xfail and re-run the full suite/sweep. |
| **Impact** | Rule-bit omission on 4 cross-ayah vectors; letters, harakat, madd flags, and stop variants are correct. Not a core release blocker per tester. |
| **Resolution** | `riwayat/engine.py` silent rule now includes `ٰ` (`t.letter in ("ا", "ى", "ي", "ٰ")`); strict xfail promoted to `test_riwayat_independent_acceptance.py::test_cross_ayah_silent_dagger_overlays`; all four overlays now carry `silent` + `madd_2` at 79:16→17; full suite 320 passed. |

---

## 2. Frozen Hafs legacy behavior (v2.2.1 bit-identical contract)

The default Hafs path must stay bit-identical to v2.2.1 (golden snapshots `test/golden/hafs_golden.{npz,json}`, all 184 legacy tests, fixed rule counts). The following surviving Hafs-legacy issues were therefore documented and characterized, not changed. The 19 extended riwayat are unaffected unless noted.

| ID | Item | Evidence / scope | Extended-riwayah status |
|---|---|---|---|
| KI-02 | **Tatweel `ـ` splits words in Hafs legacy tokenization** | 811 tokens / 812 tatweel chars; e.g. 2:62 `وٱلصٰب` + `ٔين`, 2:86 `بٱل` + `ٔاخرة`, 10:51 `ءال` + `ٰٔن`; golden fixtures 2:124/2:125/3:75/3:81/17:72 freeze split `words`/variants. Letters and harakat remain intact; word alignment and stop/start variant keys are affected. | Fixed: all 19 non-Hafs use single-word segmentation. |
| KI-03 | **Missing primary madd flags on Hafs hāʾ al-kināya ṣila glyphs** | 1,840 non-hamza sughra glyphs lack `madd_2`; 77 kubra glyphs lack `madd_munfasil` (244 have it, 2 cross-ayah cases); examples 2:37 `إنهۥ`, 11:42 `ابنهۥ`, 10:51 `بهۦ`, 25:69 `فيهۦ`. Stop silencing is correct; golden 25:69 and rule counts freeze primary. | Fixed: extended engine sets `madd_2` for sughra and `madd_munfasil` for kubra; stop silences. Data note: Susi 2:37 source text omits the `إنهۥ` glyph (`ربهۦ` still has `madd_2`). |
| KI-04 | **Ayah-initial `hamzat_wasl` primary rule bit omitted in Hafs** | 0/220 ayah-initial `ٱ` words flagged in primary (e.g. 1:2, 1:6); start variants are correct (169 fatḥa, 33 kasra, 18 ḍamma); golden/rule-count 13,599 freeze primary. | Fixed: all 19 non-Hafs flag `hamzat_wasl` on every `ٱ`, including 1:2/1:6 word 0. |
| KI-05 | **Hafs start-variant rāʾ heaviness after kasra-initial `ٱر...`** | 20/21 Hafs `ٱر` start words keep `istiʿlāʾ=1` when starting with kasra (11:42 `ٱركب`, 24:28/12:81 `ٱرجعوا`, 77:48 `ٱركعوا`, 89:28 `ٱرجعى`); 38:42 `ٱركض` (damma) is correctly heavy. Golden fixture 11:41 start variant (`ٱركبوا`) freezes one occurrence. | Fixed for all 19 non-Hafs: start variants re-run the profile-aware ṣifāt editor (kasra → light rāʾ; damma heavy preserved). |
| KI-06 | **Hafs 2:86 `أُو۟لَٰٓئِكَ` silent wāw also carries `madd_2`** | Low legacy inconsistency; wāw is already marked `silent` (no extra phoneme). Frozen by golden. | Extended riwayat do not set this extra `madd_2`. |
| KI-07 | **Hafs 11:41 `مَجْرَىٰهَا` contract (disputed premise in external report)** | Hafs legacy encodes rāʾ `None, isti=0` + `imala`; documented and frozen in research/golden. The external phonemizer report expects heavy rāʾ with no imala. Non-Hafs fatḥ readers have rāʾ `fatha, isti=1`; imala readers have rāʾ `None, isti=0` + carrier `imala`. Not changed without an explicit versioned golden/contract decision. | Documented; fatḥ readers correct, imala readers retain carrier representation. |
| KI-08 | **Madd before hamzat waṣl / madd farq (6-count model)** | Hafs legacy models final long vowel before `ٱ` (2:11/2:256 `فِى ٱلْأَرْضِ`) as `silent + madd_2` in waṣl and `madd_2` at stop; the vector layout has no numeric madd-count field and no `madd_6` there. Extended madd farq 10:51 uses `madd_2`/`madd_badal` on the first alif (Warsh `madd_badal`), while Hafs legacy has data-backed `madd_6`; madd farq is out of MVP scope per research. | Documented known limitation in README and every non-Hafs profile limitation; no behavior change. |
| KI-09 | **No letter-name/phoneme-timing lexer in this library** | Embeddings encode per-letter vectors + rule flags, not synthesized phoneme strings or durations. Muqattaat (2:1 `الٓمٓ`, etc.) follow the documented Hafs `حيطهر` natural-madd convention and `madd_6` for other letters; 19 non-Hafs apply `madd_6` to all muqattaat letters (intentional difference), plus Abu Ja'far `sakt`. | N/A to embedding model by design; no action. |

**Hafs 14-item defect review — items verified already correct/N/A in this repo:** 1 (3:16 stop rāʾ heavy), 2 (2:20 stop rāʾ light), 5 (sākin-chain stop rules), 6 (`ى` shadda consonant), 7 (Hafs `ى` sukun diphthong), 14 (2:2 stop/madd al-ʿiwaḍ; length-preserving `realize()` by design); plus 4, 8, 10 as N/A/contract above. Items 3/13 reproduce only as frozen Hafs start-rāʾ (KI-05) and ayah-initial flag (KI-04); items 9/11 as tatweel splitting (KI-02); item 12 as missing ṣila flags (KI-03). Full mapping: `docs/riwayat/hafs-defect-review.md`.

---

## 3. Deferred scope (documented, not claimed in `supported_rules`)

All items below are recorded in profile `deferred_rules`/`limitations`, README, and research/architecture; they are **not** claimed as implemented.

- **Waqf on hamza** — full Hamza/Hisham waqf-on-hamza wajh (M27); no stop-variant transformation; metadata-only future.
- **Rawm / ishmām stop styles** — no stop-style axis (`stop_style`) or rawm/ishmām stop variants; existing inline marker behavior only (legacy Hafs 12:11 unchanged; extended ishmām kinds documented in metadata).
- **Hāʾ al-sakt stop additions** — S-10 (Hamza/Khalaf), S-11 (Ya'qub), S-14 (Abu Ja'far rare waqf), S-15 (Khalaf al-Ashir); no extra stop vectors.
- **Kisa'i hāʾ al-taʾnīth stop imāla** — S-13 stretch/deferred (stop-condition table not implemented).
- **Full farsh parity** — 12 overlays are curated/Tier-B farsh overlays on the Hafs base, not full independent mushaf texts; full farsh beyond curated ops/implemented features is not covered.
- **Full detailed rule catalogs** — full idghām catalogs/blockers, full imala/taqlil word lists, full muqattaat length/imala tables, muqattaat lengths per riwayah, full yāʾāt al-zawāʾid / yāʾāt al-iḍāfa catalogs, Bazzi/Qunbul stop specifics, Abu Ja'far rare waqf forms, full Hamza/Kisa'i/Khalaf imala lists.
- **Basmala/juncture mode API** — metadata (`basmala_juncture`, `eight_to_nine_faces`, `juncture_faces`) is exposed, but no vector/API mode for composing basmala/istiʿādha or surah-juncture recitations (e.g. basmala-less joins, 8→9 faces).
- **Scholarly-suspect `تراءت` (8:48–49)** — intentionally not emitted pending scholarly review; documented in all 19 non-Hafs profile limitations.
- **Per-riwayah ijāza/scholarly sign-off and complete classical rule coverage** — not claimed; `scholarly_review.status = "not_reviewed"`.

---

## 4. Support-level, data, and metadata limitations

- **Support levels:** exactly 8 `full` riwayat (`hafs` legacy + `shubah`, `warsh`, `qalun`, `bazzi`, `qunbul`, `duri_abu_amr`, `susi`) and 12 `overlay` riwayat (`hisham`, `ibn_dhakwan`, `khalaf_an_hamza`, `khallad`, `abu_al_harith`, `duri_kisai`, `ibn_wardan`, `ibn_jammaz`, `ruways`, `rawh`, `ishaq`, `idris`). Overlays are **not** full Uthmani texts; they use Hafs/Kufi ayah numbering (`ayah_numbering="hafs"`). Public wording must say "20 canonical riwayat of the 10 qira'at; 8 full Uthmani text packs and 12 rule-profile/farsh-overlay riwayat" — never "20 full texts" or "20 qira'at".
- **Classical ayah numbering for overlays:** classical counts/schools are metadata only (`classical_ayah_count`, `numbering_school`); no Shami/Madani/Basri local map is invented or applied. Full packs use their own local numbering; helpers `hafs_ayahs_for` / `riwayah_ayahs_for_hafs` handle mapping (Duri/Susi 1:1 is unmapped by source).
- **Recorded data conflicts:** Duri/Susi observed 6,218 ayahs vs classical 6,217/6,204; basmala differences in Warsh/Qalun/Duri/Susi Fatiha; Hisham/Ibn Dhakwan classical Shami 6,226 unverified; Abu Ja'far 6,217 vs alternate 6,214; Susi 11:41 marker conflict; Qunbul ṣirāṭ khulf; Warsh 68:1 khulf; Duri 39:7; Khallad/Hisham 24:52; Ibn Dhakwan 9:109; 79:41 Susi; 90:7 QD1-vs-research split. All recorded in manifest/profiles (`docs/riwayat/research.md`, `architecture.md`, `profiles.json`).
- **Tariq pinning:** `tariq="shatibiyyah"` (Shatibiyyah + Durrah), Warsh pinned to al-Azraq. Ṭayyibah/Asbahani routes and alternate turuq are not modeled; khulf/optional faces are metadata only (base vector uses the documented base face; no automatic wajh combination).
- **Madd counts:** categorical rule flags only (`madd_2`, `madd_6`, `madd_246`, `madd_munfasil`, `madd_muttasil`, `madd_badal`); numeric counts live in `madd_policy`/`madd_count()` metadata, not vector bits.
- **Optional-face provenance:** default face texts are skeleton-equal to effective words; duplicates/default mismatches/invalid flags = 0 after fixes. Phrase-level source wording in the 10 previously aligned entries is recoverable from QD1 source IDs rather than retained as multi-word `text` metadata.
- **Data note (Susi 2:37):** the packaged Susi text omits the `إنهۥ` glyph; `ربهۦ` carries the sughra `madd_2` as expected.
- **QD1 snapshot provenance:** the upstream `sources/PROVENANCE.json` was missing in the local QD1 snapshot; local snapshot hashes are pinned in `data/riwayat/sources.json` / `MANIFEST.json` and rebuilds are deterministic with `--check`.
- **Vector layout compatibility:** legacy Hafs `hafs-legacy-1` = 86 dims / 23 sorted rules; non-Hafs `riwayat-extended-20` = 97 dims / 34 rules. Saved vectors/models are layout-specific and not interchangeable.

---

## 5. Licensing, legal, and scholarly review (open)

- **No legal review completed.** Packaged normalized full packs derive from Quranpedia/KFGQPC dumps; overlays derive from the Qiraat Dataset (`qiraat-dataset`, CC BY 4.0, modified representation) plus curated ops from Quranpedia/Q2 and classical references. `NOTICE.md`, `sources.json`, and `MANIFEST.json` credit Quranpedia.net (version 2026-12-29, link) and QD1 (CC BY 4.0, modification statement) and note KFGQPC/Tanzil terms and the non-commercial Waqf Public License 2.0 of this repository. KFGQPC EULA "use and unmodified distribution" vs normalization/packaging requires legal review before redistribution or commercial use; data is exposed via packaged packs and `data_dir` override.
- **Not bundled:** raw dumps, `thetenqiraaat` (no license), Quran Foundation API content (OAuth/production-only, redistribution terms unstated), or QD1 raw snapshot (rebuild inputs only in `/tmp`, pinned by hash).
- **No scholarly/ijāza sign-off.** Confidence labels, citations, and conflicts are recorded, but human scholarly review (and the `تراءت` question) remains open.
- **No full Quran Foundation API / KFGQPC text for the 12 overlays** was available under an open redistributable license; acquiring permission/full texts is the upgrade path from `overlay` to `full`.

---

## 6. Verification / process notes

- **Current test state:** `.venv/bin/pytest -q` → **320 passed, 0 xfailed**; KI-01 was fixed and its strict xfail promoted to `test/test_riwayat_independent_acceptance.py::test_cross_ayah_silent_dagger_overlays`.
- **Final independent metrics:** golden 4 passed; verifier OK (6.90 MB new packaged data, 17.71 MB total); all three deterministic rebuild `--check` scripts RC 0; full 20×114 sweep 124,608 ayahs / 6,803,151 vectors / 0 errors; emitted-rule audit 20/20 exact; lexical imala/taqlil audit 5,237 vectors / 0 false-class; optional-face audit 0 mismatches/duplicates/default mismatches/invalid flags; cross-ayah silent audit 691/695 (4 dagger-alif targets = KI-01).
- **Historical report errata:** `docs/riwayat/implementation-report.md` §10 originally reported "691 targets, 0 missing" and needs correction to 695 targets / 4 missing (KI-01); tester's `test-report.md` §11 supersedes with the independent audit.
- **Hafs defect review:** full 14-item mapping and reproduction snippets are in `docs/riwayat/hafs-defect-review.md`; frozen Hafs items above are intentional versioned-contract decisions, not regressions.

---

## 7. Quick follow-up checklist

1. ~~Fix KI-01: include `ٰ` in cross-ayah `silent` rule/target audit for the four overlays; remove strict xfail; update §10 count; rerun full suite, verifier, rebuild checks, and sweep.~~ Done: silent rule now includes `ٰ`; strict xfail promoted; full suite 320 passed.
2. Complete legal review of data redistribution (Quranpedia/KFGQPC/QD1) and record decision in `NOTICE.md`/manifest.
3. Complete scholarly review of Medium/Low confidence items and `تراءت`; sign off or correct profiles/catalogs.
4. Optionally promote `overlay` riwayat to `full` if licensed texts/API access are obtained; expand deferred rule catalogs/stop styles as future work.
