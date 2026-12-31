# Hafs-scoped defect review (14-item phonemizer report) — current working tree

- **Date/time of snapshot:** 2026-12-31, ~17:20 EET (working tree is being edited concurrently by the developer; see “Transient/concurrent changes” below).
- **Scope:** default `TajweedEmbedder()` Hafs legacy path (`hafs-legacy-1`, 86 dims / 23 rules), its public primary vectors, `sifat`, rule flags, `stop_variants`, `start_variants`, `realize()`; and applicability to `TajweedEmbedder(riwayah=...)`, `riwayat/engine.py`, `riwayat/sifat.py`, `riwayat/secondary.py`, normalizer, profiles/packs/overlays.
- **Report paths not present here:** `phonemizer.py` and the `timing_ground_truth` branch are not in this repository. The report's line references were treated only as descriptions of underlying tajweed bugs. This review maps each item to **this repo's embedding semantics**, where a phoneme duration/letter-name/pronunciation output has no direct analogue.
- **No production/data/tests/README or existing reports were modified.** Only this new artifact was written. No commits.
- **Transient/concurrent changes:** during this review the developer was actively editing `riwayat/engine.py` (mtime 17:15), `riwayat/normalize.py` (17:13) and `data/riwayat/profiles.json` (17:12). Hafs legacy files were not modified (`embedder/tajweed_embedder.py` 13:46, `embedder/secondary_embedder.py` Dec 26, `embedder/sifat_editor.py` Oct 5, `rules_gen/tajweed_classifier.py` Dec 26, `data/tajweed.rules.json` Dec 26). All 20-riwayah probes below were re-run after the 17:15 edit; Hafs results are unaffected by the concurrent edits. If the tree changes again after ~17:20, re-run the snippets below.

## 0. Embedding semantics vs phonemizer terminology

The phonemizer report talks about emitted phoneme strings, vowel lengths (2–6 counts), letter-name pronunciation and fabricated phonemes. This repo embeds per-letter vectors (letter one-hot, 13 haraka states, 3 pause bits, 6 ṣifāt bits, 23 rule bits) plus word-level waqf/ibtidāʾ variant maps; it does **not** synthesize phoneme strings or timing counts. Therefore:

- “phonemizer outputs `X`” maps here to **decoded letter + haraka state + istiʿlāʾ bit + rule flags** of the relevant vectors, and to `stop_variants`/`start_variants`/`realize()` where the defect is a waqf/ibtidāʾ rule.
- “6-count / 2-count / 4–5-count” maps only to **rule-flag presence** (`madd_6`, `madd_2`, `madd_munfasil`, etc.), not to numeric duration; `TajweedEmbedding` never stores a count. Where the repo has no rule for the reported timing rule, the item is marked **N/A (different guarantee)** rather than forcing a bug.
- `rāʾ` heaviness is the **istiʿlāʾ bit (sifat bit index 3)**: heavy = 1, light/tarqīq = 0.
- `silent` means “letter present orthographically but not voiced in the primary (waṣl) realization”; stop variants may restore/un-silence it.
- The repo's Hafs legacy output is **frozen**: primary vectors for all 114 suras are pinned by `test/golden/hafs_golden.json` (`sura_primary_sha256`), 33 fixture ayahs pin primary/stop/start vectors and `words`, and `test/test_quran_data_rules.py` pins primary/stop/start rule counts and total rule occurrences. Any Hafs legacy change below must explicitly decide whether to update these frozen contracts.

### Repro harness used below

```python
import numpy as np
from tajweed_embeddings import TajweedEmbedder
e = TajweedEmbedder()
def dec(v):
    li = int(np.argmax(v[:e.n_letters])); letter = e.index_to_letter[li]
    hs = v[e.idx_haraka_start:e.idx_haraka_start+e.n_harakat]
    state = e.index_to_haraka_state[int(np.argmax(hs))] if hs.sum() > 0 else None
    isti = int(round(v[e.idx_sifat_start + 3]))
    flags = sorted(e.rule_names[j] for j in np.nonzero(v[e.idx_rule_start:])[0])
    return letter, state, isti, flags
def D(su, ay, word_index):
    emb = e.text_to_embedding(su, ay)
    x, y = emb.words[word_index]
    return [(i, dec(emb.vectors[i]),
             None if i not in emb.stop_variants else dec(emb.stop_variants[i]),
             None if i not in emb.start_variants else dec(emb.start_variants[i]))
            for i in range(x, y+1)]
```

All snippets run offline with `.venv/bin/python - <<'PY' ... PY`.

## 1. Summary table (items 1–14)

Status legend: **NO** = reported defect does not exist today in this repo's Hafs embedding/public outputs (correct or N/A to embedding); **YES** = a surviving defect/embedding analogue exists; **N/A** = phonemizer-specific semantics with no embedding analogue; **FIXED** = previously wrong, now correct. “Severity” is for this repo, not the phonemizer codebase.

| # | Hafs status today | Evidence / repro (actual in current tree) | 20-riwayah applicability | Severity | Suggested owner action |
|---|---|---|---|---|---|
| 1 | **NO (fixed in embedding)** | 3:16 `ٱلنَّارِ`: rāʾ primary `kasra, isti=0`; stop variant `sukun, isti=1` (heavy). Corpus scan: 46/46 verse-end rāʾ with wasl kasra after long vowel stop heavy. | Shared `SifatEditor`/`RiwayahSifatEditor`; all 20 checked (3:16 r stop isti=1). | None | Keep; add 3:16/class regression if desired. |
| 2 | **NO (fixed in embedding)** | 2:20 `قَدِيرٌ`: primary r `dammatan, isti=1`; stop variant `sukun, isti=0` (light). Corpus scan: 178/178 final r after yāʾ sākin/madd stop light. | Shared; all 20 checked (2:20 stop isti=0; Warsh primary also 0 via profile). | None | Keep; existing parametrized test covers 2:20. |
| 3 | **NO for reported waṣl bug; related start-variant bug YES** | 2:40 `فٱرهبون`, 77:48 `ٱركعوا`, 24:28 `فٱرجعوا`: primary r `sukun, isti=1` (heavy) — correct. **Separate related defect:** `start_variants` at words starting `ٱر` with kasra start leave r `isti=1` (20/21 Hafs `ٱر` start words; e.g. 11:42 `ٱركب`, 24:28 `ٱرجعوا`, 12:81 `ٱرجعوا`, 89:28 `ٱرجعى`, 77:48 `ٱركعوا`). | Primary fixed all 20 (2:40/77:48/24:28 r isti=1). Start-variant r bug is shared by **all 20** (`SecondaryPhonemeEmbedder._start_word` + `RiwayahSecondaryEmbedder` does not reapply sifat); verified all 20 on 11:42/24:28/12:81. | Reported bug: None. Start-r: **Medium** (start variants). | Fix start-variant sifat re-evaluation in shared base or extended wrapper; Hafs golden fixture 11:41 start variant includes `ٱركبوا` and would change (golden decision). |
| 4 | **N/A — report premise conflicts with repo Hafs contract** | 11:41 `مجرىٰها`: r `None, isti=0`, `imala` flag (frozen golden fixture `11_41`). Repo research/architecture explicitly treats Hafs 11:41 as imāla on rāʾ (`research.md:435,453,455`), unlike report's “ignore imala / heavy r” premise. `SifatEditor` skips r with state `None` (`sifat_editor.py:98–107`), leaving isti 0. | Fatḥ non-Hafs readers (Qalun, Bazzi, Qunbul, Hisham, Ibn Dhakwan, Shuʿbah, Ibn Wardan/Jammaz, Ruways/Rawh) have r `fatha, isti=1` (correct); Warsh/Duri/Susi have r fatha/isti1 + taqlīl/imala carrier; Hamza/Kisaʿi/Khalaf overlays have r `None, isti=0` + carrier `imala`. | N/A / Low (legacy haraka `None` frozen) | Clarify Hafs reading contract with report; do not remove Hafs 11:41 `imala` without explicit golden/version decision. |
| 5 | **NO (fixed in embedding)** | 89:1 `وٱلفجر` stop r `sukun, isti=1`; 103:1 `وٱلعصر` stop `isti=1`; 34:12 `ٱلقطر` stop `isti=0`; 12:21 `مِّصْرَ` stop `isti=1`; 2:61 `مِصْرًا` stop r fatha `isti=1`. Corpus class scan 14/14 (89:4 `يَسْرِ` intentionally tarqīq by special waqf-tarqīq rule). | Shared `SifatEditor`/`RiwayahSifatEditor` stop re-evaluation; all 20 checked on 3:16/2:20/89:1/103:1/34:12; current tree matches. | None | Keep; existing parametrized tests cover the chain class. |
| 6 | **NO (N/A phonemizer; embedding correct)** | 2:256 `ٱلغى`: letter `ى` state `kasra_shadda`, no madd flag, isti 0; 11:42 `يٰبنى` (Hafs): `ى` state `fatha_shadda`, no madd flag. Scan: 205 shadda-ى vectors, none with long-vowel/madd flags. | All 20 encode ى/ي with shadda state and no madd (e.g. 2:256 all; 11:42 riwayat-specific fatha/kasra farsh vowel, e.g. Hafs fatha, overlays/Warsh kasra — data-backed reading difference, not long-vowel bug). | None | None (Hafs). |
| 7 | **NO (Hafs correct; extended overlay bug below)** | 2:20 `شىء`: letter `ى` state `sukun`, no madd flags (diphthong), next `ء` `kasratan` + `ikhfa`; all 220 `ى`-sukun vectors have no madd flag. | **Extended overlays only:** all 12 overlays (using Hafs base `شىء`) mark `ى` state `sukun` with `madd_muttasil` (at 2:20 all 12; Hisham corpus scan: 202 vectors / 5 words, e.g. `شىء` 190, `بشىء` 6). Full packs using `ي` (Warsh/Qalun/Bazzi/Qunbul/Duri/Susi/Shubah) and Hafs have none. Root `riwayat/engine.py:764–776` (`_is_carrier_token` treats `ى` with sukun as carrier) → `:821–823` `madd_muttasil`. | **Medium** (extended engine, 12 overlays) | Extended engine: make `ى` with `sukun`/diphthong non-carrier (mirror `ي` branch `:792–793`); add 2:20 regression for overlays. |
| 8 | **N/A / different guarantee in Hafs; extended inconsistency** | 2:11/2:256 `فى`: primary `ى` `None`, flags `madd_2,silent`; stop variant `madd_2`. No `madd_6`. Repo intentionally models long vowel before hamzat waṣl as silent in waṣl and natural madd at stop (`test_tajweed_embedder.py:381–412`, `secondary_embedder.py:325–335`); embedding has no 6-count field for this and 6-count expectation is not in repo contract. | **Extended engine:** 7 full packs using `ي` (Qalun, Warsh, Bazzi, Qunbul, Duri Abu Amr, Susi, Shubah) emit `ي None, [madd_2]` with **no `silent`** at 2:11/2:256; Hafs + 12 overlays (`فى`) emit `madd_2,silent`. Root `riwayat/engine.py:1063–1066` only checks `("ا","ى")`, not `ي`. | Hafs: N/A/Low. Extended: **Low–Medium** (missing `silent` flag in 7 packs). | Extended: include long-vowel `ي` before `ٱ` in silent rule; clarify 6-count/farq is out of repo model. |
| 9 | **YES (partial Hafs defect: tatweel word split); other subclaims N/A/not present** | 2:62 `وٱلصٰب` + `ٔين` (expected one word `ٱلصَّٰبِـِٔينَ`); 2:86 `بٱل` + `ٔاخرة`; 10:51 `ءال` + `ٰٔن`. 741 ayahs / 811 tokens / 812 tatweel chars contain `ـ`; tatweel is not in letters/diacritics/markers/pause, so `tajweed_embedder.py:871–893` closes the word at every tatweel. `أَنَا` 27:9 final alif is `madd_2,silent` (correct short ana in waṣl); `أُو۟لَٰٓئِكَ` wāw is `silent` (not extra phoneme) but also carries `madd_2` (legacy observation). | **Extended engine fixes segmentation:** all 19 non-Hafs give single words (2:62 24 words vs Hafs 26; 2:86 13 vs 14; 10:51 11 vs 12; 27:9 both 6); e.g. `وٱلصٰبٔين`, `بٱلٔاخرة`, `ءالٰٔن`; hamza/letters present (extended = 12 overlays + 7 full packs = 19 non-Hafs; all 20 checked). | **Medium** (Hafs legacy-only; frozen by golden fixture words/stop/start in 2:124,2:125,3:75,3:81,17:72) | If Hafs legacy freeze is kept, document; extended already fixed. If changing Hafs, update golden fixture contract/version intentionally. |
| 10 | **N/A (no letter-name lexer; Hafs rule flags match convention)** | 2:1 `الم`: ا `None,[]`; ل `madd,[madd_6]`; م `madd,[madd_6]` (matches 6-count lāzim ḥarfī for l/m; no madd on alif). 20:1 `طه`: both `madd_2`; 10:1 `الر`: ل `madd_6`, ر `madd_2`; 19:1 `كهيعص`: ك/ع/ص `madd_6`, ه/ي `madd_2`; 36:1 `يس`: ي `madd_2`, س `madd_6`; matches documented Hafs `حيطهر` natural-madd convention (`rules_gen/tajweed_classifier.py:73,538–559`; tests). | Extended 19 non-Hafs: all muqattaat letters get `madd_6` (including alif and حي طهر) per architecture, e.g. Qalun/Bazzi 2:1/20:1/10:1/19:1/36:1; intentional difference from Hafs legacy convention, not defect. | None (Hafs); N/A model | None. |
| 11 | **YES (partial: tatweel word split); hamza/madd flags present** | 10:51 word 6 `ءال` (`ء fatha`, `ا madd, madd_6`, `ل sukun`) + word 7 `ٰٔن` (`ٔ fatha`, `ٰ madd_2`, `ن fatha`); expected one word `ءَآلْـَٰٔنَ`. Report's missing-hamza/phoneme bug is not present (both hamza letters present); `madd_6` on first alif matches madd farq; second dagger alif `madd_2` (report says 6 counts; Hafs classical madd farq is on first; repo has no farq rule beyond legacy data). | Extended 19 non-Hafs: single word; Hafs word split fixed; 10:51 flags for 19 are `madd_2`/`madd_badal` on first alif (not `madd_6`) and `madd_2` on second; research `research.md:1198` notes madd farq out of MVP/no relevant difference; Hafs legacy is the only one with `madd_6` here. | **Medium** word split (Hafs legacy-only); farq extended: **Low/known scope gap** | Hafs segmentation decision; extended: consider madd_6 for farq if product adopts report's 6-count requirement. |
| 12 | **YES (Hafs legacy; extended fixed)** | Hafs small ۥ/ۦ glyph vector exists and stop variant silences it (`h sukun`, glyph `silent`), but primary lacks madd flags: 1,840 non-hamza ṣila glyphs (incl. 2:37 `إنهۥ`, 11:42 `ابنهۥ`, 25:69 `فيهۦ`) have no `madd_2` (state `None`); 77 hamza cases (incl. 10:51 `بهۦ` after pause mark, 2:80 `عهدهۥ`) lack `madd_munfasil`; 244 hamza cases do have `madd_munfasil` (27:9 `إنهۥٓ أنا`); 2 cross-ayah cases have `madd_munfasil` (75:16, 80:24). Stop variants correct; 25:69 golden-has glyph without madd_2. | Extended 19 non-Hafs set `madd_2` for sughra and `madd_munfasil` for kubra on these glyphs (11:42, 2:37, 27:9, 10:51, 75:16, 80:24; Susi 2:37 text lacks the ۥ glyph in `إنه` but `ربهۦ` has `madd_2`); stop silences. So Hafs-legacy-only rule-flag defect; extended profile/engine already does the right thing. | **Medium** (Hafs legacy; primary rule flags missing) | Hafs-only fix would change golden 25:69/primary hashes and `test_quran_data_rules` counts; decide version/golden update or document frozen limitation; extended no action except Susi glyph data note. |
| 13 | **YES (partial Hafs: primary `hamzat_wasl` flag missing at ayah start; start variants correct); related start-r bug** | 1:2 w0 primary `ٱ None, []` (no `hamzat_wasl`), start variant `أ fatha`; 1:6 w0 primary `ٱ None, []`, start variant `أ kasra`; 1:6 w1 `ٱلصرٰط` primary `hamzat_wasl`, start variant `أ fatha`. Scan: 220/220 ayah-initial `ٱ` words lack primary `hamzat_wasl`; all 220 have start variants (fatha 169, kasra 33, damma 18). `_hamzat_wasl_haraka` returns fatha for definite article (correct; report's “i for ال” not present). | All 19 non-Hafs flag `hamzat_wasl` on 1:2/1:6 word 0 and start-variant correctly (fatha/kasra); extended root `engine.py:1051–1052` tags every `ٱ`. `secondary_embedder.py:434–488` start vocalization shared; start-r bug shared by all 20 (see item 3). | **Medium** (Hafs primary rule flag omission; frozen by golden sura hashes + rule count 13,599) + start-r **Medium** shared | Hafs primary flag fix needs golden/rule-count decision; extended fixed. Fix start-r re-eval separately (see item 3). |
| 14 | **NO (fixed/N/A in embedding)** | 2:2 w5 `هدى`: primary د `fathatan, idghaam_no_ghunnah`, seat ى `None, [idghaam_no_ghunnah,silent]`; stop variant د `fatha` (no qalqalah), seat ى `None, [madd_2]`; `realize(stop_words=[5])` length 28 = full ayah, only paused word’s vectors replaced. No fabricated qalqalah; madd al-ʿiwaḍ correct. | Shared secondary stop logic; non-Hafs e.g. Warsh 2:2 stop also gives د fatha, seat `madd_2`; extended overlay/Warsh tests pass; `realize` is by design length-preserving (rest of ayah retained; phonemizer truncation is different API). | None | None. |

## 2. Details and reproduction

### Item 1 — Rāʾ at waqf after long vowel + kasra (3:16)
**Claim:** phonemizer decides rāʾ heaviness from waṣl kasra and never re-evaluates at stop; correct heavy r.

**Embedding check:** `D(3,16,10)` gives:
```
(46, ('ٱ', None, 0, ['hamzat_wasl']), ...)
(47, ('ل', None, 0, ['lam_shamsiyyah']), ...)
(48, ('ن', 'fatha_shadda', 0, ['ghunnah']), ...)
(49, ('ا', None, 0, ['madd_2']), stop ('ا', None, 0, ['madd_246']))
(50, ('ر', 'kasra', 0, []), stop ('ر', 'sukun', 1, []))
```
Primary waṣl r is light (`isti=0`, kasra); stop r is heavy (`isti=1`, sukun). `SifatEditor` (`embedder/sifat_editor.py:98–150`) is re-run for stop words by `secondary_embedder.py:397–403` (`_reapply_sifat`). Corpus scan of all 6,236 āyāt found 46 verse-end rāʾ with waṣl kasra after a long-vowel letter (`ا/ى/ٰ`): **46/46** stop variants have `isti=1` (0 failures). The report's ~68 count appears to use a wider class definition; no failure in this embedding class.
**Verdict:** NO (embedding correct/fixed).
**Tests:** `test/test_tajweed_embedder_secondary.py:474–495` parametrized stop-rāʾ tests include related cases (2:24 `ٱلنَّارُ`, 89:1, 2:20, 34:12); 3:16 kasra itself is not a named test but the corpus scan passes.
**20-riwayah:** shared base `SifatEditor` + `RiwayahSifatEditor` (`riwayat/sifat.py:101–122`); all 20 checked on 3:16, all emit r stop `sukun, isti=1`. No action.

### Item 2 — Rāʾ at waqf after yāʾ sākin (2:20)
`D(2,20,24)`:
```
(101, ('ي', None, 0, ['madd_2']), stop ('ي', None, 0, ['madd_246']))
(102, ('ر', 'dammatan', 1, ['idghaam_ghunnah']), stop ('ر', 'sukun', 0, []))
```
Primary waṣl r is heavy (dammatan → isti 1); stop variant is light (`isti=0`) because `sifat_editor.py:137–139` explicitly handles `prev_letter == "ي"` at stop, and `secondary_embedder.py:397–403` re-runs the editor. Corpus scan found 178 verse-end rāʾ after yāʾ sākin/long yāʾ: **178/178** stop variants `isti=0`.
**Verdict:** NO (embedding correct).
**Tests:** direct parametrized case `(2, 20, "قَدِيرٌ", False)` at `test_tajweed_embedder_secondary.py:484`; would catch regression.
**20-riwayah:** shared; all 20 checked at 2:20 stop `isti=0` (Warsh primary r is already light due profile; stop still 0). No action.

### Item 3 — Rāʾ after elided hamzat waṣl (2:40, 77:48, 24:28) and related start-variant defect
Reported waṣl cases all have primary r heavy:
- 2:40 w12 `فٱرهبون`: `ر sukun, isti=1`
- 77:48 w3 `ٱركعوا`: `ر sukun, isti=1`
- 24:28 w13 `ٱرجعوا` and w14 `فٱرجعوا`: `ر sukun, isti=1`

`SifatEditor` explicitly handles `prev_letter == "ٱ"` (`sifat_editor.py:128–131`, `set_isti_la(i, True)`), matching the report's expected heavy r. **Verdict for item 3 as reported: NO (embedding correct).**

**Related surviving Hafs defect (start variants):** `SecondaryPhonemeEmbedder._start_word` (`embedder/secondary_embedder.py:469–488`) converts initial `ٱ` to `أ` with fatha/kasra/damma and clears flags, but never re-runs the sifat editor for other letters in the word. Starting at `ٱرْكَعُوا` / `ٱرْجِعُوا` pronounces hamzat waṣl with **kasra**, so the following sākin rāʾ should become light (tarqīq), but its start variant remains `isti=1`:
```
77:48 w3 ٱركعوا: start variant index10 = ('أ','kasra',0,[]); index11 r = ('ر','sukun',1,[])
24:28 w13 ٱرجعوا: start variant index48 = ('أ','kasra',0,[]); index49 r = ('ر','sukun',1,[])
12:81 w0 ٱرجعوا: start variant ('أ','kasra'), r isti=1
89:28 w0 ٱرجعى: start variant ('أ','kasra'), r isti=1
```
Hafs corpus scan: 21 words begin with `ٱر` and have a start variant; **20 have kasra start and keep r heavy wrongly** (the remaining 38:42 `ٱرْكُضْ` starts with damma, where heavy is correct). Existing test `test_raa_after_hamzat_wasl_is_heavy` (`test_tajweed_embedder_secondary.py:498–501`) checks only the primary vector of 89:28, not the start variant; no test covers start-variant r heaviness.
**20-riwayah:** primary r after elided hamzat waṣl is heavy for all 20 checked (2:40/77:48/24:28; full packs with normalized alif spellings like `فارهبون` also have r isti=1). Start-variant bug is shared: every one of the 20 tried on 11:42 `ٱركب`, 24:28 `ٱرجعوا`, 12:81 `ٱرجعوا` yields `('أ','kasra')` + r isti=1; root `secondary_embedder.py:434–488` and `riwayat/secondary.py:81` (delegates start variants to base, no sifat patch). Hafs golden fixture `11_41` pins start variants including word 1 `ٱركبوا`; fixing Hafs legacy would change that golden slice. **Suggested fix:** re-run sifat editor for start variants (or at least recompute r heaviness after changing initial vowel) in shared `secondary_embedder`; for Hafs-frozen policy, patch extended wrapper for 19 riwayat and add Hafs-specific golden decision. Severity **Medium**.

### Item 4 — Implicit fatḥa on rāʾ, 11:41 `مَجْرَىٰهَا`
Current Hafs vector:
```
(21,'م','fatha')(22,'ج','sukun',qalqalah)(23,'ر',None,isti0,['imala'])
(24,'ى',None,['madd_2'])(25,'ٰ',None,['madd_2'])(26,'ه','fatha')(27,'ا',None,['madd_2'])
```
The underlying embedding observation is real: rāʾ has **no explicit haraka state (`None`)**, isti=0 and `imala`; `SifatEditor` only handles states fatha/damma/kasra/sukun (`sifat_editor.py:98–107`), so state `None` falls through and leaves isti 0. However, **the report's premise differs from this repo's documented Hafs contract**: `docs/riwayat/research.md:435,453,455` states Hafs has only 11:41 `مَجْر۪ىٰهَا` imala (legacy `imala` on rāʾ) and explicitly freezes it; `test/golden/hafs_golden.json` fixture `11_41` pins the current primary/stop/start vectors. Thus this is **N/A / contradicted premise** if the repo's Hafs reading is authoritative; if the report's “Hafs heavy majrāha/no imala” is authoritative, it is a legacy-frozen conflict requiring a contract + golden change. `SifatEditor` also skips a rāʾ with no haraka, not only 11:41, but Hafs legacy golden freezes all primary outputs.
**20-riwayah:** fatḥ readers (Qalun, Bazzi, Qunbul, Hisham, Ibn Dhakwan, Shubah, Ibn Wardan, Ibn Jammaz, Ruways, Rawh) have `ر fatha, isti=1` (correct heavy/fatḥ); Warsh (taqlīl) and Duri/Susi (imala/taqlīl) have r fatha/isti1 with flag on carrier; Hamza/Kisaʿi/Khalaf overlays have r `None, isti=0` with carrier `imala` (no explicit fatḥa on r, same representation gap for imala readers, while fatḥ readers are clean). Severity: N/A for Hafs contract; Low residual for legacy haraka state; recommend documentation/contract clarification rather than silent Hafs change.
**Tests:** golden fixture 11_41 freezes output; no semantic test asserts report's expected heavy.

### Item 5 — General sākin-chain rule
`SifatEditor` already implements the chain: for a stopped final rāʾ with sukun (`sifat_editor.py:133–150`), it looks at the previous letter, then `word_vowel_before(i-2)` (nearest short vowel within the word), and treats `prev_letter == "ي"` as tarqīq; `secondary_embedder.py:397–403` re-runs it with `wasl_embeddings` to resolve مصر/القطر tie. Verified:
- 89:1 `وٱلفجر` → stop r `sukun, isti=1` (heavy)
- 103:1 `وٱلعصر` → stop `isti=1`
- 34:12 `ٱلقطر` → stop `isti=0` (light; waṣl r kasra)
- 12:21 `مِّصْرَ` / 2:61 `مِصْرًا` → stop r fatha/isti=1 (heavy)
- 89:4 `يَسْرِ` → special `WAQF_TARQEEQ_RAA_WORDS={"يسر"}` gives stop isti=0 (intentional; test at `test_tajweed_embedder_secondary.py:531–537`)
Corpus scan of final rāʾ preceded by a sākin consonant and a short vowel found 14 occurrences; all match intended rule (one intentional `يسر`). Existing parametrized tests cover `والفجر`, `والقطر`, `مصر`, `الذكر`, `منهمر`, `قدير`, `خير` (`test_tajweed_embedder_secondary.py:474–490`).
**Verdict:** NO (embedding correct).
**20-riwayah:** shared; all 20 checked examples use base `SifatEditor`/`RiwayahSifatEditor` (`riwayat/sifat.py:113–122`) and match (e.g., 3:16/2:20/89:1/103:1/34:12/خسر stop heavy/light; Warsh profile extra tarqīq applies only moving rāʾ rules). No action.

### Item 6 — ى with shadda (2:256 `ٱلْغَىِّ`, 11:42 `يَٰبُنَىَّ`)
Hafs decoded:
- 2:256 w8 `ٱلغى`: `ى` = (`kasra_shadda`, isti 0, no madd flags); stop `ى` = `sukun_shadda`, no madd.
- 11:42 w12 `يٰبنى`: `ى` = (`fatha_shadda`, isti 0, no madd); stop `sukun_shadda`.
Corpus scan: 205 vectors with `ى` shadda state (80 fatha_shadda, 75 kasra_shadda, 50 damma_shadda), none carry `madd_2`/`madd_6`/madd flags. Embedding therefore treats ى with shadda as a geminate consonant (correct `lɣajji`, `bunayya`), not as a long vowel; the phonemizer `_is_long_vowel` bug has no embedding analogue.
**Verdict:** NO (N/A phonemizer; embedding correct).
**20-riwayah:** all 20 checked at 2:256 use consonant shadda state with no madd (`ى`/`ي kasra_shadda`); 11:42 riwayat have differing farsh vowel on final yāʾ (Hafs fatha_shadda; Warsh/Qalun/Hisham/ID/Khalaf/Ishaq/IW `kasra_shadda`), a riwayat reading difference, not a long-vowel-carrier bug. No action for this defect.
**Tests:** no specific shadda-ى test; behavior correct by inspection/corpus scan.

### Item 7 — ى sākin / diphthong (2:20 `شَىْءٍ`)
Hafs:
```
2:20 w23 شىء: (96,'ش','fatha',[])(97,'ى','sukun',[])(98,'ء','kasratan',['ikhfa'])
stop w23: (98,'ء','sukun',[])
```
`ى` is a consonant with state sukun, no madd flag; stop retains sukun; `ء` takes stop sukun. Corpus scan found 220 `ى` sukun vectors, none with madd flags. Embedding correctly represents diphthong `shayʔ`; phonemizer's long-vowel `_is_long_vowel` bug is N/A/not present in Hafs.
**20-riwayah:** Hafs and all 7 full packs use `ي` spelling (`شيء`, state sukun, no madd); **all 12 overlays** use Hafs base `ى` spelling and produce **false `madd_muttasil` on `ى` (state sukun)**:
```
2:20 hisham / ibn_dhakwan / khalaf_an_hamza / khallad / abu_al_harith / duri_kisai /
      ibn_wardan / ibn_jammaz / ruways / rawh / ishaq / idris:
      ('ى','sukun', ['madd_muttasil'...])   # Khalaf/Khallad also 'sakt'
```
Hisham full-corpus scan: 202 vectors / 5 unique words (`شىء` 190, `بشىء` 6, `لشىء` 4, `لشاىء` 1, `وشىء` 1). Root: `riwayat/engine.py:764–776` `_is_carrier_token` treats `ى` as carrier whenever no short vowel/shadda (does not exclude `sukun`), then `:821–823` sees following hamza in same word and adds `madd_muttasil`. Hafs/legacy and full packs are clean. **Severity: Medium (extended overlays, 12 riwayat).** Suggested fix: extend the sukun/base exclusion in `_is_carrier_token` for `ى` (as already done for `ي` at `:792–793`). Existing tests do not cover `شىء` overlay; Hafs tests don't target ى sukun.

### Item 8 — Long vowel before hamzat waṣl (2:11 `فِى ٱلْأَرْضِ`, 2:256 `فِى ٱلدِّينِ`)
Hafs decoded:
```
2:11 w5 فى: (18,'ف','kasra',[])(19,'ى',None,['madd_2','silent']); stop 19: ('ى',None,['madd_2'])
2:256 w2 فى: same
```
The embedding does not have a `madd_6` here and does not emit a plain vowel: it marks final long-vowel `ى` **silent in waṣl** and `madd_2`; at stop it un-silences it to `madd_2` (`secondary_embedder.py:325–335`; test `test_tajweed_embedder.py:381–412` `test_silent_on_alif_before_hamzat_wasl`; `test_cross_ayah_silent_alif`). Embedding has no duration count; the report's “correct 6 counts” has no direct embedding field, and the repo's documented/legacy behavior models silent+natural madd (not `madd_6`). **Status: N/A / different guarantee in Hafs** (if product declares 6-count madd lāzim required, it would need a new rule policy + golden/version change; not currently a Hafs embedding bug under repo contract).
**20-riwayah:** 12 overlays (Hafs base `فى`) and Hafs emit `madd_2,silent`; **7 full packs** using normalized `في` — Qalun, Warsh, Bazzi, Qunbul, Duri Abu Amr, Susi, Shubah — emit `ي None, [madd_2]` with **no `silent`** at 2:11/2:256. Root: `riwayat/engine.py:1063–1066` checks only `t.letter in ("ا","ى")`, omitting final long-vowel `ي` before `ٱ`. This is an extended-engine inconsistency vs architecture "silent on alif/ى before ٱ/silent seat (mirror Hafs)". **Severity Low–Medium (extended, 7 full packs).** Suggested fix: include long-vowel `ي` (after kasra, appropriate state) in silent handling; farq/6-count remains out of current model (`research.md:1198`).
Existing Hafs tests: `test_silent_on_alif_before_hamzat_wasl` would catch missing Hafs silent flag; no 6-count test (it does not exist in layout).

### Item 9 — Hamza on tatweel / phantom wāw / أنا mid-verse (2:62, 2:86, 27:9)
Embedding findings:
1. **Tatweel word-boundary defect (present, Hafs legacy).** `2:62` `وَٱلصَّٰبِـِٔينَ` is split into two words: w6 `وٱلصٰب` (indices 33–38) and w7 `ٔين` (39–41). `2:86` `بِٱلْـَٔاخِرَةِ` is split into w5 `بٱل` and w6 `ٔاخرة`. `2:4`, `2:8`, `2:31`, `2:33`, `2:34`, `2:35`, `2:39`, `2:41`, `2:61` (`ٱلنَّبِيِّـۧنَ` → `ٱلنبي` + `ۦن`), etc. show the same. Corpus: **741 ayat / 811 word tokens / 812 tatweel chars**; `tajweed_embedder.py:871–893` treats any char not in `letters`, `diacritic_chars`, `marker_chars`, `pause_chars` as a word break; tatweel `ـ` is in none (confirmed `e.marker_chars/diacritic_chars/pause_chars/letters`), so every tatweel closes `current_word`. Expected: tatweel is orthographic elongation inside a word and should be ignored without closing the word. Golden fixtures `2_124`, `2_125`, `3_75`, `3_81`, `17_72` contain tatweel and pin the split `words`/stop/start arrays; fixing Hafs legacy needs a golden/contract decision.
2. **Hamza itself is present**: 2:62 word `ٔين` has letter `ٔ` state `kasra`, then `ي` `madd_2`, `ن` fatha; 2:86 `ٔاخرة` has `ٔ fatha`, `ا madd_2`, `خ kasra`, `ر fatha`, `ة kasra`. This is not the phonemizer's “missing/shifted hamza” bug; letters/harakāt are present, only word segmentation is wrong. (`ٔ` is a separate letter index 36 in the legacy alphabet; expected hamza kasra/fatha.)
3. **`أُو۟لَٰٓئِكَ` 2:86:** Hafs vectors `(أ damma)(و sukun, [madd_2,silent])(ل fatha)(ٰ madd,[madd_muttasil])(ئ kasra)(ك fatha)`. The phantom-wāw extra-phoneme bug is not present in the sense that `و` is marked `silent`; however Hafs also carries `madd_2` on the silent wāw (legacy raw rule; observed; extended Warsh/Qalun `أولٰئك` have `و sukun, []`, no madd_2/silent). Worth noting as a low-severity Hafs legacy inconsistency, frozen by golden/rules.
4. **`أَنَا` 27:9:** `أ fatha`, `ن fatha`, `ا None, [madd_2,silent]`; stop variant `ا madd_2`. Hafs correctly marks final alif silent in waṣl (short `ana`) and natural madd at stop; phonemizer's `ʔana:` bug is N/A/not present.
**Verdict:** YES (partial) for Hafs: tatweel word segmentation bug present; hamza/ana phoneme claims N/A/not present; low wāw `madd_2` observation. **20-riwayah:** all 19 non-Hafs use single-word segmentation at 2:62/2:86/10:51/27:9 (verified all 20: Hafs 26/14/12 words vs others 24/13/11; 27:9 6 for all), and extended `أولٰئك` does not set Hafs's silent+madd_2 on wāw; so this defect class is **Hafs-legacy-only** (extended fixed). Severity **Medium** (word alignment/stop-start boundaries for 811 tokens; letters/vectors intact). Suggested action: fix Hafs word builder to skip tatweel without closing word (golden/version decision) or document freeze; extended no action. Tests: none assert tatweel segmentation; golden fixtures freeze split words only indirectly.

### Item 10 — Muqaṭṭaʿāt (2:1 `الٓمٓ`)
Hafs vectors for 2:1 word 4 `الم`: `ا None []`, `ل madd ['madd_6']`, `م madd ['madd_6']`. This matches the expected Hafs letter-name madd types (no madd on alif; 6-count `madd_6` on lām/mīm). 20:1 `طه`: `ط None isti1 ['madd_2']`, `ه None ['madd_2']`; 10:1 `الر`: `ا []`, `ل madd ['madd_6']`, `ر None ['madd_2']`; 19:1 `كهيعص`: `ك/ع/ص madd ['madd_6']`, `ه/ي ['madd_2']`; 36:1 `يس`: `ي ['madd_2']`, `س madd ['madd_6']` — matches Hafs natural-madd set `حيطهر` and `madd_6` for the rest (`rules_gen/tajweed_classifier.py:73,538–559`; tests `test_tajweed_embedder.py:228–301`, `test_no_variants_for_muqattaa`).
This is **N/A to the embedding model** (no letter-name lexer/pronunciation output; it encodes orthographic letters + rule flags). Hafs rule flags are consistent with its documented convention. **20-riwayah:** extended engine applies `madd_6` to all muqattaat letters for 19 non-Hafs (e.g., Qalun 2:1 `ألم` all `madd_6`; Bazzi 20:1 `طه` both `madd_6`; 10:1/19:1/36:1 all `madd_6`) per architecture, intentionally not Hafs's `حيطهر` 2-count set; Abu Ja'far adds `sakt`; no defect. Tests cover. No action.

### Item 11 — Madd farq (10:51 `ءَآلْـَٰٔنَ`)
Hafs decoded words 6/7:
```
w6 ءال: 20 ('ء','fatha',[]) ; 21 ('ا','madd',['madd_6']) ; 22 ('ل','sukun',[])
w7 ٰٔن: 23 ('ٔ','fatha',[]) ; 24 ('ٰ',None,['madd_2']) ; 25 ('ن','fatha',[])
```
The phonemizer's missing-hamza bug is **not present** in embedding: both hamza letters (`ء`, `ٔ`) are present with fatha, and `مadd_6` is on the first alif (madd farq), with `madd_2` on the second dagger alif. The surviving Hafs defect is the **same tatweel word split** as item 9: `ءَآلْـَٰٔنَ` is split into two words `ءال` + `ٰٔن` because `ـ` closes the word (`tajweed_embedder.py:871–893`), whereas expected one word. Golden corpus primary hash locks this; 10:51 is not a golden fixture.
**20-riwayah:** all 19 non-Hafs produce a single word (`ءالٰن`/`ءالٰٔن`) and have both hamza letters; **flags differ**: Hafs has `madd_6` on the first alif; non-Hafs have `madd_2` (and Warsh `madd_badal`), not `madd_6`. Research (`research.md:1198`) lists madd farq as out of MVP scope/no relevant difference found; if the report's 6-count farq requirement is adopted, extended profiles would need a farq rule/madd_6 update (and Hafs already has it). **Verdict:** YES (word split Hafs legacy-only); hamza bug NO/N/A; extended farq gap Low/known scope. Severity Medium for Hafs word segmentation. Tests: none for 10:51; extended single-word status verified.

### Item 12 — Ṣilat hāʾ al-kināyah (11:42, 2:37, 27:9, 10:51, 25:69)
Hafs decoded glyphs:
- 11:42 w8 `ٱبنهۥ`: `ه damma`, `ۥ None, []`; stop `ۥ None, ['silent']`, h `sukun`
- 2:37 w7 `إنهۥ`: `ه damma`, `ۥ None, []`; stop silenced
- 27:9 w1 `إنهۥ`: `ۥ madd, ['madd_munfasil']` (before `أنا`); stop silenced
- 10:51 w5 `بهۦ`: `ۥ madd, []` (before `ءال` after pause mark ۚ); stop silenced
- 25:69 w6 `فيهۦ`: `ۥ None, []`; stop silenced
The embedding **does preserve the small ۥ/ۦ as a separate letter vector and silences it at stop** (`secondary_embedder.py:286–299`), but primary rule flags are incomplete/absent: corpus scan of all ۥ/ۦ immediately after `ه`:
- 1,840 non-hamza (sughra) cases: **none** have `madd_2` (state `None`); includes 2:37, 11:42, 25:69;
- 77 hamza (kubra) cases: **no `madd_munfasil`** (incl. 10:51 `بهۦ`, 2:80 `عهدهۥ`, 2:109 `بأمرهۦ`; these commonly have a pause mark between glyph and next word);
- 244 hamza cases have `madd_munfasil` (e.g., 27:9);
- 2 cross-ayah cases (75:16, 80:24) have `madd_munfasil`.
So the report's “no ṣila logic” maps to **missing primary madd flags** (no `madd_2` on 1,840 sughra glyphs; missing `madd_munfasil` on 77 kubra glyphs), while glyph letters/stop silencing are present. Root: Hafs rule data/classifier has no hā-ṣila madd rule (only inline glyph letters); `secondary_embedder.py:286–299` handles stop silencing only; `test_quran_data_rules.py` rule counts and golden fixture 25_69 freeze primary.
**20-riwayah:** all 19 non-Hafs examined at 11:42/2:37/27:9/10:51 emit `madd_2` for sughra glyphs and `madd_munfasil` for kubra glyphs (e.g., 11:42 `ۥ [madd_2]`; 2:37 `ۥ [madd_2]`; 27:9 `ۥ [madd_munfasil]`; 10:51 `ۦ [madd_munfasil]`; Susi 2:37 text omits the `إنهۥ` glyph but `ربهۦ` has `madd_2`), and stop variants silence them. The extended engine (`riwayat/engine.py:803–810` carrier for ۥ/ۦ, madd classification `:830–855`) already fixes this for 19 riwayat. Hafs defect is **Hafs-legacy-only**; fixing primary Hafs changes golden/rule counts; otherwise document frozen limitation. Severity **Medium**.
**Existing tests:** `test_ha_silah_dropped_at_stop` (`test_tajweed_embedder_secondary.py:216–221`) checks stop silencing only; `test_quran_data_rules` locks rule counts; no test checks Hafs primary `madd_2`/`madd_munfasil` on silah glyphs (and no test would catch missing 1,840 sughra flags).

### Item 13 — Ibtidāʾ on hamzat waṣl (1:2, 1:6, 1:6 `ٱلصِّرَٰطَ`)
Hafs **start variants are correct**:
```
1:2 w0 ٱلحمد: primary ('ٱ',None,[]); start variant ('أ','fatha',0,[])  # al-ḥamdu
1:6 w0 ٱهدنا: primary ('ٱ',None,[]); start variant ('أ','kasra',0,[])  # ihdina
1:6 w1 ٱلصرٰط: primary ('ٱ',None,['hamzat_wasl']); start variant ('أ','fatha',0,[])  # aṣ-ṣirāṭa
```
`_hamzat_wasl_haraka` (`secondary_embedder.py:490–518`) correctly returns fatha for definite article/`للَّه`, kasra for verbs/ʿāriḍah exceptions, damma for permanent third-letter damma; report's “returns i for any word starting ل” is not present in this implementation. Also start variants do not gate on the primary `hamzat_wasl` flag; they check `letters[first] == "ٱ"` directly.
**Surviving Hafs defect (primary rule flag only):** all **220/220** ayah-initial `ٱ` words (first character of the āyah text) have **no `hamzat_wasl` flag** in primary vectors (e.g., 1:2, 1:6, 1:3, 2:3, 2:15); all 220 have correct start variants (169 fatha, 33 kasra, 18 damma). The classifier/rules data omits the rule at āyah char 0 (`rules_gen/tajweed_classifier.py:140–145` attributes; `data/tajweed.rules.json`); `test_quran_data_rules.py:36` pins `hamzat_wasl: 13599` and golden sura primary hashes freeze all primary vectors. Report's item 13(a) is therefore **partially present** (primary flag omission, not an ibtidāʾ vowel failure); item 13(b) is not present. **20-riwayah:** all 19 non-Hafs emit `hamzat_wasl` on 1:2/1:6 word 0 (`riwayat/engine.py:1051–1052` tags every `ٱ`) and have correct start variants; Hafs primary flag omission is **Hafs-legacy-only**, frozen by golden + rule-count test. Severity **Medium** (Hafs rule-output omission). Also note the shared start-variant rāʾ heaviness bug (item 3) affects start output and is not covered by existing tests; golden fixture 11_41 includes a start variant for `ٱركبوا`.
**Tests:** `test_hamzat_wasl_*` (`test_tajweed_embedder_secondary.py:224–282`) cover start vowels; `test_raa_after_hamzat_wasl_is_heavy` primary only; no test for primary ayah-start `hamzat_wasl` flag or start-variant r heaviness.

### Item 14 — Mid-ayah waqf (2:2 stop at `هُدًى`)
Hafs 2:2 w5 decoded:
```
primary: (18,'ه','damma',[])(19,'د','fathatan',['idghaam_no_ghunnah'])(20,'ى',None,['idghaam_no_ghunnah','silent'])
stop:    (18,'ه','damma',[])(19,'د','fatha',[])(20,'ى',None,['madd_2'])
realize(stop_words=[5]): output length 28 = primary length; only indices 19/20 replaced; rest of ayah unchanged.
```
No fabricated qalqalah: `ended_sakin` is false for madd al-ʿiwaḍ, so `secondary_embedder.py:370–375` does not run qalqalah; `د` is `fatha` (not sukun) and `ى` carries `madd_2`. `secondary_embedder.py:308–318` handles written-seat madd al-ʿiwaḍ; `test_tanween_fath_seat_silent_in_wasl` and `test_realize_identity_and_pause` cover the mechanism; golden fixture `2_2` pins primary/stop/start vectors. “Rest of ayah still emitted” is the embedding API's documented length-preserving `realize()` behavior (vectors for full ayah; stop variants swap only paused word), not a bug against this library; the phonemizer's truncation expectation is N/A here.
**Verdict:** NO (embedding correct/N/A truncation). **20-riwayah:** shared secondary; Warsh/Qalun/etc. 2:2 stop similarly yields `د fatha` + seat `madd_2` (tested in round 1 / module); no defect. No action.

## 3. Test coverage summary (Hafs legacy)

| Item | Existing tests that touch it | Would they catch the surviving Hafs issue? |
|---|---|---|
| 1 | `test_raa_tafkheem_at_stop` parametrized (`2:24`, `2:20`, `89:1`, `34:12`, ...); golden fixtures | Related class covered; 3:16 not direct, but corpus passes. |
| 2 | `test_raa_tafkheem_at_stop` includes `(2,20,"قَدِيرٌ",False)` | Yes for 2:20; passes. |
| 3 / start-r | `test_raa_after_hamzat_wasl_is_heavy` checks primary 89:28 only; no start-r test | **No** for start-variant r heaviness; golden `11_41` freezes one occurrence. |
| 4 | golden fixture `11_41` primary/stop/start | Golden catches any change but does not assert report's heavy expectation; repo contract freezes imala. |
| 5 | `test_raa_tafkheem_at_stop` (12 param cases); `test_yasri_tarqeeq_at_stop` | Yes (all pass). |
| 6 | None specific | No specific test; behavior correct in probe/corpus. |
| 7 | None specific for ى sukun; extended overlay bug not tested | No for extended overlay `madd_muttasil` bug. |
| 8 | `test_silent_on_alif_before_hamzat_wasl`, `test_cross_ayah_silent_alif` | Only tests `silent` exists; no 6-count expectation; extended full-pack missing `silent` not tested. |
| 9 / 11 | No test for tatweel segmentation; golden fixtures `2_124`, `2_125`, `3_75`, `3_81`, `17_72` freeze split `words`/variants | Golden catches changes but does not assert correct one-word segmentation; surviving bug remains. |
| 10 | `test_madd_6_present_in_muqattaat`, `test_muqattaat_madd_types`, `test_no_variants_for_muqattaa` | Covered and pass. |
| 12 | `test_ha_silah_dropped_at_stop` (stop only); `test_quran_data_rules` rule counts; golden `25_69` primary | **No** test asserts primary `madd_2`/`madd_munfasil` on silah glyphs; surviving flags missing. |
| 13 | `test_hamzat_wasl_definite_article_fatha`/verb/damma/exception tests start variants; `test_quran_data_rules` count; golden hashes | Start variants covered/pass; **no** test for primary ayah-start `hamzat_wasl` flag or start-r re-eval. |
| 14 | `test_tanween_fath_seat_silent_in_wasl` (4:11), `test_realize_identity_and_pause`, golden `2_2` | Mechanism covered; pass. |

## 4. Consolidated findings and recommended scope

**Surviving Hafs-legacy defects (all on frozen legacy path unless noted):**
1. **Tatweel word segmentation (Items 9, 11; Medium):** 811 Hafs tokens/812 tatweel chars split at `tajweed_embedder.py:871–893`; examples 2:62 `وٱلصٰب`+`ٔين`, 2:86 `بٱل`+`ٔاخرة`, 10:51 `ءال`+`ٰٔن`, 2:4, 2:8, 2:31, 2:33, 2:34, 2:35, 2:39, 2:41, 2:61, etc. Corpus-wide primary vectors contain the letters/harakāt correctly, but `words`, stop/start variant keys, and word alignment are wrong for 811 tokens. Extended engine already fixes this (all 19 non-Hafs single-word; verified all 20 on 2:62/2:86/10:51/27:9). Golden fixtures 2_124/2_125/3_75/3_81/17_72 pin split words; Hafs fix requires golden/version decision.
2. **Ṣilat hāʾ al-kināyah primary madd flags (Item 12; Medium):** missing `madd_2` on 1,840 non-hamza sughra glyphs (e.g. 2:37, 11:42, 25:69), missing `madd_munfasil` on 77 kubra glyphs (incl. 10:51 `بهۦ`, 2:80, 2:109), 244 kubra have `madd_munfasil` (27:9). Glyph vectors present and stop silences them correctly (`secondary_embedder.py:286–299`); Hafs rule data/classifier lacks the primary madd rule. Golden fixture 25_69 and `test_quran_data_rules` counts freeze primary. Extended 19 non-Hafs set these madd flags correctly for glyphs present (Susi 2:37 text lacks `إنهۥ` glyph as a data note).
3. **Ayah-initial `hamzat_wasl` primary flag omission (Item 13; Medium):** 220/220 ayah-initial `ٱ` words have no `hamzat_wasl` flag (`rules_gen/tajweed_classifier.py`/rules data; `test_quran_data_rules.py:36` pins 13,599); start variants are correct (fatha/kasra/damma), so the phonemizer ibtidāʾ failure does not occur. Golden sura hashes/rule count freeze primary. Extended 19 non-Hafs flag `hamzat_wasl` at 1:2/1:6 (`riwayat/engine.py:1051–1052`).
4. **Related shared start-variant rāʾ heaviness bug (Items 3/13; Medium, Hafs + all 20):** `secondary_embedder.py:469–488` changes initial `ٱ` to `أ` with kasra but never re-runs sifat editor; 20/21 Hafs words starting `ٱر` (e.g., 11:42 `ٱركب`, 24:28/12:81 `ٱرجعوا`, 77:48 `ٱركعوا`, 89:28 `ٱرجعى`) keep r `isti=1` in start variants despite kasra (should be light); all 20 riwayat show same on samples. Root shared `secondary_embedder._start_word`; `riwayat/secondary.py:81` delegates without re-evaluation. Existing `test_raa_after_hamzat_wasl_is_heavy` checks primary only; golden fixture 11_41 start variant includes `ٱركبوا`. Suggested fix: recompute sifat in start variants before returning; avoid changing Hafs golden unless accepted.
5. **Related Hafs legacy low observation (Item 9):** 2:86 `أُو۟لَٰٓئِكَ` wāw is marked `silent` (no extra phoneme) but also `madd_2` on the silent wāw; extended Warsh/Qalun `أولٰئك` has `و sukun, []`. Legacy/golden frozen; low.
6. **Disputed/N/A items (not code fixes under current repo contract):** Item 4 Hafs 11:41 imala/r-`None` is documented Hafs imala frozen in golden (fatḥ non-Hafs readers have r fatha/isti1; imala readers r `None`/carrier imala); Item 8 Hafs silent+`madd_2` (no 6-count field; farq out of scope per research); Item 10 embedding has no letter-name lexer and flags match Hafs convention; Item 14 embedding stop is correct and `realize` is length-preserving by design.

**Extended-engine issues found while assessing applicability (not Hafs legacy):**
- **Item 7 analogue (Medium):** all 12 overlays mark `ى` with `sukun` as madd carrier and add false `madd_muttasil` in `شىء` (Hisham scan 202 vectors / 5 word forms; sample all 12 at 2:20; Hafs/full packs clean). Root `riwayat/engine.py:764–776` (`_is_carrier_token` for `ى` ignores sukun) → `:821–823`. Fix: exclude `sukun`/diphthong `ى`; add overlay regression.
- **Item 8 analogue (Low–Medium):** 7 full packs using `في` (Qalun, Warsh, Bazzi, Qunbul, Duri Abu Amr, Susi, Shubah) lack `silent` on final `ي` before `ٱ` at 2:11/2:256; overlays/Hafs have it. Root `riwayat/engine.py:1063–1066` checks only `ا/ى`; fix include long-vowel `ي`.
- **Item 11 farq note (Low/known scope):** extended 19 non-Hafs use `madd_2` (Warsh `madd_badal`) on first alif of 10:51, not Hafs's legacy `madd_6`; research.md:1198 lists farq out of MVP/no relevant difference. If 6-count farq is required, add profile/rule mapping.
- Items 1,2,3-primary,5,6,10,12 (flags),13-flags,14: shared/extended behavior verified correct for all 20; no extended defect for these classes. Item 12 Susi 2:37 text omits the `إنهۥ` glyph (its `ربهۦ` carries `madd_2`); if full silah coverage is required, inspect that pack's source text.

**Owner recommendation:** treat all surviving Hafs items as deliberate **frozen legacy** decisions (or schedule a versioned golden/rule-count update) rather than silently changing `hafs-legacy-1`; fix the **extended engine** defects (item 7 overlay `madd_muttasil`, item 8 full-pack `silent`, and shared start-variant rāʾ heaviness in the extended wrapper) immediately, and add regression tests for item 9/11 tatweel segmentation, item 12 silah flags, item 13 ayah-start `hamzat_wasl`, and start-r heaviness. Re-verify after the concurrent developer edits; mtime snapshot and probe results above are current as of ~17:20 EET.

---

## 5. Final re-verification status note (2026-12-31, appended; historical findings above unchanged)

The Hafs-review follow-up fixes were independently re-verified on the final tree: extended item 7 (all 12 overlays no `madd_muttasil` on sākin `ى`, Khalaf/Khallad `sakt` retained), item 8 in-ayah (`2:11`/`2:256` 7 full packs `silent + madd_2`, stop un-silenced), and start-variant rāʾ (19 non-Hafs light rāʾ after kasra, heavy preserved at 38:42; Hafs legacy frozen) pass; Hafs legacy remains golden-bit-identical and its four frozen items plus extended farq are documented in README/profile limitations/implementation-report §9. However, final adversarial sweeps also found two residual extended issues not fixed by the follow-up: residual lexical overmatch in `riwayat/engine.py:_key_matches` (162 firm false imala/taqlil vectors across 11 profiles) and an extended cross-ayah `silent` gap (216 vectors across 19 non-Hafs). See `docs/riwayat/test-report.md` §10 for evidence, failing independent tests, and the final FAIL/NO-SHIP recommendation; no historical finding in sections 1–4 was altered.

---

## 6. Round-3 final verification note (2026-12-31, appended; historical findings above unchanged)

Round-3 independently re-verified the extended follow-up plus the strict lexical matcher, cross-ayah silent, optional-face text alignment, Qalun supported_rules honesty, and docs corrections. All §10 residual lexical/face/docs items are fixed; emitted-rule audit is 20/20 exact, non-Hafs imala/taqlil totals 5,237 vectors with 0 false-class vectors, Hafs legacy/golden remains unchanged, and item 7/8/start-r remain verified. One low-severity residual was found: cross-ayah `silent` is missing on the final dagger alif `ٰ` of farsh `طُوَىٰ` (79:16→17) in Ibn Wardan/Jammaz/Ruways/Rawh (4 of 695 cross-ayah targets; engine silent rule covers ا/ى/ي only). Final verdict is PASS WITH ISSUES / SHIP with that low follow-up; see `docs/riwayat/test-report.md` §11 for evidence and metrics. No historical finding above was altered.
