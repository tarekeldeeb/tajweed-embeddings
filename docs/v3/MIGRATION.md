# Tajweed Embeddings v3 — Migration Guide (Hafs v3 profile, v3 pack, v2.4 backport)

- **Repository:** `/Users/tarek/repo/tajweed-embeddings`
- **Contract:** `docs/v3/architecture.md` (§1.3, §5, §7, §8), `docs/v3/research.md` (§3 H-01..H-16).
- **Owner:** Dev B (Hafs v3 profile + tables + rules + fixtures + pack + v2.4 backport).
- **Status:** v3 Hafs pack, profile, tables, rule documents and fixtures authored in the v3 tree; **v2.4 backport executed on `hafs-only` (rebased on v2.2.1, no 19-riwayat code)** (all 10 backport commits + golden refresh + manifest; see §2 for exact commit hashes and per-item rule-count deltas).

---

## 1. Hafs v3 behavior and H-01..H-16 resolution

### 1.1 Packaging changes

| Surface | v2.3.1 (legacy Hafs) | v3.0.0 Hafs |
|---|---|---|
| Layout | `hafs-legacy-1`, 86 dims, 23 sorted rules | `riwayat-v3-97`, 97 dims, 34 rules (`EXTENDED_RULE_NAMES` order) |
| Engine | legacy spans (`tajweed.rules.json`, 9 MB) + inline markers + fallback | single `dsl.evaluator.RuleEngine` over compiled rulepack + Hafs profile/tables |
| Effective text | raw Tanzil Hafs (`get_text`) with markers/tatweel | `data/v3/text/hafs.json.gz` (`tajweed-v3-pack-1`, `v3-norm-1`) |
| Hints | none (markers applied at runtime) | `tajweed-v3-hints-1` per āyah: 6 records (1 imala, 1 ishmam, 1 two_hamza, 3 small_seen) |
| `supported_rules` | 23 (hard-coded/legacy data) | 24 computed: the 23 legacy vector rules + `sakt` |
| `rule_metadata` / `optional_faces` | `{}` | populated (sakt, small-seen, imala, ha_sakt, silah) |
| Rule scope | legacy Hafs spans (target/seat flagged) | `source` for all 20 (D-1); idghām target gets `add_shadda`; ikhfāʾ/iqlāb target metadata |

Hafs profile (`rules/profiles/hafs.yaml`) enables the 24 emitted vector rules and disables
the 10 Hafs-inapplicable vector-rule families (`madd_badal`, `silat_mim_jam`, `naql`,
`hamza_ibdal`, `idghaam_kabeer`, `taqlil`, `lam_taghliz`, `ha_kinaya_sukun`, `idkhal`,
`ha_kinaya_damma`). Hafs-only rule documents live in `rules/rules/hafs/`:
`sakt.four_hafs`, `sakt.ha_sakt`, `imala.hafs_11_41`, `ishmam.word_12_11`,
`tas_heel.hafs_41_44`. Hafs-only tables live in `rules/tables/hafs/`:
`sakt_positions`, `small_seen`, `imala_11_41`, `ishmam_12_11`, `tas_heel_41_44`.

### 1.2 H-item table (v3 behavior, v2 backport disposition, fixtures)

Fixtures are sidecars under `rules/fixtures/hafs/` (84 full `tajweed-fixture/1` docs); the
table lists representative locators from `rules/fixtures/hafs/hafs_fixes.yaml` unless noted.
All locators resolve on the Hafs v3 effective text (`word_key` = strict `lex_key`).

| ID | Defect (v2 legacy) | v3 Hafs resolution | v3 rule id(s) / table | v3 fixture locators | v2.4 backport | v2 vector fields / golden impact |
|---|---|---|---|---|---|---|
| **H-01** | Tatweel `ـ` splits words (812 chars / 811 tokens / 741 āyāt; 2:62 26→24 words, 2:86 14→13, 10:51 12→11) | Tatweel stripped in `v3-norm-1`; single words; no word-boundary pause 1 at split; Hafs pack build | pack `build/hafs_pack.py`; all rules on merged tokens | `2:62` w6 `والصابيين` off1 `ٱ` (hamzat_wasl), off4 `ٰ` (madd_2); `2:86` w5 `بالياخرة` off1 `ٱ`; `2:124` w2 `ابراهم` off3 `ٰ`; `2:125` w2 `ابراهم` off3; `3:75` w28 `الامين` off0; `3:81` w4 `النبين` off0; `17:72` w7 `الياخرة` off0/off3 | **Yes** — legacy tokenizer ignores `ـ` inside words; no split pause | pause slice (code 1→0 on 812 splits), `words`, stop/start variant keys; golden `2_124, 2_125, 3_75, 3_81, 17_72` + tatweel suras |
| **H-02** | Ṣila glyphs `ۥ/ۦ` after hāʾ lack primary madd flags (1,840 sughra + 77 kubra) | `madd_2.silah_sughra` on `ۥ/ۦ` after `ه` before non-hamza; `madd_munfasil.silah_kubra` before hamza qatʿ (across pause/āyah); stop silences glyph + hāʾ sukūn; metadata `ha_kinaya_kind: silah` | base rules `madd_2.silah_sughra`, `madd_munfasil.silah_kubra` | `2:37` `ربه` off3 `ۦ`; `11:42` `ابنه` off4 `ۥ`; `25:69` `فيه` off3 `ۦ`; kubra `10:51` `به` occ0 off2 `ۦ`, `2:80` `عهده` off4 `ۥ`; negative `10:51` `به` occ1 off2 (`madd_2`, no munfasil) | **Yes** — add flags on `ۥ/ۦ` after ه (sughra `madd_2`, kubra `madd_munfasil` before hamza qatʿ); metadata additive | primary rules on 1,917 glyphs (+ corpus-wide context count), `madd_2` / `madd_munfasil` counts; golden `25_69` + sura hashes |
| **H-03** | Āyah-initial `ٱ` omitted from `hamzat_wasl` (13,599→13,819; 220 missing) | `hamzat_wasl.every_wasl` flags every `ٱ` incl. āyah-initial | base rule `hamzat_wasl.every_wasl` | `1:2` `الحمد` off0; `1:6` `اهدنا` off0, `الصراط` off0, `المستقيم` off0; negative `2:2` `هدا` off1 `د` | **Yes** — flag āyah-initial `ٱ` (generated rules or runtime fallback) | primary rule on 220 vectors; count 13,599→13,819; suras with āyah-initial `ٱ` |
| **H-04** | Start-variant rāʾ after kasra `ٱر…` stays heavy (20/21 words; 11:42, 24:28, 12:81, 77:48, 89:28) | Shared `kernel/secondary.py` re-runs `ProfileSifatEngine` on start variants for all 20; kasra r light, 38:42 damma heavy | `kernel/secondary.py` (Dev C), no Hafs rule doc | not fixture-expressible (start-variant sifat); unit test 11:42/24:28/12:81/77:48/89:28 + 38:42 | **Yes** — re-run sifat editor in legacy `_start_word` for Hafs | start-variant sifat slice on 20 words; golden `11_41` start vectors; no rule counts |
| **H-05** | Silent-circle wāw `۟` carries spurious `madd_2` (2:86 `أُو۟لَٰٓئِكَ`; 255 `و۟`) | `silent.silent_circle` flags `silent` only on `۟` letters (no `madd_2`); carrier model excludes sukun letters | base rule `silent.silent_circle` | `2:86` `اولايك` off1 `و`; `2:86` `اشترو` off5 `ا`; negative `2:2` `هدا` off1 `د` | **Yes** — drop `madd_2` on silent-circle `و/ي` (audit all 255 `و۟` and `ا۟`) | primary rule slice on ≥204 vectors; `madd_2` count decrease; sura hashes |
| **H-06** | 11:41 imāla on ر with `haraka=None`, both `ى` and `ٰ` madd_2, no metadata | Imāla kubrā on dagger-alif carrier `ٰ`; `r_imala: true`, `imala_kind: kubra`, `carrier: true`; rāʾ fatha + istiʿlāʾ=1 (heavy); `ى` seat no flag (H-12) | `imala.hafs_11_41` + `hafs/imala_11_41` | `11:41` `مجراها` off4 `ٰ` (imala,madd_2, metadata), off2 `ر` (haraka fatha), off3 `ى` (no madd_2/imala) | **Yes** — move imala to carrier; r haraka fatha + isti 1; metadata additive | primary flags/haraka/sifat on 1 word; golden `11_41` |
| **H-07** | Farq / long-vowel-before-waṣl policy unclear; extended 19 farq wrong | Farq `madd_6` via `base/farq_positions` (10:51 first alif); before-waṣl stays `silent` + `madd_2`; counts in `madd_policy` | base `madd_6.farq`, `silent.bare_long_vowel`, `base/farq_positions` | `10:51` `ءاليان` off1 `ا` (madd_6, no madd_2/madd_badal), off4 `ٰ` (madd_2); `2:11` `في` off1 `ى` (silent+madd_2, no madd_6) | **No Hafs vector change** — document policy (10:51 split fixed by H-01) | none (doc); extended 19 change only |
| **H-08** | 10:51 tatweel split + farq | Covered by H-01 + H-07 (`ءَآلَْٰٔنَ` one word; farq `madd_6`) | as H-01/H-07 | `10:51` `ءاليان` off1 / off4 | **Covered** by H-01/H-07 | — |
| **H-09** | Intra-word `ۜ` at 2:245 / 7:69 modeled as pause code 6 + `silent` on `ص` | Intra-word `ۜ` stripped; letter `ص` kept; `optional_seen` + metadata `small_seen: true` + optional sin/sad face; no pause 6, no `silent` | base `optional_seen.small_seen` + hint (pack), `hafs/small_seen`, profile `optional_faces` | `2:245` `ويبصط` off3 `ص`; `7:69` `بصطة` off1 `ص`; `52:37` `المصيطرون` off3 `ص` (faces sin/sin/sad) | **Yes** — strip intra-word `ۜ`; remove pause 6 / `silent` on `ص`; `optional_seen` on 2:245/7:69 (52:37 already) | pause slice, `silent`, `optional_seen` on 2 vectors; sura hashes 2, 7 |
| **H-10** | Sakt positions not represented; pause 6 overwritten at 18:1/36:52/69:28 | `sakt` bit + `sakt_kind: four_hafs` at 18:1, 36:52, 75:27, 83:14; `sakt_between` blocks idghām (83:14); pause precedence `ۜ > ۗ` → category 6; 69:28 hāʾ al-sakt = metadata `ha_sakt: true` + pause 6, no sakt bit | `sakt.four_hafs`, `sakt.ha_sakt` + `hafs/sakt_positions` | `18:1` `عوجا` off3 `ا`; `36:52` `مرقدنا` off5 `ا`; `75:27` `من` off1 `ن`; `83:14` `بل` off1 `ل` (no idghām); `69:28` `ماليه` off4 `ه` (ha_sakt, no sakt) | **Pause subset only** — keep pause code 6 at 18:1, 36:52, 69:28; ۜ outranks ۗ; no intra-word pause (H-09). `sakt` bit is v3-only | pause slice on 18:1/36:52/69:28; golden `18_1`; sura hashes |
| **H-11** | `ghunnah_tafkheem` semantics drift (legacy heavy-ikhfāʾ vs extended shadda-heavy) | Two rule ids: `ghunnah_tafkheem.heavy_ikhfa` enabled all 20; `ghunnah_tafkheem.shadda_heavy` enabled 19 only (Hafs disabled) | base `ghunnah_tafkheem.heavy_ikhfa`, `.shadda_heavy`; profile `features.ghunnah_tafkheem` | `2:4` `من` off1 `ن` (ikhfa + ghunnah_tafkheem); `2:25` `مطهرة` off0 `م` (no ghunnah_tafkheem; shadda_heavy disabled) | **No** — Hafs definition unchanged (classical); 19-profile fix is v3 E-02 | none |
| **H-12** | Double `madd_2` on `ىٰ` / carrier ambiguity (11:41; 69:28; corpus-wide) | Single-carrier model `kernel/carrier.py`: dagger alif `ٰ` is primary carrier; `ى/ي` seat before `ٰ` is `seat` (no madd/imala); `ى` without `ٰ` carrier; `ى`+sukun / shadda not carriers | `kernel/carrier.py`; base madd rules; `imala.hafs_11_41` | `11:41` `مجراها` off3 `ى` (no madd_2), off4 `ٰ` (imala+madd_2); `69:28` `اغنا` off3 `ى` (no madd_2), off4 `ٰ` (madd_2) | **Yes** — drop seat `madd_2` when `ى/ي` immediately followed by `ٰ`; seat not carrier | `madd_2` on bare seat pairs (2,242 pairs in v3 pack; 1,850 had both madd_2 in v2 legacy); `madd_246` stop variants; corpus-wide sura hashes |
| **H-13** | Legacy `silent` fallback only `ا/ى` (spaces only, no pause/next-āyah); no `ي/ٰ` | Unified `silent.bare_long_vowel` for bare `{ا,ى,ي,ٰ}` before `ٱ` across pauses/next āyah (skip seats); tanwīn seat separate `silent.tanwin_seat` | base `silent.bare_long_vowel`, `silent.tanwin_seat` | `2:11` `في` off1 `ى`; `1:6` `اهدنا` off4 `ا`; cross-āyah `20:4` `العلا` off4 `ى` (→20:5 `ٱلرَّحْمَٰنُ`); tanwīn seat `2:2` `هدا` off2 `ى`; negative `2:2` off1 `د` | **Yes** — extend legacy fallback to `ي/ٰ` + pause/next-āyah context | likely few/no Hafs vector changes (v3 pack has 0 bare `ي`/`ٰ` before `ٱ`; 12 cross-āyah `ى` cases); audit + fixtures |
| **H-14** | `optional_seen` only via marker at 52:37 | All three small-seen words under one rule/hint + metadata + optional sin/sad faces (defaults sin, sin, sad) | base `optional_seen.small_seen`; `hafs/small_seen`; profile `optional_faces` | `2:245`, `7:69`, `52:37` locators as H-09 | **Yes** via H-09 (52:37 already flagged) | `optional_seen` on 2:245/7:69; suras 2, 7 |
| **H-15** | No `sakt` bit in 23-rule layout; pause 6 conflates sakt/small-seen | `sakt` bit (layout index 30) + `sakt_kind` metadata; intra-word `ۜ` removed | `sakt.four_hafs` (v3 layout) | as H-10 | **No** — not in 23-rule layout; pause part in H-10 | — |
| **H-16** | `silent` on small-seen `ص` (2:245 idx58, 7:69 idx85) | Small-seen reading is pronounced: never `silent`; `silent.silent_circle` only for `۟` letters | base `silent.*`, `optional_seen.small_seen` | `2:245`/`7:69` fixtures assert `no_flags: [silent]` | **Yes** via H-09 | `silent` cleared on 2 vectors; suras 2, 7 |

Notes on intentional v3 Hafs changes (allowlist entries for system tester, not backported):
- `D24`: lām→rāʾ idghām is emitted as `idghaam_no_ghunnah` for all 20 (Hafs legacy classifier
  put it under `idghaam_mutaqaribayn`); §6.1.
- `D-1` flag scope: v3 Hafs flags only the source token (target gets shadda / metadata).
- `H-12`: v3 drops the seat `madd_2` on `ىٰ`/`يٰ` pairs.
- `E-01`/`D-3`: Allāh natural `madd_2` (`madd_2.allah_lam`) — Hafs matches v2 (`1:1` second lām).
- `D-4`: canonical muqattaat table (Hafs convention unchanged): `2:1` `الم` lām/mīm `madd_6`,
  alif none; `19:1` `كهيعص` hāʾ/yāʾ `madd_2`, kāf/ʿayn/ṣād `madd_6`.
- `D-5`: farq `10:51` `madd_6`; before-waṣl silent+madd_2 (unchanged for Hafs).

---

## 2. v2.4 Hafs backport (branch `release/v2.4`)

### 2.1 Branch & commit plan (§7.1–§7.3)

Base: `hafs-only` rebased on `v2.2.1` (`60e5f10`), with only legacy-Hafs backport fixes (no v2.3 19-riwayat code).
The v2.4 line keeps the v2 86-dim / 23-rule layout (`hafs-legacy-1`) and makes surgical
legacy-path fixes only. One commit per H-item in the order:

| Order | Commit item | Legacy files touched | Fix summary | Named regression test |
|---:|---|---|---|---|
| 1 | **H-01** | `embedder/tajweed_embedder.py` (`_embed_segment`), `embedder/tajweed_rules_embedder.py` (`apply_rule_spans_ex` word mapping) | Strip tatweel `ـ` inside words (normalize) so it never closes a word / never inserts word-boundary pause 1; raw→filtered mapping stays aligned | `test_h01_tatweel_word_merge` |
| 2 | **H-02** | `embedder/tajweed_embedder.py` (primary rule flags / post-pass) | Add `madd_2` on `ۥ/ۦ` after `ه` before non-hamza and `madd_munfasil` before hamza qatʿ (skip pause glyphs, next word/āyah); stop variants already silence (unchanged). No metadata in 86-dim Hafs vectors (`rule_metadata` stays `{}` unless enabled). | `test_h02_sila_sughra`, `test_h02_sila_kubra` |
| 3 | **H-03** | `embedder/tajweed_embedder.py` (primary rule flags) | Flag every `ٱ` in primary including āyah-initial (13,599→13,819) | `test_h03_ayah_initial_hamzat_wasl` |
| 4 | **H-05** | `embedder/tajweed_embedder.py` / `tajweed_rules_embedder.py` post-pass | Drop `madd_2` on letters carrying silent-circle `۟` (esp. `و۟`, `ا۟`); keep `silent` | `test_h05_silent_circle_no_madd_2` |
| 5 | **H-13** | `embedder/tajweed_rules_embedder.py` silent fallback | Extend bare-long-vowel fallback to `{ا,ى,ي,ٰ}` before `ٱ` across pause glyphs and next-āyah context; tanwīn seat separate | `test_h13_silent_scope_extended` |
| 6 | **H-09/H-16** | `embedder/tajweed_embedder.py` (marker/normalization), `tajweed_rules_embedder.py` (pause map) | Strip intra-word `ۜ` (2:245, 7:69) so no pause 6; remove `silent` on small-seen `ص`; set `optional_seen` on 2:245/7:69 (52:37 already) | `test_h09_small_seen_no_pause_no_silent`, `test_h16_small_seen_not_silent` |
| 7 | **H-10 (pause subset)** | `embedder/tajweed_embedder.py` (pause assignment), `tajweed_rules_embedder.py` | Pause precedence: explicit `ۜ` category 6 beats following `ۗ`/ayah-end 5; keep 6 at 18:1, 36:52, 69:28; never intra-word | `test_h10_sakt_pause_code_preserved` |
| 8 | **H-04** | `embedder/secondary_embedder.py` (`_start_word`) | Re-run sifat editor after hamzat-waṣl start vocalization (shared path) → 20/21 `ٱر…` kasra starts light r; 38:42 damma stays heavy | `test_h04_start_ra_re_eval` |
| 9 | **H-06** | `embedder/tajweed_embedder.py` (marker `۪` handling / carrier), `sifat_editor.py` (via haraka) | 11:41: imāla flag on dagger-alif carrier `ٰ`; rāʾ haraka fatha (heavy); no flag on r; (H-12 separate) | `test_h06_imala_carrier_representation` |
| 10 | **H-12** | `embedder/tajweed_embedder.py` / rules post-pass | Drop `madd_2` on `ى` seat immediately before `ٰ` (single carrier); keep carrier `ٰ` madd_2 | `test_h12_single_carrier_seat_drop` |

### 2.1.1 Executed commits on `hafs-only`

| Commit | Item | Summary |
|---|---|---|
| `7ca6772` | hygiene | Copy v2.2.1 golden byte-identically to `test/golden/v2_2_1/` |
| `5606e9e` | H-01 | Strip tatweel (`_embed_segment` + source-text span mapping) |
| `03a3101` + `67e495f` | H-02 | Hāʾ-ṣila madd flags (+1840 sughra incl. surah-end default; +77 kubra) |
| `7b9b352` | H-03 | Flag every `ٱ` incl. 220 āyah-initial (`hamzat_wasl` 13,599→13,819) |
| `a917356` | H-05 | Drop `madd_2` on silent-circle `۟` letters (primary madd_2 54,563→50,575) |
| `8797c0c` | H-13 | Extend silent fallback to bare `{ا,ى,ي,ٰ}`, pause glyphs, next āyah (+3 `silent`) |
| `2fcf135` + `245d9e9` | H-09/H-14/H-16 | Intra-word `ۜ` not pause 6/`silent`; `optional_seen` +2; `silent` −2 |
| `f2cdf3a` | H-10 | Pause precedence + preserve explicit `ۜ` code 6 at āyah end |
| `1194196` | H-04 | Start-variant sifat re-eval (shared base; start variants 18,528→19,117) |
| `d84e6c4` | H-06 | 11:41 imala on carrier `ٰ`, rāʾ fatha/heavy |
| `f68dd91` | H-12 | Single-carrier seat drop (primary `madd_2` 50,575→48,333; stop `madd_2` 8,652→8,260) |

Final corpus rule counts (primary/stop/start) are recorded in
`docs/v3/v2_4_backport_manifest.json` (`items[].rule_counts` +
`final_rule_counts`).  Vector counts: primary 340,378 (unchanged);
stop variants 84,838→84,439; start variants 18,528→19,117.  The refreshed
2.4.0 golden lives at `test/golden/hafs_golden.{json,npz}` and is diffed
against the immutable `test/golden/v2_2_1/` copy by
`scripts/diff_hafs_golden.py` / `test/test_hafs_golden_diff_allowlist.py`.
Changed golden fixtures (26): `1_1`, `2_3`, `2_5`, `2_6`, `2_9`, `2_13`,
`2_14`, `2_124`, `2_125`, `3_75`, `3_81`, `4_35`, `7_44`, `11_41`, `12_11`,
`17_72`, `18_1`, `23_1`, `25_69`, `39_7`, `41_44`, `67_3`, `68_1`, `79_41`,
`83_14`, `114_1`; 110 of 114 surah primary hashes changed (all attributed to
manifest items).

Out of v2.4 scope (documented, v3-only): **H-07** (Hafs vector already farq `madd_6`; policy
documented), **H-08** (covered by H-01/H-07), **H-11** (Hafs classical definition unchanged;
19-profile fix is v3 E-02), **H-15** (`sakt` bit absent from 23-rule layout; pause subset in
H-10). `H-14` lands through H-09 (`optional_seen` on 2:245/7:69; 52:37 already flagged).

### 2.2 Golden refresh procedure (§7.3)

1. **Preserve v2.2.1 reference:** byte-identical copy of `test/golden/hafs_golden.{json,npz}`
   → `test/golden/v2_2_1/` (sha pinned in the manifest). Never modify `v2.2.1`/`v2.2.1-frozen`.
2. **Per-item diffing:** `scripts/diff_hafs_golden.py --base test/golden/v2_2_1 --current test/golden/hafs_golden --allowlist docs/v3/v2_4_backport_manifest.json`
   attributes every changed fixture key/field and every changed `sura_primary_sha256` to a
   manifest item; unexplained diffs error out.
3. **Refresh:** `scripts/capture_hafs_golden.py --update --golden-version 2.4.0 --change-manifest docs/v3/v2_4_backport_manifest.json`
   regenerates `hafs_golden.json` (`version: "2.4.0"`, `base_reference: "v2.2.1"`,
   `change_manifest_sha256`) and `.npz`; recompute stop/start counts.
4. **Flip frozen tests to fix assertions:** `test/test_riwayat_hafs_review_fixes.py::test_hafs_legacy_frozen_characterization`,
   `test/test_riwayat_independent_acceptance.py::test_hafs_review_hafs_legacy_frozen`,
   `test_hafs_review_docs_frozen_honesty`, `test/test_quran_data_rules.py` pinned annotations /
   stop-start counts, README "Frozen Hafs legacy observations", `docs/riwayat/known-issues.md` §2.
5. **New tests:** `test/test_hafs_backport_fixes.py` (per H-item) plus
   `test/test_hafs_golden_diff_allowlist.py`.
6. **Manifest:** `docs/v3/v2_4_backport_manifest.json` (`tajweed-v2-backport-manifest/1`,
   §1.5/§7.3) with per-item commit sha, vector fields, fixtures, rule-count before/after,
   units/suras, tests, reviewer `TBD`; golden block with base copy path and manifest sha.

### 2.3 Backport notes / blockers

- Phase 0 (commit v2.3.1, tag, branch creation) was completed by the repo owner; the backport
  has been executed on `release/v2.4` in its own worktree
  (`/Users/tarek/repo/tajweed-embeddings-v2.4`).
- The v2 legacy Hafs path does not emit `rule_metadata` (86-dim Hafs vectors stay metadata-free
  in v2.4); metadata additions (`ha_kinaya_kind`, `imala_kind`, `r_imala`, `sakt_kind`,
  `small_seen`, `ha_sakt`) are v3-only.
- `sakt` bit (H-10/H-15) and the `ghunnah_tafkheem.shadda_heavy` split (H-11) are v3-only.

---

## 3. API / CLI migration (Hafs)

| Surface | v2.3.1 | v3.0.0 |
|---|---|---|
| `TajweedEmbedder("hafs")` | `embedding_dim=86`, `n_rules=23`, `layout_version="hafs-legacy-1"`, `rule_names` sorted legacy | `embedding_dim=97`, `n_rules=34`, `layout_version="riwayat-v3-97"`, `rule_names = EXTENDED_RULE_NAMES` (not sorted) |
| Rule-slice indices | 23 legacy names | indices 0..22 same legacy order; 23..33 extended rules (incl. `sakt` at 30) |
| `get_text("hafs")` / `.quran` | raw Tanzil Hafs (markers/tatweel) | v3 canonical effective text (`v3-norm-1`; no tatweel/markers, `آ`→`ا`+maddah, pause glyphs kept); `get_text(..., subtext=...)` unchanged |
| `optional_faces` / `rule_metadata` (Hafs) | `{}` | populated: small-seen sin/sad faces at 2:245/7:69/52:37; metadata `sakt_kind`, `ha_sakt`, `imala_kind`, `carrier`, `r_imala`, `small_seen`, `ha_kinaya_kind` |
| `words`, `stop_variants`/`start_variants` keys | split at tatweel (811 tokens) | merged words (812 splits removed; 741 āyāt) |
| New API | — | `engine_info`, `rule_set_version`, `rule_catalog()`, `last_trace`, `text_to_embedding(..., trace=)`, `embedding_to_text(embeddings, layout_version=...)`, module `engine_info()`, `rule_catalog()`, `rulepack_sha256()`, `validate_rulepack()` |
| Decoding old vectors | `hafs-legacy-1` | `embedding_to_text(..., layout_version="hafs-legacy-1")`; `get_layout("hafs-legacy-1")` / `layout_for_v2("hafs")` read-only |
| Padding note | — | Saved v2 Hafs vectors can be padded with 11 zero rule bits to width 97 for structural compatibility only; semantics differ (H-01..H-16, source flag scope, pair mapping) |
| CLI | `--riwayah`, `--arabic`, `--list-riwayat`, `-s/--secondary`, `-q/--quiet` | adds `--explain`, `--trace-level {matched,full}`, `--trace-format {text,json}`, `--list-rules`, `--engine-info`, `--version`; existing flags/exit codes preserved |
| Retired modules | `riwayat.{engine,normalize,secondary,sifat}` used | retired (`normalize` → `build/normalize.py`; secondary/sifat → `kernel/`); `sifat_editor`/`secondary_embedder`/`tajweed_rules_embedder` retired shims |

---

## 4. Hafs v3 pack build & audit (`build/hafs_pack.py`)

Command: `python scripts/build_v3_hafs_pack.py [--check] [--json]`.
Input pinned: `data/quran.json` plain sha256 `98986631…1ed592` (gz sha256 `63c57bd7…38b94`).
Output: `src/tajweed_embeddings/data/v3/text/hafs.json.gz` — `tajweed-v3-pack-1`,
`normalization_version: v3-norm-1`, `hints_version: v3-hints-1`, `basmala_in_ayah: true`,
`surahs[s].ayahs[a] = {text, hafs_ayahs: [a], hints: {version, records}}`, top-level `counts`
(audit). Deterministic canonical JSON + gzip (`mtime=0`, level 9); `--check` is byte-identical.

### 4.1 Normalization and marker→hint/locator mapping

Per whitespace token (`v3-norm-1`):

| Raw input | Handling | Hint/locator produced |
|---|---|---|
| `ـ` tatweel | stripped (never splits a word, never a pause) | — (H-01; 812 chars / 811 tokens / 741 āyāt / 812 word splits removed) |
| `ۧ` (U+06E7) | → `ۦ` (U+06E6) | — (38) |
| `ۨ` (U+06E8) | → `ن` | — (1) |
| `ۢ`, `ۭ` | stripped | — (510 + 99; core nūn-before-bāʾ predicate handles iqlāb) |
| `۪` | stripped | `imala` hint at dagger-alif carrier (`11:41`, idx 25): `{kind: imala, letter_index: 25, letter: ٰ, imala_kind: kubra, carrier: true, r_imala: true}`; table `hafs/imala_11_41` |
| `۫` | stripped | `ishmam` hint at following nūn (`12:11`, idx 21): `{kind: ishmam, letter_index: 21, letter: ن, ishmam_kind: word_12_11}`; table `hafs/ishmam_12_11` |
| `۬` | stripped | `two_hamza` hint at second hamza seat (`41:44`, idx 43; first 42): `{kind: two_hamza, first: 42, second: 43, face: tashil, idkhal: false, carrier: null, madd_rule: null, madd_count: null}`; table `hafs/tas_heel_41_44` |
| `ۣ` | stripped | `small_seen` hint at preceding `ص` (`52:37`, idx 22): `{default_face: sad, alt_face: sin}`; table `hafs/small_seen` |
| intra-word `ۜ` | stripped (`2:245`, `7:69`); not a pause | `small_seen` hint at preceding `ص` (idx 58 / idx 85): `{default_face: sin, alt_face: sad}`; table `hafs/small_seen` |
| word-final/standalone `ۜ` | kept as pause glyph (`18:1`, `36:52`, `69:28`, `75:27`, `83:14`) | pause category 6 via `base/pause_precedence` (`ۜ > ۗ > ۖ > ۚ > ۛ > ۘ > ۙ`); sakt locators in `hafs/sakt_positions` (69:28 = `ha_sakt`, no sakt bit) |
| `آ` | → `ا` + `ٓ` | — |
| `ٰ`, `ٱ`, `ٔ`, `ۥ`, `ۦ`, `۟` | kept as 41-letter alphabet tokens | — |

Hints are validated with `kernel.hints.validate_hints` (range, kind, two_hamza `face`,
small_seen `letter`) and `letter_index` is asserted against the kernel tokenizer.

### 4.2 Audit results (pinned corpus, built pack)

| Metric | Value |
|---|---:|
| Surahs / āyāt | 114 / 6,236 |
| Filtered letters | 340,378 |
| Words | 77,881 |
| Word splits removed (tatweel) | 812 (811 tokens, 741 āyāt) |
| Hint records | 6: `imala` 1, `ishmam` 1, `two_hamza` 1, `small_seen` 3 |
| `ٱ` occurrences | 13,819 (220 āyah-initial → H-03 delta) |
| Silent-circle (`۟`) letters | 3,988: `ا` 3,722, `و` 255, `ي` 10, `ى` 1 |
| After-hāʾ sila glyphs `ۥ/ۦ` (word-final) | 2,163 (excludes 15 non-final `إِبْرَٰهِۦم` spellings); sughra contexts 1,840, kubra contexts 323 (incl. 2 cross-āyah; 2 surah-end glyphs have no next context) |
| `ى/ي`+`ٰ` pairs | bare seat pairs 2,242 (H-12 seat drop); moving consonant pairs 828 |
| Tanwīn seats | 3,156 |
| Pause category counts | 0: 262,565 · 1: 67,284 · 2: 1,682 · 3: 1,972 · 4: 12 · 5: 6,836 · 6: 5 · 7: 22 |
| Pack gz | 315,748 B, sha256 `2d7099965b4534255b0bfeca26aa1e4c3cbc29460349526c2fdb06f51804f007` |
| Pack canonical JSON | 1,848,331 B, sha256 `cdb5dd3cb7995b4e69de65e582d2f1af73daf4247cdc06d34b59bab30913fe1b` |

Count deltas vs research numbers (documented, not errors): research counted "811 token splits"
(811 whitespace tokens carry 812 tatweel chars; reduced legacy word count is 812); research
counted missing sila flags from legacy data (1,840 sughra + 77 missing + 244 existing = 2,161)
whereas the v3 context predicate matches 2,163 word-final after-hāʾ glyphs (1,840 sughra / 323 kubra
contexts; the 15 non-final `إِبْرَٰهِۦم` spellings after ه are orthographic small yāʾ, not ṣila); research cited 1,850 seat pairs that carried
both `madd_2` in v2 legacy vs 2,242 bare `ىٰ` pairs in the v3 pack (some legacy pairs used
non-natural madd or were excluded by the legacy tree).

### 4.3 Open schema / kernel observations (for Dev A / Dev C)

1. `kernel/hints.py` `MARKER_HINT_KINDS["۬"] = "tas_heel"` is not in `KNOWN_HINT_KINDS`;
   v3 pack therefore emits a `two_hamza` hint (`face: tashil`) for 41:44 (per §3.8), not a
   `tas_heel` hint. The Hafs locator rule `tas_heel.hafs_41_44` consumes table
   `hafs/tas_heel_41_44`.
2. `kernel/carrier.py` marks every `ى/ي` immediately followed by `ٰ` in the same word as
   `seat` / `is_silent_seat`, including moving consonants with a short vowel (828 pairs, e.g.
   `2:14` `شَيَٰطِينِهِمْ`). The single-carrier contract (H-12) only makes a **bare** `ى/ي`
   seat before `ٰ` a non-carrier. Recommend restricting seat marking to tokens without
   shadda/short vowel; otherwise `prev_pronounced`/selector skipping can skip a pronounced
   consonant.
3. `kernel/carrier.py` also tags every `ۥ/ۦ` (including the 15 non-final `إِبْرَٰهِۦم`
   spellings and 74 non-hāʾ orthographic glyphs) as `silah_glyph`; the Hafs ṣila rules must
   additionally require `prev_pronounced: {letter: ه, same_word: true}` and `word_position: last`
   (true word-final hāʾ-ṣila glyph count: 2,163 = 1,840 sughra + 323 kubra).
4. Profile `features.*` gates added for Hafs-only rule docs (all data-driven, L-21 compliant):
   `features.two_hamza.hafs_41_44: true`, `features.imala.hafs_11_41: true`,
   `features.sakt.ha_sakt: true` (in addition to `features.sakt.four_hafs: true`).
   `sakt.ha_sakt` and other Hafs-only docs are also table-gated (`hafs/*` tables carry
   `profiles: [hafs]`); the 19 non-Hafs profiles must not enable `imala.hafs_11_41` /
   `tas_heel.hafs_41_44` (their profile flags are absent so predicates are false).
5. Table id spelling: the profile follows the §3.9 example (`base/sifat_policy.base`), while
   §5.1 text mentions `base/agreement/sifat_policy.base`; Dev C should author the base tables
   with the ids listed in the Hafs profile (`base/qalqalah_letters`, `base/ikhfa_letters`,
   `base/idgham_ghunnah_letters`, `base/idgham_no_ghunnah_letters`, `base/heavy_letters`,
   `base/allah_words`, `base/muqattaat`, `base/farq_positions`, `base/pause_precedence`,
   `base/wasl`, `base/sifat_policy.base`).
6. `ishmam.word_12_11` is authored in `rules/rules/hafs/ishmam_12_11.yaml` (§2.2/§9.1) and
   matches `ن` with shadda at `pos_in_word` 3–4 in 12:11 (works on all 7 full packs' spellings
   including Duri's `تَأْمَنَّا`); its `hafs/ishmam_12_11` table is restricted to `[hafs]`,
   while the generic predicate covers the other profiles with `features.ishmam.word_12_11`.
7. Hafs `optional_faces` use `rule: small_seen`, all faces carry `flags: {optional_seen: 1}`,
   `madd: 0`, `text: null`, `metadata: {small_seen: true}`; default face flags equal the base
   vector flags at the small-seen token (L-19), and null `text` avoids skeleton mismatch
   while letter `ص` stays as the vector letter (D-7).

---

## 5. Scholarly sign-off defaults shipped (HS-1..HS-7)

HS-1 (11:41 imāla on carrier `ٰ`, heavy rāʾ), HS-2 (heavy-ikhfāʾ all 20 / shadda-heavy Hafs
off), HS-3 (canonical muqattaat), HS-4 (farq `madd_6` 10:51), HS-5 (small-seen ص + faces
sin/sin/sad), HS-6 (sakt four_hafs + 69:28 hāʾ sakt), HS-7 (Allāh `madd_2`). All rules and the
profile are marked `review.status: ai_drafted`; none claim `scholar_reviewed`.
