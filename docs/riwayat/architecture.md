# Multi-Riwayah Tajweed Support — Architecture & Implementation Plan (20 Riwayat)

- **Repository:** `tajweed-embeddings` (branch `main`, base commit `60e5f10`, v2.2.1, 184 passing tests)
- **Date:** 2026-12-31
- **Author role:** Software Architect (this file is the only repository file written by the architect)
- **Inputs:** `docs/riwayat/research.md` (read in full; source of requirements), `docs/riwayat/archive/architecture-10riwayah.md` (reusable Hafs packaging, golden, normalizer audit, overlay concepts), repository code/tests/pyproject/.gitignore/README/ROADMAP, and live probes of `/tmp/tj_probe` (Quranpedia dumps) and `/tmp/tj_qiraatds` (`qiraat-dataset` Tier B snapshot).
- **Status:** Authoritative implementation contract for one developer agent over a long pass, followed by independent verification.
- **Orchestrator decisions already fixed (not open):** 8 full text packs (`hafs`, `shubah`, `warsh`, `qalun`, `bazzi`, `qunbul`, `duri_abu_amr`, `susi`) + 12 overlay/rule-profile riwayat (`hisham`, `ibn_dhakwan`, `khalaf_an_hamza`, `khallad`, `abu_al_harith`, `duri_kisai`, `ibn_wardan`, `ibn_jammaz`, `ruways`, `rawh`, `ishaq`, `idris`); all 20 selectable; explicit `support_level`; Hafs legacy layout frozen at 86 dims; extended layout `riwayat-extended-20` = 97 dims (41+13+3+6+34) for all 19 non-Hafs; overlays use Hafs/Kufi numbering (`ayah_numbering="hafs"`); `rule_metadata` + `optional_faces` approved; Ishaq vs Idris distinguished via documented khulf/optional faces + metadata; waqf-on-hamza / rawm-ishmam / full farsh / full idgham-imala-muqattaat catalogs / full ya'at / scholarly sign-off deferred; Kisa'i hāʾ al-taʾnīth and Ya'qub hāʾ al-sakt are stretch only; version bump `2.3.0`; compressed Hafs packs committed; offline/read-only/no-subprocess constructor; `data_dir` override; Hafs golden captured before refactor; new data < 8 MB, total package data < 25 MB; public wording per research §6.5.

> This document is the implementation contract. Where research leaves a choice, this document decides it. Where live data contradicts research, the adjustment and exact fixture locator are recorded here; the developer implements the adjusted contract and reports any further contradiction during build/verification.

---

## 0. Probe results (what is actually true on 2026-12-31)

### 0.1 Quranpedia raw dumps (`/tmp/tj_probe`)

All decompressed-JSON SHA-256 values reproduce the pinned values in archive architecture §0.1. The `.gz` bytes are the observed downloads (recompression can change `.gz`; pin the decompressed JSON hash). Manifest version `2026-12-29`; internal `license.version` `2026-12-29`/`2026-12-30`; `LICENSE.md` sha256 `acf23898046108dc15a21ff61a2e4b11b2d83bd6d453759f014fc366502f802b`; `manifest.json` sha256 `4690678bbd9b4f88b082e7e44ee23cb4ca76590bbbad2f10462c694a2cb0e5de`.

| Dump ID | Riwayah | Internal version | gz bytes | Decompressed JSON bytes | Decompressed SHA-256 | Ayahs |
|---:|---|---|---:|---:|---|---:|
| 1 | hafs (reference; legacy stays Tanzil) | 2026-12-29 | 416,240 | 2,830,512 | `b4c38ad94413de833484c7c79d708bbc7978743f274b57063d3b74c47e082202` | 6,236 |
| 4 | warsh | 2026-12-30 | 425,362 | 2,881,174 | `fcb36280be592ffe1074b181e90c2943b4467bb3e8f355d4fea24902a6c2cd67` | 6,214 |
| 5 | bazzi | 2026-12-30 | 415,824 | 2,843,157 | `487a40a5e82799d7d2d7d085a609111600b577c0e1a04eee332db176df8440d0` | 6,220 |
| 6 | duri_abu_amr | 2026-12-30 | 423,464 | 2,875,690 | `02acf7166d4a59daf70df2d5737cb7787f3700e0dce8717d3b99d274925fc045` | 6,218 |
| 7 | qalun | 2026-12-30 | 420,898 | 2,868,016 | `2748f29f1cab66e27d38b90898143ff3b73a0da59dea4789e236ba745503555a` | 6,214 |
| 8 | qunbul | 2026-12-29 | 414,853 | 2,836,780 | `54ffaacb67e8d540cea2390e5797e35e84acd8e5684ad3f016652ee8ff33b957` | 6,220 |
| 9 | shubah | 2026-12-30 | 417,055 | 2,837,970 | `740b54b36e8e46ef6d5e839686aa938ebd617839c96d91f81b74f5295875827b` | 6,236 |
| 10 | susi | 2026-12-30 | 423,410 | 2,861,228 | `0a24fa22f57a6e0ffa8f454a00d7cfe0995fc25d03ae03ce8a134f53850241bb` | 6,218 |

Verified pack facts (probe):
- All 7 non-Hafs packs: 114 surahs, contiguous local numbering `1..N`, every surah's `number_in_hafs` union covers all Hafs (Kufi) ayahs **except Duri/Susi 1:1** (basmala not counted in those two Fatihas). `number_in_hafs` is per-surah, many-to-many, contiguous/non-decreasing (0 malformed lists). Many-to-many counts: warsh 78, qalun 78, bazzi 79, qunbul 79, duri 72, susi 72, shubah 0.
- Fatiha mapping correction to archive §3.1: for Warsh/Qalun/Duri/Susi, local `1:1` maps to Hafs `[1,2]` (Warsh/Qalun) or `[2]` (Duri/Susi); local `1:6` maps `[7]` and local `1:7` maps `[7]` for all four → **`riwayah_ayahs_for_hafs(1,7)` returns `[6,7]`** (the two `عَلَيْهِمْ` occurrences lie in local 1:6 and 1:7). Bazzi/Qunbul/Shubah `1:1` maps `[1]`, `1:7` maps `[7]`.
- Basmala: Warsh/Qalun/Duri/Susi omit basmala from ayah text (separate `data.bismillah`); Bazzi/Qunbul/Shubah include basmala as 1:1; Hafs legacy prefixes basmala to ayah 1 of every surah except 1 and 9 (quirk preserved; overlays inherit it).
- Local 2:1 merges Hafs 2:1+2 for Warsh/Qalun/Bazzi/Qunbul/Duri/Susi (so `فِيهِ هُدًى` is in local 2:1); Shubah is 1:1 aligned with Hafs.
- Raw cross-check findings not in archive §0.2:
  1. **Qunbul `ص` + `U+06DC` (small high seen)** occurs 48× inside words (almost all `صِرَٰط` forms + 2:245 + 7:69 + 52:37), plus one word-final `مَالِيَهْۜ` 69:28. Duri/Susi have 2 intra-word occurrences each (2:245, 7:69); Bazzi/Shubah one word-final 69:28. This glyph marks the **sīn reading** when attached after `ص` inside a word. Normalizer maps intra-word `صۜ` → `س` for full packs (Qunbul base face = sīn; Duri/Susi 2:245/7:69 base = sīn); QD1 records Qunbul khulf ṣād/sīn, exposed as optional face. Hafs legacy (base `quran.json` has 7 `U+06DC`, including 2:245/7:69/69:28 + 4 sakt places) is **not** changed.
  2. **Two-hamza raw encodings differ per pack** (codepoint-verified):
     - Qalun/Susi: `ءَ` `U+0670` (idkhāl dagger alif) `U+0876` (second hamza) → canonical `ءَأَ…` + hints `tashil`, `idkhal=True`.
     - Duri: `ءَ` `U+0670` `U+0627` `U+06EC` → consume dagger as idkhāl hint, map `ا۬`→ second hamza `أ` → canonical `ءَأَ…` + hints `tashil`, `idkhal=True`.
     - Qunbul: `ءَ` `U+0627` `U+06EC` → canonical `ءَأَ…` + hints `tashil`, `idkhal=False`.
     - Bazzi: `ءَ` `U+0876` → canonical `ءَأَ…` + hints `tashil`, `idkhal=False`.
     - Warsh: `ءَ` `ا` `U+0653` (e.g. 2:6 local 2:5 `ءَآنذَرْتَهُمُۥٓ`; 41:44 local 41:43 word 8 `ءَآعْجَمِيٌّ`) → **ibdāl base face** (single hamza + alif madd), hints `two_hamza.face="ibdal_single"`, `hamza_ibdal`, `madd_6`; optional tashil face recorded. This is a data-backed adjustment to M6 for Warsh 2:6 (raw text encodes ibdāl, not tashīl).
     - Shubah: plain `ءَأَ…` (taḥqīq); no two-hamza hint.
  3. **Warsh naql 23:1** raw `قَدَ ࡰفْلَحَ`; 0870 maps to `أ` and the acceptor dāl carries fatha in text; the naql hint (`acceptor`, `hamza`, `haraka`) is derived at build time by Hafs alignment (archive §0.2) and applied by the engine.
  4. **Warsh/Susi sākin-hamza ibdāl** is explicit in raw text (`يُومِنُونَ` 2:3, `مَاو۪ىٰ` 79:41 Susi; Warsh 79:41 keeps `مَأْوٜىٰ`). Build alignment emits `hamza_ibdal` hints for the replacement letter.
  5. **Imala/taqlil markers**: Duri 114:1 `اِ۬لنّ۪اسِ` (06EA), Duri 11:41 `مُجۡر۪ىٰهَا`, Duri 17:72 `أَعۡم۪يٰ`, Susi 11:41 `مُجۡرٜىٰهَا` (065C → **taqlil**; conflict with Q2 imala recorded), Susi 17:72 `أَعۡمٜىٰ` (065C → taqlil), Shubah 83:14 `رّٜانَ`, 19:1/20:1/36:1 markers; Warsh markers at 10:1/11:41/17:72/19:1/20:1/33:53; Warsh 2:2 `هُدىࣰ` has **no** marker (taqlil supplied by Warsh profile word list). Shubah 11:41 has no marker (fatḥ). Hints from raw markers are authoritative; profile lexical tables are fallback for unmarked positions.
  6. **Hafs base markers**: base `quran.json` has `ۢ` 510, `ۭ` 99, `ۧ` 38, `ۨ` 1, `۪` 1 (11:41), `۫` 1 (12:11), `۬` 1 (41:44), `ۣ` 1 (52:37), `ۜ` 7 (2:245, 7:69, 18:1, 36:52, 69:28, 75:27, 83:14). Overlay cleanup strips pause tokens and inline markers (see §2.4); Hafs legacy untouched.

### 0.2 `qiraat.json.gz` (Q2, cross-check/citations only; not bundled)

- Decompressed sha256 `5fb3934e89086e6dbab2eec4b31fd3b38aa8c35bd96b5b796b1e8b4411fe94b6` (45,058,058 bytes); internal license version `2026-12-26`; `.gz` sha256 `abf8207e56b13d5b6be6f9dcf236dc85c9a3532b1e8960e41c7c0bc41f0cc90f`.
- 3,456 ayah entries, 111 suras (missing 95, 103, 113), 116,919 rawi–ayah mentions. Rawi ids: 1 Qalun, 2 Warsh, 3 Bazzi, 4 Qunbul, 5 Duri Abu Amr, 6 Susi, 7 Hisham, 8 Ibn Dhakwan, 9 Shu'bah, 10 Hafs, 11 Khalaf an Hamza, 12 Khallad, 13 Abu al-Harith, 14 Duri Kisai, 15 Ibn Wardan, 16 Ibn Jammaz, 17 Ruways, 18 Rawh, 19 Ishaq, 20 Idris.
- `qiraat-index.json.gz`: `has_mushaf=true` only for rawis 1–6, 9, 10 (mushaf ids 7,4,5,8,6,10,9,1); Hisham/Ibn Dhakwan and rawis 11–20 `has_mushaf=false`. Confirms 8 full texts.
- Q2 numbering caveat (e.g., Fatiha local numbering) still applies; always locate by sura/ayah/word role.

### 0.3 `qiraat-dataset` Tier B snapshot (`/tmp/tj_qiraatds`)

- Local snapshot: `surahs/001..114.json` (114 files, 7.5 MB), `diff_index.json`, `ayah_alignment.json`, `taxonomy.json`, `verse_systems.json`, `surah_counts.json`, `SOURCES_AND_LICENSES.md`; root `surah_{001,079,083,114}.json` duplicate `surahs/` exactly.
- **Missing in snapshot:** `sources/PROVENANCE.json` and `sources/SHA256SUMS` referenced by `SOURCES_AND_LICENSES.md` are NOT present; there is no separate LICENSE file. Fallback: cite `SOURCES_AND_LICENSES.md` (CC BY 4.0 attribution for structure/derived JSON, MIT scripts, KFGQPC/Tanzil upstream terms) and pin the local snapshot hashes we computed: `diff_index.json` `9f671f5874bfd20a0b2398a105bcea40f9545cf41cb2160bab5d9d899a5c3cc1`; `ayah_alignment.json` `a74967929cd6cdac4b0cc395cc3864134a9d8ae180c31089dbe6f5d513a0a5ec`; `taxonomy.json` `a37747c0212b5197aa432596f6fc052fafa57f8299d1b0577f3bccabc08e2126`; `verse_systems.json` `f04f1cf08b54d14c430e8f08e01a9d12809ffd553b331f633b621ca996dccbeb`; `surah_counts.json` `553560b4e8f72cfcb5e93b0ec431e806eca27b8d9752c2cdc4936d2e2cecd0fb`; all `surahs/*.json` concatenated (sorted) `e62d0c21d0737339436eaad67bb0d5adc90888ce7adbbf4ff95bdf560f414f88`; `SOURCES_AND_LICENSES.md` `ee52b1a631440e7956adc94357e9f907e3a98f69a10c4f6dfee82f83482b1672`. Build script must verify these or a user-supplied `--qd1-dir`; if the repo copy differs, stop/update `sources.json` explicitly.
- Snapshot contents: 2,514 differences = **2,270 `type="farsh"`** + 244 `type="rasm_orthography"` (Tier A KFGQPC print differences, not used as farsh overlay). Source tiers: 2,233 `tier_a_and_b_cross_verified`, 37 `tier_b_ten_qiraat_nashr`, 244 `tier_a_kfgqpc_unicode`. 311 differences contain `khulf_riwayat`. Subtypes (all diffs): diacritic_vowel 1647, phonetic_usul 499, rasm_consonant 353, dot_diacritic_i_jam 270, alif_variant 197, verb_voice_person 106, particle_addition_omission 78, number_gender 53, rasm_variant 38, word_boundary 9.
- QD1 riwayah keys include `khalaf_hamzah` and `abu_harith`; map `khalaf_an_hamza→khalaf_hamzah`, `abu_al_harith→abu_harith` in the build layer only.
- **Overlay feasibility probe (2,270 farsh):**
  - Base alignment by normalized skeleton: 2,259/2,270 matched contiguous base words; 2,187 exact `word_index`; 72 shifted (pause-token/word-index differences); 119 ambiguous (same word repeated; resolved by nearest `word_index`); 11 unmatched (8 where QD1 `hafs_text` spans an ayah boundary/cross-ayah phrase, 3 with ellipsis/em-dash placeholders); 4 matched spans contain a standalone pause token; 146 diffs have multi-word/ellipsis/em-dash readings. Auto ops are restricted to contiguous full-token spans; the rest go to coverage/limitations or curated ops.
  - QD1 reading strings use 81 distinct codepoints; the canonicalizer table in §2.3 maps them with **zero unknown/out-of-alphabet characters** for all farsh readings.
  - Khulf-only positions in farsh (riwayah listed only in `khulf_riwayat`, no primary): hisham 38, ibn_dhakwan 66, khalaf_an_hamza 0, khallad 11, abu_al_harith 3, duri_kisai 4, ibn_wardan 19, ibn_jammaz 12, ruways 28, rawh 5, ishaq 0, idris 4. All khulf positions for a riwayah are khulf-only (no primary reading); base-face policy is defined in §2.4.
  - Candidate Tier B auto `word_ops` per overlay after canonicalization + khulf base-face resolution (before the small pause-span exclusion and merged curated ops; exact final counts go into `MANIFEST.json` `farsh_overlay_coverage`): hisham 534 (letter 240 / diacritic 294), ibn_dhakwan 521 (208/313), khalaf_an_hamza 520 (203/317), khallad 520 (203/317), abu_al_harith 540 (195/345), duri_kisai 539 (194/345), ibn_wardan 621 (222/399), ibn_jammaz 624 (221/403), ruways 607 (243/364), rawh 546 (186/360), ishaq 473 (185/288), idris 471 (185/286); total **6,516** ops, 0 span conflicts, ~**1.09 MB** compact JSON total (~79–104 KB/overlay). "Letter" = canonical skeleton differs; "diacritic" = same skeleton, different vocalization (still a word_op). ~4 pause-inside-span positions skipped.
  - QD1 `text_ar` is noisy/incomplete for some note-described variants: e.g., 33:53 `بُيُوتَ`/`بِيُوتَ` and 90:7 `أَيَحْسَبُ`/`أَيَحْسِبُ` have identical `text_ar` despite different `note_ar`; 1:6/1:7 Khalaf ishmām and 2:13/75:27 ishmām qāf also share `text_ar`. QD1 has no farsh entries for most usul (2:6, 3:75, 10:15, 10:50, 12:11, 19:1, 20:1, 24:52, 36:1, 39:7, 68:1, 83:14, 99:7, 114:1, etc.). Therefore overlays = **Tier B auto word_ops where text actually changes + curated ops + profile/engine usul**; no claim of full farsh parity.
  - QD1 `ayah_alignment.json`: 6,236 Kufi entries, six systems (`kufi`, `madani_first`, `madani_last`, `makki`, `basri`, `dimashqi`); one empty mapping per non-Kufi system (1:1); `surah_counts.json` totals: kufi 6236, madani_first 6217 (alt Abu Ja'far personal 6214), madani_last 6214, makki 6219, makki_kfgqpc_printed 6220, basri 6204, dimashqi 6226. Alignment is recorded in `sources.json`/metadata only; overlay MVP uses Hafs identity numbering (no local maps invented).

### 0.4 Hafs workspace data & tests

- Plain legacy files present (gitignored, not packaged): `src/tajweed_embeddings/data/quran.json` 1,429,392 bytes, sha256 `98986631e8072e79085d00398c36c251fc554798ede668b9e0110d55af1ed592`; `tajweed.rules.json` 9,363,697 bytes, sha256 `15c6ba7fe8298fe5ff91c772319aa1028b9da74de5a8fd7783c7171a5fed74af`; `tajweed.rules.version` = `wasl-4`; `sifat.json` 21 KB sha256 `aecbb5d22bc4658bc66b599db849b1bb632255be642a83880efaf15eae2933da` (tracked, package-data).
- gzip level 9 sizes: `quran.json.gz` 284,066 bytes; `tajweed.rules.json.gz` 493,117 bytes; total **777,183 bytes ≈ 0.78 MB**.
- Current layout verified live: 86 dims = 41 letters + 13 harakat + 3 pause + 6 sifat + 23 sorted rules; `idx_haraka_start=41`, `idx_pause_start=54`, `idx_sifat_start=57`, `idx_rule_start=63`; `rule_names` = `ghunnah, ghunnah_tafkheem, hamzat_wasl, idghaam_ghunnah, idghaam_mutajanisayn, idghaam_mutaqaribayn, idghaam_no_ghunnah, idghaam_shafawi, ikhfa, ikhfa_shafawi, imala, iqlab, ishmam, lam_shamsiyyah, madd_2, madd_246, madd_6, madd_munfasil, madd_muttasil, optional_seen, qalqalah, silent, tas_heel`.
- Existing suite: `184 passed in 36.30s` (`.venv/bin/python -m pytest -q`).
- Current code gaps confirmed: `TajweedEmbedder.__init__()` no args, `_ensure_data_ready` downloads/subprocesses into package dir; `_data_dir()` fixed; `get_text`/`text_to_embedding` assume `self.quran` dict and local numbering; `TajweedEmbedding` has only `words/stop_variants/start_variants`; `tajweed_embedder.py` marker map and Hafs rule spans; `secondary_embedder.py` Hafs constants; `sifat_editor.py` rāʾ/lām Allah only; `rules_gen` Hafs classifier untouched.

---

## 1. Decision summary

### 1.1 Support model and 20-riwayah roster

Public model: **"20 canonical riwayat of the 10 qira'at — 8 full Uthmani text packs + 12 rule-profile/farsh-overlay riwayat (not 20 full texts); Hafs legacy 86-dim output unchanged."** Never say "20 qira'at", "20 full texts", or "complete farsh parity".

Canonical IDs and order for `SUPPORTED_RIWAYAT` / `available_riwayat()` / CLI listing follow research §1.3 (qira'at order):

| # | ID | Qira'ah ID | Rawi / display | Arabic | Tariq detail | Support | Ayah count (observed/overlay) | Classical count | Numbering school (classical) |
|---:|---|---|---|---|---|---|---:|---|---|
| 1 | `qalun` | `nafi` | Qalun ʿan Nafi | قالون عن نافع | Abu Nashit | `full` | 6,214 | 6,214 | Madani II (`madani_last`) |
| 2 | `warsh` | `nafi` | Warsh ʿan Nafi (Azraq) | ورش عن نافع | al-Azraq | `full` | 6,214 | 6,214 | Madani II (`madani_last`) |
| 3 | `bazzi` | `ibn_kathir` | al-Bazzi ʿan Ibn Kathir | البزي عن ابن كثير | Abu Rabi'a | `full` | 6,220 (KFGQPC print) | 6,219 Makki (conflict note) | Makki (`makki`) |
| 4 | `qunbul` | `ibn_kathir` | Qunbul ʿan Ibn Kathir | قنبل عن ابن كثير | Ibn Mujahid | `full` | 6,220 (KFGQPC print) | 6,219 Makki (conflict note) | Makki (`makki`) |
| 5 | `duri_abu_amr` | `abu_amr` | al-Duri ʿan Abi Amr | الدوري عن أبي عمرو | Abu al-Za'ra' | `full` | **6,218** observed | 6,217 Madani I / 6,204 Basri (conflict; do not "fix") | observed dump `madani_first`-like boundaries |
| 6 | `susi` | `abu_amr` | al-Susi ʿan Abi Amr | السوسي عن أبي عمرو | Ibn Jarir | `full` | **6,218** observed | 6,217 / 6,204 (conflict) | observed dump `madani_first`-like boundaries |
| 7 | `hisham` | `ibn_amir` | Hisham ʿan Ibn Amir | هشام عن ابن عامر | al-Hulwani | `overlay` | 6,236 (Hafs numbering) | 6,226 Shami (unverified) | Dimashqi (`dimashqi`) |
| 8 | `ibn_dhakwan` | `ibn_amir` | Ibn Dhakwan ʿan Ibn Amir | ابن ذكوان عن ابن عامر | al-Akhfash | `overlay` | 6,236 (Hafs numbering) | 6,226 Shami (unverified) | Dimashqi (`dimashqi`) |
| 9 | `shubah` | `asim` | Shu'bah ʿan ʿAsim | شعبة عن عاصم | Yahya ibn Adam | `full` | 6,236 | 6,236 | Kufi (`kufi`) |
| 10 | `hafs` (default) | `asim` | Hafs ʿan ʿAsim | حفص عن عاصم | ʿUbayd ibn al-Sabbah | `full` (legacy 86) | 6,236 | 6,236 | Kufi (`kufi`) |
| 11 | `khalaf_an_hamza` | `hamza` | Khalaf ʿan Hamza | خلف عن حمزة | Idris via Khalaf (Shatibiyyah) | `overlay` | 6,236 (Hafs numbering) | 6,236 | Kufi (`kufi`) |
| 12 | `khallad` | `hamza` | Khallad ʿan Hamza | خلاد عن حمزة | Ibn Shadhan | `overlay` | 6,236 | 6,236 | Kufi |
| 13 | `abu_al_harith` | `kisai` | Abu al-Harith ʿan al-Kisa'i | أبو الحارث عن الكسائي | Muhammad ibn Yahya | `overlay` | 6,236 | 6,236 | Kufi |
| 14 | `duri_kisai` | `kisai` | al-Duri ʿan al-Kisa'i | الدوري عن الكسائي | Abu ʿUthman al-Darir | `overlay` | 6,236 | 6,236 | Kufi |
| 15 | `ibn_wardan` | `abu_jafar` | Ibn Wardan ʿan Abi Ja'far | ابن وردان عن أبي جعفر | al-Fadl ibn Shadhan | `overlay` | 6,236 (Hafs numbering) | 6,217 Madani I (alt Abu Ja'far personal 6,214) | Madani I (`madani_first`) |
| 16 | `ibn_jammaz` | `abu_jafar` | Ibn Jammaz ʿan Abi Ja'far | ابن جماز عن أبي جعفر | al-Hashimi | `overlay` | 6,236 | 6,217 (alt 6,214) | Madani I (`madani_first`) |
| 17 | `ruways` | `yaqub` | Ruways ʿan Ya'qub | رويس عن يعقوب | al-Tammar | `overlay` | 6,236 | 6,204 | Basri (`basri`) |
| 18 | `rawh` | `yaqub` | Rawh ʿan Ya'qub | روح عن يعقوب | Ibn Wahb | `overlay` | 6,236 | 6,204 | Basri (`basri`) |
| 19 | `ishaq` | `khalaf_al_ashir` | Ishaq ʿan Khalaf al-Ashir | إسحاق عن خلف العاشر | al-Susanjardi | `overlay` | 6,236 | 6,236 | Kufi |
| 20 | `idris` | `khalaf_al_ashir` | Idris ʿan Khalaf al-Ashir | إدريس عن خلف العاشر | al-Mutawwi'i | `overlay` | 6,236 | 6,236 | Kufi |

Tariq pinned default `"shatibiyyah"` for all 20 (al-Durrah for the three; Warsh = al-Azraq). Never mix Ṭayyibah routes; khulf is exposed via `optional_faces`, not silently resolved. `ayah_numbering`: `"riwayah"` for full non-Hafs packs and `"hafs"` for Hafs (legacy Kufi) and all 12 overlays. Hafs `classical_ayah_count=6236`; full packs `classical_ayah_count` = observed/classical table with `ayah_count_conflicts` list; overlays record classical count/numbering school in metadata while `ayah_count=6236` (Hafs coordinates).

Qira'at registry (`QIRAAT_REGISTRY`): 10 entries in order `nafi, ibn_kathir, abu_amr, ibn_amir, asim, hamza, kisai, abu_jafar, yaqub, khalaf_al_ashir`, each `{id, name, arabic, riwayat: [2 canonical IDs], verse_numbering_school}` with pairs in the table order (`nafi`: qalun/warsh; `ibn_kathir`: bazzi/qunbul; `abu_amr`: duri_abu_amr/susi; `ibn_amir`: hisham/ibn_dhakwan; `asim`: shubah/hafs; `hamza`: khalaf_an_hamza/khallad; `kisai`: abu_al_harith/duri_kisai; `abu_jafar`: ibn_wardan/ibn_jammaz; `yaqub`: ruways/rawh; `khalaf_al_ashir`: ishaq/idris).

### 1.2 Aliases, normalization, errors

`resolve_riwayah(name: str) -> str` normalization: `str(name).strip()`, casefold, remove Unicode category `Mn` (Arabic tashkeel), remove `\u0640` tatweel, remove whitespace, `-`, `_`, `'`, `’`; for Arabic matching also normalize `أإآٱ→ا`, `ى→ي`, `ة→ه` in the matching key only. Canonical output is always the ASCII ID. ASCII aliases (normalized) include the old 10 rows plus research §1.4 new rows:

| Canonical | Aliases (ASCII and Arabic; matching strips diacritics) |
|---|---|
| `hafs` | `hafs`, `hafsan`, `hafs_an_asim`, `حفص` |
| `shubah` | `shubah`, `shubah_an_asim`, `shuba`, `shuaba`, `shabah`, `شعبة` |
| `warsh` | `warsh`, `warsh_an_nafi`, `ورش` |
| `qalun` | `qalun`, `qaloon`, `qalun_an_nafi`, `قالون` |
| `bazzi` | `bazzi`, `al_bazzi`, `albazzi`, `البزي` |
| `qunbul` | `qunbul`, `qumbul`, `qunbul_an_ibn_kathir`, `قنبل` |
| `duri_abu_amr` | `duri_abu_amr`, `duri`, `al_duri`, `duri_an_abi_amr`, `الدوري عن أبي عمرو`, `الدوري` (plain `دوري`/`duri` → this ID only) |
| `susi` | `susi`, `soosi`, `al_susi`, `susi_an_abi_amr`, `السوسي` |
| `hisham` | `hisham`, `hisham_an_ibn_amir`, `هشام` |
| `ibn_dhakwan` | `ibn_dhakwan`, `ibn_dhakwan_an_ibn_amir`, `ابن ذكوان` |
| `khalaf_an_hamza` | `khalaf_an_hamza`, `khalaf_hamza`, `khalaf_hamzah`, `khalaf_an_hamzah`, `خلف عن حمزة` |
| `khallad` | `khallad`, `khallad_an_hamza`, `khallad_hamza`, `khalad`, `خلاد` |
| `abu_al_harith` | `abu_al_harith`, `abu_harith`, `abualharith`, `abu_al_harith_an_al_kisai`, `abu_harith_an_kisai`, `أبو الحارث عن الكسائي`, `أبو الحارث` |
| `duri_kisai` | `duri_kisai`, `duri_al_kisai`, `al_duri_al_kisai`, `duri_an_al_kisai`, `duri_kisai_an_al_kisai`, `الدوري عن الكسائي` (never plain `duri`) |
| `ibn_wardan` | `ibn_wardan`, `ibn_wardan_an_abi_jafar`, `ibn_wardan_abi_jafar`, `ابن وردان عن أبي جعفر`, `ابن وردان` |
| `ibn_jammaz` | `ibn_jammaz`, `ibn_jamaz`, `ibn_jammaz_an_abi_jafar`, `ibn_jamaz_abi_jafar`, `ابن جماز عن أبي جعفر`, `ابن جماز` |
| `ruways` | `ruways`, `ruwais`, `ruways_an_yaqub`, `ruways_yaqub`, `رويس عن يعقوب`, `رويس` |
| `rawh` | `rawh`, `rouh`, `rawh_an_yaqub`, `rawh_yaqub`, `روح عن يعقوب`, `روح` |
| `ishaq` | `ishaq`, `ishaaq`, `ishaq_an_khalaf`, `ishaq_an_khalaf_al_ashir`, `إسحاق عن خلف العاشر`, `إسحاق` |
| `idris` | `idris`, `idrees`, `idris_an_khalaf`, `idris_an_khalaf_al_ashir`, `إدريس عن خلف العاشر`, `إدريس` |

Errors (both subclass `ValueError`; no `UnsupportedRiwayahError` needed — all 20 are supported, but keep the name out of public API unless a compatibility alias is desired):
- `UnknownRiwayahError(ValueError)`: message lists all 20 canonical IDs in §1.1 order: `"Unknown riwayah '<in>'. Supported riwayat: qalun, warsh, bazzi, qunbul, duri_abu_amr, susi, hisham, ibn_dhakwan, shubah, hafs, khalaf_an_hamza, khallad, abu_al_harith, duri_kisai, ibn_wardan, ibn_jammaz, ruways, rawh, ishaq, idris."`
- `AmbiguousRiwayahError(ValueError)`: raised for plain `khalaf` (normalized) with message naming `khalaf_an_hamza` (Khalaf ʿan Hamza) and the Khalaf al-Ashir branch (`qira'ah khalaf_al_ashir`: `ishaq`, `idris`). Also raise it if the input equals a qira'ah ID (e.g., `hamza`, `nafi`, `khalaf_al_ashir`) listing that qira'ah's two riwayat (documented convenience; no silent pick). Never fall back to Hafs.
- Default `TajweedEmbedder()` remains `hafs`; constructor `riwayah=` accepts canonical IDs, aliases, Arabic names, and case/punctuation variants; alias vs canonical produce identical output.

Registry fields (`RIWAYAT_REGISTRY[id]`): `id, qiraah, qiraah_id, rawi, display_name, arabic, aliases, ayah_count, ayah_numbering, classical_ayah_count, ayah_count_conflicts, numbering_school, tariq, tariq_detail, text_source, license, source_version, support_level, supported, confidence, limitations, profile_version`. `supported=True` for all 20. `riwayah_info` (merged registry + profile, see §1.3) exposes all of these plus `madd_policy, supported_rules, rule_confidence, citations, optional_faces, deferred_rules, layout_version, text_sha256, farsh_overlay_coverage` (overlay only).

### 1.3 Layouts, rule names and new rule semantics

Two immutable layouts. A layout version is never changed in place; new rule names may only be appended in a future layout version.

- `LAYOUT_VERSION_LEGACY = "hafs-legacy-1"` — Hafs only, bit-identical to v2.2.1: `embedding_dim=86 = 41 letters + 13 harakat + 3 pause + 6 sifat + 23 rules`. `rule_names` = exact legacy sorted tuple (current 23 listed in §0.4). Offsets: `idx_haraka_start=41, idx_pause_start=54, idx_sifat_start=57, idx_rule_start=63, n_rules=23`.
- `LAYOUT_VERSION_EXTENDED = "riwayat-extended-20"` — all 19 non-Hafs (7 full + 12 overlays): `embedding_dim=97 = 41 + 13 + 3 + 6 + 34`. Offsets unchanged for first four slices (`41/54/57/63`); `n_rules=34`. `rule_names` fixed order:
  - indices 0–22: legacy 23 in exact legacy order: `ghunnah, ghunnah_tafkheem, hamzat_wasl, idghaam_ghunnah, idghaam_mutajanisayn, idghaam_mutaqaribayn, idghaam_no_ghunnah, idghaam_shafawi, ikhfa, ikhfa_shafawi, imala, iqlab, ishmam, lam_shamsiyyah, madd_2, madd_246, madd_6, madd_munfasil, madd_muttasil, optional_seen, qalqalah, silent, tas_heel`.
  - indices 23–32: `madd_badal, silat_mim_jam, naql, hamza_ibdal, idghaam_kabeer, taqlil, lam_taghliz, sakt, ha_kinaya_sukun, idkhal`.
  - index 33: `ha_kinaya_damma`.
- `LayoutSpec` dataclass (frozen) in `tajweed_embeddings.riwayat.layout`: `version, rule_names, n_rules, embedding_dim, idx_haraka_start, idx_pause_start, idx_sifat_start, idx_rule_start, idx_haraka_end, idx_pause_end, idx_sifat_end`; functions `legacy_layout()`, `extended_layout()`, `layout_for(riwayah)`. Hafs always legacy; every non-Hafs extended. `emb.layout_version`, `emb.rule_names`, `emb.rule_to_index`, `emb.n_rules`, `emb.embedding_dim`, `emb.idx_*` are per-instance.
- `optional_seen` exists in extended layout for index compatibility but is always 0 in MVP extended vectors (no extended rule sets it; optional faces live in `optional_faces`). Hafs legacy uses it as before.
- All flags binary `{0,1}`; `rule_metadata`/`optional_faces` are additive metadata, never extra bits.

Extended rule semantics (exact):

| Rule | Set on | Semantics / extra effects |
|---|---|---|
| `madd_badal` | madd carrier (ا/و/ي/ى/ٰ) immediately after hamza in Warsh | Warsh only; co-set `madd_2`; counts `[2,4,6]` default 2; exceptions per profile (hamza after ṣaḥīḥ sākin e.g. `ٱلْقُرْءَانُ`, `يُؤَاخِذْكُمْ`; raw-text cases without badal simply have no hint/flag). |
| `silat_mim_jam` | م of mīm al-jamʿ | Co-set `madd_2` (Bazzi/Qunbul/Abu Ja'far always), or `madd_munfasil` (Warsh before hamza), or no madd flag + `optional_faces` (Qalun base). Never before sākin/hamzat-waṣl/end. |
| `naql` | **both** acceptor (previous word-final ṣaḥīḥ sākin consonant) and hamza letter | Warsh only. Acceptor haraka = hamza vowel; hamza haraka zero + `silent`; cross-word; cleared at stop/start (restores acceptor sukūn and hamza vowel from hint). |
| `hamza_ibdal` | vector at replaced hamza letter (letter identity already changed at build time to ا/و/ي) | Sākin ibdal (Warsh fāʾ al-kalima; Susi all; Abu Ja'far materialized): haraka `madd`, co-set `madd_2`, `hamza_ibdal`. Moving ibdal (`يُوَذِّنٌ` 7:44): keeps vowel, no madd flag. |
| `idghaam_kabeer` | assimilated first consonant (vowelled or vowel-less in text) | Susi general (Shāṭibiyyah) and Ya'qub fixed whitelist. Source haraka zero overridden; target unchanged/gets shadda if added; cross-word/ayah cleared at stop with source vowel restored from hint; start drops target shadda. |
| `taqlil` | long-ā carrier (ى/ا/ٰ) | imala ṣughrā; never simultaneous with `imala`; preserved at stop; metadata `imala_kind="sughra"` optional. |
| `lam_taghliz` | fatḥa lām after ص/ط/ظ in same word (Warsh) | Co-set contextual sifat `isti'la` bit = 1; never on lām with kasra/damma/sukūn or when ص/ط/ظ follows; exceptions profile (`111:3` etc.). |
| `sakt` | letter immediately before the break | Extended only; metadata `sakt_kind ∈ {sakin_before_hamza, al, shay, muqattaat, four_hafs, mim_jam}`. Hafs legacy uses pause code 6 on `ۜ` (no bit); non-Hafs never sets sakt at four Hafs places. `sakin_before_hamza` sakt is cross-word and cleared at stop. |
| `ha_kinaya_sukun` | pronoun ه read with sukūn where standard reading has kasra (or damma) | Set when the effective word has hā sukūn/bare in a profile `sukun_words`/group and no silah glyph; no silah/madd on hā. |
| `idkhal` | second-hamza vector (same index as `tas_heel`) | Inserted alif (2 counts) when profile two-hamza policy has idkhāl and not exception; metadata `idkhal_count=2`; always paired with two-hamza `tas_heel` or Hisham taḥqīq+idkhāl base face (see §3.4). |
| `ha_kinaya_damma` | pronoun ه whose kasra is read with ḍamma | Haraka override to `damma`; Hamza both: three words `عَلَيْهِمْ/إِلَيْهِمْ/لَدَيْهِمْ`; Ya'qub both: those three + every hā pronoun preceded by sākin yāʾ and followed by plural/dual/feminine suffix (skeleton rule §3.9); metadata `ha_kinaya_kind="damma"`. |

Rule reuse (no new bit): Abu Ja'far ikhfāʾ at خ/غ → `ikhfa` + `rule_metadata.ikhfa_target`; Khalaf no-ghunnah nūn/tanwīn into و/ي → `idghaam_no_ghunnah` + `idgham_target`; sakt kinds → `sakt` + `sakt_kind`; ishmām kinds → `ishmam` + `ishmam_kind`; imala/taqlil → carriers + `rule_metadata`; hāʾ kind → `ha_kinaya_*` + metadata; waqf-on-hamza (deferred) future stop variants use `naql`/`hamza_ibdal`/`tas_heel` + metadata `waqf_hamza`; no new primary bits. Madd counts are policy metadata, never vector bits.

### 1.4 Public API, metadata, CLI

`TajweedEmbedder(riwayah: str = "hafs", data_dir: str | Path | None = None)`.
- Hafs default is v2.2.1 behavior (legacy path); new attributes additive.
- Instance attrs: `.riwayah` (canonical ID), `.qiraah` (qira'ah ID), `.riwayah_info` (dict, merged registry+profile), `.layout_version`, `.madd_policy` (dict), `.ayah_numbering` (`"riwayah"` | `"hafs"`), `.embedding_dim`, `.n_letters/.n_harakat/.n_pause/.n_sifat/.n_rules`, `.rule_names`, `.rule_to_index`, `.idx_*`, `.letters`, `.harakat_states`, `.quran` (Hafs: legacy dict; non-Hafs: lazy materialized mapping proxy/dict of effective canonical text keyed sura/ayah), `.sifat`, `.rules`/`.tajweed_rules` (Hafs legacy object; non-Hafs `RiwayahRulesProvider` exposing `rule_names`, `n_rules`, `rule_to_index`, `rules_index={}`, `apply_rule_spans_ex(sura, ayah, chars)`), `.secondary`, `.sifat_editor`.
- Methods unchanged signatures: `get_text`, `text_to_embedding`, `embedding_to_text`, `encoding_to_string`, `compare`, `score`; `get_text` returns canonical pack text / overlay effective text for non-Hafs, legacy Tanzil for Hafs. New:
  - classmethod/staticmethod `TajweedEmbedder.available_riwayat() -> list[str]` (20 IDs in §1.1 order).
  - `madd_count(rule: str, wajh: int | None = None) -> int`: returns default count for `madd_munfasil/madd_muttasil/madd_badal/madd_6/madd_246/silat`; if `wajh` given validates membership and raises `ValueError`; unknown rule raises `ValueError`.
  - `riwayah_ayahs_for_hafs(sura, hafs_ayah) -> list[int]`: local ayah numbers (Hafs identity `[ayah]`; overlay identity `[ayah]`; full packs stored `number_in_hafs` reverse; Duri/Susi 1:1 `[]`).
  - `hafs_ayahs_for(sura, ayah) -> list[int]`: stored `number_in_hafs` (identity for Hafs/overlay); empty for invalid/unmapped.
  - `optional_faces(sura, ayah) -> dict[int, list[dict]]`: profile/overlay/engine optional faces for the ayah keyed by filtered letter index of effective text (Hafs returns `{}`).
- Module-level exports in `tajweed_embeddings.riwayat` and re-exported from `tajweed_embeddings`: `SUPPORTED_RIWAYAT`, `RIWAYAT_REGISTRY`, `QIRAAT_REGISTRY`, `available_riwayat`, `get_riwayah_info(id)`, `resolve_riwayah(name)`, `UnknownRiwayahError`, `AmbiguousRiwayahError`, `LAYOUT_VERSION_LEGACY`, `LAYOUT_VERSION_EXTENDED`, `LAYOUT_LEGACY`, `LAYOUT_EXTENDED`, `layout_for`. `get_riwayah_info(id)` resolves aliases then returns merged info; raises errors as above.

`madd_policy` schema (per profile/info/embedder): keys `madd_munfasil`, `madd_muttasil`, `madd_badal`, `madd_6`, `madd_246`, `silat`; each value `{"counts": [sorted ints], "default": int}` plus optional `"scope"`/`"note"` (e.g., `silat` note `"before_hamza"` for Warsh, `"optional"` for Qalun). Exact 20-riwayah table (research §2.2.1):

| Riwayah | munfasil | muttasil | badal | madd_6 | madd_246 | silat |
|---|---|---|---|---|---|---|
| `hafs`, `shubah` | [4,5]→4 | [4,5]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `warsh` | [6]→6 | [6]→6 | [2,4,6]→2 | [6]→6 | [2,4,6]→2 | [6]→6 (before hamza) |
| `qalun` | [2,4]→2 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0,2,4]→0 (optional) |
| `bazzi`, `qunbul` | [2]→2 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [2]→2 |
| `duri_abu_amr` | [2,4]→2 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `susi` | [2]→2 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `hisham` | [2,4]→2 (Medium) | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `ibn_dhakwan` | [4]→4 (Medium) | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `khalaf_an_hamza`, `khallad` | [6]→6 | [6]→6 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `abu_al_harith`, `duri_kisai` | [4]→4 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `ibn_wardan`, `ibn_jammaz` | [2]→2 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [2]→2 |
| `ruways`, `rawh` | [2]→2 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |
| `ishaq`, `idris` | [4]→4 | [4]→4 | [2]→2 | [6]→6 | [2,4,6]→2 | [0]→0 |

`TajweedEmbedding` additive attrs (defaults preserve list behavior): `.riwayah` (`"hafs"` default for legacy), `.layout_version`, `.madd_policy`, `.optional_faces` (`dict[int, list[dict]]`, default `{}`), `.rule_metadata` (`dict[int, dict[str, Any]]`, default `{}`). `extend_segment(other)` offsets `words`, `stop_variants`, `start_variants`, `optional_faces` keys and `rule_metadata` keys by `offset` and propagates `.riwayah/.layout_version/.madd_policy` from `self` when unset; never changes vectors/words/variants keys. `realize()` unchanged.

Optional-faces schema (per filtered letter index):
```
optional_faces: {
  <letter_idx>: [
    {"rule": "silat_mim_jam" | "two_hamza" | "ha_kinaya" | "taqlil" | "ishmam" |
             "farsh" | "khulf" | "sakt" | ...,
     "faces": [{"name": str, "madd": int | None, "flags": {rule: 0/1,...},
                "text": str | None, "haraka": str | None, "metadata": {...}}],
     "default_face": str, "confidence": "high"|"medium"|"low", "source": str}
  ]
}
```
Base vector always encodes the documented base face of the profile; no optional face is asserted mandatory; every face entry has `rule, faces, default_face, confidence, source` (P-03). Catalog minimum (A-09): Qalun silat mīm 1:7/2:6 + `التوراة/كهيعص` metadata; Warsh 2:6 two-hamza (base ibdāl text face; tashil face), Warsh 17:72 (taqlil/fatḥ), Warsh 68:1 (idghām/iẓhār), Warsh `الجار/جبارين/ذكرا/سترا/حجرا/امرا/وزرا/صهرا/حيران` ra faces metadata; Hisham 3:75 (base no-silah, silah4 face), Hisham 2:6 (base taḥqīq+idkhal, tashil+idkhal face); Qunbul 1:6/1:7 (base sīn per raw text, ṣād face); Khallad 1:7/52:37 (base plain ṣād, ishmām face), Khallad al/shayʾ sakt (base sakt, no-sakt face), Khallad 24:52 (base sukun, silah face); Ruways 43:68/Rawh 43:68; Ibn Wardan/Jammaz 24:52/39:7/3:91/4:18; Ishaq/Idris 7:138/8:59/22:39/24:57 (Idris khulf faces) + Idris sakt route metadata; Hisham 9:109 khulf; Ibn Dhakwan 2:125 إبراهام khulf; Hisham 24:52 duplicate; Duri 39:7 duplicate; Warsh 68:1; Susi 11:41 conflict face metadata; Ruways 2:24 imala vs Rawh fatḥ; Qalun 11:41/etc. as profile catalog.

`rule_metadata` schema (`TajweedEmbedding.rule_metadata` / engine result): `{letter_idx: {key: value}}` flat per-index dict; allowed keys: `sakt_kind`, `ishmam_kind`, `ikhfa_target` (letter glyph), `idgham_target`, `imala_kind` (`"kubra"|"sughra"`), `taqlil_kind` (or `imala_kind`), `carrier` (`True`), `r_imala` (`True/False`), `ha_kinaya_kind` (`"sukun"|"damma"|"silah_after_sakin"|"three_words"|"after_sakin_ya"`), `idkhal_count` (`2`), `two_hamza_face` (`"tashil"|"tahqiq"|"ibdal_single"`), `two_word_hamza` (`"ibdal_waw"`), `stop_imala_ha_tanith` (`True`, stretch), `waqf_hamza` (future), `small_seen` (`True`), `farsh_rule` (curated id). Legacy Hafs returns `{}` (or only compatible entries; keep `{}` in MVP).

CLI (`cli.py`): add `--riwayah RIWAYAH` (default `hafs`), `--list-riwayat` (prints one line per riwayah in §1.1 order: canonical ID, qira'ah, support level, ayah count, text source; exits 0, no `--sura` required). Make `--sura` optional at argparse time; if missing and not `--list-riwayat`, print error to stderr and exit 2. Unknown/ambiguous `--riwayah` prints error message to stderr and exits 2. Existing CLI behavior/default banner/output unchanged for Hafs. `--speed`/no new flags beyond these. Text output uses effective text; `--subtext` remains canonical vocalized Arabic.

Public wording: must state support levels and overlay limitations; no "20 full texts"/"20 qira'at"; `supported_rules` only implemented rules; conflicts/limitations in profiles/README.

---

## 2. Data architecture

### 2.1 Package layout and package-data

Committed, shipped in `package-data` (all paths under `src/tajweed_embeddings/data/`):

```
data/sifat.json                                   (existing, tracked, unchanged)
data/hafs/quran.json.gz                           (~284 KB; from existing plain quran.json)
data/hafs/tajweed.rules.json.gz                   (~493 KB; from existing plain tajweed.rules.json)
data/hafs/MANIFEST.json                           (format tajweed-hafs-pack-1; sha256s, counts, wasl-4)
data/riwayat/MANIFEST.json                        (format tajweed-riwayat-manifest-1)
data/riwayat/NOTICE.md
data/riwayat/sources.json
data/riwayat/profiles.json                        (20 profiles, schema tajweed-riwayat-profiles-1)
data/riwayat/curated_ops.json                     (build input + provenance for curated farsh/usul ops)
data/riwayat/packs/{shubah,warsh,qalun,bazzi,qunbul,duri_abu_amr,susi}.json.gz   (7 full packs)
data/riwayat/overlays/{hisham,ibn_dhakwan,khalaf_an_hamza,khallad,abu_al_harith,
                       duri_kisai,ibn_wardan,ibn_jammaz,ruways,rawh,ishaq,idris}.json   (12 overlays)
```

Existing plain `data/quran.json`, `data/tajweed.rules.json`, `data/tajweed.rules.version` remain gitignored dev files (not committed, not package-data). Add package-data globs in `pyproject.toml`:
`data/hafs/*.json.gz`, `data/hafs/MANIFEST.json`, `data/riwayat/*.json`, `data/riwayat/*.md`, `data/riwayat/packs/*.json.gz`, `data/riwayat/overlays/*.json` (keep existing `data/sifat.json`, `rules_gen/rule_trees/*.json`). `.gitignore` stays as-is; verify with `git check-ignore` that none of the new `.json.gz`/`.json`/`.md` paths are ignored. Never commit raw dumps, QD1 raw tree, Q2 raw file, `thetenqiraaat`, or Quran Foundation API content. Test fixtures under `test/golden/` and `test/fixtures/` are not package-data.

### 2.2 Hafs compressed data, loading, data_dir, offline/read-only

- `scripts/build_hafs_packs.py` reads the plain workspace files (must exist; hashes in §0.4), writes deterministic gzip (`gzip.compress(data, compresslevel=9, mtime=0)`), writes `data/hafs/MANIFEST.json` with `{format:"tajweed-hafs-pack-1", rules_data_version:"wasl-4", quran:{plain_sha256, plain_bytes, gz_sha256, gz_bytes, json_sha256}, rules:{...}, counts:{surahs:114, ayahs:6236, rule_entries:6236, annotations:105075}, layout_version:"hafs-legacy-1"}`. Verify `json_sha256 == sha256(decompressed gz)`; plain sha256s as §0.4.
- `riwayat/data.py::load_hafs_data(data_dir)`:
  - Resolve root `resolve_data_dir(data_dir)`: `Path(data_dir)` if given else package `data/` directory. When override lacks a file, fall back per-file to packaged data? For determinism/tests, override root is searched first; if absent for Hafs legacy plain/gz, fall back to package dir (documented); for riwayat dir same.
  - Hafs plain files (`quran.json`, `tajweed.rules.json`, `tajweed.rules.version`) loaded if present in the chosen root (workspace behavior bit-identical). Else load `hafs/quran.json.gz` + `hafs/tajweed.rules.json.gz`, decompress, verify sha256 of decompressed JSON against `hafs/MANIFEST.json` once per process (`@lru_cache` keyed by path+mtime/size or manifest hash); `sifat.json` loaded from root else package. The version check: if `tajweed.rules.version` exists and != `wasl-4`, raise clear `ValueError`; gz path implies `wasl-4`.
  - `_ensure_data_ready` remains a compatibility method but becomes offline: it performs no network, no subprocess, no writes, no `mkdir`. If neither plain nor gz data can be resolved it raises `FileNotFoundError("Missing Hafs data ... run scripts/build_hafs_packs.py or restore data/hafs/*.json.gz")`. `TajweedEmbedder.__init__` never writes into package dir; no network/subprocess for any riwayah.
  - `data_dir` override: constructor passes it to both Hafs loader and riwayat loaders. For read-only tests, copy package data tree to temp dir, chmod read-only, construct all 20 with `data_dir=temp` and embed sample ayat; assert no writes/network/subprocess. `test/conftest.py` adds a session-scoped autouse fixture that materializes plain `src/tajweed_embeddings/data/quran.json`, `tajweed.rules.json`, and `tajweed.rules.version` from `data/hafs/*.json.gz` **only if missing** (so `test_quran_data_rules.py`'s direct read passes on a fresh clone; existing workspace files are untouched). Do not materialize plain files inside D-02 read-only test (use temp `data_dir`; fixture only targets package dir and runs once at session start).
- `sifat.json` stays tracked and is always packaged; canonical 41 letters are derived exactly as today (`letters_helper.letters`), harakat 13 etc. unchanged.

### 2.3 Full pack schema, normalizer and hints

Seven non-Hafs full packs; format `tajweed-riwayat-pack-1`:
```
{
  "id": "warsh",
  "format": "tajweed-riwayat-pack-1",
  "normalization_version": "riwayat-norm-2",
  "source": {"provider": "Quranpedia", "dump_url": "https://quranpedia.net/dumps/mushafs-4.json.gz",
             "dump_version": "2026-12-30", "manifest_version": "2026-12-29",
             "raw_json_sha256": "...", "raw_json_bytes": 2881174},
  "ayah_count": 6214, "sura_count": 114,
  "basmala_in_ayah": false,
  "pause_map": {"\u08cc": "jaiz", ...},
  "surahs": {
    "1": {"ayah_count": 7, "ayahs": {
      "1": {"text": "<normalized canonical text>", "hafs_ayahs": [1, 2],
            "hints": { ... }},
      ...
    }}
  }
}
```
- `text` is the build-time normalized canonical text (§0.2 archive rules + adjustments below). `hafs_ayahs` is the raw dump `number_in_hafs` list (validated per-surah, contiguous/non-decreasing, 1–3 values; Duri/Susi 1:1 exception). `get_text(sura, ayah)` returns `text` (normalized; no re-normalization changes letters; `_normalize_text` tatweel/maddah handling still idempotent). `basmala_in_ayah` records whether the dump includes basmala in 1:1 (Warsh/Qalun/Duri/Susi false; Bazzi/Qunbul/Shubah true).
- **Canonical charset** (build audit, zero exceptions): the 41 letters from `sifat.json` (includes `ء أ ؤ إ ئ ا ... ى ي ٔ ٰ ٱ ۥ ۦ` etc.), the 13 haraka chars (`َ ُ ِ ّ ْ ً ٌ ٍ ٓ ۠` + `۟` sukun-zero/rounded zero treated by parser as sukun) — concretely the existing base-character set minus `ـ` tatweel, minus marker chars `ۢ ۭ ۪ ۫ ۬ ۣ`, plus pause chars `{ۖ ۗ ۘ ۚ ۛ ۝? no, ۜ ۙ}` and space. `آ` is not emitted (normalized to `ا` + `ٓ`); no `087x/088x`, `08F0-2`, `0656/0657/065E`, `06E1`, `06E2`, `06E7/06E8`, `06EA/06EB/06EC/06ED`, `065C`, `08CC`, `06D1/06D2`, `08C9`, `06E4`. Build script fails on any unknown codepoint; commits `test/fixtures/riwayat_raw_samples.json` (raw + normalized key verses) for regression.
- **Reused archive §0.2 normalization table** (verify unchanged for all 7 dumps; hashes matched): `0870–0875/0876/0878/0879/0887/0888`, `06EC ۬`, `065C ٜ`, `06EA ۪`, `06D2/06D1`, `06E1`, `08F0–08F2`, `0657/065E/0656`, `066E`, `08C9`, `ـ`, `0654/0655`, `06E2/06ED`, `06E7/06E8`, `06E0`, `06DF`, `06E4`, decorations `06DE/06E9/200F/200D`, pause map per riwayah (`08CC` Warsh→jaiz; `06D6` Qalun→jaiz; standard family for others; `06D9` absent). **New additions from probes:**
  - `ص` followed immediately by `06DC ۜ` inside a word (not a standalone pause token): emit letter `س` (small-sīn reading) and record hint `small_seen` at that letter index; never a pause. Applies to Qunbul (48 occurrences), Duri/Susi (2:245, 7:69), and any other pack where it appears. Standalone token `ۜ` after a word remains pause char `ۜ` (category 6) for packs where it appears (Bazzi/Shubah 69:28); `Hafs legacy base` untouched.
  - **Two-hamza canonicalization + hint table** (per §0.1 item 2):
    - `ءَ` + `0670` + `0876` (Qalun, Susi) → `ءَأ` and hint `two_hamza: {first: i, second: i+1, face: "tashil", idkhal: true}` (0670 consumed, not a letter).
    - `ءَ` + `0670` + `0627` + `06EC` (Duri) → `ءَأ` and hint `{face:"tashil", idkhal:true}`.
    - `ءَ` + `0627` + `06EC` (Qunbul) → `ءَأ` and hint `{face:"tashil", idkhal:false}`.
    - `ءَ` + `0876` (Bazzi) → `ءَأ` and hint `{face:"tashil", idkhal:false}`.
    - `ءَ` + `0627` + `0653` (Warsh) → keep `ءَآ` (single hamza + alif madd); hint `two_hamza: {first: i, second: null, face:"ibdal_single", idkhal:false, carrier: i+1, madd_rule:"madd_6", madd_count:6}` + hint `hamza_ibdal: [{letter: i+1, kind:"sakin"}]`; optional face `tashil` recorded in profile/optional_faces.
    - Plain `ءَأ` (Shubah/others) → text unchanged; hint `{face:"tahqiq", idkhal:false}` or no hint (profile default tahqiq); emit hint only when non-tahqiq.
    - If any unexpected two-hamza glyph combination appears in a pack, build fails with exact sura/ayah/word locator; add explicit rule (do not guess).
  - **Hints** are 0-based indices into the filtered letter sequence of the ayah's normalized `text` (letters from the 41-letter alphabet incl. `ۥ/ۦ`, excluding diacritics/markers/pause/space; same sequence `_embed_segment` produces). Keys (all optional; omit when empty):
    ```
    "hints": {
      "imala": [int, ...],                 # carrier letters (raw 065C Shubah; 06EA Duri)
      "taqlil": [int, ...],                # carrier letters (raw 065C Warsh/Qalun/Susi; 06EA Susi)
      "naql": [{"acceptor": int, "hamza": int, "haraka": "fatha|kasra|damma"}],  # Warsh alignment-derived
      "hamza_ibdal": [{"letter": int, "kind": "sakin"|"moving"}],  # Warsh/Susi alignment-derived, Warsh raw
      "ishmam": [{"letter": int, "kind": "qaf"|"sad_zay"|"word_12_11"}],
      "two_hamza": [{"first": int, "second": int|null, "face": "tashil"|"tahqiq"|"ibdal_single",
                     "idkhal": bool, "carrier": int|null, "madd_rule": str|null, "madd_count": int|null}],
      "idgham_kabeer_restore": [{"letter": int, "haraka": "fatha|kasra|damma"}],  # Susi source vowels from Hafs alignment
      "small_seen": [int],
      "fixed_flags": [{"letter": int, "rule": str, "metadata": {...}}]  # build-derived only if text-invisible (e.g. 68:1/36:1 where raw lacks shadda)
    }
    ```
    Hints indices are validated in range in build and tests. Build alignment uses Hafs reference (existing `quran.json` loaded plain/gz; strip basmala-prefix mismatch when aligning local first ayahs; normalize skeleton for `difflib.SequenceMatcher` alignment) to derive `naql`, `hamza_ibdal`, `idgham_kabeer_restore`, marker-carrier indices, and ambiguous glyph resolutions. For full packs raw markers are authoritative over profile lexical lists; profile lists only fill when no hint exists.
- **Build script `scripts/build_riwayat_packs.py`**: args `--raw-dir` (required unless `--from-cache`? require raw for rebuild), `--out-dir` default package data dir, `--check` (rebuild into temp + compare committed bytes/sha), `--write-samples`; reads `sources.json` pinned decompressed hashes, verifies each raw dump, normalizes, audits: 114 surahs, counts match `MANIFEST` expected table, local numbering contiguous, `number_in_hafs` valid/coverage (except Duri/Susi 1:1), canonical charset zero unknowns, hints bounds, key-verse token checks, size; writes packs + updates `MANIFEST.json` entries (pack sha256, counts, source raw hashes, audit report). If live dump hash differs, stop with clear message; update `sources.json`/manifest and rerun fixture audit (do not silently accept).

### 2.4 Overlay schema, generation from QD1 + curated ops, marker deletion and coverage

Format `tajweed-riwayat-overlay-2` for the 12 overlays. Runtime base = existing Hafs `quran.json` (legacy Tanzil text; loaded plain or gz). Overlay files are small plain JSON (per riwayah):

```
{
  "id": "hisham",
  "format": "tajweed-riwayat-overlay-2",
  "support_level": "overlay",
  "base": "hafs-tanzil",
  "ayah_numbering": "hafs",
  "classical_ayah_count": 6226,
  "numbering_school": "dimashqi",
  "ayah_count_conflicts": ["Shami/Dimashqi classical count; mapping unverified"],
  "profile_version": "riwayat-profile-1",
  "word_ops": [
    {"sura": 1, "ayah": 4, "start_token": 0, "old_tokens": ["مَٰلِكِ"], "new_tokens": ["مَلِكِ"],
     "rule": "farsh_1_4", "source": "QD1:s001_a004_farsh_001", "nashr_ref": "النشر ١/٢٧١",
     "source_tier": "tier_a_and_b_cross_verified", "origin": "tier_b", "confidence": "medium"}
  ],
  "delete_tokens": [
    {"sura": 83, "ayah": 14, "token": "ۜ", "occurrence": 1, "reason": "remove Hafs sakt marker; non-Hafs idgham", "source": "curated", "confidence": "high"}
  ],
  "rule_ops": [
    {"sura": 67, "ayah": 3, "word": "هَلْ", "word_index": 17, "letter": 2,
     "rule": "idghaam_mutaqaribayn", "mode": "set", "haraka": "sukun",
     "target": "ت", "metadata": {"idgham_target": "ت"},
     "source": "curated/Q2 67:3", "confidence": "high"}
  ],
  "farsh_overlay_coverage": {
    "format": "tajweed-farsh-coverage-1",
    "qd1_farsh_positions": 2270,
    "matched_base_positions": 2259,
    "auto_word_ops": 534,
    "auto_letter_ops": 240,
    "auto_diacritic_ops": 294,
    "curated_word_ops": 12,
    "curated_rule_ops": 8,
    "khulf_optional_positions": 38,
    "unmapped_or_placeholder_positions": 11,
    "skipped_pause_span_positions": 4,
    "source_entries_applied": 534,
    "note": "Tier B farsh only; usul handled by profile/engine; no full farsh parity claim"
  },
  "optional_faces": [
    {"sura": 1, "ayah": 7, "word_index": 0, "letter": 0, "rule": "ishmam",
     "faces": [{"name": "sad", "flags": {}}, {"name": "sad_zay", "flags": {"ishmam": 1}, "metadata": {"ishmam_kind": "sad_zay"}}],
     "default_face": "sad", "confidence": "medium", "source": "QD1:s001_a007_farsh_003"}
  ],
  "supported_rules": [...],
  "limitations": [...],
  "conflicts": [...]
}
```

**Index conventions (canonical, used everywhere):**
- `token_index` / `start_token`: 0-based index into the **stored base ayah's `text.split()` whitespace tokens, including standalone pause-mark tokens** (`ۖ ۗ ۘ ۚ ۛ ۜ ۙ`). `word_index` in `rule_ops`/`optional_faces` uses the same token convention (if a pause token intervenes, ops must not target across it; validation enforces). `old_tokens` must match exactly `base_tokens[start_token:start_token+len(old_tokens)]`; replacement may change token count (phrase ops supported); no two ops may overlap tokens; ops at the same ayah are applied sorted by `start_token` (or validated non-overlapping then applied in order; no conflicts allowed).
- `letter`: 0-based index into the **filtered letter sequence of the target word after cleanup/word_ops** (letters from 41-letter alphabet incl. `ۥ/ۦ`; diacritics/markers/pause excluded). For `rule_ops` `word` is the word text (normalized ASCII-comparable Arabic) and `word_index` the effective token index; validation checks both.
- `filtered_letter_index` (API): 0-based index in the filtered letter sequence of the whole effective ayah, which is what vectors/`rule_metadata`/`optional_faces` keys use. Overlay file locators convert via word start + `letter`.
- `word_index` for QD1 alignment in build is internal; generator converts to `start_token` in the stored base text.

**Overlay effective text cleanup** (done at build time and deterministically by `OverlayStore.effective_quran()`, or cached):
1. Start from base Hafs ayah `text.split()`.
2. Drop standalone tokens consisting solely of pause marks `{ۖ,ۗ,ۘ,ۚ,ۛ,ۜ,ۙ}` (these are Hafs-specific waqf/stop signs; overlays must not inherit categories; `delete_tokens` records the semantic removals for documentation/back-compat, especially `ۜ` at 18:1/36:52/75:27/83:14/69:28).
3. Within remaining tokens strip Hafs inline markers `{ۢ,۬,۪,۫,ۣ,ۭ}` and intra-word `ۜ` (small seen; strip glyph only, keep `ص`; record `small_seen` metadata if needed; no pause). This strips Hafs 11:41 `۪`, 12:11 `۫`, 41:44 `۬` (41:44 word becomes `ءَاعْجَمِىٌّ`; curated word_op converts per group), 52:37 `ۣ` (becomes `ٱلْمُصَيْطِرُونَ`), iqlab `ۢ/ۭ` (engine computes iqlab).
4. Apply `delete_tokens` (still supported; used for explicit curated deletions/removals and recorded for audit; in normal effective text step 2/3 already removed these, so a delete_tokens entry whose token is already absent is a no-op only if flagged `"effective_noop": true`; otherwise validation fails—simpler: generator emits `delete_tokens` only for tokens still present after step 3, and records cleanup removals in `farsh_overlay_coverage`/manifest. The required examples `ۜ` at the four Hafs sakt places are removed in step 2; test D-05 can assert `delete_tokens` contains the four entries with `"already_removed": true` or assert effective text has no `ۜ` and rule_ops idgham; we choose to keep explicit `delete_tokens` entries and make `OverlayStore` apply idempotently: if token present delete it; if absent and `expected_absent` true accept; schema field `"already_removed": bool`).
5. Apply `word_ops` sorted by `start_token`; validate old tokens match; replace with `new_tokens` joined by space; new tokens must be canonical (chars subset allowed canonical set for effective text: 41 letters, haraka chars, `ۥ/ۦ`, `ٔ`, `ٰ`, pause none; markers none; no `ۜ`; no `ـ`; no `آ` — use `آ` if needed).
6. Result: effective text dict; `get_text`/`text_to_embedding`/`vectors` align to it. I-11 round-trip uses effective text.

**Overlay build (`scripts/build_riwayat_overlays.py`) — exact procedure:**
1. Load base Hafs quran (plain or gz). Load QD1 snapshot from `--qd1-dir` (verify hashes vs `sources.json`; fail clearly if missing). QD1 is build-time only; never committed.
2. Parse all `surahs/*.json`; use `differences` with `type=="farsh"` (2,270). Ignore `rasm_orthography` for overlay farsh (record count; Tier A packs already carry full text).
3. Canonicalize each `text_ar` with `normalize_qd1_text()` (§ below) and skeleton (`strip marks + normalize alef/ya/ta/ hamza seats` for matching). Handle `…`/`—` readings as placeholders: skip auto op, record coverage/limitations; curated table may cover specific ones.
4. Align `hafs_text` (split words) to base ayah tokens by normalized skeleton sequence; use QD1 `word_index` only as tie-breaker hint (prefer exact, else nearest); require contiguous full-token span (no pause tokens inside); accept unique match or nearest tie-break; record unmatched (8 cross-ayah + 3 placeholder) and pause-inside (4) in coverage. Note QD1 `ayah_kufi` is Kufi/Hafs ref; base ayah is Hafs numbering; basmala-prefixed base ayah 1 aligns via skeleton scan of full token list.
5. For each of 12 overlay riwayat `r`: map to QD1 key (`khalaf_an_hamza→khalaf_hamzah`, `abu_al_harith→abu_harith`). For each farsh diff:
   - Primary reading = reading whose `riwayat` contains qd1_key (first if multiple; if multiple with different canonical text, record conflict/optional face and choose first).
   - If no primary but `khulf_riwayat` contains qd1_key: collect all faces (readings where key in `khulf_riwayat`, canonicalized); **base face policy** = face whose normalized canonical text equals the base Hafs span canonical text; if none, face whose canonical text equals QD1 Hafs reading canonical text; if none, first face in reading order (deterministic). Add all faces (including base) to overlay `optional_faces` entry with `default_face` name (e.g., `"base"`, `"face_1"`, ...). If base face differs from base Hafs span text, generate word_op for it; else none.
   - Compare canonical new text to canonical base span text (with the cleanup applied: base tokens markers/pause stripped as in effective text; use effective base span). If identical → no op. If differs → candidate word_op: `new_tokens = new_canon.split()`; `old_tokens = base effective tokens span`; classify letter vs diacritic by skeleton; `origin="tier_b"`, `source="QD1:<diff id>"`, `nashr_ref`, `source_tier`, `confidence="medium"` (verified curated ops may be `"high"`); `rule="farsh_<sura>_<ayah>_<shortid>"`. Reject/record if charset invalid, span len mismatch allowed, overlap/conflict (probe had 0 conflicts). Dedupe by `(sura,ayah,start_token,span_len)`; curated overrides win (same/new text verified; if different from auto, curated wins and conflict recorded).
   - Record `farsh_overlay_coverage` counters; `supported_rules` = implemented engine/profile rules (not all QD1 subtypes); `deferred_rules`/`limitations` list full farsh parity, unlisted usul, waqf-on-hamza, etc.
6. **Curated ops** (`data/riwayat/curated_ops.json`, schema `tajweed-curated-ops-1`): per-riwayah and shared entries:
   ```
   {"shared": [ {"sura":..., "ayah":..., "start_token":..., "old_tokens":[...], "new_tokens":[...],
                 "rule":..., "source":"Q2/QD1/eshia...", "confidence":"high|medium",
                 "applies_to": ["all" | ["hisham",...]]} ...],
    "rules": [ {"sura":...,"ayah":...,"word_index":...,"letter":...,
                "rule":"...", "mode":"set|clear|override_haraka|add_shadda",
                "haraka":..., "metadata":{...}, "applies_to":[...], "source":..., "confidence":...} ...],
    "optional_faces": [ ... ] }
   ```
   Build script validates every entry against effective base (after auto/word ops), converts to overlay `word_ops`/`rule_ops`/`optional_faces` with citations; per-overlay files receive only applicable entries plus shared. Minimum curated content (developer must include; exact locators verified against base during build):
   - **All overlays:** 25:69 `فِيهِۦ`→`فِيهِ` (no Hafs silah; all 12 non-Hafs except none); ha kinaya word forms/overrides for 3:75, 4:115, 39:7, 24:52, 7:111, 20:75, 99:7 (and 90:7 `يَرَهُ`), per research §2.9 groups (see §3.9); 41:44 word conversion per group (Hisham `أَعْجَمِىٌّ`; all others `ءَاعْجَمِىٌّ`→`ءَأَعْجَمِىٌّ` except Hisham); 33:53 `بُيُوتَ`→`بِيُوتَ` for Hisham/Ibn Dhakwan/Hamza both/Kisa'i both/Khalaf both (Q2 group; QD1 text_ar misses); 2:185 `ٱلْعُسْرَ/ٱلْيُسْرَ`→`ٱلْعُسُرَ/ٱلْيُسُرَ` for Abu Ja'far both; 2:184 فدية variants for Hisham/Abu Ja'far/Ibn Dhakwan (research §2.14); 2:125 `بَيْتِىَ`→`بَيْتِى` for Ibn Dhakwan (auto QD1 may cover? verify); 3:91 `مِلْءُ` / 4:18 `تُبْتُ ٱلْآنَ` rawi splits; 5:53 `وَيَقُولُ` variants; 7:138/8:59/22:39/24:57 Ishaq fixed vs Idris khulf; 10:50 Kisa'i `أَرَءَيْتُمْ`→`أَرَيْتُمْ`; 7:44 Kisa'i `نَعِمْ` (QD1 covers) + 7:44 `أَن لَّعْنَةُ` variants; 2:185 `وَلِتُكْمِلُوا`→`وَلِتُكَمِّلُوا` (QD1 covers Ruways/Rawh/Qalun/Warsh); 25:69 `يُضَاعَف`/`يَخْلُد` (QD1 covers Hisham/Ibn Dhakwan; Abu Ja'far/Ya'qub `يُضَعَّف`/`يَخْلُد`); 90:7 `أَيَحْسَبُ`→`أَيَحْسِبُ` for Kisa'i both/Abu al-Harith/Duri_Kisai (auto misses); Abu Ja'far `أَيَحْسَبُ` + shadda bāʾ? record optional/verify; 90:7 Abu Ja'far etc.; 9:109 `جُرُف` variants (QD1 covers); 33:53 `إِنَاهُ` imala metadata; 27:36 `ءَاتَىٰنِ` yāʾ forms per research §2.11; 43:68 `يَٰعِبَادِ` yāʾ forms (Ruways proves yāʾ sākin; Rawh deletes; Q2); 99:7/8 `يَرَهُ` Hisham hā sukūn; 3:75/4:115/24:52/39:7/7:111/20:75/25:69/2:2/1:7/2:6 ha kinaya/silat forms; Abu Ja'far ibdal materialization words for sākin hamza (2:3, 2:14, 16:33, etc.) + moving set 7:44 `مُؤَذِّن`→`مُوَذِّن`, 20:75 `يَأْتِهِ`→`يَاتِهِ`, 12:11 `تَأْمَنَّا`→`تَامَنَّا` + full nūn idgham; Ruways/Abu Ja'far two-word 2:13 `أَلَآ`→`وَلَآ` (materialize); Kisa'i `فَسْئَلُوهُنَّ`→`فَسَلُوهُنَّ` (33:53), `أَرَءَيْتُمْ`→`أَرَيْتُمْ` (10:50 etc.), `سَأَلَ` imperatives; Abu Ja'far 41:44/2:6 canonical two-hamza text; 68:1 `نٓ` rule; 83:14/75:27/36:52/18:1 rule ops (idgham/ikhfa; no sakt); 67:3/3:81/2:125/36:1 rule ops per profile; Ishaq/Idris 7:138 etc. khulf optional faces; Qunbul not overlay; etc.
   - Note: many of these can be generated generically by `materialize_overlay(profile)` (e.g., Abu Ja'far sākin-hamza ibdal and two-word hamza via generic text transform over effective quran; Kisa'i hamza deletion regex over `أَرَءَي`/`فَسْـَٔل` forms; 25:69 silah glyph removal; ha kinaya word forms from profile tables) — implement generic materializer in `normalize.py`/build script plus explicit curated entries for lexical exceptions/key variants; every materialized letter change becomes a word_op in overlay JSON so `get_text` and vectors agree (I-11) and no runtime letter overrides are needed.

**QD1 canonicalization table (`normalize_qd1_text`)** — probe-verified 81 chars; zero unknown output:
- Strip: `0640` tatweel; `2014` em dash; `2026` ellipsis (readings containing them are placeholders → skip auto); pause `06D6 06D7 06D8 06D9 06DA 06DB 06DC`; markers `06E2 06ED 06EA 06EC 06E3 065C`.
- Map: `06E1 ۡ→0652 ْ`; `08F0→064B ً`; `08F1→064C ٌ`; `08F2→064D ٍ`; `0657 ٗ→064B`; `065E ٞ→064C`; `0656 ٖ→064D`; `06D1 ۑ→064A ي`; `06D2 ے→064A ي`; `08C9 ࣉ→064A ي`; `06E7 ۧ→06E6 ۦ`; `06E8 ۨ→0646 ن`; `06E4 ۤ→0653 ٓ`; `0655 ٕ→0654 ٔ`; `0622 آ→0627 ا + 0653 ٓ`.
- 087x per archive: `0870→أ` (use following vowel else fatha); `0871/0872/0873/0875/0876→أ` (vowel from following mark else fatha); `0874→إ` (else kasra); `0878→ٱ` unless override `(43,19)→أ`; `0879→إ` (else kasra); `0887→ء`; `0888` consumed with preceding `087x` → `ٱ` (not present in farsh; present in rasm diffs).
- Keep canonical: all 41 letters (incl. `ء أ ؤ إ ئ ا ... ى ي ٔ ٰ ٱ ۥ ۦ`), haraka `064B-0653`, `06DF ۟`, `06E0 ۠`, `0654 ٔ`, `0670 ٰ`, `0653 ٓ`, spaces. Output must pass canonical charset audit (zero bad chars; probe returned 0).

**Overlay facts and honesty:** overlays are not full mushafs; `support_level="overlay"` always exposed; `ayah_numbering="hafs"`, `hafs_ayahs_for`/`riwayah_ayahs_for_hafs` identity; `classical_ayah_count`/`numbering_school`/`ayah_count_conflicts` recorded; no Shami/Madani/Basri map invented (QD1 alignment recorded in `sources.json` for future); shared-engine flags on overlays are engine-derived from effective text+profile (not Hafs spans); `farsh_overlay_coverage` reports Tier B/curated counts honestly; curated ops carry citations/confidence; no unlicensed data; legal-review caveat in NOTICE.

### 2.5 Profile schema (`profiles.json`, 20 entries)

Schema `tajweed-riwayat-profiles-1`; top-level `{"schema": "tajweed-riwayat-profiles-1", "profiles": {<id>: {...}}}`. Every profile validates (D-10/P-04) with fields:
```
{
  "id": "khalaf_an_hamza",
  "profile_version": "riwayat-profile-1",
  "layout": {"layout_version": "riwayat-extended-20"},
  "metadata": {
    "qiraah": "hamza", "qiraah_id": "hamza", "rawi": "...", "display_name": "...", "arabic": "...",
    "tariq": "shatibiyyah", "tariq_detail": "Idris via Khalaf (Shatibiyyah)",
    "support_level": "overlay", "ayah_count": 6236, "ayah_numbering": "hafs",
    "classical_ayah_count": 6236, "numbering_school": "kufi", "ayah_count_conflicts": [],
    "text_source": "hafs-tanzil-overlay", "license": "see NOTICE.md", "source_version": "overlay-2",
    "text_sha256": null_or_base_sha, "citations": [{"source":"Q2","title":"...","url":"...","note":"..."}, ...],
    "confidence": {"overall": "medium", "notes": "..."},
    "limitations": ["overlay (not a full Uthmani text)", "..."],
    "conflicts": ["..."]
  },
  "madd_policy": {"madd_munfasil": {"counts":[6],"default":6}, ...},
  "supported_rules": ["ghunnah", ..., "sakt", ...],   # ONLY implemented rules for this riwayah
  "rule_confidence": {"madd_muttasil": "high", "sakt": "medium", ...},
  "features": {
    "two_hamza": {"policy": "tahqiq|tashil|tashil_idkhal|tashil_no_idkhal|tashil_optional_ibdal|hisham_two_faces|warsh_ibdal_base_exception",
                  "exceptions": [...], "two_word": "ibdal_waw|tahqiq|none", "optional_faces": [...]},
    "badal": {"enabled": false, "exceptions": [...]},
    "naql": {"enabled": false},
    "ibdal": {"sakin": "none|warsh|general", "moving_words": [...], "exceptions": [...]},
    "sakt": {"sakin_before_hamza": false, "al": false, "shay": false, "muqattaat": false,
             "four_hafs": false, "khulf": {...}, "positions": [...]},
    "ishmam": {"qaf_words": ["قيل","وقيل",...], "qaf_enabled": false,
               "sad_zay_words": ["صراط","المصيطرون"], "sad_before_dal": false,
               "word_12_11": true, "stop": false},
    "idgham": {"nun_waw_ya_no_ghunnah": false, "lam_ra": true, "lam_ta": false,
               "dhal_ta": true, "dhal_jim": false, "lam_dhal_phrase": false,
               "general_kabeer": false, "fixed_positions": [...], "whitelist_word_idgham": [...],
               "ikhfa_ghayn_kha": false, "ikhfa_ghayn_kha_exceptions": [...]},
    "silat_mim": {"mode": "none|always_2|before_hamza|optional", "counts": [0|2|6]},
    "ha_kinaya": {"sukun_words": [...], "word_overrides": {...}, "silah_after_sakin": false,
                  "damma_policy": "three_words|after_sakin_ya|none", "damma_exceptions": [...],
                  "rawi_overrides": {...}},
    "imala": {"enabled": false, "kind": "kubra", "word_rules": [...], "muqattaat": {...},
              "final_kasra_ra": false, "r_imala_words": [...], "taqlil_word_rules": [...]},
    "lam_taghliz": {"enabled": false, "exceptions": ["سيصلى"]},
    "ra_tarqiq": {"enabled": false, "exceptions": [...], "disputed_words": [...]},
    "small_seen": {"enabled": false, "words": [...]},
    "pause_map": {...},
    "basmala_policy": "basmala|three_faces|wasl_no_basmala|wasl_no_basmala_sakt_zahra",
    "juncture_mode": "...",
    "secondary_features": {...}
  },
  "optional_faces": [ ... catalog entries with locator/rule/faces/default_face/confidence/source ],
  "deferred_rules": [ ... ],
  "farsh_overlay_coverage": {...}  # overlay only; null/omitted for full packs & Hafs
}
```
- Hafs profile: layout `hafs-legacy-1`, `supported_rules` = legacy 23 names, `features` documents legacy behavior/pause-code sakt, no extended features, `support_level="full"`, `ayah_numbering="hafs"`, `ayah_count=6236`, `classical_ayah_count=6236`, `numbering_school="kufi"`, `text_source="tanzil-hafs-wasl-4"`.
- Full non-Hafs profiles: layout extended, text_source Quranpedia dump id/version, `text_sha256` = decompressed raw JSON sha256 and pack sha256 in manifest, `supported_rules` only rules implemented/derived from text+hints+profile; features enable actual rules only; limitations list full farsh/deferred.
- Overlays: layout extended, support_level overlay, ayah_numbering hafs, classical count/school, limitations explicitly list overlay not full text, no waqf-on-hamza, deferred farsh/usul; `supported_rules` matches implemented features; `farsh_overlay_coverage` exact.
- Every `supported_rules` entry has ≥1 citation and rule_confidence in {high, medium, low, deferred} (deferred not in supported_rules as implemented); low/deferred rules documented not implemented. Optional faces catalog entries carry provenance.
- Conflict list required in profiles/manifest: Duri/Susi 6218 vs 6217/6204; Susi 11:41 marker taqlil vs Q2 imala; Qunbul 1:6/1:7 raw sīn vs QD1 khulf/ṣād; Warsh 68:1 raw/idgham vs izhar famous; Warsh 2:6 raw ibdāl base face vs research tashil; Duri 17:72/11:41 raw markers; Duri 39:7 duplicate (Q2); Khallad/Hisham 24:52 duplicate; Ibn Dhakwan 9:109; Hisham/Ibn Dhakwan classical count 6,226 unverified; Abu Ja'far 6,217 vs 6,214; Duri/Susi Fatiha mapping; QD1 text_ar noise on 33:53/90:7; QD1 snapshot missing PROVENANCE.json; Susi 79:41 ibdal verify; Ruways 2:24 imala; Ishaq/Idris base coincidence; no scholarly review.

### 2.6 Manifest, sources, NOTICE, provenance

- `data/riwayat/MANIFEST.json` schema `tajweed-riwayat-manifest-1`: `{format, version:"2.3.0", generated_at, hafs_reference:{plain_sha256, rules_sha256, rules_data_version}, normalization_version:"riwayat-norm-2", rule_profile_version:"riwayat-profile-1", qd1_source:{...hashes/stats...}, q2_source:{...stats, not_bundled:true}, entries:{<20 ids>:{id, support_level, layout_version, ayah_count, classical_ayah_count, numbering_school, sura_count, ayah_numbering, source_url, source_version, license, raw_json_sha256, pack_sha256 (full) / overlay_sha256 (overlay), overlay_source, normalization_version, rule_profile_version, farsh_overlay_coverage (overlay), conflicts_count}}, conflicts:[...], audit:{...}}`. For Hafs entry use compressed pack hashes + legacy metadata. D-01 checks every file hash matches.
- `data/riwayat/sources.json` schema `tajweed-riwayat-sources-1`: pinned Quranpedia manifest version/URL/LICENSE hash, per dump URL/internal version/gz bytes/decompressed JSON bytes/sha256/ayah count; QD1 repo URL, CC BY 4.0 license/attribution text summary, `SOURCES_AND_LICENSES.md` hash, snapshot file hashes (§0.3), note missing `sources/PROVENANCE.json`, upstream KFGQPC/Tanzil notes; Q2 decompressed hash/version/stats/missing suras (not bundled); Quranpedia LICENSE text reference; repo Waqf Public License 2.0 note; `thetenqiraaat` and Quran Foundation API explicitly `not_used`.
- `NOTICE.md`: Quranpedia.net credit + link `https://quranpedia.net` + dump version `2026-12-29` + internal per-file versions (republishing requirement per LICENSE.md); QD1 attribution (CC BY 4.0, attribution + modification statement: "overlays are normalized/derived from qiraat-dataset Tier B farsh data and curated ops; modified representation; not endorsed by upstream"; link repo URL from SOURCES_AND_LICENSES.md); KFGQPC edition note (dumps KFGQPC-derived; EULA "use and unmodified distribution" caveat; normalization/embedding/pip bundling should be legally reviewed); Tanzil/Hafs notice; Quranpedia `qiraat.json` used only for cross-check/citations, not bundled; no `thetenqiraaat`, no Quran Foundation API content; repo license non-commercial; legal review recommended; scholarly review not performed.
- `test/fixtures/riwayat_raw_samples.json` (committed, small ~50 KB): raw+normalized key verses per full pack + raw sample strings for normalizer regression; `test/fixtures/qd1_samples.json`: small subset of QD1 diffs (with provenance header/hashes) for offline normalizer/overlay-builder unit tests; do not commit full QD1 snapshot.

### 2.7 Size/performance budget

- New packaged data (all `data/hafs/*.gz` + `data/riwayat/*`): budget **< 8 MB**; expected ≈ 0.78 MB Hafs gz + 7 packs ~2.5–3.2 MB gz (observed raw dumps 405–425 KB gz; normalized + hints likely similar) + 12 overlays ~1.1 MB JSON + curated/profiles/manifest/sources ≈ 0.3–0.5 MB → **~4.8–5.5 MB**; hard total package data (package-data matched files incl. sifat/rule trees) **< 25 MB** (workspace plain gitignored files excluded from packaged measurement; if measured over data dir workspace: 10.4 MB plain + new ~5.5 + sifat = ~16 MB, still <25 MB). No per-riwayah span JSON; no 20×9 MB. D-07 test asserts sizes.
- Constructor for any riwayah: profile/manifest/registry only, no pack parse; target < 100 ms; pack lazy load ~50 ms; overlays load lazy per id; cache profiles/manifest/effective quran/pack sura; deterministic; no network/subprocess/writes. Full Hafs corpus tests stay as existing; new invariant corpus uses representative surahs `1, 2 (sample or whole), 18, 36, 75, 83, 114` plus overlay fixture refs; keep whole suite under ~120 s on CI (existing 36 s). Build scripts may take 1–3 minutes; `verify_riwayat_packs.py` offline < 5 s.

---

## 3. Rule engine

### 3.1 Modules, inputs and outputs

`riwayat/engine.py`: `Token`, `TokenStream`, `parse_canonical(...)`, `RuleResult`, `RiwayahRuleEngine`.
- `RuleResult` fields (all aligned to filtered letters of the effective ayah):
  - `flags: list[np.ndarray]` length `n_letters_filtered`, each length `n_rules` (binary float; engine fills own layout; `_embed_segment` uses these).
  - `haraka_overrides: dict[int, str | None]` (state name e.g. `"sukun"`, `"damma"`, `"fatha_shadda"`, `"madd"`, `"sukun_shadda"`; `None` = zero haraka vector). Includes target shadda additions for overlay idgham where target lacks shadda; start/stop restore maps.
  - `cross_stop: dict[int, set[str]]`, `cross_start: dict[int, set[str]]` (rule names, converted to indices before passing to secondary; include all cross-word rules: madd_munfasil, silat_mim_jam, idghaam_* cross-word, sakt sakin_before_hamza, idghaam_kabeer source, naql both letters, ha kinaya? cross? etc.).
  - `stop_restore_haraka: dict[int, str]` (underlying haraka to restore at stop for removed/assimilated sources: idgham_kabeer source vowel from `idgham_kabeer_restore` hints/profile; naql acceptor→`sukun`; `stop_restore_shadda` not needed since stop variant keeps target?).
  - `start_restore_haraka: dict[int, str]` (naql hamza→hint vowel; start drops target shadda via base when first idx in cross_start).
  - `optional_faces: dict[int, list[dict]]` (profile/catalog/ayah faces mapped to filtered indices).
  - `rule_metadata: dict[int, dict[str, Any]]` (per §1.4).
  - `letter_identity: list[str]` (effective filtered letters; must equal `_embed_segment`'s filtered letters — no runtime letter overrides).
- Engine never changes letter identity at runtime: all letter-changing rules (hamza ibdal, two-word hamza ibdal, hamza deletions, single-hamza reductions, hāʾ sakt additions) are **materialized at build time** in full-pack normalized text or overlay `word_ops`. The engine sets flags, haraka overrides, sifat via editor, metadata, and optionals; hence `embedding_to_text` letters == `get_text` filtered letters (I-11).
- Inputs per ayah: `sura`, `ayah`, canonical effective text, hints (full pack), profile, Hafs-base/overlay flags (`is_overlay`), context (`prev_text`, `next_text` effective ayah text within same sura; used for cross-ayah rules; at sura start/end no prev/next; wrap not performed). For multi-ayah calls, each ayah is computed with prev/next context; `extend_segment` joins; secondary handles per-ayah boundaries. For full sura embedding, sequential ayat with next context. For subtext: if matched within an ayah, compute full ayah result and slice to subtext filtered indices (same idea as Hafs code); else zero flags.
- `parse_canonical(text, letters, char_aliases, diacritic_chars, pause_chars, marker_chars)`: mirrors `_embed_segment` tokenization exactly:
  - Normalize `_normalize_text`, collapse `آ→آ`; `آ` → letter `ا` with haraka `madd` (madd_on_letter); `char_aliases` (`ۨ→ن`, `ۧ→ۦ`, `ۭ→ۢ`) applied; pause chars attach to previous token (set pause category; pause chars themselves not tokens); any leftover marker chars in extended text are stripped (effective full/overlay text should have none; defensive strip with metadata); `ـ` stripped by `_normalize_text`/parser; non-letter separators (space, anything not in letters/diacritics/pause) close a word; word index maps to filtered indices; each `Token` carries `letter, haraka_state (base + shadda), word_idx, filtered_idx, pause_category, char raw`.
  - Haraka states computed like `_embed_segment`: default zero; diacritics compose base/shadda/madd; `ٓ` sets madd; `ٰ` is a letter in 41-letter alphabet with default madd behavior (see existing `_embed_segment`: `ٰ` is in letters and `long_vowel_defaults`; follow existing behavior; engine rules treat `ٰ` as madd carrier where appropriate); `۟` sukun; `۠` sukun_zero.
  - Parser output used for detectors; flags aligned to filtered indices.

### 3.2 Deterministic pipeline order (applies to all 20; Hafs legacy bypasses)

Hafs (`riwayah=="hafs"`) uses the frozen legacy path (`TajweedRulesEmbedder` spans + `SifatEditor` + `SecondaryPhonemeEmbedder`), no engine. For all 19 non-Hafs, order:

1. **Effective text + hints** (build-time for full packs; overlay cleanup + word_ops for overlays) and **parse**. Marker deletion already done; hint indices validated.
2. **Hint application** (full packs): apply text-invisible hints: `taqlil`/`imala` carriers (mark flag + metadata `imala_kind`), `naql` (flags acceptor+hamza, haraka override acceptor=hint haraka, hamza haraka=None + `silent`, cross_stop/cross_start + restore maps), `hamza_ibdal` (flag; kind sakin → haraka `madd` + `madd_2`; moving → keep vowel, no madd), `ishmam` (flag + kind), `two_hamza` (flags `tas_heel`/`idkhal`/`hamza_ibdal`+madd per face; optional faces), `small_seen` (metadata), `idgham_kabeer_restore`/`fixed_flags`. Overlay rule_ops/hints are applied in this step too (materialized hints from profile; curated rule_ops applied in step 8 as overrides/sets to be idempotent).
3. **Two-hamza policy** (profile `features.two_hamza` + hints): one-word detection using hinted second-hamza indices or canonical pattern word starts with `ءَأ`/`ءَأَ` (within word) or raw-noted; apply face:
   - `tahqiq`: no flags.
   - `tashil`: set `tas_heel` on second hamza; `idkhal` on same index if policy idkhāl and word not in profile exceptions; metadata `two_hamza_face`, `idkhal_count=2`.
   - `tashil_idkhal`: both flags on second hamza (Qalun/Duri/Susi/Abu Ja'far; exceptions list).
   - `tashil_no_idkhal`: `tas_heel` only (Bazzi/Qunbul/Ruways).
   - `hisham_two_faces`: base face = taḥqīq+idkhāl → set `idkhal` only; `optional_faces` at second hamza includes `{taḥqīq+idkhāl (default), tashīl+idkhāl}`.
   - `warsh_ibdal_base`: Warsh raw text face; if text/hint `ibdal_single` (single hamza + alif madd, e.g., 2:6/41:44), flags already applied via hints (`hamza_ibdal`+`madd_6` on carrier, no `tas_heel`); `optional_faces` at first hamza/carrier includes `ibdal_single` default + `tashil` face; exceptions per profile.
   - Two-word hamza (2:13 pattern): profile `two_word` = `ibdal_waw` for Qalun, Warsh, Bazzi, Qunbul, Duri, Susi (full), Abu Ja'far both, Ruways (overlay): overlay materialized text already has `وَلَآ` with hint/rule_op `hamza_ibdal` on the و (no tas_heel); full packs raw normalized to canonical `وَلَآ` by build normalizer for ibdal readers (see §2.3/§2.4) with `hamza_ibdal` hint/flag; taḥqīq readers (Shubah, Hamza both, Kisa'i both, Hafs, Khalaf al-Ashir both, Rawh, Hisham/Ibn Dhakwan) keep `أَلَآ` and no flag. Full combination table for other vowel pairs deferred (limitations).
   - `two_hamza` exceptions: Abu Ja'far `أَئِمَّة` etc. (profile list; `tashil+idkhal or ibdal to ya without idkhal` optional faces), `ءَامَنتُم`, `ءَأَن كَان`, `ءَأَذهَبتُم` no idkhāl; profile exceptions list with citations; implement 2:6/41:44/3:81 high fixtures and optional faces.
4. **Madd classification** (single winning class per carrier; priority `madd_6 > madd_muttasil > madd_munfasil > madd_badal > madd_2`; `madd_badal` co-sets `madd_2`; `madd_246` secondary only):
   - Define carrier: long-vowel letter `ا/ى/ٰ/و/ي` (with vowel conditions) or `ۥ/ۦ` silah glyph; use profile-aware checks:
     - `madd_6`: muqattaat standalone letters (with maddah/lāzim) or madd carrier followed by shadda or sukun in same word (lāzim); apply to all 20; **do not apply Hafs-only `MUQATTAAT_NATURAL_MADD = {"ح","ي","ط","ه","ر"}`** to non-Hafs (Hafs legacy only). Muqattaat letters carry `madd_6` per policy for non-Hafs regardless (except Hafs legacy special 2-count letters frozen; document Low/deferred lengths elsewhere). For `hamza_ibdal`/two-hamza single ibdal carriers with maddah (`ءَآ`), `madd_6` if profile/hint says madd_6 (Warsh 2:6/41:44) and `hamza_ibdal` flag.
     - `madd_muttasil`: carrier followed by hamza in same word (`أُولَٰٓئِكَ`, `جَاءَ`, `ءَآ` cases where second hamza ibdal? For Warsh 2:6 `ءَآنذَر`: the carrier after hamza is not followed by hamza; no muttaṣil; hint madd_6; for Warsh 41:44 `ءَآعْجَمِيّ`: same; no muttaṣil). Ensure no `madd_munfasil` on same carrier.
     - `madd_munfasil`: word-final carrier or silah `ۦ/ۥ` (hā/mīm) followed by next word starting with hamza qaṭʿ (not hamzat wasl; includes next-ayah context), not internal silah; add source idx to `cross_stop` so stop reverts to `madd_2`; `madd_policy` counts only metadata (not vector bits). Hāʾ silah `ۦ` before hamza (e.g., 3:75 Hafs-like words) gets `madd_munfasil` if profile allows silah; if profile says no silah the glyph was removed at build/overlay cleanup (see §3.9).
     - `madd_badal` (Warsh only): hamza immediately followed by madd carrier in same word, unless hamza preceded by ṣaḥīḥ sākin in word (`ٱلْقُرْءَانُ`) or word in profile exceptions (`يُؤَاخِذْكُمْ` etc.); sets `madd_badal` + `madd_2`; counts `[2,4,6]` default 2; raw-text Warsh hints? We can compute from normalized canonical text (hamza + carrier) with exceptions; uses profile `badal.exceptions`; do not apply to other 19 (including Abu Ja'far/Susi/Hamza/Kisa'i/Khalaf).
     - `madd_2`: natural madd on long-vowel carriers (ا/ى/ٰ after fatha; و after damma; ي after kasra; letters with haraka `madd`; `ۥ/ۦ` silah after hā/mīm when not higher), excluding carriers assigned higher class except badal co-set. Silah mīm `ۥ` flags handled by silat_mim step; suppress duplicate generic madd flag conflicts per priority. `madd_246` never primary.
   - `madd_count` values via policy only; metadata attached to carrier: `madd_rule`? not required; vector flags as above. Stops: base secondary converts munfasil→madd_2 and trailing madd→madd_246; wrapper preserves badal/taqlil etc.
5. **Nūn/mīm sākinah + tanwīn core** (all 20; profile modifies targets):
   - Source: ن/م with haraka `sukun`/`sukun_zero` (or bare? if bare in text treat as sākin for idgham?), or any letter with tanwin (`fathatan/kasratan/dammatan`), or silent tanwin seat alif/ى after fathatan in same word (source index = preceding letter? For flags research expects ikhfāʾ/iqwām on tanwīn source; in existing Hafs spans flags attach to filtered index of letter carrying tanwin or seat? Follow existing Hafs tests semantics: source is letter with tanwin; if tanwin on alif seat, source is preceding consonant; use token with tanwin; next letter after word/seat).
   - Next letter = next consonant token (same word, next word, or next ayah first token via context); skip pause tokens (not tokens); skip hamzat wasl? For nūn before ٱ at start next word: hamzat wasl is pronounced when starting or elided in wasl; in wasl next pronounced letter is after ٱ; existing Hafs classifier handles; MVP: treat next letter as next token letter (if ٱ, use letter after it? For 2:216 `عَلَيْكُمُ ٱلْقِتَالُ` mīm before ٱ: silat mim negative handled; nūn before ٱ: research not gate; use next token letter `ٱ` not in targets → izhar; acceptable).
   - Rules: ب → `iqlab`; م sākin before م → `idghaam_shafawi`; م sākin before ب → `ikhfa_shafawi`; nūn/tanwin before ي ن م و → `idghaam_ghunnah` (except Khalaf ʿan Hamza: before و/ي → `idghaam_no_ghunnah`, before ن/م → `idghaam_ghunnah`); nūn/tanwin before ل ر → `idghaam_no_ghunnah`; before 15 ikhfa letters (ت ث ج د ذ ز س ش ص ض ط ظ ف ق ك) → `ikhfa`; before throat letters (ء ه ع ح غ خ) → iẓhār (no flag), EXCEPT Abu Ja'far profile adds غ/خ to ikhfa target set (unless exception words 4:135 `إِن يَكُنْ غَنِيًّا`, 17:51 `فَسَيُنْغِضُونَ`, 5:3 `وَالْمُنْخَنِقَةُ` → no `ikhfa`; metadata `ikhfa_target`); ghunnah on ن/م with shadda (`ghunnah`), `ghunnah_tafkheem` instead when following letter in `{ص,ض,ط,ق,ظ}` (mirror Hafs classifier; ensure 20 consistency; if following letter is another letter; document); `lam_shamsiyyah` on ل of `ٱل` when following letter sun letter with shadda; `qalqalah` on ق ط ب ج د with sukun/sukun_zero (primary; qalqalah kubrā secondary); `hamzat_wasl` on every `ٱ`; `silent` on alif/ى before `ٱ`/silent seat (mirror Hafs), plus naql hamza.
   - Cross-word rules (source in word N, target in word N+1/next ayah) add source idx to `cross_stop` and target/related idx? For source flags clear at stop; base secondary also auto-handles cross_start when source in prev? Engine sets `cross_start` for target first letter if target shadda/assimilation added? For primary vectors target remains as text; stop on source clears source flag; start on target drops target shadda if cross_start includes first target idx (add target first idx to `cross_start` for all cross-word idgham/ikhfa/iqlab? Hafs cross_start only marks source flags that began prev word; for idgham, target shadda drop uses first in cross_start; add target first idx to cross_start when target shadda came from idgham or raw text shadda from cross-word assimilation (Susi, Khalaf no-ghunnah? raw target shadda); for full packs raw text target has shadda from idgham; engine can detect bare+bare? For start variant of target word, starting at target should drop idgham shadda; existing base does only if `first in cross_start`; engine must add target first idx to cross_start for enabled idgham rules including overlay/full; ensure S-17/S-18).
6. **Idghām / ikhfa extended** (profile-gated; in this order):
   - **Bare + shadda / fixed idgham detector**:
     - `idghaam_kabeer` Susi general: detect source letter (word-final consonant) followed by next-word/ayah first consonant where (a) source is bare (haraka None/zero) and target has shadda (text-encoded raw Susi; e.g., 2:2 `فِيهِ هُّدًى`, 1:3→1:4 `ٱلرَّحِيم مَّلِكِ`, 2:77 `يَعْلَمُ مَّا` depending raw) OR (b) source has short vowel (fatha/kasra/damma) and target is eligible pair (identical letters, or nūn→ل/ر, mīm→م? same, etc.) and not blocked; set `idghaam_kabeer` on source; haraka override None (zero); target shadda added if absent; source idx in `cross_stop`; target first idx in `cross_start`; `stop_restore_haraka[source]` = hint `idgham_kabeer_restore` if present else underlying vowel from base/alignment/profile default (for tested pairs: 1:3→1:4 mīm kasra; 2:77 mīm damma? `يَعْلَمُ مَا`: م damma; 2:2 hā kasra; 2:185 rā damma; 4:115 nūn? `تَبَيَّنَ لَهُ` nūn fatha; 2:125 mīm? `إِبْرَاهِيمَ مُصَلًّى` mīm fatha; 22:39 `أُذِنَ لِلَّذِينَ` nūn fatha; 1:3→1:4 source `ٱلرَّحِيمِ` mīm kasra; full raw hints give exact). Blockers MVP: target/source mushaddad? (if source has shadda or target is tāʾ al-ḍamīr/munawwan? research Medium blockers; implement conservative: skip if source has shadda, if source word is tanwin (already handled by tanwin step), if source is mīm al-jamʿ? keep simple; full blocker audit deferred); Duri/Hafs/others never general kabeer; Susi only (not Duri).
     - `idghaam_kabeer` Ya'qub whitelist (Ruways/Rawh): profile `whitelist_word_idgham` fixed locators (`4:36 وَٱلصَّاحِبِ بِٱلْجَنبِ` bāʾ→bāʾ; `27:36 أَتُمِدُّونَنِ` nūn→nūn with ghunnah; `23:101 فَلَا أَنسَابَ بَيْنَهُمْ` Ruways bāʾ→bāʾ; `34:46? ثُمَّ تَتَفَكَّرُوا` Ruways; `53:12 تَتَمَارَىٰ` tāʾ→tāʾ; Ruways kāf→kāf at `نُسَبِّحَكَ كَثِيرًا`, `وَنَذْكُرَكَ كَثِيرًا`, `إِنَّكَ كُنتَ` Taha; exact word locators verified during build) set `idghaam_kabeer` on source + target metadata; no general detector; Medium confidence; no gate beyond listed; negative 2:77/1:3→1:4.
     - `dhal_ta` (3:81 `وَأَخَذْتُمْ` and other sākin dhāl→tā: `عُذْتُ`, `فَنَبَذْتُهَا`, `ٱتَّخَذْتُمْ`): profile enabled for 17/20: Qalun, Warsh, Duri, Susi, Hisham, Ibn Dhakwan, Shubah, Hamza both, Kisa'i both, Abu Ja'far both, Rawh, Khalaf al-Ashir both; disabled Hafs, Ruways, Bazzi, Qunbul. Detect dhāl sākin/bare directly followed (within word or word-final before tā) by tā (with/without shadda); set `idghaam_mutajanisayn` on ذ + metadata target ت; haraka override None on ذ; target tā haraka add shadda if absent; if source word-final before next word add cross stop/start; for 3:81 `وَأَخَذْتُمْ` inside word, no cross; Bazzi/Qunbul also silat mīm rule at 3:81? research C2 says Bazzi/Qunbul + ṣilat mīm; raw Bazzi 3:81 `ءَاتَيۡتُكُمُۥ` yes mīm silah; engine silat mim handles. Negative 3:81 Hafs/Ruways/Bazzi/Qunbul no idgham.
     - `lām_ra` (83:14 `بَلْ رَانَ` and any lām sākin before rā): profile enabled for all 19 non-Hafs; set `idghaam_no_ghunnah` on ل + metadata target ر; haraka None on ل; target rā add shadda if absent; cross stop/start; Hafs legacy excluded (pause code 6 + no idgham). 75:27 `مَنْ رَاقٍ` handled by nūn core (`idghaam_no_ghunnah` on ن) for all 19 non-Hafs; `18:1` tanwin before qaf handled by core `ikhfa`; `36:52` no sakt.
     - `lam_ta` (67:3 `هَلْ تَرَىٰ`): profile enabled Hisham, Duri, Susi, Hamza both, Kisa'i both; disabled Khalaf al-Ashir both (iẓhār+imala), Warsh (iẓhār+taqlil), others (iẓhār+fatḥ); detect ل sākin before ت; set `idghaam_mutaqaribayn` on ل + target شدة; cross; full raw may encode target shadda; overlays base text `هَلْ تَرَىٰ` → override target shadda.
     - `dhal_jim` (2:125 `وَإِذْ جَعَلْنَا`): profile enabled Duri, Susi, Hisham only; detect ذ sākin before ج; set `idghaam_mutaqaribayn` on ذ + target shadda; negative Qalun/Warsh/Bazzi/Qunbul/Ibn Dhakwan/Shubah/Hafs/Hamza/Kisa'i/Abu Ja'far/Ya'qub/Khalaf.
     - `lam_dhal_phrase` (Abu al-Harith only; 6 places `وَمَنْ يَفْعَلْ ذَٰلِكَ`): detect ل sākin of `يَفْعَلْ` followed by `ذَٰلِكَ`; set `idghaam_mutaqaribayn` on ل + metadata; Duri Kisai and all others iẓhār; negative Abu Harith on other words.
     - `68_1_nun_waw`: fixed at 68:1 first word `نٓ`/`ن` (after optional basmala prefix in Hafs base; locate muqattaʿāt word): profiles enabled idghaam_ghunnah: Shubah, Hisham, Ibn Dhakwan, Kisa'i both, Khalaf al-Ashir both, Ya'qub both; Warsh = khulf: base face per raw normalized text (raw Warsh shows `نُّٓ`/idghām encoding; document base face idghām if raw text has nūn shadda else izhar; optional_faces both; confidence medium; do not hard-gate Warsh izhar); Abu Ja'far both → sakt on ن (muqattaat sakt; no idgham); izhar: Hafs, Hamza both, Qalun, Bazzi, Qunbul, Duri, Susi. Set `idghaam_ghunnah` on ن + target wāw shadda; cross; metadata; negative others.
     - `36_1_sin_waw`: fixed at 36:1 `يس` (muqattaat tokens `ي` `س`; after optional basmala): idgham sīn→wāw (`idghaam_mutaqaribayn` on س + metadata target و + target wāw shadda) for Hamza both, Kisa'i both, Khalaf al-Ashir both, Shubah, Rawh, Ruways, Hisham, Ibn Dhakwan, Warsh; izhar sīn for Hafs, Qalun, Susi, Duri; Abu Ja'far both sakt muqattaat on ي and س (no idgham); Bazzi/Qunbul: `ٱلْقُرَان` hamza deletion (word op in full? full raw Bazzi/Qunbul 36:1 `وَٱلۡقُرَانِ` has no hamza, so effective normalized text already `ٱلْقُرَانِ`; no flag required unless profile; negative); raw Warsh lacks shadda → fixed rule adds target shadda. Negative 1:1.
     - `2_125` etc. 2:125 idgham dhāl→jīm above for Duri/Susi/Hisham; 2:125 Khalaf no-ghunnah tanwin→wāw handled by nūn core (Khalaf profile no-ghunnah for و/ي); Warsh lam taghliz on `مُصَلًّى` handled sifat; Ibn Dhakwan `بَيْتِى` word_op; Hisham `بَيْتِىَ`.
     - Full idgham catalogs (dāl قد, tāʾ al-taʾnīth, lām هل/بل sets, dhāl إذ sets, Hamza/Khallad/Kisa'i/Khalaf differences) deferred; only gated items + profile fixed rules implemented; limitations honesty.
   - **Khalaf no-ghunnah**: profile `idgham.nun_waw_ya_no_ghunnah=true` (Khalaf ʿan Hamza only): in step 5, nūn/tanwīn before و/ي sets `idghaam_no_ghunnah` instead of `idghaam_ghunnah`; all other 19 including Khallad set ghunnah; metadata `idgham_target`; positives 2:125, 3:75, 41:44, 14:19, 12:64; negative Hafs 2:125 ghunnah.
   - **Abu Ja'far ikhfa خ/غ**: in step 5 target set adds خ/غ for Abu Ja'far both with exceptions above; `ikhfa` same bit + metadata `ikhfa_target`; negative all other 19 no ikhfa before خ/غ (iẓhār); positives 10:15, 11:103, 20:101 (and others); exceptions 4:135, 17:51, 5:3 (Medium verify).
   - **84/75/18 negatives** as above.
7. **Profile-gated usul**:
   - `silat_mim_jam` (§3.8), `ha_kinaya` (§3.9), `sakt` (§3.5), `ishmam` (§3.6), `imala/taqlil` lexical rules + muqattaat (§3.10), `lam_taghliz` flag (§3.11; sifat via editor), Warsh ra via editor.
8. **Farsh/rule overlays**: overlay `rule_ops` applied after generic steps: each op locates target word/letter in effective ayah (validated at build and runtime; if not found raise during tests/build, at runtime validate silently? raise clear error in tests; runtime should be deterministic — apply if found else skip with no silent Hafs fallback? Better: build guarantees; runtime `rule_ops` assertion raises `ValueError` if mismatch to avoid silent corruption); ops can set/clear/invert? modes `set`, `clear`, `override_haraka` (with optional shadda), `set_metadata`, `add_shadda`, `set_optional_face`; idempotent with generic flags; curated rule_ops used for explicit overlay-specific positions (e.g., Hisham 67:3 idgham, 68:1, 83:14, 3:81, 75:27, 36:1, 2:125, sakt/silat/etc. as listed in `curated_ops.json`). Overlay materialized letter changes are already word_ops; engine sees hints/rule_ops for flags (e.g., hamza_ibdal materialized words carry rule_op `hamza_ibdal` + haraka/madd metadata; or profile materializer marks them in overlay `rule_ops`).
9. **Contextual sifat**: `RiwayahSifatEditor.apply` runs inside `_embed_segment` after vectors built (same point as today) for all non-Hafs; delegates base rāʾ/lām Allah logic then Warsh ra tarqīq/lām taghlīz (§3.11). No special engine step except metadata (`r_imala`).
10. **Secondary wrapper** (§4).

### 3.3 Shared madd classification details / priority (all 20)

- Priority per carrier: `madd_6` (lāzim/muqattaat/ibdal-single maddah) > `madd_muttasil` > `madd_munfasil` > `madd_badal` (co-set `madd_2`) > `madd_2`; silah contexts separately (`silat_mim_jam`; hāʾ silah `ۥ/ۦ` treated as carrier for `madd_2`/`madd_munfasil`), `madd_246` stop-only.
- Muqattaat: letters of opening muqattaʿāt words after optional basmala prefix; apply `madd_6` for all non-Hafs (not Hafs `حيطهر` 2-count rule; Hafs legacy frozen); Abu Ja'far sakt on each; muqattaat imala by profile table; no lengths claim beyond `madd_6` for non-Hafs (research Low; defer muqattaat lengths table).
- Stop/start: at stop on word-final carrier, `madd_munfasil`→`madd_2`; final stopped madd/leen → `madd_246` (secondary base); `madd_badal` flag preserved? stop secondary may convert co-set madd_2→madd_246; keep `madd_badal` flag and metadata; `madd_6`/muttasil remain; Warsh 2:12/2:13 `كَمَا` stop reverts munfasil→madd_2 (S-01). Policy counts are never used to pick vector bits; `madd_count()` only.
- Negatives M2/M15: 2:5 not munfasil; 2:13 not muttasil; 1:1 no madd flags; `madd_246` never primary; badal only Warsh; Hafs legacy no `madd_badal` bit (frozen 23 rules).

### 3.4 Two-hamza, idkhāl, ibdāl (all 20)

Per §3.2 step 3 + raw/hint table §2.3:
- 2:6 profiles: Qalun full local 2:5 `tas_heel`+`idkhal` on second hamza; Duri/Susi full local 2:5 `tas_heel`+`idkhal`; Bazzi/Qunbul full local 2:5 `tas_heel` only; Ruways overlay (Hafs 2:6) `tas_heel` only; Abu Ja'far overlays Hafs 2:6 `tas_heel`+`idkhal`; Warsh full local 2:5 base ibdāl single hamza + `hamza_ibdal`+`madd_6` on alif carrier, optional `tashil`; Hisham overlay base `idkhal` only + optional faces {taḥqīq+idkhāl default, tashīl+idkhāl}; Tahqiq no flags: Hafs legacy, Shubah, Ibn Dhakwan, Hamza both, Kisa'i both, Khalaf al-Ashir both, Rawh. Negative 1:1 none; Hafs legacy 2:6 none.
- 41:44: Hisham overlay single hamza (`أَعْجَمِىٌّ` word_op drops one letter; no tas_heel); Warsh full local 41:43 word 8 single hamza + alif madd (`ءَآعْجَمِيٌّ`; `hamza_ibdal`+`madd_6` on carrier; optional? no tas_heel; confidence high/medium); Qalun/Duri/Susi full local 41:43 `tas_heel`+`idkhal`; Abu Ja'far overlays Hafs 41:44 (after word_op to `ءَأَعْجَمِىٌّ`) `tas_heel`+`idkhal`; Bazzi/Qunbul full 41:43 + Ruways overlay + Ibn Dhakwan overlay (`tas_heel` only); Hafs legacy unchanged (tas_heel via ۬ marker); Shubah/Hamza/Kisa'i/Khalaf/Rawh taḥqīq none.
- 3:81 `ءَأَقْرَرْتُمْ`: included in two-hamza policy (Qalun/Duri/Susi idkhal; Bazzi/Qunbul/Ruways/Duri? per table; Warsh raw? Warsh `ءَآقْرَرْتُمْ`? Raw Warsh 3:81 earlier `قَالَ ءَآقْرَرْتُم`? Warsh ibdal single; same policy; exceptions per profile); optional faces; not hard-gated except M6/M30.
- 2:13 two-word: as §3.2; full packs normalized to `وَلَآ` for ibdal readers (raw Qalun/Warsh/Susi `ࡶَلَا`, Bazzi `ࡶَلَا`, Qunbul/Duri `اَ۬لَا` → canonical `وَلَآ` with hint `hamza_ibdal` on و; Shubah keeps `أَلَآ`); overlays materialized via curated/profile word_ops for Abu Ja'far both & Ruways; Rawh/Hisham/Ibn Dhakwan/Hamza/Kisa'i/Khalaf taḥqīq keep `أَلَآ`; negative all taḥqīq groups.
- Single-hamza ibdāl (sākin): see §3.5; moving sets curated/profile; exceptions.

### 3.5 Hamza transformations: naql, sākin ibdāl, deletions (all 20)

- **Naql (Warsh full only)**: hints from build alignment (`naql` entries) applied step 2; no runtime generic naql on other profiles; core 23:1 `قَدَ أَفْلَحَ`: dāl fatha + `naql`, hamza zero + `silent` + `naql`; 6 letters total; stop on `قَدَ` clears naql/restores dāl sukūn; start at `أَفْلَحَ` clears naql/silent/restores hamza fatha; negative Warsh 2:14 local 2:13 `قَالُوا۟ ءَامَنَّا` no naql (madd letter before hamza); negative 1:1; lam al-taʿrīf/tanwīn naql medium/deferred (not gated; raw hints may include if build detects; limitations). Warsh only; no other riwayah.
- **Sākin hamza ibdāl**:
  - Warsh full: raw text/alignment hints (`hamza_ibdal` sakin at replaced letter) → flag + haraka `madd` + `madd_2`; `يُومِنُونَ` 2:3 local 2:2 word letter و; exceptions where raw keeps hamza (`ٱلْمَأْوَىٰ` 79:41 local 79:40; `يُؤَاخِذْكُمْ`; six الإيواء words; raw text authoritative; no ibdal flag). Moving set: raw/alignment hints (`مُوَذِّنٌ` 7:44 local 7:43; keep vowel, no madd; `مُؤَجَّلًا`, `مُؤَلَّفَة`, `يُؤَيِّد`, `يُؤَلِّف`, `يُؤَدِّهِ`, `يُؤَاخِذ` etc. raw authoritative; 7:44 medium/high).
  - Susi full: every sākin hamza replaced (raw/alignment hints) → flag + madd haraka + madd_2; 2:3 local 2:2 `يُومِنُونَ`; 79:41 local 79:40 `ٱلْمَاوَىٰ` hamza→alif (hint) + `madd_2` (+ taqlil from raw 06EA); 20:75 local 74 `يَاتِهۡ` hint ibdal + hā sukun; exceptions/khulf raw authoritative; verify 79:41 in build fixtures (research M5 Medium verify; raw confirms). Negative Susi? other readers no general ibdal.
  - Abu Ja'far overlays: build materializes every sākin hamza to matching madd letter (preceding vowel: damma→و, kasra→ي, fatha→ا) into overlay word_ops, with `rule_ops` flag `hamza_ibdal` + haraka `madd` + `madd_2` + metadata; exceptions profile: `أَنْبِئْهُم` 2:33, `نَبِّئْهُم` 54:28 (khulf: keep hamza base/optional faces), `نَبِّئْنَا` 12:36 (disputed; keep base + note), `رِئْيًا/رُؤْيًا` ibdal+idgham into yāʾ (curated), `تُؤْوِي/تُؤْوِيه` not idghammed; moving word set: `مُؤَذِّن`→`مُوَذِّن` 7:44 (both), `مُؤَجَّلًا`, `يُؤَيِّد` (Ibn Jammaz ibdal, Ibn Wardan taḥqīq per eshia Medium; encode rawi split), `سَأَلَ`→`سَالَ`, `مُتَّكَأً`, `خَاطِئِينَ`, `يَطَؤُونَ`, `مُسْتَهْزِئُونَ` forms, `الْمُنْشِئُونَ` (disputed); materialize in curated ops; positives 2:3, 2:14 `مُسْتَهْزِءُونَ`→`مُسْتَهْزُونَ`, 7:44 `مُؤَذِّنٌ`→`مُوَذِّنٌ`, 16:33 `تَأْتِيَهُمْ`→`تَاتِيَهُمْ`; negative Hafs/Shubah/Qalun/Bazzi/Qunbul/Duri/Hisham/Ibn Dhakwan/Hamza/Kisa'i/Ya'qub/Khalaf/Warsh 79:41.
  - Others: no general ibdal; Hamza/Kisa'i/Khalaf/Hisham/Ibn Dhakwan/Ya'qub/Rawh etc. keep hamza; universal ibtidāʾ ibdal before sākin hamza handled by secondary base (`ٱئْتُوا`→`إِيتُوا`) for all.
- **Deletions / farsh-style hamza**:
  - Kisa'i both overlays: materialize `أَرَءَيْتَ/أَرَءَيْتُمْ/أَرَءَيْتَكُمْ` → `أَرَيْتَ...` (10:50 `أَرَءَيْتُمْ`→`أَرَيْتُمْ`), imperatives of سأل `فَسْئَلْ`→`فَسَلْ`, `فَسْئَلُوهُنَّ`→`فَسَلُوهُنَّ` (33:53), etc. via curated/generic materializer + word_ops; flags none/meta; positive 10:50/33:53; negative others.
  - Ibn Kathir (Bazzi/Qunbul full): raw packs already encode `القران` etc. and `سأل` deletions; no engine rule needed; verify key token fixtures; optional curated notes.
  - Hisham 41:44 single hamza via word_op; negative others.
  - `يُضَاهُونَ`, `يَأْجُوج/مَأْجُوج`, `ٱلذِّئْب`, `مُوصَدَة`, `هُزْءًا` etc. Medium not gated; curated ops optional if verified; limitations.
  - 12:11: raw full Warsh/Susi store `تَامَنَّا` (hamza→alif) + profile/text; Abu Ja'far overlays materialize `تَامَنَّا` + full nūn idgham (word_op/rule op shadda nūn + optional?); others taḥqīq text + `ishmam` on hamza index 1 (`ishmam_kind="word_12_11"`); Hafs legacy untouched; negative 1:1.

### 3.6 Sakt, ishmām, ha kinaya damma/sukun, silat mim (exact algorithms)

**Sakt** (profile `features.sakt`):
- `sakt` flag on the letter immediately before the break; metadata `sakt_kind`.
- `sakin_before_hamza` (Khalaf ʿan Hamza only; Khallad false): scan word-final consonant L (not madd letters `ا/و/ي/ى/ٰ/ۥ/ۦ`, not hamzat wasl, not definite `ٱل` handled by al) whose next word/ayah first pronounced letter is hamza qaṭʿ (`ء/أ/إ/ؤ/ئ/آ`—in normalized text `ء/أ/إ` etc.; not `ٱ`), L is sākin (sukun/sukun_zero) or bare consonant before pause; set `sakt` on L, `sakt_kind="sakin_before_hamza"`, add L to `cross_stop` (stop clears sakt); positives 2:6 `عَلَيْهِمْ` م, 10:50 `أَرَءَيْتُمْ` م, 10:77 `جَاءَكُمْ` م, etc.; Khallad no sakt at 2:6/10:50; negative 1:1; no madd-letter sakt.
- `al` (Khalaf enabled mandatory; Khallad enabled base with optional no-sakt khulf): letter ل that is sākin and preceded at word start by `ٱ` (definite article) and immediately followed by hamza qaṭʿ (`ء/أ/إ/آ/ؤ/ئ`; canonical forms `ٱلْأَ...`, `ٱلْإِ...`, `ٱلْـَٔاخِرَة`→`ٱلْأَاخِرَةِ`, `ءَآلْآنَ` forms where lām preceded by `ٱ`/alif in word; detect `لْ` followed by hamza within word or at `ٱل` + hamza); set `sakt` on ل, `sakt_kind="al"`; examples 10:51 `ءَآلْـَٔلْـَٔنَ`/`ءَآلْآنَ`, 12:51 `ٱلْـَٔانَ`, 11:103 `ٱلْـَٔاخِرَةِ`; Khallad optional_faces {sakt default, no-sakt}; negative Hafs/others no sakt on 10:51/12:51.
- `shay` (Khalaf enabled; Khallad enabled base + optional face; only Hamza both): in word whose skeleton matches `شيء` inflections (`شيء`, `شيئا`, `شيءٍ` etc.; letters ش ي ء with suffix), letter ي sākin followed by hamza ء in same word → set `sakt` on ي, `sakt_kind="shay"`; optional face for Khallad; no gate on exact list beyond fixture e.g., 18:23/2:20; negative others.
- `muqattaat` (Abu Ja'far both only): locate opening muqattaʿāt word(s) at ayah start after optional basmala prefix; letters all in muqattaat set; set `sakt` on every filtered letter of those words, kind `muqattaat`; examples 2:1 `الٓمٓ` (3 letters), 10:1 `الٓر` (3), 19:1 `كهيعص` (5), 20:1 `طه` (2), 36:1 `يس` (2), 68:1 `ن` (1); overlay Hafs base ayah 1 basmala prefix must be skipped to find muqattaat; negative 1:1/2:6 no sakt; Abu Ja'far no sakt at four Hafs places; others no muqattaat sakt. Note `sakt` flag vector bit only extended; full packs no sakt bits (Hafs legacy pause code 6).
- `four_hafs`: Hafs legacy only via pause category 6 on `ۜ` (existing behavior; no bit); extended profiles false; four positions 18:1/36:52/75:27/83:14 never sakt for non-Hafs (instead ikhfa/idgham rules; negative tests).
- `mim_jam`: enum reserved; not implemented (documented limitation).
- Stop/start: `sakin_before_hamza` sakt added to cross_stop → stop variant clears sakt; start does not create sakt without source; no sakt at stop (S-08 negative); other kinds word-internal not cleared by stop (no stop gate unless tests); document.

**Ishmām** (profile `features.ishmam`; flag on target letter; `ishmam_kind`):
- `qaf`: target first letter qāf of verbs skeleton `قيل/وقيل/فقيل` (and other profile `qaf_words`: `غيض`, `جيء`, `حيل`, `سيق`, `سيء`, `سيئت` for Kisa'i both; `قيل` forms for Hisham, Kisa'i both, Ruways; NOT Rawh; NOT Hamza/Khalaf per research; NOT others). Set `ishmam` on target first letter (ق/غ/ج/ح/س), haraka remains kasra (ishmām is lip rounding; represent flag+metadata; do not change haraka to damma); metadata `ishmam_kind="qaf"`; positives 75:27 `وَقِيلَ` (Hisham, Kisa'i both, Ruways), 2:13 `قِيلَ`; negative Hafs/Qalun/etc.; Rawh no ishmam qaf (M26).
- `sad_zay`: profiles: Khalaf ʿan Hamza (ص/`ٱلصِّرَٰط`/`صِرَٰط` all occurrences + `ٱلْمُصَيْطِرُونَ` 52:37 + every sākin ṣād before dāl); Khallad (sad-before-dal enabled; صراط/مصيطرون base plain ṣād + optional ishmām face per Fatiha/khulf); Kisa'i both and Khalaf al-Ashir both (sad-before-dal only, NOT صراط/مصيطرون; Q2 1:7 Kisa'i plain ṣād; research Medium; profile data; do not flag صراط for Kisa'i); detect ṣād sākin followed in same word by dāl (`أَصْدَقُ`, `يُصْدِفُونَ`, `تَصْدِيَةً`, `تَصْدِيقَ`, `فَاصْدَعْ`, `قَصْدُ`, `يُصْدِرَ`, ...) + profile lexical words `صراط` (ṣād where skeleton contains `صراط`), `مصيطرون` (ṣād): set `ishmam` on ṣād + metadata `ishmam_kind="sad_zay"`, haraka unchanged; negatives: Hafs/Hamza? Hamza both? Khalaf enabled, Khallad sad-before-dal enabled; Qalun/Warsh/Bazzi/Qunbul/Duri/Susi/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub no ishmam; Kisa'i no ishmam on 1:7/52:37 (sad before d only).
- `word_12_11`: 12:11 `تَأْمَنَّا`: extended profiles taḥqīq readers (all non-Hafs except Warsh/Susi/Abu Ja'far materialized ibdal) set `ishmam` on hamza letter (index 1 of word) with `ishmam_kind="word_12_11"`; metadata `rawm_ishmam="ishmam"`; Hafs legacy unchanged (legacy marker attaches to next letter); Warsh/Susi full text has ibdal alif (`تَامَنَّا`) + `hamza_ibdal` no ishmam flag; Abu Ja'far overlays materialize `تَامَنَّا` (hamza→alif) + full nūn idgham (nūn shadda; optional faces?), no ishmam; negatives 1:1. Research C13 says others taḥqīq with rawm/ishmam; base face documented taḥqīq+ishmam; rawm stop style deferred.
- `stop`: reserved; deferred rawm/ishmām stop styles; legacy Hafs 12:11 unchanged; metadata kind enum includes stop for future.
- Stop/start: lexical ishmam flag persists at stop (letter-level); no stop-style axis modeled (limitation); Hafs legacy no changes.

**Hāʾ al-kināya** (profile `features.ha_kinaya`):
- Standard hāʾ ṣilah: if effective text has ه followed immediately by `ۥ` or `ۦ` (silah glyph, kept as letter in 41 alphabet), engine:
  - if profile says this word/position has silah (default yes for standard hā between moving letters; profile overrides below for specific words), `ۥ/ۦ` gets madd classification (`madd_2`, or `madd_munfasil` if next word starts hamza; e.g., 3:75 Hafs-like `يُؤَدِّهِۦٓ`), metadata `ha_kinaya_kind="silah"` on hā/ۦ; if profile `ha_kinaya.silah_after_sakin` (Ibn Kathir Bazzi/Qunbul; raw full packs have ۦ after sākin e.g., 2:2 `فِيهِۦ`, 25:69 `فِيهِۦ`) still silah 2; if profile false and glyph present erroneously, build cleanup/word_ops should remove glyph (e.g., overlays 25:69 `فِيهِۦ`→`فِيهِ`).
- `ha_kinaya_sukun`: profiles with `sukun_words` (word skeletons after removing marks/diacritics, e.g., `يؤده`, `نؤته`, `نوله`, `نصله`, `يتقه`, `فألقه`, `أرجه`, `يرضه`, `يرَه`, `يأته`, `يأته` etc. — per-riwayah overrides from research §2.9/Q2):
  - Full packs: raw text has hā sukūn/bare with no ۦ (Shu'bah 3:75/4:115/39:7?; Duri/Susi 3:75/24:52/39:7; Susi 39:7/20:75; etc.); engine detects word-final ه with sukun/sukun_zero (or no haraka) and skeleton in profile list (or profile group word override) → set `ha_kinaya_sukun` on ه + metadata `ha_kinaya_kind="sukun"`; no silah/madd.
  - Overlays: word-specific overrides materialized in `word_ops` (hā form with/without ۦ) + `rule_ops`/profile skeleton detection sets flag; groups per research §2.9/Q2:
    - 3:75 and 4:115: Hafs base has `يُؤَدِّهِۦٓ` / `نُوَلِّهِۦ`/`نُصْلِهِۦ` (check exact base forms; locate words): Hafs-like silah base; overlay profiles: **sukun** (word_op remove ۦ + hā sukun, `ha_kinaya_sukun`) for Shu'bah full, Duri/Susi full, Hamza both overlays, Abu Ja'far both overlays; **kasra no silah** (remove ۦ, keep kasra) for Qalun full, Hisham overlay (optional silah4 face), Ya'qub both overlays; **silah 4** (keep ۦ; engine `madd_munfasil`/madd policy 4 for silah) Kisa'i both, Ibn Dhakwan, Khalaf al-Ashir both; Warsh full silah 6 (raw `يُوَدِّهِۦٓ`); Bazzi/Qunbul full silah 2 (raw `يُؤَدِّهِۦ`); Hafs legacy unchanged. Abu Ja'far word `يُوَدِّهْ` with wāw? research C15 says Abu Ja'far word with wāw `يُوَدِّهْ`; QD1/raw? overlay curated word_op may need `يُوَدِّهْ` vs `يُؤَدِّهْ`; verify base/curated; note data conflict resolve per QD1/eshiya in curated ops with Medium confidence.
    - 25:69 `فِيهِ مُهَانًا`: Hafs base has `فِيهِۦ`; Bazzi/Qunbul full raw `فِيهِۦ` silah 2; all other full packs raw no ۦ (no silah); all 12 overlays: Hafs base ۦ removed by curated/all-overlay word_op `فِيهِۦ`→`فِيهِ`, profile sukun/silah_after_sakin false → no madd/silah; negative 1:1.
    - 39:7 `يَرْضَهُ لَكُمْ`: groups per Q2/research: sukūn Susi, Ibn Jammaz (and Duri conflict/duplicate record); damma no silah Hafs/Qalun/Shu'bah/Hisham/Warsh/Hamza both/Ya'qub both; damma + silah Bazzi/Qunbul/Ibn Dhakwan/Kisa'i both/Khalaf al-Ashir both/Ibn Wardan; encode curated word forms per overlay/full raw; verify Duri 39:7 base raw `يَرْضَهُۥ`/`يَرْضَهُ`? Full Duri raw earlier? profile/raw authoritative; record conflict; tests use only clear groups.
    - 24:52 `وَيَتَّقْهِ`: Hafs base `وَيَتَّقْهِ` (qāf sukun, hā kasra no ṣilah; unique); overlay curated word forms per Q2 table: sukun: Duri, Susi, Shu'bah, Ibn Wardan, Khallad (base? Khallad sukun + silah face khulf); kasra no silah: Qalun, Rawh, Ruways, Hisham; kasra + silah: Khalaf ʿan Hamza, Khalaf al-Ashir both, Ibn Jammaz, Kisa'i both, Ibn Dhakwan, Bazzi/Qunbul, Warsh (full raw). Note non-Hafs qāf should be kasra (`وَيَتَّقِهِ`), not Hafs sukun; curated word_ops replace `وَيَتَّقْهِ`→`وَيَتَّقِهِ` (+`ۦ` for silah; `وَيَتَّقِهْ` for sukun) per profile; QD1 auto may not cover; tests validate.
    - 7:111 & 26:36 `أَرْجِهْ`: groups per research §2.9: Hafs/Shu'bah/Hamza both `أَرْجِهْ` (hā sukun); Qalun/Ibn Wardan `أَرْجِهِ` kasra no silah; Kisa'i both/Khalaf al-Ashir both/Warsh/Ibn Jammaz `أَرْجِهِ` kasra + silah 2 (+`ۦ`); Duri/Susi/Ya'qub both `أَرْجِئْهُ` hamza + damma no silah; Bazzi/Qunbul/Hisham hamza + damma + silah (`أَرْجِئْهُۥ`); Ibn Dhakwan hamza + kasra no silah; encode curated word_ops per profile; hā flag as applicable (`ha_kinaya_sukun` for Hafs group overlays etc.); negatives.
    - 20:75 `وَمَن يَأْتِهِ`: groups per research: Hafs/Kisa'i both/Khalaf al-Ashir both/Khallad/Ibn Dhakwan/Hisham/Duri/Qunbul/Bazzi kasra + silah 2; Khalaf ʿan Hamza same + idgham nūn→yāʾ no ghunnah (`idghaam_no_ghunnah` on ن before ي, targetشدة); Qalun/Ruways kasra no silah; Susi ibdal hamza + hā sukun (`يَاتِهْ`); Warsh + Abu Ja'far both ibdal hamza + kasra + silah 2 (`يَاتِهِۦ`); curated/profile word_ops + engine rules; verify.
    - 99:7/8 `يَرَهُۥ`: Hisham hā sukun (`يَرَهْ`? or `يَرَهُ`? Q2 says Hisham hāʾ sukūn; use curated form `يَرَهْ`/`يَرَهُ` with hā sukun, `ha_kinaya_sukun`; verify against evidence; Medium) ; others damma + silah 2 (Hafs base has ۥ; overlays keep ۦ/ۥ; full raw); 90:7 `يَرَهُۥٓ` Hisham? research 90:7/99:7-8 Hisham hā sukun; curated.
    - 27:28 `فَأَلْقِهْ`: Medium verify (no Q2 entry); implement only if verified; otherwise deferred/limitations; no hard gate.
    - `ما أنسانيه`, `عليه الله` (18:63/48:10) kasra for Kisa'i/Abu Ja'far/Khalaf al-Ashir: Medium verify; curated if included; not hard gate (M list doesn't require).
    - 2:2 `فِيهِ هُدًى`: Bazzi/Qunbul full raw `فِيهِۦ` silah 2; Susi full raw bare hā→idgham kabeer (engine); rest no silah; overlays Hafs base `فِيهِ` no silah; negatives.
- `ha_kinaya_damma`: profile `damma_policy`:
  - Hamza both (Khalaf/Khallad overlays + full? Hamza overlay only): three words `عَلَيْهِمْ`, `إِلَيْهِمْ`, `لَدَيْهِمْ` (all occurrences, any inflection with suffix m? exact words `عَلَيْهِمْ` etc. incl. `عَلَيْهِمُ` before sākin? implement word skeleton startswith/equals `عليهم`, `إليهم`, `لديهم` possibly with attached next letter? Detect word skeleton in set `{"عليهم","إليهم","لديهم"}` plus suffix variants? research three words wherever occur; use skeleton prefix exact word; if followed by sākin mīm damma of mīm? `عَلَيْهِمُ ٱلذِّلَّة` medium deferred; only hā damma flag on ه): set `ha_kinaya_damma` on ه + haraka override `damma` + metadata kind `"three_words"`; positives 1:7 (both occurrences), 2:6, 10:11, 41:44; negative Hafs/Khalaf al-Ashir/Qalun/Kisa'i etc. no flag on 1:7.
  - Ya'qub both (Ruways/Rawh overlays): three words + every hā pronoun preceded by sākin yāʾ (letter ي immediately before ه; with yāʾ sākin/madd) and followed by dual/plural/feminine suffix starting with م or ن (or end of word? `عليهما/فيهما/عليهم/فيهم/عليهن/فيهن/أيديهم/صياصيهم/يزكيهم/بجنتيهم/يهديهم`): skeleton begins/contains ه after ي and next letter after ه is م or ن; hā haraka override damma + flag + metadata `"after_sakin_ya"`; singular `عَلَيْهِ/إِلَيْهِ` (no suffix after hā) remains kasra; yāʾ deleted words (`يَأْتِهِمْ`, `يَخْزِهِمْ`, `يَكْفِهِمْ`, `فَاسْتَفْتِهِمْ`) → kasra; Ruways additional deleted-yāʾ words (`خَلِّهِم`, `قِهِم`, `يُغْنِهِم` etc.) profile khulf optional list (Medium; implement listed with optional faces if verified; not hard gate); positives 1:7, 10:9 `يَهْدِيهِمْ`, 2:6 `عَلَيْهِمْ`; Khalaf al-Ashir does NOT do Hamza's three-word damma (negative 1:7/2:6); negative `وَمَن يُوَلِّهِمْ` 8:16 (yā? word has no yāʾ before hā? `يُوَلِّهِمْ` no sākin yāʾ before hā, so kasra even Ruways? record).
  - `هو/هي` after waw/fa/lam read sukūn by Kisa'i/Abu Ja'far (and Qalun/Duri/Susi per QD1 17:72 `فَهْوَ`/raw): research says Medium/future; implement profile word rule for `فَهُوَ/وَهُوَ/فَهِيَ/وَهِيَ` (`هْ` haraka sukun, metadata) for Kisa'i both, Abu Ja'far both, Qalun/Duri/Susi full raw already has `فَهْوَ`/sukun; overlays curated/profile if included; not hard gate except raw fixtures; document.
- Stop/silah: S-04/S-07: base secondary silences ۥ/ۦ after ه and sets hā sukūn; wrapper also silences trailing silah glyph after م; clears `silat_mim_jam`/madd flags on م/ۥ; hā flags cleared appropriately; optional faces preserved metadata.

**Silat mīm al-jamʿ** (profile `features.silat_mim`):
- Detect mīm al-jamʿ: word-final `م` with sukun/sukun_zero (or bare) whose word skeleton (strip marks) ends with `هم|كم|تم` (pronoun endings; exclude words whose final mīm is root/other? skeleton regex `(هم|كم|تم)$`; verify no false positives in fixture; e.g., `مريم` ends يم, `إبراهيم` يم, `عليهم` هم, `أنتم` تم, `كنتم` تم, `قلوبهم` هم, `أيديهم` هم, `عليكم` كم; also `هم` standalone ends هم; good); followed by next letter (next word or next ayah context) that is **moving**: not sākin/sukun_zero, not hamzat wasl `ٱ`, not pause/end-of-sura; includes hamza qaṭʿ and letters with short vowel/tanwin.
- Modes:
  - `always_2` (Bazzi/Qunbul full raw; Abu Ja'far overlays): set `silat_mim_jam` on م + `madd_2` (2) regardless of next letter hamza or other moving; no virtual letter; suppress generic madd on any `ۥ` after م? For Bazzi/Qunbul full raw text encodes `مُۥ` (`عَلَيْهِمُۥ`): if raw has `ۥ`, engine sets flag on م + madd_2 on م/ۥ? Contract says represent on existing م vector (no virtual letter) — but full raw text includes `ۥ` as a letter/vector! Research says "Implementation note: ṣilat mīm is represented on existing م vector (no virtual letter); before hamza ...". For full packs with ۥ in normalized text, `ۥ` is a letter and gets its own vector per I-07; should we keep `ۥ` glyph or delete? The archive contract I-07 says `ۥ/ۦ` are letters/vectors; pack text has ۥ; tests M3 expected `silat_mim_jam` + `madd_2` on م; what about ۥ vector? If raw text contains ۥ after م, `_embed_segment` will produce a vector for ۥ (`madd_2`? generic madd); flag `silat_mim_jam` on م. That's fine: full pack text includes silah letter; overlay text lacks it. Research M3 says "represented on existing م vector (no virtual letter)... for Abu Ja'far text overlay/Hafs base, mīm may lack ۥ; detect via word-final م". So for full packs keep ۥ glyphs (I-07; vectors count includes them); engine sets `silat_mim_jam` on م and madd flags on م (and ensure ۥ gets madd_2 or is silenced? If full raw `عَلَيْهِمُۥ` + next moving, engine sets silat_mim_jam on م + madd_2 on م and generic madd on ۥ; tests locate م; acceptable; document). For overlays no ۥ, only م vector gets flag+madd; I-07 vector count effective text (no ۥ); consistent. Negative 2:216 next `ٱ` non-moving → none all 20.
  - `before_hamza` (Warsh full): next moving letter is hamza qaṭʿ → set `silat_mim_jam` on م + `madd_munfasil` (6) on م (and ۥ if present? raw Warsh 2:6 `عَلَيْهِمُۥٓ` has ۥ+maddah; engine sets madd_munfasil on ۥ and/or م; contract M3 expects on م `silat_mim_jam` + `madd_munfasil`; tests locate م; also ۥ can carry madd; ensure no `madd_munfasil` on non-hamza; next non-hamza moving → no silah/sukun (no flag; text raw no ۥ); negative 1:7; positive 2:6; stop silences ۥ/clears م flags.
  - `optional` (Qalun full; text raw no ۥ): detect mīm al-jamʿ before moving letter; set `silat_mim_jam` on م (base face flag per M3) with **no madd flag** base; `optional_faces` at م: `{sukun (default), silah_2 (madd 2), silah_4 (madd 4, only before hamza qaṭʿ)}` with source/confidence; base vector encodes documented base face (sukun/no madd but flag set per M3 wording; document base face `sukun` with `silat_mim_jam` presence metadata; optional faces not mandatory); before non-hamza moving optional silah2; before hamza optional silah2/4; negative 2:216 none. Profile face counts align with `madd_policy.silat [0,2,4]`.
  - `none` (all others): never set `silat_mim_jam`; full raw if ۥ appears erroneously? none have; overlays none; negative 1:7/2:6/2:216.
- `silat_mim_jam` only on م; madd flags co-set on م; suppress generic `madd_2` on ۥ? Full raw Warsh/Bazzi/Qunbul `ۥ` may get generic madd; ensure no double-count conflicts in flags (one-hot rule bits can have both madd_2 and silat_mim_jam; that's expected); metadata `silat_kind`.

### 3.7 Idghām, ikhfa, qalqalah, shared core negatives (all 20)

- Shared core rules implemented for all 20 on normalized/effective text (no reuse of Hafs precomputed spans). Trigger invariants (I-08) enforced: `qalqalah` only ق ط ب ج د; `hamzat_wasl` only ٱ; `lam_shamsiyyah` only ل; `ghunnah/ghunnah_tafkheem` only ن/م; madd rules only carriers (incl. م with `silat_mim_jam`); `silat_mim_jam` only م; `sakt` only configured; etc.
- Core nūn/mīm/tanwīn target table (standard 15 ikhfa letters ت ث ج د ذ ز س ش ص ض ط ظ ف ق ك; إدغام بغنة ي ن م و; بلا غنة ل ر; إقلاب ب; إظهار ء ه ع ح غ خ; mīm sākinah: shafawi before م, ikhfa shafawi before ب); profile additions: Abu Ja'far adds خ/غ to ikhfa (exceptions); Khalaf swaps و/ي to no-ghunnah. `ghunnah_tafkheem` before ص ض ط ق ظ per Hafs classifier semantics; ensure full packs match expected tests; negatives no ikhfa before خ/غ for non-Abu Ja'far; no no-ghunnah before و/ي for non-Khalaf.
- Qalqalah shared all 20; no qalqalah on sākin except ق ط ب ج د in primary; kubrā secondary; no riwayah difference.
- `lam_shamsiyyah` shared; `hamzat_wasl` shared; `silent` shared; `qalqalah`/`hamzat_wasl` trigger filters.
- Qalqalah baseline tests (Hafs regression); non-Hafs cross check on representative corpus.

### 3.8 Imala / taqlil (all 20) — carrier rule, hints, profiles, conflicts

- **Carrier rule (extended layout):** `imala`/`taqlil` flag sits on the long-ā carrier (the `ى`/`ا`/`ٰ` that realizes the long vowel; for words with rasm `ى` use `ى`, else `ا`, else `ٰ` e.g., Warsh `مُجْرِيٰهَا` carrier `ٰ`/`ى` per normalized text — freeze exact carrier index computed by build hints/rule; tests locate carrier via word-role + "long-ā carrier letter" helper, not fixed global index). Hafs legacy `imala` on ر of 11:41 unchanged. Never both `imala` and `taqlil` on same carrier. Metadata: `imala_kind` `"kubra"` for `imala`, `"sughra"` for `taqlil`; add `r_imala=True` when classical imala includes rāʾ (11:41, 67:3, etc.) and `carrier=True`.
- **Full packs:** hints from raw markers are authoritative:
  - Warsh: 065C hints → `taqlil` (e.g., 11:41, 17:72, 33:53 `إِنٜيٰهُ`, 10:1 rā, 19:1 hā+yā, 20:1 hā, muqattaat). Warsh 2:2 `هُدًى` unmarked → profile lexical list gives `taqlil`; Warsh profile `taqlil_word_rules`: final-alif/dhawat-ya list from archive (`هدى, الهوى, الدنيا, موسى, عيسى, يحيى, بلى, الهدى, الأولى, القرى, النصارى, يتامى, سوى, أعمى`, plus `الكافرين` 2:24, etc.), applied only to Warsh when no higher hint and word matches skeleton; `taqlil` carrier; Warsh 17:72 optional fatḥ face metadata; avoid 111:3 conflict (raw explicit: Warsh `سَيَصْلَىٰ` no taqlil? earlier raw Warsh 111:3 not probed; profile exception list; if raw marker absent, do not apply list to 111:3; document conflict).
  - Qalun: raw markers (e.g., 9:109 `هار` if marked; 19:1 no marker fatḥ per Q2); profile fallback `هار` imala, `التوراة/كهيعص` optional faces metadata; 11:41 fatḥ; 17:72 fatḥ.
  - Bazzi/Qunbul: no hints → fatḥ; profile no imala; negatives 17:72/114:1/11:41/19:1/10:1/67:3.
  - Duri Abu Amr: 06EA hints → `imala` (114:1 الناس; 11:41; 7:44 النار; 2:24 للكافرين; 17:72 أعمى live data; 10:1 الر; 19:1 هاء; 20:1; 9:109 هار; etc.); raw authoritative; `imala_kind="kubra"`; fallback profile words (الناس, النار, للكافرين, هار, مجراها, الر...) if unmarked; Susi: 065C/06EA hints → `taqlil` (11:41, 17:72, 10:1, 19:1 hā, 20:1 hā, 79:41 etc.); raw Susi 114:1 no marker → fatḥ (negative! Duri only imala); research M9: Susi conflict 11:41: base flag `taqlil` per raw 065C, metadata conflict + optional face `imala` (Q2); tests assert Susi not fatḥ but base is taqlil; record adjustment. Susi 17:72 raw 065C → taqlil (live data adjustment vs research C6 which only listed Shu'bah/Hamza/Kisa'i/Khalaf/Warsh; record Duri imala/Susi taqlil at 17:72).
  - Shubah: 065C hints → `imala` (17:72, 83:14, 10:1, 19:1 hā+yā, 20:1 ṭā+hā, 36:1 yā, 9:109 هار, 12:11? no); raw markers + profile fallback for 10:1/19:1/20:1/36:1 if unmarked; 11:41 raw no marker → fatḥ (research M9 says Shubah fatḥ 11:41; note Shu'bah imala specific words; okay).
  - Duri/Susi 11:41 conflict recorded; Susi base taqlil; Duri base imala; Warsh base taqlil; Qalun/Bazzi/Qunbul/Hisham/Shubah? Shubah 11:41 fatḥ; Abu Ja'far/Ya'qub fatḥ; Hamza/Kisa'i/Khalaf imala (overlays profile).
- **Overlay profiles lexical rules (base face; optional faces where khulf):**
  - Hisham: 33:53 `إِنَاهُ` imala on alif; 10:1 `الر` rā imala; 19:1 `كهيعص` yā imala; 75:27 ishmam qaf (not imala); 11:41/17:72 fatḥ; 67:3 fatḥ; 9:109 `هار` khulf optional; 33:53 `إِنَاهُ` carrier; muqattaat table.
  - Ibn Dhakwan: 10:1 rā imala; 19:1 yā imala; 10:13/10:47 `جَاءَ...` alif imala (medium; profile lexical); 9:109 `هار` khulf (medium); 11:41/17:72/33:53 fatḥ; 67:3 fatḥ.
  - Hamza both (Khalaf an Hamza, Khallad): `imala_kind="kubra"`: 11:41 carrier (r_imala True), 17:72, 83:14, 33:53, 10:1 rā, 19:1 yā, 20:1 ṭā+hā, 36:1 yā, 67:3 rā/alif; profile lexical categories: dhawat al-ya/final alif list, `رأى/رأا`, `التوراة`, `ران`, `شاء/جاء` (ʿayn), alif between rāʾs, muqattaat; implement core fixtures + category word lists from research/eshiya; full exhaustive list deferred/limitations; no taqlil; 9:109 `هار` fatḥ; 2:24/7:44 fatḥ (Hamza not in imala group for 2:24 per research? M24 only Duri/Susi/Ruways/Duri Kisai; Hamza fatḥ; yes).
  - Kisa'i both (Abu al-Harith, Duri Kisai): same core imala categories as Hamza (11:41,17:72,83:14,33:53,10:1,19:1,20:1,36:1,67:3); profile lists (خطايا, رؤيا, التوراة, هار, البوار, القهار, alif between rāʾs); **Duri Kisai only** `final_kasra_ra` rule (alif/ى before final kasra rāʾ: 2:24 `لِلْكَافِرِينَ`, 2:34, 7:44 `ٱلنَّار`, `ٱلْجَار` Nisa, `جَبَّارِينَ`; `imala` carrier; Abu al-Harith fatḥ in these; 9:109 `هار` both Kisa'i imala per §2.8.2 (record conflict/verify; Duri-only rule also flags if matches `هار`? implement `هار` both explicitly first; tests per M24 expect Duri only on 2:24/7:44/9:109? adjust contract: 2:24/2:34/7:44 Duri only; 9:109 both Kisa'i; document); 7:44 `نَعِمْ` (farsh); 2:6/41:44 taḥqīq; negative Abu Harith 2:24 fatḥ; Duri no lām→dhāl idgham.
  - Abu Ja'far both: no imala/taqlil; fatḥ 11:41/17:72/114:1/19:1/20:1/10:1/36:1 (sakt+fatḥ); negative.
  - Ya'qub (Ruways/Rawh): fatḥ 11:41/17:72/114:1/10:1/19:1/20:1; 2:24 `للكافرين` Ruways imala (Medium verify; profile `Ruways` lexical rule; Rawh fatḥ; optional face? record confidence medium; test may accept base imala for Ruways; negatives Rawh); 83:14 fatḥ (with idgham); no taqlil.
  - Khalaf al-Ashir (Ishaq/Idris): core imala like Hamza/Kisa'i (11:41,17:72,83:14,10:1,19:1,20:1,36:1,33:53,67:3); profile categories/exceptions (لدى/إلى/حتى/على/ما زكى fatḥ etc.); `imala_kind="kubra"`; Ishaq/Idris same imala base; no taqlil.
  - Muqattaat imala core table (Medium/High; implement core per research §2.2.6; full table verify-from-data/deferred):
    - 10:1 `الر`: imala rā for Hamza both, Kisa'i both, Khalaf al-Ashir both, Shubah (full), Ibn Amir both (Hisham/Ibn Dhakwan overlay), Abu Amr both (Duri/Susi full hints); Warsh taqlil (full); fatḥ Hafs/Qalun/Bazzi/Qunbul/Ya'qub/Abu Ja'far (sakt+fatḥ). Full packs raw hints authoritative (Duri 10:1 `الٓر۪`; Shubah `الٓرٜ`; Warsh `أَلَٓرٜ`?; Susi `الٓرٜ`); overlay profiles apply table to muqattaat letters; Shubah/Qalun/etc. full fallback profile from hints.
    - 19:1 `كهيعص`: Duri/Susi imala hā; Kisa'i both & Shubah imala hā+yā; Hamza both/Khalaf al-Ashir both/Ibn Amir both imala yā; Warsh taqlil hā+yā; Hafs/Qalun/Bazzi/Qunbul/Ya'qub fatḥ; Abu Ja'far sakt fatḥ; full raw markers authoritative (Shubah `كٓهٜيٜ`, Duri `كٓه۪ي...`, Susi `كٓهٜي...`, Warsh `كٓهٜيٜ`, Qalun none); overlays profiles.
    - 20:1 `طه`: Abu Ja'far sakt fatḥ; Hamza/Kisa'i/Khalaf al-Ashir/Shubah imala ṭā+hā; Susi/Duri/Warsh imala hā only + fatḥ ṭā; others fatḥ. Raw markers authoritative (Shubah `طٜهٜ`, Duri `طه۪` hā?, Susi `طهٜ`, Warsh `طَهٜ` hā; Qalun none).
    - 36:1 `يس`: Abu Ja'far sakt; Hamza/Kisa'i/Khalaf al-Ashir/Shubah/Rawh imala yā + idgham sīn in wāw; Ruways imala? Research M12 says Rawh imala yā + idgham in wāw; Ruways? table §2.2.6 says Shubah/Rawh imala yā; Ruways fatḥ? earlier research M25? Let's follow §2.2.6: "36:1 يس: ... Hamza both/Kisa'i both/Khalaf al-Ashir both/Shubah/Rawh imala yā + idgham sīn in wāw; Ruways fatḥ + idgham sīn; Ibn Amir both fatḥ + idgham sīn; Warsh fatḥ + idgham sīn; Hafs/Qalun/Susi/Duri fatḥ + iẓhār sīn; Bazzi/Qunbul القران deletion." Raw Shubah `يٜسٓ`; others no imala marker; profile table for overlays; Medium.
    - Muqattaat lengths: no per-riwayah table; `madd_6` for all non-Hafs; Hafs حيطهر not applied; deferred.
- **Specific word table (used by tests, all 20):**
  - 11:41 `مَجْرَىٰهَا`: Hafs legacy imala on ر; Warsh taqlil carrier; Hamza/Kisa'i/Khalaf al-Ashir imala carrier; Duri imala carrier; Susi base taqlil carrier (conflict); Qalun/Bazzi/Qunbul/Shubah/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub fatḥ. (Shubah full raw no marker; overlay profiles as listed.)
  - 17:72 `أَعْمَىٰ`: Shu'bah imala (raw hint), Duri imala (raw), Susi taqlil (raw; live adjustment), Warsh taqlil, Hamza/Kisa'i/Khalaf imala; Qalun/Bazzi/Qunbul/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub/Hafs fatḥ.
  - 114:1 `ٱلنَّاسِ`: Duri imala only; Susi fatḥ; all others fatḥ (Warsh raw no marker).
  - 83:14 `رَانَ`: imala for Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both (7); fatḥ for Warsh/Qalun/Duri/Susi/Hafs/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub; idgham all 19 non-Hafs.
  - 33:53 `إِنَاهُ`: imala for Hamza both, Kisa'i both, Khalaf al-Ashir both, Hisham; Warsh taqlil; fatḥ for Hafs/Qalun/Bazzi/Qunbul/Duri/Susi/Ibn Dhakwan/Shubah/Abu Ja'far/Ya'qub (live raw Duri? raw Duri 33:53 `إِنَىٰهُ` no marker → fatḥ; Warsh marker; good).
  - 2:2 `هُدًى`: Warsh taqlil; all others fatḥ (raw hints; Warsh profile list); 2:24/2:34 `لِلْكَافِرِينَ`: imala Duri Abu Amr, Susi?, Ruways (medium), Duri Kisai; Warsh taqlil; fatḥ others (Hamza, Abu Harith, Hafs, Khalaf, etc.); check raw Duri/Susi markers? not probed; follow Q2/research; tests mark Medium where Q2-only; Susi 2:24 imala? Q2 says imala for Duri, Susi, Ruways, Duri al-Kisa'i (M24); yes set Duri/Susi full via profile fallback `الكافرين` when raw marker? raw Duri 2:24 likely `لِّلْكٰ۪فِرِينَ`? If raw no marker, profile fallback word list `الكافرين` imala for Duri/Susi; add to profile; Susi 11:41 base taqlil conflict but 2:24 imala; okay.
  - 7:44/9:109 `النار`/`هار`: as above; 9:109 `هار` imala for Qalun, Duri Abu Amr, Susi, Ibn Dhakwan (khulf), Shu'bah, Kisa'i both; Warsh taqlil; fatḥ Hafs/Bazzi/Qunbul/Hisham/Hamza/Abu Ja'far/Ya'qub/Khalaf al-Ashir. Implement profile fallback + raw hints; optional faces for Ibn Dhakwan/Hisham? record.
  - 10:1/19:1/20:1/36:1 as above.
- **Data adjustment record:** full-pack raw marker hints override research tables; specifically Susi 11:41 base taqlil (not imala), Susi 17:72 taqlil, Duri 17:72 imala, Qunbul 1:6/1:7 base sīn, Warsh 2:6 base ibdāl, Warsh 68:1 base per raw/optional; all conflicts recorded in profiles/manifest and in the acceptance mapping (§6).

### 3.9 Warsh rāʾ tarqīq and lām taghlīz

- `RiwayahSifatEditor` in `riwayat/sifat.py` implements `apply(embeddings, letters, idx_haraka_start, n_harakat, idx_sifat_start, word_last_indices, wasl_embeddings=None)` same signature as `SifatEditor`; holds base `SifatEditor(haraka_helper, isti_la_letters)` and profile.
- For all non-Hafs: delegate `base.apply(...)` (handles rāʾ standard contextual rules and lām of Allah exactly as Hafs; `ISTI_LA_BIT=3`); then apply profile extras:
  - Warsh `ra_tarqiq`: for each ر with fatha/damma/fathatan/dammatan (moving open/damma; not sākin) in primary/stop vectors:
    - Preceded by (i) immediate kasra (kasra_shadda/kasratan? use base haraka of previous letter; kasra lāzima), OR (ii) sākin ي (yāʾ with sukun/sukun_zero or madd yāʾ; e.g., `خَبِيرًا` has bā kasra before rā? `خَبِيرًا`: khā fatha, bā kasra, yā madd/sakin, rā fathatan → preceded by sākin yāʾ → tarqīq), OR (iii) sākin non-istiʿlā consonant preceded by kasra (e.g., `ذِكْرًا`); and not exception: preceding istiʿlāʾ letter (ص ض ط ظ ق غ? isti_la_letters set from sifat.json; if immediately before rā or before the sākin? classical rule: if preceded by istiʿlāʾ letter), foreign proper names list (`إبراهيم`, `إسماعيل`, `إسحاق`, etc.; profile), repeated rāʾ (`مدرارا`, `فرارا`), disputed words (`ذكرا, سترا, حجرا, امرا, وزرا, صهرا`; preferred tafkhīm), `حيران` (tarqīq); set rā `isti'la` bit 0 for tarqīq, 1 for tafkhīm exceptions.
    - Vectors: Warsh 4:35 local 4:35 `خَبِيرًا` rā bit 0 (Hafs bit 1); 2:124/Warsh local 2:123 `إِبْرَٰهِيمَ` rā bit 1 (exception); 52:37/Warsh local 35 rā bit 0 (and ṣād from raw); negatives Hafs 4:35 bit 1; non-Warsh standard (4:35 bit 1 etc.); stop re-eval via base `_reapply_sifat` using RiwayahSifatEditor (S-06).
  - Warsh `lam_taghliz`: detect ل with fatha/fatha_shadda in same word immediately preceded by ص/ط/ظ whose haraka is fatha/shadda/fatha_shadda/sukun (and preceding letter condition: if ص/ط/ظ preceded by fatha/shadda/sukun? research: preceded by ص/ط/ظ when preceding letter is fatḥa/shadda/sukūn; implement checks: the letter before ل is ص/ط/ظ; its haraka is one of fatha, fatha_shadda, sukun, sukun_zero; and the letter before that (if any) is fatḥa/shadda/sukūn or beginning; not when ص/ط/ظ follows ل; not when ل has kasra/damma/sukun; exceptions profile (`سيصلى` 111:3 conflict, `فصالا/فطالا` disputed deferred)); set `lam_taghliz` flag on ل (engine step 7 or sifat editor? Set flag in engine or editor: engine can detect from parser and set rule flag + metadata; sifat editor sets `isti'la` bit 1 on ل; do both: engine `lam_taghliz` flag; editor bit). Positives Warsh local 2:2 `ٱلصَّلَوٰةَ` lām flag + sifat bit1; Warsh local 2:124 `مُصَلًّى` lām flag + bit1; negative Warsh 108:2 `فَصَلِّ` (lām kasra_shadda) no flag; non-Warsh never flag; Hafs 2:3 lām bit0 no flag.
  - Other profiles: delegate base only; no lam_taghliz; no extra ra; standard contextual rules; Warsh profile owns extras; full packs raw/sifat data already; no Kisa'i/Hamza extra ra tarqīq found.

### 3.10 Idghām, ikhfa, qalqalah shared core summary and negatives

Covered in §3.2 step 5/6/7 and §3.7; engine test matrix must include negative checks: no `madd_badal` outside Warsh; `naql` only Warsh; `hamza_ibdal` only Warsh/Susi full + Abu Ja'far overlays (and curated exceptions); `idghaam_kabeer` only Susi general or Ya'qub whitelist; `silat_mim_jam` never before sākin/ٱ and only profiles; `sakt` bit absent on Hafs legacy and only configured non-Hafs kinds; `sakt` absent four Hafs positions for all non-Hafs; no `idghaam_no_ghunnah` before و/ي except Khalaf; no `ikhfa` before خ/غ except Abu Ja'far; `taqlil` only carriers; `lam_taghliz` only Warsh fatḥa lām; `ha_kinaya_sukun`/`ha_kinaya_damma` only ه and only profiles; `idkhal` only second hamza; `madd_246` only stop; trigger-letter invariants I-08.

### 3.11 Integration with `_embed_segment` and `TajweedEmbedder`

- `TajweedEmbedder.__init__(self, riwayah="hafs", data_dir=None)`:
  - `resolve_riwayah(riwayah)` → canonical; if `"hafs"`: `_init_legacy_hafs(data_dir)` — execute v2.2.1 initialization using `load_hafs_data(data_dir)` (plain if present else gz with sha256; offline; `self._data_dir_override=data_dir`; `self._is_legacy_hafs=True`; no network/subprocess/writes; `_ensure_data_ready` offline no-op/raise). Preserve all legacy objects/attrs: `quran`, `sifat`, `rules`, helpers, `tajweed_rules`, `rule_names` sorted 23, offsets 41/54/57/63, dim 86, `secondary=SecondaryPhonemeEmbedder(...)` unchanged, `sifat_editor=SifatEditor(...)` unchanged. Add additive attrs: `riwayah="hafs"`, `qiraah="asim"`, `riwayah_info`, `layout_version="hafs-legacy-1"`, `madd_policy` (Hafs), `ayah_numbering="hafs"`.
  - Non-Hafs: `_init_riwayah(canonical, data_dir)`: load `profiles.json` + `MANIFEST.json` (validate/cached; `data_dir` override); load `sifat.json`; build same helper objects (`HarakatEmbedder`, `LettersEmbedder`, `SifatEmbedder`), `rule_names=layout.rule_names` fixed order (not sorted), `rule_to_index`, `n_rules=34`, `embedding_dim=97`, offsets 41/54/57/63; construct `RiwayahRuleEngine(profile, layout, ...)`; `RiwayahSifatEditor`; `RiwayahRulesProvider` (duck-compatible with `TajweedRulesEmbedder` for reading attrs/pause helpers; exposes `rule_names`, `n_rules`, `rule_to_index`, `rules_index={}`, `apply_rule_spans_ex` delegate or raise? `_embed_segment` uses `_rule_flags_for_ayah` dispatcher; keep provider for compatibility). Construct `SecondaryPhonemeEmbedder` with extended rule maps + `RiwayahSifatEditor`, wrapped in `RiwayahSecondaryEmbedder`. Store `self._store` (`PackStore` full / `OverlayStore` overlay); `self.quran` as `@property` materializing effective quran dict lazily on first access (and cached; setter for internal init/tests); `self.sifat`, `self.rules` (for non-Hafs maybe `rules = []`? provider; keep `self.tajweed_rules = provider`; `self.rules` could be provider or dummy list; document not legacy Hafs list; existing code only accesses Hafs in legacy tests).
  - Load `sifat` from data root (packaged); `data_dir` override applies to riwayat dir under override (`<data_dir>/riwayat/...`) falling back per-file to packaged `data/riwayat/...`; Hafs path `<data_dir>/quran.json` etc. or `<data_dir>/hafs/*.gz` falling back to packaged. Document search order: override root first; package fallback only when file absent in override.
- `_load_json` for Hafs files: plain path if exists, else gz from `hafs/` with manifest sha check; `_data_dir()` returns override if set else package `data/` (keep signature no args).
- `_rule_flags_for_ayah(sura, ayah, chars, text=None)` dispatcher:
  - Legacy Hafs: existing `self.tajweed_rules.apply_rule_spans_ex(sura, ayah, chars)` returning `(flags, cross_stop, cross_start)`; no extras.
  - Non-Hafs: fetch effective text/hints (pack text/hints + overlay rule_ops) and context prev/next ayah text (`_context_text`), call `self._engine.apply(sura, ayah, text, hints, context)` → `RuleResult`; convert `cross_stop/cross_start` rule names to rule index sets for secondary; return extras (haraka_overrides, stop/start restores, optional_faces, rule_metadata, cross maps).
- `_embed_segment` changes (default path Hafs identical):
  - Add optional params `rule_result: Optional[RuleResult] = None` (or `haraka_overrides`, `optional_faces`, `rule_metadata`, `stop_restore`, `start_restore`) threaded from text_to_embedding.
  - When building each letter vector: letter/haraka/sifat/pause logic unchanged; markers map only applied for legacy Hafs? Non-Hafs text has no markers; keep map harmless (markers absent in normalized/effective text). After vectors built and `sifat_editor.apply(...)` (use `RiwayahSifatEditor` for non-Hafs), apply `haraka_overrides`: for idx,state: set haraka slice to zeros if None else `harakat_vectors[state]`; note target shadda additions encoded as state; apply flags from engine (already in rule_flags; engine flags override/merge with marker flags; for non-Hafs use engine flags directly; ensure `optional_seen` 0). Compute pause slice as existing (non-Hafs effective text no pause glyphs → word boundary pause 1; end ayah pause 5 when add_end_pause; full packs normalized pause glyphs give categories; good).
  - Secondary call: for Hafs use existing `self.secondary.compute(embeddings, filtered_letters, words_idx, cross_stop, cross_start)` unchanged; for non-Hafs call `self.secondary.compute(..., rule_result=rule_result, hints=..., profile=...)` wrapper signature accepting extra kwargs; returns patched stop/start variants.
  - Return `TajweedEmbedding(vectors, words=..., stop_variants=..., start_variants=..., riwayah=self.riwayah, layout_version=self.layout_version, madd_policy=self.madd_policy, optional_faces=..., rule_metadata=...)`; Hafs legacy gets additive `riwayah="hafs"`, layout, madd_policy, empty faces/metadata (list equality unaffected).
  - `text_to_embedding`: replace direct `self.tajweed_rules.apply_rule_spans_ex(...)` calls with `_rule_flags_for_ayah(...)`; for non-Hafs full sura/local ayah indexing uses `self.quran` effective mapping (lazy); `get_text` unchanged logic against effective quran; subtext match path uses full text/engine slice; `count` walks local ayahs; `apply_rules=True` for ayah/sura, false for custom subtext without match; context passed.
  - `get_text`: for Hafs unchanged; for non-Hafs uses `self.quran` effective dict; error messages can mention `text`/`quran`; full surah concatenation sorted numeric; returns stored normalized text (no extra normalization change; `_normalize_text` idempotent).
  - `embedding_to_text`, `encoding_to_string`, `compare`, `score`: unchanged code; extended `rule_names` render automatically (`encoding_to_string` uses `self.rule_names`; extended slices work); Hafs legacy untouched.
  - New methods/properties on embedder: `madd_policy` property/attr, `madd_count`, `available_riwayat` classmethod, `riwayah_info` attr, `riwayah_ayahs_for_hafs`, `hafs_ayahs_for`, `optional_faces(sura, ayah)`.
- **Stop/start restore maps**: engine returns `stop_restore_haraka`/`start_restore_haraka`; pass to `RiwayahSecondaryEmbedder`, which after base `compute` patches variants:
  - For each stop variant word/index in restore map: set haraka slice to restored state; clear corresponding cross flags already cleared by base; ensure for naql acceptors restore `sukun`; idgham kabeer source restore vowel; for added target shadda start variant base drops shadda if first in cross_start (engine adds target first idx to cross_start).
  - `RiwayahSecondaryEmbedder.compute(embeddings, letters, words, cross_stop, cross_start, *, rule_result=None, profile=None, hints=None, sura=None, ayah=None)` returns same tuple; calls `SecondaryPhonemeEmbedder.compute` with extended maps; then patches as §4.
- **Pause slice for overlay/effective text**: Hafs base pause tokens stripped → no RLM/decoration; `_embed_segment` sees spaces and word boundary pause 1; end ayah pause 5; sakt is rule bit not pause code for non-Hafs (except raw full packs where pause glyphs normalized canonical and pause categories apply; e.g., 83:14 full packs may have pause chars? normalized pause map; non-Hafs never pause6 at four places because raw ۜ absent/word-final ۜ only Bazzi/Shubah 69:28 maps pause6? Wait Bazzi/Shubah raw 69:28 `مَالِيَهْۜ` has word-final ۜ; archive pause map standard includes ۜ? For non-Hafs full packs, if 69:28 ۜ remains as pause char category 6, then non-Hafs would have pause6 at 69:28, violating "no sakt/pause6 at four Hafs places" (69:28 isn't one of four; M7 tests 18:1/36:52/75:27/83:14; fine). Could map/remove 69:28 ۜ? Archive normalizer pause map says standard chars keep categories; Bazzi/Shubah 69:28 ۜ is hā al-sakt marker not sakt; not gated; document. For clarity, normalizer may strip word-final ۜ in full packs too and record hint `hā_sakt`? But archive table says pause chars standard keep; don't change unless needed. Hafs legacy frozen. Overlays cleanup strips all ۜ; no pause6.

### 3.12 How M1–M30 vectors are produced (summary; full acceptance table §6)

- **M1**: Warsh 2:9 local 2:8 `ءَامَنُوا۟`: `madd_badal`+`madd_2` on alif after hamza (§3.3; Warsh profile badal; no hint needed); others no badal; 2:185 `ٱلْقُرْءَانُ` Warsh exception no free 4/6 (raw/madd text; profile exception), negative.
- **M2**: 2:13 `كَمَآ ءَامَنَ` `madd_munfasil` on final alif of كما all 20 (§3.3 word boundary hamza; full local mapping; overlays Hafs ref); 2:5 `أُو۟لَـٰٓئِكَ` `madd_muttasil` carrier all 20; policies metadata; stop Warsh 2:12 كما revert (secondary).
- **M3**: silat mim §3.8; full raw Bazzi/Qunbul ۥ+flag/madd; Warsh 2:6 local 2:5 `عَلَيْهِمُۥٓ` flag+madd_munfasil; Qalun local 2:5 flag+optional faces; Abu Ja'far overlays Hafs 1:7/2:6 flag+madd_2; 2:216 none; negatives.
- **M4**: naql §3.5; Warsh 23:1 hints; other full 23:1 raw no naql; stop/start wrapper; 2:14 negative.
- **M5**: ibdal §3.5; Warsh/Susi full raw/hints; Abu Ja'far overlays materialized; 79:41 Warsh raw hamza no ibdal; Susi raw ibdal+taqlil; 7:44 Warsh raw moving + Abu Ja'far materialized moving; negatives.
- **M6**: two-hamza §3.4; adjusted Warsh base ibdāl (2:6 local 2:5; 41:44 local 41:43 word 8) + optional tashil; Hisham base idkhal+optional; Qalun/Duri/Susi/Abu Ja'far tashil+idkhal; Bazzi/Qunbul/Ruways/Ibn Dhakwan tashil (Ibn Dhakwan 41:44 only; 2:6 tahqiq); Hafs/Shubah/Hamza/Kisa'i/Khalaf/Rawh/Shubah tahqiq; 1:1 none; Hafs legacy 41:44 tas_heel unchanged.
- **M7**: four Hafs places §3.2/§3.6; Hafs legacy pause6 + no idgham 83:14; non-Hafs full/overlay no sakt/pause6; 83:14 idgham lām→rā (`idghaam_no_ghunnah` on ل); 75:27 nūn→rā; 36:52 none; 18:1 tanwin→qaf ikhfa; 83:14 imala 7 groups; negatives.
- **M8**: Susi idgham kabeer §3.2 step 6; 1:3→1:4 local count=2 (Hafs ref 1:4 → Susi local 1:3; source local 1:2/1:3→ wait mapping: Susi 1:4 → local 1:3; source Hafs 1:3 → local 1:2; so `text_to_embedding(1, 2, count=2)` local 1:2→1:3; confirm mapping from table); 2:77→local 2:76; 2:2→local 2:1 (merged 2:1+2); source idx flag `idghaam_kabeer`, haraka zero, target unchanged/added shadda; Duri/Hafs negative; stop/start undo (S-03); blockers profile.
- **M9**: imala/taqlil §3.8; all 20 specific table; raw hints authoritative; adjusted Duri/Susi 17:72 and Susi 11:41 base taqlil conflict; negatives 2:2 only Warsh taqlil, 114:1 only Duri imala, etc.
- **M10**: Warsh sifat §3.9; 4:35 rā bit0, 2:124 rā bit1 exception, 2:3 lam_taghliz+bit1, 108:2 no taghliz, 52:37 ṣād (raw) + rā bit0 vs Hafs sīn+bit1; Hamza 52:37 ṣād ishmām/tafkhim per profile; non-Warsh never lam_taghliz.
- **M11**: ha kinaya §3.6; full raw + overlay curated rules; exact groups by word; adjusted Duri/Susi 3:75 raw `هۡ` + `ha_kinaya_sukun`; Hafs 3:75 silah 4-5/25:69 silah 2; negatives 1:1; optional faces.
- **M12**: idgham sets §3.2/§3.7; 3:81 17/20 dhāl→tā (full raw + overlay rule_ops/profile); 68:1 profiles; 67:3 profiles; 36:1 profiles; 2:125 dhāl→jīm (Duri/Susi/Hisham); 83:14 covered M7; negatives.
- **M13**: farsh + numbering §2/§6/mapping table; 1:4 splits; 2:125 splits; ayah totals; helpers; local mapping table; 99:7/8; overlay identity.
- **M14**: Hafs regression §7.
- **M15–M30**: produced by same engine tables/profiles/curated overlays; exact expectations in §6 table; High/core gated; Medium verify-from-data adjusted/recorded; Stretch/Deferred listed.

---

## 4. Secondary waqf / ibtidāʾ (stop/start)

### 4.1 Wrapper design (Hafs untouched)

- Hafs: keep `SecondaryPhonemeEmbedder` call path and constants untouched; existing Hafs tests/golden lock all outputs. `TajweedEmbedder(riwayah="hafs")` continues calling `self.secondary.compute(embeddings, filtered_letters, words_idx, cross_stop, cross_start)` with exact legacy args.
- Non-Hafs: `riwayat/secondary.py::RiwayahSecondaryEmbedder` wraps a `SecondaryPhonemeEmbedder` configured with the extended `rule_to_index`/`rule_names` (and `RiwayahSifatEditor`). Signature:
  `compute(embeddings, letters, words, cross_stop, cross_start, *, rule_result=None, hints=None, profile=None) -> (stop_variants, start_variants)`.
  It:
  1. Calls base `SecondaryPhonemeEmbedder.compute(...)`. Base handles all shared stop/start rules: sukūn ʿāriḍ, madd al-ʿiwaḍ, tāʾ marbūṭa→hāʾ, qalqalah kubrā, madd ʿāriḍ/leen → `madd_246`, hāʾ ṣilah silencing (`ۥ/ۦ` after ه), un-silencing before hamzat waṣl, cross-word rule clearing via `cross_stop`/`cross_start` (generic by rule index; special-cases madd_munfasil→madd_2 and nasal rules → sukun), hamzat-waṣl start vocalization + sākin-hamza ibdāl, cross-start target shadda drop (`if first in cross_start`), sifat re-evaluation via `RiwayahSifatEditor`.
  2. Patches extra stop/start maps from `rule_result`:
     - **Naql (Warsh)**: `rule_result.stop_restore_haraka` acceptor→`"sukun"`; `start_restore_haraka` hamza→hint vowel (`fatha` etc.). For stop variant of acceptor word: clear `naql` on acceptor (engine cross_stop includes) + set haraka restored; clear `silent`? hamza belongs next word, untouched; for start variant of hamza word: clear `naql`/`silent` on hamza + set restored haraka. S-02: stop on `قَدَ` restores د sukūn, naql cleared; start at `أَفْلَحَ` restores أ fatha, clears naql/silent; 6 letters preserved; no naql in stop/start variants.
     - **Idghām kabīr (Susi)**: stop variant of source word: base clears `idghaam_kabeer` via cross_stop; wrapper sets source haraka to `stop_restore_haraka` (from hint/default) if present; start variant of target word: base clears cross_start flags and drops shadda on first letter (engine adds target first idx to cross_start); S-03 across local 1:2→1:3 (`text_to_embedding(1,2,count=2)`); 2:77 `يَعْلَمُ مَا` local 2:76; no `idghaam_kabeer` in stop/start variants; Duri/Hafs never.
     - **Sakt**: `sakin_before_hamza` sakt idx in cross_stop → base clears `sakt` flag; no sakt at stop (S-08); `al`/`shay`/`muqattaat` not cross-cleared; metadata stays if needed.
     - **Silat mīm**: stop on word ending م with `silat_mim_jam` (and/or trailing `ۥ` after م): clear `silat_mim_jam`, `madd_2`, `madd_munfasil` on م; if trailing `ۥ/ۦ` after م present: set haraka None, `silent`=1, clear madd flags; base does hā-silah silencing only for ه. `madd_munfasil` cross_stop on م handled by base reverting to `madd_2`? For silat mīm, wrapper clears all silah madd flags at stop; next word start no madd; S-07. For Qalun base face no madd/silah; optional faces not materialized; stop clears flag? M3/S-07 says stop silences/clears silat_mim_jam for words ending mīm; for Qalun base flag set, stop variant clear flag on م (and metadata), document.
     - **Taqlīl/imala**: never cleared; preserved in stop/start (S-05/S-09); final `ى` taqlil remains; `madd_badal` flag preserved (base may convert co-set madd_2→madd_246); carrier metadata preserved; stop al-ʿiwaḍ base works.
     - **Warsh ra/lam taghliz**: base `_reapply_sifat` invokes `RiwayahSifatEditor` with stop variants (S-06): 4:35 `خَبِيرًا` stop remains tarqīq (bit0); 2:3 lam taghliz/bit1 preserved where lām still fatha; 108:2 no taghliz; waqf-sākin lām taghliz two-face deferred.
     - **Waqf-on-hamza (M27)**: deferred; no stop variants implement naql/ibdal/tashil on hamza; profiles limitations; M27 metadata-only smoke (tests must not hard-gate).
     - **Kisa'i hāʾ al-taʾnīth (S-13) / Ya'qub hāʾ al-sakt (S-11) / Hamza-Khalaf hāʾ al-sakt (S-10/S-15) / Abu Ja'far أبت/رare waqf (S-14)**: Stretch/Deferred (see §4.2); no hard gate; profiles list `deferred_rules`/`limitations`.
     - **Ha kinaya stop**: stop on hā silah silences ۥ/ۦ and hā→sukūn via base; `ha_kinaya_sukun`/`ha_kinaya_damma` flags persist or base changes haraka; hā kasra no silah stop→sukūn ʿāriḍ via base; hā damma (Hamza/Ya'qub) stop→sukūn via base; S-04/S-16.
     - **Two-hamza/idkhal/tasheel**: letter-level flags stay in stop/start (not cross-word); e.g., stop on 2:6 word retains flags; metadata retains.
     - **Overlay start/stop**: effective text has no pause glyphs; base still applies shared stop/start (word boundary pause 1; ayah end 5); cross-word flags from engine; no crashes on overlay words (S-18).
  3. Optionally maintain additive `stop_metadata`/`start_metadata` dicts on `TajweedEmbedding` only if stretch stop rules implemented; MVP can omit (not required by A-series). `TajweedEmbedding` existing variant map keys unchanged.

### 4.2 S-01..S-18 scope

- **Implement (High):** S-01 Warsh 2:13/2:12 stop on `كَمَا` (madd_munfasil→madd_2); S-02 Warsh naql stop/start 23:1; S-03 Susi idgham kabeer stop/start (1:3→1:4 local, 2:77); S-04 stop silences hā silah (2:2/25:69 etc. Bazzi/Qunbul/Warsh/Kisa'i/etc.; Susi idgham cleared; Hafs ṣilah cleared where applicable); S-05 Warsh taqlil 2:2/11:41 preserved at stop; S-06 Warsh rā/lam sifat stop re-eval (4:35, 2:3, 108:2; disputed waqf-sākin lam deferred); S-07 silat mīm stop (1:7/2:6 Bazzi/Qunbul/Abu Ja'far/Warsh/Qalun; optional faces documented; next-word start clears cross munfasil); S-08 Hamza/Khalaf sakt stop/start negative (no sakt in stop variant; four Hafs positions idgham not sakt); S-09 imala/taqlil preserved at stop (17:72, 83:14, 33:53, 11:41; Warsh taqlil; rā imala metadata); S-12 Ya'qub yāʾāt al-zawāʾid 27:36/43:68 at waqf (overlay materialized text preserves yāʾ; Ruways proves yāʾ sākin, Rawh deletes at 43:68; Hafs regression 27:36 preserved; Medium/High — implement fixture stop variant preserves letters); S-16 Hisham/Ibn Dhakwan 3:75/39:7/24:52/7:111 stop silences silah; optional faces metadata; Hisham waqf hamza deferred; S-17 all 20 four positions stop/start: Hafs legacy pause6 stays; non-Hafs no sakt; stop on `بَلْ`/`مَنْ` clears cross-word idgham and restores source haraka/sukūn; no `idghaam_no_ghunnah` in stop variant of first word; S-18 all 20 shared stop/start invariants hold for full packs/overlays (hā silah, silat mīm, madd ʿāriḍ; no crashes).
- **Stretch (implement only if cleanly data-backed; otherwise mark deferred in profiles; never a hard gate):** S-10 Hamza hāʾ al-sakt stop (69:20/25/26 `حِسَابِيهْ`/`كِتَابِيهْ` retained wasl+waqf; other hā sakt deleted wasl/retained waqf; 2:259/6:90; seven al-Haqqa/Qari'a places; Medium); S-11 Ya'qub hāʾ al-sakt stop list (`فِيمَ/عَمَّ/مِمَّ/لِمَ/بِمَ/وَهْوَ/وَهْيَ/عَلَيْهِنَّ/لَدَيَّ/إِلَيَّ/يَا أَسَفَىٰ/يَا حَسْرَتَىٰ/ثُمَّ`, verify exact list; Medium); S-13 Kisa'i hāʾ al-taʾnīth stop imala conditions (15 letters `فجثت زينب لذود شمس`, `أكهر` conditional, exclusions `حق ضغاط عص خظا`; pre-hāʾ imala + metadata `stop_imala_ha_tanith`; Medium); S-14 Abu Ja'far `يَا أَبَتِ`→`أَبَهْ` stop, `عَادًا ٱلْأُولَىٰ`, `ٱللَّائِي`, `رِدْءًا`, `مَحْيَايَ`, `أَيًّا مَّا` (Medium/future); S-15 Khalaf al-Ashir hāʾ al-sakt 2:259/6:90 + seven places (Medium); S-16 Hisham waqf-on-hamza (part of deferred M27). Implementation note: adding hāʾ al-sakt at stop may require extra vector beyond word indices; `stop_variants` map cannot append vectors without breaking indices—so S-11/S-14/S-10/S-15 are not implemented unless a stop-variant metadata/extension is explicitly designed; default is **Deferred/Stretch**, listed in `limitations`/`deferred_rules`; do not claim in `supported_rules`. S-13 can be implemented by flagging pre-hāʿ imala on existing hā/preceding letter in stop variant (no extra vector) if stretch time permits; still not hard-gated.
- **Deferred stop rules (documented in profiles/limitations/README):** full Hamza/Hisham waqf-on-hamza wajh and all associated faces; general rawm/ishmām stop styles (API/vectors); hāʾ al-sakt addition lists (S-10/11/14/15); full Kisa'i hāʾ al-taʾnīth conditions (S-13 stretch subset only); waqf-sākin lām taghlīz two-face; Bazzi/Qunbul stop specifics (`هَيْهَاتَ`, `فِيم/بِم/مِم/عَم/لَم`); Abu Ja'far rare waqf; muqattaat stop/start; basmala juncture modes; full yāʾāt/iḍāfa catalogs; stop interactions with madd counts/rawm; scholarly sign-off.

---

## 5. File-by-file plan

### 5.1 New production modules

| Path | Responsibilities / exact signatures |
|---|---|
| `src/tajweed_embeddings/riwayat/__init__.py` | Re-export registry (`SUPPORTED_RIWAYAT`, `RIWAYAT_REGISTRY`, `QIRAAT_REGISTRY`, `available_riwayat`, `get_riwayah_info`, `resolve_riwayah`, `UnknownRiwayahError`, `AmbiguousRiwayahError`), layout (`LAYOUT_VERSION_LEGACY`, `LAYOUT_VERSION_EXTENDED`, `LAYOUT_LEGACY`, `LAYOUT_EXTENDED`, `layout_for`, `LayoutSpec`), data helpers (`PackStore`, `OverlayStore`, `load_profile`, `load_manifest`). `__all__`. |
| `src/tajweed_embeddings/riwayat/registry.py` | Static metadata: `CANONICAL_ORDER`, `SUPPORTED_RIWAYAT` (20 tuple §1.1 order), `QIRAAT_REGISTRY` (10), `RIWAYAT_REGISTRY` (20 fields §1.2), `_ALIASES`/`_AMBIGUOUS`, normalization `_norm_key`; `resolve_riwayah(name) -> str`; `available_riwayat() -> list[str]`; `UnknownRiwayahError`, `AmbiguousRiwayahError`; static `get_base_info(id)`; pure Python, no I/O. |
| `src/tajweed_embeddings/riwayat/layout.py` | `LEGACY_RULE_NAMES` (23 exact), `NEW_RULE_NAMES` (10), `EXTENDED_RULE_NAMES` (34), `LAYOUT_VERSION_LEGACY/EXTENDED`, frozen `LayoutSpec`, `LEGACY_LAYOUT`, `EXTENDED_LAYOUT`, `legacy_layout()`, `extended_layout()`, `layout_for(riwayah)`. |
| `src/tajweed_embeddings/riwayat/data.py` | `resolve_data_dir(data_dir=None) -> Path`; `load_hafs_data(data_dir=None) -> (quran_dict, rules_list, version)` plain-or-gz with sha256 (`lru_cache` gz/sha); `load_sifat(data_dir=None)`; `load_profiles()/load_profile(id)` cached; `load_manifest()`, `load_sources()`, `validate_manifest(verify_files=True)`; `PackStore(id, data_dir=None)` lazy gz pack loader with `get_ayah_text(sura,ayah)`, `get_hints(sura,ayah)`, `hafs_ayahs(sura,ayah)`, `riwayah_ayahs_for_hafs(sura,hafs_ayah)`, `quran_dict()`, `sura_count/ayah_count`; `OverlayStore(id, hafs_quran, data_dir=None)` loads overlay JSON, validates/applies cleanup + word_ops + delete_tokens, exposes `effective_quran()`, `effective_ayah(sura,ayah)`, `rule_ops(sura,ayah)`, `optional_faces(sura,ayah)`, `hafs_ayahs_for`/`riwayah_ayahs_for_hafs` identity, `coverage`; `get_riwayah_info(id)` merges registry+profile+manifest+coverage; `madd_policy_for(id)`; helper `hafs_ayahs_for(riwayah,sura,ayah)` / `riwayah_ayahs_for_hafs(riwayah,sura,hafs_ayah)` (Hafs/overlay identity). All loaders cached; no writes/network. |
| `src/tajweed_embeddings/riwayat/normalize.py` | Build-time only + tests: `CANONICAL_ALLOWED`; `audit_text(text)`; raw Quranpedia tables §0.2 + additions; `normalize_raw_ayah(riwayah, raw_text, hafs_tokens=None, ...) -> NormalizedAyah(text, hints)`; `normalize_raw_pack(id, raw_json, hafs_quran) -> pack_dict`; `normalize_qd1_text(text)` + `skeleton(text)`; `align_qd1_hafs_text(...)`; `build_overlay(id, qd1_diffs, hafs_quran, profile, curated_ops) -> overlay_dict`; `materialize_overlay_text(id, effective_quran, profile) -> word_ops` helpers; `normalize_two_hamza_raw`; `extract_hints_from_markers`; alignment using `difflib.SequenceMatcher`. |
| `src/tajweed_embeddings/riwayat/engine.py` | `Token`, `TokenStream`, `parse_canonical(...)`; `RuleResult` dataclass (§3.1); `RiwayahRuleEngine(profile, layout, letters, haraka_map, sifat_data, isti_la_letters)` with `apply(sura, ayah, text, hints, context, is_overlay=False) -> RuleResult`; all detectors/algorithms §3; profile helpers; `RiwayahRulesProvider` (duck wrapper exposing rule_names/n_rules/rule_to_index/rules_index/apply_rule_spans_ex). |
| `src/tajweed_embeddings/riwayat/sifat.py` | `RiwayahSifatEditor(base_sifat_editor, haraka_helper, isti_la_letters, profile)`; `apply(...)` same signature; delegates base then Warsh ra tarqiq/lam taghliz (§3.9). |
| `src/tajweed_embeddings/riwayat/secondary.py` | `RiwayahSecondaryEmbedder(base_secondary, profile, rule_result?)`; `compute(...)` signature §4.1; wraps/patch logic; no changes to `secondary_embedder.py`. |

### 5.2 New data files (created by scripts or hand-authored) and scripts

| Path | Contents / behavior |
|---|---|
| `src/tajweed_embeddings/data/hafs/{quran.json.gz,tajweed.rules.json.gz,MANIFEST.json}` | built by `scripts/build_hafs_packs.py`; committed; package-data. |
| `src/tajweed_embeddings/data/riwayat/{MANIFEST.json,NOTICE.md,sources.json,profiles.json,curated_ops.json}` | hand-authored + build-updated manifest/hashes/sources; NOTICE must quote Quranpedia credit/version/link, QD1 CC BY 4.0 + modification statement, KFGQPC/Tanzil notes, legal caveat, no unlicensed repos/API; profiles per §2.5; curated ops per §2.4. |
| `src/tajweed_embeddings/data/riwayat/packs/*.json.gz` (7) | built by `scripts/build_riwayat_packs.py`; committed; package-data. |
| `src/tajweed_embeddings/data/riwayat/overlays/*.json` (12) | built by `scripts/build_riwayat_overlays.py`; committed; package-data. |
| `scripts/capture_hafs_golden.py` | Adapt WIP script (`/tmp/tajweed-10riwayah-wip/capture_hafs_golden.py`) to repo; runs on unmodified Hafs code before refactor; writes `test/golden/hafs_golden.npz` (int8 arrays: primary + stop/start variants for fixture ayat + 33 fixtures; per-surah primary hashes all 114) + `test/golden/hafs_golden.json` (metadata, layout constants, plain data sha256s, npz sha256, fixture words/variant keys); `--update` guard. Must use plain workspace files (verify hashes §0.4). |
| `scripts/build_hafs_packs.py` | compress plain Hafs files into `data/hafs/*.json.gz` deterministic + `MANIFEST.json`; `--check`; validates counts/hashes. |
| `scripts/build_riwayat_packs.py` | `--raw-dir /tmp/tj_probe --out-dir src/tajweed_embeddings/data/riwayat --check [--write-samples]`; verify sources hashes; normalize 7 non-Hafs packs; audit; write packs + update manifest entries; raw samples fixture; no QD1/Q2 required. |
| `scripts/build_riwayat_overlays.py` | `--qd1-dir /tmp/tj_qiraatds --out-dir ... --check [--write-fixtures]`; verify QD1 snapshot hashes; build 12 overlays from Tier B + curated_ops + profile materializers; validate ops/overlap/charset/coverage; update manifest coverage/conflicts; small QD1 sample fixture. |
| `scripts/verify_riwayat_packs.py` | Offline audit (no network): manifest hashes match files; pack schema/counts; canonical charset; hints bounds; overlay op validation/effective text/supported rules/coverage; profiles schema/citations/confidence/madd table; size budget; sources/NOTICE presence; Hafs golden existence; exits non-zero on failure. Callable via subprocess or import in tests. |
| `src/tajweed_embeddings/data/riwayat/curated_ops.json` | curated word_ops/rule_ops/optional_faces with citations/confidence per §2.4; source of truth for curated overlay content. |

### 5.3 Modified production files

| Path | Changes |
|---|---|
| `src/tajweed_embeddings/embedder/embedding.py` | Add optional kwargs `riwayah=None, layout_version=None, madd_policy=None, optional_faces=None, rule_metadata=None` to `TajweedEmbedding.__init__`; attrs with defaults (`"hafs"`/None/`{}`/`{}`/`{}`); `extend_segment` propagates attrs and offsets `optional_faces`/`rule_metadata` keys; list behavior/words/variants unchanged. |
| `src/tajweed_embeddings/embedder/tajweed_embedder.py` | Constructor `riwayah="hafs", data_dir=None`; offline `_ensure_data_ready`; `_load_json` plain-or-gz; `_init_legacy_hafs` / `_init_riwayah`; `_data_dir` override; `quran` property for non-Hafs lazy effective quran (legacy plain dict unchanged); `_rule_flags_for_ayah` dispatcher; `_embed_segment` optional rule_result/haraka overrides/attrs plumbing; `text_to_embedding`/subtext call sites dispatcher; `get_text` uses effective mapping; methods `available_riwayat`, `madd_count`, `riwayah_ayahs_for_hafs`, `hafs_ayahs_for`, `optional_faces`; additive attrs; `riwayah_info`; remove downloads/subprocess from constructor. Keep imports lazy to avoid circulars. |
| `src/tajweed_embeddings/embedder/cli.py` | Add `--riwayah`, `--list-riwayat`; conditional `--sura`; catch `UnknownRiwayahError`/`AmbiguousRiwayahError` → stderr + exit 2; pass `riwayah` to constructor; list format; existing CLI args/tests unchanged. |
| `src/tajweed_embeddings/embedder/__init__.py` | Export `TajweedEmbedder`, `TajweedEmbedding` (maybe keep only these; registry exported at package top). |
| `src/tajweed_embeddings/__init__.py` | Re-export registry/layout/version constants/errors/available/get_riwayah_info/resolve_riwayah per A-13; `__all__` updated; alias version `__version__ = "2.3.0"` optional. |
| `pyproject.toml` | `version = "2.3.0"`; package-data globs §2.1; keep dependencies (`numpy>=1.26`), scripts, packages find. |
| `.gitignore` | Keep existing ignores for plain `quran.json`/`tajweed.rules.json`/`tajweed.rules.version`; verify new `.gz`/`.json`/`.md` under data/hafs & data/riwayat are NOT ignored (add explicit negation only if needed; no rule should ignore them). |
| `test/conftest.py` | Keep `emb` fixture unchanged; add session autouse `_ensure_hafs_plain_data` materializing plain files from `data/hafs/*.json.gz` if missing (writes package data only when missing; existing workspace already has plain files so no-op); add `emb_riwayah` factory fixture. |
| `README.md` | Update title/claims per §6.5: 20 canonical riwayat of 10 qira'at; 8 full + 12 overlay; Hafs legacy unchanged; roster/support table; 86/97 layouts; API/CLI examples (`riwayah=`, `available_riwayat`, `riwayah_info`, `layout_version`, `madd_policy`, `madd_count`, `optional_faces`, `rule_metadata`, mapping helpers, CLI flags); data sources/Quranpedia/QD1/NOTICE/LICENSE; ayah numbering/overlay limitations; conflicts/deferred list; packaging/offline/no bootstrap/mtime; sizes; remove Hafs-only claims; correct data-source claims. |
| `ROADMAP.md` | Correct P2 data-source text (Tanzil has no qiraat; QUL Hafs-only; Quranpedia/KFGQPC full packs; QD1 Tier B overlays); mark packaging/golden/madd-policy done; list remaining deferred (full farsh, waqf-on-hamza, rawm/ishmam, full idgham/imala, full ya'at, scholarly review, upgrade path). |
| `src/tajweed_embeddings/rules_gen/README.md` | One paragraph: rules_gen remains Hafs legacy classifier (`wasl-4`), not used for non-Hafs; non-Hafs engine in `riwayat/`. |

### 5.4 Untouched legacy files (must not change)

`embedder/secondary_embedder.py`, `embedder/sifat_editor.py`, `embedder/harakat_embedder.py`, `embedder/letters_embedder.py`, `embedder/sifat_embedder.py`, `embedder/tajweed_rules_embedder.py`, `rules_gen/tajweed_classifier.py`, `rules_gen/rule_trees/*`, `rules_gen/tree.py`, `util/normalization.py` (unless a strictly additive import-safe helper is essential; prefer not), `util/quran_download.py`, `util/tanzil_to_json.py`, `data/sifat.json`, `LICENSE`, `docs/riwayat/research.md`, `docs/riwayat/archive/*`, all existing test files (except `test/conftest.py` additive fixture), plain gitignored Hafs files (not committed/deleted).

### 5.5 Test files (new; existing tests byte-for-byte unchanged)

| Test module | Coverage |
|---|---|
| `test/test_hafs_golden.py` | Loads golden npz/json; asserts exact int8 primary/stop/start vectors, words, layout constants, data sha256s, per-surah hashes (slow/full); must pass before and after refactor. |
| `test/test_riwayat_registry.py` | A-01..A-05, A-13, A-14: 20 IDs order/aliases/Arabic/errors (Unknown lists 20; plain khalaf Ambiguous; plain duri→duri_abu_amr; duri_kisai distinct; qira'ah IDs ambiguous), registry fields, support levels 8/12, ayah/classical counts/conflicts, riwayah_info keys, metadata/madd policy presence, public exports, honesty. |
| `test/test_riwayat_layout.py` | A-06, A-08, A-10, A-11: layout constants, rule name order exact 23+34, dims 86/97, offsets; `TajweedEmbedding` attrs/extend_segment; madd policy table all 20 and `madd_count` validation; rule_metadata/optional_faces schema; trigger invariants I-06/I-08 structural. |
| `test/test_riwayat_data_integrity.py` | D-01..D-08, D-10..D-11, P-04..P-09: manifest/hashes; offline/read-only/data_dir; full pack counts/key verses/basmala/mapping; Hafs corpus unchanged; overlay validity/effective text/fixture results; numbering helpers; size budget; profiles schema; provenance/citations/NOTICE/sources; conflicts; no raw dumps/thetenqiraaat in repo; scholarly review status field. |
| `test/test_riwayat_normalizer.py` | D-09/D-12/QD1/D-13: raw sample fixture normalizes expected tokens/hints (Qunbul small seen, two-hamza encodings, Warsh naql/ibdal, imala markers, pause maps); canonical charset zero unknowns; QD1 canonicalizer sample fixture + placeholder skip + hash pin; Q2 stats constants if tested. |
| `test/test_riwayat_overlays.py` | D-05/D-11/D-13: all 12 overlay files valid schema; every op target exists; no overlap; effective text key verses (1:4, 2:125, 3:75, 41:44, 52:37, 67:3, 83:14, etc.); marker deletion (no `ۜ/۬/۪/۫/ۣ`/pause tokens); each overlay differs from Hafs on at least one fixture; `farsh_overlay_coverage` honest counts; curated op provenance; optional faces valid; Ishaq/Idris distinction via optional_faces/metadata. |
| `test/test_riwayat_rules_matrix.py` | M1..M30 + 20×20 anti-cosmetic signatures + negatives; word-role locators via mapping helpers; full vs overlay; exact adjusted expectations §6. |
| `test/test_riwayat_invariants.py` | I-01..I-15 over representative corpus for all 20 (surahs 1, 2 sample, 18, 36, 75, 83, 114 + overlay fixture refs); vector shape/one-hot/rules/trigger sets/text round-trip/words/extend/realize/optional faces/numbering/determinism/offline. |
| `test/test_riwayat_secondary.py` | S-01..S-18 implemented High + stretch status; stop/start variants; Hafs legacy unchanged; S-17/S-18 corpus invariants. |
| `test/test_riwayat_profiles_provenance.py` | P-01..P-10: supported_rules citations/confidence; optional faces provenance; schema; conflicts; honesty; fixture provenance table. |
| `test/test_cli_riwayat.py` | A-07, A-16: `--list-riwayat` 20 lines/full vs overlay; `--riwayah warsh --sura 1 --aya 1 --style short`; khalaf_an_hamza works; unknown/ambiguous exit 2 stderr; help documents flags; existing CLI tests unchanged. |
| `test/golden/{hafs_golden.npz,hafs_golden.json}`, `test/fixtures/{riwayat_raw_samples.json,qd1_samples.json,fixture_provenance.json}` | Committed artifacts; provenance/fixture metadata (P-10). |

---

## 6. Acceptance mapping (research A/D/I/M/S/P series)

Status legend: **Implement** = must pass in this pass; **Verify-from-data** = implement using packaged text/QD1/Q2 evidence during build, record exact locator/conflict, adjust only locator or documented data-backed face; **Stretch** = implement only if cleanly data-backed after High gates pass, never hard-gated; **Deferred** = documented in `limitations`/`deferred_rules`/README, not claimed in `supported_rules`.

### 6.1 A-series (API / registry / metadata / layout)

| ID | Status | Contract / adjusted expected |
|---|---|---|
| A-01 | Implement | `TajweedEmbedder()` default: `.riwayah=="hafs"`, `.qiraah=="asim"`, `embedding_dim==86`, `41/13/3/6/23`, exact legacy `rule_names`/`idx_*`, `.layout_version=="hafs-legacy-1"`, madd policy Hafs. |
| A-02 | Implement | All 20 IDs + aliases + Arabic + case/punctuation/diacritic normalization; alias vs canonical identical output; `.riwayah_info` populated; plain `khalaf` → `AmbiguousRiwayahError` listing `khalaf_an_hamza` and qira'ah `khalaf_al_ashir` (`ishaq`/`idris`); plain `duri`→`duri_abu_amr`; `duri_kisai` distinct; qira'ah ID inputs ambiguous listing pair. |
| A-03 | Implement | `riwayah="nope"` → `UnknownRiwayahError(ValueError)` listing all 20 IDs; no unsupported list; ambiguous aliases raise documented error; no silent Hafs fallback. |
| A-04 | Implement | `available_riwayat()` exactly §1.1 order (20); `QIRAAT_REGISTRY` 10 with 2 riwayat each; `RIWAYAT_REGISTRY` 20 fields §1.2 including `support_level` 8 full/12 overlay, `ayah_count`, `classical_ayah_count`, `ayah_count_conflicts`, `numbering_school`, `ayah_numbering`, aliases, tariq. |
| A-05 | Implement | `.riwayah_info` all 20: keys in §1.2/§2.5, `madd_policy`, `supported_rules`, `rule_confidence`, non-empty `citations`, `optional_faces`, `profile_version`, `layout_version`, `text_sha256`/`text_source`, support_level counts, overlay `ayah_numbering=="hafs"` + classical metadata + limitations + `farsh_overlay_coverage`. |
| A-06 | Implement | Layout constants/classes §1.3; legacy 86/23 frozen; extended 97/34 fixed order legacy 23 + 10 + `ha_kinaya_damma`; no reorder within version; `emb.layout_version` per instance; Hafs always legacy. |
| A-07 | Implement | CLI `--list-riwayat` 20 lines (ID, qira'ah, support, ayah count, source), `--riwayah warsh --sura 1 --aya 1 --style short`, `--riwayah khalaf_an_hamza` succeeds; unknown/ambiguous stderr exit 2; existing CLI tests unchanged. |
| A-08 | Implement | Madd policy all 20 keys/values §1.4 table; new values (Hamza 6/6, Kisa'i 4/4, Abu Ja'far 2/4 + silat [2], Ya'qub 2/4, Khalaf 4/4); `madd_count(rule,wajh)` validates; badal `[2,4,6]` Warsh only; Hisham/Ibn Dhakwan medium marked in notes. |
| A-09 | Implement | `optional_faces` embedder/embedding/info; catalog covers list §1.4 (Qalun silat/التوراة/كهيعص; Warsh 2:6/17:72/68:1/ra faces; Hisham 3:75/2:6; Qunbul 1:6/1:7 sīn/ṣād; Khallad; Ruways/Rawh 43:68; Ibn Wardan/Jammaz 24:52/39:7/3:91/4:18; Ishaq/Idris 7:138/8:59/22:39/24:57 + Idris sakt route); every entry has rule/faces/default_face/confidence/source; no optional face mandatory. |
| A-10 | Implement | `TajweedEmbedding` attrs `.riwayah/.layout_version/.madd_policy/.optional_faces/.rule_metadata`; list behavior unchanged; `extend_segment` propagates/offsets; legacy Hafs gets additive attrs. |
| A-11 | Implement | `rule_metadata` per-index keys §1.4: `sakt_kind`, `ishmam_kind`, `ikhfa_target`, `idgham_target`, `ha_kinaya_kind`, `imala_kind/r_imala/carrier`, `idkhal_count`, `two_hamza_face`, `two_word_hamza`, `small_seen`; legacy Hafs compatible/empty. |
| A-12 | Implement | Overlay effective text via cleanup+ops; `get_text`/`text_to_embedding` use it; `ayah_numbering=="hafs"`; mapping helpers identity; classical count/school recorded; no invented maps; `farsh_overlay_coverage` reported. |
| A-13 | Implement | Package exports §1.4 (`SUPPORTED_RIWAYAT`, registries, `available_riwayat`, `get_riwayah_info`, `resolve_riwayah`, errors, layout constants); `__all__`/docs consistent. |
| A-14 | Implement | No `support_level=="full"` without full pack; overlay limitations list deferred items; `supported_rules` only implemented; metadata/docs no "20 full texts"; P-06. |
| A-15 | Implement | Constructing all 20 + embedding sample ayat offline/read-only package dir; no subprocess/writes; deterministic; data_dir override. |
| A-16 | Implement | `--list-riwayat` distinguishes full vs overlay; `--help` documents `--riwayah`; invalid stderr+exit2; `--sura` required unless list. |

### 6.2 D-series (data integrity)

| ID | Status | Contract / adjusted expected |
|---|---|---|
| D-01 | Implement | `data/riwayat/MANIFEST.json` entries 20 (8 full packs incl. Hafs legacy + 12 overlays): id, support_level, source_url, source_version, license, raw_json_sha256 (full), overlay_source, pack_sha256/overlay_sha256, ayah_count, classical_ayah_count, numbering_school, sura_count, normalization_version, rule_profile_version, farsh_overlay_coverage; hashes match files; `data/hafs/MANIFEST.json` matches gz/plain sha/counts/wasl-4. |
| D-02 | Implement | All 20 construct + embed sample ayat with network blocked, package dir read-only, temp read-only `data_dir`; no subprocess/network/writes; plain-vs-gz Hafs loading tested; data_dir override tested. |
| D-03 | Implement | 8 full packs: 114 surahs, counts Hafs/Shubah 6236, Warsh/Qalun 6214, Bazzi/Qunbul 6220, Duri/Susi **6218** observed; contiguous local numbering; non-empty; key verses present; basmala rule recorded (Warsh/Qalun/Duri/Susi omit; Bazzi/Qunbul/Shubah include 1:1; Hafs legacy prefix quirk). |
| D-04 | Implement | Hafs plain `quran.json`/`tajweed.rules.json` content/counts/version `wasl-4` unchanged (hashes §0.4); golden matches; 184 existing tests pass. |
| D-05 | Implement | 12 overlays: every word_op/delete_token/rule_op target exists/in range/old tokens exact; effective text key verses match expected groups; marker deletion (`ۜ/۬/۪/۫/ۣ`/pause tokens absent); each overlay differs from Hafs on ≥1 fixture; overlap/conflict zero. |
| D-06 | Implement | Hafs/overlay identity mapping; full-pack `number_in_hafs` many-to-many contiguous/non-decreasing; per-surah coverage except Duri/Susi 1:1; helpers correct; classical conflicts recorded (6218 vs 6217/6204; Makki 6219 vs 6220; 6226 unverified; Abu Ja'far 6217/6214). |
| D-07 | Implement | New packaged data < 8 MB; total package-data matched files < 25 MB; no per-riwayah 9 MB spans; compressed packs used; measured in test. |
| D-08 | Implement | Every `supported_rules` entry ≥1 citation + confidence; sources.json pins URLs/versions/sha256; NOTICE credits Quranpedia + version + link, QD1 CC BY 4.0 + modification statement, KFGQPC/Tanzil notes; no unlicensed repos/API. |
| D-09 | Implement | Canonical charset audit zero unknown codepoints for 7 raw dumps + QD1 `text_ar` canonicalizer + effective overlays; raw samples fixture committed; key token checks pass. |
| D-10 | Implement | All 20 profiles validate schema §2.5; features reference implemented rules only; overlays declare support_level overlay/ayah_numbering hafs/limitations/deferred/coverage. |
| D-11 | Implement | Each overlay records `farsh_overlay_coverage` (Tier B positions/applied/letter/diacritic/curated/khulf/unmapped/placeholder/skipped) + deferred_rules; no full farsh/usul overclaim; `supported_rules` matches implemented features. |
| D-12 | Implement | Build records Q2 version/hash/stats (2026-12-26, 3,456/111/116,919, missing 95/103/113) in manifest/sources; Q2 not bundled; fixture citations record source/confidence. |
| D-13 | Implement | Effective overlay text after ops satisfies I-07/I-11; replacements canonical; optional faces correspond to real indices; materialized letter changes consistent between get_text and vectors. |

### 6.3 I-series (invariants; representative corpus + full Hafs)

| ID | Status | Contract |
|---|---|---|
| I-01 | Implement | Vector shape `(embedding_dim,)`, float, for all 20. |
| I-02 | Implement | Letter slice exactly one 1.0. |
| I-03 | Implement | Haraka ≤ one-hot {0,1}; zero allowed (silent/ٔ/bare/idgham source). |
| I-04 | Implement | Pause 3 bits 0..7; Hafs legacy unchanged; non-Hafs no pause6 at four places. |
| I-05 | Implement | Sifat 6 bits; contextual isti_la via profile-aware editor; no contradictory decode; Warsh extras. |
| I-06 | Implement | Rules binary; `rule_names` length == n_rules; order stable per layout; rule_to_index consistent. |
| I-07 | Implement (refined) | Vector count == filtered canonical letters of effective/`get_text` text (incl. `ۥ/ۦ` as letters, `ٰ` etc.); no vectors for diacritics/markers/pause; build-time materialized letters ensure match. |
| I-08 | Implement (refined) | Trigger sets hold per §3.10; `madd_2/madd_munfasil` allowed on م with `silat_mim_jam`; `sakt` bit only extended/Hafs pause6; `imala/taqlil` on carriers (Hafs legacy rāʾ exception); `idkhal` on second hamza; no Hafs sakt-on-four for non-Hafs; ikhfa خ/غ only Abu Ja'far; no-ghunnah و/ي only Khalaf; silat only م; naql only Warsh acceptor+hamza; etc. |
| I-09 | Implement | Words contiguous/cover; `word_index_of`, `extend_segment`, `realize` length-preserving; new attr offset correct. |
| I-10 | Implement | Determinism; no network/subprocess/writes runtime/test; two constructions identical. |
| I-11 | Implement (refined) | `strip_marks(normalize(get_text)) == letters(embedding_to_text(vecs))` for effective/text corpus (base letter order; ignore pause spaces/codes; letter identity materialized, no runtime letter overrides); Hafs legacy unchanged. |
| I-12 | Implement | 20×20 pairwise distinct signatures over fixtures (letters/harakat/sifat/flags + madd_policy + optional_faces/metadata + support_level/layout); every non-Hafs differs from Hafs; witness table §6.4; Ishaq/Idris distinguished via optional_faces/metadata (documented Medium distinction; no silent equation). |
| I-13 | Implement | Optional faces valid letter indices/rule names; default face; base vector encodes base face; no khulf mandatory. |
| I-14 | Implement | Numbering/mapping consistency with pack data/manifest; overlay identity; no 0th/empty/out-of-range; local `text_to_embedding(sura,ayah)` valid; Duri/Susi 1:1 unmapped recorded. |
| I-15 | Implement | No invariant depends on audio; optional metadata degrades gracefully; no crash for non-Hafs. |

### 6.4 M-series (rule vectors; High vs Medium split, exact adjusted locators)

Local ayah mapping: use `emb.riwayah_ayahs_for_hafs(sura, hafs_ayah)`; full-pack mapping appendix §A.1; overlays use Hafs refs. All locators are word-role + letter-role, never global indices. Full packs raw text/current data verified probes; any further data mismatch during build: record adjustment with exact sura/ayah/local/word/letter and update fixtures, never silently weaken expectation.

| ID | Status | Adjusted contract / exact expected |
|---|---|---|
| **M1** | Implement (High) | Warsh local `riwayah_ayahs_for_hafs(2,9)` = 2:8 word `ءَامَنُوا۟` letter 2 (alif after initial hamza): `madd_badal` + `madd_2`; policy `[2,4,6]` default 2; all other 19 no `madd_badal`; 1:1 negative; Warsh 2:185 local 2:184 `ٱلْقُرْءَانُ` no free {4,6} exception (Medium exception; raw `ٱلْقُرْءَانُ` no badal flag). |
| **M2** | Implement (High; Hisham/Ibn Dhakwan policy Medium) | 2:13 (Warsh/Qalun/Bazzi/Qunbul/Duri/Susi/Abu? local 2:12; Shubah/Hafs 2:13; overlays Hafs 2:13) word `كَمَآ` final alif `madd_munfasil` all 20; 2:5 (local 2:4 etc.) `أُو۟لَـٰٓئِكَ` carrier `madd_muttasil` all 20; no cross flags; policies §1.4; stop Warsh local 2:12 `كَمَا` reverts munfasil→madd_2 (S-01); negatives 2:5 no munfasil, 2:13 no muttasil, 1:1 none. |
| **M3** | Implement (High) | 1:7 first `عَلَيْهِمْ` (local mapping: Warsh/Qalun/Duri/Susi occurrences in local 1:6 and 1:7; Bazzi/Qunbul/Shubah 1:7; overlays Hafs 1:7): Bazzi/Qunbul full raw `عَلَيۡهِمُۥ` → `silat_mim_jam`+`madd_2`; Abu Ja'far overlays Hafs 1:7 → `silat_mim_jam`+`madd_2`; Qalun raw/no ۥ → `silat_mim_jam` + optional_faces (base sukun/no madd); Warsh none 1:7; Hafs/Shubah/Duri/Susi/Hisham/Ibn Dhakwan/Hamza/Kisa'i/Ya'qub/Khalaf none. 2:6 `عَلَيْهِمْ`: Warsh local 2:5 `عَلَيْهِمُۥٓ` → flag + `madd_munfasil` (6); Bazzi/Qunbul local 2:5 → flag+`madd_2`; Abu Ja'far overlays Hafs 2:6 → flag+`madd_2`; Qalun optional faces; others none. Negative 2:216 `عَلَيْكُمُ ٱلْقِتَالُ` (local helper) none all 20. |
| **M4** | Implement (High) | Warsh 23:1 word `قَدَ` د fatha + `naql`; word `أَفْلَحَ` أ zero + `silent` + `naql`; 6 letters first two words; other 19 no naql; negative Warsh local 2:13 `قَالُوا۟ ءَامَنَّا` no naql; 1:1 no naql; stop/start §4 (S-02). |
| **M5** | Implement (High; 79:41 Susi/7:44 moving Medium verify) | Warsh/Susi local 2:2 (Abu Ja'far overlays Hafs 2:3 materialized `يُومِنُونَ`) letter 2 و: `hamza_ibdal`, haraka `madd`, `madd_2`; other 16 keep hamza no flag. Warsh local 79:40 `ٱلْمَأْوَىٰ` hamza retained/no ibdal (raw exception); Susi local 79:40 `ٱلْمَاو۪ىٰ` normalized `ٱلْمَاوَىٰ` replaced alif has `hamza_ibdal`+madd (raw verify; Medium); Abu Ja'far overlay Hafs 79:41 materialized `ٱلْمَاوَىٰ` + flag; Warsh local 7:43 `مُوَذِّنٌ` (raw `مُوَ۬ذِّنُۢ`) moving ibdal flag/no madd; Abu Ja'far overlay Hafs 7:44 materialized `مُوَذِّنٌ` + flag; Hafs negative 2:3 keeps ؤ. |
| **M6** | Implement (High core; Warsh/Hisham faces Medium/data-adjusted) | 2:6: Qalun (local 2:5), Duri/Susi (local 2:5), Abu Ja'far overlays (Hafs 2:6) `tas_heel`+`idkhal` on second hamza; Bazzi/Qunbul (local 2:5), Ruways (Hafs 2:6) `tas_heel` only; Hisham overlay base `idkhal` only + optional faces {taḥqīq+idkhāl default, tashīl+idkhāl}; **Warsh local 2:5 raw text `ءَآنذَرْتَهُمُۥٓ` = ibdāl base face** (single hamza + alif carrier `hamza_ibdal`+`madd_6`, no `tas_heel`) + optional `tashil` face (data adjustment); taḥqīq no flags: Hafs legacy, Shubah, Ibn Dhakwan, Hamza both, Kisa'i both, Khalaf both, Rawh. 41:44: Hisham overlay curated single hamza `أَعْجَمِىٌّ` no tas_heel; Warsh local 41:43 word 8 raw `ءَآعْجَمِيٌّ` single hamza+carrier `hamza_ibdal`+`madd_6`, no tas_heel; Qalun/Duri/Susi local 41:43 + Abu Ja'far overlay (word_op `ءَأَعْجَمِىٌّ`) `tas_heel`+`idkhal`; Bazzi/Qunbul local 41:43 + Ruways/Ibn Dhakwan overlays `tas_heel` only; Hafs legacy unchanged (tas_heel marker); Shubah/Hamza/Kisa'i/Khalaf/Rawh taḥqīq none. 1:1 none; Hafs 2:6 no tas_heel. |
| **M7** | Implement (High) | Hafs legacy 18:1/36:52/75:27/83:14 pause code 6 on letter before break + no idgham at 83:14 (no sakt bit); all 19 non-Hafs no sakt/pause6 at four places; 83:14 `idghaam_no_ghunnah` on ل of `بَلْ` all 19; 75:27 `idghaam_no_ghunnah` on ن of `مَنْ` all 19; 36:52 no sakt; 18:1 tanwin at ق `ikhfa` for non-Hafs; 83:14 imala alif of `رَانَ` for Shubah, Hamza both, Kisa'i both, Khalaf al-Ashir both (7), fatḥ others incl. Warsh/Qalun/Duri/Susi/Hafs/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub; negatives 2:6/1:1 no sakt; Hafs no idgham 83:14; overlays effective text no `ۜ`/pause tokens. |
| **M8** | Implement (High; blockers Medium) | Susi local 1:2→1:3 (`text_to_embedding(1,2,count=2)`; Hafs ref 1:3→1:4) `idghaam_kabeer` on final م of `ٱلرَّحِيم` haraka zero, target `مَّلِكِ` unchanged/added shadda; Susi local 2:76 `يَعْلَمُ` final م → `idghaam_kabeer` (target `مَّا`), Susi local 2:1 (merged 2:1+2) `فِيهِ هُدًى` hā→hā kabeer; Duri (local 1:2→1:3, 2:76) no flag; Hafs 1:3→1:4, 2:77 no flag; stop/start undo §4 (S-03); blockers profile/deferred; no `idghaam_kabeer` stop/start. |
| **M9** | Implement (High reader split; Susi degree conflict Medium/verify) | 11:41 carrier: Hafs legacy imala on ر unchanged; Warsh taqlil; Hamza/Kisa'i/Khalaf al-Ashir imala; Duri imala; **Susi base taqlil (raw 065C; conflict with Q2 imala recorded + optional imala face)**; Qalun/Bazzi/Qunbul/Shubah/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub fatḥ. 2:2 `هُدًى`: Warsh taqlil (profile list; optional fatḥ face); others fatḥ. 114:1 `ٱلنَّاسِ`: Duri imala (raw 06EA) only; Susi/others fatḥ. 17:72 `أَعْمَىٰ`: Shubah imala (raw), Duri imala (raw), Susi taqlil (raw live adjustment), Warsh taqlil, Hamza/Kisa'i/Khalaf imala; others fatḥ. 83:14 7 imala (above). 33:53 `إِنَاهُ`: Hamza/Kisa'i/Khalaf/Hisham imala; Warsh taqlil; others fatḥ. Qalun `التوراة/كهيعص` metadata optional faces (Medium); muqattaat table §3.8 (Medium/verify). Negative no taqlil Hafs/Abu Ja'far/Ya'qub; 114:1 only Duri. |
| **M10** | Implement (High; exceptions Medium) | Warsh 4:35 `خَبِيرًا` ر bit0 (tarqīq) vs Hafs bit1; Warsh local 2:123 `إِبْرَٰهِيمَ` ر bit1 (exception); Warsh local 2:2 `ٱلصَّلَوٰةَ` lām `lam_taghliz`+bit1; Warsh local 2:124 `مُصَلًّى` lām `lam_taghliz`+bit1; Warsh 108:2 `فَصَلِّ` no taghliz; Warsh local 52:35 `ٱلْمُصَيْطِرُونَ` ṣād (raw) + ر bit0 vs Hafs 52:37 sīn (base) + ر bit1; non-Warsh never `lam_taghliz`; Hamza 52:37 ṣād ishmām (Khalaf) / Khallad optional; 111:3 conflict deferred/exception. |
| **M11** | Implement (High principle; word variants/khulf Medium verify) | 3:75/4:115/25:69/39:7/7:111/24:52 groups per §3.6/Q2/research: Hafs legacy 3:75 kasra+ṣilah 4–5 (madd_munfasil on ۦ) no sukun; 25:69 `فِيهِۦ` silah2; Shu'bah/Duri/Susi/Hamza both/Abu Ja'far both 3:75/4:115 sukun `ha_kinaya_sukun` no ۦ; Qalun/Hisham/Ya'qub both kasra no silah; Kisa'i both/Ibn Dhakwan/Khalaf both kasra+ṣilah 4 (keep ۦ, madd policy); Warsh ṣilah6; Bazzi/Qunbul ṣilah2; 25:69 Hafs/Bazzi/Qunbul silah2 vs all other 17 none (overlays remove ۦ); 39:7/24:52/7:111/20:75/99:7 per §3.6 curated/profile groups; negatives 1:1; Hafs legacy unchanged. |
| **M12** | Implement (High for 3:81/68:1/83:14; Medium/High 67:3/36:1/2:125) | 3:81 `وَأَخَذْتُم`: `idghaam_mutajanisayn` ذ→ت for 17/20 (all except Hafs, Ruways, Bazzi, Qunbul; Bazzi/Qunbul silat mim); 68:1 `ن` idgham ن→و `idghaam_ghunnah` for Shubah, Hisham, Ibn Dhakwan, Kisa'i both, Khalaf al-Ashir both, Ya'qub both; Warsh khulf (base per raw/optional, not hard-gated izhar); Abu Ja'far sakt on ن (muqattaat); izhar Hafs/Hamza both/Qalun/Bazzi/Qunbul/Duri/Susi; 67:3 `هَلْ تَرَىٰ`: idgham ل→ت `idghaam_mutaqaribayn` + imala for Duri/Susi/Hamza both/Kisa'i both; Hisham idgham+fatḥ; Khalaf al-Ashir izhar+imala; Warsh izhar+taqlil; others izhar+fatḥ; 36:1 `يس`: idgham sīn→و `idghaam_mutaqaribayn` for Hamza both/Kisa'i both/Khalaf both/Shubah/Rawh/Ruways/Hisham/Ibn Dhakwan/Warsh; izhar Hafs/Qalun/Susi/Duri; Abu Ja'far sakt; Bazzi/Qunbul `ٱلْقُرَان` deletion; 2:125 `وَإِذْ جَعَلْنَا`: idgham ذ→ج `idghaam_mutaqaribayn` Duri/Susi/Hisham; izhar others; 75:27 nūn→rā `idghaam_no_ghunnah` all 19; 83:14 covered M7. |
| **M13** | Implement (High for 1:4/counts; Medium 2:125 splits/mapping) | 1:4 `مَٰلِكِ`: Asim both, Kisa'i both, Ya'qub both, Khalaf al-Ashir both (8); `مَلِكِ`: Nafi both, Ibn Kathir both, Abu Amr both, Ibn Amir both, Hamza both, Abu Ja'far both (12); full raw verified; overlays auto/curated. 2:125 `وَٱتَّخِذُوا۟`: fatha khā Qalun/Warsh/Hisham/Ibn Dhakwan; kasra other 16; `إِبْرَٰهَامَ` Ibn Amir both only (Hisham base; Ibn Dhakwan khulf optional face); `بَيْتِى` sukun Ibn Dhakwan/etc. per §2.14; overlays effective text. Counts table §1.1/§6.2; helpers; `text_to_embedding(1,4)` works for Hafs/Shubah/overlays; others use helper (e.g., Warsh 1:3); overlays identity. |
| **M14** | Implement (High mandatory) | 184 existing tests pass unchanged; golden arrays/slices/variant counts/per-surah hashes identical; 86/23 sorted names/idx unchanged; `RULES_DATA_VERSION=="wasl-4"`; no Hafs download/subprocess. |
| **M15** | Implement (High; Hisham/Ibn Dhakwan Medium) | Policies §1.4: Hamza 6/6, Kisa'i 4/4, Abu Ja'far 2/4 + silat[2], Ya'qub 2/4, Khalaf 4/4, etc.; 2:13/2:5 carrier flags all 20; `madd_count` valid/invalid; negatives 2:5 not munfasil/2:13 not muttasil; stop Warsh revert. |
| **M16** | Implement (High) | Abu Ja'far overlays: 1:7 first `عَلَيْهِمْ` + 2:6 `عَلَيْهِمْ`: `silat_mim_jam`+`madd_2` on م; 2:216 none; Warsh only 2:6 (6, munfasil); Bazzi/Qunbul same full raw as Abu Ja'far; Qalun opt; others none; 1:1 none. |
| **M17** | Implement (High positive; exceptions Medium) | Abu Ja'far overlays: 10:15 `بِقُرْءَانٍ غَيْرِ` (tanwin before غ), 11:103 `لِمَنْ خَافَ` (n before خ), 20:101 `وِزْرًا خَالِدِينَ`: `ikhfa` on source + metadata `ikhfa_target`; exceptions 4:135,17:51,5:3 no ikhfa (Medium verify); all other 19 no ikhfa before خ/غ (iẓhār). |
| **M18** | Implement (High) | Abu Ja'far overlays 2:1 (basmala-prefixed Hafs base; muqattaat word `الٓمٓ`), 10:1, 19:1, 20:1, 36:1, 68:1: `sakt` on each muqattaat letter + `sakt_kind="muqattaat"`; no sakt at 4 Hafs positions; 83:14/75:27 idgham, 36:52 none, 18:1 ikhfa; Hafs/others no muqattaat sakt; negatives 1:1/2:6. |
| **M19** | Implement (High principle/2:3; Medium 2:14/7:44/exceptions) | Abu Ja'far overlays materialized: 2:3 `يُومِنُونَ`, 2:14 `مُسْتَهْزُونَ` (`hamza_ibdal`+`madd_2`), 7:44 `مُوَذِّنٌ` (moving, no madd); Warsh/Susi full 2:3 same; exceptions 2:33 `أَنْبِئْهُم`, 54:28 `نَبِّئْهُم` keep hamza/khulf optional (Medium verify); Hafs/etc. keep hamza on 2:3; Warsh 79:41 negative exception. |
| **M20** | Implement (High 3:75/4:115; Medium rawi splits/khulf; Verify-from-data) | Abu Ja'far overlays: 3:75/4:115 `ha_kinaya_sukun` (word with `هْ`; 3:75 verify wāw form `يُوَدِّهْ` per QD1/eshiya Medium); 24:52 Ibn Wardan sukun vs Ibn Jammaz silah; 39:7 Ibn Wardan silah vs Ibn Jammaz sukun; 7:111 Ibn Wardan kasra no silah vs Ibn Jammaz kasra+silah; 20:75 both ibdal hamza + kasra+silah2; 25:69 no silah; 2:13 ibdal waw; 2:6/41:44 tashil+idkhal; negatives Hafs 3:75 no sukun, 1:1 none. |
| **M21** | Implement (High Khalaf 2:6/10:51 + Khallad 2:6/10:51; Medium khulf/shay) | Khalaf ʿan Hamza: sakt on م of 2:6 `عَلَيْهِمْ`, م 10:50 `أَرَءَيْتُمْ`, lām of 10:51 `ءَآلْـَٔلْـَٔنَ`/12:51 `ٱلْـَٔانَ` (`sakt_kind="al"`), shay sakt (`sakt_kind="shay"`); Khallad: no sakt 2:6/10:50, sakt al with optional no-sakt face, shay with optional face; both no sakt at 83:14/75:27 (idgham); Hafs pause6 at 83:14/75:27; 1:1 no sakt; negative no madd-letter sakt; 1:7 Khalaf ishmam ṣād, Khallad optional (M30). |
| **M22** | Implement (High) | Khalaf ʿan Hamza: 2:125 `مُصَلًّى وَعَهِدْنَا` tanwin→و, 3:75 `بِقِنطَارٍ يُؤَدِّهِ` tanwin→ي, 41:44, 14:19 `إِن يَشَأْ`: `idghaam_no_ghunnah` on tanwin/nūn source + no `idghaam_ghunnah`; Khallad + other 18 `idghaam_ghunnah`; negatives 2:125 Khalaf no ghunnah, no no-ghunnah before و/ي any other. |
| **M23** | Implement (High core; Susi conflict/muqattaat/full lists Medium) | Tables §3.8: 11:41, 2:2, 114:1, 17:72, 83:14, 33:53, 10:1/19:1/20:1/36:1 muqattaat; carrier rule; adjusted Duri/Susi raw hints (17:72 Duri imala/Susi taqlil; 11:41 Susi taqlil conflict); no taqlil Hafs/Qalun/Bazzi/Qunbul; no imala 114:1 except Duri; 1:1 none. |
| **M24** | Implement (High main; hā tanith/khulf Medium/stretch) | Kisa'i both: 10:50 `أَرَءَيْتُمْ`→`أَرَيْتُمْ` deletion; 3:75 silah4; **Abu al-Harith** lām→dhāl idgham in `يَفْعَلْ ذَٰلِكَ` phrase (6 places), **Duri Kisai** izhar; **Duri alone** imala 2:24/2:34/7:44 (`للكافرين`/`النار`), Abu Harith fatḥ; 9:109 `هار` both Kisa'i imala (conflict note; verify-from-data); 7:44 `نَعِمْ` both; 52:37 ṣād+tafkhim rā; 67:3 idgham lām→tā + imala; 83:14 idgham+imala; 2:6/41:44 tahqiq; 68:1 idgham; hā tanith stop S-13 stretch; negatives Hafs 10:50, Abu Harith no imala 2:24, Duri no lām→dhāl, non-Kisa'i no 10:50 deletion. |
| **M25** | Implement (High main; khulf/sakt Medium; Verify-from-data) | Ishaq/Idris: 1:4 `مَٰلِكِ`; imala core 11:41/17:72/83:14/33:53/10:1/19:1/20:1/36:1; 52:37 ṣād+tafkhim; 2:6/41:44 tahqiq; 68:1/3:81/83:14 idgham; 67:3 izhar+imala; 3:75/4:115 silah4; 7:111; Ishaq fixed vs Idris khulf at 7:138/8:59/22:39/24:57 via optional_faces + base faces (QD1 primary/khulf; no silent equation); Ishaq/Idris sakt routes optional metadata (Medium/Low, no sakt on 2:6/10:51 default); basmala policy metadata; negatives. |
| **M26** | Implement (High core; Medium 2:24/ha sakt/word idgham/full scope) | Ya'qub Ruways/Rawh: 1:7 Ruways sīn (overlay wop), Rawh ṣād; both `ha_kinaya_damma` on `عَلَيْهِمْ` + broad after-sākin-yāʾ plurals/duals/feminines (1:7, 2:6, 10:9 `يَهْدِيهِمْ`); 2:6 Ruways tashil no idkhal vs Rawh tahqiq; 2:13 Ruways ibdal waw vs Rawh tahqiq; 75:27/2:13 ishmam qāf Ruways only; 3:81 Rawh idgham dhāl→tā vs Ruways izhar; 68:1 idgham both; 83:14 idgham no imala; hā kinaya words 3:75/4:115/39:7/7:111/20:75/24:52; 99:7 silah; 20:75 Ruways kasra no silah; 2:185 `وَلِتُكَمِّلُوا`; 5:53 `وَيَقُولَ`; 90:7 kasra sīn; 25:69 `يُضَعَّف`; 27:36/43:68 yāʾāt prove both (Ruways yāʾ sākin at 43:68, Rawh deletes); 2:24 Ruways imala Medium; ha sakt stop stretch/deferred; word idgham 4:36/27:36 etc. Medium verify; negatives. |
| **M27** | Deferred (no hard gate) | Waqf on hamza (Hamza/Hisham): documented in `limitations`/`deferred_rules`; no stop-variant transformation required; smoke metadata only if implemented; negatives other 18 standard stop; do not claim. |
| **M28** | Implement metadata/API only (no vector gate) | Profile `basmala_policy`/`juncture_mode`: Hamza/Khalaf wasl no basmala + sakt Zahra option; Warsh/Abu Amr/Ibn Amir/Ya'qub three faces; Qalun/Ibn Kathir/Asim/Kisa'i/Abu Ja'far basmala; 8→9 three faces; no single mandatory face where 3 faces; tests metadata/API; no vector gating. |
| **M29** | Implement (High/Medium muqattaat table) | Abu Ja'far sakt M18 + fatḥ rā 10:1/no imala 19:1/20:1/36:1; muqattaat imala core §3.8; Hafs legacy `حيطهر` not applied to non-Hafs; negatives Hafs 10:1/Qalun 10:1/Abu Ja'far no imala muqattaat. |
| **M30** | Implement (High listed; Medium khulf/rare verify) | Farsh batch via Tier B auto overlays + curated ops: 3:91, 4:18, 5:53, 7:138, 8:59, 22:39, 24:57, 33:53 (`إِنَاهُ`/`بُيُوت`/`فَسْئَلُوهُنَّ`), 9:109 (`جُرُف`/`هَار`), 2:184/185, 10:50, 14:19 (rule), 25:69, 90:7, 99:7, 114:1, etc.; every overlay differs from Hafs on ≥1 fixture; optional faces khulf; negatives where specified; per-riwayah witnesses §6.5. |

**High hard-gate deferral statement:** No research High hard gate is silently dropped. M27 (waqf-on-hamza) is explicitly listed deferred/Medium in research §5.5.3 (not High); S-10..S-16 Medium except S-12 (implemented) and S-16 (silah stop implemented, waqf hamza deferred); Kisa'i hā tanith/Ya'qub hā sakt stretch per orchestrator. Full farsh/idgham/imala lists, rawm/ishmam, muqattaat length table, full yāʾāt/iḍāfa, scholarly sign-off remain deferred with limitations; any High core item that live data makes impossible will be escalated with exact locator rather than weakened.

### 6.5 20×20 anti-cosmetic signatures — witnesses

Signature `S(r)` = tuple over M-series fixtures + madd_policy + optional_faces/khulf + support_level + layout_version of letters/harakat/sifat/flags/policy/faces. Assert all 20 pairwise distinct (`len(set)==20`) and every non-Hafs differs from Hafs. Witness differences: hafs baseline (legacy 11:41 marker, 12:11 ishmam, 2:6 tahqiq, 83:14 pause6); shubah 41:44 taḥqīq/83:14 idgham+imala/3:75 sukun/2:185 tukhammil; warsh badal 2:9/naql 23:1/ra 4:35/lam 2:3/2:6 ibdal; qalun 2:6 tashil+idkhal/silat faces/11:41 fatḥ; bazzi 1:7 silat mim + 41:44 tashil no idkhal + 25:69 silah after sakin; qunbul 1:7 sīn (raw small seen) + silat mim + 41:44 tashil; duri_abu_amr 114:1 imala + 3:75 sukun + 41:44 tashil+idkhal + 11:41 imala + 17:72 imala; susi 1:3→1:4 kabeer + 2:3 ibdal + 3:75 sukun + 114:1 fatḥ + 11:41 taqlil; hisham 41:44 single hamza + 1:4 malik + 2:125 ibrahama + 67:3 idgham + 33:53 imala + 75:27 ishmam qaf + 3:75 optional; ibn_dhakwan 1:4 malik + 2:125 ibrahama + بيتى sukun + 3:75 silah4 + 10:13 imala; khalaf_an_hamza 2:6 sakt + 1:7 ishmam + 2:125 no-ghunnah + 52:37 ishmam + 83:14 idgham+imala + 11:41 imala; khallad 2:125 ghunnah vs Khalaf + 2:6 no sakt + 10:51 sakt + 83:14 idgham+imala + optional faces; abu_al_harith 17:72 imala + 3:75 silah4 + 2:85 lam→dhal + 11:41 imala + 2:24 fatḥ; duri_kisai 2:24/7:44 imala + 3:75 silah4 + 10:50 deletion + 2:85 izhar; ibn_wardan 1:7 silat mim + 2:1 sakt + 2:14 ibdal + 10:15 ikhfa + 3:75 sukun + 3:91 + 4:18; ibn_jammaz same family + rawi splits 24:52/39:7/7:111/3:91/4:18; ruways 1:7 sīn + 2:6 tashil no idkhal + 2:13 ibdal + 75:27 ishmam + 43:68 yāʾ + 3:81 izhar + 68:1 idgham + 90:7 kasra; rawh 1:7 ṣād + 2:6 tahqiq + 2:13 tahqiq + 3:81 idgham + 43:68 delete yāʾ + 68:1; ishaq imala/52:37 ṣād/41:44 tahqiq/68:1/3:75 silah4/67:3 izhar+imala/1:4; idris same base + optional khulf faces 7:138/8:59/22:39/24:57 + Idris sakt route metadata (explicitly asserted different face entry; accepted Medium distinction per orchestrator; do not silently equate).

### 6.6 S-series and P-series mapping

| S-ID | Status | Contract |
|---|---|---|
| S-01 | Implement (High) | Warsh 2:13/local 2:12 stop on `كَمَا`: munfasil removed → madd_2; start next restores context if continued. |
| S-02 | Implement (High) | Warsh 23:1 naql stop on `قَدَ`/start `أَفْلَحَ`: clears naql, restores د sukūn/أ fatha; 6 letters. |
| S-03 | Implement (High) | Susi idgham kabeer stop/start (1:3→1:4 local, 2:77): stop clears flag/restores source vowel; start drops target shadda/cross flag; no idgham at stop. |
| S-04 | Implement (High/Medium) | 2:2/25:69 stop: hā silah glyph silenced/cleared; Susi kabeer cleared; Bazzi/Qunbul/Hafs silah flags cleared where applicable. |
| S-05 | Implement (High) | Warsh taqlil 2:2/11:41 preserved at stop; no fatḥ conversion; madd al-ʿiwaḍ interaction. |
| S-06 | Implement (High/Medium) | Warsh 4:35/2:3/108:2 stop sifat re-eval: 4:35 tarqīq; 2:3 taghliz preserved; 108:2 no taghliz; disputed waqf-sākin lām deferred. |
| S-07 | Implement (High) | 1:7/2:6 stop silences/clears silat_mim_jam/madd on م; optional faces documented; next-word start clears cross munfasil. |
| S-08 | Implement (High/Medium) | Hamza/Khalaf sakt stop/start negative: no sakt required at stop; start no source sakt; four Hafs positions idgham not sakt. |
| S-09 | Implement (High/Medium) | Imala/taqlil at stop preserved (17:72/83:14/33:53/11:41); Warsh taqlil; rā imala metadata. |
| S-10 | Stretch/Deferred (Medium) | Hamza hāʾ al-sakt stop additions (69:20/25/26; 2:259; 6:90; seven places); only if cleanly implemented (extra vector design); otherwise limitations. |
| S-11 | Stretch/Deferred (Medium) | Ya'qub hāʾ al-sakt stop list (`عَمَّ` 78:1, `فِيمَ`, `مِمَّ`, `لِمَ/بِمَ`, `وَهْوَ`, `وَهْيَ`, `عَلَيْهِنَّ`, `لَدَيَّ`, `إِلَيَّ`, `يَا أَسَفَىٰ`, `يَا حَسْرَتَىٰ`, `ثُمَّ`, verify exact list); stretch only per orchestrator; not hard gate. |
| S-12 | Implement (Medium/High core) | Ya'qub yāʾāt zawaʾid 27:36 `ءَاتَانِ`/`أَتُمِدُّونَنِ`, 43:68 `يَا عِبَادِ` at waqf: materialized per rawi (Ruways proves yāʾ sākin 43:68; Rawh deletes); stop preserves letters; Hafs 27:36 regression unchanged. |
| S-13 | Stretch (Medium) | Kisa'i hāʾ al-taʾnīth stop imala: conditions 15 letters `فجثت زينب لذود شمس`, `أكهر` conditional, exclusions `حق ضغاط عص خظا`; stop variant pre-hāʾ `imala` + metadata `stop_imala_ha_tanith`; e.g., `رَحْمَة`, `ٱلْمَلَائِكَة` positive; `ٱلصَّلَاة`, `حَقٌّ` negative; implement only if clean; not hard gate. |
| S-14 | Stretch/Deferred (Medium) | Abu Ja'far `يَا أَبَتِ`→`أَبَهْ` (12:4/12:100/19:42/28:26/37:102), `عَادًا ٱلْأُولَىٰ`, `ٱللَّائِي`, `رِدْءًا`, `مَحْيَايَ`, `أَيًّا مَّا`; future/deferred metadata; not hard gate. |
| S-15 | Stretch/Deferred (Medium) | Khalaf al-Ashir hāʾ al-sakt 2:259/6:90 + seven al-Haqqa/Qari'a places; deleted wasl/retained waqf; stretch/deferred. |
| S-16 | Implement silah stop (Medium); Hisham waqf-hamza Deferred | 3:75/39:7/24:52/7:111 stop silences ṣilah; optional faces metadata; no `ha_kinaya_sukun` where not applicable; Hisham waqf-on-hamza deferred/limitations. |
| S-17 | Implement (High) | 75:27/83:14/36:52/18:1 stop: Hafs pause6 stays; non-Hafs no sakt; stop clears cross-word idgham/restores source haraka; no `idghaam_no_ghunnah` in stop variant of first word. |
| S-18 | Implement (High) | All 20 shared stop/start invariants (hā silah/silat mīm/madd ʿāriḍ) hold; Hafs legacy suite unchanged; no crashes on overlay words. |

| P-ID | Status | Contract |
|---|---|---|
| P-01 | Implement | Every `supported_rules` entry has ≥1 citation + confidence in {high,medium,low,deferred}. |
| P-02 | Implement | Hard-gated rules high or verified-medium; low/deferred not in supported_rules as implemented (`implemented:false`/deferred list). |
| P-03 | Implement | Every optional_faces/khulf entry has rule, faces, default_face, confidence, source; no optional face mandatory. |
| P-04 | Implement | JSON-schema validation for 20 profiles; features refer to implemented rule names; overlays have support_level overlay, ayah_numbering hafs, classical count/school, limitations, deferred_rules, farsh_overlay_coverage. |
| P-05 | Implement | MANIFEST/sources cover all 20 URLs/versions/sha256; NOTICE credits Quranpedia + version + link, QD1 CC BY 4.0, KFGQPC/Tanzil; derived/normalized note; no unlicensed data. |
| P-06 | Implement | Metadata/docs no full-text claim for overlays; no unimplemented rule claimed; conflicts present; support summary 8/12; no "20 qira'at". |
| P-07 | Implement | Conflicts recorded §2.5 (Duri/Susi count 6218 vs 6217/6204; Susi 11:41 marker vs qiraat; Qunbul 1:6/1:7 raw sīn vs khulf; Warsh 68:1; Warsh 2:6 raw ibdal vs research; Duri 17:72/Susi 17:72; Duri 39:7; Khallad/Hisham 24:52; Ibn Dhakwan 9:109; Hisham/Ibn Dhakwan 6226; Abu Ja'far 6217/6214; QD1 snapshot missing PROVENANCE; Ruways 2:24; Ishaq/Idris base coincidence). |
| P-08 | Implement | Repo contains no raw dumps, no `thetenqiraaat`, no unlicensed text; only normalized packs/overlays + manifest/NOTICE + small fixtures. |
| P-09 | Implement | `docs/`/manifest has scholarly review field `{status:"not_reviewed", date:"2026-12-31", open_items:[...]}`; no ijāza claim; Medium/Low items listed. |
| P-10 | Implement | Every M-series fixture records sura/ayah/local mapping, word locator, expected, confidence, source in `test/fixtures/fixture_provenance.json` / test parametrization; verify-from-data flagged. |

---

## 7. Hafs backward compatibility

1. **Golden snapshot first:** Before modifying production code, run adapted `scripts/capture_hafs_golden.py` on commit `60e5f10` with workspace plain data; commit `test/golden/hafs_golden.npz` + `.json` and `test/test_hafs_golden.py`; verify it passes on unmodified code. Fixtures: 33 ayat listed in WIP script (incl. 1:1,1:4,1:7,2:2,2:3,2:5,2:6,2:9,2:13,2:14,2:124,2:125,3:75,4:35,11:41,12:11,18:1,23:1,41:44,52:37,83:14,107:4,114:1,2:77,68:1,67:3,108:2,79:41,7:44,25:69,39:7,3:81,17:72) + all-surahashes. Store int8 exact arrays (primary/stop/start), words, variant keys, layout constants, plain data sha256s (§0.4), npz sha256. `--update` guard; never needed after refactor.
2. **Frozen legacy path:** `TajweedEmbedder(riwayah="hafs")` (default) executes v2.2.1 algorithm/data structures: same `TajweedRulesEmbedder`, `SifatEditor`, `SecondaryPhonemeEmbedder`, sorted 23 rule names, dim 86, offsets, Hafs text (Tanzil basmala prefixes/markers), aliases/pause map, existing behavior; additive attrs only (`riwayah="hafs"`, layout, madd_policy, empty optional_faces/rule_metadata). `TajweedEmbedding` list behavior/variants unchanged; extend_segment does not alter existing keys.
3. **Minimal touch points:** `TajweedEmbedder.__init__` (branch/`data_dir`/offline data), `_ensure_data_ready` (offline no-op/raise; no downloads/subprocess/writes), `_load_json` (plain-or-gz), `_data_dir` override, `_embed_segment` optional `rule_result`/haraka overrides/attrs plumbing (default None path identical), `_rule_flags_for_ayah` dispatch at existing call sites, `get_text` via effective mapping (Hafs same dict), CLI flags, `TajweedEmbedding` attrs. **Not modified:** `secondary_embedder.py`, `sifat_editor.py`, `harakat_embedder.py`, `letters_embedder.py`, `sifat_embedder.py`, `tajweed_rules_embedder.py`, all `rules_gen/*`, existing test files (except additive `test/conftest.py`), `sifat.json`, plain generated Hafs files.
4. **Pitfalls/mitigations:**
   - `test_quran_data_rules.py` reads plain `data/tajweed.rules.json` directly → conftest session fixture materializes plain files from gz only if missing; existing workspace untouched.
   - `rule_names` sorted for Hafs; extended layout fixed explicit order and 34th `ha_kinaya_damma`; never sort extended; never add bits to Hafs.
   - `_ensure_data_ready` must not call `mkdir`/write/subprocess/download; `data_dir` read-only test.
   - `SecondaryPhonemeEmbedder` constants/methods untouched; wrapper outside; Hafs secondary call byte-identical; extended rule indices pass through base generic clearing safely.
   - `embedding_to_text`/`encoding_to_string`/`compare`/`score` unchanged; extended dims/rules render via `self.rule_names`; legacy outputs identical.
   - `TajweedEmbedding` attrs additive; `extend_segment` offsets optional_faces/rule_metadata; list equality tests unaffected.
   - Hafs `quran.json` basmala-prefix quirk preserved; overlays inherit it (effective text); full packs use dump basmala behavior.
   - CLI defaults/banner/output/exit codes for existing invocations unchanged; `--sura` still required for normal runs.
   - Package-data globs: ensure `data/hafs/*.json.gz`, `data/riwayat/**` included, plain files excluded; check `git check-ignore`.
   - Constructor timing/read-only: profile/manifest only; lazy pack/overlay.

---

## 8. Developer checklist, tester handoff, risks

### 8.1 Ordered developer increments (each ends with a verifiable test)

1. **Golden capture (Step 0):** write/run `scripts/capture_hafs_golden.py` on unmodified code; add `test_hafs_golden.py`; commit golden; run `pytest test/test_hafs_golden.py` → pass. (Save plain data sha256s §0.4.)
2. **Registry + layout:** create `riwayat/{__init__,registry,layout}.py`; add `test_riwayat_registry.py`, `test_riwayat_layout.py` (A-01..A-06, A-08 partially, A-13 metadata); run without touching `TajweedEmbedder` → pass.
3. **Hafs compressed packs + loaders:** `scripts/build_hafs_packs.py`, `riwayat/data.py` Hafs half, `test/conftest.py` fixture; build `data/hafs/*`; verify manifest; run full existing suite (184) + golden → pass.
4. **Offline constructor/CLI wiring:** modify `tajweed_embedder.py` init/offline/_load_json/_data_dir/data_dir; `cli.py` flags/list; `embedding.py` attrs; non-Hafs may temporarily raise `NotImplementedError` until engine; run existing 184 + golden + CLI tests → pass. No downloads/subprocess.
5. **Normalizer + full packs + profiles/schema:** `riwayat/normalize.py`; `scripts/build_riwayat_packs.py`; `profiles.json` (20), `sources.json`, `NOTICE.md`, `curated_ops.json`; build 7 packs; `verify_riwayat_packs.py` initial; add `test_riwayat_normalizer.py`, `test_riwayat_data_integrity.py` (D-01..D-04 etc.) → pass.
6. **Overlay builder:** `scripts/build_riwayat_overlays.py`; QD1 canonicalizer + alignment + curated merge + materializers; build 12 overlays + manifest coverage; `test_riwayat_overlays.py` (D-05, D-11, D-13) → pass.
7. **Engine + sifat + secondary + embedder wiring:** `riwayat/{engine,sifat,secondary}.py`, `_init_riwayah`, `_rule_flags_for_ayah`, `_embed_segment` hooks; validate one rule family at a time with `test_riwayat_rules_matrix.py` (Warsh/Susi/Shubah → Qalun/Bazzi/Qunbul/Duri → Hisham/Ibn Dhakwan → Hamza/Kisa'i/Abu Ja'far/Ya'qub/Khalaf-Ashir; M1..M30; 20×20) → pass.
8. **Invariants + secondary + madd policy/provenance:** `test_riwayat_invariants.py`, `test_riwayat_secondary.py`, `test_riwayat_profiles_provenance.py`, `test_riwayat_madd_policy` (or folded); measure size/timings; full suite → pass.
9. **Docs:** README/ROADMAP/rules_gen README updates; final `pytest -q`, `python scripts/verify_riwayat_packs.py`, `git status`/size/ignore checks; confirm no raw dumps/plain data committed; Hafs golden pass.
10. **Verification handoff:** full suite, verify script, independent audit rules; freeze.

### 8.2 Tester handoff

**Artifacts:** `docs/riwayat/research.md` (requirements), `docs/riwayat/architecture.md` (contract), `data/riwayat/profiles.json` (citations/confidence/supported_rules/features/optional_faces/limitations), `MANIFEST.json`/`NOTICE.md`/`sources.json`/`curated_ops.json`, overlays, `scripts/verify_riwayat_packs.py`, golden, `test/fixtures/fixture_provenance.json`.

**Commands:**
```bash
# Offline full suite (existing 184 unchanged + new tests)
.venv/bin/python -m pytest -q

# Independent offline data/profile/overlay audit (hashes, counts, charset, fixtures, citations, size)
.venv/bin/python scripts/verify_riwayat_packs.py

# Hafs golden
.venv/bin/python -m pytest test/test_hafs_golden.py -q

# Optional reproducible rebuild checks (network/raw inputs required; /tmp only, never committed)
.venv/bin/python scripts/build_riwayat_packs.py --raw-dir /tmp/tj_probe --check --write-samples
.venv/bin/python scripts/build_riwayat_overlays.py --qd1-dir /tmp/tj_qiraatds --check
.venv/bin/python scripts/build_hafs_packs.py --check
```

**Independent audit rules:**
- Compare every item in §6 statuses; do not re-impose research statements adjusted here with live evidence: Warsh 2:6/41:44 raw base ibdāl (not tashīl), Warsh 68:1 optional/raw face, Qunbul 1:6/1:7 raw sīn base, Susi 11:41 base taqlil (conflict), Susi/Duri 17:72 raw markers, Duri/Susi 3:75 sukun, Duri 6218 observed, Duri/Susi Fatiha 1:7→[6,7] mapping and 1:1 unmapped, Qunbul small-seen `صۜ` handling, QD1 Tier B text_ar noise/curated ops, QD1 snapshot missing PROVENANCE hashes pinned in sources.json, many-to-many `number_in_hafs`, overlay cleanup stripping Hafs markers/pause tokens, no runtime letter overrides (materialized build-time).
- Use `emb.riwayah_ayahs_for_hafs(sura, hafs_ayah)` and word-role locators; never global vector indices for cross-riwayah assertions; use `emb.hafs_ayahs_for` for reverse.
- Gate High + verified Medium only; Medium verify-from-data must be verified in development or moved to deferred with limitations; Low/stretch/deferred not failed. M27/S-10/S-11/S-13/S-14/S-15 stretch/deferred allowed per orchestrator; no High core dropped silently.
- Overlay honesty: `support_level="overlay"`, `ayah_numbering="hafs"`, `limitations`, `deferred_rules`, `farsh_overlay_coverage`, genuine differences from Hafs; no full-text claim; no Shami/Madani/Basri maps invented.
- Ishaq vs Idris: base text may coincide; require optional_faces/khulf metadata for 7:138/8:59/22:39/24:57 + Idris sakt route metadata; flag if silently equated.
- Check supported_rules honesty/citations/confidence; optional faces provenance; conflicts present; no unlicensed content (`thetenqiraaat`, Quran Foundation API, raw dumps); repo size/ignore; Hafs golden/existing 184 unchanged.
- Where a fixture locator differs due orthography/data, verify the word-role locator and expectation still hold; require recorded adjustment (sura/ayah/local/word/letter + evidence) rather than silent fixture weakening.

### 8.3 Top risks & mitigations

| Risk | Mitigation |
|---|---|
| Licensing/redistribution (KFGQPC EULA, Quranpedia credit/version, QD1 CC BY 4.0, repo Waqf non-commercial) | NOTICE/MANIFEST/sources hashes; derived/modified statement; legal-review caveat; data_dir override; no unlicensed repos/API; raw dumps not committed. |
| Wrong/uncertain rule claims (secondary sources, Q2 duplicates, QD1 noise) | Confidence + citations per rule; hint precedence from packaged text; High/verified Medium gates; conflicts recorded; curated ops provenance; scholarly review status not_reviewed. |
| Normalizer glyph ambiguity (two-hamza encodings, small seen, 087x, naql/ibdal hints, QD1 orthography) | Probe-verified exact tables §2.3/§2.4; zero-unknown audit; raw samples + QD1 sample fixtures; build fails on unexpected codepoint/pattern; specific fixture locators. |
| Overlay fidelity seen as fake support | explicit support_level/coverage/limitations/supported_rules; Tier B auto + curated + engine usul; genuine differences; 20×20 signature; no full farsh claim; upgrade path. |
| Ishaq/Idris near-identical base | optional_faces/khulf + sakt metadata + profile hash distinction; explicit test; accepted Medium distinction per orchestrator. |
| Tariq/khulf mixing (Shatibiyyah/Durrah, Azraq, Qalun taḥrīrāt, Idris routes) | pin tariq; base-face policy documented; optional faces with sources; no automatic wajh combination. |
| Hafs regression / layout break | golden first; legacy path untouched; untouched legacy modules/tests; fixed extended order; conftest bootstrap; additive attrs. |
| Ayah numbering/mapping complexity | overlay Hafs identity; full-pack mapping helpers + appendix; classical conflicts recorded; tests use helpers; Duri/Susi 1:1 exception. |
| Test fragility/locators/data contradictions | word-role locators; mapping helpers; verify-from-data adjustments with exact locator; optional faces; no global indices. |
| Performance/size bloat | no per-riwayah spans; hints/overlays compact; lazy loading/caches; size/time tests; bounded invariant corpus. |
| Scope creep (waqf-on-hamza, full farsh/idgham/imala, rawm/ishmam) | explicit MVP/deferred/stretch lists in profiles/README; no claims in supported_rules; phase gates. |
| Public overclaim | §6.5 wording in README/ROADMAP/metadata; A-14/P-06 tests. |
| Build reproducibility missing QD1 PROVENANCE/license file | pin local snapshot hashes + SOURCES_AND_LICENSES text; document missing files; `--qd1-dir` verification; legal review. |

### 8.4 Decisions resolved / orchestrator items

All orchestrator decisions incorporated; no open blockers. Implementation decisions resolved here:
- **Warsh two-hamza base face:** raw KFGQPC text ibdāl (`ءَآ`) is base face at 2:6/41:44; optional tashīl face; M6 adjusted. If independent verification insists tashīl base, change only profile/optional face + fixture expectation (Medium).
- **Susi 11:41 degree:** base taqlil per raw 065C; optional imala face + conflict; not hard-gated degree.
- **Hisham base face:** 2:6 base taḥqīq+idkhāl, optional tashīl+idkhāl; 3:75 base kasra no silah, optional silah4; 41:44 single hamza; all documented.
- **Qunbul 1:6/1:7:** base sīn (raw small seen), optional ṣād; 52:37 base sīn per raw? QD1 says Hisham sīn, Qunbul khulf; raw Qunbul 52:37 `مُصَۜيطِرُون` → sīn base; optional ṣād; M12/20×20 witnesses should use raw-verified.
- **Overlay marker deletion:** pause tokens + inline markers stripped in effective text; explicit delete_tokens recorded; no Hafs marker inheritance; Hafs legacy untouched.
- **Hāʾ kinaya glyphs:** overlay cleanup keeps base hāʾ silah glyphs only where profile reading has silah; curated word_ops/removals per word (25:69 all overlays remove ۦ; 3:75/4:115 etc. per group); mīm silah represented on م vector (no virtual letter); full packs retain raw ۥ/ۦ as letters.
- **Ishaq/Idris:** distinguished via optional_faces/metadata; base text may coincide; no silent equation.
- **Stretch stop rules:** Kisa'i hā tanith/Ya'qub hā sakt/Hamza-Khalaf hā sakt/Abu Ja'far rare waqf default deferred/stretch, never hard gate; S-12 and S-16 silah stop implemented.
- **No raw dumps committed; QD1 raw not committed; rebuild scripts accept external dirs.**

---

## Appendix A — Full-pack local ayah mapping for fixtures

Use `emb.riwayah_ayahs_for_hafs(sura, hafs_ayah)`; table below (Hafs ref → local ayah numbers; overlays = Hafs ref identity; `*` = multiple rows/occurrences; for Warsh/Qalun/Duri/Susi `1:7` maps `[6,7]`; Duri/Susi `1:1` maps `[]`):

| Hafs ref | Warsh | Qalun | Bazzi | Qunbul | Duri | Susi | Shubah |
|---|---|---|---|---|---|---|---|
| 1:4 | 3 | 3 | 4 | 4 | 3 | 3 | 4 |
| 1:7 | [6,7] | [6,7] | 7 | 7 | [6,7] | [6,7] | 7 |
| 2:2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| 2:3 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| 2:6 | 5 | 5 | 5 | 5 | 5 | 5 | 6 |
| 2:9 | 8 | 8 | 8 | 8 | 8 | 8 | 9 |
| 2:13 | 12 | 12 | 12 | 12 | 12 | 12 | 13 |
| 2:125 | 124 | 124 | 124 | 124 | 124 | 124 | 125 |
| 2:185 | 184 | 184 | 184 | 184 | 184 | 184 | 185 |
| 2:216 | 214 | 214 | 214 | 214 | 214 | 214 | 216 |
| 3:75 | 74 | 74 | 74 | 74 | 74 | 74 | 75 |
| 3:81 | 80 | 80 | 80 | 80 | 80 | 80 | 81 |
| 4:35 | 35 | 35 | 35 | 35 | 35 | 35 | 35 |
| 4:115 | 114 | 114 | 114 | 114 | 114 | 114 | 115 |
| 7:44 | 43 | 43 | 43 | 43 | 43 | 43 | 44 |
| 10:15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 |
| 10:50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 |
| 11:41 | 41 | 41 | 41 | 41 | 41 | 41 | 41 |
| 11:103 | 103 | 103 | 103 | 103 | 103 | 103 | 103 |
| 17:72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 |
| 18:1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 23:1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 25:69 | 69 | 69 | 69 | 69 | 69 | 69 | 69 |
| 36:52 | 51 | 51 | 51 | 51 | 51 | 51 | 52 |
| 39:7 | 8 | 8 | 8 | 8 | 8 | 8 | 7 |
| 41:44 | 43 | 43 | 43 | 43 | 43 | 43 | 44 |
| 52:37 | 35 | 35 | 35 | 35 | 35 | 35 | 37 |
| 67:3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| 68:1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 75:27 | 26 | 26 | 26 | 26 | 26 | 26 | 27 |
| 79:41 | 40 | 40 | 40 | 40 | 40 | 40 | 41 |
| 83:14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |
| 90:7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| 99:7 | 8 | 8 | 8 | 8 | 7 | 7 | 7 |
| 99:8 | 9 | 9 | 9 | 9 | 8 | 8 | 8 |
| 114:1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

(All values from probe; use helpers in tests rather than hardcoding where possible. Overlays use Hafs refs identity. Full packs 2:1 merges Hafs 2:1+2 for Warsh/Qalun/Bazzi/Qunbul/Duri/Susi; locate `فِيهِ هُدًى` inside local 2:1; Shubah 2:2 aligned.)

## Appendix B — Minimum curated ops/provenance checklist

`curated_ops.json` must include (with sources/confidence; build validates):
1. All overlays: 25:69 remove Hafs silah `ۦ`; ha kinaya word forms/overrides (3:75, 4:115, 39:7, 24:52, 7:111, 20:75, 99:7, 90:7 `يَرَهُ`, 2:2/25:69) per §3.6/Q2 groups; 41:44 two-hamza word conversion per group; 33:53 `إِنَاهُ` metadata; `بُيُوتَ`/`بِيُوتَ`; 2:184/185; 90:7 kasra sīn; 5:53/25:69 rawi variants; 3:91/4:18; 7:138/8:59/22:39/24:57 Ishaq/Idris; 10:50/33:53 Kisa'i deletions; 43:68/27:36 yāʾāt; 12:11; 2:13 two-word hamza; 9:109; 52:37.
2. Profile/engine fixed rules (can be emitted as overlay rule_ops or profile fixed positions): 68:1 nūn→wāw/sakt; 67:3 lām→tā; 36:1 sīn→wāw; 83:14 lām→rā; 75:27 nūn→rā; 3:81 dhāl→tā; 2:125 dhāl→jīm; 18:1 ikhfa; Four Hafs positions no sakt; 1:7/2:6 silat mim/ha damma; 2:216 negative; Abu al-Harith `يَفْعَلْ ذَٰلِكَ`; Khalaf sakt positions; Abu Ja'far ikhfa خ/غ + exceptions; ishmam qāf/ṣād; muqattaat sakt/imala.
3. Optional faces catalog entries with default/faces/confidence/source for all khulf in §1.4/A-09 and QD1 khulf positions.
4. QD1 auto ops provenance: every auto word_op keeps `source` (`QD1:<id>`), `nashr_ref`, `source_tier`; manifest records applied counts; curated ops override with `origin:"curated"` and citation.

## Appendix C — Data-backed adjustments/conflict register (must appear in manifest/profiles)

- Duri/Susi ayah count 6218 observed vs classical 6217/6204; Duri/Susi 1:1 mapping unmapped; Fatiha 1:7→[6,7] for Warsh/Qalun/Duri/Susi.
- Warsh 2:6 local 2:5 and 41:44 local 41:43 word 8 raw `ءَآ…` = ibdāl base face (single hamza + madd 6), not tashīl; optional tashil face.
- Susi 11:41 raw 065C = taqlil base (conflict Q2 imala); Duri 17:72 raw imala, Susi 17:72 raw taqlil (live data vs research C6).
- Qunbul 1:6/1:7 (and 48 intra-word `صۜ`) raw = sīn base; optional ṣād face; Duri/Susi 2:245/7:69 small seen sīn.
- Warsh 68:1 raw/khulf face conflict; base per normalized raw, optional faces; not hard-gated izhar.
- Duri/Susi 3:75 raw `هۡ` = ha_kinaya_sukun (archive adjustment).
- QD1 `text_ar` noise: 33:53 `بُيُوت`, 90:7 `يَحْسِب`, 1:6/1:7 Khalaf ishmam, 2:13/75:27 ishmam qāf; auto ops only on actual text change; curated fills gaps.
- QD1 snapshot missing `sources/PROVENANCE.json`/separate LICENSE; local hashes pinned; QD1 Tier B is farsh-only, not scholarly verification.
- Hafs base markers/pauses stripped in overlay effective text; intra-word `ۜ` small-seen handling; Hafs legacy frozen.
- Ishaq/Idris base coincidence; distinguish via optional_faces/metadata; no silent equation.
- Susi 79:41 ibdal raw positive (Medium verify); Ruways 2:24 imala Medium; Ibn Dhakwan 9:109 khulf; Duri 39:7 duplicate; Khallad/Hisham 24:52 duplicate; Hisham/Ibn Dhakwan 6226 unverified.
- QD1/Q2/Hafs hashes and counts pinned §0; if live rebuild differs, update sources/manifest after audit and record.

