# Multi-Riwayah Tajweed Support — Research Report for All 20 Canonical Riwayat

- **Repository:** `tajweed-embeddings` (branch `main`, commit `60e5f10`, version 2.2.1)
- **Date:** 2026-12-31
- **Author role:** Research agent (read-only; no production code or tests changed)
- **Scope:** The 20 canonical *riwayat* of the 10 *qira'at* (al-Shatibiyyah + al-Durrah): roster, complete tajweed rule inventory and per-riwayah differences, current implementation gaps, data/source feasibility, acceptance/verification matrix, and recommended implementation scope.
- **Archived inputs:** `docs/riwayat/archive/research-10riwayah.md` (previous 10-riwayah report), `docs/riwayat/archive/architecture-10riwayah.md` (previous architecture and live-data probe). Verified facts from both are reused or corrected below; the archive files are not modified.
- **Local probes:** Quranpedia dumps in `/tmp/tj_probe` (`mushafs-{1,4,5,6,7,8,9,10}.json.gz`, `mushafs-index.json.gz`, `qiraat.json.gz`, `qiraat-index.json.gz`, `manifest.json`, `LICENSE.md`); `mohcineelharras/qiraat-dataset` files downloaded to `/tmp/tj_qiraatds`; `Youssef-osama33/Quran` inspected via GitHub. Nothing was committed outside this file.

> **Epistemic status.** Every claim below carries a confidence label: **High** (multiple agreeing sources or verified in packaged data; safe hard gate), **Medium** (attested in sources or one dataset, but details/khulf/tariq need verification against the classical text/packaged text before a hard assertion), **Low** (single secondary source, OCR/scan, or conflict; document only, do not gate). Where sources conflict, the conflict is recorded instead of being silently resolved. Data from `qiraat.json.gz` is secondary annotation data (a modern compilation), valuable for locating and cross-checking examples but not itself an ijazah; the packaged KFGQPC text is authoritative where it exists. Nothing in this report is invented to fill a gap; unverified areas are listed as deferred.

---

## 0. Executive summary

1. **What "20 rewaya" means.** The 10 canonical *qira'at* each have two canonical *riwayat* (transmitters): **20 riwayat** under al-Shatibiyyah + al-Durrah. Publicly the project should say **"20 riwayat of the 10 qira'at"** — never "20 qira'at." The 10 previously studied riwayat are retained; the 10 added are: `khalaf_an_hamza`, `khallad`, `abu_al_harith`, `duri_kisai`, `ibn_wardan`, `ibn_jammaz`, `ruways`, `rawh`, `ishaq`, `idris`.
2. **Recommended honest support model for all 20:** **8 riwayat with full Uthmani text packs** (`hafs`, `shubah`, `warsh`, `qalun`, `bazzi`, `qunbul`, `duri_abu_amr`, `susi`) **and 12 riwayat with overlay/rule-profile support** (`hisham`, `ibn_dhakwan` + the 10 new riwayat). All 20 are selectable and have real, verified rule profiles and farsh overlays; the 12 are explicitly `support_level="overlay"` (not full independent mushaf text). This is honest, meets the user's "20 rewaya" request in a defensible way, and leaves an upgrade path to full texts if licensed data is obtained (Quran Foundation API / KFGQPC).
3. **Data reality (2026-12-31).** Only **8 of 20** have open full Unicode texts: the Quranpedia/KFGQPC dumps (local probe; 6,214–6,236 ayahs) and mirrors (`qiraat-dataset` Tier A, `open-quran-view`, `quran-json` for 5 non-Hafs). No open full Unicode text was found for **Hisham, Ibn Dhakwan, Hamza's two rawis, Kisa'i's two rawis, Abu Ja'far's two rawis, Ya'qub's two rawis, or Khalaf al-Ashir's two rawis**. However: Quranpedia `qiraat.json.gz` contains **all 20 rawis** across **3,456 ayat / 111 surahs** (missing surahs 95, 103, 113; 116,919 rawi–ayah mentions), and `qiraat-dataset` provides **2,270 farsh positions for all 20 riwayat** + a six-school ayah alignment under **CC BY 4.0** (Tier B; farsh only, not full text). The Quran Foundation Content API v4 Qira'at endpoints list all 10 readers/20 transmitters, but require OAuth scope `qiraat.read`, are production-only, and state no redistribution licence.
4. **Rule diversity is much larger than the first 10 riwayat.** The new 10 add: Hamza's sakt before hamza (Khalaf), waqf on hamza, 6-count madd, extensive imala, rawi-level no-ghunnah idgham (Khalaf), and 3-word hāʾ ḍamma; Kisa'i's extensive imala, imala of hāʾ al-taʾnīth at waqf, and Duri al-Kisa'i's imala before final kasra rāʾ; Abu Ja'far's ikhfāʾ at khāʾ/ghayn, obligatory ṣilat mīm al-jamʿ, general ibdāl of sākin hamza, sakt on muqaṭṭaʿāt, and tashīl+idkhāl; Ya'qub's hāʾ ḍamma after sākin yāʾ, proof of all yāʾāt al-zawāʾid, hāʾ al-sakt at waqf, specific idghāmāt, and ṣirāṭ bil-sīn for Ruways; Khalaf al-Ashir's 4-count madd, Hamza-like imala, no-basmala surah junctures, and Ishaq/Idris differences.
5. **Data-backed corrections to the archived 10-riwayah report/architecture** (details in §2.0.4): Duri ʿan Abi Amr count is 6,218 in the packaged dump (research had 6,217); 3:81 `وَأَخَذْتُمْ` idghām is read by 17 of 20, not Shu'bah alone; 68:1 `ن وَٱلْقَلَمِ` idghām is read by Warsh (khulf), Shu'bah, Hisham, Ibn Dhakwan, Kisa'i (both), Khalaf al-Ashir (both), Ya'qub (both), while Abu Ja'far has sakt; 83:14 `بَلْ رَانَ` has imala for Shu'bah, Hamza (both), Kisa'i (both), Khalaf al-Ashir (both) as well as idghām for all 19 non-Hafs; 11:41 `مَجْرَىٰهَا` has imala for Hamza/Kisa'i/Khalaf al-Ashir too (and both Abu Amr rawis per qiraat data — conflict with the Susi text marker); 17:72 `أَعْمَىٰ` imala is not Shu'bah-only; 41:44 splits much more finely (Hisham single hamza, Warsh single hamza + 6, tashīl+idkhāl vs tashīl vs taḥqīq); Ibn Kathir (Bazzi/Qunbul) connects hāʾ al-kināya after a sākin in 2:2 `فِيهِ هُدًى`; Hafs has 2-count ṣilah (not no-ṣilah) in 25:69 `فِيهِ مُهَانًا`; Hamza also joins surahs without basmala (like Khalaf al-Ashir); 52:37 splits Hafs/Hisham/Qunbul (sīn) vs Warsh (ṣād + tarqīq) vs Hamza (ishmām ṣād zāy); 1:7 Qunbul/Ruways have sīn and Khalaf has ishmām ṣād.
6. **Layout/flag recommendation.** Keep Hafs legacy 86-dim frozen. Use one versioned extended layout for all 19 non-Hafs riwayat: 97 dims = 41 letters + 13 harakāt + 3 pause + 6 ṣifāt + **34 rules** (legacy 23 in exact order + architecture's 10 new names + `ha_kinaya_damma`). Most new-riwayah rules reuse existing/new flags with profile-driven trigger sets and `rule_metadata`:
   - Abu Ja'far ikhfāʾ at khāʾ/ghayn → existing `ikhfa` (trigger set profile-driven);
   - Khalaf's idghām of nūn/tanwīn into wāw/yāʾ without ghunnah → existing `idghaam_no_ghunnah`;
   - sakt kinds (separated sākin, al, shayʾ, muqaṭṭaʿāt, four Hafs places, mīm al-jamʿ) → existing `sakt` + `sakt_kind` metadata;
   - lexical ishmām (qāf in `قِيل`, ṣād before dāl/in `ٱلصِّرَٰط`, 12:11 marker, stop-style) → existing `ishmam` + `ishmam_kind` metadata (fix the legacy marker-attachment semantics in the extended layout only);
   - hāʾ ḍamma in `عَلَيْهِمْ/إِلَيْهِمْ/لَدَيْهِمْ` (Hamza/Ya'qub) → new `ha_kinaya_damma` bit (or haraka override only if the architect prefers zero new bits);
   - waqf-on-hamza variants and Kisa'i hāʾ al-taʾnīth stop-imāla → secondary-variant metadata/flags, deferred.
   Madd counts stay policy metadata (`madd_policy`), not vector bits.
7. **Acceptance in one pass is bounded but real.** The report defines A-, D-, I- and M-series gates (including carry-forward M1–M14 with corrections and new M15–M30 for the new 10), a 20×20 anti-cosmetic differential criterion, secondary waqf/ibtidāʾ tests, and explicit deferred items (full farsh, full Hamza/Hisham waqf-on-hamza wajh, full imala idiom lists, full idghām catalogs/blockers, muqaṭṭaʿāt lengths, rawm/ishmām stop styles, full yāʾāt catalogs, scholarly sign-off).
8. **Main risks:** licensing/redistribution of KFGQPC-derived data and overlays; scholarly correctness of secondary rule claims; overlay fidelity for 12 riwayat; tariq/khulf mixing; layout/backward-compatibility; performance/data-size discipline; and public-claim honesty (overlay is not full text).

---

## 1. Scope resolution & roster

### 1.1 Qira'ah, riwayah, tariq

- A **qira'ah** is the reading of an imam; a **riwayah** is the narration of one transmitter (rawi); a **tariq** is a further transmission path that may add/restrict wajh (e.g., Warsh al-Azraq vs al-Asbahani; Qalun's taḥrīrāt; Hamza's sakt routes).
- **The 20 canonical riwayat** are the two rawis of each of the 10 qira'at accepted via al-Shatibiyyah (7 readers) + al-Durrah (3 readers) [W1, W2, QD1 taxonomy]. Some apps market this as "10 qiraat"; the correct unit in this library is **riwayah**, so "20 rewaya" = **20 canonical riwayat (10 qira'at × 2 rawis)**.
- Public phrasing recommendation: **"Supports all 20 canonical riwayat of the 10 qira'at: 8 with full Uthmani text packs and 12 with rule-profile/farsh-overlay support (overlay is not a complete independent mushaf)."**

### 1.2 Interpretations considered

| Option | Meaning | Data reality | Verdict |
|---|---|---|---|
| A | 20-riwayah registry only (no new work) | 8 full + 12 metadata | Rejected: cosmetic, no new rule coverage |
| B | **8 full texts + 12 overlay/rule-profile riwayat, all 20 selectable** | 8 full dumps; 12 overlays via `qiraat-dataset` Tier B + `qiraat.json` + profiles | **Recommended** |
| C | 20 full independent texts | Only 8 open texts exist; API/proprietary for others | Not feasible offline; upgrade path |
| D | 10 old riwayat + 10 registry-only | Simpler but hides real rule diversity and 12 overlays are feasible | Less honest/complete than B |

### 1.3 Canonical 20-riwayah roster

Canonical IDs preserve the previous 10 IDs and add the 10 new IDs as requested. The Arabic column is a display label; the `qiraat` column uses the qira'ah IDs already fixed in the 10-riwayah contract.

| # | Canonical ID | Qira'ah ID (`qiraah`) | Rawi / display | Arabic | Ayah count (KFGQPC observed / classical) | Numbering school | Tariq detail (Shatibiyyah/Durrah) | New in 20? | Support level (recommended) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `qalun` | `nafi` | Qalun ʿan Nafi | قالون عن نافع | 6,214 | Madani II | Abu Nashit | no | **full** |
| 2 | `warsh` | `nafi` | Warsh ʿan Nafi (Azraq) | ورش عن نافع | 6,214 | Madani II | al-Azraq | no | **full** |
| 3 | `bazzi` | `ibn_kathir` | al-Bazzi ʿan Ibn Kathir | البزي عن ابن كثير | 6,220 KFGQPC print (6,219 Makki classical) | Makki | Abu Rabi'a | no | **full** |
| 4 | `qunbul` | `ibn_kathir` | Qunbul ʿan Ibn Kathir | قنبل عن ابن كثير | 6,220 KFGQPC print (6,219) | Makki | Ibn Mujahid | no | **full** |
| 5 | `duri_abu_amr` | `abu_amr` | al-Duri ʿan Abi Amr | الدوري عن أبي عمرو | **6,218** observed dump (classical Madani I 6,217; Basri 6,204 — conflict recorded) | KFGQPC dump uses Madani-I-like boundaries | Abu al-Za'ra' | no | **full** |
| 6 | `susi` | `abu_amr` | al-Susi ʿan Abi Amr | السوسي عن أبي عمرو | **6,218** observed dump (same conflict) | same | Ibn Jarir | no | **full** |
| 7 | `hisham` | `ibn_amir` | Hisham ʿan Ibn Amir | هشام عن ابن عامر | overlay uses 6,236 numbering; classical Shami 6,226 (unverified mapping) | overlay = Hafs/Kufi; classical Dimashqi | al-Hulwani | no | **overlay** |
| 8 | `ibn_dhakwan` | `ibn_amir` | Ibn Dhakwan ʿan Ibn Amir | ابن ذكوان عن ابن عامر | same as Hisham | same | al-Akhfash | no | **overlay** |
| 9 | `shubah` | `asim` | Shu'bah ʿan ʿAsim | شعبة عن عاصم | 6,236 | Kufi | Yahya ibn Adam | no | **full** |
| 10 | `hafs` (default) | `asim` | Hafs ʿan ʿAsim | حفص عن عاصم | 6,236 | Kufi | ʿUbayd ibn al-Sabbah | no | **full (legacy 86-dim)** |
| 11 | `khalaf_an_hamza` | `hamza` | Khalaf ʿan Hamza | خلف عن حمزة | 6,236 | Kufi | Idris via Khalaf (Shatibiyyah) | **yes** | **overlay** |
| 12 | `khallad` | `hamza` | Khallad ʿan Hamza | خلاد عن حمزة | 6,236 | Kufi | Ibn Shadhan | **yes** | **overlay** |
| 13 | `abu_al_harith` | `kisai` | Abu al-Harith ʿan al-Kisa'i | أبو الحارث عن الكسائي | 6,236 | Kufi | Muhammad ibn Yahya | **yes** | **overlay** |
| 14 | `duri_kisai` | `kisai` | al-Duri ʿan al-Kisa'i | الدوري عن الكسائي | 6,236 | Kufi | Abu ʿUthman al-Darir | **yes** | **overlay** |
| 15 | `ibn_wardan` | `abu_jafar` | Ibn Wardan ʿan Abi Ja'far | ابن وردان عن أبي جعفر | 6,217 Madani I primary (Abu Ja'far personal 6,214 alternate) | Madani I | al-Fadl ibn Shadhan | **yes** | **overlay** |
| 16 | `ibn_jammaz` | `abu_jafar` | Ibn Jammaz ʿan Abi Ja'far | ابن جماز عن أبي جعفر | 6,217 (alt 6,214) | Madani I | al-Hashimi | **yes** | **overlay** |
| 17 | `ruways` | `yaqub` | Ruways ʿan Ya'qub | رويس عن يعقوب | 6,204 | Basri | al-Tammar | **yes** | **overlay** |
| 18 | `rawh` | `yaqub` | Rawh ʿan Ya'qub | روح عن يعقوب | 6,204 | Basri | Ibn Wahb | **yes** | **overlay** |
| 19 | `ishaq` | `khalaf_al_ashir` | Ishaq ʿan Khalaf al-Ashir | إسحاق عن خلف العاشر | 6,236 | Kufi | al-Susanjardi | **yes** | **overlay** |
| 20 | `idris` | `khalaf_al_ashir` | Idris ʿan Khalaf al-Ashir | إدريس عن خلف العاشر | 6,236 | Kufi | al-Mutawwi'i | **yes** | **overlay** |

Sources: pairings/names [W1, W2, QD1 taxonomy]; Quranpedia observed counts and hashes [Q1/architecture §0.1]; classical counts/numbering schools [QD1 taxonomy, qiraat-dataset `verse_numbering_systems.json` / `surah_counts.json`]. Ayah counts for Hisham/Ibn Dhakwan and Abu Ja'far/Ya'qub are **Medium** until a full text or explicit alignment is used; overlay MVP uses Hafs coordinates/numbering for all 12 overlays (see §4/§6). The Duri/Susi count conflict is **High** evidence of discrepancy; do not "correct" the packaged 6,218 back to 6,217.

**Tariq pinning:** default `tariq="shatibiyyah"` for all 20 (al-Shatibiyyah for the seven; al-Durrah for the three), Warsh pinned to **al-Azraq**. The per-riwayah tariq detail above is metadata (from [QD1]); it must not be used to silently mix Ṭayyibah routes. Khulf/optional wajh are exposed as optional faces, not resolved to one face (see §5).

### 1.4 IDs, aliases, disambiguation

Normalization: case-insensitive; strip whitespace, `-`, `_`, `'`, `’`, and Arabic tashkeel for matching; Arabic names map directly; canonical output is always the ASCII ID. Aliases proposed (new rows only; old rows unchanged from the 10-riwayah contract):

| Canonical ID | Accepted aliases (normalized) | Arabic | Disambiguation note |
|---|---|---|---|
| `khalaf_an_hamza` | `khalaf_an_hamza`, `khalaf_hamza`, `khalaf_hamzah`, `khalaf_an_hamzah` | خلف عن حمزة | Plain `khalaf` is ambiguous with the tenth imam; recommend raising an ambiguity error listing both, never silently picking one |
| `khallad` | `khallad`, `khallad_an_hamza`, `khallad_hamza`, `khalad` | خلاد عن حمزة | — |
| `abu_al_harith` | `abu_al_harith`, `abu_harith`, `abualharith`, `abu_al_harith_an_al_kisai`, `abu_harith_an_kisai` | أبو الحارث عن الكسائي | — |
| `duri_kisai` | `duri_kisai`, `duri_al_kisai`, `al_duri_al_kisai`, `duri_an_al_kisai`, `duri_kisai_an_al_kisai` | الدوري عن الكسائي | **Never** alias plain `duri` (kept for `duri_abu_amr`) |
| `ibn_wardan` | `ibn_wardan`, `ibn_wardan_an_abi_jafar`, `ibn_wardan_abi_jafar` | ابن وردان عن أبي جعفر | — |
| `ibn_jammaz` | `ibn_jammaz`, `ibn_jamaz`, `ibn_jammaz_an_abi_jafar`, `ibn_jamaz_abi_jafar` | ابن جماز عن أبي جعفر | — |
| `ruways` | `ruways`, `ruwais`, `ruways_an_yaqub`, `ruways_yaqub` | رويس عن يعقوب | — |
| `rawh` | `rawh`, `rouh`, `rawh_an_yaqub`, `rawh_yaqub` | روح عن يعقوب | — |
| `ishaq` | `ishaq`, `ishaaq`, `ishaq_an_khalaf`, `ishaq_an_khalaf_al_ashir` | إسحاق عن خلف العاشر | — |
| `idris` | `idris`, `idrees`, `idris_an_khalaf`, `idris_an_khalaf_al_ashir` | إدريس عن خلف العاشر | — |

- **Qira'ah IDs/registry:** `nafi`, `ibn_kathir`, `abu_amr`, `ibn_amir`, `asim`, `hamza`, `kisai`, `abu_jafar`, `yaqub`, `khalaf_al_ashir` (10), each with `riwayat: [2 ids]` in canonical order above. Note external datasets use variants (`hamzah`, `al_kisai`, `khalaf_hamzah`); `RD_MAP` in the build/import layer should map them, never leak them into the public API.
- **Errors:** `UnknownRiwayahError(ValueError)` lists all 20 supported IDs; `UnsupportedRiwayahError` is no longer needed for the 10 previously unsupported IDs (they become supported); an ambiguity error (subclass of `ValueError`) for plain `khalaf` is recommended. Default remains `hafs`.

### 1.5 "Full" vs "overlay" honesty

- `full` = packaged normalized Uthmani text (KFGQPC-derived), riwayah-local ayah numbering, runtime rule engine.
- `overlay` = Hafs/Kufi base text (legacy Tanzil) + build-time/curated `word_ops`/`delete_tokens`/`rule_ops` and a profile; vectors align to the **effective** overlay text; `support_level="overlay"` is always exposed; `limitations` lists exactly what is not implemented. Overlay is genuinely different from Hafs (must pass anti-cosmetic tests), but it is **not** a complete independent mushaf text and must not be advertised as such.

---

## 2. Complete tajweed rule inventory & per-20-riwayah difference matrix

### 2.0 Conventions, legend, and corrections

**Short codes used in the master matrix (20 columns):**

`Hf`=hafs, `Sh`=shubah, `Wr`=warsh, `Ql`=qalun, `Bz`=bazzi, `Qn`=qunbul, `Du`=duri_abu_amr, `Su`=susi, `Hi`=hisham, `Dh`=ibn_dhakwan, `Kh`=khalaf_an_hamza, `Kd`=khallad, `AH`=abu_al_harith, `DK`=duri_kisai, `IW`=ibn_wardan, `IJ`=ibn_jammaz, `Rw`=ruways, `Rh`=rawh, `Is`=ishaq, `Id`=idris.

**Notation:** `—` = no difference found from baseline/default (usually Hafs); `≠` = differs (details in subsection); `?` = not substantiated, do not gate; `opt` = optional face/khulf; numbers are madd counts in ḥarakāt as commonly taught on the Shatibiyyah/Durrah route, stored as policy sets/defaults (classical rank terminology sometimes says "3" where modern tables say "4" — see §2.2.3).

**Rules already in Hafs legacy layout (23):** `ghunnah`, `ghunnah_tafkheem`, `hamzat_wasl`, `idghaam_ghunnah`, `idghaam_mutajanisayn`, `idghaam_mutaqaribayn`, `idghaam_no_ghunnah`, `idghaam_shafawi`, `ikhfa`, `ikhfa_shafawi`, `imala`, `iqlab`, `ishmam`, `lam_shamsiyyah`, `madd_2`, `madd_246`, `madd_6`, `madd_munfasil`, `madd_muttasil`, `optional_seen`, `qalqalah`, `silent`, `tas_heel`.

**New rule names proposed in the 20-riwayah extended layout (architecture's 10 + 1):** `madd_badal`, `silat_mim_jam`, `naql`, `hamza_ibdal`, `idghaam_kabeer`, `taqlil`, `lam_taghliz`, `sakt`, `ha_kinaya_sukun`, `idkhal`, **`ha_kinaya_damma`**.

#### 2.0.1 Master matrix (summary; all 20 riwayat)

Cells give the reading profile; "=" means baseline/no finding. Details and examples follow in §2.2–§2.14.

| Rule family | Hf | Sh | Wr | Ql | Bz | Qn | Du | Su | Hi | Dh | Kh | Kd | AH | DK | IW | IJ | Rw | Rh | Is | Id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Madd munfasil counts | 4–5 | 4–5 | 6 | 2/4 | 2 | 2 | 2/4 | 2 | 2/4 | 4 | 6 | 6 | 4 | 4 | 2 | 2 | 2 | 2 | 4 | 4 |
| Madd muttasil counts | 4–5 | 4–5 | 6 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 6 | 6 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| Madd badal | — | — | 2/4/6 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Ṣilat mīm al-jamʿ | — | — | hamza 6 | opt | always 2 | always 2 | — | — | — | — | — | — | — | — | always 2 | always 2 | — | — | — | — |
| Ibdāl sākin hamza | — | — | limited | — | — | — | — | general | — | — | — | — | — | — | general | general | — | — | — | — |
| Naql | — | — | yes | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Two hamzas, 1 word | tahqiq* | tahqiq | tashil+ibdal | tashil+idkhal | tashil | tashil | tashil+idkhal | tashil+idkhal | khulf (idkhal) | tahqiq (41:44 tashil) | tahqiq (+sakt) | tahqiq | tahqiq | tahqiq | tashil+idkhal | tashil+idkhal | tashil no idkhal | tahqiq | tahqiq | tahqiq |
| Two hamzas, 2 words | — | — | ibdal/tashil | ibdal/tashil | ibdal/tashil | ibdal/tashil | ibdal/tashil | ibdal/tashil | tahqiq? | tahqiq? | tahqiq | tahqiq | tahqiq | tahqiq | ibdal/tashil | ibdal/tashil | ibdal/tashil | tahqiq | tahqiq | tahqiq |
| Sakt before hamza / al / shayʾ | — | — | — | — | — | — | — | — | — | — | **Kh: separated/all; Kd: al/shayʾ only (khulf)** | | — | — | — | — | — | — | — | — |
| Sakt on muqaṭṭaʿāt | — | — | — | — | — | — | — | — | — | — | — | — | — | — | **yes** | **yes** | — | — | — | — |
| Sakt four Hafs places | pause 6 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Idghām kabīr (vowelled) | — | — | — | — | — | — | — | **general** | — | — | — | — | — | — | — | — | **specific words** | **specific words** | — | — |
| Idghām nūn/tanwīn in wāw/yāʾ | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | **no ghunnah** | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah | ghunnah |
| Ikhfāʾ at khāʾ/ghayn | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | izhar | **ikhfa** | **ikhfa** | izhar | izhar | izhar | izhar |
| Qalqalah | = | = | = | = | = | = | = | = | = | = | = | = | = | = | = | = | = | = | = | = |
| Rāʾ tarqīq extra | — | — | **yes** | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Lām taghlīẓ | — | — | **yes** | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Ishmām ṣād zāy | — | — | — | — | — | — | — | — | — | — | **yes** | opt | — | **yes** | — | — | — | — | **yes** | **yes** |
| Ishmām qāf `قِيل` | — | — | — | — | — | — | — | — | **yes** | — | — | — | — | **yes** | — | — | **yes** | — | — | — |
| Imala / taqlil (general) | 11:41 only | specific imala | taqlil | few words | — | — | الناس + some | taqlil/some | specific | specific | **yes** | **yes** | **yes** | **yes** | — | — | **some** | **some** | **yes** | **yes** |
| Hāʾ kināya sukūn words | — | **yes** | — | — | — | — | **yes** | **yes** | khulf | — | **yes** | **yes** | — | — | khulf/sukun | khulf/sukun | — | — | — | — |
| Hāʾ pronoun ḍamma | — | — | — | — | — | — | — | — | — | — | **3 words** | **3 words** | — | — | — | — | **broad** | **broad** | — | — |
| Waqf on hamza | — | — | — | — | — | — | — | — | **yes** | — | **yes** | **yes** | — | — | — | — | — | — | — | — |
| Yāʾāt al-zawāʾid | some | deletes some | wasl | wasl | both | both | wasl | wasl | khulf | deletes | wasl (one both) | wasl | wasl | wasl | wasl | wasl | **all both** | **all both** | deletes | deletes |
| Basmala between surahs | basmala | basmala | 3 faces | basmala | basmala | basmala | 3 faces | 3 faces | 3 faces | 3 faces | **wasl no basmala + sakt Zahra** | **same** | basmala | basmala | basmala | basmala | 3 faces | 3 faces | **wasl no basmala + sakt Zahra** | **same** |
| Muqaṭṭaʿāt imala | — | some | taqlil/some | — | — | — | some | some | some | some | yes | yes | yes | yes | — | — | — | — | yes | yes |
| Farsh word differences | base | many | many | many | many | many | many | many | many | many | many | many | many | many | many | many | many | many | many | many |

`*` Hafs reads 41:44 with tashīl by inline marker; otherwise taḥqīq. `?` marks places where the source summary is not enough to gate (Hisham/Ibn Dhakwan two-word hamzas, etc.); see detailed entries.

#### 2.0.4 Explicit corrections/refinements to archived 10-riwayah research and architecture

These are data-backed or source-backed corrections; tester must not re-impose the older statements.

| # | Archived statement | Corrected statement | Evidence/confidence |
|---|---|---|---|
| C1 | Duri ʿan Abi Amr has 6,217 ayahs | Packaged Quranpedia dump has **6,218**; classical tables have Madani I 6,217 (Basri 6,204); record source conflict | Architecture §0.1; local dump; High for dump, Medium for classical |
| C2 | 3:81 `وَأَخَذْتُمْ` idghām is Shu'bah-specific | **17 of 20** read idghām dhāl→tāʾ: Qalun, Warsh, Duri, Susi, Hisham, Ibn Dhakwan, Shu'bah, Hamza both, Kisa'i both, Abu Ja'far both, Rawh, Khalaf al-Ashir both. **Only Hafs, Ruways, Bazzi, Qunbul** read iẓhār (Bazzi/Qunbul + ṣilat mīm) | Q2 3:81; QD1; High (qiraat data), Medium for exact text forms |
| C3 | 68:1 `ن وَٱلْقَلَمِ` idghām = Shu'bah (+ Hisham/Ibn Dhakwan overlay) | Idghām nūn→wāw with ghunnah: **Shu'bah, Hisham, Ibn Dhakwan, Kisa'i both, Khalaf al-Ashir both, Ya'qub both**, **Warsh khulf (idghām/izḥār; izḥār is the better-known face)**. **Abu Ja'far: sakt on nūn**. Izḥār: Hafs, Hamza both, Qalun, Bazzi, Qunbul, Duri, Susi | Q2 68:1; QD1; web source for Warsh khulf; High/Medium |
| C4 | 83:14 idghām lām→rā; Shu'bah idghām | All **19 non-Hafs** read idghām lām→rā without sakt; **7 of them** (Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both) also read **imala** of the alif of `رَانَ`; Hafs has sakt + iẓhār + fatḥ | Q2 83:14; QD1; High |
| C5 | 11:41: Duri imala, Susi taqlil, Warsh taqlil, others fatḥ | Qiraat data: **Hafs, Hamza both, Kisa'i both, Khalaf al-Ashir both** imala rāʾ and alif; **Duri and Susi (Abu Amr)** imala with ḍamm mīm; **Warsh** taqlil with ḍamm mīm; **Qalun, Bazzi, Qunbul, Hisham, Ibn Dhakwan, Shu'bah, Abu Ja'far, Ya'qub** fatḥ. The KFGQPC Susi marker (`065C`) suggests taqlil — **record conflict, verify Susi 11:41 before hard-gating the degree** | Q2 11:41; QD1 11:41; architecture marker audit; High for reader split, Medium for Susi degree |
| C6 | 17:72 imala = Shu'bah | Imala of `أَعْمَىٰ`: **Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both**; **Warsh** taqlil; all others fatḥ | Q2 17:72; High |
| C7 | 41:44: Hafs tasheel, Shu'bah tahqiq, others mostly tasheel | **Hisham: single hamza** (`أَعْجَمِيٌّ`); **Warsh: single hamza + alif madd 6** (ibdāl); **Qalun, Duri, Susi, Abu Ja'far both: tashīl + idkhāl**; **Bazzi, Qunbul, Ruways, Ibn Dhakwan, Hafs: tashīl without idkhāl**; **Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both, Rawh: taḥqīq of both hamzas** | Q2 41:44; 2:6; High/Medium |
| C8 | Hafs `فِيهِ مُهَانًا` 25:69 "qasr" (ambiguous) | Hafs has **2-count ṣilah** (`ۦ` exists in `quran.json` 25:69); **Bazzi/Qunbul also ṣilah 2**; all other 16 riwayat have **no ṣilah** in 25:69 | Local `quran.json` 25:69; Q2 25:69; High |
| C9 | Ibn Kathir standard hāʾ rule (no ṣilah after sākin) | **Ibn Kathir (Bazzi/Qunbul) connects hāʾ al-kināya after a sākin** (e.g., 2:2 `فِيهِ هُدًى`: ṣilah 2; 25:69 `فِيهِ مُهَانًا`: ṣilah 2), unlike most readers | Q2 2:2, 25:69; eshia Ibn Kathir [W2 p.962]; High/Medium |
| C10 | All 10 read basmala; only Khalaf al-Ashir joins without | **Hamza (both) also joins surahs without basmala** and uses sakt in the four Zahra pairs; **Khalaf al-Ashir** likewise (wasl or sakt, no basmala; exception an-Nas→al-Fatiha). Warsh, Abu Amr, Ibn Amir, Ya'qub have 3 faces (basmala/sakt/wasl); Qalun, Ibn Kathir, Asim, Kisa'i, Abu Ja'far read basmala | Eshia Hamza p.965, Khalaf p.966/967; web [W8]; High/Medium |
| C11 | 52:37 only Warsh tarqīq ra | **Hafs, Hisham, Qunbul read `المصيطرون` with sīn + tafkhīm rā**; **Warsh: ṣād + tarqīq rā**; **Hamza both: ṣād with ishmām zāy + tafkhīm rā**; all remaining readers: ṣād + tafkhīm rā | Q2 52:37; QD1; High |
| C12 | 1:7 `صِرَٰط` mostly ṣād | **Ruways: sīn; Qunbul: sīn** (qiraat data fixed sīn; QD1 records Qunbul khulf); **Khalaf ʿan Hamza: ishmām ṣād zāy** (khallad mostly ṣād, khulf in Fatiha); all others ṣād | Q2 1:6–1:7; QD1 1:6–1:7; Medium/High |
| C13 | 12:11 `تَأْمَنَّا` only Hafs marker | **Warsh and Susi** replace hamza with alif (with rawm/ishmām); **Abu Ja'far both** replace hamza with alif and fully assimilate nūn without rawm/ishmām; others (incl. Hafs) taḥqīq with rawm/ishmām | Q2 12:11; High |
| C14 | 67:3 Hisham lam→tā idghām only | **Abu Amr (Duri/Susi), Hamza both, Kisa'i both** also idghām lām→tā **and imala rā/alif**; **Hisham** idghām + fatḥ; **Khalaf al-Ashir both** iẓhār + imala; **Warsh** iẓhār + taqlil; others iẓhār + fatḥ | Q2 67:3; High |
| C15 | 3:75 ha kinaya = Hafs silah; Shu'bah sukun; Hisham khulf; Ibn Dhakwan silah | Expanded split: **Hafs 4–5; Warsh 6; Bazzi/Qunbul 2; Kisa'i both, Ibn Dhakwan, Khalaf al-Ashir both = silah 4; Qalun, Hisham, Ya'qub both = kasra no silah (Hisham also has a silah-4 face); Shu'bah, Duri, Susi, Hamza both, Abu Ja'far both = sukūn; Abu Ja'far both read the word with wāw (`يُوَدِّهْ`)** | Q2 3:75; QD1; High/Medium |
| C16 | 2:125: Nafi + Ibn Amir read `وَٱتَّخَذُوا` fatha; Ibn Amir `إِبْرَٰهَامَ`; Ibn Dhakwan `بَيْتِى` sukun | Confirmed and extended: **Warsh also thickens lām of `مُصَلًّى` (lam taghlīz)**; **Khalaf ʿan Hamza reads tanwīn into wāw in `مُصَلًّى وَعَهِدْنَا` without ghunnah**; Khallad and others with ghunnah; **Hisham** `بَيْتِىَ` fatha; **Ibn Dhakwan** `بَيْتِى` sukun | Q2 2:125; QD1 2:125; High/Medium |
| C17 | Yāʾāt al-zawāʾid: only Hafs/Shu'bah examples | Reader classes (Shatibiyyah/Durrah): **Ibn Kathir + Ya'qub prove in both waṣl/waqf; Hisham khulf; Nafi, Abu Amr, Hamza, Kisa'i, Abu Ja'far prove in waṣl only; Ibn Amir, Asim, Khalaf al-Ashir delete in both** (with exceptions: Hamza proves 27:36 `أَتُمِدُّونَنِ` in both; Qunbul special; Rawh/Ruways differ on 43:68 `يَا عِبَادِ`) | Web [W5] + Q2 27:36, 43:68; Medium |
| C18 | 25:69 / 2:2 behavior assumed standard | Susi idghām kabīr hāʾ→hāʾ at 2:2 `فِيهِ هُدًى`; Bazzi/Qunbul ṣilah at 2:2 | Q2 2:2; Medium |
| C19 | Sakt at 75:27 etc. only "no sakt" | At **75:27 `مَنْ رَاقٍ` all 19 non-Hafs read idghām nūn→rā without sakt**; Hafs sakt + iẓhār. At 36:52 all non-Hafs have no sakt (Hafs pause code 6). At 18:1 non-Hafs read ikhfāʾ tanwīn at qāf (Abu Ja'far etc.) without sakt | Q2 75:27, 36:52, 18:1; High |
| C20 | 7:44 moving-hamza ibdāl = Warsh only | **Abu Ja'far (both) also read `مُوَذِّنٌ` with wāw**, like Warsh | Q2 7:44; eshia Abu Ja'far p.963; High |

---

### 2.1 Confidence and terminology legend for rule subsections

- Counts are "counts in ḥarakāt" on the Shatibiyyah/Durrah route; where sources give rank terminology (e.g., 3 vs 4), the report uses the common modern 4/6 scheme and stores allowed sets/defaults. **Madd counts are policy metadata, not vector bits.**
- `opt`/`khulf` means more than one transmitted face; expose in `optional_faces`/`khulf` metadata and choose a documented base face (or make base face configurable). Never present an optional face as mandatory.
- "Baseline" is usually Hafs; the rule engine must not compute new-riwayah flags by reusing Hafs spans.

---

### 2.2 Madd rules (all 20)

#### 2.2.1 Madd policy table (all 20)

`counts` = allowed counts; `default` in parentheses; `silat` is ṣilat mīm al-jamʿ count (0 = none).

| Riwayah | munfasil | muttasil | badal | madd_6 (lāzim) | madd_246 (ʿāriḍ/līn) | silat mīm |
|---|---|---|---|---|---|---|
| hafs, shubah | [4,5] (4) | [4,5] (4) | [2] (2) | [6] | [2,4,6] | [0] |
| warsh | [6] | [6] | [2,4,6] (2) | [6] | [2,4,6] | [6] before hamza |
| qalun | [2,4] (2) | [4] | [2] | [6] | [2,4,6] | [0,2,4] opt |
| bazzi, qunbul | [2] | [4] | [2] | [6] | [2,4,6] | [2] |
| duri_abu_amr | [2,4] (2) | [4] | [2] | [6] | [2,4,6] | [0] |
| susi | [2] | [4] | [2] | [6] | [2,4,6] | [0] |
| hisham | [2,4] (2) Medium | [4] | [2] | [6] | [2,4,6] | [0] |
| ibn_dhakwan | [4] Medium | [4] | [2] | [6] | [2,4,6] | [0] |
| khalaf_an_hamza, khallad | **[6]** | **[6]** | [2] | [6] | [2,4,6] | [0] |
| abu_al_harith, duri_kisai | **[4]** | **[4]** | [2] | [6] | [2,4,6] | [0] |
| ibn_wardan, ibn_jammaz | **[2]** | **[4]** | [2] | [6] | [2,4,6] | **[2]** |
| ruways, rawh | **[2]** | **[4]** | [2] | [6] | [2,4,6] | [0] |
| ishaq, idris | **[4]** | **[4]** | [2] | [6] | [2,4,6] | [0] |

Sources: previous 10 values from architecture-10riwayah (data-backed); new 10 from qiraat texts (3:81, 52:37, 2:13, 2:5 etc.), `qiraat-dataset`, web tables [W5]. Confidence: High for Hamza 6/6, Kisa'i 4/4, Abu Ja'far 2/4, Ya'qub 2/4, Khalaf al-Ashir 4/4 (all are consistent across sources); Medium for Hisham/Ibn Dhakwan sets (as in prior contract). Note: `qiraat.json` sometimes labels non-Hamza/Hafs muttasil as "3 ḥarakāt" (classical "fawq qasr"); this is the same rank family as 4-count tawassuṭ in modern tables — keep sets as in the prior contract and document rank terminology.

#### 2.2.2 Madd ṭabīʿī (natural, 2)

- All 20: natural madd is 2 counts; `madd_2` flag and `haraka=madd` remain the base vocabulary. High.
- In Warsh, the plain `madd_2` is still co-set with `madd_badal` where badal applies (architecture decision); do not lose the distinction.
- Interaction: a natural-madd carrier after hamza in Warsh is `madd_badal` (unless an exception); a mīm of ṣilah is `silat_mim_jam`; a hāʾ ṣilah glyph `ۥ/ۦ` is a madd carrier for `madd_2`/`madd_munfasil` (or specific silah contexts). High.

#### 2.2.3 Madd al-badal

- **Only Warsh ʿan Nafi (Azraq)** among the 20. 3 faces: **2/4/6** on the madd letter after hamza. Example **2:9 `ءَامَنُوا۟`** (Hafs ref; Warsh local 2:8; word `ءَامَنُوا۟`, alif after initial hamza): Warsh `madd_badal` + `madd_2`; all other 19 `madd_2` only, no `madd_badal`. High (Q2 2:14 confirms Warsh badal 2/4/6; QD1; previous sources).
- Mandatory-qaṣr exceptions: after a ṣaḥīḥ sākin (e.g., **2:185 `ٱلْقُرْءَانُ`**; Warsh local 2:184) and after tanwīn-derived alif; `يُؤَاخِذْكُمْ`; disputed `ءَآلذَّكَرَيْن` / `عَادًا ٱلْأُولَىٰ`. High for principle, Medium for complete exception list. Do not apply free {4,6} to these without checking; Warsh 2:185 must not expose free {4,6} (test exception table only if implemented; Medium).
- All 19 others (including Abu Ja'far, Susi, Hamza, Kisa'i, Khalaf al-Ashir): no `madd_badal`; e.g., Abu Ja'far reads hamza sākin with ibdāl in 2:14 (different rule `hamza_ibdal`), not badal.

#### 2.2.4 Madd munfaṣil

- All 20 differ from Hafs only through policy counts (except Warsh's 6 and qaṣr readers); the categorical flag `madd_munfasil` stays on the word-final madd carrier (or hāʾ ṣilah) before a next-word hamza.
- Example **2:13 `كَمَآ ءَامَنَ`** (Warsh local 2:12; Kufi readers local 2:13; Abu Ja'far local 2:12): set `madd_munfasil` on final alif of `كَمَآ` for all 20. At stop on `كَمَا` (secondary) it reverts to `madd_2` (existing Hafs behavior; apply to all).
- Values: see §2.2.1. High for Warsh 6, Bazzi/Qunbul/Susi/Abu Ja'far/Ya'qub 2, Hamza 6; Medium for Qalun/Duri {2,4}, Hisham {2,4}, Ibn Dhakwan {4}, Kisa'i/Khalaf al-Ashir {4}. Sources [W5], Q2, prior contract.

#### 2.2.5 Madd muttaṣil

- Example **2:5 `أُو۟لَـٰٓئِكَ`** (Warsh/Qalun/Bazzi/Qunbul/Duri/Susi local 2:4; Abu Ja'far local 2:4): `madd_muttasil` on the long-ā carrier for all 20; no `madd_munfasil`. Values: Warsh 6; Hamza both 6; Hafs/Shu'bah 4–5; all others 4 (policy sets). High for Warsh/Hamza 6; Medium for exact 4 vs rank 3 elsewhere.
- At stop, muttaṣil remains a madd (not converted to madd_246 unless carrier is final and stopped—existing secondary logic; keep per riwayah).

#### 2.2.6 Madd lāzim, muqaṭṭaʿāt, and madd ʿāriḍ/līn

- **Madd lāzim**: all 20 = 6 counts; `madd_6`. High.
- **Muqaṭṭaʿāt**: **Abu Ja'far (both) makes sakt on every letter of the opening muqaṭṭaʿāt** (e.g., 2:1 `الٓمٓ`, 10:1 `الر`, 11:1, 12:1, 13:1, 14:1, 15:1, 19:1 `كهيعص`, 20:1 `طه`, 36:1 `يس`, 68:1 `ن`); qiraat data says sakt on each letter with no breath (2:1; 10:1; 19:1; 20:1; 36:1; 68:1). High (Q2; eshia Abu Ja'far p.963).
- **Muqaṭṭaʿāt imala** (see §2.8): qiraat data yields a rich table (10:1 `الر`: imala rā for Hamza both, Kisa'i both, Khalaf al-Ashir both, Shu'bah, Ibn Amir both, Abu Amr both; Warsh taqlil; Hafs/Qalun/Bazzi/Qunbul/Ya'qub fatḥ; Abu Ja'far fatḥ+sakt). 19:1 `كهيعص`: Abu Ja'far sakt no imala; Duri/Susi imala hāʾ; Kisa'i both imala hāʾ+yāʾ; Shu'bah imala hāʾ+yāʾ; Hamza/Khalaf al-Ashir/Ibn Amir imala yāʾ; Warsh taqlil hāʾ+yāʾ; Hafs/Qalun/Bazzi/Qunbul/Ya'qub fatḥ. 20:1 `طه`: Abu Ja'far sakt no imala; Hamza/Kisa'i/Khalaf al-Ashir/Shu'bah imala ṭāʾ+hāʾ; Susi/Duri/Warsh imala hāʾ only + fatḥ ṭāʾ; others fatḥ. 36:1 `يس`: Abu Ja'far sakt; Hamza both/Kisa'i both/Khalaf al-Ashir both/Shu'bah/Rawh imala yāʾ + idghām sīn in wāw; Ruways fatḥ + idghām sīn; Ibn Amir both fatḥ + idghām sīn; Warsh fatḥ + idghām sīn; Hafs/Qalun/Susi/Duri fatḥ + iẓhār sīn; Bazzi/Qunbul `القران` deletion. **Medium** for full table (single dataset, cross-check classical text required); do not gate exotic entries until reviewed. The Hafs-only hardcode `MUQATTAAT_NATURAL_MADD = frozenset("حيطهر")` (rules_gen/tajweed_classifier.py:73) is a Hafs convention and must not be applied to other riwayat (Low for what other riwayat read on those letters; verify per text).
- **Madd ʿāriḍ/lin**: all 20 permit 2/4/6 at stop on the letter before a stopped final sukūn; `madd_246` only in stop variants. Interaction constraints with rawm/ishmām are deferred (general rule: rawm restricts to qaṣr; not modeled in MVP). High.

#### 2.2.7 Ṣilat mīm al-jamʿ (all 20)

| Riwayah group | Before a moving letter (non-hamza) | Before hamza qaṭʿ | Before sākin |
|---|---|---|---|
| Bazzi, Qunbul (Ibn Kathir) | ṣilah with wāw, 2 counts | ṣilah 2 (qaṣr = munfasil) | no ṣilah; ḍamma without ṣilah |
| Ibn Wardan, Ibn Jammaz (Abu Ja'far) | ṣilah with wāw, 2 counts always | ṣilah 2 (same) | no ṣilah; ḍamma without ṣilah |
| Qalun | optional: sukūn or ṣilah 2 | optional; counts 2 or 4; taḥrīrāt constrain combinations | no ṣilah |
| Warsh (Azraq) | sukūn (no ṣilah) | **ṣilah 6** | no ṣilah |
| All others (Hafs, Shu'bah, Duri, Susi, Hisham, Ibn Dhakwan, Hamza both, Kisa'i both, Ya'qub both, Khalaf al-Ashir both) | no ṣilah; sukūn | no ṣilah; sukūn | no ṣilah; ḍamma without ṣilah |

Examples: **1:7 `عَلَيْهِمْ غَيْرِ`** (non-hamza; local mapping: Warsh/Qalun/Duri/Susi local 1:6; Bazzi/Qunbul/Shu'bah/Hafs local 1:7): Bazzi/Qunbul/Abu Ja'far both +`silat_mim_jam`+`madd_2`; Qalun +`silat_mim_jam`+optional faces (no madd flag on base); Warsh/Hafs/Shu'bah/Duri/Susi/Hamza/Kisa'i/Ya'qub/Khalaf al-Ashir none. **2:6 `عَلَيْهِمْ ءَأَنذَرْتَهُمْ`** (local 2:5 for Warsh/Qalun/Bazzi/Qunbul/Duri/Susi/Abu Ja'far; 2:6 for Shu'bah/Hafs/Hamza/Kisa'i/Khalaf al-Ashir): Warsh +`silat_mim_jam`+`madd_munfasil` (6); Bazzi/Qunbul/Abu Ja'far +`silat_mim_jam`+`madd_2` (2); Qalun +`silat_mim_jam`+optional {2,4}; others none. Negative **2:216 `عَلَيْكُمُ ٱلْقِتَالُ`** (before sākin): no `silat_mim_jam`/madd for any of the 20. High (prior contract + Q2 2:6/1:7 + eshia Abu Ja'far p.963).

Implementation note: ṣilat mīm is represented on the existing م vector (no virtual letter); before hamza Warsh uses `madd_munfasil` (6); Abu Ja'far/Bazzi/Qunbul use `madd_2` (2); Qalun exposes options in metadata. For Abu Ja'far text overlay/Hafs base, mīm may lack `ۥ`; detect via word-final م of plural pronoun + following moving letter.

---

### 2.3 Hamza rules (all 20)

#### 2.3.1 Single hamza and taḥqīq

- Default: taḥqīq of single hamza for all 20. High.
- Farsh-like hamza changes (cross-cutting; detailed in §2.14):
  - **Kisa'i (both)** deletes the second (second-occurrence) hamza of `أَرَأَيْتَ/أَرَأَيْتُمْ/أَرَأَيْتَكُمْ` everywhere → `أَرَيْتَ...` (e.g., **10:50 `أَرَءَيْتُمْ`** → `أَرَيْتُمْ`; qiraat 10:50 confirms both Kisa'i rawis). High/Medium.
  - **Ibn Kathir (Bazzi/Qunbul)** and **Kisa'i (both)** delete the ʿayn hamza in the imperative of `سَأَلَ` (`فَسْئَلْ` → `فَسَلْ`, `فَسْئَلُوهُنَّ` → `فَسَلُوهُنَّ`, etc.); e.g., **33:53 `فَسْئَلُوهُنَّ`** (qiraat 33:53; eshia Ibn Kathir/Kisa'i). Note: Bazzi/Qunbul even when earlier material? eshia 962 says Ibn Kathir after waw/fa; qiraat 33:53 both Bazzi/Qunbul + Kisa'i. Medium.
  - **Hamza, Kisa'i, Khalaf al-Ashir?** `يُضَاهُونَ` (9:30) with ḍamm hāʾ and no hamza (Hamza/Kisa'i per eshia; qiraat?) — Medium.
  - `يَأْجُوج/مَأْجُوج`, `ٱلذِّئْب`, `مُوصَدَة` → ibdāl to madd letter for Hamza/Kisa'i (and Kisa'i; qiraat? eshia 965/969); Medium.
  - `هُزْءًا/كُفْؤًا` etc.: Hamza/Khalaf al-Ashir read hamza after sākin; others vary (see §2.14); Medium.
- **Naql (Warsh only)**: move word-initial hamza qaṭʿ vowel to preceding word-final ṣaḥīḥ sākin (not madd letter) and drop hamza. Example **23:1 `قَدْ أَفْلَحَ` → `قَدَفْلَحَ`** (Warsh local 23:1): `naql` on د and أ; د haraka fatha; أ silent/zero haraka; 6 letters unchanged. Negative Warsh **2:14 `قَالُوٓا۟ ءَامَنَّا`** (madd letter before hamza): no naql (munfasil context). Also lam al-taʿrīf (`ٱلْأَرْض`, `ٱلْـَٔاخِرَة`) and tanwīn cases (Medium; deferred full list). High for core. Stop/start: at stop the acceptor returns to sukūn; at start hamza returns (secondary). High.
- **Sākin hamza ibdāl**:
  - **Warsh**: replaces sākin hamza that is fāʾ al-kalima with matching madd letter (e.g., **2:3 `يُؤْمِنُونَ` → `يُومِنُونَ`**, `بِئْس`, `ٱلذِّئْب`), exceptions the six `الإيواء` words (`مَأْوَى`, `فَأْوَوْا`...) and `يُؤَاخِذْكُمْ`; also specific moving-hamza sets after ḍamma (`مُؤَجَّلًا`, `مُؤَذِّن`, `مُؤَلَّفَة`, `يُؤَيِّد`, `يُؤَلِّف`, `يُؤَدِّه`, `يُؤَاخِذ`...). Q2 7:44 `مُؤَذِّنٌ` → `مُوَذِّنٌ` (Warsh + Abu Ja'far). Warsh 79:41 `ٱلْمَأْوَىٰ` keeps hamza (exception). High for fāʾ al-kalima; Medium for exception/open sets.
  - **Susi**: replaces **every sākin hamza** regardless of position (fāʾ/ʿayn/lām), e.g., **2:3 `يُؤْمِنُونَ` → `يُومِنُونَ`**, `مُؤْمِن`, `بِئْس`; **79:41 `ٱلْمَأْوَىٰ`** (general rule applies; not in Q2 usul but strongly implied; **Medium/verify** against Susi exception list). High for general rule; Medium for 79:41.
  - **Abu Ja'far (both)**: replaces every sākin hamza with matching madd letter (like Susi) — e.g., **2:3 `يُؤْمِنُونَ` → `يُومِنُونَ`**, **2:14 `مُسْتَهْزِءُونَ` → `مُسْتَهْزُونَ`** (Q2 2:14), **16:33 `تَأْتِيَهُمْ` → `تَاتِيَهُمْ`** (Q2 16:33), plus exceptions `أَنْبِئْهُم` (2:33) and `نَبِّئْهُم` (54:28) with khulf, `نَبِّئْنَا` (12:36) disputed; `رِئْيًا/رُؤْيًا` ibdāl + idghām into yāʾ; `تُؤْوِي/تُؤْوِيه` not idghammed. Also moving-hamza sets: `مُؤَذِّن`→`مُوَذِّن` (Q2 7:44), `مُؤَجَّلًا`; `يُؤَيِّد` differs by rawi: Ibn Jammaz ibdāl, Ibn Wardan taḥqīq (eshia 963; Medium); `سَأَلَ`→`سَالَ`, `مُتَّكَأً`, `خَاطِئِينَ`, `يَطَؤُونَ`, `مُسْتَهْزِئُونَ` forms, `الْمُنْشِئُونَ` disputed. High for sākin ibdāl; Medium for exceptions and moving sets.
  - Others (Hafs, Shu'bah, Qalun, Bazzi, Qunbul, Duri, Hisham, Ibn Dhakwan, Hamza both, Kisa'i both, Ya'qub both, Khalaf al-Ashir both): no general ibdāl of sākin hamza (universal ibtidāʾ ibdāl before sākin hamza remains, e.g., `ٱئْتُوا` → `إِيتُوا`, all). High/Medium.
  - Expected effect: at the hamza index, letter becomes `و/ي/ا` matching preceding vowel, haraka `madd`, `madd_2` co-set, `hamza_ibdal` set; letter count unchanged. Moving-hamza ibdāl keeps the vowel, no madd flag, `hamza_ibdal` set. Negative: Hafs 2:3 keeps `ؤ` sukūn and no `hamza_ibdal`.
- **Ṣilat hāʾ / hāʾ rules** are in §2.9.

#### 2.3.2 Two hamzas in one word

Concrete vectors: **2:6 `ءَأَنذَرْتَهُمْ`** and **41:44 `ءَأَعْجَمِىٌّ`**; also **3:81 `ءَأَقْرَرْتُمْ`** and `أَئِمَّة`.

| Riwayah group | 2:6 pattern | 41:44 pattern |
|---|---|---|
| Qalun, Duri, Susi | tashīl of 2nd hamza **with idkhāl** (insert 2-count alif) | same (tashīl + idkhāl) |
| Abu Ja'far both (Ibn Wardan/Jammaz) | tashīl + idkhāl; exceptions `أَئِمَّة` (tashīl+idkhāl or ibdāl to yāʾ without idkhāl), `ءَامَنتُم`, `ءَأَن كَان`, `ءَأَذهَبتُم` without idkhāl; `أَرَءَيْتَ` tashīl | tashīl + idkhāl |
| Hisham | two faces: **taḥqīq + idkhāl** or **tashīl + idkhāl** | **single hamza** (`أَعْجَمِيٌّ`) |
| Warsh | tashīl of 2nd hamza + optional ibdāl face (2/6) + ṣilat mīm 6 | **single hamza + alif madd 6** (ibdāl) |
| Bazzi, Qunbul, Ruways | tashīl of 2nd hamza **without idkhāl** | tashīl without idkhāl (Ruways; Bazzi/Qunbul) |
| Hafs | taḥqīq (no tashīl on 2:6) | tashīl by inline marker (existing legacy behavior) |
| Ibn Dhakwan | taḥqīq without idkhāl | tashīl (like Hafs; Q2/QD1) |
| Shu'bah, Hamza both, Kisa'i both, Rawh, Khalaf al-Ashir both | taḥqīq of both hamzas (no idkhāl) | taḥqīq of both hamzas |

Confidence: High for 2:6/41:44 reader split from Q2 + QD1 (data-backed); Medium for Hisham two faces (khulf), Abu Ja'far `أَئِمَّة` details, Warsh optional ibdāl face, and exact `أَئِمَّة` word lists. Sources: Q2 2:6/41:44/3:81; eshia Abu Ja'far p.963; prior research [S36]; QD1.

Expected effect: `tas_heel` on the second hamza seat; `idkhal` on the same vector when applicable; Warsh optional faces metadata; when hamza is replaced by a single hamza (Hisham 41:44; Warsh 41:44) the letter count drops / madd 6 as specified; do not present optional faces as mandatory. Negative: 1:1 no `tas_heel`; Hafs 2:6 no `tas_heel`; Shu'bah 41:44 no `tas_heel`.

#### 2.3.3 Two hamzas in two words

- Readers with tashīl/ibdāl rules: **Nafi (Qalun/Warsh), Ibn Kathir (Bazzi/Qunbul), Abu Amr (Duri/Susi), Abu Ja'far (both), Ruways (Ya'qub)**; **Rawh** and **Hisham/Ibn Dhakwan?** (Q2 2:13 shows Hisham and Ibn Dhakwan taḥqīq), **Hamza (both), Kisa'i (both), Hafs, Shu'bah, Khalaf al-Ashir (both)** taḥqīq on 2:13.
- Canonical vector **2:13 `ٱلسُّفَهَآءُ أَلَآ`**: when the first hamza has ḍamma and the second fatḥa, the second hamza is replaced by **wāw**: Qalun, Warsh, Abu Ja'far both, Ruways, Susi, Duri, Qunbul, Bazzi (Q2 2:13); taḥqīq: Kisa'i both, Khalaf al-Ashir both, Hafs, Hamza both, Shu'bah, Rawh, Ibn Dhakwan, Hisham. High/Medium (single strong vector; other vowel combinations differ — see eshia Abu Ja'far p.963, Ibn Kathir p.962).
- Other combinations: same vowel → tashīl of second (e.g., `جَاءَ أَمْرُنَا`); kasra+fatḥa → ibdāl yāʾ; ḍamma+kasra → tashīl or ibdāl wāw; rules differ per reader (Ibn Kathir Bazzi/Qunbul differ, Abu Ja'far like Nafi, Hisham etc.). **Medium/Low for full combination table**; gate only the 2:13 vector (and 2:6/41:44 one-word) in MVP; defer full two-word combinations.

#### 2.3.4 Sakt before hamza (general) and sakt positions

| Reader | Rule | Examples/verification |
|---|---|---|
| **Hafs** | Four obligatory sakt (18:1 `عِوَجًا ۜ قَيِّمًا`, 36:52 `مَرْقَدِنَا ۜ هَٰذَا`, 75:27 `مَنْ ۜ رَاقٍ`, 83:14 `بَلْ ۜ رَانَ`); legacy pause code 6 + `ۜ`; no `sakt` bit in legacy Hafs | Existing code/data; High |
| **Khalaf ʿan Hamza** | Sakt on a **separated sākin** before hamza (e.g., **2:6 `عَلَيْهِمْ أَمْ`** on م; **10:50 `أَرَءَيْتُمْ إِنْ`** on م; **10:77 `جَاءَكُمْ أَسِحْرٌ`** on م); sakt on `أل` before hamza (e.g., **10:51 `ءَآلْـَٔلْـَٔنَ`** on lām; **12:51 `ٱلْـَٔانَ`**; **11:103 `ٱلْـَٔاخِرَةِ`**) and on `شَيْء` (with khulf/route details); not in madd letter; not at Hafs's four places (he idghāms instead). Q2 confirms sakt on mīm al-jam (2:6), on lām of آلآن (10:51), etc. | Q2; eshia p.965; Medium/High |
| **Khallad ʿan Hamza** | **No sakt on separated sākin**; **sakt on `أل` and `شَيْء` with khulf** (two faces); qiraat shows sakt on lām in آلآن/الآن/الأخرة and no sakt on 2:6 م; sakt/khulf on 1:7 ishmām? | Q2; eshia p.965; Medium/High |
| **Abu Ja'far (both)** | **Sakt on each letter of the opening muqaṭṭaʿāt** (2:1 `الٓمٓ`, 10:1 `الر`, 19:1 `كهيعص`, 20:1 `طه`, 36:1 `يس`, 68:1 `ن`); sakt on 68:1 nūn; no sakt at the four Hafs positions (idghām/ikhfāʾ) | Q2 2:1, 10:1, 19:1, 20:1, 36:1, 68:1; eshia p.963; High |
| **Idris ʿan Khalaf al-Ashir** | Reported sakt on a non-madd sākin before hamza (one/two words: `الأَنْهَارَ`, `الآخِرَةُ`, `يَسْأَمُونَ`, `مَنْ آمَنَ`, `قَدْ أَفْلَحَ`, `شَيْء`) via al-Maṭawwiʿī route; **khulf/route-dependent**, not in default Durrah face; qiraat data default is no sakt | Web [W8]; eshia p.966; **Medium/Low** (defer or expose as optional face; not a hard gate) |
| **Ishaq ʿan Khalaf al-Ashir** | No sakt on sākin before hamza; **sakt between surahs** (from al-Irshād route, not Durrah mainstream) | Web [W8]; **Medium** (juncture mode, not letter vector) |
| All others (incl. Hisham, Ibn Dhakwan, Shu'bah at four places, Qalun/Warsh/Bazzi/Qunbul/Duri/Susi/Kisa'i both/Ya'qub both) | No sakt at Hafs's four places; no general sakt before hamza found (besides Hafs); 83:14 read with idghām by all 19 non-Hafs | Q2 36:52/75:27/83:14; High |

Expected effect: `sakt` flag on the letter immediately before the break; `sakt_kind` metadata ∈ {`sakin_before_hamza`, `al`, `shay`, `muqattaat`, `four_hafs`, `mim_jam`}; at 83:14 Hafs legacy uses pause code 6 and no `idghaam_no_ghunnah`; Shu'bah and all other non-Hafs set `idghaam_no_ghunnah` on ل of `بَلْ` and no `sakt` (plus imala for the 7). Negative: 1:1/2:6 (Hafs) no sakt; Shu'bah no sakt at 83:14; Hafs no idghām at 83:14. Do not apply sakt at stop unless the special wajh is modeled (future).

#### 2.3.5 Waqf on hamza (Hamza, Hisham) — documented, deferred

- **Hamza (both rawis)** changes hamza at waqf: ibdāl of sākin hamza to matching madd letter; naql of moving hamza after sākin; ibdāl/tashīl of hamza after madd (with 2/4/6 faces in final hamza, e.g., `دُعَاء` → ibdāl alif with qaṣr/tawassuṭ/ṭūl); tashīl bayna bayn of medial hamza after a moving letter; idghām in `شَيْء`; special treatment of final hamza after madd (5 wajh: ibdāl with 3 counts + tashīl with rawm 2 counts); Khalaf has more sakt/naql faces, Khallad fewer. Examples from classical sources: `دُعَاء` (waqf ibdāl alif 2/4/6), `شَيْء` (idghām/naql), `مَنْ آمَن` (naql), `ٱلْأَرْض` (sakt/naql), `قُرْآنًا أَعْجَمِيًّا` (naql/sakt in 41:44 context). | Eshia p.965; [W8]; **Medium**; **deferred** (large chapter, requires dedicated stop/start rule engine).
- **Hisham**: waqf on hamza with its own rules (mostly final hamza; naql/ibdāl/tashīl; excludes some positions; source details vary). **Medium/Low; deferred**; do not claim Hisham support is complete without it.
- **Kisa'i, Abu Ja'far, Ya'qub, Khalaf al-Ashir, etc.**: no special waqf-on-hamza change; standard stopping applies (except Kisa'i's hāʾ al-taʾnīth imala (§2.8) and other stop rules).
- For MVP, expose `limitations` and do not gate a hard vector; optional metadata/gate only if implemented.

---

### 2.4 Idghām

#### 2.4.1 Idghām kabīr (vowelled first letter)

- **Susi only** among 20 on the Shatibiyyah route (general idghām kabīr: assimilates a vowelled final/first letter into an identical/homorganic/mutaqārib vowelled letter; drop first vowel). Duri ʿan Abi Amr has only idghām ṣaghīr via Shatibiyyah (both have kabīr via Ṭayyibah, out of scope). High.
- Vectors: **1:3→1:4 `ٱلرَّحِيمِ مَٰلِكِ`** (Susi local 1:2→1:3; across āyah boundary, mīm→mīm); **2:77 `يَعْلَمُ مَا`** (local 2:76); **2:2 `فِيهِ هُدًى`** (hāʾ→hāʾ, Q2 2:2); **2:185 `شَهْرُ رَمَضَانَ`** (rāʾ→rāʾ); **4:115 `تَبَيَّنَ لَهُ`** (nūn→lām); **2:125 `إِبْرَاهِيمَ مُصَلًّى`** (mīm→mīm, Q2 2:125); **22:39 `أُذِنَ لِلَّذِينَ`** (nūn→lām, Q2 22:39). Expected: `idghaam_kabeer` on the assimilated first letter; its haraka zero; target letter unchanged; vector count unchanged; cross-word/ayah stop/start clears flag and restores first vowel; start drops target shadda. Negative: Hafs and Duri (and all other 17) must not set it on 1:3→1:4 / 2:77. High for Susi/Duri split and examples; Medium for blockers (tāʾ al-ḍamīr, munawwan, mushaddad, preceding ṣaḥīḥ sākin → ikhtilās/ikhfāʾ) — full blocker audit deferred.
- **Ya'qub (Ruways and Rawh) has specific, limited idghāmāt** (not the general Susi rule): e.g., `وَٱلصَّاحِبِ بِٱلْجَنبِ` (4:36, bāʾ→bāʾ), `لَا قِبَلَ لَهُم` (27:37? bāʾ→bāʾ? verify word), `أَتُمِدُّونَنِ` (27:36, nūn→nūn with ghunnah; Q2 27:36 shows both Ya'qub rawis "نون مشددة"), `تَتَمَارَىٰ` (53:12? tāʾ→tāʾ in waṣl), `ثُمَّ تَتَفَكَّرُوا` (34:46? Ruways), `فَلَا أَنسَابَ بَيْنَهُمْ` (23:101, Ruways bāʾ→bāʾ), and Ruways-only kāf→kāf at `نُسَبِّحَكَ كَثِيرًا`, `وَنَذْكُرَكَ كَثِيرًا`, `إِنَّكَ كُنتَ` (Taha; verify exact words). Q2 2:77 shows Ya'qub iẓhār (not general kabīr). **Medium**; implement as profile-gated fixed word positions (not general detector) in MVP; defer full list/audit.

#### 2.4.2 Idghām ṣaghīr and reader-specific idghām

**Shared core (all 20):** nūn sākinah/tanwīn into `ي ر م ل و ن` (with ghunnah except l/r; see Khalaf exception); ikhfāʾ at 15 letters; iqlāb before bāʾ; iẓhār at throat letters; mīm sākinah before mīm (shafawī); ikhfāʾ shafawī before bāʾ; lām shamsiyyah; standard mutamāthilayn/mutaqāribayn/mutajānisayn. No riwayah-specific shafawī difference was substantiated; keep baseline. High for shared core; Medium for phrase-level edge cases.

**Key reader/rawi-specific idghām table (concrete vectors, all data-backed where marked):**

| Vector | What happens | Reader/rawi set | Confidence |
|---|---|---|---|
| **Nūn/tanwīn into wāw/yāʾ** (e.g., 2:125 `مُصَلًّى وَعَهِدْنَا`; 3:75 `بِقِنطَارٍ يُؤَدِّهِ`; 41:44 tanwīn→wāw; 14:19 `إِن يَشَأْ`; 12:64 `حَافِظًا وَهُوَ`) | **Idghām without ghunnah** (`idghaam_no_ghunnah` on nūn/tanwīn source) | **Khalaf ʿan Hamza only** (252 entries in Q2, e.g., 2:125, 3:75, 14:19, 41:44, 69:??) | High (Q2 + QD1 + web) |
| same | Idghām **with ghunnah** (`idghaam_ghunnah`) | All other 19 (incl. Khallad; Hafs) | High |
| **68:1 `ن وَٱلْقَلَمِ`** | idghām nūn→wāw with ghunnah | Shu'bah, Hisham, Ibn Dhakwan, Kisa'i both, Khalaf al-Ashir both, Ya'qub both; **Warsh khulf** (idghām/izḥār, izḥār famous) | High/Medium |
| same | **sakt** on nūn | Abu Ja'far both | High |
| same | iẓhār | Hafs, Hamza both, Qalun, Bazzi, Qunbul, Duri, Susi | High |
| **36:1 `يس وَٱلْقُرْءَانِ`** | idghām sīn→wāw | Hamza both, Kisa'i both, Khalaf al-Ashir both, Shu'bah, Rawh, Ruways, Ibn Amir both, Warsh | High/Medium (Q2 36:1) |
| same | iẓhār sīn (+ fatḥ yāʾ; imala for some) | Hafs, Qalun, Susi, Duri; Bazzi/Qunbul with `القران` deletion | High/Medium |
| **83:14 `بَلْ رَانَ`** | idghām lām→rā no sakt (`idghaam_no_ghunnah` on ل) | All 19 non-Hafs (incl. Shu'bah, Hamza both, Kisa'i both, Abu Ja'far both, Ya'qub both, Khalaf al-Ashir both, Warsh, Qalun, Bazzi, Qunbul, Duri, Susi, Hisham, Ibn Dhakwan); 7 of them also imala alif of ران | High (Q2) |
| same | sakt + iẓhār | Hafs (legacy pause code 6; no idghām) | High |
| **75:27 `مَنْ رَاقٍ`** | idghām nūn→rā no sakt | All 19 non-Hafs | High (Q2) |
| same | sakt + iẓhār | Hafs | High |
| **67:3 `هَلْ تَرَىٰ`** | idghām lām→tā + imala rā/alif | Abu Amr both (Duri/Susi), Hamza both, Kisa'i both; Hisham idghām + fatḥ | High/Medium (Q2 67:3) |
| same | iẓhār lām + imala rā/alif | Khalaf al-Ashir both | High/Medium |
| same | iẓhār + taqlil / fatḥ | Warsh (taqlil); all others (fatḥ) | High/Medium |
| **3:81 `وَأَخَذْتُمْ`** (and other sākin dhāl into tā: `عُذْتُ`, `فَنَبَذْتُهَا`, `اتَّخَذْتُمْ`) | idghām dhāl→tā (`idghaam_mutajanisayn` on ذ) | Qalun, Warsh, Duri, Susi, Hisham, Ibn Dhakwan, Shu'bah, Hamza both, Kisa'i both, Abu Ja'far both, Rawh, Khalaf al-Ashir both (17/20) | High (Q2 3:81; eshia) |
| same | iẓhār dhāl | Hafs, Ruways, Bazzi, Qunbul (Bazzi/Qunbul + ṣilat mīm) | High |
| **2:125 `وَإِذْ جَعَلْنَا`** | idghām dhāl→jīm | Duri, Susi, Hisham | High (Q2 2:125) |
| same | iẓhār dhāl | Qalun, Warsh, Bazzi, Qunbul, Ibn Dhakwan, Shu'bah, Hafs, Hamza both, Kisa'i both, Abu Ja'far both, Ya'qub both, Khalaf al-Ashir both | High |
| **Thāʾ into tā** (`أُورِثْتُمُوهَا`, `لَبِثْتَ`, `لَبِثْتُمْ`; 7:43/43:72; 7:176 `يَلْهَث ذَّلِكَ`) | idghām thāʾ→tā; Hamza/Kisa'i also `يلهث ذلك` idghām | Abu Ja'far both (`لبثتم`, `أخذتم`, `عذت`), Kisa'i both, Hamza both, Khalaf al-Ashir? (eshia says Hamza/Kisa'i; Abu Ja'far only thāʾ/dhāl; verify), others vary | Medium/High (eshia p.963/965/969) |
| **`يَرِدْ ثَوَابَ`**, **`كهيعص ذِكْرُ`** (dāl into thāʾ/dhāl) | idghām | Hamza both, Kisa'i both, Khalaf al-Ashir? (eshia 965/969/966); Khalaf al-Ashir dāl in 8 letters and dāl into thāʾ (eshia 966/967) | Medium |
| **Hisham dhāl in other letters / lām of هل وبل in ت/ث/ز/س** | reported idghām | Hisham (prior research Medium; Q2 67:3 confirms ل→ت; verify full set) | Medium |
| **Abu Ja'far dhal/thā into tā** | idghām `أَخَذْتُم`, `لَبِثْتُم`, `عُذْتُ`; exceptions `يَلْهَثْ ذَلِكَ` iẓhār and `ارْكَبْ مَعَنَا` iẓhār | Abu Ja'far both | Medium/High (eshia p.963; web) |
| **Abu al-Harith lām→dhāl in `وَمَنْ يَفْعَلْ ذَٰلِكَ` (6 places)** | idghām | **Abu al-Harith only**; Duri al-Kisa'i and all others iẓhār | Medium/High (eshia p.969; W1) |
| **Hamza/Kisa'i/Khalaf al-Ashir dāl of قد (8 letters), tāʾ al-taʾnīth (6 letters), lām of هل/بل etc.** | idghām lists from eshia | Hamza both, Kisa'i both, Khalaf al-Ashir both; rawi khulf details (Khallad 5-letter dhāl, etc.) | Medium (defer full catalog) |
| **Ibn Kathir (Bazzi/Qunbul)** | abstains from mutaqārib idghām; iẓhār of dhāl of إذ (6 letters), dāl of قد (8), tāʾ al-taʾnīth (6), lām of هل/بل, nūn of يس/ن, thāʾ of يلهث ذلك; Bazzi assimilates nūn→mīm in طسم; Bazzi shaddas present tāʾ in 31 places; Qunbul assimilates bāʾ→mīm in اركب معنا | Bazzi/Qunbul specifics | Medium (eshia p.962) |
| **Bāʾ in fāʾ five places** (`إِنْ تَعْجَبْ فَعَجَبٌ` 13:5; `وَمَنْ لَمْ يَتُبْ فَأُولَٰئِكَ` 49:11; `ٱذْهَبْ فَمَن` 17:63; `فَٱذْهَبْ فَإِنَّ` 20:97; `أَوْ يَغْلِبْ فَسَوْفَ` 4:74) | idghām bāʾ→fāʾ (Khallad); iẓhār (Khalaf) | Hamza rawi split; Kisa'i both also idghām bāʾ in fāʾ (eshia p.969) | Medium |
| **`يُعَذِّبُ مَن`** / **`ٱرْكَب مَّعَنَا`** / **`يَلْهَث ذَّلِكَ`** / **`نَخْلُقكُّم`** | small idghām/mutaqārib details | Hamza/Kisa'i/Khalaf al-Ashir variants (eshia) | Medium/Low (defer) |

Notes: the phrase "no two riwayah profiles identical" can be satisfied without gating every idghām variant; MVP gates only the High rows. Full idghām catalogs (dāl قد, tāʾ al-taʾnīth, lām هل/بل, dhāl إذ letter sets, blockers) are deferred with sources recorded (§2.16).

#### 2.4.3 Idghām shafawī

- Mīm sākinah before mīm, and mīm before bāʾ (ikhfāʾ shafawī), are shared across all 20; no riwayah-specific difference substantiated. High (subject to standard trigger invariants).

---

### 2.5 Ikhfāʾ, iqlāb, iẓhār

- **Shared baseline**: nūn sākinah/tanwīn before 15 ikhfāʾ letters; iqlāb before bāʾ; iẓhār at throat letters `ء ه ع ح غ خ`; mīm sākinah before bāʾ ikhfāʾ shafawī. All 20 except Abu Ja'far share the standard throat iẓhār. High.
- **Abu Ja'far (both) — ikhfāʾ at khāʾ and ghayn with ghunnah** (unique among the 20):
  - Positive vectors (Hafs refs): **10:15 `بِقُرْءَانٍ غَيْرِ`** (tanwīn before ghayn → `ikhfa` on tanwīn/nūn source; Hafs iẓhār); **11:103 `لِمَنْ خَافَ`** (nūn sākin before khāʾ → `ikhfa`; Hafs iẓhār); **20:101 `وِزْرًا خَالِدِينَ`** (tanwīn before khāʾ → `ikhfa`; Hafs iẓhār); **11:46 `عَمَلٌ غَيْرُ`**, **11:84 `إِلَٰهٍ غَيْرُهُ`**, **24:27/24:29 `بُيُوتًا غَيْرَ`**, **14:14 `لِمَنْ خَافَ`** (Q2 entries).
  - Exceptions (iẓhār): `إِن يَكُنْ غَنِيًّا` (4:135), `فَسَيُنْغِضُونَ` (17:51), `وَالْمُنْخَنِقَةُ` (5:3); khulf reported for some (eshia p.963 says these three are iẓhār; qiraat dataset may show khulf; mark **Medium** for exceptions).
  - Expected effect: `ikhfa` flag on the source nūn/tanwīn (same flag as standard ikhfāʾ; profile trigger set adds خ/غ); no new rule bit required; `rule_metadata` may record target letter. Negative: all other 19 must not set `ikhfa` before خ/غ (they read iẓhār).
  - Confidence: High for principle and Q2 examples; Medium for exceptions. Sources: eshia p.963; Q2 10:15/11:46/11:61/11:84/11:103/14:14/20:101/23:23/24:27/24:29; web search summary.

---

### 2.6 Qalqalah

- Five letters `ق ط ب ج د`; qalqalah ṣughrā when sākin in waṣl, kubrā at stop. No riwayah-specific difference substantiated across all 20; keep shared rule and trigger invariants. High.

---

### 2.7 Tafkhīm / tarqīq

#### 2.7.1 Rāʾ

- **Hafs baseline**: contextual tafkhīm/tarqīq as in `sifat_editor.py:95-150` (fatha/damma heavy, kasra light; sākin rules; `يسر` at stop; istiʿlāʾ exceptions).
- **Warsh (Azraq) extra tarqīq**: rāʾ with fatha/damma when preceded by (i) lāzima kasra, (ii) sākin yāʾ, or (iii) a sākin consonant (not istiʿlāʾ) preceded by kasra. Vectors: **4:35 `خَبِيرًا`** (Warsh rāʾ `isti'la` sifat bit = 0/tarqīq; Hafs = 1/tafkhīm); **52:37 `ٱلْمُصَيْطِرُونَ`** (Warsh ṣād + tarqīq rāʾ; Hafs sīn + tafkhīm rāʾ; Q2 52:37); exceptions tafkhīm: after istiʿlāʾ (ص/ق/ط), foreign proper names (**2:124 `إِبْرَٰهِـۧمَ`**), repeated rāʾ (`مِدْرَارًا`, `فِرَارًا`), six disputed words (`ذِكْرًا`, `سِتْرًا`, `حِجْرًا`, `أَمْرًا`, `وِزْرًا`, `صِهْرًا`; tafkhīm preferred), `حَيْرَان` (tarqīq preferred). High for principle and 4:35/2:124/52:37; Medium for full exception list.
- **Others**: no extra rāʾ tarqīq found (Hamza both, Kisa'i both, Khalaf al-Ashir both, Abu Ja'far both, Ya'qub both, Qalun, Bazzi, Qunbul, Duri, Susi, Hisham, Ibn Dhakwan, Shu'bah). Standard tafkhīm/tarqīq applies. Medium that no hidden exception exists; e.g., 52:37 Hamza both read ṣād (ishmām zāy) + tafkhīm rāʾ; Kisa'i/Abu Ja'far/Ya'qub/Khalaf al-Ashir read ṣād + tafkhīm rāʾ (Q2 52:37). High.
- **Imala of rāʾ** in words like `تَرَىٰ`/`أَعْمَىٰ`/`مَجْرَىٰهَا` interacts with sifat/imala flags (§2.8); e.g., 67:3 imala rāʾ+alif for Abu Amr, Hamza, Kisa'i; Warsh taqlil; Khalaf al-Ashir imala; Hisham fatḥ. Medium/High.

#### 2.7.2 Lām of the Divine Name

- Shared rule all 20: tafkhīm after fatha/damma, tarqīq after kasra; `ٱللَّهُمَّ` natural-madd carrier behavior applies universally (madd length via policy). High.
- Kisa'i/Qalun etc. no special lām-of-Allah difference found; note **Warsh taghlīz** does not apply to the Divine Name beyond standard rules; **Hamza/Kisa'i tarqīq of lām in 27:36 `ءَاتَىٰنِ ٱللَّهُ`**? Q2 27:36 says Kisa'i both tarqīq lām of Allah after kasra (standard: preceded by kasra in `آتاني`? yes standard tarqīq). No difference.

#### 2.7.3 Lām taghlīẓ (Warsh only)

- Warsh thickens a fatḥa lām (light or geminated) preceded by ص/ط/ظ when the preceding letter is fatḥa/shadda/sukūn. Vectors: **2:3 `ٱلصَّلَوٰةَ`** (local 2:2 for Warsh; lām after ṣād: `lam_taghliz` + contextual `isti'la` bit = 1; Hafs: no flag/bit 0); **2:125 `مُصَلًّى`** (local 2:124; Q2 2:125 says Warsh taghlīz lām; Hafs/Kisa'i? others tarqīq); **111:3 `سَيَصْلَىٰ`** (Q2 says Warsh tarqīq lām + taqlil alif — **conflict/exception**: verify; do not gate 111:3 taghlīz until checked). Conditions/negatives: no taghlīz if lām has kasra/damma/sukūn (e.g., **108:2 `فَصَلِّ`** lām kasra: no flag for any), if ص/ط/ظ follows lām, or preceding letter is not fatḥa/sākin; disputed cases with intervening alif (`فَطَالَ`, `فَصَالًا`) and waqf-sākin lām (defer). High for core 2:3/2:125/108:2; Medium for disputed/111:3; full exception list deferred.

#### 2.7.4 Ishmām of ṣād and other letter-level tafkhīm

- **Hamza (Khalaf)**: ishmām of ṣād toward zāy in every `ٱلصِّرَٰط`/`صِرَٰط` (Khalaf; Khallad khulf/only first Fatiha face per eshia; Q2 1:7 shows Khalaf ishmām, Khallad ṣād), and in `ٱلْمُصَيْطِرُونَ` (52:37; Khalaf ishmām; Khallad khulf; Q2/QD1), and every sākin ṣād before dāl (12 places: `مَنْ أَصْدَقُ`, `يُصْدِفُونَ`, `تَصْدِيَةً`, `تَصْدِيقَ`, `فَاصْدَعْ`, `قَصْدُ ٱلسَّبِيلِ`, `يُصْدِرَ ٱلرِّعَاءُ`...). Expected effect: sifat/ishmam metadata on the ṣād (not a new letter; qiraat text writes "صاد مشماة زايا"); `ishmam` flag + `ishmam_kind="sad_zay"`; Hafs/Hamza? Hafs reads ṣād pure in الصراط; for 52:37 Hafs reads sīn. Confidence High/Medium (eshia 965; Q2; QD1).
- **Kisa'i (both)** and **Khalaf al-Ashir (both)**: ishmām ṣād before dāl (like Hamza) in the 12 places; Kisa'i also ishmām of `قِيل` (see §2.10); does Kisa'i do ishmām in الصراط? Eshia p.969 lists only ishmām of letters/verbs and ṣād before dāl; Q2 1:7 Kisa'i is plain ṣād. **Medium**.
- **Hamza/Kisa'i/Khalaf al-Ashir** ishmām of vowel in verbs `قِيلَ`, `غِيضَ`, `جِيءَ`, `حِيلَ`, `سِيقَ`, `سِيءَ`, `سِيئَتْ` etc.: Kisa'i both, Hamza? (Q2 75:27 ishmām قيل for Ruways, Kisa'i both, Hisham; Hamza not listed; eshia says Kisa'i does ishmām in these verbs; Hamza? eshia Hamza doesn't mention? Actually eshia 965 Hamza not list ishmām قيل; so Kisa'i both + Hisham + Ruways for قيل; Kisa'i for other verbs). Expected: `ishmam` flag on qāf/yāʾ etc. + metadata `ishmam_kind="vowel_mix"`; no haraka change? The vowel is between kasra and damma (ishmām = mix); represent via metadata/flag rather than changing to pure damma. Medium/High for قيل via Q2 75:27.

---

### 2.8 Imāla and taqlīl

#### 2.8.1 General reader sets (summary)

| Reader/rawi | Imāla / taqlīl character | Core vectors (examples) |
|---|---|---|
| **Hafs** | only **11:41 `مَجْر۪ىٰهَا`** imala (marker `۪`; existing legacy `imala` on rāʾ); no taqlīl | 11:41 `imala`; 114:1 fatḥ; 2:2 `هُدًى` fatḥ; 17:72 fatḥ |
| **Warsh** | **taqlīl** (imala ṣughrā) of final alifs / `ذوات الياء`/`ى`/dagger alif: 2:2 `هُدًى`, `ٱلْهَدَى`, `ٱلدُّنْيَا`, `مُوسَى`, `عِيسَى`, `يَحْيَى`, `بَلَى`; 11:41 `مَجْرَىٰهَا` taqlīl; obligatory taqlīl e.g. `ٱلْكَـٰفِرِينَ`? (qiraat says *للْكَافِرِينَ* at 2:24 Warsh taqlīl, yes), two faces `ٱلْجَار`, `جَبَّارِين`; full imala in `ٱلتَّوْرَاة` (and `ٱلْكِبَر`? verify) | 2:2 `taqlil`; 11:41 `taqlil`; 17:72 `taqlil` (Q2 says Warsh 6 with taqlil or fath two faces); 2:24 taqlil; 114:1 fatḥ; 52:37 tarqiq rāʾ |
| **Qalun** | mostly fatḥ; specific imala `هَارٍ` 9:109 (Q2: imala), `ٱلتَّوْرَاة` fatḥ/taqlīl, `كهيعص` hāʾ/yāʾ fatḥ/taqlīl (Q2 19:1 says Qalun fatḥ hāʾ/yāʾ); 11:41 fatḥ | 9:109 `هَارٍ` imala (Q2; prior [S37] Medium); 19:1 fatḥ (Q2); 11:41 fatḥ |
| **Bazzi, Qunbul** | no imāla/taqlīl (fatḥ everywhere in Q2 vectors: 17:72, 114:1, 11:41, 19:1, 10:1, 67:3) | High/Medium |
| **Duri ʿan Abi Amr** | pure **imala of `ٱلنَّاسِ`** (genitive; 114:1, 2:125, 10:2, 2:185,...); imala in some words (`مَجْرَىٰهَا` 11:41, 10:32 `فَأَنَّى`, 10:16 `أَدْرَاكُم`? Q2, `ٱلنَّار`, `هَارٍ`, `لِلْكَافِرِينَ` 2:24 etc.); taqlīl some words/verse endings; Q2 2:24/9:109/10:6/10:45/114:1 | 114:1 `imala` on alif of الناس; 11:41 imala; 7:44 `ٱلنَّار` imala; 2:24 imala; 9:109 هار imala; many others |
| **Susi ʿan Abi Amr** | similar Abu Amr taqlīl/imala set but **no Duri's pure imala of الناس** (Q2 114:1 Susi fatḥ); Q2 shows Susi imala in 7:44 النار, 2:24 للكافرين, 9:109 هار, 10:6 النهار, 11:41 مجراها; taqlīl in e.g. 12:5 رؤياك, 12:19 بشرى, 10:32? (Q2 10:32 only Duri taqlil) | 114:1 fatḥ; 11:41 imala; 10:6/10:45 etc. imala; 12:19 taqlil; Medium for full list |
| **Shu'bah** | imala in specific words: **17:72 `أَعْمَىٰ`**, **83:14 `رَانَ`**, **10:1 `الر`** (Q2), 19:1 `كهيعص` hāʾ+yāʾ (Q2), 20:1 `طه` ṭāʾ+hāʾ (Q2), 36:1 `يس` yāʾ (Q2), `هَارٍ` 9:109, `أَدْرَاكُم`? and more; Medium for full list | Q2 17:72, 83:14, 10:1, 19:1, 20:1, 36:1, 9:109 |
| **Hisham** | imala in specific words/endings: Q2 shows `إِنَاهُ` 33:53 imala, `الر` 10:1 ra imala, `كهيعص` ya imala, `طس`?/`طه`? (Q2 20:1 Hisham fatḥ), `جَاء`? Q2 3:81 Hisham? group for جاء: Ibn Dhakwan imala, Hisham fatḥ; `النار`? Q2 7:44 Hisham fatḥ; Medium for full list | 33:53 `إِنَاهُ` imala (Q2); 10:1 الر imala; 19:1 ya imala; 11:41 fatḥ; 17:72 fatḥ |
| **Ibn Dhakwan** | imala in some words: Q2 `جَاءَ` (10:13, 10:47 etc.) with madd 4; `ٱلر` 10:1 ra; `كهيعص` ya; 9:109 `هَارٍ` (Q2 duplicate/khulf); Medium | 10:13 `جَاءَتْهُمْ` imala (Q2); 10:47 `جَاءَ`; 10:1; 33:53 إناه? Q2 33:53 group1 includes Hamza/Kisa'i/Khalaf/Hisham, not Ibn Dhakwan; so no |
| **Hamza (both)** | extensive **imala kubrā** of `ذوات الياء`, feminine alifs on 5 patterns, verse-final alifs in 11 surahs, `رَأَى/رَأَا`, `ٱلتَّوْرَاة`, `رَان`, `شَاء/جَاء` (ʿayn), alif between two rāʾs, muqattaat; 11:41, 17:72, 83:14, 33:53, 67:3, 52:37? (52:37 no alif), etc.; no taqlīl. See eshia p.965 for full list; 10:1/19:1/20:1/36:1 table. | Q2 vectors plus eshia p.965; High for core categories, Medium for exhaustive list |
| **Kisa'i (both)** | extensive imala like Hamza, plus own lists (خطايا, رؤيا, التوراة, هار, البوار, القهار, alif between rāʾs, etc.); **Duri al-Kisa'i alone** imala of alif before final kasra rāʾ (2:24 `لِلْكَافِرِينَ`, 7:44 `ٱلنَّار`, 9:109 `هَارٍ`? both Kisa'i? Q2 9:109 هار both Kisa'i), `مَثْوَايَ` (Duri?), etc.; **hāʾ al-taʾnīth imala at waqf** (both; see 2.8.2) | Q2 2:24, 7:44, 11:41, 17:72, 83:14, 33:53, 19:1, 20:1, 36:1, 67:3; eshia p.969; High/Medium |
| **Abu Ja'far (both)** | Q2 shows fatḥ in 17:72, 11:41, 114:1, 19:1, 20:1, 10:1; eshia says `مَجْرها` fatḥ without imala; **no imala/taqlil found**; medium confidence no hidden exception | 11:41/17:72/114:1 fatḥ |
| **Ya'qub (Ruways/Rawh)** | mostly fatḥ (11:41, 17:72, 114:1, 10:1, 19:1, 20:1 Q2); **Ruways imala in `لِلْكَافِرِينَ` 2:24** (Q2; rawi-level; verify); Rawh fatḥ; **Medium/verify**; otherwise no imala found | 2:24 Ruways imala vs Rawh fatḥ (Q2; verify) |
| **Khalaf al-Ashir (both)** | extensive imala like Hamza/Kisa'i: Q2 10:1, 11:41, 17:72, 19:1, 20:1, 36:1, 33:53, 67:3, 83:14; eshia p.966/967 gives detailed list; exceptions/fatḥ list included (لدى/إلى/حتى/على/ما زكى etc.) | Q2 + eshia; High/Medium |
| **Ishaq, Idris** | same imala profile as Khalaf al-Ashir (Q2 entries group them together); Ishaq/Idris differences are elsewhere (khulf/sakt), not imala | High/Medium |

#### 2.8.2 Specific vectors, carrier rule, and special cases

**Carrier convention (extended layout):** `taqlil`/`imala` flag sits on the **long-ā carrier** (the alif/ى/dagger alif `ٰ` that realizes the long vowel), not on a consonant; for Hafs legacy `imala` remains on rāʾ of 11:41 as before (freeze). Optional metadata may record `imala_rā=True` when classical imala applies to rāʾ and alif. Use this single carrier rule for tests across non-Hafs riwayat (and document for Warsh `مجراها`: Q2 text is `مُجْرِيهَا`/`مُجْرَاهَا`; carrier is the alif/ى; verify exact glyph in each text).

- **11:41 `مَجْرَىٰهَا`** (Hafs `مَجْر۪ىٰهَا`): Hafs legacy `imala` on r; **Hamza both, Kisa'i both, Khalaf al-Ashir both** `imala` on carrier (Q2 says imala rāʾ+alif; Duri/Susi also imala per Q2); **Warsh** `taqlil`; **Qalun, Bazzi, Qunbul, Hisham, Ibn Dhakwan, Shu'bah, Abu Ja'far, Ya'qub** fatḥ (no flag). High for Hafs/Warsh/Hamza/Kisa'i/Khalaf al-Ashir/Qalun/Bazzi/Qunbul/Shu'bah/Abu Ja'far/Ya'qub; **conflict for Susi** (qiraat says imala, KFGQPC marker says taqlil) — verify before hard-gating Susi degree.
- **17:72 `أَعْمَىٰ`**: imala on ى of `أَعْمَىٰ` for **Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both**; taqlil for **Warsh**; fatḥ others (Q2). High.
- **114:1 `ٱلنَّاسِ`**: imala on alif of الناس for **Duri ʿan Abi Amr only**; all other 19 fatḥ (Q2 114:1). High.
- **83:14 `رَانَ`**: imala on alif for **Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both**; fatḥ for others incl. Warsh/Qalun/Hafs/Duri/Susi/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub (Q2 83:14). High (combined with idghām).
- **33:53 `إِنَاهُ`**: imala on alif for **Hamza both, Kisa'i both, Khalaf al-Ashir both, Hisham**; taqlil for **Warsh**; fatḥ for Hafs, Qalun, Bazzi, Qunbul, Duri, Susi, Ibn Dhakwan, Shu'bah, Abu Ja'far, Ya'qub (Q2 33:53). High/Medium.
- **10:1 `الر`** (muqattaat): table in §2.2.6; imala rāʾ for 11 rawis, Warsh taqlil, fatḥ for Hafs/Qalun/Bazzi/Qunbul/Ya'qub + Abu Ja'far (with sakt). Medium/High.
- **9:109 `هَارٍ`**: imala for **Qalun, Duri, Susi, Ibn Dhakwan (khulf/duplicate in Q2), Shu'bah, Kisa'i both**; Warsh taqlil; fatḥ for Hafs, Bazzi, Qunbul, Hisham, Hamza both, Abu Ja'far, Ya'qub, Khalaf al-Ashir (Q2 9:109). Medium (duplicate khulf for Ibn Dhakwan).
- **2:24/2:34 `لِلْكَافِرِينَ`**: imala for **Duri, Susi, Ruways, Duri al-Kisa'i** (Q2 2:24; Ruways rawi-level), Warsh taqlil; fatḥ for others incl. Hamza, Kisa'i Abu al-Harith, Hafs, Khalaf al-Ashir. Medium/verify for Ruways.
- **7:44/9:109 `ٱلنَّار`**: imala for Duri, Susi, Duri al-Kisa'i; Warsh taqlil; fatḥ others (Q2). Medium/High.
- **Qalun `ٱلتَّوْرَاة` / `كهيعص` / `هَارٍ`**: Qalun has optional/fatḥ faces; 19:1 Q2 says Qalun fatḥ; 9:109 Qalun imala; `التوراة` fatḥ/taqlil per prior research [S37] Medium. Expose optional faces; do not hard-code one face.
- **Duri al-Kisa'i unique imala** before final kasra rāʾ (e.g., `ٱلنَّار`, `لِلْكَافِرِينَ`, `ٱلْجَار` in Nisa two places, `جَبَّارِينَ` etc.) — Q2 2:24/2:34/7:44/9:109 confirms; Abu al-Harith fatḥ in these; Medium/High.
- **Kisa'i hāʾ al-taʾnīth imala at waqf**: Kisa'i (both) stops on tāʾ marbūṭa as hāʾ with imala of the preceding letter under conditions: after 15 letters `فجثت زينب لذود شمس` (e.g., `رَحْمَة`, `ثَلَاثَة`, `بَلْدَة`, `نِعْمَة`, `خَشْيَة`, `جَنَّة`) unconditionally (as long as not after the ten istiʿlāʾ/other letters `حق ضغاط عص خظا`); after `أكهر` (hamza, kāf, hāʾ, rāʾ) only if preceded by kasra/sākin yāʾ (`ٱلْمَلَائِكَة`, `مِائَة`, `وَجْهَهُ`, `لَعِبْرَة`, `سِدْرَة`, `فَاكِهَة`, `خَاطِئَة`); not after `حق ضغاط عص خظا` (`بَسْطَة`, `مَوْعِظَة`, `خَصَاصَة`, `قَبْضَة`, `ٱلصَّاخَّة`, `ٱلْحَاقَّة`, `ٱلصَّلَاة`, `ٱلزَّكَاة`, `ٱلْحَيَاة`). This is a **waqf-only** rule (secondary variants); expected `imala` on pre-hāʾ letter/hāʾ carrier in stop variant + metadata `stop_imala_ha_tanith`. **Medium**, defer full implementation or gate a small verified subset (e.g., `رَحْمَة` stop). Sources: [W7] (quranpedia 107/1/253; 91/1/246; إبراز المعاني; الوجيز); Arabic Wikipedia Kisa'i; eshia p.969.
- **Muqattaat imala**: see §2.2.6 (Medium; full list deferred, 10:1/19:1/20:1/36:1 core vectors).
- **Hamza/Kisa'i/Khalaf al-Ashir full lists**: eshia p.965/969/966–967 give detailed categories and exception lists; implement core categories/examples in MVP, full word lists deferred/Medium. Important: do not apply Warsh `taqlil` to Hamza/Kisa'i/Khalaf al-Ashir (they use full imala) and do not apply Hafs's single marker rule.

#### 2.8.3 Optional faces (khulf) examples

- Warsh 17:72: taqlil or fatḥ (Q2 shows Warsh 6 with taqlil and with fatḥ); Warsh `ٱلْجَار`, `جَبَّارِين`, `ذِكْرًا/سِتْرًا...` (ra); Qalun `ٱلتَّوْرَاة`/`كهيعص`/`هَار`; Hisham/Ibn Dhakwan some imala words; Duri/Susi taqlil/imala variants; Qunbul `الصراط` sīn/ṣād; Warsh 68:1 idghām/izḥār; Idris khulf (7:138, 8:59, 22:39, 24:57); Ishaq/Idris sakt routes; Hamza/Khallad sakt khulf; Hisham hāʾ kinaya khulf. Represent all in `optional_faces`/`khulf` metadata with base face documented; **no optional face may be asserted as mandatory** in tests.

---

### 2.9 Ṣilah and hāʾ / mīm al-jamʿ relations (summary of all hāʾ facts)

- **Ṣilat mīm al-jamʿ**: see §2.2.7 (Bazzi/Qunbul + Abu Ja'far always 2; Qalun optional; Warsh before hamza 6; all others none).
- **Hāʾ al-kināya standard rule**: hāʾ pronoun between two moving letters takes ṣilah (wāw after ḍamma, yāʾ after kasra) with 2 counts; the Uthmani text carries small `ۥ/ۦ` glyphs which the current parser treats as letters/madd carriers. **Ibn Kathir (Bazzi/Qunbul) extends ṣilah after a sākin** (e.g., 2:2 `فِيهِ هُدًى`; 25:69 `فِيهِ مُهَانًا`, Q2; eshia p.962). **Hafs** does not generally connect after sākin, **except** 25:69 `فِيهِ مُهَانًا` (2-count ṣilah; local quran.json has `ۦ`). All others standard (no ṣilah after sākin; e.g., 2:2/25:69 no silah). High for 2:2/25:69; Medium for full Ibn Kathir sākin contexts.
- **Key-word table (ha kinaya; from Q2 + QD1; local ayah mappings per §3.1/§D):**

| Word (Hafs ref) | Reader/rawi faces |
|---|---|
| **3:75 `يُؤَدِّهِۦٓ إِلَيْكَ`** (and 4:115 `نُوَلِّهِ`/`نُصْلِهِ`, 3:145 `نُؤْتِهِ`) | Hafs: kasra + ṣilah 4–5; Warsh: kasra + ṣilah 6 (Q2; Warsh text `يُوَدِّهِۦٓ`); Bazzi/Qunbul: kasra + ṣilah 2; **Kisa'i both, Ibn Dhakwan, Khalaf al-Ashir both: kasra + ṣilah 4**; Qalun, Hisham (also silah4 face), Ya'qub both: kasra **no ṣilah**; **Shu'bah, Duri, Susi, Hamza both, Abu Ja'far both: sukūn** (`ha_kinaya_sukun`); Abu Ja'far both word with wāw (`يُوَدِّهْ`, Q2); Hafs local quran.json has `ۦ` and madd_munfasil at 3:75. High for groups, Medium for Hisham khulf and exact KFGQPC forms per riwayah. |
| **4:115 `نُوَلِّهِ` / `نُصْلِهِ`** (Hafs local 4:115; Warsh/Qalun/etc. local 4:114? check mapping) | Q2 4:115: sukūn: Shu'bah, Duri, Susi, Hamza both, Abu Ja'far both; kasra no ṣilah: Qalun, Hisham, Ya'qub both; kasra + ṣilah: Hafs, Warsh, Bazzi, Qunbul, Ibn Dhakwan, Kisa'i both, Khalaf al-Ashir both. Susi also ibdāl hamza in `ٱلْمُؤْمِنِينَ`→`ٱلْمُومِنِينَ` + idghām nūn→nūn (Q2 4:115; High/Medium). |
| **39:7 `يَرْضَهُ لَكُمْ`** | sukūn: Susi (and Duri? Q2 lists Duri both silah and sukun — khulf/duplicate; verify), Ibn Jammaz; ḍamma no ṣilah: Hafs, Qalun, Shu'bah, Hisham, Warsh, Hamza both, Ya'qub both; ḍamma + ṣilah: Bazzi, Qunbul, Ibn Dhakwan, Kisa'i both, Khalaf al-Ashir both, Ibn Wardan (Q2). High/Medium (Duri conflict). |
| **24:52 `وَيَتَّقْهِ`** | Hafs: qāf sukūn + hā kasra no ṣilah (unique qāf sukūn); sukūn: Duri, Susi, Shu'bah, Ibn Wardan, Khallad (and Khallad also silah face → khulf); kasra no ṣilah: Qalun, Rawh, Ruways, Hisham (Hisham also silah face); kasra + ṣilah: Khalaf ʿan Hamza, Khalaf al-Ashir both, Ibn Jammaz, Kisa'i both, Ibn Dhakwan, Bazzi/Qunbul, Warsh (Q2 24:52). Medium/High (rawi duplicates indicate khulf). |
| **7:111 & 26:36 `أَرْجِهْ`** | Hafs, Shu'bah, Hamza both: `أَرْجِهْ` (hā sukūn, no hamza); Qalun, Ibn Wardan: `أَرْجِهِ` kasra no ṣilah; Kisa'i both, Khalaf al-Ashir both, Warsh, Ibn Jammaz: kasra + ṣilah 2 (no hamza); Duri/Susi, Ya'qub both: `أَرْجِئْهُ` with hamza + ḍamma no ṣilah; Bazzi/Qunbul/Hisham: hamza + ḍamma + ṣilah; Ibn Dhakwan: hamza + kasra no ṣilah (Q2 7:111/26:36). High/Medium. |
| **25:69 `فِيهِ مُهَانًا`** | Hafs + Bazzi + Qunbul: ṣilah 2; all 17 others: kasra no ṣilah (Q2 25:69; local quran.json confirms Hafs `ۦ`). High. |
| **2:2 `فِيهِ هُدًى`** | Bazzi/Qunbul: ṣilah 2 (after sākin); Susi: idghām kabīr hāʾ→hāʾ; rest no ṣilah (Q2 2:2). High/Medium. |
| **90:7/99:7–8 `يَرَهُ`** | Hisham: hā sukūn; all others: ḍamma + ṣilah (Q2 99:7–8). High/Medium. |
| **20:75 `وَمَن يَأْتِهِ`** | Hafs, Kisa'i both, Khalaf al-Ashir both, Hamza Khallad, Ibn Dhakwan, Hisham, Duri, Qunbul, Bazzi: kasra + ṣilah 2; **Khalaf ʿan Hamza** same but idghām nūn→yāʾ without ghunnah; Qalun, Ruways: kasra no ṣilah; Susi: ibdāl hamza + hā sukūn (`يَاتِهْ`); Warsh + Abu Ja'far both: ibdāl hamza + kasra + ṣilah 2 (Q2 20:75). High/Medium. |
| **27:28 `فَأَلْقِهْ إِلَيْهِمْ`** | From web/classical summary: sukūn for Hamza, Abu Amr, Shu'bah, Hafs, Abu Ja'far; qasr for Qalun; ṣilah for others (Bazzi/Qunbul, Kisa'i, Khalaf, Warsh, Ya'qub? verify); Q2 has no 27:28 entry; **Medium/verify** | Medium |
| **`مَا أَنسَانِيهُ` 18:63, `عَلَيْهُ ٱللَّهُ` 48:10** | kasra of hāʾ for Kisa'i, Abu Ja'far, Khalaf al-Ashir (Q2/eshiya); verify others; Medium |
| **`ٱلْمُؤَدِّهِ`, `نُؤْتِهِ`, `نُوَلِّهِ`, `نُصْلِهِ`** | covered above; Hisham khulf; Ibn Dhakwan silah 4; full list of four words plus `فَأَلْقِهْ`, `أَرْجِهْ`, `يَتَّقْهِ`, `يَرْضَهُ`, `يَرَهُ`, `يَأْتِهِ` is the classical ten-word set | Medium/High |

- **Hāʾ pronoun ḍamma (`ha_kinaya_damma`)**:
  - **Hamza (both)**: ḍamm of hāʾ in three words wherever they occur: **`عَلَيْهِمْ`**, **`إِلَيْهِمْ`**, **`لَدَيْهِمْ`** (e.g., 1:7 Hafs ref; 10:11; 41:44). Q2 confirms Hamza both; eshia p.965; QD1 1:7. High.
  - **Ya'qub (both)**: ḍamm in those three **plus every hāʾ pronoun preceded by a sākin yāʾ** (dual/plural/feminine: `عَلَيْهِمْ`, `إِلَيْهِمْ`, `فِيهِمْ`, `أَيْدِيهِمْ`, `عَلَيْهِنَّ`, `فِيهِنَّ`, `عَلَيْهِمَا`, `فِيهِمَا`, `صَيَاصِيهِمْ`, `يَزْكِيهِمْ`, `بِجَنَّتَيْهِمْ` ...); singular `عَلَيْهِ/إِلَيْهِ` remains kasra; if the yāʾ is deleted (`وَإِن يَأْتِهِمْ`, `وَيَخْزِهِمْ`, `أَوَلَمْ يَكْفِهِمْ`, `فَاسْتَفْتِهِمْ`) → kasra, except **Ruways** reads ḍamma in some (خليهم، وقهم، يغنهم, etc.; verify/khulf). Q2 shows 129 distinct words for Ruways/Rawh, 383/375 occurrences; High for principle/examples 1:7, 10:9 `يَهْدِيهِمْ`, 2:6 `عَلَيْهِمْ`; Medium for full scope/exceptions (e.g., Ruways not in `وَمَن يُوَلِّهِمْ` 8:16; khulf in `وَيُلْهِهِمُ` 15:??, `وَقِهِمْ` 40:9, `يُغْنِهِمُ` 24:32? — words/verses verify).
  - **Khalaf al-Ashir**: does **not** follow Hamza's three-word ḍamma; reads kasra (qiraat 1:7/2:6: Khalaf al-Ashir in kasra group; eshia/web). Important rawi/qira'ah split. High/Medium.
  - **Before a sākin after the mīm**: classical rule (search summary): Hamza, Kisa'i, Khalaf al-Ashir read the hāʾ and mīm with ḍamma (`عَلَيْهِمُ ٱلذِّلَّة`, `إِلَيْهِمُ ٱثْنَيْن`); Abu Amr and Ya'qub read with kasra; others ḍamma of mīm only. **Medium/verify**; do not gate full corpus, gate only if verified text supports.
  - Expected effect: haraka slice of hāʾ becomes damma; new `ha_kinaya_damma` flag on hāʾ; no ṣilah letter unless the separate kinaya rule says so (Hamza standard: بين متحركين gets silah; after sakin no silah). Negative: Hafs/Khalaf al-Ashir/Qalun/Kisa'i etc. no `ha_kinaya_damma` on 1:7.
- **Hāʾ of `هُوَ/هِيَ` after waw/fāʾ/lām**: Kisa'i (both) and Abu Ja'far? read sukūn (`وَ هْوَ`, `فَهْيَ`, `لَهْوَ`) (eshia p.963 Abu Ja'far; p.969 Kisa'i; also Khalaf al-Ashir/Khalaf?); hamza? eshia p.965 Hamza says? maybe; include Medium/future if time.

---

### 2.10 Waqf/ibtidāʾ, hāʾ al-sakt, rawm/ishmām

#### 2.10.1 Shared waqf/ibtidāʾ (all 20; existing Hafs behavior as baseline)

- Shared stop rules: sukūn ʿāriḍ on final vowel/shadda; madd al-ʿiwaḍ for final fatḥatān (with/without seat); tāʾ marbūṭa → hāʾ sākinah; madd ʿāriḍ → `madd_246` 2/4/6; hāʾ ṣilah silenced; final yāʾ/wāw after matching vowel become madd carriers; qalqalah kubrā; undo cross-word assimilation; rāʾ/lām tafkhīm re-evaluation; un-silencing final alif before hamzat waṣl.
- Shared start rules: hamzat waṣl vocalization (fatha for definite article, kasr/ḍamm rules, classical exceptions), ibdāl of following sākin hamza, dropping cross-word idghām shadda.
- Keep Hafs behavior bit-identical (legacy code frozen); new riwayat wrap the engine and apply profile overrides.

#### 2.10.2 Riwayah-specific stop/start rules

| Rule | Reader/rawi | Example/effect | Confidence |
|---|---|---|---|
| **Waqf on hamza** | Hamza both; Hisham | huge chapter (§2.3.5); defer | Medium; deferred |
| **Hāʾ al-sakt** | **Hamza both**: hāʾ al-sakt `حِسَابِيهْ`/`كِتَابِيهْ` (69:20/25/26) retained in waṣl and waqf; other hāʾ al-sakt deleted in waṣl/retained in waqf (e.g., `لَمْ يَتَسَنَّهْ` 2:259, `فَبِهُدَاهُمُ ٱقْتَدِهْ` 6:90, seven places in al-Haqqa/Qari'a) | eshia p.965; **Medium** |
| **Hāʾ al-sakt at waqf** | **Ya'qub both**: stops with hāʾ al-sakt on `فِيمَ` (79:43?), `عَمَّ` (78:1), `مِمَّ` (86:5?), `لِمَ`/`لَمْ`? `بِمَ`, `وَهْوَ`, `وَهْيَ`, `عَلَيْهِنَّ`, `لَدَيَّ`, `إِلَيَّ`, `يَا أَسَفَىٰ`, `يَا حَسْرَتَىٰ`, `ثُمَّ` (list from [W3]/[W6]); `فَأَتِمُّوهُنَّ`/`فَأَتَمَّهُنَّ` with hāʾ al-sakt (verify word/verse) | **Medium**; implement small list as profile stop data (list/verify) |
| **Hāʾ al-sakt** | **Khalaf al-Ashir**: `لَمْ يَتَسَنَّهْ` (2:259), `فَبِهُدَاهُمُ ٱقْتَدِهْ` (6:90): hāʾ deleted in waṣl, retained in waqf; seven places in al-Haqqa/al-Qari'a retained in both | eshia p.966/967; **Medium** |
| **Waqf on `أَبَتِ`** | **Abu Ja'far (both)** stops on `يَا أَبَتِ` with hāʾ (`أَبَهْ`) wherever it occurs (12:4, 12:100, 19:42, 28:26, 37:102); Ibn Kathir (both?) on `يَا أَبَتِ` with hāʾ per eshia p.962 | eshia p.963, p.962; web; **Medium** |
| **Hāʾ al-taʾnīth imala at waqf** | **Kisa'i (both)** | §2.8.2; e.g., stop on `رَحْمَة` → imala pre-hāʾ; `ٱلْمَلَائِكَة` (after kāf with prior kasra) → imala; `ٱلصَّلَاة` → no imala | **Medium** |
| **Yāʾāt al-zawāʾid at waqf** | **Ya'qub both** proves all yāʾāt zāʾida in waṣl **and waqf**; **Ibn Kathir** proves many in both; **Hisham** khulf; others listed §2.11 | examples 27:36, 43:68, 89:15-16? etc. | Medium/High |
| **Naql stop/start** | Warsh | stop on acceptor restores sukūn; start on hamza restores vowel; no naql at stop | High (prior contract) |
| **Idghām kabīr stop/start** | Susi | stop clears `idghaam_kabeer` and restores source vowel; start drops target shadda | High (prior contract) |
| **Ṣilat mīm stop** | Bazzi/Qunbul/Abu Ja'far/Warsh (before hamza)/Qalun opt | stop on word ending mīm+ṣilah silences `ۥ` and clears `silat_mim_jam`/madd on م | High/Medium |
| **Taqlīl/imala at stop** | Warsh, Hamza, Kisa'i, Khalaf al-Ashir, Duri/Susi, etc. | preserve `taqlil`/`imala` in stop variants (do not convert to fatḥ); Warsh final `ى` taqlīl remains; interaction with madd al-ʿiwaḍ | High/Medium |
| **Lam taghlīz / Warsh rāʾ at stop** | Warsh | base `_reapply_sifat` uses Warsh rules (4:35 خبيرًا at stop remains tarqīq); waqf-sākin lām taghlīz two-face case deferred | High/Medium |
| **Stopping on `ٱلْأَوَّلِينَ`/`ٱلْأُخْرَى` etc. for Abu Ja'far** | Abu Ja'far | e.g., `عَادًا ٱلْأُولَىٰ` starting/stopping has special naql/hamzat-waṣl faces (three wajh; eshia p.963); `ٱللَّائِي` yāʾ deletion + stop tashīl/rawm/ibdāl; `رِدْءًا` → `رِدًا`; `مَحْيَايَ` sukun yāʾ + ishbāʿ; `أَيًّا مَّا` waqf | Medium; defer/optional |
| **Stop on `هَيْهَاتَ` / `فِيمَ` etc. (Ibn Kathir/Bazzi)** | Bazzi stops `هَيْهَاتَ` with hāʾ; Bazzi `فِيم/بِم/مِم/عَم/لَم` with/without hāʾ al-sakt | eshia p.962; Medium/future |
| **`ٱلَّذِي`/`ٱلَّذِينَ` etc. ya'at** | — | covered §2.11 | Medium |

#### 2.10.3 Rawm and ishmām stop styles (general) — deferred

- General rawm/isḥmām stop styles are not modeled for Hafs (README:298-300; `embedding.py:31-32`); rawm restricts madd ʿāriḍ to qaṣr, ishmām preserves 2/4/6; Hisham has lexical ishmām of qāf `قِيلَ`, Kisa'i/Ruways too (§2.7.4). **Deferred**; do not gate; keep legacy `ishmam` marker behavior for Hafs unchanged. Distinguish:
  1. lexical ishmām markers (`قِيل`, `صِرَاط`, `صَاد` before dāl),
  2. Hafs 12:11 `تَأْمَنَّا` marker `۫` (currently attached to next letter; legacy),
  3. stop-style rawm/ishmām axis (future).
  New `ishmam_kind` metadata solves conflation for extended layout; do not change Hafs legacy semantics.

---

### 2.11 Yāʾāt al-zawāʾid and yāʾāt al-iḍāfa

- **Yāʾāt al-zawāʾid** (extra yāʾs not in rasm; ~121 positions): reader classes (Shatibiyyah/Durrah): **Ibn Kathir (Bazzi/Qunbul) and Ya'qub (Ruways/Rawh) prove in both waṣl and waqf**; **Hisham** khulf (proves in both per one report); **Nafi (Qalun/Warsh), Abu Amr (Duri/Susi), Hamza (both), Kisa'i (both), Abu Ja'far (both) prove in waṣl only**; **Ibn Amir (Ibn Dhakwan)/Asim (Hafs/Shu'bah)/Khalaf al-Ashir (Ishaq/Idris) delete in both**; exceptions: **Hamza** proves only `أَتُمِدُّونَنِ` (27:36) in both; **Qunbul** special two positions (`ٱلتَّلَاقِ`/`ٱلتَّنَادِ` 40:?? verify); **Ruways** alone proves `يَا عِبَادِ فَٱتَّقُونِ` (39:16?) and Ra/Rawh differ on 43:68 `يَا عِبَادِ` (Q2: Ruways proves yāʾ sākin; Rawh deletes). | Web [W5]; Q2 27:36, 43:68; QD1; **Medium** for full list, High for 27:36/43:68 vectors.
- **Vectors**:
  - **27:36 `ءَاتَانِ ٱللَّهُ`**: readers who prove yāʾ: Warsh, Qalun, Ibn Wardan, Ibn Jammaz, Susi, Duri, Hafs, Ruways (Q2 group 0); readers who delete: Hamza both, Khalaf al-Ashir both, Kisa'i both, Hisham, Ibn Dhakwan, Shu'bah, Bazzi, Qunbul (Q2). **27:36 `أَتُمِدُّونَنِ بِمَالٍ`**: prove yāʾ: Qalun, Warsh, Abu Ja'far both, Bazzi, Qunbul, Duri, Susi (Q2); **Hamza both and Ya'qub both** read with idghām nūn + yāʾ sākin (proves yāʾ); delete: Hafs, Shu'bah, Kisa'i both, Hisham, Ibn Dhakwan, Khalaf al-Ashir both (Q2). High/Medium.
  - **43:68 `يَا عِبَادِ`**: proves yāʾ sākin: Warsh, Qalun, Duri, Susi, Ibn Dhakwan, Hisham, Ibn Jammaz, Ibn Wardan, Ruways; proves yāʾ maf tūḥa: Shu'bah; deletes: Hafs, Bazzi, Qunbul, Kisa'i both, Hamza both, Khalaf al-Ashir both, **Rawh** (Q2 43:68). High/Medium.
  - **Hafs** regression: Hafs proves some (27:36 `ءَاتَانِ`, etc.) and existing stop/start logic must remain unchanged; do not generalize Hafs behavior.
  - **Ya'qub** stops on deleted-in-rasm yāʾs with yāʾ in 11 letters/17 places (e.g., `وَمَن يُؤْتَ ٱلْحِكْمَةَ`, `وَسَوْفَ يُؤْتِ ٱللَّهُ`, `وَٱخْشَوْنِ`, `ٱلْيَوْمَ`? verify, `ٱلْوَادِ` in Taha/Naziat/Naml/Qasas...) | Web [W5]; **Medium**; full list deferred.
- **Yāʾāt al-iḍāfa** (opening/sukūn of yāʾ al-mutakallim): reader-specific; examples from Q2: 2:125 `بَيْتِىَ` (fatha: Qalun, Warsh, Hisham, Hafs, Abu Ja'far both; sukun: Bazzi, Qunbul, Duri, Susi, Ibn Dhakwan, Shu'bah, Hamza both, Kisa'i both, Ya'qub both, Khalaf al-Ashir both); 2:124 `عَهْدِىَ` (fatha: all except Hafs, Hamza both, Khallad? Q2 fatha for Shu'bah, Qalun, Bazzi, Rawh, Abu al-Harith, Warsh, Duri Kisa'i, Ibn Wardan, Ibn Jammaz, Ruways, Hisham, Duri, Susi, Qunbul, Ishaq, Idris, Ibn Dhakwan; sukun+delete for Hafs, Hamza both); 14:31 `لِعِبَادِىَ`/`لِعِبَادِى`: complex; 33:53 etc. | Q2; **Medium**; full yāʾāt al-iḍāfa catalog deferred (classical chapter).

---

### 2.12 Muqaṭṭaʿāt (summary)

- **Sakt**: Abu Ja'far both on every opening letter (2:1, 10:1, 11:1, 12:1, 13:1, 14:1, 15:1, 19:1, 20:1, 36:1, 68:1); Hafs four places (elsewhere); no sakt for others (Hamza no sakt on muqaṭṭaat per eshia p.965; note sakt before hamza separate).
- **Imala/taqlil table**: 10:1 الر, 19:1 كهيعص, 20:1 طه, 36:1 يس (Q2; §2.2.6/2.8); Medium for full table; examples High.
- **Letter lengths**: Hafs `حيطهر` natural 2 is Hafs-specific; qiraat data doesn't give a clean 20-reader length table; **Low/deferred**; do not gate beyond Hafs regression and not applying Hafs hardcode to other riwayat. Muqattaat letter names/farsh (e.g., `الر` vs `ألف لام را`, `طه`, `يس`, `ن`) are handled by text/profile hints; Medium.
- **Idghām of muqattaat** (36:1 `يس`, 68:1 `ن`): §2.4.2.

---

### 2.13 Basmala and surah junctures

| Reader/rawi | Between-surah juncture (Shatibiyyah/Durrah) | Notes |
|---|---|---|
| Qalun, Ibn Kathir (Bazzi/Qunbul), Asim (Hafs/Shu'bah), Kisa'i (both), Abu Ja'far (both) | Basmala between every two surahs (except 8→9), with the usual three faces for 8→9 | Q2; eshia p.969 etc.; High/Medium |
| Warsh, Abu Amr (Duri/Susi), Ibn Amir (Hisham/Ibn Dhakwan), Ya'qub (both) | Three faces: basmala, sakt, or wasl | Web [W8]; Medium |
| **Hamza (both)** | **Waṣl of end of surah to next start without basmala**; **sakt without basmala in the four Zahra pairs** (Muddaththir/Qiyama, Infitar/Mutaffifin, Fajr/Balad, Asr/Humaza); basmala at start of surah and in an-Nas→al-Fatiha; exception: if the second surah precedes the first in order or repetition, basmala is obligatory | Eshia p.965; web; **Medium/High** |
| **Khalaf al-Ashir (both)** | Same as Hamza: wasl without basmala between surahs; sakt option in four Zahra pairs; basmala when starting a surah or an-Nas→al-Fatiha; some route differences (Ishaq sakt between surahs per al-Irshad; Idris wasl) | Eshia p.966/967; web [W8]; **Medium** |
| 8→9 (al-Anfal→at-Tawbah) | All: three faces (waqf, sakt, wasl) | Standard; Medium |

- This is a **surah-juncture mode**, not an ayah vector rule; for MVP expose `basmala_policy`/`juncture_mode` metadata and document that `get_text`/embedding APIs operate on ayat (basmala prefix behavior differs for full packs vs Hafs legacy; see §4.4). Do not gate basmala vectors in MVP; A-series/metadata tests only.

---

### 2.14 Farsh word differences (patterns for all 20; core examples)

Farsh is huge; full table deferred and sourced from `qiraat-dataset` Tier B (2,270 positions) + Q2. Core verified examples for the new 10 and cross-riwayah tests:

| Hafs ref / word | Reader split (Rawi/Qira'ah groups) | Source/confidence |
|---|---|---|
| **1:4 `مَٰلِكِ`/`مَلِكِ`** | `مَٰلِكِ` (alif): Asim (Shu'bah/Hafs), Kisa'i (both), Ya'qub (both), Khalaf al-Ashir (both) = 8; `مَلِكِ`: Nafi (Qalun/Warsh), Ibn Kathir (Bazzi/Qunbul), Abu Amr (Duri/Susi), Ibn Amir (Hisham/Ibn Dhakwan), Hamza (both), Abu Ja'far (both) = 12 | Q2 1:3; QD1 1:4; High |
| **1:6/1:7 `ٱلصِّرَٰط`/`صِرَٰط`** | sīn: **Ruways**, Qunbul (khulf per QD1; Q2 fixed); ishmām ṣād zāy: **Khalaf ʿan Hamza** (Khallad khulf/Fatiha); ṣād: all other 16 | Q2 1:6/1:7; QD1; High/Medium |
| **1:7 `عَلَيْهِمْ`** | ḍamm hāʾ: Hamza both, Ya'qub both; kasra: all others; silat mīm: Bazzi/Qunbul + Abu Ja'far both + Qalun opt; Warsh only before hamza | Q2 1:7; QD1; High |
| **2:6 `ءَأَنذَرْتَهُمْ`** | two-hamza table §2.3.2; silat mim §2.2.7; sakt Khalaf | Q2 2:6; High/Medium |
| **2:10 `يَكْذِبُونَ`/`يُكَذِّبُونَ`** | `يُكَذِّبُونَ`: Qalun? (check), Ibn Wardan, Ibn Jammaz, Ruways, Rawh; `يَكْذِبُونَ`: others (Q2/QD1) | QD1; Medium |
| **2:24/2:34 `لِلْكَافِرِينَ`** | imala: Duri, Susi, Ruways, Duri al-Kisa'i; Warsh taqlil; others fatḥ | Q2 2:24; High/Medium |
| **2:125 `وَٱتَّخِذُوا۟`/`ٱتَّخَذُوا۟`** | fatha khāʾ: Nafi (Qalun/Warsh), Ibn Amir (Hisham/Ibn Dhakwan); kasra: all other 16 (incl. Hamza both, Kisa'i both, Abu Ja'far both, Ya'qub both, Khalaf al-Ashir both) | Q2 2:125; QD1; High |
| **2:125 `إِبْرَٰهِـۧمَ`** | `إِبْرَٰهَامَ`: Ibn Amir (Hisham/Ibn Dhakwan) only; `إِبْرَٰهِيمَ`: the other 18 (Q2 2:125 group 0/1; Khalaf ʿan Hamza iẓhār no-ghunnah nuance in connected phrase) | Q2; QD1; High |
| **2:125 `بَيْتِىَ`** | sukun: Ibn Dhakwan, Shu'bah, Hamza both, Kisa'i both, Ya'qub both, Khalaf al-Ashir both, Bazzi/Qunbul, Duri/Susi; fatha: Qalun, Warsh, Hisham, Hafs, Abu Ja'far both | Q2 2:125; High |
| **2:125 `مُصَلًّى`** | Warsh lam taghlīz; Khalaf ʿan Hamza no-ghunnah tanwīn→wāw in `مُصَلًّى وَعَهِدْنَا`; others tarqīq/with ghunnah | Q2 2:125; High/Medium |
| **2:184 `فِدْيَةٌ طَعَامُ مِسْكِينٍ`** | Hisham `فِدْيَةٌ طَعَامُ مَسَاكِينَ` (tanwīn + plural); Qalun/Warsh/Ibn Wardan/Ibn Jammaz/Ibn Dhakwan `فِدْيَةُ طَعَامِ مَسَاكِينَ`; Susi `فِدْيَةٌ طَعَامِ مِسْكِين` with idghām; rest `فِدْيَةٌ طَعَامُ مِسْكِين` | Q2 2:184; Medium/High |
| **2:185 `ٱلْعُسْر`/`ٱلْيُسْر`** | Abu Ja'far both: `ٱلْعُسُر`/`ٱلْيُسُر` (ḍamm sīn); others sukūn (Q2 2:185) | Q2; High/Medium |
| **2:185 `ٱلْقُرْءَان`** | Bazzi/Qunbul `ٱلْقُرَان` (delete hamza); others hamza | Q2; High |
| **2:185 `وَلِتُكْمِلُوا`** | Shu'bah, Ruways, Rawh: `وَلِتُكَمِّلُوا` (fatha kāf + shadda mīm); others kasra/sukūn | Q2 2:185; QD1; High/Medium |
| **2:259 `نُنشِزُهَا`/`نُنشِرُهَا`** | `نُنشِرُهَا`: Ibn Wardan, Ibn Jammaz, Ruways, Rawh; `نُنشِزُهَا`: others (QD1) | QD1; Medium |
| **2:259 `أَعْلَمُ`/`ٱعْلَمْ`** | `ٱعْلَمْ`: Hamza both, Kisa'i both; `أَعْلَمُ`: others (QD1) | QD1; Medium |
| **3:75** | ha kinaya table §2.9 | Q2; High/Medium |
| **3:81 `لَمَآ ءَاتَيْتُكُم`/`ءَاتَيْنَٰكُم`** | Hamza both `لِمَآ` (kasra lām); Abu Ja'far both `ءَاتَيْنَٰكُم` (nūn + alif); Qalun/Warsh `ءَاتَيْنَا` with other vowels; others `ءَاتَيْتُكُمْ`/`لَمَآ` (Q2/QD1) | Q2 3:81; QD1; High/Medium |
| **3:81 `وَأَخَذْتُمْ`** | idghām dhāl→tā for 17/20; iẓhār Hafs, Ruways, Bazzi, Qunbul (§2.4.2) | Q2 3:81; High |
| **3:91 `مِلْءُ`** | Ibn Wardan `مِلُ` (delete hamza, ḍamm lām); Ibn Jammaz `مِلْءُ` (hamza); verify other readers (Q2 3:91) | Q2 3:91; Medium |
| **4:18 `تُبْتُ ٱلْآنَ`** | Ibn Wardan: naql (`تُبْتُ لَانَ`) + qaṣr badal; Ibn Jammaz: taḥqīq (`تَبْت الْآنَ`); verify others (Q2 4:18) | Q2 4:18; Medium |
| **4:36 `ٱلصَّاحِبِ بِٱلْجَنبِ`** | Ya'qub both (or specific) idghām bāʾ→bāʾ; verify (web [W6]); others iẓhār | Web; Medium |
| **4:115 `نُوَلِّهِ`/`نُصْلِهِ`** | ha kinaya table §2.9; Susi ibdal hamza in `ٱلْمُؤْمِنِينَ` + idghām | Q2 4:115; High/Medium |
| **5:53 `وَيَقُولُ`** | Ibn Wardan/Ibn Jammaz `يَقُولُ` (delete wāw); Ruways/Rawh `وَيَقُولَ` (fatha lām); others `وَيَقُولُ`/`وَيَقُولَ` per Q2/QD1 | Q2 5:53; QD1 5:53; Medium |
| **7:44 `نَعَمْ`/`نَعِمْ`** | Kisa'i both `نَعِمْ` (kasra ʿayn); others `نَعَمْ` (Q2 7:44) | Q2; High |
| **7:44/7:111 `أَن لَّعْنَةُ`/`أَرْجِهْ`** | Kisa'i/Hamza/Khalaf/Abu Ja'far: `أَنَّ لَعْنَةَ` (shadda nūn, naṣb tāʾ); Q2 7:44; `أَرْجِهْ` table §2.9 | Q2; High |
| **7:138 `يَعْكُفُونَ`/`يَعْكِفُونَ`** | Ishaq: `يَعْكِفُونَ` fixed; Idris: khulf (`يَعْكُفُونَ`/`يَعْكِفُونَ`); others: `يَعْكُفُونَ` (Hafs) or `يَعْكِفُونَ` (Kisa'i/Hamza/Khallad? Q2 7:138) | Q2 7:138; QD1; Medium |
| **8:59 `يَحْسَبَنَّ`/`تَحْسِبَنَّ`** | Ishaq `تَحْسِبَنَّ`; Idris khulf (`تَحْسِبَنَّ`/`يَحْسَبَنَّ`); Q2 8:59 | Q2/QD1; Medium |
| **9:109 `جُرُفٍ`/`جُرْفٍ`** | sukun rāʾ: Ibn Amir both, Shu'bah, Hamza both, Khalaf al-Ashir both; ḍamm rāʾ: Qalun, Warsh, Bazzi, Qunbul, Duri, Susi, Hafs, Kisa'i both, Abu Ja'far both, Ya'qub both (Q2 9:109) | Q2; Medium/High |
| **9:109 `هَارٍ`** | imala split §2.8.2 | Q2; Medium |
| **10:50 `أَرَءَيْتُمْ`** | Kisa'i both `أَرَيْتُمْ`; Qalun tashīl; Warsh tashīl/ibdāl; others taḥqīq (Q2 10:50) | Q2; High/Medium |
| **11:41 `مَجْرَىٰهَا`** | imala/taqlil split §2.8.2 | Q2; High/Medium |
| **12:11 `تَأْمَنَّا`** | Warsh/Susi hamza→alif; Abu Ja'far both hamza→alif + full idghām; others taḥqīq + rawm/ishmām (Q2 12:11) | Q2; High |
| **17:72 `أَعْمَىٰ`** | imala split §2.8.2 | Q2; High |
| **20:75 `وَمَن يَأْتِهِ`** | ha kinaya + idghām split §2.9 | Q2; High/Medium |
| **22:39 `أُذِنَ`** | Ishaq `أَذِنَ` fixed; Idris khulf (`أَذِنَ`/`أُذِنَ`); Q2 22:39 | Q2/QD1; Medium |
| **24:57 `تَحْسَبَنَّ`/`يَحْسَبَنَّ`** | Ishaq `تَحْسِبَنَّ`; Idris khulf (`تَحْسِبَنَّ`/`يَحْسَبَنَّ`); Q2 24:57 | Q2/QD1; Medium |
| **25:69 `يُضَاعَفْ`/`يُضَعَّف`** | `يُضَعَّفْ`: Ibn Wardan, Ibn Jammaz, Ruways, Rawh (and `وَيَخْلُدُ`? QD1 says Abu Ja'far + Ya'qub `يُضَعَّف`/`وَيَخْلُدُ`? Q2 says رفع for Hisham/Ibn Dhakwan/Shu'bah); verify per reader; Q2 25:69 | Q2/QD1; Medium |
| **27:36** | yāʾāt zawaʾid split §2.11; `ءَاتَانِ` imala/deletion variants | Q2 27:36; Medium |
| **33:53 `إِنَاهُ`** | imala Hamza/Kisa'i/Khalaf/Hisham; taqlil Warsh; fatḥ others (Q2 33:53) | Q2; High/Medium |
| **33:53 `بُيُوت`/`بِيُوت`** | kasra bāʾ: Qalun, Bazzi, Qunbul, Hisham, Ibn Dhakwan, Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both; ḍamm: Warsh, Duri, Susi, Hafs, Abu Ja'far both, Ya'qub both (Q2 33:53) | Q2; High/Medium |
| **33:53 `فَسْئَلُوهُنَّ`** | Bazzi/Qunbul + Kisa'i both `فَسَلُوهُنَّ` (delete hamza); others hamza (Q2 33:53) | Q2; Medium/High |
| **39:7 `يَرْضَهُ`** | ha kinaya table §2.9 | Q2; High/Medium |
| **52:37 `ٱلْمُصَيْطِرُونَ`** | sīn: Hafs, Hisham, Qunbul; ṣād+tarqīq rā: Warsh; ṣād ishmām zāy: Hamza both; ṣād+tafkhīm rā: all others (Q2 52:37; QD1) | Q2 52:37; High |
| **67:3 `هَلْ تَرَىٰ`** | idghām/imala split §2.4.2/2.8 | Q2 67:3; High/Medium |
| **75:27 `وَقِيلَ`** | ishmām qāf: **Hisham, Kisa'i both, Ruways**; pure kasra: all others (Q2 75:27; 2:13 confirms) | Q2; High/Medium |
| **83:14 `بَلْ رَانَ`** | idghām all non-Hafs; imala 7 (Shu'bah + Hamza/Kisa'i/Khalaf) | Q2; High |
| **90:7 `يَحْسَبُ`** | kasra sīn: Qalun, Kisa'i both, Ya'qub both, Khalaf al-Ashir both, Abu Amr both, Ibn Kathir both; fatha sīn: Hafs, Shu'bah, Hamza both, Ibn Amir both, Warsh; Abu Ja'far both: `يَحْسَبُ` + shadda bāʾ (Q2 90:7) | Q2; Medium/High |
| **99:7–8 `يَرَهُ`** | Hisham hāʾ sukūn; others ḍamma+ṣilah (Q2) | Q2; High/Medium |
| **114:1 `ٱلنَّاسِ`** | Duri Abu Amr imala; all others fatḥ (Q2) | Q2; High |
| **General patterns for the 10 new** | Hamza: extensive imala + sakt + idghām/no-ghunnah + ha ḍamma + 3-word + farsh (المصيطرون, نعم, أرجه, يضاهون, الذئب, etc.); Kisa'i: imala + ha tanith + أرأيت/سأل deletions + idghām + نعم/جُرُف/إناه/بيوت/فسلوهن; Abu Ja'far: ibdal hamza + ikhfa kha/ghayn + silat mim + sakt muqattaat + farsh (3:91, 4:18, 2:184/185, 5:53, 7:44, 20:75, etc.); Ya'qub: ha damma + ya'at + ha sakt + idghām + farsh (2:185, 5:53, 7:138? no, 25:69, 90:7, الصراط sin for Ruways, etc.); Khalaf al-Ashir: imala + ha kinaya + idghām + same farsh as Hamza-like (1:4 مالك, 52:37 صاد, etc.). | Q2/QD1; High/Medium for listed; full farsh deferred |

- **Overlay generation**: `qiraat-dataset` Tier B gives per-surah JSON with `readings[].riwayat`, `text_ar`, `note_ar`, `khulf_riwayat`, `nashr_ref`; build script should convert each riwayah's differing readings into `word_ops` against the Hafs base, normalise `text_ar` into the canonical alphabet, and record `optional_faces` for `khulf_riwayat`. Verify key vectors (table above) and leave tier-B coverage metrics in manifest. `text_ar` examples show orthography variants (`مَـٰلِكِ`, `ٱلصِّرَٰط`, etc.) that must go through the same normalizer as full packs; audit zero unknown codepoints. (See §4/§6.)

---

### 2.15 Rule interaction and priority (updated for 20)

The current Hafs classifier precomputes spans (`rules_gen/tajweed_classifier.py:562-839`) and the embedder post-processes markers. Multi-riwayah cannot reuse Hafs spans. Deterministic order:

1. **Text normalization/overlay**: canonical alphabet; per-riwayah markers/aliases stripped; overlay `word_ops`/`delete_tokens` applied for overlay riwayat; effective text aligned to vectors.
2. **Rule hints**: build-time hints for text-invisible rules (`taqlil`/`imala` carriers, `naql`, `hamza_ibdal`, `ishmam`, `idghaam_kabeer` restore vowels, `sakt_kind`, `khulf`/optional faces).
3. **Farsh / word-level reading**: overlay ops; Kisa'i `أرأيت/سأل`, Ibn Kathir `سأل`, `الذئب`, etc. (if not already in text).
4. **Hamza transformations**: Warsh naql, Warsh/Susi/Abu Ja'far sākin-hamza ibdāl, two-hamza policy (tashīl/ibdāl/idkhāl/single hamza), Kisa'i deletions; these can remove/create triggers and madd letters.
5. **Madd classification**: priority `madd_6` → `madd_muttasil` → `madd_munfasil` → `madd_badal` (Warsh only, co-set `madd_2`) → `madd_2`; silah contexts separately (`silat_mim_jam`, hāʾ ṣilah after sākin for Ibn Kathir/Hafs exception); lengths from `madd_policy`; `madd_246` only in stop variants.
6. **Nūn/mīm sākinah & tanwīn**: iqlāb, idghām (with ghunnah/no ghunnah; Khalaf no-ghunnah for wāw/yāʾ; Abu Ja'far ikhfāʾ at khāʾ/ghayn with exceptions; standard 15-letter ikhfāʾ; iẓhār), ghunnah/ghunnah_tafkheem; lam shamsiyyah; qalqalah; hamzat wasl; silent.
7. **Idghām detectors**: text-encoded bare+shadda pairs (dhāl→tā, lā m→rā, nūn→wāw, Hisham lām→tā, Abu Ja'far dhāl/thā→tā, etc.); Susi general idghām kabīr; Ya'qub fixed word idghām; blockers; **sakt must block idghām** (Hafs 83:14/75:27; Khalaf sakt vs idghām where applicable); do not apply Hafs sakt to non-Hafs.
8. **Profile-gated usul**: `silat_mim_jam` (modes always/before_hamza/optional; Abu Ja'far/Bazzi/Qunbul/Warsh/Qalun), `ha_kinaya_sukun` (words; Shu'bah/Duri/Susi/Hamza/Abu Ja'far partial), `ha_kinaya_damma` (Hamza three words, Ya'qub broader), `lam_taghliz`/Warsh rāʾ tarqīq (sifat editor), `sakt` positions/types, `ishmam` lexical (qāf/ṣād), `idkhal`, `two_hamza` exceptions, `fixed_rule_positions` (68:1, 36:1, etc.), `ikhfa` profile targets.
9. **Contextual sifat**: rāʾ (Warsh extra), lām of Allah, lām taghlīz, istiʿlāʾ; imala/taqlil flags on carriers (carrier rule); optional ishmam metadata.
10. **Secondary waqf/ibtidāʾ**: base shared stop/start, plus profile patches (Warsh naql/idghām? no; Susi idghām kabīr; silat mim; taqlil/imala preservation; lam taghlīz/rāʾ re-eval; hāʾ ṣilah silencing; Kisa'i hāʾ tanith imala; Ya'qub hāʾ sakt & ya'at; Hamza/Hisham waqf hamza deferred; Abū Ja'far `أبت` etc.).

Document this order in the profile schema so tester can add interaction tests (e.g., Warsh 2:6: silat mim + hamza tashil + badal?; Susi 2:2: idghām kabīr hāʾ + silah?; Khalaf 2:125: no-ghunnah idghām + sakt?; Ya'qub 27:36: idghām nūn + yāʾ; Abu Ja'far 2:6: tashil+idkhāl + silat mīm 2; Kisa'i 67:3: idghām + imala; Hamza 2:125: idghām + imala?).

---

### 2.16 Unverified / explicitly out of research scope

- Complete farsh tables for all 20 (needs curated corpus diffing + classical verification; Tier B auto-overlay is a starting point, not scholarly verification).
- Full Hamza and Hisham waqf-on-hamza wajh tables (huge chapter; defer).
- Full Kisa'i hāʾ al-taʾnīth conditions and full Hamza/Kisa'i/Khalaf al-Ashir imala word lists (core categories verified; exhaustive lists deferred).
- Full idghām catalogs/blockers (dāl قد, tāʾ al-taʾnīth, lām هل/بل letter sets, dhāl إذ, Hamza/Khallad/Kisa'i/Khalaf al-Ashir differences, Abu al-Harith lām→dhāl 6 places is sourced Medium, Ya'qub specific idghām list).
- Exact muqaṭṭaʿāt lengths for all 20 beyond Hafs; muqattaat imala table beyond core vectors is Medium.
- Full yāʾāt al-zawāʾid and yāʾāt al-iḍāfa catalogs; full hāʾ al-sakt lists.
- Full hāʾ al-kināya word forms per KFGQPC text for all 20 (Q2 descriptions inconsistent in a few places: Duri 39:7 duplicate, Khallad/Hisham 24:52 duplicate, Ibn Dhakwan 9:109 duplicate); verify against a proper text before hard-gating duplicates.
- Susi 11:41 imala vs taqlil; Susi 79:41 ibdal; Qunbul الصراط fixed sīn vs khulf; Warsh 68:1 idghām vs izḥār; Hisham/Ibn Dhakwan two-word hamzas and waqf; Abu Ja'far exceptions/exact `أئمة` forms; Ruways 2:24 imala.
- Rawm/ishmām stop-style wajh tables and interaction with madd ʿāriḍ.
- Basmala/surah-juncture modes (documented; not vector-gated).
- Ayah-count mapping for overlays (use Hafs numbering MVP; classical maps recorded).
- Whether qiraat-dataset Tier B / Q2 can be used as an independent authority for 12 overlays (scholarly review required).
- Quran Foundation API access/licensing/redistribution (unverified; requires credential/legal review).

## 3. Current implementation gap analysis (for the 20-riwayah scope)

Inspected: `src/tajweed_embeddings/embedder/*`, `rules_gen/`, `data/`, `util/`, tests, `README.md`, `ROADMAP.md`, `pyproject.toml`. Code is unchanged from commit `60e5f10` (v2.2.1): Hafs only, 86-dim, 23 sorted rules, no riwayah concept. The previous architecture's 10-riwayah contract has not been implemented yet; the 20-riwayah work therefore starts from the same Hafs-only baseline. Line numbers below are from the current file state.

### 3.1 What exists today (Hafs)

- **Layout:** 41 letters + 13 harakāt + 3 pause + 6 ṣifāt + 23 rules = 86 dims (offsets computed at `tajweed_embedder.py:139-152`; `n_rules` from `tajweed_rules_embedder.py:56-66`; sorted rule names; `SPAN_RULE_NAMES` 19 at `tajweed_rules_embedder.py:16-36`, plus `madd_246` and 4 marker names).
- **Text/data:** `data/quran.json` Hafs Tanzil 6,236 ayat with basmala prefixes; `data/tajweed.rules.json` 9.36 MB, 105,075 spans for Hafs; all generated JSON is gitignored and not in `package-data` (`pyproject.toml:24-28`); `TajweedEmbedder.__init__` calls `_ensure_data_ready()` (`tajweed_embedder.py:46-54,183-265`) which downloads Tanzil and subprocess-runs the Hafs classifier into the package directory.
- **Inline markers:** `marker_rule_map = {"ۢ": "iqlab", "۬": "tas_heel", "۪": "imala", "۫": "ishmam", "ۣ": "optional_seen"}` (`tajweed_embedder.py:66-72`); marker application at `:582-591,668-672`; Hafs orthography only.
- **Classifier:** Hafs rules trees; Hafs post-processing incl. `MUQATTAAT_NATURAL_MADD = frozenset("حيطهر")` (`rules_gen/tajweed_classifier.py:73`), Allah madd (`:489`), muqattaat (`:538-562`), tanwīn seats/madd priority/circular waṣl (`:623-839`). No per-riwayah derivation and no engine.
- **Secondary/sifat:** `SecondaryPhonemeEmbedder` hardcodes Hafs constants (`WASL_*`, `QALQALAH_LETTERS`, `WAQF_TARQEEQ_RAA_WORDS`, `NASAL_ASSIMILATION_RULES`, `MADD_RULE_NAMES` at `secondary_embedder.py:58-86`; `rawm/ishmam` out of scope at `:39-42`; `embedding.py:31-32`). `SifatEditor` handles only rāʾ and lām of Allah (`sifat_editor.py:83-150`).
- **API/CLI:** `TajweedEmbedder()` no args (`tajweed_embedder.py:46`); `get_text`/`text_to_embedding`/`embedding_to_text`/`compare`/`score`; CLI `--sura` required, no riwayah/list (`cli.py:19-60`). Tests lock Hafs facts (`test_quran_data.py:11` 6,236; `test_quran_data_rules.py:66` 105,075; `test_tajweed_embedder.py:460-470` rules seen).

### 3.2 Reused gap IDs from the 10-riwayah research (still valid)

| ID | Severity | Gap (still open at v2.2.1) | Key evidence | Required direction for 20 |
|---|---|---|---|---|
| G-01 | Critical | No `riwayah` concept in constructor/CLI/data namespace | `tajweed_embedder.py:46-54,267-269`; `cli.py:19-60` | Add `riwayah=` default `hafs`, registry, CLI `--riwayah/--list-riwayat`, keep default output identical |
| G-02 | Critical | Fixed 86-dim layout and alphabetically sorted 23-rule slice | `tajweed_embedder.py:135-152`; `tajweed_rules_embedder.py:16-36,56-66` | Versioned layouts; freeze Hafs 86; extended 20 layout with explicit order (see §3.3/§5) |
| G-03 | Critical | Single Hafs corpus and 6,236 numbering assumed | `data/quran.json`; `tajweed_embedder.py:369-401,461+` | Per-riwayah packs/overlays; local/classical numbering metadata; mapping helpers |
| G-04 | Critical | Rule spans are precomputed Hafs-only 9.36 MB JSON with codepoint offsets | `data/tajweed.rules.json`; `tajweed_rules_embedder.py:134-260` | Deterministic profile engine; compact hints/fixtures only; no per-riwayah 9 MB spans |
| G-05 | Critical | Data bootstrap downloads Tanzil/runs classifier into installed package; no manifest/sha256 | `tajweed_embedder.py:183-265`; `pyproject.toml:24-28` | Offline committed packs, manifest/sha256, explicit regen, `data_dir=` |
| G-06 | High | Missing rule inventory (badal, silat mim, naql, ibdal, idgham kabir, taqlil, lam taghliz, sakt bit, ha kinaya, idkhal, …) | `tajweed_rules_embedder.py:16-36`; `tajweed_embedder.py:66-72` | Extended rule set + per-riwayah activation; new `ha_kinaya_damma`/metadata |
| G-07 | High | Fixed 41-letter/13-haraka alphabet; no imala/taqlil vowel quality, rawm/ishmam, madd length; KFGQPC marks absent | `letters_embedder.py:18-29`; `harakat_embedder.py:18-72`; `data/sifat.json` | Normalizers + extended semantics (carrier flags/metadata); never silently drop marks |
| G-08 | High | Madd categorical only; no count/face policy | `tajweed_rules_embedder.py:16-36`; `ROADMAP.md:92-96` | 20-riwayah `madd_policy`; counts in metadata; badal distinct |
| G-09 | High | Secondary waqf/ibtidāʾ hardcodes Hafs constants; no rawm/ishmam or per-riwayah stops | `secondary_embedder.py:39-42,58-86,219-488`; `embedding.py:31-32` | Profile-driven secondary wrapper; new stop rules |
| G-10 | High | Inline marker map is Hafs/Tanzil-specific (one occurrence each of ۬/۪/۫/ۣ) | `tajweed_embedder.py:66-79,582-591,668-672`; `data/quran.json` | Per-riwayah marker/normalizer maps; rule profiles independent of Hafs markers |
| G-11 | High | Classifier Hafs post-processing hardcodes muqattaat `حيطهر`, Allah, tanwīn seats, madd priority, circular waṣl | `rules_gen/tajweed_classifier.py:73,489-562,623-839` | Move rulings to profiles/engine; do not reuse Hafs spans for non-Hafs |
| G-12 | High | Sifat editor only rāʾ and lām of Allah; no Warsh rāʾ tarqīq/lām taghlīz | `sifat_editor.py:83-150` | Profile-driven contextual sifat; Warsh + Hamza/Kisa'i/Khalaf imala/ishmam interactions |
| G-13 | High | No farsh variants/word alignment; subtext matching limited | `tajweed_embedder.py:284-288,756-820` | 8 full packs + 12 overlays; effective text alignment |
| G-14 | High | Tests lock Hafs-only facts | `test_quran_data.py:5-30`; `test_quran_data_rules.py:11-110`; `test_tajweed_embedder.py:455-470` | Parameterize + golden snapshots + 20-riwayah matrix/invariants |
| G-15 | Medium | Pause slice 8 codes; sakt only via `ۜ` glyph; no sakt-without-glyph model | `tajweed_rules_embedder.py:78-112`; `README.md:298-300` | `sakt` bit + `sakt_kind` metadata; per-mushaf pause maps |
| G-16 | Medium | API/CLI lack metadata/available/layout/provenance | `tajweed_embedder.py:461-467`; `cli.py:19-60` | `available_riwayat()`, `riwayah_info`, `layout_version`, `--riwayah`, `--list-riwayat`, support_level |
| G-17 | Medium | ROADMAP wrongly says Warsh/Qalun from Tanzil/QUL; README Hafs-only | `ROADMAP.md:112-117`; `README.md:6,52-54` | Correct data-source claims; 20-riwayah roster docs |
| G-18 | Medium | `embedding_to_text` lacks riwayah/marker/madd semantics/round-trip | `tajweed_embedder.py:851-894` | Document round-trip; extended layout contract |
| G-19 | Medium | No provenance/citation/confidence manifest | `data/`; `rules_gen/README.md` | `MANIFEST.json`, `NOTICE.md`, per-rule citations/confidence |
| G-20 | Medium | `ishmam` marker attaches to next letter; conflates 12:11 lexical ishmām with stop-style | `tajweed_embedder.py:582-591,664-667` | Split semantics in extended layout via `ishmam_kind`; keep Hafs legacy |

### 3.3 New gaps revealed by the 10 additional riwayat (and the full 20 scope)

| ID | Severity | Gap finding | Evidence (file:line) | Required direction |
|---|---|---|---|---|
| G-21 | **Critical** | Registry still only planned for 10; needs 20 canonical IDs, 10 new aliases/Arabic names, qira'ah IDs, 20 supported entries, ambiguity handling (plain `khalaf`, `duri`), support levels (8 full / 12 overlay), errors | No registry module exists (`src/tajweed_embeddings/` listing); `tajweed_embedder.py:46`; `cli.py:19-60` | Implement `riwayat/registry.py` with 20 IDs/aliases, `QIRAAT_REGISTRY`, `RIWAYAT_REGISTRY`, `support_level`, `classical_ayah_count`, `numbering_school`; errors list 20 |
| G-22 | **Critical** | 20-riwayah layout not implemented; need freeze Hafs 86 and define extended layout for all 19 non-Hafs with stable order and new `ha_kinaya_damma` (or explicit decision to use haraka-only) + `rule_metadata` | `tajweed_embedder.py:135-152`; `tajweed_rules_embedder.py:16-36,62` | `layout.py`: `hafs-legacy-1` (86/23), `riwayat-extended-20` (97 = 41+13+3+6+34; legacy 23 order + 10 architecture names + `ha_kinaya_damma`); optional `rule_metadata`; no index reordering within version |
| G-23 | **High** | Madd policy values for the new 10 missing: Hamza/Khallad 6/6, Kisa'i/Khalaf al-Ashir 4/4, Abu Ja'far/Ya'qub 2/4, Abu Ja'far silat mīm [2], plus Warsh badal exceptions and Hisham/Ibn Dhakwan medium sets | `tajweed_rules_embedder.py:16-36`; no policy object | 20-entry `madd_policy` in profiles; `madd_count()`, A-08 tests; policy not baked into flags |
| G-24 | **High** | No engine for new usul: Abu Ja'far ikhfāʾ at khāʾ/ghayn (+3 exceptions), Abu Ja'far general sākin-hamza ibdāl + moving sets + exceptions, Abu Ja'far tashīl+idkhāl/two-word hamzas, sakt kinds (Khalaf separated/al/shayʾ, Khallad al/shayʾ, Abu Ja'far muqattaat, Idris optional, Hafs four), Khalaf no-ghunnah idghām, Kisa'i deletions (`أرأيت`, `سأل`), Kisa'i/Abu al-Harith/Hamza/Khalaf al-Ashir idghām lists, Ya'qub fixed idghām words + 68:1, ha ḍamma, Kisa'i/Abu Ja'far stop details | `rules_gen/tajweed_classifier.py` Hafs-only; `sifat_editor.py:83-150`; no engine module | `riwayat/engine.py` + profiles with feature flags/trigger sets/fixed positions; deterministic order §2.15; rawi-specific switches |
| G-25 | **High** | Hāʾ al-kināya model missing expanded 20-riwayah facts: Ibn Kathir connects after sākin (2:2, 25:69), Hafs 25:69 is 2-count ṣilah, Hisham khulf, Ibn Dhakwan/Kisa'i/Khalaf al-Ashir ṣilah 4, Abu Ja'far/Shu'bah/Duri/Susi/Hamza sukun in words, Abu Ja'far `يُوَدِّهْ`, Khalaf/Hisham 24:52, 39:7, 7:111, 20:75, 99:7, `ha_kinaya_damma` Hamza/Ya'qub | `tajweed_embedder.py:582-672` (glyph-only); `secondary_embedder.py:39-42`; no ha-kinaya detector except glyphs | Profile `ha_kinaya` rules (sukun/damma words, after-sākin Ibn Kathir, rawi/word specific), new flag/semantics, tests §5 M11/M20/M26 |
| G-26 | **High** | Imala/taqlil coverage far beyond Hafs marker: Hamza/Kisa'i/Khalaf al-Ashir full imala, Shu'bah/Hisham/Ibn Dhakwan/Duri/Susi specifics, Warsh taqlil, Qalun faces, Duri al-Kisa'i final-kasra rāʾ, Kisa'i hāʾ al-taʾnīth at waqf, muqattaat imala, carrier rule, optional faces, conflicts (Susi 11:41, Ruways 2:24, Ibn Dhakwan 9:109) | `tajweed_embedder.py:66-72` (`۪` only); `tajweed_embedder.py:582-591`; no normalizer for taqlil/imala marks | Profile-driven imala/taqlil hint/word-list engine; carrier rule; ha-tanith stop variant; optional faces; conflict flags |
| G-27 | **High** | Waqf/ibtidāʾ needs new riwayah rules: Hamza/Hisham waqf on hamza, Ya'qub hāʾ al-sakt + all yāʾāt al-zawāʾid in waqf, Kisa'i hāʾ al-taʾnīth imala, Abu Ja'far `أَبَتِ`→`أَبَهْ` and `عَادًا ٱلْأُولَى`/`ٱللَّائِي`/`رِدْءًا` etc., Hamza/Khalaf hāʾ al-sakt `حِسَابِيهْ/كِتَابِيهْ`, Bazzi `هَيْهَاتَ`, rawi/word stop details; rawm/ishmām axis still absent | `secondary_embedder.py:39-42,58-86,219-488`; `embedding.py:31-32`; no stop profiles | `RiwayahSecondaryEmbedder` with profile stop ops; implement bounded High items; defer waqf-on-hamza/rawm; metadata; tests §5.7 |
| G-28 | **Critical** | 12 overlays needed (Hisham, Ibn Dhakwan + 10 new). Existing overlay schema only covers 2; no overlay code in current tree. Overlay sources: `qiraat-dataset` Tier B (2,270 farsh positions, 20 riwayat, CC BY 4.0), `qiraat.json` (20 rawis, 3,456 ayat, annotations), `qiraat-dataset` ayah alignment. Need marker/delete ops for Hafs `ۜ`/`۬`/`۪`/`۫`/`ۣ` and word ops; khulf faces; effective text alignment | No overlay module; `tajweed_embedder.py:284-288,756-820`; `data/quran.json` markers; architecture §1.8 (only 2 overlays) | Extend overlay schema/pipeline to 12; auto-derive Tier B word ops + curated key ops; verify against Q2/QD1; explicit `support_level="overlay"`; no Shami/Basri map invented (use Hafs numbering MVP; record classical counts + alignment table for future) |
| G-29 | **High** | Normalizer/orthography for overlay `text_ar` and full KFGQPC packs; QD1/Q2 use different orthography (`مَـٰلِكِ`, `ٱلصِّرَٰط`, `ـٰ`, small marks, KFGQPC 087x/08xx in dumps) | `util/normalization.py` (Hafs/Tanzil only); `rules_gen/output` absent; data packs absent | Shared build-time canonicalizer with zero-unknown audit; canonical aliases; marker stripping; raw sample fixtures; same canonical alphabet for all 19 extended layouts |
| G-30 | **High** | Registry/data API semantics for overlay riwayat: `ayah_numbering`, `classical_ayah_count`, `numbering_school`, `riwayah_ayahs_for_hafs`, `hafs_ayahs_for`, `text_sha256`, `optional_faces`, `limitations`, `farsh_overlay_coverage`; overlay `get_text` must reflect effective text | `get_text`/`text_to_embedding` assume Hafs dict `tajweed_embedder.py:369-401,461-498`; no metadata | Add fields + identity mapping for overlay (Hafs numbering); store alignment metadata for Abu Ja'far/Ya'qub; honest support-level docs; `riwayah_info` |
| G-31 | **High** | Licensing/attribution/provenance for new sources: Quranpedia (credit + version when republishing), `qiraat-dataset` CC BY 4.0 (+ KFGQPC/Tanzil upstream terms), KFGQPC EULA "unmodified distribution", no license on `thetenqiraaat`, Quran Foundation API no redistribution grant; repo Waqf Public License 2.0 non-commercial | `pyproject.toml:24-28`; no NOTICE/MANIFEST; `/tmp/tj_probe/LICENSE.md` | `NOTICE.md` + `MANIFEST.json` + `sources.json` with URLs/versions/sha256/licenses; do not vendor `thetenqiraaat`; optional overlay packs; legal review; `data_dir` override |
| G-32 | **High** | Tests for 20: 20 IDs/aliases/errors, 8 full + 12 overlay data audits, 20×20 anti-cosmetic signatures, new rule vectors, rawi splits, ayah/overlay mapping, support-level honesty, secondary stops | `test/test_quran_data.py:11`; `test/test_quran_data_rules.py:66`; `test/test_tajweed_embedder.py:460-470`; no riwayat tests exist | New test files A/D/I/M/S/X series (§5); keep Hafs golden/frozen; require every pair of 20 profiles distinct |
| G-33 | **Medium** | Public claim/docs honesty: "20 riwayat" must state 8 full + 12 overlay; ROADMAP data-source error persists | `README.md:6,52-54,375-393`; `ROADMAP.md:112-117` | Update README/ROADMAP/rules README; support-level table; limitations; no "full text for all 20" claim |
| G-34 | **Medium** | Optional faces/khulf model must handle new rawi splits: Ishaq/Idris (7:138, 8:59, 22:39, 24:57 khulf), Ruways/Rawh (27:36, 43:68, 2:24, 2:6, 2:13, ishmam qāf), Ibn Wardan/Jammaz (3:75, 3:91, 4:18, 24:52, 39:7, 7:111), Hamza/Khalaf-Khallad, Qunbul ṣirāṭ, Warsh 68:1/17:72, Hisham etc. | No optional_faces in current `TajweedEmbedding` (`embedding.py:39-44`) | Add `optional_faces`/`khulf` schema + API + tests; base face documented; never assert optional face mandatory |
| G-35 | **Medium** | Metadata taxonomy for sakt kinds/ishmam kinds/ikhfa targets/idgham targets/why; avoid conflating legacy `ishmam` marker, lexical ishmām (`قِيل`, `صِرَاط`, ṣād before dāl), stop-style ishmām; distinguish `sakt` bit vs pause code 6 | `tajweed_embedder.py:66-72,582-591,664-667`; `tajweed_rules_embedder.py:78-112` | Add compact `rule_metadata` (or profile lookup by index/rule), `sakt_kind`, `ishmam_kind`, `ikhfa_target`; keep legacy Hafs untouched |
| G-36 | **Medium** | Performance/size for 20: 8 full packs + 12 overlays; no 20× spans; lazy loading; profile/overlay cache; tests bounded corpus; constructor <100 ms; suite time budget | Current Hafs 9.36 MB JSON + bootstrap subprocess (`tajweed_embedder.py:183-265`); architecture size notes | 8 packs ~3.7 MB gz total; overlays/profiles <2 MB; hard cap <25 MB; no per-riwayah span JSON; D-07/D-13 tests |
| G-37 | **Medium** | Provenance/citation/confidence for all new rules; several Medium/Low/conflicts (Susi 11:41, Qunbul ṣirāṭ, Warsh 68:1, Ishaq/Idris sakt, Hisham waqf, Duri 39:7) must be marked, not silently encoded | No per-rule citations/confidence in profiles (profiles don't exist); `data/` has no metadata | Profile `rule_confidence` per rule/citation; `limitations`; scholarly review checklist; conflicts in manifest/notes |
| G-38 | **Low/Medium** | Deferred advanced scope: full Hamza/Hisham waqf on hamza, full imala word lists, full idghām catalogs/blockers, full farsh corpus, muqattaat lengths, rawm/ishmām, full ya'at catalogs, basmala/juncture modes, Abu Ja'far rare waqf words | §2.16 | Explicitly deferred in profiles/README and §5.8; no hidden partial claims |

### 3.4 Backward-compatibility constraints (must be preserved/versioned)

1. **Default Hafs output** remains bit-identical: 86 dims, 41/13/3/6/23 slices, exact sorted `rule_names`, same `quran.json` text/basmala quirk, same `SifatEditor`/`SecondaryPhonemeEmbedder`, existing tests unchanged (or parameterized with frozen Hafs golden snapshots).
2. **Existing Hafs code path frozen:** do not change `secondary_embedder.py`, `sifat_editor.py`, `harakat_embedder.py`, `letters_embedder.py`, `sifat_embedder.py`, `tajweed_rules_embedder.py`, `rules_gen/*` logic for Hafs; wrap/extend outside.
3. **Data bootstrap:** constructor must become offline/no-subprocess/no-write; compressed Hafs packs committed; explicit regeneration only.
4. **TajweedEmbedding list semantics:** `words`, `stop_variants`, `start_variants`, `realize`, `extend_segment`, `word_index_of` unchanged; new attributes additive; `extend_segment` propagates/offsets metadata.
5. **License compatibility:** repo is Waqf Public License 2.0 (non-commercial; commercial permission needed); third-party data terms add restrictions; include NOTICE/manifest and legal review.

---

## 4. Data & source feasibility for all 20 riwayat

### 4.1 Source inventory

| Source | What it offers | Riwayat covered | License / terms | Offline/bundling | Verdict |
|---|---|---|---|---|---|
| **Quranpedia dumps** [Q1] (`quranpedia.net/dumps?lang=en`, version 2026-12-29; manifest `2026-12-29`) | Gzipped JSON mushaf dumps ids 1–11 + index; versioned, sha256 manifest; 8 distinct riwayat + 3 Hafs editions/Tajweed | Hafs (1; also 2/3 variants, 11 tajweed), Warsh (4), Bazzi (5), Duri Abi Amr (6), Qalun (7), Qunbul (8), Shu'bah (9), Susi (10) — **8 riwayat** | Republishing downloadable DB requires credit + link + version; in-app free without attribution; KFGQPC-derived texts | ~405–425 KB gz per mushaf; ~3 MB gz total; excellent | **Primary full-text source for 8 riwayat**; raw dumps local `/tmp/tj_probe`; hashes pinned in architecture §0.1 |
| **Quranpedia `qiraat.json.gz`** [Q2] | Per-ayah qira'at annotation dataset: `schema /v1/ayah/{surah}/{ayah}/qiraat`, 3,456 ayahs, 111 surahs (missing 95, 103, 113), 116,919 rawi–ayah mentions; Arabic `qiraa_text` + audio links; all 20 rawis | **all 20** (not full text; variant notes) | Quranpedia license (same terms); version 2026-12-26 in file | ~1.07 MB gz; local `/tmp/tj_probe` | **Cross-check/citation/evidence source**, not a text source; use for examples/rule hints; beware duplicates/khulf and missing 3 surahs |
| **Quranpedia `qiraat-index.json.gz`** [Q2] | Index of 10 qira'at, 20 rawis, `has_mushaf`/`has_audio`/`mushaf_id` | all 20 | same | 3.4 KB gz | Confirms `has_mushaf=false` for Hisham/Ibn Dhakwan and all 10 new rawis; only 8 have mushaf ids 1,4-10 |
| **KFGQPC fonts/packs** [K1] (`fonts.qurancomplex.gov.sa/files/fonts/...`) | Unicode/604-page packs: hafs-3.0, warsh-3.0, qalun-3.0, bazzi-3.0, shubah-3.0, susi-3.0, duri-2.0, qumbul font (via Quranpedia); Rushd app/printed mushafs for 20 | 8 full digital; 20 printed/app | King Fahd Complex EULA "use and unmodified distribution" | Individual pack downloads; no bulk text for 12 | Full-text provenance upstream of Quranpedia; verify derived normalization; legal review for redistribution |
| **`mohcineelharras/qiraat-dataset`** [QD1] | Tier A: 8 full KFGQPC Unicode JSONs; Tier B: **2,270 farsh al-ḥuruf positions** across all 20 riwayat/114 surahs (from `santrirevo-droid/qiraat-table`, anchored to al-Nashr ed. al-Dabbaʿ + al-Budur al-Zahirah); 2,514 total differences; 246 disputed boundaries; `ayah_alignment.json` for six counting schools; provenance pinned SHAs/22 raw sources | **all 20** (farsh only for 12; no full text/usul) | Dataset structure/derived JSON CC BY 4.0; scripts/schemas MIT; KFGQPC text + Tanzil terms; attribution required | Raw files ~7.5 MB surah diffs + 2.7 MB alignment; local `/tmp/tj_qiraatds`; usable as build-time overlay source | **Primary overlay/farsh source for 12** and cross-check for all 20; farsh only (no usul/full text); requires attribution + upstream terms |
| **`Youssef-osama33/Quran` (`qiraat-data`)** [QD2] | Diff-based dataset for **all 20 riwayat** from Shatibiyyah/Durrah + 6 counting schools; v0.3.0-alpha covers only **38 surahs** (Fatiha + Juz Amma 078–114); 722 diff/rendered files; draft status; Hafs base tokenized | all 20 (38 surahs only, draft) | Dual: code MIT, dataset CC BY 4.0, base text public domain/KFGQPC attribution; draft must not be represented as verified | GitHub; alpha/draft | Supplementary fixture/cross-check for Juz Amma only; **not full 20 coverage**; do not gate full acceptance on draft; attribution |
| **`quran-ws/quran-text`** [QD3] | 7 printed riwayat, 77,434 words, shared word index, 277 differences, CC BY 4.0/KFGQPC terms | 7 riwayat (subset of 8) | CC BY 4.0 data / KFGQPC terms | GitHub/npm | Cross-check for existing full packs; not new coverage |
| **`risan/quran-json`** [Q13] | Static JSON CDN, scripts incl. warsh/qalun/duri/shubah/susi; `number_in_hafs` | 5 non-Hafs + Hafs | Overall CC BY-SA 4.0; KFGQPC/Tanzil provenance | CDN timed out earlier; GitHub reachable | Secondary cross-check; lacks Bazzi/Qunbul; not primary |
| **`adelpro/open-quran-view`** [Q11] | 604-page packs with fonts, provenance, sha256; 7 riwayat packs (hafs, shubah, warsh, qalun, bazzi, duri, susi) | 7 | KFGQPC EULA | GitHub | Verification/provenance for existing 7; no new riwayat |
| **QUL / Tarteel** [Q14] | Hafs scripts/translations/recitations; catalog; no live REST API | Hafs only | resource-specific | download-first | Cannot supply 20 riwayat |
| **Quran Foundation Content API v4 Qira'at** [API1] | 11 routes under `/content/api/v4/qiraat/`: `readers` (10), `transmitters` (20), `junctures`, `readings/{id}`, matrix by verse/chapter/range/count; response includes `text_uthmani`, `text_imlaei`, `text_qpc_hafs` and reader/transmitter attribution | **10 readers / 20 transmitters** (list endpoints; all 20) | Requires OAuth scope `qiraat.read`/`qiraat`; production-only (not prelive); **no redistribution/licence terms stated** on docs | Online auth-gated; no documented bulk download | Best verification/licensing path for the 12 if access/permission obtained; **not bundled** without permission; use online only |
| **`mosakrm0/thetenqiraaat`** [Q12] | KFGQPC full text for 8 riwayat; 12 other riwayat as Hafs-baseline annotated (`qiraat_variants` 20k farsh/usul records, 710 ayah-count notes, 604-page annotations); audio resolver | 8 full + 12 annotated | **No license shown** in repo | Repo (501 MB-ish DB?) | Reference only; **do not vendor** without license; its annotations can inspire fixtures, not a licensed text source |
| **surahquran.com interactive mushaf** [Q15] | Advertises 10 readers/20 narrators; written-text menu only 8 riwayat (Hafs, Shu'bah, Warsh, Qalun, Susi, Qunbul, Duri, Bazzi); others profiles/audio | 8 written | "All rights reserved for every Muslim ©2016–2026"; no open license | Web only | Not a new source; no open license |
| **KFGQPC Rushd / printed mushafs / archive PDFs** [K1, W8] | Printed mushafs/PDFs for 20 (Dar al-Sahaba, quranpdf etc.), scans | 20 (print) | Copyright/EULA; PDF not Unicode | Not machine-readable; OCR unreliable | Source of truth for scholarly verification, not bulk text; no redistribution without permission |
| **Quranpedia qiraat page** [Q3] | Shows 20 riwayat; written mushaf links only 8; audio links | all 20 audio / 8 written | Quranpedia license + audio reciter terms | web | Confirms 8 written; not new text |

### 4.2 Local Quranpedia probe facts (verified)

- **Dump IDs:** 1 Hafs (6,236), 2 Hafs text edition, 3 Hafs Nastaliq, 4 Warsh (6,214), 5 Bazzi (6,220), 6 Duri (6,218), 7 Qalun (6,214), 8 Qunbul (6,220), 9 Shu'bah (6,236), 10 Susi (6,218), 11 Hafs Tajweed colour. `qiraat-index` `has_mushaf` flags are `true` only for rawi IDs 1–10 excluding 7/8 Hisham/Ibn Dhakwan and 11–20 (all new): i.e., only 8 full texts. All 20 rawis have `has_audio=true` in `qiraat-index` (audio is not needed for this library).
- **Q2 numbering caveat:** `qiraat.json` ayah keys do not always equal Hafs numbering (e.g., the 1:4 `مَٰلِكِ/مَلِكِ` entry appears under Q2 1:3; Q2's Fatiha uses a local/riwayah-like numbering). Always locate a variant by word/role and cross-check with the Hafs ref in this report; QD1's `ayah_by_system`/`ayah_alignment` gives explicit mappings.

**Observed local probe hashes (computed 2026-12-31 on files in `/tmp/tj_probe`; not committed):** the decompressed-JSON hashes reproduce the values pinned in [A10] §0.1. The `.gz` hashes are the bytes observed in this session (they can differ from the manifest due to recompression; pin the decompressed JSON hash).

| File | `.gz` / file SHA-256 (observed) | Decompressed JSON SHA-256 (observed) | Ayahs |
|---|---|---|---:|
| `mushafs-1.json.gz` (Hafs) | `b477f3ac202454e9b6bed84093af69a76d77a0586a091a4c090fceabcaca82de` | `b4c38ad94413de833484c7c79d708bbc7978743f274b57063d3b74c47e082202` | 6,236 |
| `mushafs-4.json.gz` (Warsh) | `ef8d15e41ff114b12fb2e40bb9cc0a2b64c799987b35b7698c05cc3269c3f8e4` | `fcb36280be592ffe1074b181e90c2943b4467bb3e8f355d4fea24902a6c2cd67` | 6,214 |
| `mushafs-5.json.gz` (Bazzi) | `2cf468bcfca22eb5b42af4b850f0c25148a90cfeec87bc954194b7ed391928ef` | `487a40a5e82799d7d2d7d085a609111600b577c0e1a04eee332db176df8440d0` | 6,220 |
| `mushafs-6.json.gz` (Duri) | `6c4cbc1a038c2a582b0c23bdd348b8df7582315b2defde70107032ef286c3db5` | `02acf7166d4a59daf70df2d5737cb7787f3700e0dce8717d3b99d274925fc045` | 6,218 |
| `mushafs-7.json.gz` (Qalun) | `a9279fac907082e02d293573eb39de88a4d20b6cec14506117dec3209b42d03c` | `2748f29f1cab66e27d38b90898143ff3b73a0da59dea4789e236ba745503555a` | 6,214 |
| `mushafs-8.json.gz` (Qunbul) | `521499e32de4cbf2c18c7757600c1b29921b3b000b7ca3cae9f2292d4aecafad` | `54ffaacb67e8d540cea2390e5797e35e84acd8e5684ad3f016652ee8ff33b957` | 6,220 |
| `mushafs-9.json.gz` (Shu'bah) | `550ee7335fee70093a9d73a59a65ca79368cb3cdce807a58971c43aabafb4583` | `740b54b36e8e46ef6d5e839686aa938ebd617839c96d91f81b74f5295875827b` | 6,236 |
| `mushafs-10.json.gz` (Susi) | `23206a4781fb123250b5dad3f0f9d1f6d8bf06593406cdce1a45d653ee2856b7` | `0a24fa22f57a6e0ffa8f454a00d7cfe0995fc25d03ae03ce8a134f53850241bb` | 6,218 |
| `qiraat.json.gz` | `abf8207e56b13d5b6be6f9dcf236dc85c9a3532b1e8960e41c7c0bc41f0cc90f` | `5fb3934e89086e6dbab2eec4b31fd3b38aa8c35bd96b5b796b1e8b4411fe94b6` | 3,456 (111 suras) |
| `qiraat-index.json.gz` | `2e0ae2a906576cb9d38fd13ea09a8e40f97b3b1a5c068c54947678cae6436ab7` | `534a66312be29daad962e1650c22aec50b94fd8f9d9d76c62942acfbc11e96fe` | 20 rawis |
| `manifest.json` / `LICENSE.md` | `4690678bbd9b4f88b082e7e44ee23cb4ca76590bbbad2f10462c694a2cb0e5de` / `acf23898046108dc15a21ff61a2e4b11b2d83bd6d453759f014fc366502f802b` | — | — |
- **Schema:** `{license:{version,en,ar,...}, schema:"/v1/mushafs/<id>", data:{id,name,description,bismillah,rawi,surahs:[{id,name,ayahs:[{number,text,number_in_hafs:[int],...}]}]}}`. Normalization audit and raw hashes are in archive architecture §0.1–§0.2 (reuse; do not re-derive in this report). Key observed counts: 6,214 Warsh/Qalun; 6,220 Bazzi/Qunbul; **6,218 Duri/Susi** (conflict with classical 6,217 Madani I / 6,204 Basri recorded); 6,236 Shu'bah/Hafs. Basmala: Warsh/Qalun/Duri/Susi omit basmala from ayah texts (Fatiha 1:1 = `الحمد لله...`; `data.bismillah` separate); Bazzi/Qunbul/Shu'bah include basmala as Hafs 1:1 (like Hafs). `number_in_hafs` is **per-surah**, **many-to-many** (lists of 1–3 Hafs ayah numbers), contiguous/non-decreasing; 1:1 unmapped for Duri/Susi; must be audited. High.
- **qiraat.json stats (local probe):** 3,456 ayahs, 111 surahs (missing 95, 103, 113), 116,919 rawi–ayah mentions. Per-rawi mention counts: Nafi/Qalun 6,995; Warsh 5,870; Bazzi 5,750; Qunbul 5,756; Duri Abi Amr 5,954; Susi 5,788; Hisham 5,792; Ibn Dhakwan 5,797; Shu'bah 5,739; Hafs 5,738; **Khalaf Hamza 6,017; Khallad 5,823; Abu al-Harith 5,731; Duri Kisa'i 5,732; Ibn Wardan 5,745; Ibn Jammaz 5,739; Ruways 5,748; Rawh 5,731; Ishaq 5,737; Idris 5,737**. Structure: `data[] = {surah,ayah, qiraat:[{ayah_word, qiraat:[{qiraa_text, rewayat:[{rawi:{id,name,full_name,qiraa:{id,short_name,full_name}}, audio}]}]}]}`. Uses rawi ids 1–20 matching qiraat-index (Duri Abu Amr id 5 vs Duri Kisa'i id 14; Hamza Khalaf id 11 etc.). High for stats; annotations are secondary data (Medium for rule claims; duplicates/khulf noted in §2).
- **Full-pack normalizer requirement:** KFGQPC raw orthography in the 8 dumps uses Arabic Extended-B (`U+0870–U+0879`, `U+0887/0888`), `U+06EC` waṣl zero/ibdāl marker, `U+065C` taqlīl/imala marker, `U+06EA`, open tanwīn (`08F0–08F2`), KFGQPC tanwīn glyphs (`0657/065E/0656`), etc. The existing 41-letter/13-haraka map cannot consume raw dumps; a build-time normalizer with zero-unknown audit is mandatory (archive §0.2 has the mapping table; reuse). **Overlay `text_ar` from QD1 uses a different Tanzil/Uthmani-ish orthography** (`مَـٰلِكِ` with tatweel+dagger, `ٱلصِّرَٰط`, etc.) and also needs canonicalization before word matching. High.

### 4.3 Per-riwayah data availability (all 20)

| Riwayah | Full open Unicode text? | Ayah count / numbering | Available sources | Offline usable? | Recommended support level |
|---|---|---|---|---|---|
| `hafs` | **Yes** (existing Tanzil; Quranpedia 1; KFGQPC) | 6,236 Kufi | current `quran.json`, [Q1], [QD1] Tier A, [K1] | Yes (existing corpus) | **full (legacy 86)** |
| `shubah` | **Yes** | 6,236 Kufi | [Q1] id 9; [QD1] Tier A; [Q11] | Yes | **full** |
| `warsh` | **Yes** | 6,214 Madani II | [Q1] id 4; [QD1] Tier A; [Q11]; [Q13] | Yes | **full** |
| `qalun` | **Yes** | 6,214 Madani II | [Q1] id 7; [QD1] Tier A; [Q11]; [Q13] | Yes | **full** |
| `bazzi` | **Yes** | 6,220 KFGQPC print (6,219 Makki classical) | [Q1] id 5; [QD1] Tier A; [Q11] | Yes | **full** |
| `qunbul` | **Yes** | 6,220 KFGQPC print (6,219) | [Q1] id 8; [QD1] Tier A | Yes | **full** |
| `duri_abu_amr` | **Yes** | **6,218 observed** (classical Madani I 6,217 / Basri 6,204 — conflict) | [Q1] id 6; [QD1] Tier A; [Q11]; [Q13] | Yes | **full** |
| `susi` | **Yes** | **6,218 observed** (same conflict) | [Q1] id 10; [QD1] Tier A; [Q11]; [Q13] | Yes | **full** |
| `hisham` | **No open full text** | Overlay uses 6,236 Hafs; classical Shami 6,226 (unverified) | [Q2] annotations; [QD1] Tier B farsh; [QD2] diff (38 surahs, draft); [API1] (if access); KFGQPC print/Rushd | Overlay only; farsh from QD1/Q2; no full text | **overlay** |
| `ibn_dhakwan` | **No open full text** | Same | Same | Same | **overlay** |
| `khalaf_an_hamza` | **No open full text** | 6,236 Kufi (same as Hafs) | [Q2] 6,017 mentions; [QD1] Tier B; [QD2] draft; [API1]; KFGQPC print | Overlay only (Hafs numbering natural) | **overlay** |
| `khallad` | **No open full text** | 6,236 Kufi | [Q2] 5,823; [QD1]; [QD2]; [API1] | Overlay only | **overlay** |
| `abu_al_harith` | **No open full text** | 6,236 Kufi | [Q2] 5,731; [QD1]; [QD2]; [API1] | Overlay only | **overlay** |
| `duri_kisai` | **No open full text** | 6,236 Kufi | [Q2] 5,732; [QD1]; [QD2]; [API1] | Overlay only | **overlay** |
| `ibn_wardan` | **No open full text** | 6,217 Madani I primary (alt 6,214) | [Q2] 5,745; [QD1] Tier B + alignment; [QD2]; [API1] | Overlay only; classical map via [QD1] alignment (verify) | **overlay** |
| `ibn_jammaz` | **No open full text** | 6,217 (alt 6,214) | [Q2] 5,739; [QD1]; [QD2]; [API1] | Overlay only | **overlay** |
| `ruways` | **No open full text** | 6,204 Basri | [Q2] 5,748; [QD1] Tier B + alignment; [QD2]; [API1] | Overlay only; classical map via [QD1] alignment (verify) | **overlay** |
| `rawh` | **No open full text** | 6,204 Basri | [Q2] 5,731; [QD1]; [QD2]; [API1] | Overlay only | **overlay** |
| `ishaq` | **No open full text** | 6,236 Kufi | [Q2] 5,737; [QD1]; [QD2]; [API1] | Overlay only (Hafs numbering natural) | **overlay** |
| `idris` | **No open full text** | 6,236 Kufi | [Q2] 5,737; [QD1]; [QD2]; [API1] | Overlay only | **overlay** |

**Candid conclusion:** Only **8 of 20** have open full Unicode texts. For the other **12**, no complete open full Unicode mushaf was found as of 2026-12-31. What exists is: (a) two independent-ish annotation/farsh sources covering all 20 ([Q2] 3,456 ayahs; [QD1] 2,270 farsh positions with al-Nashr refs + six-school ayah alignment); (b) a draft 38-surah diff dataset [QD2]; (c) online Quran Foundation API v4 with all 20 readers/transmitters (OAuth; production; redistribution unclear); (d) KFGQPC printed/app mushafs (not bulk Unicode, EULA). Therefore honest support for all 20 in one pass = **8 full text + 12 overlay/rule-profile**, with overlay fidelity clearly bounded (curated/adapter farsh overlay + implemented usul profile; full farsh and advanced waqf not complete). This satisfies "20 riwayat supported" only if the release states the support levels explicitly; it does not satisfy "20 full independent mushaf texts" and must not claim that.

### 4.4 Licensing, attribution, redistribution constraints

- **Quranpedia** [Q1/Q2]: free in apps/websites/research tools without in-app attribution required; **republishing data in full or in part as a downloadable database/dataset requires crediting Quranpedia.net with a link and stating the dump version**. Content is continuously corrected; keep copies current via `/api/v1/changes?since=<version>`; provided as-is. Ship `NOTICE.md` + `MANIFEST.json` crediting Quranpedia.net (`https://quranpedia.net`, version `2026-12-29`, per-file internal versions `2026-12-26/30`) and noting KFGQPC editions.
- **KFGQPC** [K1]: EULA "use and unmodified distribution" per open-quran-view [Q11]; the Quranpedia dumps are KFGQPC-derived editions; embedding transformation/normalization and pip bundling should be legally reviewed. Keep raw dumps reproducible via `sources.json` hashes; consider optional downloadable pack vs bundled if legal review is unfavourable; always allow `data_dir`.
- **`qiraat-dataset`** [QD1]: structure/derived JSON **CC BY 4.0** (attribution + link + changes indication; state if modified, e.g., "normalized/derived overlay"); scripts MIT; verbatim Quranic text subject to upstream KFGQPC and Tanzil (CC BY 3.0) terms. Add attribution in NOTICE/MANIFEST and do not claim Quranic text is "verified" where derived.
- **`Youssef-osama33/Quran`** [QD2]: code MIT; structured dataset (`meta/`, `diffs/`) CC BY 4.0; base text public domain/KFGQPC attribution; modifications must not be represented as verified qiraat-data output. Only 38 surahs/draft.
- **Quran Foundation API** [API1]: OAuth `qiraat.read`; production-only; docs state no redistribution/licence terms for Qira'at content. Use for online verification (if credentials obtained) or seek written permission before bundling; do not assume open.
- **`thetenqiraaat`** [Q12]: **no license shown**; do not vendor/copy code/data. Reference only for concepts/fixtures (independently re-derived from primary/open sources).
- **Tanzil** [Q14]: Hafs existing terms; no qiraat texts. **QUL** Hafs-only. **Quranpedia qiraat page / surahquran** not open text licences.
- **Repo license**: Waqf Public License 2.0 (non-commercial; commercial requires permission). Third-party terms may further restrict; include all notices; legal review recommended before shipping overlays/full packs.

### 4.5 Size/performance budget for 20 (recommended)

- 8 full text packs: existing Hafs ~0.78 MB gz + 7 non-Hafs ~2.5–3.0 MB gz (observed dumps 405–425 KB gz each) → **~3.5–4.0 MB gz** total.
- Profiles (20) + overlays (12) + `sources.json`/manifest + compact ayah-alignment (optional): expect **< 2 MB**; total **< 10 MB** (hard cap **25 MB**, D-07/D-13). No per-riwayah 9 MB span JSON. Overlays are small JSON/diff tables; lazy-load; no constructor full-pack parse (profile/manifest only <100 ms; pack lazy ~50 ms). Do not precompute full rule spans for all 20 in constructor; use deterministic engine on text + hints + profile. qiraat-dataset raw not bundled (build-time only); derived overlay data attributed.

### 4.6 What can be verified offline vs what cannot

- **Offline-verifiable:** manifest/sha256/ayah counts/surah counts/key verses for the 8 full packs; local numbering/mapping audits; overlay op validity/range/word occurrence/normalized key-verse results; profile schema/citations/confidence presence; all 20 registry/aliases/errors; 20×20 profile/vector differential tests on curated fixtures; invariants on representative corpus; Hafs golden regression; secondary stop/start invariants; size budget; no network/subprocess at runtime.
- **Not offline-verifiable (needs scholarly/legal/online work):** correctness of the 12 overlays' full farsh/usul beyond curated fixtures; exact 20-riwayah classical `waqf on hamza`/imala idiom tables; Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub/others' full text orthography/ayah counts; Quran Foundation API content/terms; legal redistribution of KFGQPC-derived packs/overlays; ijāza-level sign-off. Tester must gate only on High/verified Medium fixtures and record anything else as deferred/optional.

---

## 5. Acceptance criteria / verification matrix for the 20-riwayah tester

### 5.1 Definition of "fully and correctly implemented" for the recommended 20 scope

A release passes only if **all** of the following hold for the stated MVP scope:
1. **All 20 riwayat selectable/supported** with explicit support levels: 8 `full` (`hafs`, `shubah`, `warsh`, `qalun`, `bazzi`, `qunbul`, `duri_abu_amr`, `susi`) and 12 `overlay` (`hisham`, `ibn_dhakwan`, `khalaf_an_hamza`, `khallad`, `abu_al_harith`, `duri_kisai`, `ibn_wardan`, `ibn_jammaz`, `ruways`, `rawh`, `ishaq`, `idris`); registry has 10 qira'at/20 riwayat; aliases/errors work; default Hafs is bit-identical legacy 86-dim.
2. **Data:** 8 full packs with manifest/sha256/counts (no network/subprocess at test time); 12 overlay packs validated against Hafs base with `support_level="overlay"`, `ayah_numbering="hafs"`, `classical_ayah_count`/`numbering_school` metadata, `limitations`, `farsh_overlay_coverage`; `NOTICE.md`/`sources.json` attribution; size budget.
3. **Layout:** versioned layouts; legacy Hafs 86/23 frozen; extended layout (`riwayat-extended-20`, 97 dims/34 rules per §6.2, or architect-approved equivalent) with fixed order and `rule_metadata`/`optional_faces`; existing Hafs tests pass unchanged.
4. **Rule matrix:** all High (and data-verified Medium) items in §5.5 pass positive, negative, and cross-riwayah checks; Medium verify-from-data items either verified during development or moved to deferred; Low items documented only.
5. **Invariants:** §5.4 pass corpus-wide for the 8 full packs and representative/corpus fixtures for the 12 overlays with zero failures.
6. **20×20 anti-cosmetic:** every pair of the 20 riwayat has at least one verified difference in letters/harakāt/ṣifāt/rule flags/madd policy/optional_faces; no two profiles/signatures identical (§5.6).
7. **Secondary waqf/ibtidāʾ:** §5.7 pass for implemented rules; deferred stop rules explicitly listed.
8. **Honesty/provenance:** every `supported_rules` entry has citation + confidence; no unimplemented rule claimed; overlay never presented as full text; conflicts recorded; limitations documented.

"Fully and correctly implemented" **does not** mean complete farsh parity or complete classical rule coverage for all 20; deferred items are listed in §5.8/§6.1.

**MVP rule families per riwayah group (bound for one development pass):**

| Group | Must-have in MVP (High + verified Medium) | Deferred/stretch |
|---|---|---|
| **All 20 common** | Registry/API/layout/madd policy; shared madd types/tabiʿi/ʿāriḍ/lin/lāzim; shared nūn/mīm/tanwīn iqlāb/idghām/ikhfāʾ/iẓhār (with profile triggers); qalqalah; lām shamsiyyah; hamzat waṣl; shared waqf/ibtidāʾ + invariants; provenance/citations; mandatory farsh vectors in §5.5 | Full farsh; rawm/ishmām; muqattaat lengths; full idghām catalogs; basmala vector modes; scholarly sign-off |
| **Hafs, Shu'bah, Warsh, Qalun, Bazzi, Qunbul, Duri, Susi** | Full 10-riwayah M1–M14 (corrected per §2.0.4) + new corrections: Ibn Kathir hāʾ after sākin (2:2/25:69); Qunbul ṣirāṭ sīn khulf; Hafs 25:69 ṣilah; 3:81/68:1/83:14/11:41/17:72 expanded sets; Warsh 2:125 lam taghlīz; Susi 2:2 idghām; Qalun 9:109 هار | Full Warsh exception lists; full Duri/Susi imala/taqlil lists; Qalun optional faces beyond core; full yāʾāt/iḍāfa |
| **Hisham, Ibn Dhakwan** | Existing overlay ops (1:4, 2:125, 3:75, 25:69, 39:7, 41:44, 67:3, 68:1, 83:14, 2:6 metadata) + confirmed 2:125/33:53/75:27; Hisham 41:44 single hamza; Ibn Dhakwan 10:13 imala and 3:75 ṣilah 4; Hisham 33:53 إناه imala; Hisham 75:27 ishmam qaf; Hisham 2:125 بيتى fatha vs Ibn Dhakwan sukun; 9:109 جرُف/جرْف | Hisham waqf on hamza; full Ibn Amir farsh/idghām/imala; 2:6 two faces; full overlay farsh beyond curated/Tier B |
| **Hamza (Khalaf, Khallad)** | Madd 6/6; sakt: Khalaf separated sākin + al/shayʾ (Q2 2:6/10:50/10:51), Khallad al/shayʾ khulf only; no four-Hafs sakt (idghām at 83:14/75:27 etc.); imala core (11:41, 17:72, 83:14, 33:53, 10:1, 19:1, 20:1, 36:1); no-ghunnah idghām Khalaf vs Khallad (2:125, 3:75, 41:44); hāʾ kināya sukūn (3:75, 4:115), ḍamma 3 words (1:7/10:11/41:44); two-hamza taḥqīq (2:6, 41:44); 52:37 ishmām ṣād; 1:7 ishmām (Khalaf) vs Khallad khulf; 67:3 idghām+imala (both Hamza); 68:1 izhar; 3:81/83:14 idghām; basmala/juncture metadata; key farsh overlay | Waqf on hamza (full); full imala word lists; full sakt routes/khulf; full idghām catalogs (dāl قد, tāʾ taʾnīth, هل/بل, Khallad 5-letter dhāl, bāʾ/fāʾ differences); hāʾ al-sakt full; hamza-specific farsh full |
| **Kisa'i (Abu al-Harith, Duri)** | Madd 4/4; imala core (11:41, 17:72, 83:14, 33:53, 10:1, 19:1, 20:1, 36:1, 2:24 Duri ra, 7:44/9:109 نار/هار); Duri vs Abu Harith split (2:24/2:34/7:44/9:109; 2:85 lam→dhāl Abu Harith); hāʾ kināya ṣilah 4 (3:75/4:115), 24:52/39:7/7:111; idghām core (3:81, 67:3, 68:1, 83:14, 2:125 iẓhār, ذ in 5 letters, dāl قد, etc. bounded); two-hamza taḥqīq (2:6, 41:44); 10:50 أرأيت deletion; 7:44 نَعِمْ; 52:37 ṣād+tafkhīm; 7:111 أرجهِ; 19:1/20:1/36:1 muqattaat imala; ha tanith stop (Medium; may be stretch) | Full Kisa'i imala/hāʾ al-taʾnīth conditions; full idghām lists; hāʾ of هو/هي; full waqf/farsh; hāʾ al-sakt |
| **Abu Ja'far (Ibn Wardan, Ibn Jammaz)** | Madd 2/4; ṣilat mīm always 2 (1:7, 2:6, negative 2:216); ikhfāʾ khāʾ/ghayn (10:15, 11:103, 20:101; exceptions 4:135/17:51/5:3 Medium); sākin-hamza ibdāl (2:3, 2:14, 16:33, 7:44; exceptions 2:33/54:28 Medium); two hamza (2:6/41:44 tashīl+idkhāl, 2:13 ibdāl wāw; أئمة exceptions Medium); sakt muqattaat (2:1, 10:1, 19:1, 20:1, 36:1, 68:1); no sakt four Hafs positions (idghām/ikhfāʾ); idghām dhāl/thā→tā (3:81, 4:115 etc.) + 68:1 sakt; hāʾ kināya words/rawi splits (3:75, 4:115, 24:52, 39:7, 7:111, 20:75, 25:69); 90:7/99:7; farsh 2:184/185, 3:81, 3:91, 4:18, 5:53, 7:44, 20:75, 25:69 | Full Abu Ja'far hamza/moving sets; full waqf (أبت/اللائي/عادا الأولى/ردءا/محياي); full hāʾ kināya rawi tables; full farsh |
| **Ya'qub (Ruways, Rawh)** | Madd 2/4; hāʾ pronoun ḍamma (Hamza's 3 words + every plural/dual/feminine after sākin yāʾ; 1:7, 10:9 etc.; Ruways additional deleted-yāʾ khulf); hāʾ kināya qasr/sukun words (3:75, 4:115, 39:7, 7:111, 20:75, 99:7); yāʾāt al-zawāʾid prove both (27:36, 43:68; Ruways/Rawh split); 3:81 Rawh idghām vs Ruways iẓhār; 68:1/83:14 idghām (no imala); 2:6 Ruways tashīl vs Rawh taḥqīq; 2:13 Ruways ibdāl vs Rawh taḥqīq; 75:27 ishmam qāf Ruways only; 1:7 Ruways sīn vs Rawh ṣād; 2:185 ولتكملوا; 5:53; 90:7; 25:69; 2:24 Ruways imala (Medium/verify); ha sakt stop list (Medium; stretch) | Full Ya'qub idghām word list; full hāʾ al-sakt list; full yāʾāt; Ruways deleted-yāʾ ḍamma exceptions; full farsh; no full text |
| **Khalaf al-Ashir (Ishaq, Idris)** | Madd 4/4; imala core (same vectors as Hamza/Kisa'i: 11:41, 17:72, 83:14, 33:53, 10:1, 19:1, 20:1, 36:1); two-hamza taḥqīq (2:6, 41:44); 68:1/3:81/83:14 idghām; 67:3 iẓhār+imala; 52:37 ṣād+tafkhīm; 1:4 مالك; 3:75/4:115 ṣilah 4; 24:52/39:7/7:111; 7:138/8:59/22:39/24:57 khulf Idris vs Ishaq (Medium); basmala/juncture metadata; key farsh overlay | Ishaq/Idris sakt routes (Medium/Low); full farsh; full imala lists; full idghām catalogs; no full text; scholarly review |

### 5.2 API / registry / metadata / layout tests (A-series)

| ID | Test | Expected |
|---|---|---|
| A-01 | `TajweedEmbedder()` default | `.riwayah=="hafs"`, `.qiraah=="asim"`, `embedding_dim==86`, `n_letters==41`, `n_harakat==13`, `n_pause==3`, `n_sifat==6`, `n_rules==23`, exact legacy `rule_names`/`idx_*`, `layout_version=="hafs-legacy-1"` |
| A-02 | All 20 IDs + aliases + Arabic + case/punctuation normalization | Each alias resolves to its canonical ID; identical output for alias vs canonical; `.riwayah_info` populated; plain `khalaf` ambiguity error lists both `khalaf_an_hamza`/`khalaf_al_ashir`; plain `duri` → `duri_abu_amr` only; `duri_kisai` never aliases to `duri` |
| A-03 | Errors | `riwayah="nope"` → `UnknownRiwayahError(ValueError)` listing all 20 IDs; no known-unsupported list remains (all 20 supported); ambiguous aliases raise documented error; no silent fallback to Hafs |
| A-04 | `available_riwayat()` / registries | Exactly 20 IDs in §1.3 order; `QIRAAT_REGISTRY` 10 entries with 2 riwayat each; `RIWAYAT_REGISTRY` 20 entries with fields `id, qiraah, qiraah_id, rawi, display_name, arabic, aliases, ayah_count, classical_ayah_count, ayah_numbering, numbering_school, tariq, tariq_detail, text_source, license, source_version, support_level, supported, confidence, limitations` |
| A-05 | `.riwayah_info` for all 20 | Contains all A-04 keys + `madd_policy`, `supported_rules`, `rule_confidence`, `citations` (non-empty), `optional_faces`, `profile_version`, `layout_version`, `text_sha256`/`text_source`; `support_level` is `full` for exactly 8 and `overlay` for exactly 12; overlay has `ayah_numbering=="hafs"` + `classical_ayah_count`/`numbering_school` + `limitations` |
| A-06 | Layout | Module constants `LAYOUT_VERSION_LEGACY="hafs-legacy-1"`, `LAYOUT_VERSION_EXTENDED` (`riwayat-extended-20`); legacy 86/23; extended 97/34 with fixed order legacy 23 then 10 architecture names then `ha_kinaya_damma` (or documented architect-approved variant); adding rules never reorders existing indices within a version; `emb.layout_version` correct per instance |
| A-07 | CLI | `--list-riwayat` prints 20 lines (canonical ID, qiraah, support level, ayah count, text source); `--riwayah warsh --sura 1 --aya 1 --style short` works; `--riwayah khalaf_an_hamza` succeeds; unknown/ambiguous exits 2 with message; existing CLI tests unchanged |
| A-08 | Madd policy | For every one of 20 `riwayah_info["madd_policy"]` has keys `madd_munfasil`, `madd_muttasil`, `madd_badal`, `madd_6`, `madd_246`, `silat` with `counts`/`default`; values match §2.2.1 (new: Hamza 6/6, Kisa'i 4/4, Abu Ja'far 2/4 + silat [2], Ya'qub 2/4, Khalaf al-Ashir 4/4); `madd_count(rule, wajh)` validates membership |
| A-09 | Optional faces/khulf | `optional_faces` on embedder/embedding/riwayah_info exists; catalog covers Qalun silat (1:7/2:6) and التوراة/كهيعص (metadata), Warsh 2:6 ibdal, Warsh 17:72, Warsh 68:1, Hisham 3:75/2:6, Qunbul 1:6/1:7 sīn/ṣād, Ruways/Rawh 43:68, Ibn Wardan/Jammaz 24:52/39:7/3:91/4:18, Ishaq/Idris 7:138/8:59/22:39/24:57, Idris sakt route; each has `rule, faces, default_face, confidence, source`; no optional face asserted mandatory |
| A-10 | Returned object attrs | `TajweedEmbedding` exposes `.riwayah`, `.layout_version`, `.madd_policy`, `.optional_faces`, `.rule_metadata` (additive; list behaviour unchanged); `extend_segment` propagates/offsets |
| A-11 | `rule_metadata` | Embedder/embedding exposes per-index metadata for `sakt_kind`, `ishmam_kind`, `ikhfa_target`/trigger, `idgham_target`, `ha_kinaya_damma`, `imala/taqlil` carrier/word; legacy Hafs unaffected/empty or compatible |
| A-12 | Overlay metadata & effective text | Overlay riwayat: `get_text`/`text_to_embedding` use effective Hafs text (word_ops/delete_tokens applied), `ayah_numbering=="hafs"`, `hafs_ayahs_for`/`riwayah_ayahs_for_hafs` identity; `classical_ayah_count`/`numbering_school` recorded; no invented Shami/Basri map; `farsh_overlay_coverage` reported |
| A-13 | Public exports | `tajweed_embeddings` re-exports `SUPPORTED_RIWAYAT`, `RIWAYAT_REGISTRY`, `QIRAAT_REGISTRY`, `available_riwayat`, `get_riwayah_info`, `resolve_riwayah`, `UnknownRiwayahError`, `AmbiguousRiwayahError`, layout constants; package `__all__`/docs consistent |
| A-14 | Support-level honesty | No profile claims `support_level=="full"` without full pack; overlay `limitations` lists deferred items (waqf on hamza, full farsh, etc.); `supported_rules` only includes implemented rules; no "20 full texts" claim in metadata |
| A-15 | Determinism/offline | Constructing all 20 and embedding sample ayat works with network blocked and read-only package dir; no subprocess/writes; two constructions identical |
| A-16 | CLI/list formatting | `--list-riwayat` distinguishes full vs overlay; `--help` documents `--riwayah`; invalid values stderr + exit 2 |

### 5.3 Data integrity tests (D-series)

| ID | Test | Expected |
|---|---|---|
| D-01 | Manifest | `data/riwayat/MANIFEST.json` has per-riwayah entries for 20 (8 full packs + 12 overlays): `id, support_level, source_url, source_version, license, raw_json_sha256` (full) / `overlay_source`, `sha256` of pack/overlay, `ayah_count`, `classical_ayah_count`, `numbering_school`, `sura_count`, `normalization_version`, `rule_profile_version`; hashes match files |
| D-02 | Offline/read-only | Constructing all 20 and embedding sample ayat works with network blocked and read-only package dir; `data_dir` override tested with temp copy; no subprocess/network/writes |
| D-03 | Full pack corpus counts | 8 full packs: 114 surahs, counts match table (Hafs 6236, Shubah 6236, Warsh/Qalun 6214, Bazzi/Qunbul 6220, Duri/Susi 6218 observed), contiguous numbering 1..N, non-empty, key verses present (1:1/1:4/2:125/3:75/41:44/83:14/114:1), basmala rule per pack recorded |
| D-04 | Hafs corpus unchanged | Existing `quran.json`/`tajweed.rules.json` content/counts/version `wasl-4` unchanged; golden test matches |
| D-05 | Overlay validity (12) | Every `word_ops`/`delete_tokens`/`rule_ops` targets an existing word/letter occurrence in base Hafs; no out-of-range indices; old text matches exactly; resulting key verses (e.g., 1:4, 2:125, 3:75, 41:44 for Hisham/Ibn Dhakwan; 1:4, 2:125, 3:75, 41:44, 52:37, 67:3, 83:14 for new) match expected; Hafs markers removed where required (`ۜ`, `۬`, `۪`, `۫`, `ۣ` as profile dictates); no silent unchanged overlay (each overlay differs from Hafs on at least one fixture) |
| D-06 | Numbering/mapping | Hafs/overlay identity; full-pack `number_in_hafs` many-to-many lists contiguous/non-decreasing; per-surah coverage asserted except recorded Duri/Susi 1:1; `riwayah_ayahs_for_hafs`/`hafs_ayahs_for` correct; classical counts recorded with conflicts (Duri/Susi 6,217/6,204; Abu Ja'far 6,217 vs alt 6,214; Shami 6,226 unverified) |
| D-07 | Size budget | New packaged data < 8 MB, total package data < 25 MB; no per-riwayah 9 MB span JSON; compressed packs used |
| D-08 | Provenance/citations | Every `supported_rules` entry has ≥1 citation + confidence; `sources.json` pins URLs/versions/sha256; `NOTICE.md` credits Quranpedia.net + version + link, `qiraat-dataset` CC BY 4.0 attribution, KFGQPC/Tanzil notes, indicates derived/modified overlays; no unlicensed `thetenqiraaat` data committed |
| D-09 | Normalizer audit | Build-time canonical charset audit zero unknown codepoints for all 8 raw dumps and for overlay `text_ar`/effective text; raw samples fixture committed; key-verse token checks pass |
| D-10 | Profile schema | Each of 20 profiles validates: required metadata/features/madd_policy/rule_confidence/citations/limitations/optional_faces; features reference implemented rules only; overlay profiles declare `support_level=="overlay"` and `ayah_numbering=="hafs"` |
| D-11 | Overlay coverage honesty | Each overlay manifest records `farsh_overlay_coverage` (source entries applied/curated) and `deferred_rules`; tester asserts no claim of full farsh/usul beyond implemented; `supported_rules` matches implemented feature list |
| D-12 | qiraat.json audit (if used in build) | Build records Q2 version/hash (2026-12-26), checks against expected stats (3,456 ayat/111 suras/116,919 mentions) and records missing suras 95/103/113; Q2 is not bundled as a text source; any fixture citing Q2 records source/confidence |
| D-13 | Overlay effective text round-trip | Effective text after ops satisfies I-07/I-11; word_ops replacement text normalizes to canonical alphabet; optional faces correspond to real indices |

### 5.4 Invariants (I-series; all 20)

Corpus: full packs over representative surahs (1, 2 sample/whole, 18, 36, 75, 83, 114) plus full-corpus Hafs existing tests; overlays over the same representative refs + all overlay fixtures. Run where text exists; for overlays, invariants apply to effective text.

| ID | Invariant | Check |
|---|---|---|
| I-01 | Vector shape | Every vector shape `(emb.embedding_dim,)`, float |
| I-02 | Letter one-hot | Letter slice exactly one 1.0 per vector |
| I-03 | Haraka | Haraka slice at most one 1.0, values {0,1}; zero allowed (silent/ٔ/bare) |
| I-04 | Pause | 3 binary bits, category 0..7 |
| I-05 | Sifat | 6 bits; contextual istiʿlāʾ from profile-aware sifat editor; never contradictory bits (existing decode rules) |
| I-06 | Rules | Rule slice binary {0,1}; `rule_names` length == `n_rules`; order stable within layout version; `rule_to_index` consistent |
| I-07 | Vector count | == filtered canonical letter count of effective/`get_text` text; no vector for diacritics/markers/pause; `ۥ/ۦ` are letters/vectors |
| I-08 | Trigger sets | `qalqalah` only ق ط ب ج د; `hamzat_wasl` only ٱ; `lam_shamsiyyah` only ل; `ghunnah`/`ghunnah_tafkheem` only ن/م; madd rules only on carriers (incl. م with `silat_mim_jam` per contract); `naql` only Warsh acceptor+hamza; `lam_taghliz` only Warsh fatḥa lām; `imala`/`taqlil` only carriers (or documented rāʾ legacy for Hafs); `silat_mim_jam` only م; `madd_badal` only Warsh madd carrier after hamza; `hamza_ibdal` only hamza/its replacement; `idghaam_kabeer` only Susi (general) or Ya'qub whitelisted; `idkhal` on 2nd hamza; `ha_kinaya_sukun`/`ha_kinaya_damma` only ه; `sakt` only configured kinds; `ikhfa` at خ/غ only Abu Ja'far; `idghaam_no_ghunnah` on nūn/tanwīn before و/ي only Khalaf ʿan Hamza; `ishmam` only on configured letters (qāf/ṣād/12:11) with metadata; `sakt` absent at four Hafs places for non-Hafs (idghām present where specified) |
| I-09 | Words/indices | `words` contiguous/non-overlapping/cover; `word_index_of` matches; `extend_segment` offsets correct; `realize` length-preserving; stop/start variants only change indices in maps |
| I-10 | Determinism/offline | Same input → identical vectors/metadata; no network/subprocess/write at runtime/test |
| I-11 | Text round-trip | `strip_marks(normalize(get_text)) == letters(embedding_to_text(vecs))` for corpus/effective text (base letter order; ignore pause spaces/codes) |
| I-12 | 20×20 non-cosmetic | Signatures of all 20 profiles pairwise distinct over fixture set (including `optional_faces`/khulf and madd_policy); no two identical; every non-Hafs differs from Hafs by at least one verified difference (base vector or metadata as allowed by §5.6) |
| I-13 | Optional faces integrity | Every optional face maps to a valid letter index and rule/flag name; default face documented; base vector corresponds to default or documented base face; no mandatory assertion of a khulf face |
| I-14 | Numbering/mapping consistency | `hafs_ayahs_for`/`riwayah_ayahs_for_hafs` consistent with pack data/manifest; overlay identity; no 0th/empty/out-of-range ayah; `text_to_embedding(sura, ayah)` valid for local numbering |
| I-15 | Metadata/audio not required | No invariant depends on audio links; metadata optional fields degrade gracefully; no crashes for riwayat without full text |

### 5.5 Rule × riwayah test vectors (M-series)

**Legend:** `+` set/present; `-` absent; `Δ` letter/haraka/sifat change; `opt` optional/khulf metadata; `¬` negative/polarity; "all others -" means the other 19 must be negative (unless listed). All locators are **word-role locators**; local ayah numbers for full packs per §3.1 mapping (archive architecture §3.1) and for overlays = Hafs refs (MVP). For Kufi new riwayat (Hamza/Kisa'i/Khalaf al-Ashir) local = Hafs ref; for Abu Ja'far/Ya'qub overlays local = Hafs ref in MVP with classical maps recorded in Appendix D/§4.3.

#### 5.5.1 Carry-forward M1–M14 (corrected; all 20 where applicable)

| ID | Riwayat | Vector(s) | Expected (updated) | Confidence |
|---|---|---|---|---|
| M1 | Warsh positive; 19 negative | 2:9 `ءَامَنُوا۟` (Warsh local 2:8; overlays Hafs ref 2:9), letter 2 (alif after initial hamza) | Warsh `madd_badal` + `madd_2`; policy `[2,4,6]` default 2; others no `madd_badal`; 1:1 negative; Warsh 2:185 `ٱلْقُرْءَان` exception no free 4/6 (Medium exception) | High |
| M2 | all 20 | 2:13 `كَمَآ ءَامَنَ`; 2:5 `أُو۟لَـٰٓئِكَ` | `madd_munfasil` on final alif of كما for all 20; `madd_muttasil` on long-ā of أولئك for all 20; no cross flags; madd policies per §2.2.1 (new values: Hamza 6/6; Kisa'i/Khalaf 4/4; Abu Ja'far/Ya'qub 2/4); stop on Warsh 2:12 `كَمَا` reverts `madd_munfasil`→`madd_2` | High (policy Medium for Hisham/Ibn Dhakwan) |
| M3 | groups | 1:7 `عَلَيْهِمْ غَيْرِ`; 2:6 `عَلَيْهِمْ ءَأَنذَرْتَهُمْ`; neg 2:216 `عَلَيْكُمُ ٱلْقِتَالُ` | Bazzi/Qunbul/Abu Ja'far both: `silat_mim_jam` + `madd_2` at 1:7 and 2:6; Warsh: only 2:6 (`silat_mim_jam` + `madd_munfasil` 6), none at 1:7; Qalun: `silat_mim_jam` optional faces (1:7/2:6; no madd flag base); Hafs/Shu'bah/Duri/Susi/Hisham/Ibn Dhakwan/Hamza/Kisa'i/Ya'qub/Khalaf al-Ashir: none; 2:216 none for all 20 (mīm before sākin) | High |
| M4 | Warsh positive; 19 negative | 23:1 `قَدْ أَفْلَحَ` | Warsh: `naql` on د and أ; د fatha, أ silent/zero; 6 letters; others د sukūn/أ fatha no naql; neg Warsh 2:14 `قَالُوٓا۟ ءَامَنَّا` no naql; stop/start clears/restores | High |
| M5 | Warsh, Susi, Abu Ja'far positive; others neg | 2:3 `يُؤْمِنُونَ`; 79:41 `ٱلْمَأْوَىٰ` (Warsh neg; Susi/Abu Ja'far general positive verify); 7:44 `مُؤَذِّنٌ` (Warsh + Abu Ja'far) | Warsh/Susi/Abu Ja'far on 2:3: `hamza_ibdal` on hamza index; letter becomes و; haraka `madd`; `madd_2`; Hafs/Shu'bah/Qalun/Bazzi/Qunbul/Duri/Hisham/Ibn Dhakwan/Hamza/Kisa'i/Ya'qub/Khalaf al-Ashir keep ؤ sukūn no flag; Warsh 79:41 negative exception; Susi 79:41 general rule (Medium/verify); 7:44 Warsh + Abu Ja'far moving set → `موذن` (no madd flag; Medium) | High for 2:3; Medium for 79:41/7:44 |
| M6 | groups | 2:6 `ءَأَنذَرْتَهُمْ`; 41:44 `ءَأَعْجَمِىٌّ`; 1:1 neg | 2:6: Qalun/Duri/Susi/Abu Ja'far both `tas_heel` + `idkhal`; Warsh `tas_heel` + optional ibdal faces (2/6) metadata; Hisham two faces (taḥqīq/tashīl + idkhal); Bazzi/Qunbul/Ruways `tas_heel` no idkhal; Hafs/Shu'bah/Hamza both/Kisa'i both/Khalaf al-Ashir both/Ibn Dhakwan/Rawh taḥqīq. 41:44: Hisham single hamza; Warsh single hamza + madd 6; Qalun/Duri/Susi/Abu Ja'far tashīl+idkhal; Bazzi/Qunbul/Ruways/Ibn Dhakwan/Hafs tashīl no idkhal; Shu'bah/Hamza/Kisa'i/Khalaf/Rawh taḥqīq. 1:1 no tas_heel | High; Medium for Hisham/Warsh optional details |
| M7 | all 20 | 18:1 `عِوَجًا ۜ قَيِّمًا`; 36:52 `مَرْقَدِنَا ۜ هَٰذَا`; 75:27 `مَنْ ۜ رَاقٍ`; 83:14 `بَلْ ۜ رَانَ` | Hafs legacy: pause code 6 on letter before break + no idghām at 83:14 (no `sakt` bit in legacy 23); all non-Hafs: no sakt (pause code != 6), 83:14 `idghaam_no_ghunnah` on ل of `بَلْ`; 75:27 `idghaam_no_ghunnah` on ن of `مَنْ` for all 19 non-Hafs; 36:52 no sakt; 18:1 ikhfāʾ tanwīn at ق for non-Hafs; 83:14 imala for 7 (Shu'bah, Hamza both, Kisa'i both, Khalaf al-Ashir both) | High |
| M8 | Susi positive; 19 negative (esp. Duri) | 1:3→1:4 `ٱلرَّحِيمِ مَٰلِكِ` (Susi local 1:2→1:3); 2:77 `يَعْلَمُ مَا`; 2:2 `فِيهِ هُدًى` | Susi: `idghaam_kabeer` on final م of الرحيم / م of يعلم / ه of فيه; haraka zero; target unchanged; vector count unchanged; Duri/Hafs/others no flag (Duri 1:2→1:3 & 2:76 no idgham); stop/start clears/restores; negative blockers | High (blockers Medium) |
| M9 | Warsh, Duri, Susi, Hamza, Kisa'i, Khalaf al-Ashir, Shu'bah, Qalun etc. | 11:41 `مَجْرَىٰهَا`; 2:2 `هُدًى`; 114:1 `ٱلنَّاسِ`; 17:72 `أَعْمَىٰ`; 83:14 `رَان`; 33:53 `إِنَاهُ` | Hafs 11:41 legacy `imala` on ر (unchanged, no taqlil); Warsh `taqlil` carrier (no `imala`); Hamza/Kisa'i/Khalaf al-Ashir `imala` carrier (no taqlil); Duri/Susi imala (conflict Susi degree); Qalun/Bazzi/Qunbul/Hisham/Ibn Dhakwan/Shu'bah/Abu Ja'far/Ya'qub fatḥ; 2:2 Warsh `taqlil` (opt faces per source), others none; 114:1 Duri only `imala`, all others none; 17:72 Shu'bah/Hamza/Kisa'i/Khalaf `imala`, Warsh `taqlil`, others none; 83:14 7 imala; 33:53 Hamza/Kisa'i/Khalaf/Hisham `imala`, Warsh `taqlil`, others fatḥ | High for reader split; Medium for Susi 11:41/Qalun faces |
| M10 | Warsh positive; 19 negative | 4:35 `خَبِيرًا`; 2:124 `إِبْرَٰهِـۧمَ`; 2:3 `ٱلصَّلَوٰةَ`; 108:2 `فَصَلِّ`; 52:37 `ٱلْمُصَيْطِرُونَ` | Warsh 4:35 rāʾ `isti'la` bit 0 (tarqīq) vs Hafs 1; 2:124 rāʾ bit 1 (exception); 2:3 `lam_taghliz` + `isti'la` bit 1 on lām vs Hafs 0; 108:2 no taghlīz; 52:37 Warsh ṣād + rāʾ bit 0 vs Hafs sīn + rāʾ bit 1; non-Warsh never `lam_taghliz`; Hamza 52:37 ṣād ishmām, others | High |
| M11 | all 20 ha kinaya words | 3:75 `يُؤَدِّهِۦٓ إِلَيْكَ` (local 3:74 for Warsh/Qalun/Bazzi/Qunbul/Duri/Susi/Abu Ja'far; 3:75 for Hafs/Shu'bah/Hamza/Kisa'i/Khalaf al-Ashir), 4:115 `نُوَلِّهِ`/`نُصْلِهِ`, 25:69 `فِيهِ مُهَانًا`, 39:7 `يَرْضَهُ لَكُمْ`, 7:111 `أَرْجِهْ`, 24:52 `وَيَتَّقْهِ` | Split per §2.9: Hafs 3:75 kasra+ṣilah 4–5 (`madd_munfasil` on ۦ) no `ha_kinaya_sukun`; Shu'bah/Duri/Susi/Hamza both/Abu Ja'far both: hāʾ sukūn `ha_kinaya_sukun` no ۦ/madd (Hafs text word ops for overlays); Qalun/Hisham/Ya'qub both kasra no ṣilah; Kisa'i both/Ibn Dhakwan/Khalaf al-Ashir both ṣilah 4; Warsh ṣilah 6; Bazzi/Qunbul ṣilah 2; 25:69 Hafs/Bazzi/Qunbul ṣilah 2 vs others none; 39:7/24:52/7:111 details per §2.9; negative 1:1 no flags | High principle; Medium for word variants/khulf duplicates |
| M12 | groups | 3:81 `وَأَخَذْتُمْ`; 68:1 `نٓ وَٱلْقَلَمِ`; 67:3 `هَلْ تَرَىٰ`; 36:1 `يس`; 2:125 `وَإِذْ جَعَلْنَا`; 83:14 covered M7 | 3:81 idghām ذ→ت for 17/20 (all except Hafs, Ruways, Bazzi, Qunbul; Bazzi/Qunbul + silat mim); 68:1 idghām ن→و for Shu'bah/Hisham/Ibn Dhakwan/Kisa'i both/Khalaf al-Ashir both/Ya'qub both (+Warsh khulf); Abu Ja'far sakt on ن; others izhar; 67:3 idghām ل→ت + imala for Abu Amr both/Hamza both/Kisa'i both; Hisham idghām+fatḥ; Khalaf al-Ashir izhar+imala; Warsh izhar+taqlil; others izhar+fatḥ; 36:1 idghām sīn→و for Hamza/Kisa'i/Khalaf/Shu'bah/Rawh/Ruways/Ibn Amir both/Warsh, izhar Hafs/Qalun/Susi/Duri, Abu Ja'far sakt; 2:125 ذ→ج idghām Duri/Susi/Hisham only | High for 3:81/68:1/83:14; Medium/High for 67:3/36:1/2:125 |
| M13 | all 20 farsh + numbering | 1:4; 2:125; ayah totals | 1:4 مالك: Asim (both), Kisa'i (both), Ya'qub (both), Khalaf al-Ashir (both); ملك: Nafi (both), Ibn Kathir (both), Abu Amr (both), Ibn Amir (both), Hamza (both), Abu Ja'far (both); 2:125 `وَٱتَّخِذُوا`: fatha khāʾ Nafi both + Ibn Amir both, kasra other 16; `إِبْرَٰهَامَ` Ibn Amir both only; `بَيْتِى` sukun Ibn Dhakwan etc. per §2.14; numbering: full-pack counts table; overlays Hafs numbering; helpers; `text_to_embedding(1,4)` works for Hafs/Shu'bah/overlays; full-pack local mapping per §3.1 | High for 1:4/counts of full; Medium for 2:125 splits/full mapping |
| M14 | Hafs | regression suite | Existing tests pass unchanged; golden arrays/slices for >22 ayat + per-surah hashes identical; 86 dims/23 rules/sorted names/idx unchanged; stop/start variant counts unchanged; `RULES_DATA_VERSION=="wasl-4"` | High (mandatory) |

#### 5.5.2 New M15–M30 vectors for the 10 new riwayat and expanded rules

| ID | Riwayat | Vector(s) / locator | Expected effect | Polarity/negative | Confidence | Source |
|---|---|---|---|---|---|---|
| **M15** | Hamza both, Kisa'i both, Abu Ja'far both, Ya'qub both, Khalaf al-Ashir both (+ all 20 policy table) | 2:13 `كَمَآ ءَامَنَ`; 2:5 `أُو۟لَـٰٓئِكَ` | Policies per §2.2.1: Hamza [6]/[6]; Kisa'i [4]/[4]; Abu Ja'far [2]/[4]; Ya'qub [2]/[4]; Khalaf [4]/[4]; flags on carriers for all 20; `madd_count` valid/invalid | Neg: 2:5 not munfasil; 2:13 not muttasil; stop Warsh 2:12 reverts madd_2 | High (new policies), Medium (Hisham/Ibn Dhakwan) | Q2 3:81/52:37; QD1; W5 |
| **M16** | Abu Ja'far (both) positive; 19 negative/other | 1:7 `عَلَيْهِمْ غَيْرِ` (Abu Ja'far local 1:6 first occurrence); 2:6 `عَلَيْهِمْ ءَأَنذَرْتَهُمْ` (local 2:5); neg 2:216 `عَلَيْكُمُ ٱلْقِتَالُ` | Abu Ja'far: `silat_mim_jam` on م + `madd_2` (2) at 1:7 and 2:6 (before hamza also 2); 2:216 none; Warsh only 2:6 (6, madd_munfasil); Bazzi/Qunbul same as Abu Ja'far; Qalun opt; others none | Neg: 1:7 Warsh none; all 2:216 none; 1:1 none | High | Q2 1:7/2:6; eshia p.963 |
| **M17** | Abu Ja'far (both) positive; 19 negative | 10:15 `بِقُرْءَانٍ غَيْرِ` (tanwīn before ghayn); 11:103 `لِمَنْ خَافَ` (nūn before khāʾ); 20:101 `وِزْرًا خَالِدِينَ`; exceptions 4:135 `إِن يَكُنْ غَنِيًّا`, 17:51 `فَسَيُنْغِضُونَ`, 5:3 `وَٱلْمُنْخَنِقَةُ` (iẓhār Medium) | Abu Ja'far: `ikhfa` on source nūn/tanwīn before غ/خ; Hafs/others: no `ikhfa` (iẓhār); exceptions no `ikhfa` for Abu Ja'far (izhar; Medium) | Neg: others never ikhfa before خ/غ; exceptions Abu Ja'far izhar | High for positive; Medium exceptions | eshia p.963; Q2 10:15/11:103/20:101; web |
| **M18** | Abu Ja'far (both) positive; others neg | 2:1 `الٓمٓ`; 10:1 `الر`; 19:1 `كهيعص`; 20:1 `طه`; 36:1 `يس`; 68:1 `ن`; neg 18:1/36:52/75:27/83:14 | Abu Ja'far: `sakt` on each muqattaʿ letter + `sakt_kind="muqattaat"` (68:1 on ن); no sakt at four Hafs positions; idghām/ikhfāʾ at 83:14/75:27/36:52/18:1 as specified; Hafs/others no sakt on muqattaat (Hamza/Qalun/etc. izhar/other) | Neg: 1:1/2:6 no sakt; Abu Ja'far 2:1 sakt but not at 2:6; Hafs no muqattaat sakt | High | Q2 2:1/10:1/19:1/20:1/36:1/68:1; eshia p.963 |
| **M19** | Abu Ja'far (both) positive; Warsh/Susi as applicable; others neg | 2:3 `يُؤْمِنُونَ` (local 2:2); 2:14 `مُسْتَهْزِءُونَ`; 7:44 `مُؤَذِّنٌ`; exceptions 2:33 `أَنْبِئْهُم`, 54:28 `نَبِّئْهُم` (khulf) | Abu Ja'far: `hamza_ibdal` + replacement letter + `madd_2` on 2:3/2:14 (`يُومِنُونَ`/`مُسْتَهْزُونَ`), 7:44 moving set `مُوَذِّن` (no madd); Warsh/Susi same 2:3; Hafs/etc. keep hamza; exceptions keep hamza (khulf Medium) | Neg: Hafs/Shu'bah/Qalun/Bazzi/Qunbul/Duri/Hisham/Ibn Dhakwan/Hamza/Kisa'i/Ya'qub/Khalaf al-Ashir on 2:3; Warsh 79:41 exception | High for principle/2:3; Medium exact 2:14/7:44/exceptions | Q2 2:14/7:44/16:33; eshia p.963; web |
| **M20** | Abu Ja'far rawi split | 3:75 `يُؤَدِّهِ` (local 3:74); 4:115 `نُوَلِّهِ`/`نُصْلِهِ`; 24:52 `وَيَتَّقْهِ`; 39:7 `يَرْضَهُ`; 7:111 `أَرْجِهْ`; 20:75 `وَمَن يَأْتِهِ` | Abu Ja'far both: 3:75/4:115 sukun (`ha_kinaya_sukun`; word `يُوَدِّهْ` with waw); 24:52 Ibn Wardan sukun vs Ibn Jammaz ṣilah; 39:7 Ibn Wardan ṣilah vs Ibn Jammaz sukun; 7:111 Ibn Wardan kasra no ṣilah vs Ibn Jammaz kasra+ṣilah; 20:75 both ibdāl hamza + kasra + ṣilah 2; 25:69 no ṣilah; 2:13 ibdal waw (two-word hamza); 2:6/41:44 tashil+idkhal | Neg: Hafs 3:75 no ha_kinaya_sukun; 1:1 no flags | High for 3:75/4:115; Medium rawi split/khulf exact | Q2 3:75/4:115/24:52/39:7/7:111/20:75; eshia p.963 |
| **M21** | Hamza Khalaf vs Khallad; others neg | 2:6 `عَلَيْهِمْ ءَأَنذَرْتَهُمْ`; 10:50 `أَرَءَيْتُمْ إِنْ`; 10:51 `ءَآلْـَٔلْـَٔنَ`; 12:51 `ٱلْـَٔانَ`; neg Hafs 83:14/75:27 | Khalaf: `sakt` on final م of `عَلَيْهِمْ` (2:6), م of `أَرَءَيْتُمْ` (10:50), lām of آلآن/الآن (`sakt_kind="al"`); Khallad: no sakt on separated sākin (2:6/10:50), sakt on al (10:51/12:51) with khulf; both sakt on شيء where configured; both no sakt at four Hafs places (idghām at 83:14/75:27); Hafs pause code 6 at 83:14/75:27; 1:1 no sakt | Neg: Khallad no sakt on 2:6/10:50; Hafs no sakt on 10:51; Khallad no sakt on 2:6; no madd-letter sakt | High for Khalaf 2:6/10:51 + Khallad 2:6/10:51; Medium khulf details | Q2 2:6/10:50/10:51/12:51; eshia p.965; W8 |
| **M22** | Khalaf ʿan Hamza positive; 19 with ghunnah | 2:125 `مُصَلًّى وَعَهِدْنَا` (tanwīn→wāw); 3:75 `بِقِنطَارٍ يُؤَدِّهِ` (tanwīn→yāʾ); 41:44 `ءَأَعْجَمِىٌّ وَعَرَبِىٌّ`; 14:19 `إِن يَشَأْ` | Khalaf: `idghaam_no_ghunnah` on tanwīn/nūn source before و/ي; Khallad + all other 18: `idghaam_ghunnah` (Hafs included); 2:125/3:75/41:44/14:19; negative 2:125 for Khalaf no `idghaam_ghunnah` | Neg: no `idghaam_no_ghunnah` on wāw/yāʾ for any other riwayah; Hafs 2:125 `idghaam_ghunnah` | High | Q2 2:125/3:75/41:44/14:19/12:64; web |
| **M23** | Warsh, Hamza, Kisa'i, Khalaf al-Ashir, Shu'bah, Duri, Susi, Qalun, Hisham, Ibn Dhakwan, others | 11:41 `مَجْرَىٰهَا`; 2:2 `هُدًى`; 114:1 `ٱلنَّاسِ`; 17:72 `أَعْمَىٰ`; 83:14 `رَان`; 33:53 `إِنَاهُ`; 10:1 `الر`; 19:1 `كهيعص`; 20:1 `طه`; 36:1 `يس` | Carrier rule: `imala`/`taqlil` on long-ā carrier; reader sets per §2.8.2: 11:41 Hafs legacy imala on ر only; Warsh taqlil; Hamza/Kisa'i/Khalaf imala; Qalun/Bazzi/Qunbul/Hisham/Ibn Dhakwan/Shu'bah/Abu Ja'far/Ya'qub fatḥ; Susi conflict; 114:1 Duri only; 17:72 Shu'bah/Hamza/Kisa'i/Khalaf imala, Warsh taqlil; 83:14 7 imala + all non-Hafs idghām; 33:53 Hamza/Kisa'i/Khalaf/Hisham imala, Warsh taqlil; 10:1/19:1/20:1/36:1 muqattaat table §2.2.6; Abu Ja'far fatḥ + sakt | Neg: no taqlil for Hafs/Qalun/Bazzi/Qunbul on 2:2/11:41? (Warsh only); no imala 114:1 except Duri; 1:1 none | High for core; Medium for muqattaat/full lists/conflicts | Q2 vectors; eshia p.965/969/966-967; QD1 |
| **M24** | Kisa'i (both rawis) + Duri split; others neg | 10:50 `أَرَءَيْتُمْ`; 3:75 `يُؤَدِّهِ`; 2:85/2:231/25:68 `وَمَن يَفْعَلْ ذَٰلِكَ`; 2:24 `لِلْكَافِرِينَ`; 7:44 `نَعَمْ`; 52:37 `ٱلْمُصَيْطِرُونَ`; 67:3 `هَلْ تَرَىٰ`; 19:1/20:1/36:1 | Kisa'i both 10:50 `أَرَيْتُمْ` (delete 2nd hamza); 3:75 ṣilah 4; **Abu al-Harith** idghām lām→dhāl in `يفعل ذلك` 6 places, **Duri** izhar; **Duri alone** imala in 2:24/2:34/7:44/9:109 before final kasra rāʾ, Abu Harith fatḥ; 7:44 `نَعِمْ` both; 52:37 ṣād+tafkhīm rā both; 67:3 idghām lām→tā + imala rā/alif both; 83:14 idghām + imala both; 2:6/41:44 taḥqīq both; 68:1 idghām both; hāʾ al-taʾnīth imala at waqf (Medium/stretch) | Neg: Hafs 10:50 taḥqīq; Abu al-Harith no imala 2:24; Duri no idghām lām→dhāl; Hafs 7:44 نَعَم; non-Kisa'i no 10:50 deletion | High for main; Medium hāʾ tanith/khulf | Q2 10:50/7:44/2:24/2:85/67:3/52:37; eshia p.969; W1; W7 |
| **M25** | Khalaf al-Ashir (Ishaq, Idris) | 1:4 `مَٰلِكِ`; 11:41; 17:72; 83:14; 52:37; 2:6/41:44; 68:1; 3:81; 67:3; 3:75; 7:138; 8:59; 22:39; 24:57 | 1:4 مالك like Hafs; imala core like Hamza/Kisa'i (11:41/17:72/83:14/10:1/19:1/20:1/36:1/33:53); 52:37 ṣād+tafkhīm; 2:6/41:44 taḥqīq; 68:1/3:81/83:14 idghām; 67:3 iẓhār+imala rā/alif; 3:75/4:115 ṣilah 4; 7:111 silah; 41:44 taḥqīq; Ishaq fixed vs Idris khulf at 7:138/8:59/22:39/24:57 (optional_faces metadata); Ishaq/Idris sakt routes optional (Medium/Low); no sakt at 2:6/10:51; basmala metadata | Neg: no `sakt` on 2:6 (default); 1:7 no ishmam; 67:3 no idghām; Hafs 41:44 tas_heel vs Khalaf none | High for main; Medium khulf/sakt; Ishaq/Idris base identical on Q2 | Q2 + QD1; eshia p.966/967; W8 |
| **M26** | Ya'qub (Ruways, Rawh) | 1:7 `صِرَٰط` + `عَلَيْهِمْ`; 2:6; 2:13; 75:27 `وَقِيلَ`; 3:81; 68:1; 83:14; 4:115/3:75/39:7/7:111/20:75/99:7; 2:185 `وَلِتُكْمِلُوا`; 5:53; 90:7; 25:69; 27:36; 43:68 | **Ruways** 1:7 sīn, Rawh ṣād; both `عَلَيْهِمْ` hā ḍamma (`ha_kinaya_damma`), broad plural/dual/feminine after sākin yāʾ (e.g., 10:9 `يَهْدِيهِمْ`, 2:6 `عَلَيْهِمْ`); 2:6 Ruways tashīl no idkhal, Rawh taḥqīq; 2:13 Ruways ibdāl waw, Rawh taḥqīq; 75:27/2:13 ishmam qāf **Ruways only**; 3:81 Rawh idghām dhāl→tā, Ruways iẓhār; 68:1 idghām nūn→wāw both; 83:14 idghām lām→rā both (no imala); hāʾ kinaya qasr/sukun (3:75/4:115/39:7/7:111/24:52/20:75); 99:7 يره ṣilah; 20:75 Ruways kasra no ṣilah (Qalun-like); 2:185 `وَلِتُكَمِّلُوا` both; 5:53 `وَيَقُولَ` both; 90:7 kasra sīn both; 25:69 `يُضَعَّف` both; 27:36/43:68 yāʾāt zawaʾid prove both (Ruways proves yāʾ sākin in 43:68, Rawh deletes); 2:24 Ruways imala (Medium/verify); ha sakt stop list (Medium/stretch); idghām word list 4:36/27:36/27:37 etc. (Medium) | Neg: Rawh 1:7 sad; Ruways 2:6 no tashil; Rawh 75:27 no ishmam; Ruways 3:81 no idgham; 114:1 fath (no imala); 11:41 fath; 17:72 fath; 4:36 Hafs no idgham | High for main; Medium for 2:24/ha sakt/word idghām/full scope | Q2 multiple; QD1; W3/W6 |
| **M27** | Hamza both; Hisham | stop on `دُعَاء` (2:186? or 40:??), `شَيْء`, `مَنْ آمَن`, `ٱلْأَرْض`, `قُرْءَانًا أَعْجَمِيًّا` (41:44) | Waqf transformations (naql/ibdāl/tashīl/idghām; multiple wajh); Hisham subset; **deferred**; smoke metadata only if implemented; not a hard gate | Neg: other 18 no waqf-on-hamza transformation; Hafs standard stop | Low/Medium (future) | eshia p.965; W8; prior research |
| **M28** | Hamza both, Khalaf al-Ashir both positive; groups; all 20 | Surah juncture metadata / API mode (1:7→2:1 etc.) | Hamza/Khalaf: wasl without basmala; sakt option in four Zahra pairs; Warsh/Abu Amr/Ibn Amir/Ya'qub 3 faces; Qalun/Ibn Kathir/Asim/Kisa'i/Abu Ja'far basmala; 8→9 three faces | Not a vector gate; metadata/API tests; neg: no claim of single mandatory face where 3 faces exist | Medium | Eshia p.965/966-967; W8 |
| **M29** | Abu Ja'far sakt; muqattaat imala groups | 2:1, 10:1, 19:1, 20:1, 36:1, 68:1 | Abu Ja'far sakt on all letters (M18) + fatḥ rāʾ 10:1 (no imala); muqattaat imala/taqlil sets per §2.2.6/2.8.2 (10:1: 11 imala, Warsh taqlil, Hafs/Qalun/Bazzi/Qunbul/Ya'qub/Abu Ja'far fatḥ); 19:1/20:1/36:1 table; Hafs legacy `حيطهر` not applied to non-Hafs | Neg: Hafs 10:1 no imala; Qalun 10:1 no imala; Abu Ja'far no imala 19:1/20:1/36:1 | High/Medium | Q2 2:1/10:1/19:1/20:1/36:1; eshia p.963 |
| **M30** | 12 overlays + all 20 farsh batch | 3:91 `مِلْءُ`; 4:18 `تُبْتُ ٱلْآنَ`; 5:53 `وَيَقُولُ`; 7:138 `يَعْكُفُونَ`; 8:59; 22:39; 24:57; 33:53 `إِنَاهُ`/`بُيُوت`/`فَسْئَلُوهُنَّ`; 9:109 `جُرُف`/`هَارٍ`; 2:184/185 `فِدْيَة`/`عُسْر`; 10:50; 14:19; 25:69 `يُضَاعَف`; 90:7 `يَحْسَب`; 99:7 `يَرَهُ`; 114:1 | Per §2.14 table: expected letter/haraka variants and flags; every overlay must differ from Hafs on at least one of these; optional faces for khulf; negative: other riwayat keep Hafs reading where specified | Neg: e.g., 1:4 Hamza both/Abu Ja'far ملك vs Hafs مالك; 90:7 Kisa'i/Ya'qub/Khalaf kasra vs Hafs fatḥ; 33:53 Hafs damma vs Hamza/others kasra | High for listed; Medium for khulf/rare | Q2/QD1; eshia; §2.14 |

#### 5.5.3 Confidence stratification (what to hard-gate vs verify)

**High hard gates (must pass in one pass):** A-01..A-16; D-01..D-13; I-01..I-15; M1–M14 core (with corrections); M15–M23 core, M24 core (10:50, 3:75, 2:24/7:44/9:109, 7:44, 52:37, 67:3, idghām/imala), M25 core (1:4/imala/52:37/2:6/41:44/68:1/83:14/67:3/3:75), M26 core (1:7, 2:6, 2:13, 75:27, 3:81, 68:1, 83:14, ha kinaya, ha damma, 2:185, 5:53, 90:7, 27:36/43:68), M29 core, M30 listed High; 20×20 anti-cosmetic; secondary §5.7 High items; provenance/citations tests.

**Medium verify-from-data (verify during development from packaged text/Q2/QD1 or move to deferred):** Hisham/Ibn Dhakwan madd sets; Hisham two-hamza faces/waqf; Qalun التوراة/كهيعص/هَار; Warsh full exceptions (badal/ra/lam taghliz/68:1 khulf/17:72 two faces); Susi 11:41 degree/79:41 ibdal; Qunbul ṣirāṭ khulf; Ibn Dhakwan 9:109 khulf; Duri 39:7 duplicate; Khallad/Hisham 24:52 duplicate; Abu Ja'far exceptions/moving sets/أئمة/rawi splits; Kisa'i hāʾ al-taʾnīth stop; Ya'qub hāʾ al-sakt list/deleted-yāʾ ḍamma/4:36 word idghām/Ruways 2:24; Ishaq/Idris sakt routes; hāʾ/mīm before sākin (Hamza/Kisa'i/Khalaf vs Abu Amr/Ya'qub); muqattaat imala full table; full Tier B overlay farsh; ayah mapping for Abu Ja'far/Ya'qub.

**Low/future (documented only, not gates):** Hamza/Hisham waqf on hamza full; full Hamza/Kisa'i/Khalaf al-Ashir imala word lists; full idghām catalogs/blockers; full farsh; muqattaat lengths; rawm/ishmām; full ya'at/iḍāfa catalogs; basmala vector modes; rare Abu Ja'far waqf (`عادًا الأولى`, `اللائي`, `ردءًا`, `محياي`); Bazzi/Qunbul stop specifics; scholarly ijāza validation.

### 5.6 20×20 anti-cosmetic differential criterion

**Definition:** Build a **profile signature** `S(r)` for each of the 20 riwayat over the curated fixture set (at minimum the M-series vectors + madd_policy + optional_faces/khulf metadata + support_level + layout_version): for every fixture, record letters/harakāt/ṣifāt/rule flags for the affected word, plus policy/faces; `S(r)` is the tuple of these outputs. Assertions:
1. **Every non-Hafs riwayah differs from Hafs** on at least one fixture/haraka/sifat/flag/policy/face (table below gives a witness for each).
2. **All 20 signatures are pairwise distinct** (190 unordered pairs; implement as `len(set(S(r) for r in 20)) == 20`).
3. **No two profiles identical** in metadata/features/rule_confidence/base-face definitions (profile JSON hash + feature flags + optional faces).
4. For any pair where the only difference is optional khulf metadata (currently **Ishaq vs Idris**), the test explicitly asserts the khulf entry differs and records it as an accepted Medium distinction; if the architect rejects metadata-only distinction, escalate as a release blocker/decision (do not silently equate them).

**Unique-differentiator witnesses (one or more per riwayah):**

| Riwayah | Witness vector(s) vs Hafs/others | Expected difference | Confidence |
|---|---|---|---|
| hafs | baseline (M14 golden); unique: Hafs-only 11:41 marker/legacy `imala` on ر, 12:11 ishmam marker, 2:6 taḥqīq, 83:14 sakt+pause-code 6 | reference | High |
| shubah | 41:44 `ءَأَعْجَمِىٌّ` (taḥqīq vs Hafs tas_heel); 83:14 idghām+imala; 3:75 ha sukun | rules/haraka | High |
| warsh | 2:9 `madd_badal`; 23:1 `naql`; 4:35 rāʾ tarqīq; 2:3 `lam_taghliz` | flags/sifat/letters | High |
| qalun | 2:6 `tas_heel`+`idkhal`; 1:7 `silat_mim_jam` optional; 11:41 fatḥ vs Hafs imala | flags/policy/faces | High |
| bazzi | 1:7 `silat_mim_jam`+`madd_2`; 41:44 tashīl no idkhal; 25:69 ṣilah after sākin | flags/letters | High |
| qunbul | 1:7 sīn (khulf); 1:7 silat mim; 41:44 tashīl no idkhal | letters/flags/faces | High/Medium |
| duri_abu_amr | 114:1 `imala` on الناس; 3:75 ha sukun; 41:44 tashīl+idkhal; 11:41 imala | flags/letters/haraka | High |
| susi | 1:3→1:4 `idghaam_kabeer`; 2:3 `hamza_ibdal`; 3:75 ha sukun; 114:1 fatḥ (vs Duri) | flags/letters | High |
| hisham | 41:44 single hamza; 1:4 ملك; 2:125 إبراهام; 67:3 idghām lam→tā; 33:53 إناه imala; 75:27 ishmam qāf | letters/flags/ishmam | High/Medium |
| ibn_dhakwan | 1:4 ملك; 2:125 إبراهام + بيتى sukun; 3:75 ṣilah 4; 10:13 جاء imala | letters/flags | High/Medium |
| khalaf_an_hamza | 2:6 sakt on م; 1:7 ishmam ṣād; 2:125 no-ghunnah; 52:37 ishmam ṣād; 83:14 idghām+imala; 11:41 imala | flags/sifat/letters | High |
| khallad | 2:125 ghunnah (vs Khalaf no); 2:6 no sakt; 10:51 sakt on lām; 83:14 idghām+imala; 11:41 imala | flags/haraka | High/Medium |
| abu_al_harith | 17:72 imala; 3:75 ṣilah 4; 2:85 idghām lām→dhāl; 11:41 imala | flags/haraka | High/Medium |
| duri_kisai | 2:24/7:44 imala; 3:75 ṣilah 4; 10:50 أرأيت deletion; 2:85 iẓhār (vs AH) | letters/haraka | High/Medium |
| ibn_wardan | 1:7 silat mim 2; 2:1 sakt muqattaat; 2:14 ibdāl sākin hamza; 10:15 ikhfāʾ ghayn; 3:75 sukun; 3:91 مِلُ; 4:18 naql تبت الآن | flags/letters | High/Medium |
| ibn_jammaz | same Abu Ja'far family; 3:91 مِلْءُ vs IW; 4:18 taḥqīq vs IW; 24:52 ṣilah vs IW sukun; 39:7 sukun vs IW ṣilah; 7:111 ṣilah vs IW qaṣr | letters/haraka/flags | High/Medium |
| ruways | 1:7 sīn; 2:6 tashīl no idkhal; 2:13 ibdāl waw; 75:27 ishmam qāf; 43:68 proves yāʾ (vs Rawh); 3:81 iẓhār (vs Rawh); 68:1 idghām; 90:7 kasra sīn | letters/flags | High/Medium |
| rawh | 1:7 ṣād; 2:6 taḥqīq; 2:13 taḥqīq; 3:81 idghām; 43:68 deletes yāʾ; 68:1 idghām; 90:7 kasra; 2:185 ولتكملوا | letters/flags | High/Medium |
| ishaq | 17:72/11:41/83:14 imala; 52:37 ṣād; 41:44 taḥqīq; 68:1 idghām; 3:75 ṣilah 4; 67:3 iẓhār+imala; 1:4 مالك (same as Hafs) | flags/letters | High/Medium |
| idris | same base as Ishaq + optional khulf at 7:138/8:59/22:39/24:57; optional sakt before hamza (route) | optional_faces/khulf/metadata (base vectors may equal Ishaq on simple fixtures) | Medium; orchestrator decision |

### 5.7 Secondary waqf/ibtidāʾ test matrix per rule

| ID | Riwayat | Rule/vector | Expected stop/start effect | Confidence |
|---|---|---|---|---|
| S-01 | Warsh | 2:13/2:12 stop on `كَمَا` (`madd_munfasil` → `madd_2`) | Stop variant removes munfasil flag and uses madd_2; start of next word restores munfasil context if continued | High |
| S-02 | Warsh | 23:1 naql `قَدْ أَفْلَحَ` stop on `قَدَ` / start at `أَفْلَحَ` | Stop clears `naql` on د and restores د sukūn; start clears `naql`/`silent` on أ and restores fatha; acceptor/hamza haraka restored | High |
| S-03 | Susi | 1:3→1:4 idghām kabīr; 2:77 `يَعْلَمُ مَا` stop/start | Stop clears `idghaam_kabeer` on first م and restores underlying vowel; start at target drops shadda and clears cross flag; no idghām at stop | High |
| S-04 | Susi/Warsh/others | 2:2 `فِيهِ هُدًى` / 25:69 `فِيهِ مُهَانًا` stop | Hāʾ ṣilah glyph silenced/cleared on stop; Susi idghām cleared; Bazzi/Qunbul/Hafs ṣilah flags cleared on stop where applicable | High/Medium |
| S-05 | Warsh | taqlīl of `هُدًى` 2:2 and `مَجْرَىٰهَا` 11:41 at stop | `taqlil` flag preserved in stop variant; no conversion to plain madd/fatḥ; madd al-ʿiwaḍ interaction preserved where applicable | High |
| S-06 | Warsh | 4:35 `خَبِيرًا`; 2:3 `ٱلصَّلَوٰةَ`; 108:2 `فَصَلِّ` stop | Rāʾ tarqīq and lam taghlīz re-evaluated using Warsh sifat editor at stop; 4:35 remains tarqīq; 108:2 no taghlīz; disputed waqf-sākin lām deferred | High/Medium |
| S-07 | Warsh/Bazzi/Qunbul/Abu Ja'far/Qalun | 1:7 `عَلَيْهِمْ` stop; 2:6 `عَلَيْهِمْ`; Qalun optional faces | Stop silences/clears `silat_mim_jam` and madd on م; base face vs optional faces documented; next-word start clears cross-word munfasil context | High |
| S-08 | Hamza/Khalaf | sakt before hamza (2:6, 10:50) at stop/start | At stop on the source word, sakt is not required/default (test negative if modeled); start at hamza does not create a sakt without a source; four Hafs sakt positions: no sakt for Hamza (idghām at 83:14/75:27) | Medium |
| S-09 | Hamza/Kisa'i/Khalaf/others | imala/taqlīl at stop (17:72, 83:14, 33:53, 11:41) | Preserve imala/taqlil in stop variants (where rule applies in waqf); Warsh taqlil preserved; rāʾ imala preserved | High/Medium |
| S-10 | Hamza | hāʾ al-sakt stop: `حِسَابِيهْ`/`كِتَابِيهْ` (69:20/25/26) retained in waṣl+waqf; other hāʾ al-sakt (`لَمْ يَتَسَنَّهْ` 2:259; `فَبِهُدَاهُمُ ٱقْتَدِهْ` 6:90) deleted in wasl/retained in stop; seven places al-Haqqa/Qari'a retained both | Stop variant keeps hāʾ; wasl deletes where specified; index alignment per effective text | Medium |
| S-11 | Ya'qub | hāʾ al-sakt at stop (`فِيمَ` 79:43? verify, `عَمَّ` 78:1, `مِمَّ` 86:5?, `لِمَ`/`بِمَ`, `وَهْوَ`, `وَهْيَ`, `عَلَيْهِنَّ`, `لَدَيَّ`, `إِلَيَّ`, `يَا أَسَفَىٰ` 12:84, `يَا حَسْرَتَىٰ` 39:56, `ثُمَّ`; `فَأَتِمُّوهُنَّ`? verify) | Stop on listed words adds hāʾ al-sakt (effective text/haraka/letter vector per contract); verify exact verse list during development; Medium/future list | Medium |
| S-12 | Ya'qub | yāʾāt al-zawāʾid 27:36 `ءَاتَانِ`/`أَتُمِدُّونَنِ`, 43:68 `يَا عِبَادِ` at waqf | Ya'qub proves yāʾ in both waṣl and waqf (Rawh/Ruways split 43:68; Ruways proves yāʾ sākin, Rawh deletes); Hafs regression on 27:36 preserved | Medium/High |
| S-13 | Kisa'i (both) | hāʾ al-taʾnīth imala at stop (`رَحْمَة`, `ٱلْمَلَائِكَة`, negative `ٱلصَّلَاة`, `حَقٌّ` etc.) | Stop variant converts tāʾ marbūṭa to hāʾ and sets `imala` on pre-hāʾ carrier under conditions; `stop_imala_ha_tanith` metadata; negative no imala after `حق ضغاط عص خظا`/non-qualifying `أكهر`; **Medium/stretch**, do not hard-gate full conditions without verification | Medium |
| S-14 | Abu Ja'far (both) | stop on `يَا أَبَتِ` (12:4, 12:100, 19:42, 28:26, 37:102) → `أَبَهْ`; `عَادًا ٱلْأُولَىٰ` (53:50? verify), `ٱللَّائِي` (33:4/58:2/65:1), `رِدْءًا` (2:??), `مَحْيَايَ` (6:162) | Stop variant hāʾ; optional start/stop faces metadata; verify exact words/verses; Medium/future | Medium |
| S-15 | Khalaf al-Ashir (both) | hāʾ al-sakt `لَمْ يَتَسَنَّهْ` 2:259, `فَبِهُدَاهُمُ ٱقْتَدِهْ` 6:90; al-Haqqa/Qari'a seven places | Deleted in waṣl, retained in waqf (or both for seven places) | Medium |
| S-16 | Hisham/Ibn Dhakwan | 3:75/39:7/24:52/7:111 stop/start; Hisham optional faces | Stop silences ṣilah; optional faces metadata; no `ha_kinaya_sukun` where not applicable; Hisham waqf on hamza deferred | Medium |
| S-17 | All 20 | 75:27/83:14/36:52/18:1 stop | Hafs legacy pause code 6 stays; non-Hafs no sakt, stop on `بَلْ`/`مَنْ` clears cross-word idghām and restores source haraka/sukūn correctly; no `idghaam_no_ghunnah` in stop variant of first word | High |
| S-18 | All 20 | Hāʾ ṣilah / silat mīm / madd ʿāriḍ | Shared stop/start invariants from existing Hafs suite hold for every full pack/overlay; no crashes on overlay words | High |

### 5.8 Provenance / citations / confidence tests

| ID | Test | Expected |
|---|---|---|
| P-01 | `supported_rules` provenance | Every rule in every profile's `supported_rules` has ≥1 `citations` entry (source id/URL/title) and a `rule_confidence` value in {high, medium, low, deferred} |
| P-02 | Confidence policy | Hard-gated rules are high or verified-medium; low/deferred rules not in `supported_rules` as implemented (or marked `implemented: false`) |
| P-03 | Optional faces provenance | Every `optional_faces`/khulf entry has `rule`, `faces`, `default_face`, `confidence`, `source`; no optional face mandatory |
| P-04 | Profile schema | JSON Schema validation for 20 profiles; features refer to implemented rule names; overlay profiles have `support_level="overlay"`, `ayah_numbering="hafs"`, `classical_ayah_count`, `numbering_school`, `limitations`, `deferred_rules`, `farsh_overlay_coverage` |
| P-05 | Manifest/NOTICE provenance | `MANIFEST.json`/`sources.json` cover all 20 with source URLs/versions/sha256; `NOTICE.md` credits Quranpedia + version + link, `qiraat-dataset` CC BY 4.0, KFGQPC/Tanzil terms; notes derived/normalized overlays; no unlicensed data |
| P-06 | Honesty/no overclaim | Metadata/docs do not claim full text for overlay riwayat; no rule implemented-claimed if deferred; conflicts list present; `support_level` summary matches 8 full/12 overlay; no "20 qira'at" wording |
| P-07 | Conflicts recorded | Manifest/profile records source conflicts: Duri/Susi count 6,218 vs 6,217/6,204; Susi 11:41 marker vs qiraat; Qunbul ṣirāṭ khulf; Warsh 68:1 khulf; Duri 39:7; Khallad/Hisham 24:52; Ibn Dhakwan 9:109; Hisham/Ibn Dhakwan classical count 6,226 unverified; Abu Ja'far 6,217 vs alt 6,214 |
| P-08 | No raw dumps/committed downloads | Repo contains no `/tmp` raw dumps, no `thetenqiraaat` copy, no unlicensed text; only normalized packs/overlays + manifest/NOTICE |
| P-09 | Scholarly review record | `docs/` or manifest has reviewer/date/status field; tester does not claim ijāza sign-off; open Medium/Low items listed |
| P-10 | Test-vector provenance | Every M-series fixture records sura/ayah/local mapping, word locator, expected, confidence, source; verify-from-data items flagged |

### 5.9 How the tester should treat uncertainty

- Gate only **High** and clearly sourced **Medium** items; do not fail on `?`/Low items. For Medium marked "verify-from-data", either confirm during development from the packaged text/QD1/Q2/classical reference or move to deferred (§5.8 P-02).
- Use **word-role locators** and `riwayah_ayahs_for_hafs`/§3.1 mapping; never global vector indices for cross-riwayah assertions. For overlay riwayat use Hafs refs (MVP numbering); for full packs use local ayah mapping.
- If KFGQPC text orthography differs from the referenced Hafs form, locate the reading by word/role in the riwayah text and adjust only the fixture locator; record the discrepancy; do not silently change the rule expectation.
- Overlay riwayat: if the effective text/overlay does not support a rule, mark it unsupported/deferred rather than falling back silently to Hafs.
- Ishaq vs Idris: treat their base-text equality as expected; require profile-level distinction via documented khulf/optional face (7:138 etc.) and record the sakt-route claims as Medium/optional from their sources.

---

## 6. Recommended implementation scope, phasing, risks, limitations

### 6.1 Recommended scope for one development pass (20 riwayat)

**Recommended honest model: all 20 riwayat selectable/supported, with 8 full text packs and 12 overlay/rule-profile riwayat.** Public claim: *"Supports all 20 canonical riwayat of the 10 qira'at; 8 have full Uthmani text packs and 12 have verified rule-profile/farsh-overlay support (not complete independent mushaf texts)."* Do not say "20 qira'at"; do not say "full text for all 20".

**Must-have (Phase 0–1, one development pass):**
1. **Foundations:** freeze Hafs golden snapshots first; package Hafs compressed data (0.78 MB); offline no-subprocess constructor; manifest/sha256; `data_dir=`.
2. **Registry/API/CLI/layout:** 20 IDs/aliases/Arabic/qira'ah/support-level/errors; `QIRAAT_REGISTRY`/`RIWAYAT_REGISTRY`; `riwayah=`; `available_riwayat`; `riwayah_info`; `layout.py` (`hafs-legacy-1` 86/23 frozen; `riwayat-extended-20` 97/34 or approved variant); `rule_metadata`; `optional_faces`/khulf; `madd_policy` 20 values; CLI `--riwayah`/`--list-riwayat`; `TajweedEmbedding` additive attrs; `extend_segment` propagation.
3. **Data:** 8 full packs (7 non-Hafs normalized from Quranpedia/KFGQPC dumps + Hafs existing) with audit/manifest; **12 overlays** generated from `qiraat-dataset` Tier B + curated key farsh + `qiraat.json` cross-check, with Hafs base/markers `delete_tokens` and Hafs numbering; overlay schema supports `word_ops`, `delete_tokens`, `rule_ops`, `optional_faces`, `supported_rules`, `limitations`, `farsh_overlay_coverage`; profiles JSON for all 20 with metadata/features/madd_policy/citations/confidence/limitations; `sources.json`/`NOTICE.md` (Quranpedia credit+version+link, QD1 CC BY 4.0, KFGQPC/Tanzil notes, derived overlay note); no raw dumps/unlicensed data committed.
4. **Engine:** deterministic `riwayat/engine.py` pipeline (§2.15) implementing shared core + bounded new rule families in the §5.1 per-group table: Hamza sakt/no-ghunnah/ha-kinaya/im ala/two-hamza/ishmam/farsh; Kisa'i imala/Duri rāʾ/10:50/7:44/idghām/ha-kinaya; Abu Ja'far ikhfāʾ khāʾ/ghayn/ṣilat mīm/sākin-hamza ibdāl/two-hamza/sakt muqattaat/idghām/ha-kinaya; Ya'qub hāʾ ḍamma/yāʾāt/ha-kinaya/idghām core/ishmam Ruways; Khalaf al-Ashir imala/idghām/ha-kinaya/52:37/67:3/1:4/khulf; Hisham/Ibn Dhakwan existing+new farsh; plus 8 full-pack corrections (Ibn Kathir after-sākin ṣilah; 3:81/68:1/83:14/11:41/17:72; Hafs 25:69; Qunbul ṣirāṭ; etc.).
5. **Secondary:** `RiwayahSecondaryEmbedder` with shared stop/start + Warsh/Susi/Silat/taqlil/sifat/Warsh rāʾ-lām + bounded Kisa'i hāʾ tanith / Ya'qub hāʾ sakt / Abu Ja'far `أبت` / Hamza hāʾ sakt as stretch/Medium; keep Hafs secondary untouched; no rawm/ishmām stop styles; waqf on hamza deferred.
6. **Tests:** A/D/I/M/P/S series (§5); 20×20 anti-cosmetic signatures; Hafs golden + all existing tests unchanged; size/time budgets; offline/read-only; no network/subprocess at runtime.
7. **Docs/claims:** README/ROADMAP data-source fixes (Tanzil no qiraat, QUL Hafs-only), roster/support levels, 97-dim layout, API/CLI, ayah numbering/overlay limitations, NOTICE/licenses, deferred list; explicit public claim wording.

**Stretch (same effort only if must-have clean):** fuller Tier B overlay farsh (all 2,270 positions audited), ayah alignment/numbering maps for Abu Ja'far/Ya'qub, Kisa'i hāʾ al-taʾnīth stop conditions, Ya'qub hāʾ al-sakt list/word idghām, Idris sakt optional face, Hamza/Khalaf sakt khulf details, Hisham two-hamza/waqf-additions, Abu Ja'far exceptions/moving sets, muqattaat imala full table, basmala/juncture metadata+mode, rawm/ishmām API skeleton.

**Future (deferred):** Hamza/Hisham waqf on hamza full wajh; full farsh corpus for all 20; full idghām catalogs/blockers; full imala/muqaattaat idiom lists; muqaṭṭaʿāt lengths; rawm/ishmām stop styles; full yāʾāt/iḍāfa catalogs; independent full texts for 12 via Quran Foundation API/KFGQPC permission; scholarly ijāza sign-off; per-riwayah full farsh parity.

### 6.2 Recommended layout / rule-flag taxonomy (decision for architect)

- **Legacy Hafs:** `hafs-legacy-1`, 86 dims, 23 sorted rules (frozen; all existing behavior).
- **Extended layout for all 19 non-Hafs (`riwayat-extended-20`):** 97 dims = 41 letters + 13 harakāt + 3 pause + 6 ṣifāt + **34 rules**. `rule_names` order fixed: legacy 23 in exact legacy order (indices 0–22) + architecture's 10 new names in fixed order (`madd_badal`, `silat_mim_jam`, `naql`, `hamza_ibdal`, `idghaam_kabeer`, `taqlil`, `lam_taghliz`, `sakt`, `ha_kinaya_sukun`, `idkhal`) + **`ha_kinaya_damma`** (index 33). If the architect prefers no new bit for hāʾ ḍamma, keep 96 dims and encode it solely as a haraka override + `rule_metadata`; document the choice. The one-bit addition is recommended for discoverability/testability and matches `ha_kinaya_sukun`.
- **Existing flags reused (no dimension growth):**
  - Abu Ja'far ikhfāʾ at khāʾ/ghayn → `ikhfa` (profile trigger set adds خ/غ; `rule_metadata` target).
  - Khalaf no-ghunnah idghām (nūn/tanwīn before و/ي) → `idghaam_no_ghunnah` (profile trigger set; no `idghaam_ghunnah`).
  - Sakt types (Khalaf separated sākin / al / shayʾ; Khallad al/shayʾ; Abu Ja'far muqaṭṭaʿāt; Hafs four places legacy pause code 6) → `sakt` flag on letter before break + `rule_metadata["sakt_kind"]` ∈ {`sakin_before_hamza`,`al`,`shay`,`muqattaat`,`four_hafs`,`mim_jam`}; legacy Hafs remains pause code 6, no `sakt` bit.
  - Lexical ishmām (qāf of `قِيل`; ṣād before dāl/`ٱلصِّرَٰط`/`ٱلْمُصَيْطِرُونَ`; 12:11 marker; stop-style) → existing `ishmam` flag on target letter + `rule_metadata["ishmam_kind"]` ∈ {`qaf`,`sad_zay`,`word_12_11`,`stop`}; for legacy Hafs keep 12:11 attachment behavior unchanged; for extended layout put bit on actual target letter and metadata.
  - Imala/taqlīl → existing `imala`/`taqlil` on long-ā carrier (carrier rule §2.8.2) + `rule_metadata` (`imala_kind` = `kubra|sughra`, `carrier`, optional `r_imala`); Kisa'i hāʾ al-taʾnīth stop uses `imala` on pre-hāʾ + `rule_metadata["stop_imala_ha_tanith"]` in stop variants.
  - Ya'qub specific idghām → existing `idghaam_kabeer` on source (whitelist/fixed positions) or `idghaam_mutaqaribayn`/`mutajanisayn` as appropriate + metadata; Susi general `idghaam_kabeer`.
  - Waqf on hamza variants (deferred) → secondary stop variants set `naql`/`hamza_ibdal`/`tas_heel` on affected letter + `rule_metadata["waqf_hamza"]`; no new primary bits.
  - Hāʾ al-kināya variants beyond `ha_kinaya_sukun`/`ha_kinaya_damma` (e.g., Ibn Kathir after-sākin ṣilah, Hafs 25:69) → existing `madd_2`/`madd_munfasil` + `silent`/`ۥ/ۦ` text as contract dictates; optional metadata `ha_kinaya_kind`.
- **Madd policy:** all counts as policy metadata (`madd_policy`, `madd_count()`); keep categorical flags; do not encode counts in vector bits.
- **Optional faces/khulf:** `optional_faces` map keyed by filtered letter index, each `{rule, faces:[{name,madd,flags}], default_face, confidence, source}`; covers Qalun/Warsh/Hisham/Hamza/Khallad/Qunbul/Ruways/Rawh/Ibn Wardan/Jammaz/Ishaq/Idris. Base vector = documented base face; none mandatory.
- **`rule_metadata`:** compact per-embedding dict (rule → index → metadata) exposing sakt_kind/ishmam_kind/ikhfa_target/idgham_target/ha_kinaya kind/imala carrier/waqf modes; additive, legacy Hafs empty/compatible.

### 6.3 Licensing / redistribution decisions to make

- **D1 (must decide):** approve committing normalized derived text packs from Quranpedia dumps with `NOTICE.md` + `MANIFEST.json` (Quranpedia credit/version/link; KFGQPC edition note) and legal review of KFGQPC "unmodified distribution" vs normalization/embedding/pip bundling. Alternative: optional downloadable packs + user-supplied `data_dir`.
- **D2:** approve committing derived overlay/farsh tables generated from `qiraat-dataset` (CC BY 4.0) with attribution, modification statement, and `Nashr`/`al-Budur` references; or ship only curated key farsh manually sourced from Q2/QD1 with citations.
- **D3:** do **not** vendor `thetenqiraaat` (no license). Do not bundle Quran Foundation API content without written permission; use only for online verification if credentials/permission obtained.
- **D4:** repo remains Waqf Public License 2.0 non-commercial; ensure third-party notices don't conflict; disclose commercial-use restrictions.

### 6.4 Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Licensing/redistribution (KFGQPC EULA, Quranpedia attribution, QD1 CC BY, API terms, repo non-commercial) | High | High | NOTICE/MANIFEST/sha256; legal review; optional packs/`data_dir`; do not vendor unlicensed repos; attribution for QD1/Q2; document derivative status |
| Wrong/uncertain rule claims for new 10 and Hisham/Ibn Dhakwan (secondary sources, qiraat.json duplicates/conflicts, QD1 Tier B farsh-only) | High | High | Confidence labels + citations; gate High/verified Medium only; record conflicts (Susi 11:41, Qunbul ṣirāṭ, Warsh 68:1, Duri 39:7, Ishaq/Idris, etc.); verify-from-data; scholarly review |
| Overlay fidelity perceived as "fake support" | Medium | High | Explicit `support_level="overlay"`, `ayah_numbering="hafs"`, `limitations`, `farsh_overlay_coverage`, `supported_rules`; require genuine differences; upgrade path to full text |
| Ishaq vs Idris nearly identical in base data | Medium | Medium | Distinguish via documented khulf/optional faces (7:138/8:59/22:39/24:57) and sakt route (Medium); orchestrator decision; never silently equate |
| Tariq/khulf mixing (Shatibiyyah vs Ṭayyibah; Azraq vs Asbahani; Idris routes; Qalun taḥrīrāt) | High | High | Pin Shatibiyyah/Durrah + Warsh Azraq; expose optional faces with sources; do not combine wajh automatically; document |
| Layout/backward-compat break (Hafs 86/23, sorted rule indices) | Medium | High | Golden snapshots first; legacy path untouched; new layout version only for non-Hafs; existing tests unchanged |
| Normalizer/orthography differences (KFGQPC raw dumps vs QD1 `text_ar` vs Hafs Tanzil markers) | High | High | Shared canonicalizer + zero-unknown audit + key-verse fixtures; overlay audit; no silent dropping |
| Ayah numbering/local mapping complexity (Abu Ja'far 6,217/6,214, Ya'qub 6,204, Duri/Susi conflict) | High | Medium | Overlay MVP uses Hafs numbering explicitly; record classical counts + alignment table; add local maps only after verification; helpers/tests |
| Performance/size (20 profiles/overlays/packs, no 20×9 MB spans) | High | Medium | Profile engine + compact hints/overlays; lazy loading; size budget tests (<8 MB new, <25 MB total); bounded test corpus |
| Test fragility / locators | High | Medium | Word-role locators; §3.1 mapping + helpers; verify-from-data flags; optional faces; avoid global indices |
| Scope creep (waqf on hamza, full farsh, rawm/ishmam, full idghām/imala) | High | Medium | Explicit MVP/deferred lists; profile `supported_rules`/`limitations`; phase gates; tester gates High/verified Medium only |
| Public overclaim ("20 full texts"/"20 qira'at") | Medium | High | §6.5 wording; A-14/P-06 tests; docs review |

### 6.5 What the release may and may not claim

**May claim:**
- "Supports all 20 canonical riwayat of the 10 qira'at."
- "8 riwayat ship full Uthmani text packs; 12 riwayat have rule-profile and farsh-overlay support (derived from the Hafs base, explicitly marked overlay)."
- "Hafs legacy 86-dim output remains unchanged."
- "Madd counts, optional faces, support levels, citations and confidence are exposed per riwayah."
- "Rule coverage is the documented MVP matrix; deferred items are listed in profiles/README."

**May not claim:**
- "20 full Quran texts" / "complete mushaf for all 20 riwayat" / "full farsh parity for all 20."
- "Complete Hamza/Hisham waqf on hamza" or "complete classical rule coverage."
- "20 qira'at" (there are 10 qira'at / 20 riwayat).
- "Ijāza/scholarly certified" unless human review/sign-off is actually performed.
- "Full Ṭayyibah/Asbahani routes" (only Shatibiyyah/Durrah, Warsh Azraq pinned).
- "Redistribution of KFGQPC/Quranpedia/QD1/API content is unrestricted" (legal review/notices required).

### 6.6 Open questions / decisions for the orchestrator

1. **Support model:** accept 8 full + 12 overlay (recommended) or restrict 12 to registry/rule-profile without farsh overlay? Accept overlay generated from Tier B + curated key farsh?
2. **Layout:** accept 97-dim extended layout with `ha_kinaya_damma` bit, or keep 96 dims and encode hāʾ ḍamma via haraka/metadata only?
3. **Ishaq/Idris:** accept profile-level distinction via khulf/optional faces + sakt metadata (base text nearly identical in Q2/QD1), or handle Idris separately?
4. **Overlay numbering:** confirm MVP uses Hafs/Kufi numbering/coordinates for all 12 overlays with `classical_ayah_count`/`numbering_school` metadata (and phase-2 alignment maps for Abu Ja'far/Ya'qub), or require local numbering in Phase 1?
5. **Overlay source/licensing:** approve QD1 CC BY 4.0 Tier B-derived overlays + Q2 cross-check; legal review of KFGQPC/Quranpedia; decide whether to pursue Quran Foundation API access for 12 verification/upgrade.
6. **Rule metadata & optional faces API:** approve `rule_metadata` + `optional_faces`/khulf schema and base-face policy; approve `sakt_kind`/`ishmam_kind` distinction from legacy `ishmam` marker.
7. **Waqf on hamza / rawm-ishmām / Kisa'i hāʾ tanith / Ya'qub hāʾ sakt:** confirm deferred/Medium scope for this pass; Kisa'i hāʾ tanith and Ya'qub hāʾ sakt may be stretch only.
8. **Release/versioning:** bump version (e.g., 3.0.0 or 2.3.0) given new layout/support; confirm package-data globs and offline data strategy; confirm Hafs golden capture before refactor.
9. **Scholarly/legal review:** who signs off Medium/Low items and conflicts (Susi 11:41, Qunbul ṣirāṭ, Warsh 68:1, Duri 39:7, Ibn Dhakwan 9:109, Hisham/Ibn Dhakwan count 6,226, Abu Ja'far 6,217 vs 6,214, Yāʾāt lists)?
10. **Public wording:** approve §6.5 "may/may not claim" text for README/ROADMAP/release notes.

---

## Appendix A — Sources (consulted 2026-12-31)

Labels are used inline. Local archived reports are also sources: **[R10]** `docs/riwayat/archive/research-10riwayah.md`; **[A10]** `docs/riwayat/archive/architecture-10riwayah.md`. Web pages are secondary/tertiary unless identified as classical text; search-result/archive URLs may need re-verification. Local probe files are in `/tmp/tj_probe`; QD1 files in `/tmp/tj_qiraatds` (not committed).

| ID | Source | URL / note |
|---|---|---|
| Q1 | Quranpedia dumps page, manifest, license (version 2026-12-29; mushafs-1..11 + index) | https://quranpedia.net/dumps?lang=en ; https://quranpedia.net/dumps/manifest.json ; https://quranpedia.net/dumps/LICENSE.md |
| Q2 | Quranpedia `qiraat.json.gz` (v2026-12-26; 3,456 ayat/111 suras; 116,919 mentions; 20 rawis), `qiraat-index.json.gz` (v2026-12-29; has_mushaf flags) | https://quranpedia.net/dumps/qiraat.json.gz ; https://quranpedia.net/dumps/qiraat-index.json.gz |
| Q3 | Quranpedia qiraat page (20 riwayat; written links only 8) | https://quranpedia.net/qiraat |
| QD1 | `mohcineelharras/qiraat-dataset` (Tier A 8 full; Tier B 2,270 farsh positions all 20; 2,514 entries; 246 boundaries; ayah_alignment; CC BY 4.0/MIT; provenance) | https://github.com/mohcineelharras/qiraat-dataset ; raw base https://raw.githubusercontent.com/mohcineelharras/qiraat-dataset/main/ (paths: `data/qiraat/differences_by_surah/001..114.json`, `data/metadata/qiraat_taxonomy.json`, `data/verse_numbering/ayah_alignment.json`, `data/verse_numbering/surah_counts.json`, `SOURCES_AND_LICENSES.md`) |
| QD2 | `Youssef-osama33/Quran` (`qiraat-data`, v0.3.0-alpha; all 20, 38 surahs; draft; dual MIT/CC BY 4.0) | https://github.com/Youssef-osama33/Quran ; raw `LICENSE`, `README.md`, `diffs/` |
| QD3 | `quran-ws/quran-text` (7 printed riwayat; CC BY 4.0/KFGQPC) and `quran-ws/qiraat-ayah-map` (6 counting schools, CC BY 4.0/MIT) | https://github.com/quran-ws/quran-text ; https://github.com/quran-ws/qiraat-ayah-map |
| API1 | Quran Foundation Content API v4 Qira'at docs (readers/transmitters 10/20, junctures, readings, matrix by verse/chapter, OAuth `qiraat.read`, production-only) | https://api-docs.quran.foundation/docs/content_apis_versioned/4.0.0/get-qiraat-reading/ ; .../get-qiraat-matrix-by-verse/ ; .../get-qiraat-matrix-by-chapter/ ; .../recitations/ ; PR https://github.com/quran/qf-api-docs/pull/232 |
| K1 | KFGQPC fonts/packs and booklet (8 Unicode packs; 20 printed/app) | https://fonts.qurancomplex.gov.sa/files/fonts/ (hafs-3.0, warsh-3.0, qalun-3.0, bazzi-3.0, shubah-3.0, susi-3.0, duri-2.0) ; https://qurancomplex.gov.sa/wp-content/uploads/isdarat/booklets/complexbooklet.pdf |
| Q11 | `adelpro/open-quran-view` data-sources (7 packs; KFGQPC EULA; counts) | https://github.com/adelpro/open-quran-view/blob/7f92d20b2bec763e3bada405fc40289edd2d42bd/docs/data-sources.md |
| Q12 | `mosakrm0/thetenqiraaat` (8 full + 12 annotated; no license shown) | https://github.com/mosakrm0/thetenqiraaat |
| Q13 | `risan/quran-json` (5 non-Hafs scripts; CC BY-SA 4.0) | https://github.com/risan/quran-json |
| Q14 | Tanzil download docs (no qiraat) and QUL/Tarteel FAQ (Hafs-only) | https://tanzil.net/docs/download ; https://qul.tarteel.ai/faq |
| Q15 | surahquran.com interactive mushaf (8 written riwayat only; all rights reserved) | https://surahquran.com/mushaf-qeraat-index.html |
| W1 | Arabic Wikipedia, قراءة الكسائي | https://ar.wikipedia.org/wiki/قراءة_الكسائي |
| W2 | فرهنگ نامه علوم قرآن (eshia) reader pages: Ibn Kathir p.962; Abu Ja'far p.963; Abu Amr p.964; Hamza p.965; Khalaf al-Ashir p.966–967; Asim p.968; Kisa'i p.969; Nafi p.970 | https://ar.lib.eshia.ir/26683/1/962 ; .../963 ; .../964 ; .../965 ; .../966 ; .../967 ; .../968 ; .../969 ; .../970 ; https://lib.eshia.ir/26683/1/969 |
| W3 | Ya'qub usul summaries (Maktaba/ملتقى أهل الحديث; al-Maktaba pages; alukah madd article) | https://al-maktaba.org/book/31871/24261 ; https://al-maktaba.org/book/31871/24262 ; https://al-maktaba.org/book/31616/4580 ; https://www.alukah.net/sharia/1001/95388/ |
| W4 | Hāʾ al-kināya classical tables (الهادي شرح طيبة النشر 545/1/161; النشر; الكنز; البدور) | https://quranpedia.net/book/545/1/161 ; https://quranpedia.net/book/545/2/16 ; https://quranpedia.net/book/545/1/171 ; https://quranpedia.net/book/545/1/172 ; https://quranpedia.net/book/545/1/411 |
| W5 | Madd ranks/mīm al-jamʿ/yāʾāt zawāʾid web summaries (الهادي شرح طيبة النشر; البدور الزاهرة; النشر; إتحاف البررة) | https://quranpedia.net/book/545/1/171 ; https://quranpedia.net/book/545/1/172 ; https://quranpedia.net/book/545/2/16 ; https://quranpedia.net/book/545/1/411 ; https://shamela.ws/book/57/9 ; https://shamela.ws/book/8650/396 |
| W6 | Abu Ja'far usul/principles (eshia p.963; Azhar history PDF; web summaries incl. ikhfa kha/ghayn, ibdal, sakt, أبت, idgham) | https://ar.lib.eshia.ir/26683/1/963 ; https://mtrl.azhar.gov.eg/alquran/pdf/تاريخ%20القراء%20العشر.pdf ; https://makale.isam.org.tr/server/api/core/bitstreams/ec56eda4-6206-4db5-bd69-dc68b1c40643/content |
| W7 | Kisa'i imala of hāʾ al-taʾnīth and Duri al-Kisa'i rāʾ imala (تحبير التيسير p.253; إبراز المعاني p.246; الوجيز; Arabic Wikipedia; الشاطبية commentary) | https://quranpedia.net/book/107/1/253 ; https://quranpedia.net/book/91/1/246 ; https://archive.org/download/1_20200831_20200831/الوجيز_text.pdf ; https://majlah.shatiby.edu.sa/ (استثناءات الإمام الكسائي) |
| W8 | Hamza/Khalaf al-Ashir sakt/waqf/khulf; Ishaq/Idris sakt (الدرة/تحرير النشر; Maktaba; eshia; alukah) | https://shamela.ws/book/122170/230 ; https://al-maktaba.org/book/31871/27122 ; https://mtafsir.net/threads/اقوال-العلماء-في-سكت-ادريس-عن-خلف-البزار-من-الدرة.18771/ ; https://ar.lib.eshia.ir/26683/1/966 ; .../967 ; https://quranpedia.net/book/437/1/161 ; https://quranpedia.net/book/437/1/162 |
| W9 | Hamza/Kisa'i/Khalaf al-Ashir imala and idgham detailed pages (eshia p.965/969/966–967) | https://ar.lib.eshia.ir/26683/1/965 ; https://ar.lib.eshia.ir/26683/1/969 ; https://ar.lib.eshia.ir/26683/1/966 ; https://ar.lib.eshia.ir/26683/1/967 |
| W10 | Prior 10-riwayah research sources [S1–S41] (IslamWeb fatwa 11163; Brill table; al-Taysir/Tahbir; Wafi; al-Nashr; alagme; SeekersGuidance; MIU; al-Hada; KFGQPC; Quranpedia books; cpfair/quran-tajweed; quran-ws/qiraat-ayah-map) | See [R10] Appendix A for URLs; reuse only after checking conflicts noted in §2.0.4 |
| R10/A10 | Local archived reports (10 riwayah research/architecture; observer hashes/counts/orthography) | `docs/riwayat/archive/research-10riwayah.md` ; `docs/riwayat/archive/architecture-10riwayah.md` |
| Local | Quranpedia local dumps in `/tmp/tj_probe` (mushafs-{1,4,5,6,7,8,9,10}, index, qiraat, manifest, license); QD1 local copies in `/tmp/tj_qiraatds` (taxonomy, diff_index, surah diffs 001–114, ayah_alignment, surah_counts, verse_systems, SOURCES_AND_LICENSES) | Observed 2026-12-31; not committed |

## Appendix B — Glossary

- **Qira'ah:** canonical reading of an imam (10 in scope).
- **Riwayah (rewaya):** narration of a rawi from an imam; this project's unit (20 in scope).
- **Rawi / tariq:** transmitter / transmission path below rawi; tariq may add or restrict wajh (Warsh Azraq vs Asbahani; Idris routes; Qalun taḥrīrāt).
- **Uṣūl / farsh:** general rules applying across a reading / word-specific readings.
- **Wajh / khulf / optional face:** permitted variant(s) within a riwayah; exposed in metadata, not resolved silently.
- **Madd:** lengthening; **ṭabīʿī** (natural 2), **badal** (after hamza; Warsh 2/4/6), **munfaṣil** (word-final madd before next-word hamza), **muttaṣil** (madd + hamza in one word), **lāzim** (6; includes muqaṭṭaʿāt), **ʿāriḍ lil-sukūn** (stop-induced 2/4/6), **al-līn** (wāw/yāʾ sākin after fatḥ at stop), **farq** (distinguishing hamza; noted as out of MVP scope/no relevant difference found).
- **Muqaṭṭaʿāt:** opening disconnected letters (الم، الر، كهيعص، طه، يس، ن...).
- **Ṣilah:** connecting pronoun hāʾ with ۥ/ۦ; **ṣilat mīm al-jamʿ** (plural mīm with wāw).
- **Hāʾ al-kināya / hāʾ al-ḍamīr:** pronoun hāʾ; **hāʾ al-sakt** (hāʾ added at stop/for vowel).
- **Naql:** Warsh transfer of hamza vowel to preceding sākin consonant and dropping hamza.
- **Ibdāl:** replacement (esp. hamza → madd letter; Warsh/Susi/Abu Ja'far; also other letters).
- **Tashīl / idkhāl:** facilitating second hamza between hamza and vowel / inserting separating alif.
- **Sakt:** brief pause without breath (Hafs four places; Hamza/Khalaf/Khallad/Abu Ja'far/Idris categories).
- **Idghām kabīr / ṣaghīr:** assimilation of a vowelled letter / of a sākin letter; **mutamāthilayn/mutaqāribayn/mutajānisayn**; **ghunnah/no-ghunnah**; **shafawī** (labial).
- **Ikhfāʾ / iqlāb / iẓhār:** hiding / converting nūn to mīm (iqlāb) / clarifying at throat letters; Abu Ja'far's khāʾ/ghayn ikhfāʾ.
- **Qalqalah:** echo on ق ط ب ج د when sākin/stopped.
- **Tafkhīm / tarqīq:** heavy/light; **taghlīẓ** (Warsh lām after ص/ط/ظ).
- **Imāla kubrā / sughrā (taqlīl):** full inclination / lesser (between fatḥ and imāla).
- **Ishmām:** rounding/mixing vowel or consonant (qāf `قِيل`, ṣād before dāl/`ٱلصِّرَٰط`, 12:11 marker; stop-style ishmām deferred).
- **Rawm:** partial final vowel at stop (deferred).
- **Yāʾāt al-zawāʾid / al-iḍāfa:** extra yāʾs not in rasm (proof/deletion rules) / first-person yāʾ (opening/sukūn).
- **Waqf / ibtidāʾ:** stop / start; **madd al-ʿiwaḍ**, **sukūn ʿāriḍ**, **qalqalah kubrā**, **rawm/ishmām**, **waqf on hamza**.
- **Overlay:** Hafs-base effective text + word/rule ops + profile; not full independent mushaf text.
- **Full pack:** normalized Uthmani text pack for a riwayah with local ayah numbering.

## Appendix C — Open questions for the architect (condensed)

1. Approve 20-riwayah registry/support model (8 full + 12 overlay) and exact public wording (§6.5).
2. Approve 97-dim extended layout with `ha_kinaya_damma`, or 96-dim with metadata-only hāʾ ḍamma.
3. Define `rule_metadata`/`optional_faces`/khulf schema and base-face policy; confirm legacy Hafs 12:11 `ishmam` untouched.
4. Confirm overlay numbering strategy (Hafs coords/numbering MVP; classical counts/schools metadata; phase-2 alignment maps for Abu Ja'far/Ya'qub) and overlay word_ops coverage (Tier B auto + curated key vs curated only).
5. Approve `qiraat-dataset` CC BY 4.0 overlays + Quranpedia attribution + legal review of KFGQPC terms; decide whether to pursue Quran Foundation API access for verification/upgrade of 12.
6. Decide Ishaq/Idris distinction via khulf/sakt metadata (Q2 base identical) and Susi 11:41 conflict handling.
7. Confirm deferred list: Hamza/Hisham waqf on hamza, rawm/ishmām, full imala/idgham/farsh catalogs, muqattaat lengths, Kisa'i hāʾ tanith full conditions, Ya'qub hāʾ sakt list (stretch or deferred), basmala mode.
8. Confirm release version/package-data strategy and Hafs golden capture before refactor.
9. Confirm scholarly review/legal sign-off owner and conflict log.
10. Confirm test budget/time and whether full corpus invariants run for all 8 full packs or representative surahs (Hafs full existing tests remain).

## Appendix D — Consolidated test-vector table

Notes: `local` for full packs uses the full-pack local ayah mapping (archive architecture §3.1; Duri/Susi data-backed mapping); **all 12 overlay riwayat use Hafs ref numbering in MVP** (`ayah_numbering="hafs"`), so their local column equals the Hafs ref. Kufi new riwayat (Hamza/Kisa'i/Khalaf al-Ashir) also have Kufi numbering = Hafs refs; if a future full text is obtained, verify local numbering. `word locator` is the token text after normalization; inspect the specific letter index by role. `+`/`-` polarity relative to listed riwayah set; "others -" means all other riwayat negative for that rule/expectation.

### D.1 Full-pack/overlay local ayah mapping for key Hafs references (world/role locators)

- **Existing full packs (data-backed from archive §3.1):** 1:4 → Warsh/Qalun/Duri/Susi 1:3, Bazzi/Qunbul 1:4, Shu'bah/Hafs 1:4; 1:7 → Warsh/Qalun/Duri/Susi 1:6, Bazzi/Qunbul/Shu'bah/Hafs 1:7; 2:2→2:1 (Warsh/Qalun/Bazzi/Qunbul/Duri/Susi), 2:3→2:2, 2:5→2:4, 2:6→2:5, 2:9→2:8, 2:13→2:12, 2:14→2:13, 2:77→2:76, 2:124→2:123, 2:125→2:124, 2:184→2:183 for Warsh/Qalun/Bazzi/Qunbul/Duri/Susi (Shu'bah/Hafs 2:184), 2:185→2:184, 3:75→3:74 (Shu'bah/Hafs 3:75), 3:81→3:80 (Shu'bah/Hafs 3:81), 4:35→4:35, 7:44→7:43 (Shu'bah/Hafs 7:44), 11:41→11:41, 17:72→17:72, 18:1→18:1, 23:1→23:1, 25:69→25:69, 36:52→36:51 (Shu'bah/Hafs 36:52), 39:7→39:8 (Shu'bah/Hafs 39:7), 41:44→41:43 (Shu'bah/Hafs 41:44), 67:3→67:3, 68:1→68:1, 75:27→75:26 (Shu'bah/Hafs 75:27), 79:41→79:40 (Shu'bah/Hafs 79:41), 83:14→83:14, 114:1→114:1. Use `riwayah_ayahs_for_hafs()` for any other reference (e.g., 2:216, 24:52).
- **Overlay riwayat:** all use Hafs ref (MVP). Recorded classical mapping schools for future: Hamza/Kisa'i/Khalaf al-Ashir = Kufi (=Hafs); Abu Ja'far = Madani I (primary 6,217; alternate Abu Ja'far personal 6,214); Ya'qub = Basri (6,204); Hisham/Ibn Dhakwan = Shami 6,226 (unverified; no map invented). From QD1 `ayah_alignment.json`, key Hafs→(Madani I / Basri): 1:4→3/3; 1:7→[6,7]/[6,7]; 2:1→1/1; 2:2→1/1; 2:3→2/2; 2:5→4/4; 2:6→5/5; 2:9→8/8; 2:13→12/12; 2:14→13/13; 2:77→76/76; 2:124→123/124; 2:125→124/125; 2:184→183/184; 2:185→184/185; 2:216→214/216; 3:75→74/75; 3:81→80/81; 4:35→35/35; 4:115→114/114; 7:44→43/43; 7:111→110/110; 11:41→41/41; 17:72→72/72; 18:1→1/1; 23:1→1/1; 24:52→50/52; 25:69→69/69; 27:36→37/36; 36:52→51/51; 39:7→8/8; 41:44→43/42; 52:37→35/36; 67:3→3/3; 68:1→1/1; 75:27→26/26; 79:41→40/40; 83:14→14/14; 90:7→7/7; 99:7→7/8; 114:1→1/1. **These overlay-school maps are Medium and not used for MVP numbering.**

### D.2 Consolidated rule vectors (High/Medium; sources Q2/QD1/eshia/web/prior contract)

| # | Rule / M-ID | Hafs ref / word locator | Riwayat (positive; others negative unless noted) | Local (full pack / overlay) | Expected flags/haraka/sifat | Polarity / negative | Conf. | Source |
|---|---|---|---|---|---|---|---|---|
| 1 | M1 badal | 2:9 `ءَامَنُوا۟` (alif after initial hamza) | warsh | warsh 2:8 / overlay 2:9 | `madd_badal`+`madd_2`; policy [2,4,6] | 1:1 -, Warsh 2:185 `ٱلْقُرْءَان` no free 4/6 (Medium); others `madd_2` only | High | Q2/QD1; prior |
| 2 | M2 munfasil/muttasil | 2:13 `كَمَآ ءَامَنَ`; 2:5 `أُو۟لَـٰٓئِكَ` | all 20 | 2:12/2:13; 2:4/2:5 | `madd_munfasil` on كما; `madd_muttasil` on أولئك; policies §2.2.1 | 2:5 not munfasil; 2:13 not muttasil; Warsh stop 2:12 `كَمَا` → madd_2 | High | Q2; prior; W5 |
| 3 | M3 silat mim | 1:7 `عَلَيْهِمْ غَيْرِ`; 2:6 `عَلَيْهِمْ ءَأَنذَرْتَهُمْ`; 2:216 `عَلَيْكُمُ ٱلْقِتَالُ` | bazzi, qunbul, ibn_wardan, ibn_jammaz (+Qalun opt; Warsh before hamza 6) | 1:6/1:7; 2:5/2:6; overlay refs | Bazzi/Qunbul/Abu Ja'far `silat_mim_jam`+`madd_2` (1:7,2:6); Warsh 2:6 `silat_mim_jam`+`madd_munfasil` 6, 1:7 none; Qalun optional faces | all 2:216 none; 1:7 Warsh none; others none | High | Q2 1:7/2:6; eshia |
| 4 | M4 naql | 23:1 `قَدْ أَفْلَحَ` | warsh | 23:1 | Warsh `naql` د+أ; د fatha; أ silent; 6 letters | 2:14 `قَالُوٓا۟ ءَامَنَّا` no naql; others no naql; stop/start restores | High | prior; Q2 |
| 5 | M5 ibdal sakin hamza | 2:3 `يُؤْمِنُونَ`; 7:44 `مُؤَذِّنٌ`; 79:41 `ٱلْمَأْوَىٰ` | warsh, susi, ibn_wardan, ibn_jammaz (+ Warsh/Abu Ja'far 7:44) | 2:2/2:3; 7:43/7:44; 79:40/79:41 | `hamza_ibdal` on hamza; letter→و; haraka madd; `madd_2`; 7:44 `مُوَذِّن` no madd | Warsh 79:41 kept; Susi 79:41 general (Medium); Hafs/others keep ؤ sukūn | High 2:3; Med 79:41/7:44 | Q2 2:14/7:44; eshia |
| 6 | M6 two hamza one word | 2:6 `ءَأَنذَرْتَهُمْ`; 41:44 `ءَأَعْجَمِىٌّ` | groups | 2:5/2:6; 41:43/41:44 | §2.3.2: Qalun/Duri/Susi/Abu Ja'far tashīl+idkhāl; Warsh tashīl+opt ibdal; Hisham two faces + 41:44 single hamza; Bazzi/Qunbul/Ruways tashīl no idkhāl; Hafs/Shu'bah/Hamza/Kisa'i/Khalaf/Ibn Dhakwan/Rawh taḥqīq (Hafs 41:44 marker) | 1:1 no tas_heel; Hafs 2:6 no; Shu'bah 41:44 no; 41:44 Hisham single; Warsh single+6 | High/Med | Q2 2:6/41:44; QD1; eshia |
| 7 | M7 sakt four places | 18:1 `عِوَجًا ۜ قَيِّمًا`; 36:52 `مَرْقَدِنَا ۜ هَٰذَا`; 75:27 `مَنْ ۜ رَاقٍ`; 83:14 `بَلْ ۜ رَانَ` | all 20 | 18:1, 36:51/52, 75:26/27, 83:14 | Hafs pause code 6 on letter before break, no idghām 83:14; all 19 non-Hafs no sakt, 83:14 `idghaam_no_ghunnah` on ل, 75:27 idghām on ن; 18:1 ikhfāʾ tanwīn; 83:14 imala 7 | 2:6/1:1 no sakt; non-Hafs no pause 6; Hafs no idghām 83:14 | High | Q2; prior; architecture |
| 8 | M8 idgham kabir | 1:3→1:4 `ٱلرَّحِيمِ مَٰلِكِ`; 2:77 `يَعْلَمُ مَا`; 2:2 `فِيهِ هُدًى` | susi | susi 1:2→1:3, 2:76, 2:1/2:2 | `idghaam_kabeer` on first م/ه, haraka zero, target unchanged, count unchanged | Duri/Hafs/others no; stop clears/restores; blockers Medium | High | Q2 2:2/2:77; prior |
| 9 | M9 imala/taqlil | 11:41 `مَجْرَىٰهَا`; 2:2 `هُدًى`; 114:1 `ٱلنَّاسِ`; 17:72 `أَعْمَىٰ`; 83:14 `رَان`; 33:53 `إِنَاهُ` | many | 11:41; 2:1/2:2; 114:1; 17:72; 83:14; 39:8/33:53 | §2.8.2: Warsh taqlil; Hamza/Kisa'i/Khalaf imala; Duri only الناس imala; Shu'bah/Hamza/Kisa'i/Khalaf 17:72; 7 imala 83:14; 33:53 Hamza/Kisa'i/Khalaf/Hisham; Hafs 11:41 legacy `imala` on ر | Qalun/Bazzi/Qunbul/Hisham/Ibn Dhakwan/Abu Ja'far/Ya'qub fatḥ at 11:41; 114:1 all except Duri fatḥ; 1:1 none; Susi conflict | High/Med | Q2 vectors; eshia; QD1 |
| 10 | M10 Warsh ra/lam | 4:35 `خَبِيرًا`; 2:124 `إِبْرَٰهِـۧمَ`; 2:3 `ٱلصَّلَوٰةَ`; 108:2 `فَصَلِّ`; 52:37 `ٱلْمُصَيْطِرُونَ` | warsh | 4:35; 2:123; 2:2; 108:2; 52:37 | 4:35 rāʾ `isti'la` 0 vs Hafs 1; 2:124 rāʾ 1 exception; 2:3 `lam_taghliz`+`isti'la` 1 vs Hafs 0; 108:2 no taghlīz; 52:37 Warsh ṣād+tarqīq rāʾ vs Hafs sīn+tafkhīm | non-Warsh no `lam_taghliz`; 52:37 Hamza ṣād ishmām, others per §2.14 | High | Q2 52:37; prior |
| 11 | M11 ha kinaya | 3:75 `يُؤَدِّهِۦٓ إِلَيْكَ`; 4:115 `نُوَلِّهِ`/`نُصْلِهِ`; 25:69 `فِيهِ مُهَانًا`; 39:7 `يَرْضَهُ`; 7:111 `أَرْجِهْ`; 24:52 `وَيَتَّقْهِ` | all 20 | 3:74/3:75; 4:114/4:115; 25:69; 39:7; 7:110/7:111; 24:50/24:52 | §2.9 split: Hafs 3:75 kasra+ṣilah 4–5; Shu'bah/Duri/Susi/Hamza/Abu Ja'far sukun `ha_kinaya_sukun`; Qalun/Hisham/Ya'qub kasra no ṣilah; Kisa'i/Ibn Dhakwan/Khalaf silah 4; Warsh 6; Bazzi/Qunbul 2; 25:69 Hafs/Bazzi/Qunbul ṣilah 2 else none; 39:7/24:52/7:111 per §2.9 | 1:1 no flags; 4:115 negatives; Hafs 25:69 silah yes | High/Med | Q2; QD1; prior; eshia |
| 12 | M12 idgham saghir/expanded | 3:81 `وَأَخَذْتُمْ`; 68:1 `نٓ وَٱلْقَلَمِ`; 67:3 `هَلْ تَرَىٰ`; 36:1 `يس`; 2:125 `وَإِذْ جَعَلْنَا` | groups | 3:80/3:81; 68:1; 67:3; 36:1; 2:124/2:125 | 3:81 idghām dhāl→tā 17/20 (Hafs/Ruways/Bazzi/Qunbul izhar); 68:1 idghām nūn→wāw Shu'bah/Hisham/Ibn Dhakwan/Kisa'i/Khalaf/Ya'qub (+Warsh khulf), Abu Ja'far sakt, others izhar; 67:3 idghām lām→tā + imala Abu Amr/Hamza/Kisa'i, Hisham idghām+fatḥ, Khalaf izhar+imala, Warsh izhar+taqlil, rest izhar+fatḥ; 36:1 idghām sin→wāw groups; 2:125 dhāl→jīm Duri/Susi/Hisham | 3:81 Hafs izhar + silat mim Bazzi/Qunbul; 68:1 Hafs izhar; 67:3 Hafs izhar+fatḥ; 36:1 Hafs izhar sin | High/Med | Q2 3:81/68:1/67:3/36:1/2:125; QD1; eshia |
| 13 | M13 farsh + numbering | 1:4; 2:125; counts | all 20 | 1:3/1:4; 2:124/2:125 | 1:4 مالك: Asim/Kisa'i/Ya'qub/Khalaf = 8 riwayat; ملك: Nafi/Ibn Kathir/Abu Amr/Ibn Amir/Hamza/Abu Ja'far = 12; 2:125 fatha khāʾ Nafi+Ibn Amir; إبراهام Ibn Amir; بيتى sukun Ibn Dhakwan etc.; counts table | Hafs 1:4 مالك; Hisham/Ibn Dhakwan overlay must apply ops; no invented Shami map | High/Med | Q2 1:3/2:125; QD1; architecture |
| 14 | M14 Hafs regression | >22 ayat + per-surah hashes | hafs | existing | existing 86/23/sorted names/idx; stop/start counts; `wasl-4` | all existing tests unchanged | High | architecture; code |
| 15 | M15 madd policy new 10 | 2:13; 2:5 | Hamza/Kisa'i/Abu Ja'far/Ya'qub/Khalaf (+all) | 2:12/2:13; 2:4/2:5 | policy values §2.2.1; flags on carriers | 2:5 not munfasil; 2:13 not muttasil | High/Med | §2.2.1; Q2; QD1 |
| 16 | M16 Abu Ja'far silat mim | 1:7 `عَلَيْهِمْ`; 2:6 `عَلَيْهِمْ`; neg 2:216 | ibn_wardan, ibn_jammaz | 1:6 first; 2:5; 2:214/overlay 2:216 | `silat_mim_jam`+`madd_2` (2) on م | Warsh 1:7 none; Warsh 2:6 madd_munfasil 6; all 2:216 none | High | Q2 1:7/2:6; eshia 963 |
| 17 | M17 Abu Ja'far ikhfa kha/ghayn | 10:15 `بِقُرْءَانٍ غَيْرِ`; 11:103 `لِمَنْ خَافَ`; 20:101 `وِزْرًا خَالِدِينَ`; exceptions 4:135/17:51/5:3 | ibn_wardan, ibn_jammaz | overlay refs (Madani map 37? use helper) | `ikhfa` on nūn/tanwīn source before غ/خ; exceptions iẓhār | Hafs/others no ikhfa before خ/غ; Abu Ja'far exceptions no ikhfa (Medium) | High/Med | eshia 963; Q2 10:15/11:103/20:101 |
| 18 | M18 Abu Ja'far sakt muqattaat | 2:1, 10:1, 19:1, 20:1, 36:1, 68:1; neg 18:1/36:52/75:27/83:14 | ibn_wardan, ibn_jammaz | overlay refs | `sakt` on each muqattaʿ letter (`sakt_kind="muqattaat"`), 68:1 on ن; no sakt four Hafs places; idghām/ikhfāʾ there | Hafs no muqattaat sakt; Abu Ja'far no sakt 18:1 etc.; 1:1/2:6 no | High | Q2 2:1/10:1/19:1/20:1/36:1/68:1; eshia 963 |
| 19 | M19 Abu Ja'far ibdal sakin hamza | 2:3 `يُؤْمِنُونَ`; 2:14 `مُسْتَهْزِءُونَ`; 7:44 `مُؤَذِّنٌ`; exceptions 2:33/54:28 | ibn_wardan, ibn_jammaz (+warsh/susi 2:3; Warsh+Abu Ja'far 7:44) | 2:2/2:3; 2:13/2:14; 7:43/7:44 | `hamza_ibdal` on hamza + replacement + `madd_2` (2:3/2:14); 7:44 `مُوَذِّن` no madd; exceptions khulf | Hafs/others keep hamza 2:3; Warsh 79:41 exception | High/Med | Q2 2:14/7:44/16:33; eshia 963 |
| 20 | M20 Abu Ja'far ha kinaya/rawi split | 3:75; 4:115; 24:52 `وَيَتَّقْهِ`; 39:7 `يَرْضَهُ`; 7:111 `أَرْجِهْ`; 20:75 `وَمَن يَأْتِهِ`; 2:13; 2:6; 41:44 | ibn_wardan, ibn_jammaz | 3:74/3:75; 4:114; 24:50; 39:8; 7:110; 20:75; 2:12/2:13; 2:5; 41:43 | both sukun 3:75/4:115 (`يُوَدِّهْ`); 24:52 IW sukun/IJ ṣilah; 39:7 IW ṣilah/IJ sukun; 7:111 IW qaṣr/IJ ṣilah; 20:75 both ibdāl hamza+ṣilah 2; 2:13 ibdāl waw; 2:6/41:44 tashīl+idkhāl | Hafs 3:75 no `ha_kinaya_sukun`; 1:1 no | High/Med | Q2 3:75/4:115/24:52/39:7/7:111/20:75; eshia |
| 21 | M21 Hamza sakt | 2:6 `عَلَيْهِمْ`; 10:50 `أَرَءَيْتُمْ`; 10:51 `ءَآلْـَٔلْـَٔنَ`; 12:51 `ٱلْـَٔانَ` | khalaf_an_hamza (+ khallad al/shayʾ) | 2:5/2:6; 10:50; 10:51; 12:51 | Khalaf `sakt` on separated م (2:6/10:50) + lām (10:51/12:51, `sakt_kind="al"`); Khallad no separated sakt, al sakt khulf; both no sakt four Hafs places | Khallad 2:6 no; Hafs 10:51 no; 1:1 no; no madd-letter sakt | High/Med | Q2 2:6/10:50/10:51/12:51; eshia 965; W8 |
| 22 | M22 Khalaf no-ghunnah | 2:125 `مُصَلًّى وَعَهِدْنَا`; 3:75 `بِقِنطَارٍ يُؤَدِّهِ`; 41:44; 14:19 | khalaf_an_hamza (neg others) | 2:124; 3:74/3:75; 41:43; 14:19 | `idghaam_no_ghunnah` on tanwīn/nūn before و/ي; Khallad+others `idghaam_ghunnah` | no `idghaam_no_ghunnah` wāw/yāʾ for other 19; Hafs 2:125 ghunnah | High | Q2 2:125/3:75/41:44/14:19; web |
| 23 | M23 imala/taqlil core | 11:41; 2:2; 114:1; 17:72; 83:14; 33:53; 10:1; 19:1; 20:1; 36:1 | many | per table | §§2.8.2/2.2.6 carrier flags; reader sets | 1:1 none; 114:1 only Duri imala; 2:2 only Warsh taqlil; no taqlil for Hafs/Qalun/Bazzi/Qunbul | High/Med | Q2; eshia; QD1 |
| 24 | M24 Kisa'i specifics | 10:50 `أَرَءَيْتُمْ`; 3:75; 2:85 `وَمَن يَفْعَلْ ذَٰلِكَ`; 2:24 `لِلْكَافِرِينَ`; 7:44 `نَعَمْ`; 52:37; 67:3; 19:1/20:1/36:1 | abu_al_harith, duri_kisai (Duri-only splits noted) | 10:50; 3:74/3:75; 2:85; 2:24; 7:43/7:44; 52:35/52:37; 67:3; 19:1/20:1/36:1 | 10:50 both `أَرَيْتُمْ` delete 2nd hamza; 3:75 ṣilah 4; 2:85 Abu al-Harith idghām lām→dhāl / Duri izhar; 2:24 Duri imala / AH fatḥ; 7:44 `نَعِمْ`; 52:37 ṣād+tafkhīm; 67:3 idghām+imala; 19:1/20:1/36:1 muqattaat imala | Hafs 10:50 taḥqīq; AH no imala 2:24; Duri no idghām lām→dhāl; non-Kisa'i no deletion | High/Med | Q2 10:50/7:44/2:24/2:85/67:3/52:37; eshia 969; W1; W7 |
| 25 | M25 Khalaf al-Ashir | 1:4; 11:41; 17:72; 83:14; 52:37; 2:6/41:44; 68:1; 3:81; 67:3; 3:75; 7:138/8:59/22:39/24:57 | ishaq, idris | refs | 1:4 مالك; imala core; 52:37 ṣād+tafkhīm; taḥqīq 2:6/41:44; idghām 68:1/3:81/83:14; 67:3 izhar+imala; 3:75 ṣilah 4; Ishaq fixed vs Idris khulf (optional faces); sakt routes optional Medium | no sakt 2:6/10:51 default; 1:7 no ishmam; 67:3 no idghām; Hafs 41:44 marker vs none | High/Med | Q2/QD1; eshia 966-967; W8 |
| 26 | M26 Ya'qub | 1:7 `صِرَٰط`/`عَلَيْهِمْ`; 2:6; 2:13; 75:27 `وَقِيلَ`; 3:81; 68:1; 83:14; 3:75/4:115/39:7/7:111/20:75/99:7; 2:185; 5:53; 90:7; 25:69; 27:36; 43:68 | ruways, rawh | 1:6/1:7; 2:5/2:6; 2:12/2:13; 75:26/27; 3:80/3:81; 68:1; 83:14; refs | Ruways sin 1:7/Rawh ṣād; both ha ḍamma `ha_kinaya_damma`; 2:6 Rw tashīl/Rh taḥqīq; 2:13 Rw ibdāl waw/Rh taḥqīq; 75:27 ishmam qāf Ruways only; 3:81 Rawh idghām/Rw izhar; 68:1/83:14 idghām both (no imala); ha kinaya qasr/sukun; 99:7 ṣilah; 2:185 ولتكملوا; 5:53 ويقولَ; 90:7 kasra; 25:69 يضعف; 27:36/43:68 ya'at (43:68 Rw proves/Rh deletes) | Rawh 1:7 ṣād; Ruways 2:6 no tashīl; Rawh 75:27 no ishmam; Ruways 3:81 no idghām; 114:1/11:41/17:72 fatḥ; 4:36 Hafs no idghām (Medium) | High/Med | Q2; QD1; W3/W6 |
| 27 | M27 waqf on hamza | e.g., stop `دُعَاء`, `شَيْء`, `مَنْ آمَن`, `ٱلْأَرْض`, 41:44 | khalaf_an_hamza, khallad, hisham | overlay refs | waived/deferred: naql/ibdāl/tashīl/idghām wajh metadata; not hard gate | other 18 standard; Hafs unchanged | Low/Med future | eshia 965; W8 |
| 28 | M28 basmala juncture | surah juncture metadata | Hamza both, Khalaf al-Ashir both; 3-face groups | n/a | wasl no basmala; sakt Zahra; 3 faces Warsh/Abu Amr/Ibn Amir/Ya'qub; basmala Qalun/Ibn Kathir/Asim/Kisa'i/Abu Ja'far; 8→9 3 faces | no single mandatory face where 3 faces | Med | eshia 965/966-967; W8 |
| 29 | M29 muqattaat | 2:1; 10:1; 19:1; 20:1; 36:1; 68:1 | Abu Ja'far sakt; imala groups | 2:1; 10:1; 18:1? (19:1 etc.) | Abu Ja'far `sakt` all letters + fatḥ; muqattaat imala/taqlil sets per §§2.2.6/2.8.2; Hafs `حيطهر` not applied to non-Hafs | Hafs 10:1 no imala; Qalun 10:1 no; Abu Ja'far no imala 19:1/20:1/36:1 | High/Med | Q2 2:1/10:1/19:1/20:1/36:1; eshia |
| 30 | M30 farsh overlay batch | 3:91 `مِلْءُ`; 4:18 `تُبْتُ ٱلْآنَ`; 5:53 `وَيَقُولُ`; 7:138 `يَعْكُفُونَ`; 8:59; 22:39; 24:57; 33:53 `إِنَاهُ`/`بُيُوت`/`فَسْئَلُوهُنَّ`; 9:109 `جُرُف`/`هَارٍ`; 2:184/185 `فِدْيَة`/`عُسْر`; 10:50; 14:19; 25:69 `يُضَاعَف`; 90:7 `يَحْسَب`; 99:7 `يَرَهُ`; 114:1 | per §2.14 | overlay refs (MVP Hafs) | per §2.14 splits: Ibn Wardan/Ibn Jammaz `مِلُ`/`مِلْءُ`; 4:18 naql/taḥqīq; 5:53 split; 7:138/8:59/22:39/24:57 Ishaq vs Idris khulf; 33:53 imala/بيوت/فسلوهن; 9:109 imala/جرُف; 2:184/185; etc. | negatives per table (other riwayat keep Hafs reading where specified) | High/Med | Q2/QD1; §2.14 |

### D.3 Minimum overlay/full-pack key-verse fixture set (for D-05/D-09/D-13)

1:1, 1:4, 1:7, 2:1, 2:2, 2:3, 2:5, 2:6, 2:9, 2:13, 2:14, 2:24, 2:77, 2:85, 2:124, 2:125, 2:184, 2:185, 2:216, 3:75, 3:81, 3:91, 4:18, 4:35, 4:115, 5:53, 7:44, 7:111, 7:138, 8:59, 9:109, 10:1, 10:15, 10:50, 10:51, 11:41, 12:11, 12:51, 14:19, 17:72, 18:1, 19:1, 20:1, 20:75, 20:101, 22:39, 23:1, 24:52, 24:57, 25:69, 27:36, 33:53, 36:1, 36:52, 39:7, 41:44, 43:68, 52:37, 67:3, 68:1, 75:27, 79:41, 83:14, 90:7, 99:7, 99:8, 108:2, 114:1. For each full pack, record local ayah; for overlays, record Hafs ref + effective-text token. Tests should assert exact key tokens after normalization and expected flags/sifat/haraka for the listed vectors; any orthography mismatch is recorded as verify-from-data, not silently ignored.

