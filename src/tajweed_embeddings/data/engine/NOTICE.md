# NOTICE — Multi-Riwayah Tajweed Data Attribution

This package supports all **20 canonical riwayat of the 10 qira'at**:
8 **full** Uthmani text packs (`hafs` legacy + `shubah`, `warsh`, `qalun`,
`bazzi`, `qunbul`, `duri_abu_amr`, `susi`) and 12 **overlay** /
rule-profile riwayat (`hisham`, `ibn_dhakwan`, `khalaf_an_hamza`, `khallad`,
`abu_al_harith`, `duri_kisai`, `ibn_wardan`, `ibn_jammaz`, `ruways`, `rawh`,
`ishaq`, `idris`). Overlay riwayat are not complete independent mushaf texts;
they use the Hafs base with Hafs/Kufi numbering plus normalized/curated
overlay operations and rule profiles. Hafs legacy 86-dimensional output is
unchanged from v2.2.1.

## Quranpedia.net

The seven non-Hafs full text packs are normalized/derived from Quranpedia.net
mushaf dumps (KFGQPC-derived editions):

- Provider: **Quranpedia.net** — https://quranpedia.net
- Dump version: **2026-12-29** (`manifest.json` sha256
  `4690678bbd9b4f88b082e7e44ee23cb4ca76590bbbad2f10462c694a2cb0e5de`)
- Per-file internal versions: 2026-12-29 / 2026-12-30 (see `sources.json`)
- License text: `https://quranpedia.net/dumps/LICENSE.md` (sha256
  `acf23898046108dc15a21ff61a2e4b11b2d83bd6d453759f014fc366502f802b`)
- Dumps used: mushafs-4 (Warsh), 5 (Bazzi), 6 (Duri Abi Amr), 7 (Qalun),
  8 (Qunbul), 9 (Shu'bah), 10 (Susi). mushafs-1 (Hafs) was used only as a
  reference; the legacy Hafs text remains Tanzil-based.

Republishing this data requires crediting Quranpedia.net with a link and
stating the dump version, as recorded here and in `MANIFEST.json` /
`sources.json`.

Upstream note: the Quranpedia dumps are KFGQPC-derived. King Fahd Complex
distribution terms ("use and unmodified distribution") apply upstream; this
package stores normalized/derived text and embeddings for analysis. Legal
review is recommended before redistribution.

## qiraat-dataset (CC BY 4.0)

The 12 overlay riwayat use farsh data derived from
`mohcineelharras/qiraat-dataset` (Tier B farsh positions, anchored to al-Nashr
and al-Budur al-Zahirah), under **CC BY 4.0** for dataset structure/derived
JSON (scripts MIT; Quranic text subject to upstream KFGQPC and Tanzil terms).

- Attribution: **qiraat-dataset by Mohcine El Harras** (CC BY 4.0),
  https://github.com/mohcineelharras/qiraat-dataset
- License summary file: `SOURCES_AND_LICENSES.md` (sha256
  `ee52b1a631440e7956adc94357e9f907e3a98f69a10c4f6dfee82f83482b1672`)
- Modification statement: overlays are normalized, aligned and derived from
  qiraat-dataset Tier B farsh data combined with curated operations and rule
  profiles; this is a modified representation and is not endorsed by the
  upstream authors.
- The downloaded snapshot lacked `sources/PROVENANCE.json`,
  `sources/SHA256SUMS` and a separate LICENSE file; all local snapshot hashes
  we verified are pinned in `sources.json`.

## Other sources

- **Quranpedia `qiraat.json.gz`** (version 2026-12-26) was used only for
  cross-checking/citation and is **not bundled**.
- **Tanzil Hafs text** and the legacy `wasl-4` rule spans remain the basis of
  the unchanged Hafs 86-dimensional layout; see `sources.json`.
- **`mosakrm0/thetenqiraaat`** was not used, copied or vendored (no license).
- **Quran Foundation Content API** content was not used or bundled
  (no redistribution licence stated; OAuth production API).

## Honesty, scope, and legal/scholarly review

- Overlay riwayat are explicitly marked `support_level="overlay"` with
  `ayah_numbering="hafs"`, classical ayah counts/numbering schools recorded
  as metadata, and honest `farsh_overlay_coverage`; no Shami/Madani/Basri
  ayah map is invented.
- Deferred items (full farsh parity, full Hamza/Hisham waqf on hamza, general
  rawm/ishmam stop styles, full idgham/imala/muqattaat catalogs, full ya'at,
  scholarly sign-off) are listed in profiles and README and are never claimed
  in `supported_rules`.
- **Legal review has not been completed.** The repository is distributed under
  the Waqf Public License 2.0 (non-commercial; commercial permission needed);
  third-party terms may add restrictions. Obtain legal review before
  redistribution or commercial use.
- **Scholarly review has not been performed** (`status: "not_reviewed"`,
  date 2026-12-31). This package is not an ijaza or scholarly certification.
