"""Static registry of the 20 canonical riwayat of the 10 qira'at.

Pure-Python, no I/O. All 20 riwayat are selectable; support levels are
``full`` (8 Uthmani text packs) and ``overlay`` (12 rule-profile/farsh
overlay riwayat built on the Hafs base with Hafs/Kufi numbering).
"""
from __future__ import annotations

import unicodedata
from typing import Dict, List

CANONICAL_ORDER = (
    "qalun",
    "warsh",
    "bazzi",
    "qunbul",
    "duri_abu_amr",
    "susi",
    "hisham",
    "ibn_dhakwan",
    "shubah",
    "hafs",
    "khalaf_an_hamza",
    "khallad",
    "abu_al_harith",
    "duri_kisai",
    "ibn_wardan",
    "ibn_jammaz",
    "ruways",
    "rawh",
    "ishaq",
    "idris",
)

SUPPORTED_RIWAYAT = CANONICAL_ORDER

_FULL_IDS = (
    "qalun",
    "warsh",
    "bazzi",
    "qunbul",
    "duri_abu_amr",
    "susi",
    "shubah",
    "hafs",
)


class UnknownRiwayahError(ValueError):
    """Raised when a riwayah name cannot be resolved."""


class AmbiguousRiwayahError(ValueError):
    """Raised for ambiguous aliases or bare qira'ah ids."""


def _norm_key(name: str) -> str:
    """Normalize a riwayah name/alias into a lookup key."""
    text = str(name).strip().casefold()
    out: List[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            continue
        if ch in "\u0640 -_'’":
            continue
        out.append(ch)
    s = "".join(out)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    s = s.replace("ى", "ي").replace("ة", "ه")
    return s


# Display metadata for the 10 qira'at.
QIRAAT_REGISTRY: Dict[str, dict] = {
    "nafi": {
        "id": "nafi",
        "name": "Nafi' al-Madani",
        "arabic": "نافع المدني",
        "riwayat": ["qalun", "warsh"],
        "verse_numbering_school": "madani_last",
    },
    "ibn_kathir": {
        "id": "ibn_kathir",
        "name": "Ibn Kathir al-Makki",
        "arabic": "ابن كثير المكي",
        "riwayat": ["bazzi", "qunbul"],
        "verse_numbering_school": "makki",
    },
    "abu_amr": {
        "id": "abu_amr",
        "name": "Abu 'Amr al-Basri",
        "arabic": "أبو عمرو البصري",
        "riwayat": ["duri_abu_amr", "susi"],
        "verse_numbering_school": "basri",
    },
    "ibn_amir": {
        "id": "ibn_amir",
        "name": "Ibn 'Amir al-Shami",
        "arabic": "ابن عامر الشامي",
        "riwayat": ["hisham", "ibn_dhakwan"],
        "verse_numbering_school": "dimashqi",
    },
    "asim": {
        "id": "asim",
        "name": "'Asim al-Kufi",
        "arabic": "عاصم الكوفي",
        "riwayat": ["shubah", "hafs"],
        "verse_numbering_school": "kufi",
    },
    "hamza": {
        "id": "hamza",
        "name": "Hamza al-Kufi",
        "arabic": "حمزة الكوفي",
        "riwayat": ["khalaf_an_hamza", "khallad"],
        "verse_numbering_school": "kufi",
    },
    "kisai": {
        "id": "kisai",
        "name": "al-Kisa'i al-Kufi",
        "arabic": "الكسائي الكوفي",
        "riwayat": ["abu_al_harith", "duri_kisai"],
        "verse_numbering_school": "kufi",
    },
    "abu_jafar": {
        "id": "abu_jafar",
        "name": "Abu Ja'far al-Madani",
        "arabic": "أبو جعفر المدني",
        "riwayat": ["ibn_wardan", "ibn_jammaz"],
        "verse_numbering_school": "madani_first",
    },
    "yaqub": {
        "id": "yaqub",
        "name": "Ya'qub al-Basri",
        "arabic": "يعقوب البصري",
        "riwayat": ["ruways", "rawh"],
        "verse_numbering_school": "basri",
    },
    "khalaf_al_ashir": {
        "id": "khalaf_al_ashir",
        "name": "Khalaf al-'Ashir",
        "arabic": "خلف العاشر",
        "riwayat": ["ishaq", "idris"],
        "verse_numbering_school": "kufi",
    },
}

# Per-riwayah static metadata (merged with profile/manifest in data.py).
_RIWAYAH_STATIC: Dict[str, dict] = {
    "qalun": {
        "qiraah": "nafi",
        "rawi": "Qalun",
        "display_name": "Qalun ʿan Nafi",
        "arabic": "قالون عن نافع",
        "tariq_detail": "Abu Nashit",
        "support_level": "full",
        "ayah_count": 6214,
        "classical_ayah_count": 6214,
        "ayah_count_conflicts": [],
        "numbering_school": "madani_last",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-30",
        "text_source": "Quranpedia dump mushafs-7 (KFGQPC-derived, normalized)",
    },
    "warsh": {
        "qiraah": "nafi",
        "rawi": "Warsh",
        "display_name": "Warsh ʿan Nafi (Azraq)",
        "arabic": "ورش عن نافع",
        "tariq_detail": "al-Azraq",
        "support_level": "full",
        "ayah_count": 6214,
        "classical_ayah_count": 6214,
        "ayah_count_conflicts": [],
        "numbering_school": "madani_last",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-30",
        "text_source": "Quranpedia dump mushafs-4 (KFGQPC-derived, normalized)",
    },
    "bazzi": {
        "qiraah": "ibn_kathir",
        "rawi": "al-Bazzi",
        "display_name": "al-Bazzi ʿan Ibn Kathir",
        "arabic": "البزي عن ابن كثير",
        "tariq_detail": "Abu Rabi'a",
        "support_level": "full",
        "ayah_count": 6220,
        "classical_ayah_count": 6219,
        "ayah_count_conflicts": [
            "KFGQPC print has 6,220 ayahs; Makki classical count is 6,219"
        ],
        "numbering_school": "makki",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-30",
        "text_source": "Quranpedia dump mushafs-5 (KFGQPC-derived, normalized)",
    },
    "qunbul": {
        "qiraah": "ibn_kathir",
        "rawi": "Qunbul",
        "display_name": "Qunbul ʿan Ibn Kathir",
        "arabic": "قنبل عن ابن كثير",
        "tariq_detail": "Ibn Mujahid",
        "support_level": "full",
        "ayah_count": 6220,
        "classical_ayah_count": 6219,
        "ayah_count_conflicts": [
            "KFGQPC print has 6,220 ayahs; Makki classical count is 6,219"
        ],
        "numbering_school": "makki",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-29",
        "text_source": "Quranpedia dump mushafs-8 (KFGQPC-derived, normalized)",
    },
    "duri_abu_amr": {
        "qiraah": "abu_amr",
        "rawi": "al-Duri",
        "display_name": "al-Duri ʿan Abi Amr",
        "arabic": "الدوري عن أبي عمرو",
        "tariq_detail": "Abu al-Za'ra'",
        "support_level": "full",
        "ayah_count": 6218,
        "classical_ayah_count": 6217,
        "ayah_count_conflicts": [
            "Observed dump has 6,218 ayahs; classical counts are 6,217 (Madani I) / 6,204 (Basri)"
        ],
        "numbering_school": "madani_first",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-30",
        "text_source": "Quranpedia dump mushafs-6 (KFGQPC-derived, normalized)",
    },
    "susi": {
        "qiraah": "abu_amr",
        "rawi": "al-Susi",
        "display_name": "al-Susi ʿan Abi Amr",
        "arabic": "السوسي عن أبي عمرو",
        "tariq_detail": "Ibn Jarir",
        "support_level": "full",
        "ayah_count": 6218,
        "classical_ayah_count": 6217,
        "ayah_count_conflicts": [
            "Observed dump has 6,218 ayahs; classical counts are 6,217 (Madani I) / 6,204 (Basri)"
        ],
        "numbering_school": "madani_first",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-30",
        "text_source": "Quranpedia dump mushafs-10 (KFGQPC-derived, normalized)",
    },
    "hisham": {
        "qiraah": "ibn_amir",
        "rawi": "Hisham",
        "display_name": "Hisham ʿan Ibn Amir",
        "arabic": "هشام عن ابن عامر",
        "tariq_detail": "al-Hulwani",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6226,
        "ayah_count_conflicts": [
            "Classical Shami/Dimashqi count 6,226 is unverified; overlay uses Hafs/Kufi numbering"
        ],
        "numbering_school": "dimashqi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "ibn_dhakwan": {
        "qiraah": "ibn_amir",
        "rawi": "Ibn Dhakwan",
        "display_name": "Ibn Dhakwan ʿan Ibn Amir",
        "arabic": "ابن ذكوان عن ابن عامر",
        "tariq_detail": "al-Akhfash",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6226,
        "ayah_count_conflicts": [
            "Classical Shami/Dimashqi count 6,226 is unverified; overlay uses Hafs/Kufi numbering"
        ],
        "numbering_school": "dimashqi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "shubah": {
        "qiraah": "asim",
        "rawi": "Shu'bah",
        "display_name": "Shu'bah ʿan ʿAsim",
        "arabic": "شعبة عن عاصم",
        "tariq_detail": "Yahya ibn Adam",
        "support_level": "full",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "riwayah",
        "source_version": "2026-12-30",
        "text_source": "Quranpedia dump mushafs-9 (KFGQPC-derived, normalized)",
    },
    "hafs": {
        "qiraah": "asim",
        "rawi": "Hafs",
        "display_name": "Hafs ʿan ʿAsim",
        "arabic": "حفص عن عاصم",
        "tariq_detail": "Ubayd ibn al-Sabbah",
        "support_level": "full",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "wasl-4",
        "text_source": "tanzil-hafs-wasl-4",
    },
    "khalaf_an_hamza": {
        "qiraah": "hamza",
        "rawi": "Khalaf",
        "display_name": "Khalaf ʿan Hamza",
        "arabic": "خلف عن حمزة",
        "tariq_detail": "Idris via Khalaf (Shatibiyyah)",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "khallad": {
        "qiraah": "hamza",
        "rawi": "Khallad",
        "display_name": "Khallad ʿan Hamza",
        "arabic": "خلاد عن حمزة",
        "tariq_detail": "Ibn Shadhan",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "abu_al_harith": {
        "qiraah": "kisai",
        "rawi": "Abu al-Harith",
        "display_name": "Abu al-Harith ʿan al-Kisa'i",
        "arabic": "أبو الحارث عن الكسائي",
        "tariq_detail": "Muhammad ibn Yahya",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "duri_kisai": {
        "qiraah": "kisai",
        "rawi": "al-Duri",
        "display_name": "al-Duri ʿan al-Kisa'i",
        "arabic": "الدوري عن الكسائي",
        "tariq_detail": "Abu Uthman al-Darir",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "ibn_wardan": {
        "qiraah": "abu_jafar",
        "rawi": "Ibn Wardan",
        "display_name": "Ibn Wardan ʿan Abi Ja'far",
        "arabic": "ابن وردان عن أبي جعفر",
        "tariq_detail": "al-Fadl ibn Shadhan",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6217,
        "ayah_count_conflicts": [
            "Classical Madani I count 6,217 (alternate Abu Ja'far personal count 6,214); overlay uses Hafs/Kufi numbering"
        ],
        "numbering_school": "madani_first",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "ibn_jammaz": {
        "qiraah": "abu_jafar",
        "rawi": "Ibn Jammaz",
        "display_name": "Ibn Jammaz ʿan Abi Ja'far",
        "arabic": "ابن جماز عن أبي جعفر",
        "tariq_detail": "al-Hashimi",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6217,
        "ayah_count_conflicts": [
            "Classical Madani I count 6,217 (alternate Abu Ja'far personal count 6,214); overlay uses Hafs/Kufi numbering"
        ],
        "numbering_school": "madani_first",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "ruways": {
        "qiraah": "yaqub",
        "rawi": "Ruways",
        "display_name": "Ruways ʿan Ya'qub",
        "arabic": "رويس عن يعقوب",
        "tariq_detail": "al-Tammar",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6204,
        "ayah_count_conflicts": [
            "Classical Basri count 6,204; overlay uses Hafs/Kufi numbering"
        ],
        "numbering_school": "basri",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "rawh": {
        "qiraah": "yaqub",
        "rawi": "Rawh",
        "display_name": "Rawh ʿan Ya'qub",
        "arabic": "روح عن يعقوب",
        "tariq_detail": "Ibn Wahb",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6204,
        "ayah_count_conflicts": [
            "Classical Basri count 6,204; overlay uses Hafs/Kufi numbering"
        ],
        "numbering_school": "basri",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "ishaq": {
        "qiraah": "khalaf_al_ashir",
        "rawi": "Ishaq",
        "display_name": "Ishaq ʿan Khalaf al-Ashir",
        "arabic": "إسحاق عن خلف العاشر",
        "tariq_detail": "al-Susanjardi",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
    "idris": {
        "qiraah": "khalaf_al_ashir",
        "rawi": "Idris",
        "display_name": "Idris ʿan Khalaf al-Ashir",
        "arabic": "إدريس عن خلف العاشر",
        "tariq_detail": "al-Mutawwi'i",
        "support_level": "overlay",
        "ayah_count": 6236,
        "classical_ayah_count": 6236,
        "ayah_count_conflicts": [],
        "numbering_school": "kufi",
        "ayah_numbering": "hafs",
        "source_version": "overlay-2",
        "text_source": "hafs-tanzil-overlay",
    },
}

_ALIASES_RAW: Dict[str, tuple] = {
    "hafs": ("hafs", "hafsan", "hafs_an_asim", "حفص"),
    "shubah": ("shubah", "shubah_an_asim", "shuba", "shuaba", "shabah", "شعبة"),
    "warsh": ("warsh", "warsh_an_nafi", "ورش"),
    "qalun": ("qalun", "qaloon", "qalun_an_nafi", "قالون"),
    "bazzi": ("bazzi", "al_bazzi", "albazzi", "البزي"),
    "qunbul": ("qunbul", "qumbul", "qunbul_an_ibn_kathir", "قنبل"),
    "duri_abu_amr": (
        "duri_abu_amr",
        "duri",
        "al_duri",
        "duri_an_abi_amr",
        "الدوري عن أبي عمرو",
        "الدوري",
        "دوري",
    ),
    "susi": ("susi", "soosi", "al_susi", "susi_an_abi_amr", "السوسي"),
    "hisham": ("hisham", "hisham_an_ibn_amir", "هشام"),
    "ibn_dhakwan": (
        "ibn_dhakwan",
        "ibn_dhakwan_an_ibn_amir",
        "ابن ذكوان",
    ),
    "khalaf_an_hamza": (
        "khalaf_an_hamza",
        "khalaf_hamza",
        "khalaf_hamzah",
        "khalaf_an_hamzah",
        "خلف عن حمزة",
    ),
    "khallad": (
        "khallad",
        "khallad_an_hamza",
        "khallad_hamza",
        "khalad",
        "خلاد",
    ),
    "abu_al_harith": (
        "abu_al_harith",
        "abu_harith",
        "abualharith",
        "abu_al_harith_an_al_kisai",
        "abu_harith_an_kisai",
        "أبو الحارث عن الكسائي",
        "أبو الحارث",
    ),
    "duri_kisai": (
        "duri_kisai",
        "duri_al_kisai",
        "al_duri_al_kisai",
        "duri_an_al_kisai",
        "duri_kisai_an_al_kisai",
        "الدوري عن الكسائي",
    ),
    "ibn_wardan": (
        "ibn_wardan",
        "ibn_wardan_an_abi_jafar",
        "ibn_wardan_abi_jafar",
        "ابن وردان عن أبي جعفر",
        "ابن وردان",
    ),
    "ibn_jammaz": (
        "ibn_jammaz",
        "ibn_jamaz",
        "ibn_jammaz_an_abi_jafar",
        "ibn_jamaz_abi_jafar",
        "ابن جماز عن أبي جعفر",
        "ابن جماز",
    ),
    "ruways": (
        "ruways",
        "ruwais",
        "ruways_an_yaqub",
        "ruways_yaqub",
        "رويس عن يعقوب",
        "رويس",
    ),
    "rawh": (
        "rawh",
        "rouh",
        "rawh_an_yaqub",
        "rawh_yaqub",
        "روح عن يعقوب",
        "روح",
    ),
    "ishaq": (
        "ishaq",
        "ishaaq",
        "ishaq_an_khalaf",
        "ishaq_an_khalaf_al_ashir",
        "إسحاق عن خلف العاشر",
        "إسحاق",
    ),
    "idris": (
        "idris",
        "idrees",
        "idris_an_khalaf",
        "idris_an_khalaf_al_ashir",
        "إدريس عن خلف العاشر",
        "إدريس",
    ),
}

_ALIAS_TO_ID: Dict[str, str] = {}
for _id, _aliases in _ALIASES_RAW.items():
    for _alias in _aliases:
        _ALIAS_TO_ID[_norm_key(_alias)] = _id

# Plain "khalaf" is ambiguous between Khalaf ʿan Hamza and Khalaf al-Ashir.
_AMBIGUOUS_QIRAAT: Dict[str, str] = {_norm_key(q): q for q in QIRAAT_REGISTRY}

_CONFLICTS_BY_ID = {
    "duri_abu_amr": [
        "Duri/Susi observed ayah count 6218 vs classical 6217 (Madani I) / 6204 (Basri)",
        "Duri 17:72 base imala (raw data adjustment vs prior report); Duri 39:7 hā silah/khulf duplicate",
    ],
    "susi": [
        "Duri/Susi observed ayah count 6218 vs classical 6217 (Madani I) / 6204 (Basri)",
        "Susi 11:41 raw marker 065C = taqlil base; Q2 reports imala (conflict; optional imala face)",
        "Susi 17:72 taqlil base (raw data adjustment); Susi 2:24/9:109 raw taqlil vs Q2 imala",
    ],
    "warsh": [
        "Warsh 2:6 raw text encodes ibdal base face (vs earlier tashil-first description); optional tashil face",
        "Warsh 68:1 idgham base per raw text with optional izhar face",
        "Warsh 2:125 lam taghliz and 111:3 conflict; M10 contract documented",
        "Warsh 2:24/17:72 two faces (optional faces recorded)",
    ],
    "qunbul": [
        "Qunbul 1:6/1:7 raw text has sīn; optional ṣād khulf face",
        "Qunbul 52:37 sīn (same as Hafs/Hisham) per Q2",
    ],
    "hisham": [
        "Hisham classical ayah count 6226 (Shami) unverified; Hafs/Kufi numbering used",
        "Hisham 41:44 single hamza; Hisham 2:6 base idkhal + optional faces",
        "Hisham 24:52 duplicate/khulf silah face recorded",
    ],
    "ibn_dhakwan": [
        "Ibn Dhakwan classical ayah count 6226 (Shami) unverified; Hafs/Kufi numbering used",
        "Ibn Dhakwan 9:109 hā-r khulf/duplicate; 2:125 Ibrahim khulf face",
    ],
    "ruways": [
        "Ruways 2:24 imala Medium/verify (Q2 only; Rawh fatḥ)",
        "Ruways 43:68 yāʾ retained base; optional delete face",
    ],
    "rawh": [
        "Rawh 43:68 yāʾ deleted base; optional retention face",
    ],
    "ibn_wardan": [
        "Abu Ja'far classical count 6217 (Madani I) vs personal 6214; Hafs/Kufi numbering used",
        "Ibn Wardan/Ibn Jammaz rawi splits 24:52/39:7/3:91/4:18 recorded as optional faces; 3:91 base form Medium",
    ],
    "ibn_jammaz": [
        "Abu Ja'far classical count 6217 (Madani I) vs personal 6214; Hafs/Kufi numbering used",
        "Ibn Wardan/Ibn Jammaz rawi splits 24:52/39:7/3:91/4:18 recorded as optional faces; 3:91 base form Medium",
    ],
    "ishaq": [
        "Ishaq and Idris share base face on Q2; distinguished by optional faces/metadata (Medium; not silently equated)",
    ],
    "idris": [
        "Ishaq and Idris share base face on Q2; distinguished by optional faces/metadata (Medium; not silently equated)",
        "Idris sakt route optional metadata (Low/Medium, not default)",
    ],
    "abu_al_harith": [
        "Abu al-Harith lam→dhāl 2:85/2:231/25:68 Medium/High sourced rule; 2:85 text has moving lām",
    ],
    "duri_kisai": [
        "Kisa'i 9:109 hā-r degree conflict note; Duri-only final-kasra rāʾ imala Medium/High",
    ],
    "khalaf_an_hamza": [
        "Khalaf ʿan Hamza 52:37 ṣād ishmām; Khallad optional",
    ],
    "khallad": [
        "Khallad sakt al/shayʾ optional faces; 24:52 duplicate/khulf",
    ],
}

_COMMON_LIMITATIONS = [
    "Rawm and ishmam stop styles are not modeled (only default sukun arid stop variants).",
    "Full farsh parity is not implemented; see profile supported_rules and deferred_rules.",
    "Scholarly review has not been performed; see NOTICE.md and manifest review status.",
]


def _supported_message() -> str:
    return ", ".join(CANONICAL_ORDER)


def resolve_riwayah(name: str) -> str:
    """Resolve an id/alias/Arabic name to a canonical riwayah id."""
    raw = str(name)
    key = _norm_key(raw)
    if not key:
        raise UnknownRiwayahError(
            f"Unknown riwayah '{raw}'. Supported riwayat: {_supported_message()}."
        )
    if key == "khalaf":
        raise AmbiguousRiwayahError(
            "Ambiguous riwayah 'khalaf': specify 'khalaf_an_hamza' "
            "(Khalaf ʿan Hamza) or the Khalaf al-Ashir branch "
            "(qira'ah khalaf_al_ashir: ishaq, idris)."
        )
    if key in _AMBIGUOUS_QIRAAT:
        q = _AMBIGUOUS_QIRAAT[key]
        pair = ", ".join(QIRAAT_REGISTRY[q]["riwayat"])
        raise AmbiguousRiwayahError(
            f"'{raw}' is a qira'ah id, not a riwayah. "
            f"Choose one of its riwayat: {pair}."
        )
    if key in _ALIAS_TO_ID:
        return _ALIAS_TO_ID[key]
    raise UnknownRiwayahError(
        f"Unknown riwayah '{raw}'. Supported riwayat: {_supported_message()}."
    )


def available_riwayat() -> List[str]:
    """Return the 20 canonical riwayah ids in roster order."""
    return list(CANONICAL_ORDER)


def _build_registry() -> Dict[str, dict]:
    entries: Dict[str, dict] = {}
    for rid in CANONICAL_ORDER:
        st = _RIWAYAH_STATIC[rid]
        q = st["qiraah"]
        qinfo = QIRAAT_REGISTRY[q]
        aliases = list(_ALIASES_RAW[rid])
        entry = {
            "id": rid,
            "qiraah": q,
            "qiraah_id": q,
            "rawi": st["rawi"],
            "display_name": st["display_name"],
            "arabic": st["arabic"],
            "aliases": aliases,
            "ayah_count": st["ayah_count"],
            "ayah_numbering": st["ayah_numbering"],
            "classical_ayah_count": st["classical_ayah_count"],
            "ayah_count_conflicts": list(st["ayah_count_conflicts"]),
            "numbering_school": st["numbering_school"],
            "tariq": "shatibiyyah",
            "tariq_detail": st["tariq_detail"],
            "text_source": st["text_source"],
            "license": "see data/riwayat/NOTICE.md",
            "source_version": st["source_version"],
            "support_level": st["support_level"],
            "supported": True,
            "confidence": "high" if rid == "hafs" else (
                "high" if rid in _FULL_IDS else "medium"
            ),
            "limitations": list(_COMMON_LIMITATIONS),
            "conflicts": list(_CONFLICTS_BY_ID.get(rid, [])),
            "profile_version": "riwayat-profile-1",
        }
        if st["support_level"] == "overlay":
            entry["limitations"] = [
                "overlay (not a full Uthmani text); built on the Hafs base with Hafs/Kufi numbering",
                "no Shami/Madani/Basri ayah map is invented for overlay output",
                "waqf on hamza (Hamza/Hisham) is deferred",
            ] + list(_COMMON_LIMITATIONS)
        entries[rid] = entry
    return entries


RIWAYAT_REGISTRY: Dict[str, dict] = _build_registry()


def get_base_info(riwayah_id: str) -> dict:
    """Return a copy of the static registry entry for a canonical id."""
    return dict(RIWAYAT_REGISTRY[riwayah_id])


__all__ = [
    "CANONICAL_ORDER",
    "SUPPORTED_RIWAYAT",
    "QIRAAT_REGISTRY",
    "RIWAYAT_REGISTRY",
    "resolve_riwayah",
    "available_riwayat",
    "get_base_info",
    "UnknownRiwayahError",
    "AmbiguousRiwayahError",
]
