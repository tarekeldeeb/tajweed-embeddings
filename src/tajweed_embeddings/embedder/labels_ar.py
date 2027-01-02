"""Arabic display labels for the CLI and string renderer.

Kept free of diacritics so terminal column widths stay predictable.
"""

RULE_LABELS_AR = {
    "ghunnah": "غنة",
    "ghunnah_tafkheem": "غنة مفخمة",
    "hamzat_wasl": "همزة وصل",
    "idghaam_ghunnah": "إدغام بغنة",
    "idghaam_mutajanisayn": "إدغام متجانسين",
    "idghaam_mutaqaribayn": "إدغام متقاربين",
    "idghaam_no_ghunnah": "إدغام بغير غنة",
    "idghaam_shafawi": "إدغام شفوي",
    "ikhfa": "إخفاء",
    "ikhfa_shafawi": "إخفاء شفوي",
    "imala": "إمالة",
    "iqlab": "إقلاب",
    "ishmam": "إشمام",
    "lam_shamsiyyah": "لام شمسية",
    "madd_2": "مد حركتان",
    "madd_246": "مد ٢/٤/٦",
    "madd_6": "مد لازم",
    "madd_munfasil": "مد منفصل",
    "madd_muttasil": "مد متصل",
    "optional_seen": "سين اختيارية",
    "qalqalah": "قلقلة",
    "silent": "غير منطوق",
    "tas_heel": "تسهيل",
    "madd_badal": "مد بدل",
    "silat_mim_jam": "صلة ميم الجمع",
    "naql": "نقل",
    "hamza_ibdal": "إبدال الهمز",
    "idghaam_kabeer": "إدغام كبير",
    "taqlil": "تقليل",
    "lam_taghliz": "تغليظ اللام",
    "sakt": "سكت",
    "ha_kinaya_sukun": "هاء الكناية (سكون)",
    "idkhal": "إدخال",
    "ha_kinaya_damma": "هاء الكناية (ضم)",
}

HARAKA_LABELS_AR = {
    "fatha": "فتحة",
    "fatha_shadda": "فتحة+شدة",
    "fatha+shadda": "فتحة+شدة",
    "kasra": "كسرة",
    "kasra_shadda": "كسرة+شدة",
    "kasra+shadda": "كسرة+شدة",
    "damma": "ضمة",
    "damma_shadda": "ضمة+شدة",
    "damma+shadda": "ضمة+شدة",
    "sukun": "سكون",
    "sukun_zero": "سكون صفري",
    "fathatan": "فتحتان",
    "kasratan": "كسرتان",
    "dammatan": "ضمتان",
    "madd": "مد",
    "sukun_shadda": "سكون+شدة",
    "sukun+shadda": "سكون+شدة",
}

PAUSE_LABELS_AR = {
    "do_not_stop": "عدم الوقف",
    "word_boundary_emergency": "اضطرار حد الكلمة",
    "seli": "صلي",
    "jaiz": "جائز",
    "taanoq": "تعانق",
    "qeli_or_ayah_end": "قلي أو آخر آية",
    "sakta": "سكتة",
    "lazem": "لازم",
}

SIFAT_LABELS_AR = {
    "jahr": "جهر",
    "hams": "همس",
    "rikhwah": "رخاوة",
    "tawassut": "توسط",
    "shiddah": "شدة",
    "isti'la": "استعلاء",
    "istifal": "استفال",
    "infitah": "انفتاح",
    "itbaq": "إطباق",
    "idhlaq": "إذلاق",
    "ismat": "إصمات",
}

LONG_LABELS_AR = {
    "Letter": "الحرف",
    "Haraka": "الحركة",
    "Pause": "الوقف",
    "Sifat": "الصفات",
    "Rules": "الأحكام",
    "(unknown)": "(غير معروف)",
    "(none)": "(لا يوجد)",
}


def rule_label(name: str, arabic: bool = False) -> str:
    return RULE_LABELS_AR.get(name, name) if arabic else name


def haraka_label(name: str, arabic: bool = False) -> str:
    return HARAKA_LABELS_AR.get(name, name) if arabic else name


def pause_label(name: str, arabic: bool = False) -> str:
    return PAUSE_LABELS_AR.get(name, name) if arabic else name


def sifat_label(name: str, arabic: bool = False) -> str:
    return SIFAT_LABELS_AR.get(name, name) if arabic else name


def long_label(name: str, arabic: bool = False) -> str:
    return LONG_LABELS_AR.get(name, name) if arabic else name

CATEGORY_LABELS_AR = {
    "ghunnah": "غنة",
    "idgham": "إدغام",
    "ikhfa": "إخفاء",
    "iqlab": "إقلاب",
    "madd": "مد",
    "qalqalah": "قلقلة",
    "sifat": "صفات",
    "hamza": "همز",
    "sakin": "ساكن",
    "silah": "صلة",
    "imala": "إمالة",
    "sakt": "سكت",
    "lexical": "لفظي",
    "other": "أخرى",
}
