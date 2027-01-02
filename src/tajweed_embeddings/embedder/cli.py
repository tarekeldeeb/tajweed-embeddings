"""Command-line entrypoint for TajweedEmbedder."""

import argparse
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Optional

try:
    from .tajweed_embedder import TajweedEmbedder
except ImportError:  # pragma: no cover - direct script execution fallback
    repo_src = Path(__file__).resolve().parents[2]  # .../src
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from tajweed_embeddings.embedder.tajweed_embedder import TajweedEmbedder

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _lrm_width() -> int:
    """Display width of LRM (U+200E) in the current terminal.

    Apple Terminal reserves a blank cell for LRM; most other terminals
    treat it as zero-width.
    """
    return 1 if os.environ.get("TERM_PROGRAM") == "Apple_Terminal" else 0


def _char_width(ch: str) -> int:
    """Terminal display width of one character (wide/emoji glyphs = 2)."""
    if ch == "\u200e":
        return _lrm_width()
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def _display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in _ANSI_RE.sub("", text))


def _short_column_starts(rendered: str) -> Optional[dict]:
    """Locate the display column where each short-style data column starts."""
    lrm_width = _lrm_width()
    for line in rendered.splitlines():
        clean = _ANSI_RE.sub("", line)
        sep_cols = []
        pos = 0
        for ch in clean:
            if ch == "|":
                sep_cols.append(pos)
            pos += _char_width(ch)
        match = re.match(r"\[\s*\d+\] ", clean)
        if match and len(sep_cols) == 4:
            return {
                "index": 2,
                "letter": _display_width(match.group(0)) + lrm_width,
                "haraka": sep_cols[0] + 2 + lrm_width,
                "pause": sep_cols[1] + 2 + lrm_width,
                "sifat": sep_cols[2] + 2 + lrm_width,
                "rules": sep_cols[3] + 2 + lrm_width,
            }
    return None


def _render_banner(columns: Optional[dict], arabic: bool = False) -> str:
    """Build the header box; connector arrows align with rendered columns."""
    from tajweed_embeddings.embedder.sifat_embedder import SifatEmbedder

    labels = SifatEmbedder().short_label_map
    istila_symbol = labels["isti'la"]
    if arabic:
        sifat_legends = [
            f"جهر {labels['jahr']} ، همس {labels['hams']}",
            f"رخاوة {labels['rikhwah']} ، توسط {labels['tawassut']} ، "
            f"شدة {labels['shiddah']}",
            f"استعلاء {istila_symbol} ، استفال {labels['istifal']}",
            f"انفتاح {labels['infitah']} ، إطباق {labels['itbaq']}",
            f"إذلاق {labels['idhlaq']} ، إصمات {labels['ismat']}",
        ]
        text = {
            "title": "واجهة سطر أوامر تضمينات التجويد",
            "desc1": "للعرض فقط — استخدمها برمجيًا للنماذج.",
            "desc2": "المخرجات النصية عرض بشري، وليست المتجهات الرقمية.",
            "index": "الفهرس: رقم الصف",
            "letter": "الحرف: الرمز",
            "tashkeel": "التشكيل: كسرة ‿ ، فتحة ^ ، ... إلخ",
            "pause": "الوقف: علامة الوقف (0/4/6 إلخ)",
            "sifat": "الصفات: ",
            "rules": "الأحكام: أحكام التجويد",
        }
    else:
        sifat_legends = [
            f"Jahr {labels['jahr']} , Hams {labels['hams']}",
            f"Rikhw {labels['rikhwah']} , Tawasot {labels['tawassut']} , "
            f"Shidda {labels['shiddah']}",
            f"Isti'la {istila_symbol} , Istifal {labels['istifal']}",
            f"Infitah {labels['infitah']} , Itbaq {labels['itbaq']}",
            f"Idhlaq {labels['idhlaq']} , Ismat {labels['ismat']}",
        ]
        text = {
            "title": "Tajweed Embeddings CLI",
            "desc1": "For inspection only — use programmatically for models.",
            "desc2": "String output is a human view, NOT the numeric vectors.",
            "index": "Index: row number",
            "letter": "Letter: glyph",
            "tashkeel": "Tashkeel: Kasra ‿ , Fatha ^ , .. etc",
            "pause": "Pause: stop mark (0/4/6 etc)",
            "sifat": "Sifat: ",
            "rules": "Rules: Tajweed flags",
        }

    def _iso(txt: str) -> str:
        return f"\u2066{txt}\u2069" if arabic else txt

    def _pad(cursor: int, target: int) -> str:
        return " " * max(0, target - cursor)

    def _tree_line(opened: list, arrow_col: Optional[int], label: str) -> str:
        parts = ["║"]
        cursor = 1
        for col in opened:
            parts.append(_pad(cursor, col) + "│")
            cursor = col + 1
        if arrow_col is not None:
            parts.append(_pad(cursor, arrow_col) + "┌")
            cursor = arrow_col + 1
        if label:
            parts.append(" " + _iso(label))
        return "".join(parts)

    raw_lines = [
        "║ " + _iso(text["title"]),
        "║   " + _iso(text["desc1"]),
        "║   " + _iso(text["desc2"]),
        "║",
    ]
    arrows: list[int] = []
    if columns is None:
        raw_lines.append("║   " + _iso(text["index"]))
        raw_lines.append("║   " + _iso(text["letter"]))
        raw_lines.append("║   " + _iso(text["tashkeel"]))
        raw_lines.append("║   " + _iso(text["pause"]))
        raw_lines.append("║   " + _iso(text["sifat"] + sifat_legends[0]))
        for legend in sifat_legends[1:]:
            raw_lines.append("║          " + _iso(legend))
        raw_lines.append("║   " + _iso(text["rules"]))
    else:
        arrows = [
            columns["index"],
            columns["letter"],
            columns["haraka"],
            columns["pause"],
            columns["sifat"],
            columns["rules"],
        ]
        raw_lines.append(_tree_line([], arrows[0], text["index"]))
        raw_lines.append(_tree_line(arrows[:1], arrows[1], text["letter"]))
        raw_lines.append(_tree_line(arrows[:2], arrows[2], text["tashkeel"]))
        raw_lines.append(_tree_line(arrows[:3], arrows[3], text["pause"]))
        raw_lines.append(
            _tree_line(arrows[:4], arrows[4], text["sifat"] + sifat_legends[0])
        )
        for legend in sifat_legends[1:]:
            raw_lines.append(_tree_line(arrows[:5], None, legend))
        raw_lines.append(_tree_line(arrows[:5], arrows[5], text["rules"]))
        raw_lines.append(_tree_line(arrows, None, ""))

    width = max(60, max(_display_width(ln) for ln in raw_lines) + 1)
    output = ["╔" + "═" * (width - 2) + "╗"]
    for ln in raw_lines:
        output.append(ln + " " * (width - 1 - _display_width(ln)) + "║")
    bottom = ["═"] * (width - 2)
    for col in arrows:
        if 1 <= col <= width - 2:
            bottom[col - 1] = "╪"
    output.append("╚" + "".join(bottom) + "╝")
    return "\n".join(output)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for tajweed embeddings."""
    parser = argparse.ArgumentParser(
        description="Render tajweed embeddings for a given sura/ayah."
    )
    parser.add_argument(
        "--sura",
        type=int,
        default=None,
        help="Sura number (1-114). Required unless --list-riwayat is used.",
    )
    parser.add_argument(
        "--aya",
        type=int,
        default=None,
        help="Ayah number (1-based). Optional; if omitted, embeds full sura.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of consecutive ayat to embed starting at --aya (default: 1).",
    )
    parser.add_argument(
        "--style",
        choices=["short", "long"],
        default="short",
        help="Display style for encoding_to_string output (default: short).",
    )
    parser.add_argument(
        "--subtext",
        type=str,
        default=None,
        help="Optional custom text instead of the ayah from quran.json.",
    )
    parser.add_argument(
        "--riwayah",
        type=str,
        default="hafs",
        help="Riwayah id, alias or Arabic name (default: hafs). "
        "All 20 canonical riwayat of the 10 qira'at are supported: 8 full "
        "text packs and 12 rule-profile/farsh-overlay riwayat.",
    )
    parser.add_argument(
        "--arabic",
        action="store_true",
        help="Render the banner, column labels, rule names and value names "
        "in Arabic (same left-to-right table layout).",
    )
    parser.add_argument(
        "--list-riwayat",
        action="store_true",
        help="List all 20 supported riwayat (id, qira'ah, support level, "
        "ayah count, text source) and exit.",
    )
    parser.add_argument(
        "-s",
        "--secondary",
        action="store_true",
        help="Also print secondary phoneme rows: ⏹ = stop (waqf) variant, "
        "▶ = start (ibtidāʾ) variant.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Quiet mode: skip banner/warnings.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Entry point for CLI execution."""
    args = parse_args()
    from tajweed_embeddings.riwayat.registry import (
        AmbiguousRiwayahError,
        UnknownRiwayahError,
        available_riwayat,
        resolve_riwayah,
    )
    from tajweed_embeddings.riwayat.data import get_riwayah_info

    if args.list_riwayat:
        qiraah_ar = {
            "nafi": "نافع",
            "ibn_kathir": "ابن كثير",
            "abu_amr": "أبو عمرو",
            "ibn_amir": "ابن عامر",
            "asim": "عاصم",
            "hamza": "حمزة",
            "kisai": "الكسائي",
            "abu_jafar": "أبو جعفر",
            "yaqub": "يعقوب",
            "khalaf_al_ashir": "خلف العاشر",
        }
        support_ar = {"full": "كامل", "overlay": "طبقة"}
        source_ar = {
            "Quranpedia normalized pack": "حزمة Quranpedia المطبعة",
            "hafs-tanzil-overlay": "طبقة hafs-tanzil",
            "tanzil-hafs-wasl-4": "tanzil-hafs-wasl-4",
        }
        rows = []
        for rid in available_riwayat():
            info = get_riwayah_info(rid)
            qiraah = str(info["qiraah"])
            level = str(info["support_level"])
            source = str(info["text_source"])
            if args.arabic:
                qiraah = qiraah_ar.get(qiraah, qiraah)
                level = support_ar.get(level, level)
                source = source_ar.get(source, source)
            rows.append([
                str(rid),
                qiraah,
                level,
                str(info["ayah_count"]),
                source,
            ])
        widths = [
            max(_display_width(row[i]) for row in rows) for i in range(4)
        ]
        for row in rows:
            cells = []
            for i in range(4):
                cell = row[i]
                if args.arabic and i in (1, 2):
                    cell = f"\u2066{cell}\u2069"
                cells.append(cell + " " * (widths[i] - _display_width(row[i])))
            source_cell = row[4]
            if args.arabic:
                source_cell = f"\u2066{source_cell}\u2069"
            print("  ".join(cells) + "  " + source_cell)
        return

    if args.sura is None:
        print(
            "error: --sura is required unless --list-riwayat is used",
            file=sys.stderr,
        )
        raise SystemExit(2)

    try:
        canonical = resolve_riwayah(args.riwayah)
    except (UnknownRiwayahError, AmbiguousRiwayahError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)

    emb = TajweedEmbedder(riwayah=canonical)
    embeddings = emb.text_to_embedding(args.sura, args.aya, args.subtext, count=args.count)
    body = emb.encoding_to_string(
        embeddings, style=args.style, secondary=args.secondary, arabic=args.arabic
    )

    if not args.quiet:
        columns = _short_column_starts(body) if args.style == "short" else None
        print(_render_banner(columns, arabic=args.arabic))

    print(body)


if __name__ == "__main__":  # pragma: no cover
    main()
