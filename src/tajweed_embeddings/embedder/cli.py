"""Command-line entrypoint for TajweedEmbedder."""

import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Optional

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


# ---------------------------------------------------------------------------
# v3 helpers: version / catalog / engine info / trace rendering
# ---------------------------------------------------------------------------
def _package_version() -> str:
    try:
        from tajweed_embeddings import __version__  # type: ignore
        if __version__:
            return str(__version__)
    except Exception:
        pass
    try:
        from tajweed_embeddings.dsl.schema import PACKAGE_VERSION  # type: ignore
        return str(PACKAGE_VERSION)
    except Exception:
        pass
    try:
        from importlib.metadata import version as _pkg_version
        return _pkg_version("tajweed-embeddings")
    except Exception:
        return "unknown"


def _load_rule_catalog_entries():
    """Return the 34 catalog entries (rule, index, category, description, emitted_by)."""
    try:
        from tajweed_embeddings.dsl.rule_catalog import load_catalog  # type: ignore
        cat = load_catalog()
    except Exception:
        cat = {}
    try:
        from tajweed_embeddings.kernel.layout import EXTENDED_RULE_NAMES  # type: ignore
        names = list(EXTENDED_RULE_NAMES)
    except Exception:
        from tajweed_embeddings.riwayat.layout import EXTENDED_RULE_NAMES  # type: ignore
        names = list(EXTENDED_RULE_NAMES)
    rules = cat.get("rules", {}) if isinstance(cat, dict) else {}
    entries = []
    for i, name in enumerate(names):
        raw = rules.get(name, {}) if isinstance(rules, dict) else {}
        entries.append(
            {
                "index": int(raw.get("index", i)),
                "rule": name,
                "category": str(raw.get("category", "")),
                "description": str(raw.get("description", "")),
                "emitted_by": list(raw.get("emitted_by", []) or []),
            }
        )
    entries.sort(key=lambda e: (e["index"], e["rule"]))
    return entries


def _render_rule_catalog(arabic: bool = False) -> str:
    from tajweed_embeddings.embedder.labels_ar import (
        CATEGORY_LABELS_AR,
        rule_label,
    )

    entries = _load_rule_catalog_entries()
    rows = []
    for e in entries:
        name = rule_label(e["rule"], arabic)
        cat = e["category"]
        if arabic:
            cat = CATEGORY_LABELS_AR.get(cat, cat)
        rows.append((e["index"], name, cat, e["description"]))
    if arabic:
        header_cells = ["#", "الحكم", "الفئة", "الوصف"]
    else:
        header_cells = ["#", "Rule", "Category", "Description"]
    all_rows = [header_cells] + [[str(c) for c in r] for r in rows]
    widths = [
        max(_display_width(r[i]) for r in all_rows) for i in range(3)
    ]
    out_lines = []
    for r in all_rows:
        cells = []
        for i in range(3):
            cell = r[i]
            if arabic and i in (1, 2):
                cell = f"\u2066{cell}\u2069"
            cells.append(cell + " " * (widths[i] - _display_width(r[i])))
        desc = r[3]
        if arabic and desc:
            desc = f"\u2066{desc}\u2069"
        out_lines.append("  ".join(cells) + "  " + desc)
    return "\n".join(out_lines)


def _make_embedder(canonical: str, trace_flag: Any = None):
    """Instantiate TajweedEmbedder, tolerating the v2 signature (no `trace`)."""
    if trace_flag is not None:
        try:
            return TajweedEmbedder(riwayah=canonical, trace=trace_flag)
        except TypeError:
            pass
    return TajweedEmbedder(riwayah=canonical)


def _engine_info_dict(canonical: str) -> dict:
    """Collect engine info from the module-level API or a constructed embedder."""
    try:
        import tajweed_embeddings as _te  # type: ignore
        fn = getattr(_te, "engine_info", None)
        if callable(fn):
            info = fn()
            if isinstance(info, dict):
                return info
            if hasattr(info, "__dict__"):
                return dict(vars(info))
    except Exception:
        pass
    try:
        emb = _make_embedder(canonical)
        info = getattr(emb, "engine_info", None)
        if isinstance(info, dict):
            return info
        if callable(info):
            info = info()
            if isinstance(info, dict):
                return info
        if hasattr(info, "__dict__"):
            return dict(vars(info))
    except Exception:
        emb = None
    info = {}
    info["profile_id"] = canonical
    try:
        from tajweed_embeddings.dsl.schema import (  # type: ignore
            ENGINE_INFO_SCHEMA_VERSION,
            ENGINE_VERSION,
            HINTS_VERSION,
            LAYOUT_VERSION_V3,
            NORMALIZATION_VERSION,
            PROFILE_VERSION,
            RULE_SET_VERSION,
            SCHEMA_VERSION,
        )
        info["engine_version"] = ENGINE_VERSION
        info["rule_set_version"] = RULE_SET_VERSION
        info["schema_version"] = SCHEMA_VERSION
        info["profile_version"] = PROFILE_VERSION
        info["layout_version"] = LAYOUT_VERSION_V3
        info["hints_version"] = HINTS_VERSION
        info["normalization_version"] = NORMALIZATION_VERSION
        info["engine_info_schema"] = ENGINE_INFO_SCHEMA_VERSION
    except Exception:
        info.setdefault("engine_version", _package_version())
    return info


def _render_engine_info(info: dict) -> str:
    return json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def _trace_to_dict(trace_obj: Any) -> Any:
    if trace_obj is None:
        return None
    if isinstance(trace_obj, dict):
        return trace_obj
    to_dict = getattr(trace_obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if hasattr(trace_obj, "__dict__"):
        return dict(vars(trace_obj))
    return trace_obj


def _render_trace_text(doc: Any, arabic: bool = False) -> str:
    """Human-readable trace table (text format for `--explain`)."""
    if not isinstance(doc, dict):
        return str(doc)
    lines = []
    info = doc.get("engine_info") or {}
    if arabic:
        lines.append(
            f"الأثر: {doc.get('sura')}:{doc.get('ayah')} \u200e|\u200e "
            f"المستوى: {doc.get('level')} \u200e|\u200e "
            f"الرواية: {info.get('profile_id', '')} \u200e|\u200e "
            f"التخطيط: {info.get('layout_version', '')}"
        )
    else:
        lines.append(
            f"Trace {doc.get('sura')}:{doc.get('ayah')} | level={doc.get('level')} | "
            f"profile={info.get('profile_id', '')} | layout={info.get('layout_version', '')}"
        )
    events = doc.get("events") or []
    if not events:
        lines.append("(no events)")
        return "\n".join(lines)
    lines.append(
        f"{'stage':<20} {'tok':>4} {'let':>3}  {'rule_id':<34} effects"
    )
    from tajweed_embeddings.embedder.labels_ar import rule_label

    for ev in events:
        if not isinstance(ev, dict):
            continue
        effs = []
        for eff in ev.get("effects") or []:
            if isinstance(eff, dict):
                op = eff.get("op", "")
                arg = eff.get("arg")
                if isinstance(arg, dict):
                    arg = ",".join(f"{k}={v}" for k, v in sorted(arg.items()))
                effs.append(f"{op}={arg}" if arg is not None else str(op))
            else:
                effs.append(str(eff))
        suppressed = ev.get("suppressed_by")
        suffix = f" [suppressed_by {suppressed}]" if suppressed else ""
        rule_id = str(ev.get("rule_id", ""))
        if arabic:
            vec_rule = ev.get("vector_rule")
            if vec_rule:
                rule_id = f"{rule_id} ({rule_label(str(vec_rule), True)})"
        lines.append(
            f"{str(ev.get('stage', '')):<20} {int(ev.get('token_idx', 0)):>4} "
            f"{str(ev.get('letter', '')):>3}  {rule_id:<34} "
            + " ".join(effs)
            + suffix
        )
    summary = doc.get("summary") or {}
    if arabic:
        lines.append(
            f"الملخص: رموز={summary.get('tokens', '')} محاكمات={summary.get('rules_evaluated', '')} "
            f"مطابقات={summary.get('matched', '')} مستبعدات={summary.get('suppressed', '')}"
        )
    else:
        lines.append(
            f"summary: tokens={summary.get('tokens', '')} "
            f"rules_evaluated={summary.get('rules_evaluated', '')} "
            f"matched={summary.get('matched', '')} "
            f"suppressed={summary.get('suppressed', '')}"
        )
    return "\n".join(lines)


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
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print the rule evaluation trace for the requested ayah instead of "
        "the embedding table.",
    )
    parser.add_argument(
        "--trace-level",
        choices=["matched", "full"],
        default=None,
        help="Trace verbosity for --explain: matched events (default) or full "
        "predicate evaluation.",
    )
    parser.add_argument(
        "--trace-format",
        choices=["text", "json"],
        default="text",
        help="Output format for --explain (default: text).",
    )
    parser.add_argument(
        "--list-rules",
        action="store_true",
        help="List the 34 vector rules (index, name, category, description) and exit.",
    )
    parser.add_argument(
        "--engine-info",
        action="store_true",
        help="Print engine/rule-set/layout metadata (JSON) and exit.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the package version and exit.",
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

    if args.version:
        print(f"tajweed-embeddings {_package_version()}")
        return

    if args.list_rules:
        print(_render_rule_catalog(arabic=args.arabic))
        return

    if args.engine_info:
        canonical = args.riwayah
        try:
            canonical = resolve_riwayah(args.riwayah)
        except (UnknownRiwayahError, AmbiguousRiwayahError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2)
        print(_render_engine_info(_engine_info_dict(canonical)))
        return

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
            "error: --sura is required unless --list-riwayat, --list-rules, "
            "--engine-info or --version is used",
            file=sys.stderr,
        )
        raise SystemExit(2)

    try:
        canonical = resolve_riwayah(args.riwayah)
    except (UnknownRiwayahError, AmbiguousRiwayahError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)

    if args.explain:
        level = args.trace_level or "matched"
        emb = _make_embedder(canonical, trace_flag=level)
        trace_kwargs = {"trace": level}
        try:
            embeddings = emb.text_to_embedding(
                args.sura, args.aya, args.subtext, count=args.count, **trace_kwargs
            )
        except TypeError:
            embeddings = emb.text_to_embedding(
                args.sura, args.aya, args.subtext, count=args.count
            )
        trace_doc = getattr(emb, "last_trace", None)
        if trace_doc is None:
            trace_doc = getattr(embeddings, "trace", None)
        doc = _trace_to_dict(trace_doc)
        if doc is None:
            print(
                "error: trace is not available (embedder does not expose "
                "last_trace / embedding.trace)",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if args.trace_format == "json":
            print(json.dumps(doc, ensure_ascii=False, indent=2, default=str))
        else:
            print(_render_trace_text(doc if isinstance(doc, dict) else {}, arabic=args.arabic))
        return

    emb = _make_embedder(canonical)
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
