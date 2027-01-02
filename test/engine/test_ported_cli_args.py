# v3 port of legacy `test/test_cli_args.py` (v2.x suite).
# Ported to `riwayat-v3-97` semantics; the original v2 file is untouched.
"""Basic CLI argument wiring tests."""

import re
import sys

from tajweed_embeddings.embedder.cli import (
    _char_width,
    _display_width,
    _lrm_width,
    main,
    parse_args,
)
from tajweed_embeddings.embedder.sifat_embedder import SifatEmbedder


def _sep_columns(row):
    seps = []
    col = 0
    for ch in row:
        if ch == "|":
            seps.append(col)
        col += _char_width(ch)
    return seps


def test_banner_arrows_align_with_data_columns(monkeypatch, capsys):
    """Header connector arrows line up with the rendered data columns."""
    monkeypatch.setattr(
        sys, "argv",
        ["tajweed-embeddings", "--riwayah", "warsh", "--sura", "1"],
    )
    main()
    out = capsys.readouterr().out
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in out.splitlines()]
    bottom = next(ln for ln in lines if ln.startswith("╚"))
    arrows = [i for i, ch in enumerate(bottom) if ch == "╪"]
    rows = [
        ln for ln in lines if re.match(r"^\[\s*\d+\] ", ln) and ln.count("|") == 4
    ]
    # Dagger alif rows must not use a tatweel underline carrier and every row
    # must produce identical separator columns.
    assert all("ـ" not in ln for ln in rows)
    assert len({tuple(_sep_columns(ln)) for ln in rows}) == 1
    row = rows[13]
    label = re.match(r"^\[\s*\d+\] ", row).group(0)
    lrm = _lrm_width()
    data_cols = [_display_width(label) + lrm] + [s + 2 + lrm for s in _sep_columns(row)]
    assert arrows == [2] + data_cols
    box_lines = [ln for ln in lines if "║" in ln or ln.startswith("╔") or ln.startswith("╚")]
    widths = {_display_width(ln) for ln in box_lines}
    assert len(widths) == 1


def test_banner_sifat_symbols_match_rows(monkeypatch, capsys):
    """The banner legend uses the same ṣifāt symbols as the rendered rows."""
    labels = SifatEmbedder().short_label_map
    istila = labels["isti'la"]
    monkeypatch.setattr(sys, "argv", ["tajweed-embeddings", "--sura", "1", "--aya", "1"])
    main()
    out = capsys.readouterr().out
    for legend in (
        f"Jahr {labels['jahr']} , Hams {labels['hams']}",
        f"Rikhw {labels['rikhwah']} , Tawasot {labels['tawassut']} , Shidda {labels['shiddah']}",
        f"Isti'la {istila} , Istifal {labels['istifal']}",
        f"Infitah {labels['infitah']} , Itbaq {labels['itbaq']}",
        f"Idhlaq {labels['idhlaq']} , Ismat {labels['ismat']}",
    ):
        assert legend in out


def test_fatiha_infitah_rows_use_infitah_symbol(monkeypatch, capsys, emb):
    """Issue #1: Al-Fatiha 1:2 has infitah only, never itbaq."""
    labels = SifatEmbedder().short_label_map
    spos = emb.idx_sifat_start
    for vec in emb.text_to_embedding(1, 2):
        decoded = emb.sifat_embedder.decode(vec[spos : spos + emb.n_sifat])
        assert "infitah" in decoded
        assert "itbaq" not in decoded

    monkeypatch.setattr(
        sys, "argv", ["tajweed-embeddings", "--sura", "1", "--aya", "2"]
    )
    main()
    out = capsys.readouterr().out
    assert f"Infitah {labels['infitah']} , Itbaq {labels['itbaq']}" in out
    cells = [line.split("|")[3] for line in out.splitlines() if "|" in line]
    assert cells
    for cell in cells:
        assert labels["infitah"] in cell
        assert labels["itbaq"] not in cell

    # Letters carrying itbaq (ص/ض/ط/ظ) render the itbaq symbol instead.
    out7 = emb.encoding_to_string(emb.text_to_embedding(1, 7))
    assert labels["itbaq"] in out7


def test_cli_accepts_count_argument(monkeypatch):
    """Ensure --count is parsed and passed through without errors."""
    args = parse_args(
        [
            "--sura",
            "1",
            "--aya",
            "1",
            "--count",
            "2",
            "--subtext",
            "بِسْمِ",
        ]
    )
    assert args.sura == 1
    assert args.aya == 1
    assert args.count == 2
    assert args.subtext == "بِسْمِ"


def test_cli_sura_only_defaults(monkeypatch):
    """Sura only should embed full sura with default count=1 and no aya/subtext."""
    args = parse_args(["--sura", "1"])
    assert args.sura == 1
    assert args.aya is None
    assert args.count == 1
    assert args.subtext is None


def test_cli_sura_and_aya(monkeypatch):
    """Sura+aya should set aya and keep default count/subtext."""
    args = parse_args(["--sura", "2", "--aya", "5"])
    assert args.sura == 2
    assert args.aya == 5
    assert args.count == 1
    assert args.subtext is None


def test_cli_subtext_only(monkeypatch):
    """Subtext with sura/aya should be parsed."""
    args = parse_args(["--sura", "3", "--aya", "1", "--subtext", "ABC"])
    assert args.sura == 3
    assert args.aya == 1
    assert args.subtext == "ABC"
    assert args.count == 1


def test_arabic_short_table_keeps_ltr_columns(monkeypatch, capsys):
    """--arabic translates labels/rules but prints the same LTR table."""
    def run(*extra):
        monkeypatch.setattr(
            sys, "argv",
            ["tajweed-embeddings", "--riwayah", "warsh", "--sura", "1", *extra],
        )
        main()
        return capsys.readouterr().out

    en = run()
    ar = run("--arabic")
    assert "Tajweed Embeddings CLI" in en and "Index: row number" in en
    assert "Tajweed Embeddings CLI" not in ar
    assert "Index: row number" not in ar and "Jahr" not in ar
    assert "همزة وصل" in ar and "مد حركتان" in ar
    assert "الأحكام" in ar and "الفهرس" in ar
    assert "hamzat_wasl" not in ar and "madd_2" not in ar

    def layout(out):
        lines = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in out.splitlines()]
        bottom = next(ln for ln in lines if ln.startswith("╚"))
        arrows = [i for i, ch in enumerate(bottom) if ch == "╪"]
        rows = [
            ln for ln in lines
            if re.match(r"^\[\s*\d+\] ", ln) and ln.count("|") == 4
        ]
        seps = {tuple(_sep_columns(ln)) for ln in rows}
        box = [ln for ln in lines if "║" in ln or ln.startswith("╔") or ln.startswith("╚")]
        widths = {_display_width(ln) for ln in box}
        return arrows, seps, widths

    en_arrows, en_seps, en_widths = layout(en)
    ar_arrows, ar_seps, ar_widths = layout(ar)
    assert en_arrows == ar_arrows
    assert en_seps == ar_seps and len(ar_seps) == 1
    assert len(ar_widths) == 1
    assert len(en_widths) == 1


def test_arabic_long_and_list_output(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv",
        ["tajweed-embeddings", "--arabic", "--riwayah", "warsh",
         "--sura", "112", "--aya", "1", "--style", "long"],
    )
    main()
    out = capsys.readouterr().out
    assert "الحرف" in out and "الحركة" in out and "الأحكام" in out
    assert "Letter:" not in out and "Haraka:" not in out

    monkeypatch.setattr(
        sys, "argv", ["tajweed-embeddings", "--arabic", "--list-riwayat"]
    )
    main()
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 20
    assert lines[0].startswith("qalun")
    assert "نافع" in lines[0] and "كامل" in lines[0]
