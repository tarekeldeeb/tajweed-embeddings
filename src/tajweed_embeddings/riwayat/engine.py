"""Deterministic rule engine for the 19 non-Hafs riwayat (extended layout).

The engine consumes canonical effective text + build-time raw hints + profile
features and returns rule flags aligned to filtered letters, together with
haraka overrides, cross-word stop/start maps, optional faces, and metadata.
It never changes letter identity at runtime (all letter changes are
materialized at build time in packs/overlays).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tajweed_embeddings.util.normalization import normalize_superscript_alef

from .normalize import fold_skeleton

HAMZA_QAT = set("ءأإؤئ")
HAMZA_ALL = set("ءأإؤئٔ")
MADD_SEAT = set("اىٰ")
LONG_VOWELS = set("اىٰويۥۦ")
MUQATTAAT_LETTERS = set("أالمصركهيعطسحقن")
MUQATTAAT_WORD_KEYS = {
    "الم", "المص", "المر", "الر", "كهيعص", "طه", "طسم", "طس", "يس",
    "حم", "عسق", "ص", "ق", "ن",
}
MUQATTAAT_SURAHS = {
    2, 3, 7, 10, 11, 12, 13, 14, 15, 19, 20, 26, 27, 28, 29, 30, 31, 32,
    36, 38, 40, 41, 42, 43, 44, 45, 46, 50, 68,
}
IKHFA_LETTERS = set("تثجدذرزسشصضطظفقك")
IDGHAM_GHUNNAH_LETTERS = set("ينمو")
IDGHAM_NO_GHUNNAH_LETTERS = set("لر")
THROAT_LETTERS = set("ءأإؤئهعحغخ")
SUN_LETTERS = set("تثدذرزسشصضطظلن")
QALQALAH_LETTERS = set("قطبجد")

BASAALA_KEYS = ("بسم", "الله", "الرحمن", "الرحمان", "الرحيم")


def _key(text: str) -> str:
    """Lexical word-matching key: strips marks and folds orthography."""
    out: List[str] = []
    for ch in text:
        if ch in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200d":
            continue
        if ch in ("ۥ", "ۦ", "ٔ"):
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch in ("ى",):
            out.append("ا")
        elif ch in ("ئ",):
            out.append("ي")
        elif ch == "ؤ":
            out.append("و")
        elif ch in ("ء",):
            continue
        elif ch == "ة":
            out.append("ه")
        else:
            out.append(ch)
    # Collapse consecutive alifs produced by dagger alif / maqsurah seats.
    key = "".join(out)
    while "اا" in key:
        key = key.replace("اا", "ا")
    return key


def _lex_key(text: str) -> str:
    """Strict lexical key for profile word rules.

    Unlike ``_key`` (used for muqattaat/basmala/optional-face catalog
    matching), this key preserves standalone hamza ``ء`` and tāʾ marbūṭa so
    ``سواء/سوءا`` cannot fold onto ``سوى`` and ``حيلة`` cannot fold onto
    ``حيل``.  Uthmani orthography is normalized to actual letter identity:
    silent alif after U+06DF is dropped, alif-maqṣūra after a kasra is a
    yāʾ (``فِى/سِىءَ/جِىءَ``) not alif, while true alif-maqṣūra/dagger-alif
    folds to ``ا``.  Hamza-seat spelling variants are folded consistently
    (ؤ→و for Abu Jaʿfar ibdāl spellings; ئ/ٔ→ي for سيئت/سئت).
    """
    # Remove silent alif marked with U+06DF (e.g. جِا۟ىءَ, أُو۟لَٰٓئِكَ).
    cleaned: List[str] = []
    i = 0
    while i < len(text):
        if text[i] == "ا" and i + 1 < len(text) and text[i + 1] == "۟":
            i += 2
            continue
        cleaned.append(text[i])
        i += 1
    out: List[str] = []
    last_vowel: Optional[str] = None
    for ch in cleaned:
        if ch in "ًٌٍََُِّْٓ۠۟ۖۗۘۚۛۜۙـ \u200f\u200dۥۦ":
            if ch == "َ":
                last_vowel = "fatha"
            elif ch == "ُ":
                last_vowel = "damma"
            elif ch == "ِ":
                last_vowel = "kasra"
            elif ch in ("ْ", "ً", "ٌ", "ٍ"):
                last_vowel = None
            continue
        if ch in ("أ", "إ", "آ", "ٱ", "ا", "ٰ"):
            out.append("ا")
        elif ch == "ى":
            out.append("ي" if last_vowel == "kasra" else "ا")
        elif ch == "ؤ":
            out.append("و")
        elif ch in ("ئ", "ٔ"):
            out.append("ي")
        else:
            out.append(ch)
        last_vowel = None
    key = "".join(out)
    while "اا" in key:
        key = key.replace("اا", "ا")
    return key


def _key_matches(word_key: str, rule_key: str) -> bool:
    """Exact attested word/clitic matching on strict lexical keys.

    Generic suffix/substring matching is deliberately not used: only exact
    word skeletons, common conjunction/preposition prefixes (و/ف/ب/ل), and a
    small closed set of attached pronoun suffixes are accepted.  This keeps
    Ibn Dhakwan جاء/جاءت, ترى forms, and qaf-word forms while excluding
    هارون (rule هار), سواء/سوءا (rule سوى), سبلا/بلؤا (rule بلى), سترا/
    تراءت (rule ترى), and لجى/سجى (rule جاء).
    """
    if not rule_key:
        return False
    # Callers pass either raw words or precomputed keys; make this idempotent.
    wk = _lex_key(word_key)
    rk = _lex_key(rule_key)
    if not rk:
        return False
    if wk == rk:
        return True
    prefixes = "وفبل"
    suffixes = ("هم", "كم", "هما", "هن", "ها", "ه", "ك", "نا", "ني", "ي", "انا")
    candidates = [wk]
    if wk and wk[0] in prefixes:
        candidates.append(wk[1:])
    for cand in candidates:
        if cand == rk:
            return True
        if cand.startswith(rk) and cand[len(rk):] in suffixes:
            return True
    return False


@dataclass
class Token:
    idx: int
    letter: str
    raw: str
    state: Optional[str] = None
    base: Optional[str] = None
    shadda: bool = False
    word_idx: int = 0
    pos_in_word: int = 0
    pause_category: Optional[int] = None
    marks: Tuple[str, ...] = ()

    @property
    def haraka(self) -> Optional[str]:
        if self.base in ("fatha", "kasra", "damma", "sukun", "sukun_zero",
                         "fathatan", "kasratan", "dammatan", "madd"):
            return self.base
        return None

    @property
    def is_sakin(self) -> bool:
        return self.base in ("sukun", "sukun_zero") or (self.base is None and not self.shadda)

    @property
    def has_short_vowel(self) -> bool:
        return self.base in ("fatha", "kasra", "damma")

    @property
    def has_tanwin(self) -> bool:
        return self.base in ("fathatan", "kasratan", "dammatan")

    @property
    def is_moving(self) -> bool:
        if self.letter in ("ٱ",):
            return False
        if self.base in ("fatha", "kasra", "damma", "fathatan", "kasratan", "dammatan"):
            return True
        if self.base is None and self.letter in HAMZA_QAT:
            return True
        return False


@dataclass
class TokenStream:
    tokens: List[Token] = field(default_factory=list)
    words: List[List[int]] = field(default_factory=list)

    @property
    def letters(self) -> List[str]:
        return [t.letter for t in self.tokens]


def parse_canonical(
    text: str,
    letters: Sequence[str],
    char_aliases: Dict[str, str],
    diacritic_chars: Set[str],
    pause_chars: Set[str],
    marker_chars: Set[str],
    haraka_base_map: Dict[str, str],
    shadda_char: str,
    pause_char_category: Optional[Dict[str, int]] = None,
) -> TokenStream:
    """Parse canonical text mirroring TajweedEmbedder._embed_segment tokenization."""
    letters_set = set(letters)
    text = normalize_superscript_alef(text or "")
    text = text.replace("آ", "آ")
    chars = list(text)
    tokens: List[Token] = []
    words: List[List[int]] = []
    current_word: List[int] = []

    def compose(base: Optional[str], sh: bool) -> Optional[str]:
        if base in ("fatha", "kasra", "damma"):
            return base + ("_shadda" if sh else "")
        if base == "sukun":
            return "sukun_shadda" if sh else "sukun"
        if base in ("sukun_zero", "fathatan", "kasratan", "dammatan"):
            return base
        return None

    cur_token: Optional[Token] = None
    cur_marks: List[str] = []
    last_base: Optional[str] = None
    last_has_shadda = False
    state: Optional[str] = None

    def finalize_token():
        nonlocal cur_token, cur_marks, last_base, last_has_shadda, state
        if cur_token is None:
            return
        cur_token.marks = tuple(cur_marks)
        cur_token.state = state
        if state in ("fatha", "kasra", "damma", "sukun", "sukun_zero",
                     "fathatan", "kasratan", "dammatan", "madd"):
            cur_token.base = state
        elif state in ("fatha_shadda", "kasra_shadda", "damma_shadda"):
            cur_token.base = state[: -len("_shadda")]
        elif state == "sukun_shadda":
            cur_token.base = "sukun"
        else:
            cur_token.base = None
        cur_token.shadda = bool(last_has_shadda)
        tokens.append(cur_token)
        cur_token = None
        cur_marks = []
        last_base = None
        last_has_shadda = False
        state = None

    for idx_char, raw_ch in enumerate(chars):
        madd_on_letter = False
        ch = raw_ch
        if ch == "آ":
            ch = "ا"
            madd_on_letter = True
        ch = char_aliases.get(ch, ch)
        if ch in marker_chars:
            continue
        if ch not in letters_set:
            if cur_token is not None:
                if ch in diacritic_chars:
                    cur_marks.append(ch)
                    if ch == shadda_char:
                        last_has_shadda = True
                    elif haraka_base_map.get(ch) == "madd":
                        state = "madd"
                        last_base = None
                        continue
                    else:
                        last_base = haraka_base_map.get(ch, last_base)
                    state = compose(last_base, last_has_shadda)
                elif ch in pause_chars:
                    if pause_char_category:
                        cur_token.pause_category = pause_char_category.get(ch, 0)
                    cur_marks.append(ch)
                else:
                    # separator closes word and finalizes token
                    finalize_token()
                    if current_word:
                        words.append(current_word)
                        current_word = []
                    last_base = None
                    last_has_shadda = False
                    state = None
            continue
        # Letter: finalize previous token first
        finalize_token()
        next_ch = chars[idx_char + 1] if idx_char + 1 < len(chars) else None
        last_base = None
        last_has_shadda = False
        state = None
        if madd_on_letter or (next_ch and haraka_base_map.get(next_ch) == "madd"):
            state = "madd"
            last_base = "madd"
        tidx = len(tokens)
        cur_token = Token(
            idx=tidx,
            letter=ch,
            raw=raw_ch,
            word_idx=len(words),
            pos_in_word=len(current_word),
        )
        cur_marks = []
        current_word.append(tidx)

    finalize_token()
    if current_word:
        words.append(current_word)
    return TokenStream(tokens=tokens, words=words)


@dataclass
class RuleResult:
    flags: List[np.ndarray]
    haraka_overrides: Dict[int, Optional[str]] = field(default_factory=dict)
    cross_stop: Dict[int, Set[str]] = field(default_factory=dict)
    cross_start: Dict[int, Set[str]] = field(default_factory=dict)
    stop_restore_haraka: Dict[int, str] = field(default_factory=dict)
    start_restore_haraka: Dict[int, str] = field(default_factory=dict)
    optional_faces: Dict[int, List[dict]] = field(default_factory=dict)
    rule_metadata: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    letter_identity: List[str] = field(default_factory=list)
    next_cross_start: Set[str] = field(default_factory=set)
    next_haraka_overrides: Dict[int, Optional[str]] = field(default_factory=dict)


class RiwayahRuleEngine:
    """Profile-driven rule engine for extended-layout riwayat."""

    def __init__(
        self,
        profile: dict,
        layout,
        letters: Sequence[str],
        haraka_helper,
        sifat_data: dict,
        isti_la_letters: set,
    ):
        self.profile = profile
        self.layout = layout
        self.letters = list(letters)
        self.haraka_helper = haraka_helper
        self.sifat_data = sifat_data
        self.isti_la_letters = isti_la_letters
        self.rule_names = list(layout.rule_names)
        self.R = {name: i for i, name in enumerate(self.rule_names)}
        self.n_rules = layout.n_rules
        self.features = profile.get("features", {})
        self.rid = profile.get("id", "")

    # ------------------------------------------------------------------
    def _parse_context_text(self, text: Optional[str]) -> TokenStream:
        if not text:
            return TokenStream()
        return parse_canonical(
            text,
            self.letters,
            {"ۨ": "ن", "ۧ": "ۦ", "ۭ": "ۢ"},
            self.haraka_helper.diacritic_chars,
            set("ۖۗۘۚۛۜۙ"),
            set("۪ۣۢ۬۫"),
            self.haraka_helper.haraka_base_map,
            self.haraka_helper.shadda_char,
            None,
        )

    @staticmethod
    def _add_cross(mapping: Dict[int, Set[str]], idx: int, rule: str) -> None:
        mapping.setdefault(int(idx), set()).add(rule)

    def _add_face(self, faces: Dict[int, List[dict]], idx: int, entry: dict) -> None:
        lst = faces.setdefault(int(idx), [])
        # Only rule names in this layout are valid face flags; strip unknown
        # labels (e.g. old raw small_seen markers) and keep them as metadata.
        clean_faces = []
        for face in entry.get("faces", []) or []:
            nf = dict(face)
            raw_flags = nf.get("flags") or {}
            clean_flags = {}
            for k, v in raw_flags.items():
                if k in self.R:
                    clean_flags[k] = v
                else:
                    meta = dict(nf.get("metadata") or {})
                    meta.setdefault(k, v)
                    nf["metadata"] = meta
            nf["flags"] = clean_flags
            clean_faces.append(nf)
        entry = dict(entry)
        entry["faces"] = clean_faces
        # dedupe by serialized identity
        key = (entry.get("rule"), entry.get("default_face"), entry.get("source"))
        for e in lst:
            if (e.get("rule"), e.get("default_face"), e.get("source")) == key and e.get("faces") == entry.get("faces"):
                return
        lst.append(entry)

    def _word_key(self, stream: TokenStream, w: int) -> str:
        return _key("".join(stream.tokens[i].letter for i in stream.words[w]))

    def _word_text_letters(self, stream: TokenStream, w: int) -> List[Token]:
        return [stream.tokens[i] for i in stream.words[w]]

    def _find_carrier(self, stream: TokenStream, w: int) -> Optional[int]:
        for ti in stream.words[w]:
            t = stream.tokens[ti]
            if t.letter in ("ا", "ى", "ٰ"):
                return ti
        # Warsh/Susi final long-ā written with yāʾ (e.g. وتري، واليْ)
        for ti in reversed(stream.words[w]):
            t = stream.tokens[ti]
            if (
                t.letter == "ي"
                and t.pos_in_word == len(stream.words[w]) - 1
                and not t.shadda
                and t.base not in ("fatha", "kasra", "damma", "fathatan", "kasratan", "dammatan")
                and ti > 0
                and stream.tokens[ti - 1].word_idx == t.word_idx
                and stream.tokens[ti - 1].base in ("fatha", "fathatan", "fatha_shadda")
            ):
                return ti
        return None

    def _next_token_after_word(self, stream: TokenStream, w: int, next_ctx: TokenStream) -> Optional[Token]:
        if w + 1 < len(stream.words):
            return stream.tokens[stream.words[w + 1][0]]
        if next_ctx.tokens:
            return next_ctx.tokens[0]
        return None

    def _prev_token_before_word(self, stream: TokenStream, w: int, prev_ctx: TokenStream) -> Optional[Token]:
        if w > 0:
            return stream.tokens[stream.words[w - 1][-1]]
        if prev_ctx.tokens:
            return prev_ctx.tokens[-1]
        return None

    # ------------------------------------------------------------------
    def apply(
        self,
        sura: int,
        ayah: int,
        text: str,
        hints: Optional[dict] = None,
        context: Optional[dict] = None,
        *,
        is_overlay: bool = False,
        overlay_rule_ops: Optional[List[dict]] = None,
        overlay_optional_faces: Optional[List[dict]] = None,
        hafs_ayahs: Optional[Sequence[int]] = None,
    ) -> RuleResult:
        hints = hints or {}
        context = context or {}
        stream = parse_canonical(
            text,
            self.letters,
            {"ۨ": "ن", "ۧ": "ۦ", "ۭ": "ۢ"},
            self.haraka_helper.diacritic_chars,
            set("ۖۗۘۚۛۜۙ"),
            set("۪ۣۢ۬۫"),
            self.haraka_helper.haraka_base_map,
            self.haraka_helper.shadda_char,
            None,
        )
        prev_ctx = self._parse_context_text(context.get("prev_text"))
        next_ctx = self._parse_context_text(context.get("next_text"))
        next_ctx_ids = {id(t) for t in next_ctx.tokens}

        def add_cross_target(nxt: Token, rule: str) -> None:
            if id(nxt) in next_ctx_ids:
                next_cross_start.add(rule)
            else:
                self._add_cross(cross_start, nxt.idx, rule)

        def is_next_ctx(nxt: Token) -> bool:
            return id(nxt) in next_ctx_ids

        tokens = stream.tokens
        words = stream.words
        n = len(tokens)
        flags: List[np.ndarray] = [np.zeros(self.n_rules, dtype=float) for _ in range(n)]
        haraka_overrides: Dict[int, Optional[str]] = {}
        cross_stop: Dict[int, Set[str]] = {}
        cross_start: Dict[int, Set[str]] = {}
        stop_restore_haraka: Dict[int, str] = {}
        start_restore_haraka: Dict[int, str] = {}
        next_cross_start: Set[str] = set()
        next_haraka_overrides: Dict[int, Optional[str]] = {}
        optional_faces: Dict[int, List[dict]] = {}
        rule_metadata: Dict[int, Dict[str, Any]] = {}

        # Warsh/Qalun raw orthography (and some overlay base texts) places
        # fathatan on the silent seat alif/yāʾ (هُدىً, عِوَجاً).  Canonical
        # Arabic puts the tanwīn on the preceding consonant (هُدًى, عِوَجًا).
        # Move the source vowel to the consonant and silence the seat so the
        # tanwīn rules, madd classification and stop behavior target the
        # pronounced letter rather than the orthographic seat.
        for ti, t in enumerate(tokens):
            if ti == 0:
                continue
            if t.letter in ("ا", "ى") and t.base == "fathatan":
                prev = tokens[ti - 1]
                if prev.word_idx == t.word_idx and prev.letter not in ("ا", "ى", "ٰ", "ۥ", "ۦ"):
                    prev.base = "fathatan"
                    prev.state = "fathatan"
                    t.base = None
                    t.state = None
                    t.marks = tuple(m for m in t.marks if m != "\u064b")
                    haraka_overrides[prev.idx] = "fathatan"
                    haraka_overrides[t.idx] = None

        def set_flag(ti: int, rule: str, value: float = 1.0) -> None:
            if 0 <= ti < n and rule in self.R:
                flags[ti][self.R[rule]] = value

        def set_meta(ti: int, key: str, value: Any) -> None:
            if 0 <= ti < n:
                rule_metadata.setdefault(ti, {})[key] = value

        def clear_flag(ti: int, rule: str) -> None:
            if 0 <= ti < n and rule in self.R:
                flags[ti][self.R[rule]] = 0.0

        def flag_is(ti: int, rule: str) -> bool:
            return 0 <= ti < n and rule in self.R and flags[ti][self.R[rule]] > 0

        def word_key(w: int) -> str:
            return "".join(tokens[i].letter for i in words[w])

        def word_lex_text(w: int) -> str:
            return "".join(
                tokens[i].letter + "".join(tokens[i].marks) for i in words[w]
            )

        wkeys = [_key(word_key(w)) for w in range(len(words))]
        lexkeys = [_lex_key(word_lex_text(w)) for w in range(len(words))]

        # --------------------------------------------------------------
        # 1-2. Apply build-time raw hints
        # --------------------------------------------------------------
        handled_two_hamza_carriers: Set[int] = set()
        # two_hamza hints first (so hamza_ibdal doesn't duplicate madd_2 on madd_6 carrier)
        two_hamza_hints = hints.get("two_hamza", [])
        for h in two_hamza_hints:
            first = h.get("first")
            second = h.get("second")
            face = h.get("face")
            carrier = h.get("carrier")
            if face == "ibdal_single":
                if carrier is not None and 0 <= int(carrier) < n:
                    c = int(carrier)
                    set_flag(c, "hamza_ibdal")
                    set_flag(c, "madd_6")
                    set_meta(c, "two_hamza_face", "ibdal_single")
                    set_meta(c, "carrier", True)
                    handled_two_hamza_carriers.add(c)
                    if first is not None and 0 <= int(first) < n:
                        set_meta(int(first), "two_hamza_face", "ibdal_single")
                        # optional tashil face
                        self._add_face(optional_faces, c, {
                            "rule": "two_hamza",
                            "faces": [
                                {"name": "ibdal_single", "madd": 6,
                                 "flags": {"hamza_ibdal": 1, "madd_6": 1}},
                                {"name": "tashil", "madd": 0, "flags": {"tas_heel": 1}},
                            ],
                            "default_face": "ibdal_single",
                            "confidence": "high",
                            "source": "Q1 raw + QD1 (base ibdal; optional tashil)",
                        })
            else:
                if second is not None and 0 <= int(second) < n:
                    s = int(second)
                    if face == "tashil":
                        set_flag(s, "tas_heel")
                        if h.get("idkhal"):
                            set_flag(s, "idkhal")
                            set_meta(s, "idkhal_count", 2)
                        set_meta(s, "two_hamza_face", "tashil")
                    elif face == "tahqiq":
                        set_meta(s, "two_hamza_face", "tahqiq")
        # hamza_ibdal hints
        ibdal_hint_kinds: Dict[int, str] = {}
        for h in hints.get("hamza_ibdal", []):
            li = int(h["letter"])
            if not (0 <= li < n):
                continue
            kind = h.get("kind", "sakin")
            ibdal_hint_kinds[li] = kind
            set_flag(li, "hamza_ibdal")
            set_meta(li, "ibdal_kind", kind)
            if kind == "sakin":
                haraka_overrides[li] = "madd"
                if li in handled_two_hamza_carriers:
                    # do not add madd_2 on madd_6 carrier
                    pass
                else:
                    set_flag(li, "madd_2")
        # taqlil/imala hints
        taqlil_to_imala = {
            _lex_key(x)
            for x in (self.features.get("imala", {}).get("taqlil_as_imala_words", []) or [])
            if x
        }
        for kind, rule in (("taqlil", "taqlil"), ("imala", "imala")):
            for idx in hints.get(kind, []):
                ii = int(idx)
                if not (0 <= ii < n):
                    continue
                eff_rule = rule
                if rule == "taqlil" and taqlil_to_imala:
                    wk_h = lexkeys[tokens[ii].word_idx] if words else ""
                    if any(_key_matches(wk_h, k) for k in taqlil_to_imala):
                        eff_rule = "imala"
                set_flag(ii, eff_rule)
                set_meta(ii, "imala_kind", "sughra" if eff_rule == "taqlil" else "kubra")
                set_meta(ii, "carrier", True)
                if eff_rule == "imala":
                    wk = wkeys[tokens[ii].word_idx] if words else ""
                    if (sura, ayah) in ((11, 41), (67, 3)) or wk in ("مجراها", "ترى"):
                        set_meta(ii, "r_imala", True)
        # naql hints
        for h in hints.get("naql", []):
            acc = int(h["acceptor"])
            ham = int(h["hamza"])
            haraka = h.get("haraka", "fatha")
            state_name = {"fatha": "fatha", "kasra": "kasra", "damma": "damma"}.get(haraka, "fatha")
            if 0 <= acc < n:
                set_flag(acc, "naql")
                haraka_overrides[acc] = state_name
                self._add_cross(cross_stop, acc, "naql")
                stop_restore_haraka[acc] = "sukun"
            if 0 <= ham < n:
                set_flag(ham, "naql")
                set_flag(ham, "silent")
                haraka_overrides[ham] = None
                self._add_cross(cross_start, ham, "naql")
                self._add_cross(cross_start, ham, "silent")
                start_restore_haraka[ham] = state_name
        # ishmam hints (if any future full pack marker hints)
        for h in hints.get("ishmam", []):
            li = int(h["letter"])
            if 0 <= li < n:
                set_flag(li, "ishmam")
                if h.get("kind"):
                    set_meta(li, "ishmam_kind", h["kind"])
        # small_seen hints (letter already س)
        for h in hints.get("small_seen", []):
            li = int(h)
            if not isinstance(li, int):
                li = int(h.get("letter", -1)) if isinstance(h, dict) else -1
            if 0 <= li < n:
                set_meta(li, "small_seen", True)
        # idgham_kabeer restore hints map
        restore_hints: Dict[int, str] = {}
        for h in hints.get("idgham_kabeer_restore", []):
            restore_hints[int(h["letter"])] = h.get("haraka", "fatha")

        # --------------------------------------------------------------
        # 3. Two-hamza policy (canonical pattern detection + profile)
        # --------------------------------------------------------------
        two_feat = self.features.get("two_hamza", {})
        policy = two_feat.get("policy", "tahqiq")
        ayah_overrides = {}
        for ov in two_feat.get("ayah_overrides", []):
            ayah_overrides[str(ov.get("ayah"))] = ov.get("face")
        override_face = ayah_overrides.get(f"{sura}:{ayah}")
        effective_policy = policy
        if override_face:
            effective_policy = override_face
        for w in range(len(words)):
            wtoks = self._word_text_letters(stream, w)
            if len(wtoks) < 2:
                continue
            l0, l1 = wtoks[0], wtoks[1]
            is_pattern = (
                (l0.letter == "ء" and l0.base == "fatha" and l1.letter in ("أ", "إ", "ؤ", "ئ"))
                or (l0.letter == "أ" and l0.base == "fatha" and l1.letter in ("ء", "ئ", "ؤ"))
            )
            if not is_pattern:
                continue
            # skip if hint already applied to this second token
            s_idx = l1.idx
            if flag_is(s_idx, "tas_heel") or flag_is(s_idx, "idkhal") or flag_is(s_idx, "hamza_ibdal"):
                continue
            # exceptions (word-key based)
            exceptions = two_feat.get("exceptions", []) or []
            exc_keys = {_key(x) for x in exceptions if isinstance(x, str)}
            wk = wkeys[w]
            if any(k and k in wk for k in exc_keys):
                continue
            if effective_policy in ("tashil_idkhal",):
                set_flag(s_idx, "tas_heel")
                set_flag(s_idx, "idkhal")
                set_meta(s_idx, "idkhal_count", 2)
                set_meta(s_idx, "two_hamza_face", "tashil")
            elif effective_policy in ("tashil_no_idkhal", "tashil"):
                set_flag(s_idx, "tas_heel")
                set_meta(s_idx, "two_hamza_face", "tashil")
            elif effective_policy == "tashil_idkhal_except":
                set_flag(s_idx, "tas_heel")
                set_meta(s_idx, "two_hamza_face", "tashil")
            elif effective_policy == "hisham_two_faces":
                # base face: taḥqīq + idkhāl
                set_flag(s_idx, "idkhal")
                set_meta(s_idx, "idkhal_count", 2)
                set_meta(s_idx, "two_hamza_face", "tahqiq")
                self._add_face(optional_faces, s_idx, {
                    "rule": "two_hamza",
                    "faces": [
                        {"name": "tahqiq_idkhal", "madd": 0,
                         "flags": {"idkhal": 1}},
                        {"name": "tashil_idkhal", "madd": 0,
                         "flags": {"tas_heel": 1, "idkhal": 1}},
                    ],
                    "default_face": "tahqiq_idkhal",
                    "confidence": "medium",
                    "source": "Q2 2:6; research §2.3.2",
                })
            elif effective_policy in ("warsh_ibdal_base",):
                # Canonical ءَأ pattern without an ibdal hint: tashil face
                set_flag(s_idx, "tas_heel")
                set_meta(s_idx, "two_hamza_face", "tashil")
        # Two-word hamza ibdal at 2:13 (metadata flag on و)
        if sura == 2 and ayah == 13 and self.features.get("two_hamza", {}).get("two_word") == "ibdal_waw":
            for w in range(len(words)):
                wk = wkeys[w]
                if wk.startswith("ولا"):
                    t0 = tokens[words[w][0]]
                    if t0.letter == "و":
                        if not flag_is(t0.idx, "hamza_ibdal"):
                            set_flag(t0.idx, "hamza_ibdal")
                        set_meta(t0.idx, "two_word_hamza", "ibdal_waw")

        # --------------------------------------------------------------
        # Muqattaat detection (needed for madd_6, sakt, imala)
        # --------------------------------------------------------------
        muqattaat_tokens: List[int] = []
        if sura in MUQATTAAT_SURAHS and (ayah == 1 or (sura == 42 and ayah == 2)):
            w0 = 0
            # skip leading basmala prefix in Hafs base overlays
            basmala_set = set(BASAALA_KEYS)
            if len(words) >= 5 and all(wkeys[k] in basmala_set for k in range(4)):
                w0 = 4
            k = w0
            while k < len(words):
                wtoks = self._word_text_letters(stream, k)
                if not wtoks or len(wtoks) > 5:
                    break
                # Shape key: fold initial hamza/alif so Qalun/Warsh ألم matches
                # the classical muqattaat inventory; ordinary words such as
                # ما are not in MUQATTAAT_WORD_KEYS and stop the scan.
                shape = _key("".join(t.letter for t in wtoks))
                if shape not in MUQATTAAT_WORD_KEYS:
                    break
                if not all(t.letter in MUQATTAAT_LETTERS for t in wtoks):
                    break
                if sura == 42:
                    if k == w0:
                        if shape not in ("حم", "عسق"):
                            break
                    elif k == w0 + 1:
                        if not (wkeys[w0] == "حم" and shape == "عسق"):
                            break
                    else:
                        break
                elif k > w0:
                    # Only sura 42 has two muqattaat words (حم عسق); all other
                    # surahs have a single opening word.
                    break
                muqattaat_tokens.extend(t.idx for t in wtoks)
                k += 1
        muqattaat_set = set(muqattaat_tokens)

        # --------------------------------------------------------------
        # 4. Madd classification
        # --------------------------------------------------------------
        # higher class per token
        madd_class: Dict[int, Set[str]] = {}

        def add_madd(ti: int, rule: str) -> None:
            if 0 <= ti < n:
                madd_class.setdefault(ti, set()).add(rule)

        # muqattaat madd_6 (all non-Hafs)
        for ti in muqattaat_set:
            add_madd(ti, "madd_6")
        # lam/sukun lāzim: madd carrier followed by shadda within same word
        for ti in range(n):
            t = tokens[ti]
            if t.has_short_vowel or t.shadda:
                continue
            is_carrier = False
            if t.letter in ("ا", "ى", "ٰ"):
                is_carrier = t.state == "madd" or t.base is None
            elif t.letter in ("و", "ي") and ti > 0 and tokens[ti - 1].word_idx == t.word_idx:
                prev = tokens[ti - 1]
                if t.state == "madd":
                    is_carrier = True
                elif t.base is None and prev.base == ("damma" if t.letter == "و" else "kasra"):
                    is_carrier = True
            if is_carrier and ti + 1 < n and tokens[ti + 1].word_idx == t.word_idx and tokens[ti + 1].shadda:
                add_madd(ti, "madd_6")
        # already handled two-hamza ibdal carrier madd_6
        for c in handled_two_hamza_carriers:
            add_madd(c, "madd_6")

        def _is_carrier_token(ti: int) -> bool:
            t = tokens[ti]
            if t.letter in ("ا", "ى", "ٰ"):
                if t.state == "madd":
                    return True
                if t.has_short_vowel:
                    return False
                if t.shadda:
                    return False
                # Diphthong/consonantal alif-maqsurah with sukun (e.g. شىء)
                # is not a long-ā carrier (mirrors the yāʾ branch).
                if t.letter == "ى" and t.base in ("sukun", "sukun_zero"):
                    return False
                # silent seat after fathatan is not a wasl carrier
                if ti > 0 and tokens[ti - 1].base == "fathatan" and t.letter in ("ا", "ى"):
                    return False
                return True
            if t.letter in ("و", "ي"):
                if t.state == "madd":
                    return True
                # Warsh/Susi final long-ā carrier written with yāʾ (وتري، واليْ):
                # word-final yāʾ after fatḥa, represented bare or with sukūn.
                if t.letter == "ي" and not t.shadda and t.base not in (
                    "fatha", "kasra", "damma", "fathatan", "kasratan", "dammatan"
                ):
                    is_word_final = t.pos_in_word == len(words[t.word_idx]) - 1
                    if is_word_final and ti > 0:
                        prev = tokens[ti - 1]
                        if prev.word_idx == t.word_idx and (
                            prev.base in ("fatha", "fathatan") or prev.state == "fatha_shadda"
                        ):
                            return True
                if t.base == "sukun" or t.base == "sukun_zero":
                    return False
                if t.has_short_vowel or t.shadda:
                    return False
                if ti > 0:
                    prev = tokens[ti - 1]
                    if t.letter == "و" and prev.base == "damma":
                        return True
                    if t.letter == "ي" and prev.base == "kasra":
                        return True
                return False
            if t.letter in ("ۥ", "ۦ"):
                if t.state == "madd":
                    return True
                if t.has_short_vowel or t.shadda:
                    return False
                if ti > 0 and tokens[ti - 1].letter in ("ه", "م"):
                    return True
                return True
            return False

        # Compute carrier classes
        for ti in range(n):
            t = tokens[ti]
            if not _is_carrier_token(ti):
                continue
            if ti in madd_class and "madd_6" in madd_class[ti]:
                continue
            # muttasil: next token same word is hamza qat'
            nxt_same = tokens[ti + 1] if ti + 1 < n and tokens[ti + 1].word_idx == t.word_idx else None
            if nxt_same is not None and nxt_same.letter in HAMZA_QAT:
                add_madd(ti, "madd_muttasil")
                continue
            # munfasil: word-final carrier followed by next word/ayah starting hamza qat'
            is_word_final = t.pos_in_word == len(words[t.word_idx]) - 1
            if is_word_final:
                w = t.word_idx
                nxt = self._next_token_after_word(stream, w, next_ctx)
                if nxt is not None and nxt.letter in HAMZA_QAT:
                    add_madd(ti, "madd_munfasil")
                    continue
            # badal (Warsh only)
            badal_feat = self.features.get("badal", {})
            if badal_feat.get("enabled") and ti > 0:
                prev = tokens[ti - 1]
                if prev.letter in HAMZA_QAT and prev.word_idx == t.word_idx:
                    # exception: preceded by ṣaḥīḥ sākin in word (hamza preceded by sakin)
                    skip = False
                    if ti >= 2:
                        pp = tokens[ti - 2]
                        if pp.word_idx == t.word_idx and pp.is_sakin and pp.letter not in LONG_VOWELS:
                            skip = True
                    wk = wkeys[t.word_idx]
                    exc_keys = {_key(x) for x in badal_feat.get("exceptions", [])}
                    if any(k and (k in wk or wk in k) for k in exc_keys):
                        skip = True
                    if wk.startswith("القرا") or wk.startswith("يؤاخذ"):
                        skip = True
                    if not skip:
                        add_madd(ti, "madd_badal")
                        add_madd(ti, "madd_2")
                        continue
            # natural madd_2
            add_madd(ti, "madd_2")

        # Apply madd classes with priority
        for ti, classes in madd_class.items():
            if "madd_6" in classes:
                set_flag(ti, "madd_6")
            elif "madd_muttasil" in classes:
                set_flag(ti, "madd_muttasil")
            elif "madd_munfasil" in classes:
                set_flag(ti, "madd_munfasil")
                self._add_cross(cross_stop, ti, "madd_munfasil")
            elif "madd_badal" in classes:
                set_flag(ti, "madd_badal")
                set_flag(ti, "madd_2")
            elif "madd_2" in classes:
                # do not double-add if hamza_ibdal hint already did
                if not flag_is(ti, "madd_2"):
                    set_flag(ti, "madd_2")

        # Muqattaat profile imala/taqlil table (profile/overlays; raw hints win)
        muq = self.features.get("imala", {}).get("muqattaat", {}) or {}
        muq_entry = muq.get(f"{sura}:{ayah}")
        if muq_entry and muqattaat_tokens:
            for kind in ("imala", "taqlil"):
                glyphs = muq_entry.get(kind, [])
                if glyphs:
                    for ti in muqattaat_tokens:
                        if tokens[ti].letter in glyphs and not (
                            flag_is(ti, "imala") or flag_is(ti, "taqlil")
                        ):
                            set_flag(ti, kind)
                            set_meta(ti, "imala_kind", "kubra" if kind == "imala" else "sughra")
                            set_meta(ti, "carrier", True)

        # Profile lexical imala/taqlil rules
        imala_feat = self.features.get("imala", {})
        if imala_feat.get("enabled"):
            word_rules = imala_feat.get("word_rules", []) or []
            taqlil_rules = imala_feat.get("taqlil_word_rules", []) or []
            for w in range(len(words)):
                wk = wkeys[w]
                carrier = self._find_carrier(stream, w)
                if carrier is None:
                    continue
                for rule in word_rules:
                    rword = rule.get("word", "") if isinstance(rule, dict) else rule
                    kind = rule.get("kind", "imala") if isinstance(rule, dict) else "imala"
                    optional = bool(rule.get("optional", False)) if isinstance(rule, dict) else False
                    if optional:
                        continue
                    if _key_matches(lexkeys[w], rword):
                        rkey = _lex_key(rword)
                        if rkey.endswith("ر") or rkey.endswith("هار"):
                            wt = self._word_text_letters(stream, w)
                            if wt and wt[-1].letter == "ر" and wt[-1].base not in ("kasra", "kasratan"):
                                continue
                        if not (flag_is(carrier, "imala") or flag_is(carrier, "taqlil")):
                            set_flag(carrier, kind)
                            set_meta(carrier, "imala_kind", "kubra" if kind == "imala" else "sughra")
                            set_meta(carrier, "carrier", True)
                            if kind == "imala" and ((sura, ayah) in ((11, 41), (67, 3)) or wk in ("مجراها", "ترى")):
                                set_meta(carrier, "r_imala", True)
                for rword in taqlil_rules:
                    if _key_matches(lexkeys[w], rword):
                        if not (flag_is(carrier, "imala") or flag_is(carrier, "taqlil")):
                            set_flag(carrier, "taqlil")
                            set_meta(carrier, "imala_kind", "sughra")
                            set_meta(carrier, "carrier", True)
            # Duri Kisai final-kasra raa rule: alif/ى before final kasra raa
            if imala_feat.get("final_kasra_ra"):
                for w in range(len(words)):
                    wtoks = self._word_text_letters(stream, w)
                    if not wtoks:
                        continue
                    for k in range(len(wtoks) - 1):
                        t = wtoks[k]
                        if t.letter not in ("ا", "ى", "ٰ"):
                            continue
                        r_pos = None
                        for j in range(k + 1, len(wtoks)):
                            if wtoks[j].letter == "ر":
                                r_pos = j
                                break
                        if r_pos is None:
                            continue
                        r = wtoks[r_pos]
                        if r.base not in ("kasra", "kasratan"):
                            continue
                        # rāʾ must be final or followed only by a plural/pronoun suffix
                        tail = "".join(tok.letter for tok in wtoks[r_pos + 1 :])
                        if tail and any(c not in "ينهاتكم" for c in tail):
                            continue
                        if not (flag_is(t.idx, "imala") or flag_is(t.idx, "taqlil")):
                            set_flag(t.idx, "imala")
                            set_meta(t.idx, "imala_kind", "kubra")
                            set_meta(t.idx, "carrier", True)
        # Dynamic optional faces for Warsh 17:72 / Susi 11:41 conflict
        if self.rid == "warsh" and (sura, ayah) == (17, 72):
            for ti in range(n):
                if flag_is(ti, "taqlil"):
                    self._add_face(optional_faces, ti, {
                        "rule": "taqlil",
                        "faces": [
                            {"name": "taqlil", "flags": {"taqlil": 1},
                             "metadata": {"imala_kind": "sughra"}},
                            {"name": "fath", "flags": {}},
                        ],
                        "default_face": "taqlil", "confidence": "high",
                        "source": "Q2 17:72 (two faces)",
                    })
        if self.rid == "susi" and (sura, ayah) == (11, 41):
            for ti in range(n):
                if flag_is(ti, "taqlil"):
                    self._add_face(optional_faces, ti, {
                        "rule": "taqlil",
                        "faces": [
                            {"name": "taqlil", "flags": {"taqlil": 1},
                             "metadata": {"imala_kind": "sughra"}},
                            {"name": "imala", "flags": {"imala": 1},
                             "metadata": {"imala_kind": "kubra"}},
                        ],
                        "default_face": "taqlil", "confidence": "medium",
                        "source": "Q1 raw 065C vs Q2 imala conflict",
                    })
        if self.rid == "qunbul":
            def _small_seen_word_text(w: int, replace_ti: int, letter: str) -> str:
                parts: List[str] = []
                for wti in words[w]:
                    tok = tokens[wti]
                    marks = "".join(
                        m for m in tok.marks if m not in set("ۖۗۘۚۛۜۙ")
                    )
                    ch = letter if wti == replace_ti else tok.letter
                    parts.append(ch + marks)
                return "".join(parts)

            for ti in range(n):
                if flag_is(ti, "small_seen") or rule_metadata.get(ti, {}).get("small_seen"):
                    w = tokens[ti].word_idx
                    self._add_face(optional_faces, ti, {
                        "rule": "small_seen",
                        "faces": [
                            {"name": "sin", "flags": {},
                             "text": _small_seen_word_text(w, ti, "س"),
                             "metadata": {"letter_variant": "sin"}},
                            {"name": "sad", "flags": {},
                             "text": _small_seen_word_text(w, ti, "ص"),
                             "metadata": {"letter_variant": "sad"}},
                        ],
                        "default_face": "sin", "confidence": "medium",
                        "source": "Q1 raw small seen; QD1 khulf",
                    })

        # Warsh muqattaat / hints raw already handled; Qalun etc.

        # --------------------------------------------------------------
        # 5. Nūn/mīm sākinah + tanwīn core, ghunnah, qalqalah,...
        # --------------------------------------------------------------
        idgham_feat = self.features.get("idgham", {})
        khalaf_no_ghunnah = bool(idgham_feat.get("nun_waw_ya_no_ghunnah"))
        abu_jafar_kha_gha = bool(idgham_feat.get("ikhfa_ghayn_kha"))
        ikhfa_exceptions = idgham_feat.get("ikhfa_ghayn_kha_exceptions", []) or []
        exc_ayahs = {str(e.get("ayah")) for e in ikhfa_exceptions if isinstance(e, dict)}

        def _next_pronounced(ti: int) -> Optional[Token]:
            # next token skipping silent tanwin seat alif/ى at end of word
            j = ti + 1
            while j < n:
                tj = tokens[j]
                if (
                    tj.word_idx == tokens[ti].word_idx
                    and tj.letter in ("ا", "ى")
                    and tj.base is None
                    and tokens[ti].base == "fathatan"
                ):
                    j += 1
                    continue
                break
            if j < n:
                return tokens[j]
            w = tokens[ti].word_idx
            return self._next_token_after_word(stream, w, next_ctx)

        for ti, t in enumerate(tokens):
            # ghunnah for shadda nūn/mīm
            if t.letter in ("ن", "م") and t.shadda:
                # look at next letter after this letter
                nxt = tokens[ti + 1] if ti + 1 < n and tokens[ti + 1].word_idx == t.word_idx else None
                if nxt is not None and nxt.letter in set("صضطقظ"):
                    set_flag(ti, "ghunnah_tafkheem")
                else:
                    set_flag(ti, "ghunnah")
            # qalqalah
            if t.letter in QALQALAH_LETTERS and t.base in ("sukun", "sukun_zero"):
                set_flag(ti, "qalqalah")
            # hamzat wasl
            if t.letter == "ٱ":
                set_flag(ti, "hamzat_wasl")
            # lam shamsiyyah
            if (
                t.letter == "ل"
                and ti > 0
                and tokens[ti - 1].letter == "ٱ"
                and tokens[ti - 1].word_idx == t.word_idx
            ):
                nxt = tokens[ti + 1] if ti + 1 < n and tokens[ti + 1].word_idx == t.word_idx else None
                if nxt is not None and nxt.shadda and nxt.letter in SUN_LETTERS:
                    set_flag(ti, "lam_shamsiyyah")
            # silent: alif/ى/final long-vowel ya/dagger alif before hamzat wasl
            if t.letter in ("ا", "ى", "ي", "ٰ"):
                nxt_silent = tokens[ti + 1] if ti + 1 < n else None
                if nxt_silent is None and t.pos_in_word == len(words[t.word_idx]) - 1:
                    nxt_silent = self._next_token_after_word(stream, t.word_idx, next_ctx)
                if t.base is None and nxt_silent is not None and nxt_silent.letter == "ٱ":
                    set_flag(ti, "silent")
                if t.letter in ("ا", "ى") and t.base is None and ti > 0 and tokens[ti - 1].base == "fathatan":
                    # seat alif of fathatan
                    set_flag(ti, "silent")
        def _add_shadda(tok: Token) -> None:
            if tok.shadda:
                return
            base = tok.base
            state = None
            if base in ("fatha", "kasra", "damma"):
                state = base + "_shadda"
            elif base == "sukun":
                state = "sukun_shadda"
            elif base is None:
                # bare target: keep zero? add fatha_shadda? Use original canonical target
                # target letters in idgham usually have a vowel; leave unchanged if unknown
                return
            else:
                # tanwin etc: use base without shadda state (embedder compose ignores)
                return
            if is_next_ctx(tok):
                next_haraka_overrides[tok.idx] = state
            else:
                haraka_overrides[tok.idx] = state

        # nūn/mīm/tanwin core
        for ti, t in enumerate(tokens):
            source_kind = None
            if t.letter == "م" and t.base in ("sukun", "sukun_zero", None) and not t.shadda:
                source_kind = "mim"
            elif t.letter == "ن" and t.base in ("sukun", "sukun_zero", None) and not t.shadda:
                source_kind = "nun"
            elif t.has_tanwin:
                source_kind = "tanwin"
            if source_kind is None:
                continue
            nxt = _next_pronounced(ti)
            if nxt is None:
                continue
            nl = nxt.letter
            cross_word = (nxt.word_idx != t.word_idx) or is_next_ctx(nxt)
            if cross_word and (
                t.base in ("sukun", "sukun_zero") or t.base is None
            ):
                stop_restore_haraka[ti] = "sukun"
            if source_kind == "mim":
                if nl == "ب":
                    set_flag(ti, "ikhfa_shafawi")
                    set_meta(ti, "ikhfa_target", nl)
                    if cross_word:
                        self._add_cross(cross_stop, ti, "ikhfa_shafawi")
                        add_cross_target(nxt, "ikhfa_shafawi")
                elif nl == "م":
                    set_flag(ti, "idghaam_shafawi")
                    set_meta(ti, "idgham_target", nl)
                    if cross_word:
                        self._add_cross(cross_stop, ti, "idghaam_shafawi")
                        add_cross_target(nxt, "idghaam_shafawi")
                    _add_shadda(nxt)
                continue
            # nūn sākinah / tanwin
            if nl == "ب":
                set_flag(ti, "iqlab")
                set_meta(ti, "ikhfa_target", nl)
                if cross_word:
                    self._add_cross(cross_stop, ti, "iqlab")
                    add_cross_target(nxt, "iqlab")
            elif nl in IDGHAM_GHUNNAH_LETTERS:
                if khalaf_no_ghunnah and nl in ("و", "ي"):
                    set_flag(ti, "idghaam_no_ghunnah")
                    set_meta(ti, "idgham_target", nl)
                    rule = "idghaam_no_ghunnah"
                else:
                    set_flag(ti, "idghaam_ghunnah")
                    set_meta(ti, "idgham_target", nl)
                    rule = "idghaam_ghunnah"
                if cross_word:
                    self._add_cross(cross_stop, ti, rule)
                    add_cross_target(nxt, rule)
                _add_shadda(nxt)
            elif nl in IDGHAM_NO_GHUNNAH_LETTERS:
                set_flag(ti, "idghaam_no_ghunnah")
                set_meta(ti, "idgham_target", nl)
                if cross_word:
                    self._add_cross(cross_stop, ti, "idghaam_no_ghunnah")
                    add_cross_target(nxt, "idghaam_no_ghunnah")
                _add_shadda(nxt)
            elif nl in IKHFA_LETTERS:
                set_flag(ti, "ikhfa")
                set_meta(ti, "ikhfa_target", nl)
                if cross_word:
                    self._add_cross(cross_stop, ti, "ikhfa")
                    add_cross_target(nxt, "ikhfa")
            elif nl in THROAT_LETTERS:
                if abu_jafar_kha_gha and nl in ("غ", "خ") and f"{sura}:{ayah}" not in exc_ayahs:
                    set_flag(ti, "ikhfa")
                    set_meta(ti, "ikhfa_target", nl)
                    if cross_word:
                        self._add_cross(cross_stop, ti, "ikhfa")
                        add_cross_target(nxt, "ikhfa")
                # else izhar (no flag)

        # --------------------------------------------------------------
        # 6. Extended idgham detectors
        # --------------------------------------------------------------
        def _idgham_pair(src_ti: int, nxt: Token, rule: str, target_letter: str,
                         add_shadda: bool, restore_haraka: Optional[str] = None,
                         cross_word: bool = True) -> None:
            t = tokens[src_ti]
            set_flag(src_ti, rule)
            set_meta(src_ti, "idgham_target", target_letter)
            haraka_overrides[src_ti] = None
            if restore_haraka:
                stop_restore_haraka[src_ti] = restore_haraka
            elif t.haraka in ("fatha", "kasra", "damma", "sukun", "sukun_zero"):
                stop_restore_haraka[src_ti] = t.haraka
            elif t.base is None:
                stop_restore_haraka[src_ti] = "sukun"
            if add_shadda:
                _add_shadda(nxt)
            if cross_word:
                self._add_cross(cross_stop, src_ti, rule)
                add_cross_target(nxt, rule)
                if t.pos_in_word < len(words[t.word_idx]) - 1:
                    # actually same word; handled by flags only
                    pass

        # lam_ra (all non-Hafs): word-final ل sākin/bare before ر
        if idgham_feat.get("lam_ra"):
            for w in range(len(words)):
                wtoks = self._word_text_letters(stream, w)
                if not wtoks:
                    continue
                last = wtoks[-1]
                if last.letter == "ل" and not last.shadda and last.is_sakin:
                    nxt = self._next_token_after_word(stream, w, next_ctx)
                    if nxt is not None and nxt.letter == "ر" and nxt.idx not in (last.idx,):
                        _idgham_pair(last.idx, nxt, "idghaam_no_ghunnah", "ر", True, cross_word=True)
        # lam_ta
        if idgham_feat.get("lam_ta"):
            for ti in range(n):
                t = tokens[ti]
                if t.letter != "ل" or t.shadda or not t.is_sakin:
                    continue
                # skip definite article lam
                if ti > 0 and tokens[ti - 1].letter == "ٱ" and tokens[ti - 1].word_idx == t.word_idx:
                    continue
                if ti + 1 < n:
                    nxt = tokens[ti + 1]
                else:
                    nxt = self._next_token_after_word(stream, t.word_idx, next_ctx)
                if nxt is not None and nxt.letter == "ت":
                    cross = nxt.word_idx != t.word_idx if nxt in tokens else True
                    _idgham_pair(ti, nxt, "idghaam_mutaqaribayn", "ت", True, cross_word=cross)
        # dhal_ta
        if idgham_feat.get("dhal_ta"):
            for ti in range(n):
                t = tokens[ti]
                if t.letter != "ذ" or t.shadda or not t.is_sakin:
                    continue
                if ti + 1 < n:
                    nxt = tokens[ti + 1]
                else:
                    nxt = self._next_token_after_word(stream, t.word_idx, next_ctx)
                if nxt is not None and nxt.letter == "ت":
                    cross = nxt.word_idx != t.word_idx if nxt in tokens else True
                    _idgham_pair(ti, nxt, "idghaam_mutajanisayn", "ت", True, cross_word=cross)
        # dhal_jim
        if idgham_feat.get("dhal_jim"):
            for ti in range(n):
                t = tokens[ti]
                if t.letter != "ذ" or t.shadda or not t.is_sakin:
                    continue
                if ti + 1 < n:
                    nxt = tokens[ti + 1]
                else:
                    nxt = self._next_token_after_word(stream, t.word_idx, next_ctx)
                if nxt is not None and nxt.letter == "ج":
                    cross = nxt.word_idx != t.word_idx if nxt in tokens else True
                    _idgham_pair(ti, nxt, "idghaam_mutaqaribayn", "ج", True, cross_word=cross)
        # lam_dhal_phrase (Abu al-Harith)
        if idgham_feat.get("lam_dhal_phrase"):
            for w in range(len(words)):
                if not wkeys[w].endswith("يفعل"):
                    continue
                wtoks = self._word_text_letters(stream, w)
                if not wtoks:
                    continue
                last = wtoks[-1]
                if last.letter != "ل":
                    continue
                if w + 1 < len(words):
                    nxt_first = tokens[words[w + 1][0]]
                    if wkeys[w + 1].startswith(("ذلك", "ذالك")) and nxt_first.letter == "ذ":
                        _idgham_pair(last.idx, nxt_first, "idghaam_mutaqaribayn", "ذ", True, cross_word=True)

        # Fixed positions 68:1 / 36:1
        for fp in idgham_feat.get("fixed_positions", []) or []:
            if not isinstance(fp, dict):
                continue
            fay = str(fp.get("ayah", ""))
            event = fp.get("event")
            if event == "68_nun_waw" and sura == 68 and ayah == 1:
                # locate muqattaat nūn token (nun letter in muqattaat)
                n_tok = None
                for ti in muqattaat_tokens:
                    if tokens[ti].letter == "ن":
                        n_tok = tokens[ti]
                        break
                if n_tok is None:
                    for ti in range(n):
                        if tokens[ti].letter == "ن" and tokens[ti].word_idx == (muqattaat_tokens[0] // 1 if False else 0):
                            n_tok = tokens[ti]
                            break
                if n_tok is None:
                    # first nūn at start
                    for ti in range(n):
                        if tokens[ti].letter == "ن":
                            n_tok = tokens[ti]
                            break
                if n_tok is not None:
                    w = n_tok.word_idx
                    nxt = self._next_token_after_word(stream, w, next_ctx)
                    if nxt is not None and nxt.letter == "و":
                        if fp.get("khulf") == "raw_base":
                            if n_tok.shadda:
                                _idgham_pair(n_tok.idx, nxt, "idghaam_ghunnah", "و", True, cross_word=True)
                        else:
                            _idgham_pair(n_tok.idx, nxt, "idghaam_ghunnah", "و", True, cross_word=True)
            elif event == "36_sin_waw" and sura == 36 and ayah == 1:
                s_tok = None
                for ti in muqattaat_tokens:
                    if tokens[ti].letter == "س":
                        s_tok = tokens[ti]
                        break
                if s_tok is not None:
                    # next token after muqattaat word (same ayah or next ayah)
                    w = s_tok.word_idx
                    nxt = self._next_token_after_word(stream, w, next_ctx)
                    if nxt is not None and nxt.letter == "و":
                        _idgham_pair(s_tok.idx, nxt, "idghaam_mutaqaribayn", "و", True, cross_word=True)

        # Susi general idgham kabeer
        if idgham_feat.get("general_kabeer"):
            for w in range(len(words)):
                wtoks = self._word_text_letters(stream, w)
                if not wtoks:
                    continue
                src = wtoks[-1]
                if src.letter in ("ا", "ى", "ٰ", "و", "ي", "ۥ", "ۦ", "ة") or src.shadda or src.has_tanwin:
                    continue
                if src.letter not in ("ن", "م", "ه") and not src.has_short_vowel:
                    # allow any consonant but require some condition below
                    pass
                nxt = self._next_token_after_word(stream, w, next_ctx)
                if nxt is None or nxt.letter in ("ٱ",):
                    continue
                is_cross = True
                hinted = src.idx in restore_hints
                # (a) raw-encoded moving source: bare source + target shadda
                # (same letter) plus a restore hint.  Without a restore hint
                # the bare source is a genuine sākin letter (e.g. sākin mīm
                # shafawī), which must keep its sakin/qalqalah rules.
                pair_ok = False
                if src.base is None and nxt.shadda and nxt.letter == src.letter and hinted:
                    pair_ok = True
                # (b) short-vowel source + eligible pair; raw Susi encodes a
                # moving source as bare + an idgham_kabeer_restore hint.
                if src.has_short_vowel and (
                    nxt.letter == src.letter
                    or (src.letter == "ن" and nxt.letter in ("ل", "ر"))
                    or (src.letter == "م" and nxt.letter == "م")
                ):
                    pair_ok = True
                if (
                    src.letter == "ن"
                    and nxt.letter in ("ل", "ر")
                    and src.base is None
                    and hinted
                ):
                    pair_ok = True
                if not pair_ok:
                    continue
                # The generic nūn-sākin/tanwīn core runs earlier and would have
                # labelled this bare nūn→lām/rā as idghaam_no_ghunnah.  In Susi
                # it is moving-nūn idghām kabīr; remove the core flag/cross
                # entries before attaching the kabīr classification.
                clear_flag(src.idx, "idghaam_no_ghunnah")
                clear_flag(src.idx, "idghaam_ghunnah")
                clear_flag(src.idx, "idghaam_shafawi")
                for rule_name in ("idghaam_no_ghunnah", "idghaam_ghunnah", "idghaam_shafawi"):
                    if src.idx in cross_stop:
                        cross_stop[src.idx].discard(rule_name)
                    if nxt.idx in cross_start:
                        cross_start[nxt.idx].discard(rule_name)
                set_flag(src.idx, "idghaam_kabeer")
                set_meta(src.idx, "idgham_target", nxt.letter)
                haraka_overrides[src.idx] = None
                restore = restore_hints.get(src.idx)
                if restore is None and src.base in ("fatha", "kasra", "damma"):
                    restore = src.base
                if restore is None and src.base is None:
                    restore = "sukun"
                if src.letter == "ه":
                    # hā al-kināya is silenced at waqf (even when the moving
                    # hā was the source of idghām kabīr).
                    restore = "sukun"
                if restore:
                    stop_restore_haraka[src.idx] = restore
                if not nxt.shadda:
                    _add_shadda(nxt)
                self._add_cross(cross_stop, src.idx, "idghaam_kabeer")
                add_cross_target(nxt, "idghaam_kabeer")

        # Ya'qub whitelist idgham (ba-ba, nun-nun, ta-ta, kaf-kaf)
        whitelist_letters = {
            "ba_ba": "ب",
            "nun_nun": "ن",
            "ta_ta": "ت",
            "kaf_kaf": "ك",
        }
        for ent in idgham_feat.get("whitelist_word_idgham", []) or []:
            if not isinstance(ent, dict):
                continue
            loc = str(ent.get("ayah", ""))
            if loc != f"{sura}:{ayah}":
                continue
            event = ent.get("event")
            target_letter = whitelist_letters.get(event)
            if not target_letter:
                continue
            within_word = event in ("nun_nun", "ta_ta")
            for ti in range(n - 1):
                t = tokens[ti]
                nxt_t = tokens[ti + 1]
                if (
                    t.letter != target_letter
                    or not t.has_short_vowel
                    or nxt_t.letter != target_letter
                    or not (nxt_t.has_short_vowel or nxt_t.shadda)
                ):
                    continue
                if within_word:
                    if nxt_t.word_idx != t.word_idx:
                        continue
                    cross = False
                else:
                    if nxt_t.word_idx != t.word_idx + 1:
                        continue
                    # source must be the final consonant of its word
                    if t.pos_in_word != len(words[t.word_idx]) - 1:
                        continue
                    cross = True
                _idgham_pair(ti, nxt_t, "idghaam_kabeer", target_letter, True, cross_word=cross)
                break

        # --------------------------------------------------------------
        # 7. Profile-gated usul
        # --------------------------------------------------------------
        # silat mim al-jam'
        silat_feat = self.features.get("silat_mim", {})
        silat_mode = silat_feat.get("mode", "none")
        if silat_mode != "none":
            for w in range(len(words)):
                wk = wkeys[w]
                if not any(wk.endswith(suf) for suf in ("هم", "كم", "تم")):
                    continue
                wtoks = self._word_text_letters(stream, w)
                # find mīm al-jam' token (last م in word)
                mim = None
                for t in wtoks:
                    if t.letter == "م":
                        mim = t
                if mim is None:
                    continue
                if mim.base not in ("sukun", "sukun_zero", "damma", None):
                    continue
                # trailing silah glyph after mīm?
                trailing = None
                if mim.pos_in_word + 1 < len(wtoks):
                    nxt_in = wtoks[mim.pos_in_word + 1]
                    if nxt_in.letter in ("ۥ", "ۦ"):
                        trailing = nxt_in
                nxt = self._next_token_after_word(stream, w, next_ctx)
                if nxt is None:
                    continue
                is_hamza = nxt.letter in HAMZA_QAT
                moving = nxt.is_moving and nxt.letter not in ("ٱ",)
                if not moving:
                    continue
                if silat_mode == "always_2":
                    set_flag(mim.idx, "silat_mim_jam")
                    set_flag(mim.idx, "madd_2")
                    set_meta(mim.idx, "silat_kind", "always_2")
                    self._add_cross(cross_stop, mim.idx, "silat_mim_jam")
                elif silat_mode == "before_hamza":
                    if is_hamza:
                        set_flag(mim.idx, "silat_mim_jam")
                        set_flag(mim.idx, "madd_munfasil")
                        set_meta(mim.idx, "silat_kind", "before_hamza")
                        self._add_cross(cross_stop, mim.idx, "silat_mim_jam")
                elif silat_mode == "optional":
                    set_flag(mim.idx, "silat_mim_jam")
                    set_meta(mim.idx, "silat_kind", "optional")
                    faces = [
                        {"name": "silah_base", "madd": 0,
                         "flags": {"silat_mim_jam": 1}},
                        {"name": "sukun", "madd": 0, "flags": {}},
                        {"name": "silah_2", "madd": 2,
                         "flags": {"silat_mim_jam": 1, "madd_2": 1}},
                    ]
                    if is_hamza:
                        faces.append({"name": "silah_4", "madd": 4,
                                      "flags": {"silat_mim_jam": 1, "madd_munfasil": 1}})
                    self._add_face(optional_faces, mim.idx, {
                        "rule": "silat_mim_jam",
                        "faces": faces,
                        "default_face": "silah_base",
                        "confidence": "high",
                        "source": "Q2 1:7/2:6; eshia Qalun (optional)",
                    })
                    self._add_cross(cross_stop, mim.idx, "silat_mim_jam")

        # ha kinaya
        ha_feat = self.features.get("ha_kinaya", {})
        silah_after_sakin = bool(ha_feat.get("silah_after_sakin"))
        sukun_keys = [_lex_key(x) for x in ha_feat.get("sukun_words", []) or []]
        damma_policy = ha_feat.get("damma_policy", "none")
        # standard hā silah glyph present in text
        for ti, t in enumerate(tokens):
            if t.letter == "ه":
                # find next glyph if immediately following in same word
                if ti + 1 < n and tokens[ti + 1].letter in ("ۥ", "ۦ") and tokens[ti + 1].word_idx == t.word_idx:
                    set_meta(ti, "ha_kinaya_kind", "silah")
                    self._add_face(optional_faces, ti, {
                        "rule": "ha_kinaya",
                        "faces": [{"name": "silah", "flags": {}},
                                  {"name": "no_silah", "flags": {}}],
                        "default_face": "silah", "confidence": "high",
                        "source": "text silah glyph / profile",
                    })
                # hā sukūn in profile sukun_words
                if sukun_keys:
                    wk = lexkeys[t.word_idx]
                    if any(_key_matches(wk, k) for k in sukun_keys):
                        if t.base in ("sukun", "sukun_zero", None):
                            # ensure no silah glyph after hā
                            has_glyph = (
                                ti + 1 < n
                                and tokens[ti + 1].letter in ("ۥ", "ۦ")
                                and tokens[ti + 1].word_idx == t.word_idx
                            )
                            if not has_glyph:
                                set_flag(ti, "ha_kinaya_sukun")
                                set_meta(ti, "ha_kinaya_kind", "sukun")
                # ha kinaya damma
                if damma_policy != "none":
                    wk = wkeys[t.word_idx]
                    applies = False
                    kind = None
                    if damma_policy == "three_words":
                        if wk.endswith("عليهم") or wk.endswith("اليهم") or wk.endswith("لديهم"):
                            applies = True
                            kind = "three_words"
                    elif damma_policy == "after_sakin_ya":
                        # three words + hā preceded by sākin yāʾ followed by m/n suffix
                        if wk.endswith("عليهم") or wk.endswith("اليهم") or wk.endswith("لديهم"):
                            applies = True
                            kind = "after_sakin_ya"
                        elif t.pos_in_word >= 1:
                            prev = tokens[ti - 1]
                            nxt_in = tokens[ti + 1] if ti + 1 < n and tokens[ti + 1].word_idx == t.word_idx else None
                            suffix_ok = False
                            if nxt_in is not None and nxt_in.letter == "م":
                                suffix_ok = True
                            elif nxt_in is not None and nxt_in.letter == "ن":
                                # Third-person feminine plural suffix هنّ is
                                # hā + final nūn; exclude first-person نا
                                # (سَفِيهُنَا has root hāʾ + نا, not pronoun hāʾ).
                                wtoks = self._word_text_letters(stream, t.word_idx)
                                nxt_pos = t.pos_in_word + 1
                                after_n = wtoks[nxt_pos + 1] if nxt_pos + 1 < len(wtoks) else None
                                if after_n is None or after_n.letter not in ("ا", "ى"):
                                    suffix_ok = True
                            if (
                                prev.letter == "ي"
                                and prev.base in ("sukun", "sukun_zero", None, "madd")
                                and suffix_ok
                            ):
                                applies = True
                                kind = "after_sakin_ya"
                    if applies:
                        set_flag(ti, "ha_kinaya_damma")
                        haraka_overrides[ti] = "damma"
                        set_meta(ti, "ha_kinaya_kind", kind)

        # ishmam profile
        ish_feat = self.features.get("ishmam", {})
        if ish_feat.get("word_12_11") and sura == 12 and ayah == 11:
            for w in range(len(words)):
                if "تامنا" in wkeys[w]:
                    for ti in words[w]:
                        if tokens[ti].letter in HAMZA_ALL:
                            set_flag(ti, "ishmam")
                            set_meta(ti, "ishmam_kind", "word_12_11")
                            set_meta(ti, "rawm_ishmam", "ishmam")
        if ish_feat.get("qaf_enabled"):
            qwords = [_lex_key(x) for x in ish_feat.get("qaf_words", []) or []]
            for w in range(len(words)):
                wk = lexkeys[w]
                if any(_key_matches(wk, qk) for qk in qwords):
                    ti = None
                    for cand in words[w]:
                        if tokens[cand].letter in ("ق", "غ", "ج", "ح", "س"):
                            ti = cand
                            break
                    if ti is None:
                        ti = words[w][0]
                    set_flag(ti, "ishmam")
                    set_meta(ti, "ishmam_kind", "qaf")
        sad_words = [_key(x) for x in ish_feat.get("sad_zay_words", []) or []]
        if sad_words:
            for w in range(len(words)):
                wk = wkeys[w]
                if any(wk.endswith(sk) for sk in sad_words):
                    for ti in words[w]:
                        if tokens[ti].letter == "ص":
                            set_flag(ti, "ishmam")
                            set_meta(ti, "ishmam_kind", "sad_zay")
                            break
        if ish_feat.get("sad_before_dal"):
            for ti in range(n - 1):
                t = tokens[ti]
                if t.letter == "ص" and not t.shadda and t.is_sakin:
                    nxt = tokens[ti + 1]
                    if nxt.word_idx == t.word_idx and nxt.letter == "د":
                        set_flag(ti, "ishmam")
                        set_meta(ti, "ishmam_kind", "sad_zay")

        # sakt
        sakt_feat = self.features.get("sakt", {})
        if sakt_feat.get("sakin_before_hamza"):
            for w in range(len(words)):
                wtoks = self._word_text_letters(stream, w)
                if not wtoks:
                    continue
                last = wtoks[-1]
                if last.letter in ("ا", "ى", "ٰ", "و", "ي", "ۥ", "ۦ", "ٱ"):
                    continue
                if last.letter == "ل" and wtoks[0].letter == "ٱ":
                    continue
                if not last.is_sakin:
                    continue
                nxt = self._next_token_after_word(stream, w, next_ctx)
                if nxt is not None and nxt.letter in HAMZA_QAT:
                    set_flag(last.idx, "sakt")
                    set_meta(last.idx, "sakt_kind", "sakin_before_hamza")
                    self._add_cross(cross_stop, last.idx, "sakt")
        if sakt_feat.get("al"):
            for ti in range(n - 1):
                t = tokens[ti]
                if t.letter != "ل" or t.shadda or not t.is_sakin:
                    continue
                if ti == 0 or tokens[ti - 1].word_idx != t.word_idx:
                    continue
                if tokens[ti - 1].letter not in ("ٱ", "ا"):
                    continue
                nxt = tokens[ti + 1]
                if nxt.letter in HAMZA_ALL:
                    set_flag(ti, "sakt")
                    set_meta(ti, "sakt_kind", "al")
                    if self.rid == "khallad":
                        self._add_face(optional_faces, ti, {
                            "rule": "sakt",
                            "faces": [
                                {"name": "sakt", "flags": {"sakt": 1},
                                 "metadata": {"sakt_kind": "al"}},
                                {"name": "no_sakt", "flags": {}},
                            ],
                            "default_face": "sakt", "confidence": "medium",
                            "source": "Q2 10:51/12:51; eshia Khallad khulf",
                        })
        if sakt_feat.get("shay"):
            for w in range(len(words)):
                wtoks = self._word_text_letters(stream, w)
                if not wtoks:
                    continue
                letters_only = "".join(t.letter for t in wtoks)
                if "ش" not in letters_only or not any(c in HAMZA_ALL for c in letters_only):
                    continue
                for k in range(len(wtoks) - 1):
                    a, b = wtoks[k], wtoks[k + 1]
                    if (
                        a.letter in ("ي", "ى")
                        and a.base in ("sukun", "sukun_zero", None)
                        and b.letter in HAMZA_ALL
                        and any(t.letter == "ش" for t in wtoks[: k + 1])
                    ):
                        set_flag(a.idx, "sakt")
                        set_meta(a.idx, "sakt_kind", "shay")
                        if self.rid == "khallad":
                            self._add_face(optional_faces, a.idx, {
                                "rule": "sakt",
                                "faces": [
                                    {"name": "sakt", "flags": {"sakt": 1},
                                     "metadata": {"sakt_kind": "shay"}},
                                    {"name": "no_sakt", "flags": {}},
                                ],
                                "default_face": "sakt", "confidence": "medium",
                                "source": "Q2 1:7; eshia Khallad khulf",
                            })
                        break
        if sakt_feat.get("muqattaat") and muqattaat_tokens:
            for ti in muqattaat_tokens:
                set_flag(ti, "sakt")
                set_meta(ti, "sakt_kind", "muqattaat")

        # lam taghliz flag (Warsh)
        lam_feat = self.features.get("lam_taghliz", {})
        if lam_feat.get("enabled"):
            exc_keys = {_key(x) for x in lam_feat.get("exceptions", []) or []}
            for w in range(len(words)):
                wk = wkeys[w]
                if any(k and (k in wk) for k in exc_keys):
                    continue
                wtoks = self._word_text_letters(stream, w)
                for k in range(1, len(wtoks)):
                    t = wtoks[k]
                    prev = wtoks[k - 1]
                    if t.letter != "ل":
                        continue
                    lam_fatha = t.base in ("fatha", "fathatan") or t.state == "fatha_shadda"
                    if not lam_fatha and t.shadda and t.base is None:
                        nxt_in = wtoks[k + 1] if k + 1 < len(wtoks) else None
                        if (
                            nxt_in is not None
                            and nxt_in.letter in ("ى", "ا")
                            and nxt_in.base == "fathatan"
                        ):
                            lam_fatha = True
                    if not lam_fatha:
                        continue
                    if prev.letter not in ("ص", "ط", "ظ"):
                        continue
                    if prev.base in ("kasra", "damma") or prev.state in ("kasra_shadda", "damma_shadda"):
                        continue
                    set_flag(t.idx, "lam_taghliz")
                    set_meta(t.idx, "carrier", True)

        # --------------------------------------------------------------
        # 8. Overlay rule_ops
        # --------------------------------------------------------------
        for op in overlay_rule_ops or []:
            rule = op.get("rule")
            if rule not in self.R:
                continue
            # locate target word
            word_tokens = None
            eff_i = op.get("effective_word_index")
            if eff_i is not None and 0 <= int(eff_i) < len(words):
                word_tokens = words[int(eff_i)]
            else:
                wtext = op.get("word", "")
                wk = _lex_key(wtext)
                for w in range(len(words)):
                    if lexkeys[w] == wk or (wk and _key_matches(lexkeys[w], wtext)):
                        word_tokens = words[w]
                        break
            if word_tokens is None:
                raise ValueError(
                    f"Overlay rule_op target word {op.get('word')!r} not found at {sura}:{ayah}"
                )
            letter = int(op.get("letter", 0))
            if not (0 <= letter < len(word_tokens)):
                raise ValueError(
                    f"Overlay rule_op letter {letter} out of range in {op.get('word')!r} at {sura}:{ayah}"
                )
            ti = word_tokens[letter]
            mode = op.get("mode", "set")
            if mode in ("set", "set_flag"):
                set_flag(ti, rule)
            elif mode == "clear":
                clear_flag(ti, rule)
            elif mode == "override_haraka":
                haraka_overrides[ti] = op.get("haraka")
            if op.get("metadata"):
                for k, v in op["metadata"].items():
                    set_meta(ti, k, v)
            if rule == "hamza_ibdal":
                kind = (op.get("metadata") or {}).get("ibdal_kind")
                if kind is None:
                    kind = "sakin" if op.get("haraka") == "madd" else "moving"
                set_meta(ti, "ibdal_kind", kind)
                if op.get("haraka"):
                    haraka_overrides[ti] = op.get("haraka")
                if kind == "sakin":
                    haraka_overrides[ti] = "madd"
                    set_flag(ti, "madd_2")

        # --------------------------------------------------------------
        # 9. Optional faces from profile catalog + overlay JSON
        # --------------------------------------------------------------
        hafs_set = set(int(x) for x in (hafs_ayahs or []))
        catalog_entries: List[dict] = []
        # profile catalog applies to all riwayat (including full packs via hafs_ayahs)
        for e in self.profile.get("optional_faces", []) or []:
            esu = int(e.get("sura", -1))
            eay = int(e.get("ayah", -1))
            if esu == sura and (eay in hafs_set or (not hafs_set and eay == ayah)):
                catalog_entries.append(e)
        for e in overlay_optional_faces or []:
            esu = int(e.get("sura", -1))
            eay = int(e.get("ayah", -1))
            if esu == sura and (eay in hafs_set or (not hafs_set and eay == ayah)):
                catalog_entries.append(e)
        def _catalog_match_quality(wk_w: str, wk: str) -> int:
            if not wk:
                return 0
            if wk_w == wk:
                return 3
            if len(wk) <= 2:
                return 0
            def _strip_al(x: str) -> str:
                return x[2:] if x.startswith("ال") and len(x) > 2 else x
            def _fold_long(x: str) -> str:
                x = x.replace("ي", "ا").replace("ى", "ا").replace("ٰ", "")
                while "اا" in x:
                    x = x.replace("اا", "ا")
                return x
            a, b = _strip_al(wk_w), _strip_al(wk)
            if a == b:
                return 2
            af, bf = _fold_long(a), _fold_long(b)
            if af == bf:
                return 2
            if len(b) >= 3 and (a.endswith(b) or b.endswith(a)):
                return 2
            if len(a) == len(b) and len(b) >= 3:
                dist = sum(1 for x, y in zip(a, b) if x != y)
                if dist <= 1:
                    return 2
                if dist <= max(2, len(b) // 4):
                    return 1
            if len(af) == len(bf) and len(bf) >= 3:
                dist = sum(1 for x, y in zip(af, bf) if x != y)
                if dist <= 1:
                    return 2
            if len(b) >= 3 and b in a:
                return 1
            return 0

        def _default_face(e: dict) -> dict:
            faces = e.get("faces", []) or []
            dn = e.get("default_face")
            for f in faces:
                if f.get("name") == dn:
                    return f
            return faces[0] if faces else {}

        for e in catalog_entries:
            rule = e.get("rule")
            word_spec = e.get("word") or ""
            target_word = None
            if word_spec:
                parts = word_spec.split()
                query_keys = []
                if len(parts) > 1:
                    # Multi-word catalog spans: locate the first word; anchored
                    # faces (e.g. lam→dhal in يفعل ذلك) attach to that word.
                    query_keys.append(_key(parts[0]))
                query_keys.append(_key(word_spec))
                for qk in query_keys:
                    best_w = None
                    best_q = 0
                    for w in range(len(words)):
                        q = _catalog_match_quality(wkeys[w], qk)
                        if q > best_q:
                            best_q = q
                            best_w = w
                            if q == 3:
                                break
                    if best_w is not None and best_q >= 1:
                        target_word = best_w
                        break
            if target_word is None:
                eff = e.get("effective_word_index")
                if eff is None and e.get("word_index") is not None:
                    eff = e.get("word_index")
                if eff is not None and 0 <= int(eff) < len(words):
                    target_word = int(eff)
            wtoks = (
                self._word_text_letters(stream, target_word)
                if target_word is not None
                else []
            )
            default_face = _default_face(e)
            default_flags = default_face.get("flags") or {}
            positive_default = {
                k: v for k, v in default_flags.items() if v and k in self.R
            }
            target_tis: List[int] = []
            # First, if the default face has positive rule flags, attach to the
            # token in the target word whose base flags agree with them.
            if wtoks and positive_default:
                for t in wtoks:
                    ok = True
                    for k, v in positive_default.items():
                        if bool(flag_is(t.idx, k)) != bool(v):
                            ok = False
                            break
                    if ok:
                        target_tis = [t.idx]
                        break
            if not target_tis and positive_default:
                # The face's default rule flag may sit on another word of a
                # multi-word span (e.g. lām in يفعل ذلك); search the ayah.
                for t in tokens:
                    ok = True
                    for k, v in positive_default.items():
                        if bool(flag_is(t.idx, k)) != bool(v):
                            ok = False
                            break
                    if ok:
                        target_tis = [t.idx]
                        break
            if not target_tis and rule == "two_hamza":
                if wtoks:
                    ham = [t for t in wtoks if t.letter in HAMZA_QAT]
                    if len(ham) >= 2:
                        target_tis = [ham[1].idx]
                    elif ham:
                        target_tis = [ham[0].idx]
                else:
                    for t in tokens:
                        if rule_metadata.get(t.idx, {}).get("two_hamza_face") or flag_is(t.idx, "tas_heel") or flag_is(t.idx, "idkhal") or flag_is(t.idx, "hamza_ibdal"):
                            target_tis = [t.idx]
                            break
            elif not target_tis and rule == "small_seen":
                cand_toks = wtoks or tokens
                # Prefer the token explicitly marked small_seen by raw hints.
                for t in cand_toks:
                    if rule_metadata.get(t.idx, {}).get("small_seen"):
                        target_tis = [t.idx]
                        break
                if not target_tis:
                    for t in cand_toks:
                        if t.letter in ("ص", "س"):
                            target_tis = [t.idx]
                            break
            elif not target_tis and rule in ("imala", "taqlil"):
                carrier = self._find_carrier(stream, target_word) if target_word is not None else None
                if carrier is not None:
                    target_tis = [carrier]
                elif target_word is not None and wkeys[target_word] in MUQATTAAT_WORD_KEYS:
                    # Muqattaat optional imala faces target hā/yā letters.
                    target_tis = [
                        t.idx for t in wtoks if t.letter in ("ه", "ي")
                    ]
                if not target_tis:
                    for t in tokens:
                        if flag_is(t.idx, "imala") or flag_is(t.idx, "taqlil"):
                            target_tis = [t.idx]
                            break
            elif not target_tis and rule == "silat_mim_jam":
                for t in (wtoks or tokens):
                    if t.letter == "م":
                        target_tis = [t.idx]
                        break
            elif not target_tis and rule == "ha_kinaya":
                for t in (wtoks or tokens):
                    if t.letter == "ه":
                        target_tis = [t.idx]
                        break
            elif not target_tis and rule == "sakt":
                cand_toks = wtoks or tokens
                # Prefer the token that carries the base sakt flag (e.g.
                # Khalaf 10:51 lām), matching sakt_kind when given.
                kind_want = (default_face.get("metadata") or {}).get("sakt_kind")
                for t in cand_toks:
                    if flag_is(t.idx, "sakt") and (
                        not kind_want or rule_metadata.get(t.idx, {}).get("sakt_kind") == kind_want
                    ):
                        target_tis = [t.idx]
                        break
                if not target_tis:
                    for t in tokens:
                        if flag_is(t.idx, "sakt"):
                            target_tis = [t.idx]
                            break
                if not target_tis and wtoks:
                    target_tis = [wtoks[-1].idx]
            elif not target_tis and rule == "ishmam":
                cand_toks = wtoks or tokens
                for t in cand_toks:
                    if flag_is(t.idx, "ishmam"):
                        target_tis = [t.idx]
                        break
                if not target_tis:
                    for t in cand_toks:
                        if t.letter in ("ق", "ص", "ء", "أ", "إ"):
                            target_tis = [t.idx]
                            break
            if not target_tis and rule == "hamza_ibdal":
                cand_toks = wtoks or tokens
                for t in cand_toks:
                    if flag_is(t.idx, "hamza_ibdal"):
                        target_tis = [t.idx]
                        break
                if not target_tis:
                    for t in cand_toks:
                        if t.letter in ("ا", "ء", "أ", "إ"):
                            target_tis = [t.idx]
                            break
            if not target_tis and rule in ("idghaam_mutaqaribayn", "idghaam_mutajanisayn"):
                cand_toks = wtoks or tokens
                for t in cand_toks:
                    if flag_is(t.idx, rule):
                        target_tis = [t.idx]
                        break
                if not target_tis and wtoks:
                    # izhar face has no base flag: target the source consonant
                    # (word-final lām/dhāl/tāʾ of the first span word).
                    target_tis = [wtoks[-1].idx]
            if not target_tis and wtoks:
                li = int(e.get("letter", 0))
                if 0 <= li < len(wtoks):
                    target_tis = [wtoks[li].idx]
                else:
                    target_tis = [wtoks[0].idx]
            if not target_tis:
                continue
            face_entry = {
                "rule": rule,
                "faces": e.get("faces", []),
                "default_face": e.get("default_face"),
                "confidence": e.get("confidence", "medium"),
                "source": e.get("source", "profile/overlay catalog"),
            }
            for target_ti in target_tis:
                self._add_face(optional_faces, target_ti, face_entry)

        # Deduplicate optional faces: one entry per (letter index, rule).
        # Dynamic engine faces and profile/overlay catalog faces can describe
        # the same rule at the same letter; keep the first (engine/profile
        # canonical) entry.
        dedup_faces: Dict[int, List[dict]] = {}
        for idx, entries in optional_faces.items():
            seen_rules: Set[str] = set()
            kept_entries: List[dict] = []
            for ent in entries:
                rule_name = ent.get("rule")
                if rule_name in seen_rules:
                    continue
                seen_rules.add(rule_name)
                kept_entries.append(ent)
            if kept_entries:
                dedup_faces[idx] = kept_entries
        optional_faces = dedup_faces

        # Metadata cleanup: remove empty entries
        rule_metadata = {k: v for k, v in rule_metadata.items() if v}
        # Ensure flags restricted to layout; letter identity
        return RuleResult(
            flags=flags,
            haraka_overrides=haraka_overrides,
            cross_stop=cross_stop,
            cross_start=cross_start,
            stop_restore_haraka=stop_restore_haraka,
            start_restore_haraka=start_restore_haraka,
            optional_faces=optional_faces,
            rule_metadata=rule_metadata,
            letter_identity=[t.letter for t in tokens],
            next_cross_start=next_cross_start,
            next_haraka_overrides=next_haraka_overrides,
        )


class RiwayahRulesProvider:
    """Duck-typed rules/pause provider for non-Hafs embedders."""

    def __init__(self, rule_names: Sequence[str], rule_to_index: Dict[str, int], pause_chars: Set[str]):
        self.rule_names = list(rule_names)
        self.n_rules = len(self.rule_names)
        self.rule_to_index = dict(rule_to_index)
        self.rules_index: Dict = {}
        self.pause_chars = set(pause_chars)
        self.n_pause = 3
        self.pause_categories = {
            0: "do_not_stop", 1: "word_boundary_emergency", 2: "seli", 3: "jaiz",
            4: "taanoq", 5: "qeli_or_ayah_end", 6: "sakta", 7: "lazem",
        }
        self.pause_category_symbol = {
            0: "-", 1: "!", 2: "↦", 3: "≈", 4: "⋀", 5: "⏹", 6: "˽", 7: "⛔",
        }
        self.pause_char_category = {
            "ۖ": 2, "ۗ": 5, "ۚ": 3, "ۛ": 4, "ۘ": 7, "ۜ": 6, "ۙ": 0,
        }
        self.pause_default = self.encode_pause_bits(0)
        self.word_boundary_pause = self.encode_pause_bits(1)

    def encode_pause_bits(self, category: int) -> np.ndarray:
        category = max(0, min(7, int(category)))
        return np.array(
            [(category >> 0) & 1, (category >> 1) & 1, (category >> 2) & 1],
            dtype=float,
        )

    def pause_vector(self, ch: str) -> np.ndarray:
        return self.encode_pause_bits(self.pause_char_category.get(ch, 0))

    def apply_rule_spans_ex(self, sura, ayah, chars):
        raise RuntimeError(
            "Non-Hafs riwayat use RiwayahRuleEngine via TajweedEmbedder; "
            "apply_rule_spans_ex is legacy-Hafs only"
        )


__all__ = [
    "Token",
    "TokenStream",
    "parse_canonical",
    "RuleResult",
    "RiwayahRuleEngine",
    "RiwayahRulesProvider",
]
