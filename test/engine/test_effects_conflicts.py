"""Effect vocabulary, exclusive groups / priorities / conflicts, layering,
optional faces and cross-word restore-map tests (architecture §3.4-§3.8).
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

import helpers as H


EFFECT_SAMPLES = {
    "set_flag": {"set_flag": "qalqalah"},
    "clear_flag": {"clear_flag": "qalqalah"},
    "flag_scope": {"flag_scope": "source"},
    "haraka_override": {"haraka_override": "fatha"},
    "add_shadda": {"add_shadda": {"target": "next_pronounced"}},
    "set_sifat_bit": {"set_sifat_bit": {"bit": "isti_la", "value": 1}},
    "cross_stop": {"cross_stop": "qalqalah"},
    "cross_start": {"cross_start": "qalqalah"},
    "stop_restore_haraka": {"stop_restore_haraka": "sukun"},
    "start_restore_haraka": {"start_restore_haraka": "fatha"},
    "next_cross_start": {"next_cross_start": "idghaam_ghunnah"},
    "next_haraka_override": {"next_haraka_override": "fatha"},
    "metadata": {"metadata": {"qalqalah_kind": "sughra"}},
    "on_stop": {"on_stop": {"clear_flag": ["qalqalah"]}},
    "on_start": {"on_start": {"clear_flag": ["qalqalah"]}},
    "suppress": {"suppress": {"rule_id": "qalqalah.primary", "mode": "block"}},
    "add_optional_face": {
        "add_optional_face": {
            "rule": "two_hamza",
            "faces": [{"name": "tashil", "flags": {"tas_heel": 1}}],
            "default_face": "tashil",
            "confidence": "high",
            "source": "unit-test",
        }
    },
}


# ---------------------------------------------------------------------------
# Closed effect vocabulary acceptance
# ---------------------------------------------------------------------------
def test_every_effect_leaf_accepted_by_validator():
    H.require_rule_docs()
    H.require_module("tajweed_embeddings.dsl.effects")
    base = H.find_rule_doc(lambda d: any(isinstance(e, dict) and "set_flag" in e for e in d.get("effects") or []))
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "validate_rule_doc", None)
    if fn is None:
        pytest.skip("blocked: validator.validate_rule_doc not implemented")
    problems = []
    for name, eff in EFFECT_SAMPLES.items():
        doc = copy.deepcopy(base)
        effects = [eff]
        if name in ("flag_scope",):
            effects = [{"set_flag": doc.get("rule") or "qalqalah"}, eff]
        doc["effects"] = effects
        if name not in ("flag_scope",) and not any(
            isinstance(e, dict) and "flag_scope" in e for e in effects
        ):
            doc.setdefault("flag_scope", "source")
        c, exc, res = H.call_collect_codes(fn, doc)
        errs = H.error_issues(res)
        codes = set(c) | H.collect_codes(res) | H.collect_codes(exc)
        if "L-06" in codes or (exc is not None and "unknown" in str(exc).lower()):
            problems.append((name, exc, sorted(codes), errs[:2]))
    assert not problems, f"effect arg schemas rejected valid leaves: {problems}"


def test_set_letter_rejected_in_runtime_rulepack():
    def mut(d):
        d["effects"] = [{"set_flag": d.get("rule") or "qalqalah"}, {"set_letter": "س"}]

    codes = H.rule_mutation_codes(mut)
    assert codes & {"L-07", "L-06"}, f"set_letter must be rejected at runtime: {codes}"


def test_flag_scope_required_and_source_only():
    H.require_rule_docs()
    base = H.find_rule_doc(
        lambda d: d.get("flag_scope") == "source"
        or any(isinstance(e, dict) and "set_flag" in e for e in d.get("effects") or [])
    )
    d1 = copy.deepcopy(base)
    d1["flag_scope"] = "span"
    validator = H.require_module("tajweed_embeddings.dsl.validator")
    fn = getattr(validator, "validate_rule_doc", None)
    if fn is None:
        pytest.skip("blocked: validator.validate_rule_doc not implemented")
    c, _e, res = H.call_collect_codes(fn, d1)
    assert "L-11" in (c | H.collect_codes(res)), "flag_scope: span must be rejected (L-11)"
    d2 = copy.deepcopy(base)
    d2.pop("flag_scope", None)
    if not any(isinstance(e, dict) and "set_flag" in e for e in d2.get("effects") or []):
        d2["effects"] = [{"set_flag": d2.get("rule") or "qalqalah"}] + list(d2.get("effects") or [])
    c2, _e2, res2 = H.call_collect_codes(fn, d2)
    assert "L-11" in (c2 | H.collect_codes(res2)), "missing flag_scope must be rejected (L-11)"


# ---------------------------------------------------------------------------
# Stages / priorities / conflicts from compiled rulepack
# ---------------------------------------------------------------------------
def test_madd_priority_chain_in_compiled_pack():
    H.require_full_compiled_data()
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    pack = loader.load_compiled_rulepack()
    expected = {
        "madd_6": 100,
        "madd_muttasil": 90,
        "madd_munfasil": 80,
        "madd_badal": 70,
        "madd_2": 10,
    }
    group_rules = [
        r for r in pack.rules if r.exclusive_group == "madd_class" or
        (r.stage == "madd_classification" and r.rule in expected)
    ]
    assert group_rules, "no rules found in madd_class group"
    seen_classes = set()
    for r in group_rules:
        key = r.rule
        if key not in expected:
            continue
        seen_classes.add(key)
        assert r.priority == expected[key], (
            f"rule {r.id} ({key}) priority {r.priority} != {expected[key]}"
        )
    assert seen_classes == set(expected), f"madd classes missing: {set(expected) - seen_classes}"
    # madd_246 is secondary-stop only (never a primary set_flag rule)
    for r in pack.rules:
        for eff in r.effects:
            if eff.op == "set_flag" and eff.arg == "madd_246" and r.stage not in (
                "secondary_stop",
                "secondary_start",
            ):
                if r.build_only:
                    continue
                # on_stop maps are allowed; direct set_flag in primary stages is not.
                assert r.stage in ("secondary_stop",), (
                    f"madd_246 set in primary stage by {r.id}"
                )
    # stages.yaml priority order matches compiled exclusive_groups
    stages_doc = H.load_yaml_one(H.RULES_DIR / "stages.yaml") if H.RULES_DIR.exists() else {}
    groups = pack.exclusive_groups or {}
    if "madd_class" in groups:
        g = groups["madd_class"]
        order = g.get("priority_order") if isinstance(g, dict) else None
        if order:
            assert list(order) == ["madd_6", "madd_muttasil", "madd_munfasil", "madd_badal", "madd_2"]


def test_equal_priority_conflicts_declare_overrides():
    H.require_full_compiled_data()
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    pack = loader.load_compiled_rulepack()
    groups: dict[str, list] = {}
    for r in pack.rules:
        if r.exclusive_group:
            groups.setdefault(r.exclusive_group, []).append(r)
    for g, rules in groups.items():
        by_pri = {}
        for r in rules:
            by_pri.setdefault(r.priority, []).append(r)
        for pri, tied in by_pri.items():
            if len(tied) < 2:
                continue
            for i in range(len(tied)):
                for j in range(i + 1, len(tied)):
                    a, b = tied[i], tied[j]
                    assert (b.id in a.overrides) or (a.id in b.overrides), (
                        f"equal-priority tie in group {g!r} (priority {pri}) without overrides: "
                        f"{a.id} vs {b.id}"
                    )


def test_resolve_stage_priority_semantics():
    conflicts = H.require_module("tajweed_embeddings.dsl.conflicts")
    resolve = getattr(conflicts, "resolve_stage", None)
    if resolve is None:
        pytest.skip("blocked: dsl.conflicts.resolve_stage not implemented")

    class Cand:
        def __init__(self, rule_id, priority, group):
            self.rule_id = rule_id
            self.id = rule_id
            self.priority = priority
            self.exclusive_group = group
            self.group = group
            self.matched = True

    class Spec:
        def __init__(self, groups):
            self.exclusive_groups = groups
            self.groups = groups

    cands = [Cand("high", 100, "g"), Cand("low", 10, "g"), Cand("other", 50, None)]
    specs = [
        Spec({"g": {"priority_order": ["high", "low"]}}),
        {"exclusive_groups": {"g": {"priorities": {"high": 100, "low": 10}}}},
        {"g": {"priority_order": ["high", "low"]}},
    ]

    def ids(x):
        if x is None:
            return []
        out = []
        for item in x:
            if isinstance(item, (list, tuple)):
                out.append(item[0])
            elif isinstance(item, str):
                out.append(item)
            else:
                out.append(
                    getattr(item, "rule_id", getattr(item, "id", str(item)))
                )
        return out

    last_exc = None
    for spec in specs:
        for candidate_list in (cands, [c.__dict__ for c in cands]):
            try:
                res = resolve(candidate_list, spec)
            except Exception as exc:
                last_exc = exc
                continue
            if isinstance(res, tuple) and len(res) == 2:
                winners, suppressed = res
            else:
                winners = getattr(res, "winners", None)
                suppressed = getattr(res, "suppressed", None)
            w = ids(winners)
            sup = ids(suppressed)
            assert "high" in w, (w, sup)
            assert "low" not in w, (w, sup)
            assert "other" in w, (w, sup)
            assert "low" in sup or not sup, (w, sup)
            return
    pytest.skip(f"blocked: resolve_stage signature not compatible with probe ({last_exc!r})")


def test_trace_records_suppression_when_present():
    H.require_full_compiled_data()
    H.require_module("tajweed_embeddings.dsl.evaluator")
    engine, builder, layout, profile, tables = _engine_like()
    for text in ("الٓمٓ", "ٱلضَّآلِّينَ", "بِمَا أُنزِلَ", "فِى ٱلْأَرْضِ", "طُوَىٰ"):
        ayah = builder.build_custom(text, "hafs")
        res = engine.apply(ayah, trace="full")
        trace = res.trace
        events = getattr(trace, "events", None)
        if events is None and isinstance(trace, dict):
            events = trace.get("events", [])
        events = list(events or [])
        for ev in events:
            get = (lambda k, d=None: ev.get(k, d)) if isinstance(ev, dict) else (lambda k, d=None: getattr(ev, k, d))
            if get("suppressed_by"):
                assert get("matched") is True, ev
                assert get("rule_id"), ev
                assert get("suppressed_by") != get("rule_id"), ev


def _engine_like():
    evaluator = H.require_module("tajweed_embeddings.dsl.evaluator")
    loader = H.require_module("tajweed_embeddings.dsl.loader")
    store = H.get_store()
    layout = H.require_layout_v3()
    pack = loader.load_compiled_rulepack()
    profile = store.profile("hafs")
    tables = store.tables("hafs")
    builder, _s, _p, _t = H.require_effective_builder("hafs")
    return evaluator.RuleEngine(pack, profile, tables, layout), builder, layout, profile, tables


# ---------------------------------------------------------------------------
# Cross-word restore maps via v3 embedder (Warsh naql)
# ---------------------------------------------------------------------------
def test_naql_cross_stop_and_start_restore_maps():
    H.require_full_compiled_data()
    H.require_v3_embedder("warsh")
    layout = H.require_layout_v3()
    emb, local, eff = H.ensure_local_embedding("warsh", 23, 1)
    words = H.embedding_words(emb, layout, emb)
    wq = next(w for w in words if w["chars"] == "قد")
    wa = next(w for w in words if "فلح" in w["chars"])
    d = wq["seg"][1]
    assert "naql" in d["flags"] and d["haraka"] == "fatha", d
    # stop variant: restore sukun, clear naql
    stop_d = H.realized_word(emb, wq["wi"], "stop", layout, emb)[1]
    assert stop_d["haraka"] == "sukun" and "naql" not in stop_d["flags"], stop_d
    # hamza (first token of next word): primary silent+naql; start variant restores vowel
    hamza = wa["seg"][0]
    assert {"naql", "silent"} <= hamza["flags"], hamza
    start_first = H.realized_word(emb, wa["wi"], "start", layout, emb)[0]
    assert start_first["haraka"] == "fatha", start_first
    assert "naql" not in start_first["flags"] and "silent" not in start_first["flags"]


def test_idgham_cross_stop_start_and_shadda_override():
    H.require_full_compiled_data()
    H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    out = H.require_v3_embedder("hafs").text_to_embedding(99, 7)
    eff = H.build_effective("hafs", 99, 7)
    words = H.embedding_words(out, layout)
    w0, w1 = words[0], words[1]
    ra = w0["seg"][-1]
    ya = w1["seg"][0]
    assert "idghaam_ghunnah" in ra["flags"], ra
    assert (ya["haraka"] or "").endswith("_shadda"), ya
    # start variant of target drops the written idghām shadda
    start_ya = H.realized_word(out, 1, "start", layout)[0]
    assert not (start_ya["haraka"] or "").endswith("_shadda"), start_ya
    # metadata idgham_target on source
    md = H.metadata_of(out, ra["idx"])
    if not md:
        md = H.word_metadata(out, w0["range"])
    assert md.get("idgham_target") == "ي", md


# ---------------------------------------------------------------------------
# Optional faces / metadata / hints
# ---------------------------------------------------------------------------
def test_warsh_2_6_optional_faces_schema_default_and_dedupe():
    H.require_v3_embedder("warsh")
    layout = H.require_layout_v3()
    emb = H.require_v3_embedder("warsh")
    local = H.local_ayahs_for_hafs("warsh", 2, 6)[0]
    out = emb.text_to_embedding(2, local)
    faces_map = getattr(out, "optional_faces", {}) or {}
    # Also accept the embedder accessor if the embedding attr is empty.
    if not faces_map:
        fn = getattr(emb, "optional_faces", None)
        if callable(fn):
            faces_map = fn(2, local) or {}
    assert faces_map, "Warsh 2:6 should carry the two-hamza optional faces"
    seen_idx_rule = set()
    for idx, entries in faces_map.items():
        assert 0 <= int(idx) < len(out), (idx, len(out))
        base_flags = H.flags_of(out[int(idx)], layout)
        for entry in entries:
            rule = H.fget(entry, "rule")
            assert rule, entry
            key = (int(idx), rule)
            assert key not in seen_idx_rule, f"duplicate face entry {key}"
            seen_idx_rule.add(key)
            faces = H.fget(entry, "faces") or []
            assert faces, entry
            names = [H.fget(f, "name") for f in faces]
            default = H.fget(entry, "default_face")
            assert default in names, (default, names)
            assert H.fget(entry, "source"), entry
            assert H.fget(entry, "confidence") in ("high", "medium", "low"), entry
            for f in faces:
                flags = H.fget(f, "flags") or {}
                assert set(flags) <= set(layout.rule_names), flags
                for v in flags.values():
                    assert v in (0, 1)
            default_face = next(f for f in faces if H.fget(f, "name") == default)
            dflags = set((H.fget(default_face, "flags") or {}).keys())
            # Contract §3.8: default face flags equal base vector flags at token.
            assert dflags == base_flags, (
                f"default face flags {sorted(dflags)} != base flags {sorted(base_flags)} at idx {idx}"
            )


def test_metadata_keys_closed_on_representative_ayat():
    H.require_full_compiled_data()
    layout = H.require_layout_v3()
    sample = {
        "hafs": [(1, 1), (2, 2), (11, 41), (99, 7), (18, 1), (83, 14)],
        "warsh": [(2, 6), (23, 1), (11, 41)],
        "hisham": [(2, 6), (41, 44)],
    }
    for rid, ayat in sample.items():
        emb = H.require_v3_embedder(rid)
        for sura, hafs_ayah in ayat:
            for local in H.local_ayahs_for_hafs(rid, sura, hafs_ayah)[:1]:
                out = emb.text_to_embedding(sura, local)
                md = getattr(out, "rule_metadata", {}) or {}
                for idx, values in md.items():
                    assert 0 <= int(idx) < len(out)
                    for k in values:
                        assert k in H.METADATA_KEYS, (rid, sura, local, idx, k)


def test_hints_stage_hafs_41_44_tasheel_and_11_41_imala_metadata():
    H.require_full_compiled_data()
    H.require_v3_embedder("hafs")
    layout = H.require_layout_v3()
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(41, 44)
    flags = {f for v in out for f in H.flags_of(v, layout)}
    assert "tas_heel" in flags, "Hafs 41:44 must emit tas_heel"
    out1141 = emb.text_to_embedding(11, 41)
    eff = H.build_effective("hafs", 11, 41)
    word = H.resolve_word(eff, word_key="مجرىها") if False else None
    # find the word with ر + ى + ٰ
    words = H.embedding_words(out1141, layout)
    hit = next(w for w in words if "ر" in w["chars"] and ("ى" in w["chars"] or "ي" in w["chars"]))
    all_md = H.word_metadata(out1141, hit["range"])
    assert all_md.get("imala_kind") == "kubra", all_md
    assert all_md.get("r_imala") is True, all_md
