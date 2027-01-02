"""Trace / explain (`tajweed-trace/1`) tests (architecture §3.13, §8.1)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import helpers as H


def _trace_dict(trace):
    if trace is None:
        return None
    if isinstance(trace, dict):
        return trace
    for name in ("to_dict", "as_dict"):
        fn = getattr(trace, name, None)
        if callable(fn):
            return fn()
    mod = H.require_module("tajweed_embeddings.kernel.trace")
    fn = getattr(mod, "trace_to_dict", None)
    if callable(fn):
        return fn(trace)
    return {k: getattr(trace, k) for k in dir(trace) if not k.startswith("_")}


def _need_full():
    H.require_full_compiled_data()


def _get_trace(out, emb):
    tr = getattr(out, "trace", None)
    if tr is None:
        tr = getattr(emb, "last_trace", None)
    return _trace_dict(tr)


def test_trace_module_and_schema_present():
    mod = H.require_module("tajweed_embeddings.kernel.trace")
    for name in ("TraceCollector", "TraceDocument", "trace_to_dict", "validate_trace"):
        assert hasattr(mod, name), f"kernel.trace.{name} missing"
    trace_schema = H.require_schema_dir() / "trace.schema.json"
    assert trace_schema.exists()


def test_trace_document_shape_and_engine_info():
    _need_full()
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(2, 2, trace="matched")
    doc = _get_trace(out, emb)
    assert doc, "trace=True/matched must attach a trace document"
    assert doc.get("schema") == H.TRACE_SCHEMA_VERSION, doc.get("schema")
    ei = doc.get("engine_info") or {}
    assert ei.get("engine_version") == "3.0.0"
    assert ei.get("rule_set_version") == H.RULE_SET_VERSION
    assert ei.get("layout_version") == H.LAYOUT_VERSION_V3
    assert ei.get("profile_id") == "hafs"
    assert ei.get("rulepack_sha256"), "engine_info missing rulepack_sha256"
    assert doc.get("sura") == 2 and doc.get("ayah") == 2
    assert doc.get("level") in ("matched", "full", "summary")
    tokens = doc.get("tokens") or []
    assert tokens and len(tokens) > 0
    for t in tokens:
        for k in ("idx", "letter", "haraka", "word_idx", "pos_in_word", "raw"):
            assert k in t, f"trace token missing {k}: {t}"
    events = doc.get("events")
    assert isinstance(events, list)
    result = doc.get("result")
    assert isinstance(result, dict)
    for k in (
        "flags",
        "haraka_overrides",
        "metadata",
        "cross_stop",
        "cross_start",
        "stop_restore_haraka",
        "start_restore_haraka",
        "optional_faces",
    ):
        assert k in result, f"trace result missing key {k!r}"
    summary = doc.get("summary")
    assert isinstance(summary, dict)
    assert summary.get("tokens") == len(tokens), summary
    for k in ("rules_evaluated", "matched", "suppressed"):
        assert k in summary and isinstance(summary[k], int), summary


def test_trace_qalqalah_event_and_order():
    _need_full()
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(112, 3, trace="matched")
    doc = _get_trace(out, emb)
    events = doc.get("events") or []
    qal = [e for e in events if e.get("matched") and e.get("vector_rule") == "qalqalah"]
    assert qal, f"no qalqalah trace event in 112:3: {[e.get('rule_id') for e in events][:20]}"
    ev = qal[0]
    assert ev.get("stage") == "core_consonants", ev
    assert ev.get("rule_id"), ev
    assert ev.get("priority") == 100
    assert ev.get("provenance_ref"), ev
    effects = ev.get("effects") or []
    assert any(
        e.get("op") == "set_flag" and e.get("rule") == "qalqalah" and e.get("applied")
        for e in effects
    ), effects
    assert isinstance(ev.get("predicates"), dict) and ev["predicates"], ev
    assert all(isinstance(v, bool) for v in ev["predicates"].values())
    # Deterministic event ordering: (stage order, token_idx, rule id)
    stage_order = {sid: i for i, sid in enumerate(H.STAGE_ORDER)}
    keys = []
    for e in events:
        assert e.get("stage") in stage_order, e
        keys.append((stage_order[e["stage"]], e.get("token_idx", -1), str(e.get("rule_id"))))
    assert keys == sorted(keys), "trace events are not deterministically ordered"


def test_trace_levels_off_matched_full():
    _need_full()
    emb = H.require_v3_embedder("hafs")
    out_off = emb.text_to_embedding(2, 2)
    assert getattr(out_off, "trace", None) is None
    assert getattr(emb, "last_trace", None) is None
    out_m = emb.text_to_embedding(2, 2, trace=True)
    doc_m = _get_trace(out_m, emb)
    assert doc_m is not None
    out_full = emb.text_to_embedding(2, 2, trace="full")
    doc_f = _get_trace(out_full, emb)
    assert doc_f is not None and doc_f.get("level") == "full"
    # full records failed predicate evaluations as well
    fm = doc_f.get("events") or []
    mm = doc_m.get("events") or []
    assert len(fm) >= len(mm), (len(fm), len(mm))
    assert any(e.get("matched") is False for e in fm), "full trace should record failed predicates"
    if mm:
        assert all(e.get("matched") is True for e in mm), "matched level records matched events only"


def test_trace_determinism_and_suppressed_events():
    _need_full()
    emb = H.require_v3_embedder("hafs")
    a = _get_trace(emb.text_to_embedding(10, 51, trace="full"), emb)
    b = _get_trace(emb.text_to_embedding(10, 51, trace="full"), emb)
    assert json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(
        b, sort_keys=True, ensure_ascii=False
    )
    # If suppression occurred, the suppressed_by reference is consistent.
    suppressed = [e for e in (a.get("events") or []) if e.get("suppressed_by")]
    for ev in suppressed:
        assert ev.get("matched") is True
        winner = e_same = [
            x
            for x in a.get("events", [])
            if x.get("rule_id") == ev["suppressed_by"]
            and x.get("token_idx") == ev.get("token_idx")
            and x.get("stage") == ev.get("stage")
            and x.get("matched") is True
        ]
        assert winner, f"suppressed_by {ev['suppressed_by']} has no winner event"
    summary = a.get("summary") or {}
    assert summary.get("suppressed", 0) >= len(suppressed)


def test_trace_engine_info_matches_embedder():
    _need_full()
    emb = H.require_v3_embedder("hafs")
    out = emb.text_to_embedding(1, 1, trace="matched")
    doc = _get_trace(out, emb)
    ei = doc.get("engine_info") or {}
    info = getattr(emb, "engine_info", None)
    if isinstance(info, dict):
        for key in ("engine_version", "rule_set_version", "layout_version", "profile_id"):
            if key in info:
                assert ei.get(key) == info[key], (key, ei.get(key), info[key])
        if info.get("rulepack_sha256"):
            assert ei.get("rulepack_sha256") == info["rulepack_sha256"]


def test_trace_golden_snapshots_present_and_valid():
    gdir = H.REPO_ROOT / "test" / "golden" / "engine" / "trace"
    if not gdir.is_dir():
        pytest.skip("blocked: test/golden/engine/trace snapshots not produced yet")
    files = sorted(gdir.glob("*.json"))
    assert len(files) >= 6, f"expected >=6 trace snapshots, found {[p.name for p in files]}"
    for path in files:
        if path.name == "manifest.json":
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") == "tajweed-trace-golden/1" and isinstance(doc.get("trace"), dict):
            doc = doc["trace"]
        assert doc.get("schema") == H.TRACE_SCHEMA_VERSION, path
        assert "events" in doc and "summary" in doc, path
    # Named representative ayat: 2:2, 2:62, 10:51, 11:41, 2:25, 1:1
    names = " ".join(p.name for p in files)
    for sura, ayah_no in ((2, 2), (2, 62), (10, 51), (11, 41), (2, 25), (1, 1)):
        assert (
            f"{sura}_{ayah_no}" in names or f"{sura}-{ayah_no}" in names or f"{sura}:{ayah_no}" in names
        ), f"no golden trace snapshot for {sura}:{ayah_no} in {[p.name for p in files]}"
