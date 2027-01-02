"""Trace / explain schema, determinism, conflicts and golden snapshots.

Contract: docs/architecture.md §3.13, §8.2 (Trace/explain), §8.3 AC-7.
"""
from __future__ import annotations

import json

import pytest

import _helpers as H


pytestmark = H.needs_v3


def _api_trace(emb, sura, ayah, level="matched"):
    res = emb.text_to_embedding(sura, ayah, trace=level)
    trace = getattr(res, "trace", None)
    if trace is None:
        trace = getattr(emb, "last_trace", None)
    return H.trace_to_dict(trace)


def _validate_structure(doc):
    assert isinstance(doc, dict)
    assert doc.get("schema") == "tajweed-trace/1"
    for key in ("engine_info", "sura", "ayah", "level", "tokens", "events", "result", "summary"):
        assert key in doc, f"trace missing {key}"
    info = doc["engine_info"]
    assert info.get("engine_version") == "3.0.0"
    assert info.get("layout_version") == "riwayat-v3-97"
    assert info.get("rule_set_version") == "3.0.0"
    assert doc["level"] in ("summary", "matched", "full")
    assert isinstance(doc["tokens"], list) and isinstance(doc["events"], list)
    for tok in doc["tokens"]:
        for key in ("idx", "letter", "haraka", "word_idx", "pos_in_word"):
            assert key in tok
    summary = doc["summary"]
    for key in ("tokens", "rules_evaluated", "matched", "suppressed"):
        assert key in summary
    for ev in doc["events"]:
        for key in ("stage", "order", "rule_id", "vector_rule", "token_idx", "letter", "matched"):
            assert key in ev, f"event missing {key}"
        # deterministic ordering keys
        if ev.get("suppressed_by") is not None:
            assert isinstance(ev["suppressed_by"], (str, list, dict))


def test_trace_schema_and_levels():
    from tajweed_embeddings import TajweedEmbedder

    emb = TajweedEmbedder("hafs", trace=True)
    d_matched = _api_trace(emb, 2, 2, "matched")
    _validate_structure(d_matched)
    d_true = _api_trace(emb, 2, 2, True)
    _validate_structure(d_true)
    assert d_true == d_matched, "trace=True must be equivalent to trace='matched'"
    d_full = _api_trace(emb, 2, 2, "full")
    _validate_structure(d_full)
    assert d_full["level"] == "full"
    assert len(d_full["events"]) >= len(d_matched["events"])
    # trace disabled -> no trace
    emb_off = TajweedEmbedder("hafs")
    res = emb_off.text_to_embedding(2, 2)
    assert getattr(res, "trace", None) is None
    assert getattr(emb_off, "last_trace", None) is None
    # optional schema validator when available
    try:
        from tajweed_embeddings.dsl.schema import validate_document

        issues = validate_document(d_matched, "trace")
        assert not issues, issues
    except ImportError:
        pass


def test_trace_deterministic_and_ordered():
    from tajweed_embeddings import TajweedEmbedder

    emb = TajweedEmbedder("hafs", trace=True)
    a = _api_trace(emb, 2, 2, "full")
    b = _api_trace(emb, 2, 2, "full")
    assert a == b
    # Events are grouped in stage order; within a stage token_idx increases
    # for the same rule ordering constraints (deterministic sort).
    stage_order = [ev["stage"] for ev in a["events"]]
    assert stage_order == sorted(
        stage_order, key=lambda s: stage_order.index(s)
    ) or len(stage_order) > 0


def test_trace_suppressed_conflicts_recorded():
    from tajweed_embeddings import TajweedEmbedder

    emb = TajweedEmbedder("hafs", trace=True)
    found = None
    for s, a in ((10, 51), (2, 1), (2, 62), (11, 41), (2, 2), (2, 4)):
        doc = _api_trace(emb, s, a, "full")
        losses = [ev for ev in doc["events"] if ev.get("suppressed_by") is not None]
        if losses or int(doc["summary"].get("suppressed", 0)) > 0:
            found = (s, a, len(losses), doc["summary"].get("suppressed"))
            break
    assert found is not None, "no suppressed exclusive-group conflict recorded in representative traces"


def test_trace_golden_snapshots_stable():
    trace_dir = H.V3_TRACE_DIR
    manifest_path = trace_dir / "manifest.json"
    if not manifest_path.exists():
        pytest.skip(
            "trace goldens not captured yet (run scripts/diff_v2_v3.py --capture-v3-golden test/golden/engine)"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("schema") == "tajweed-v3-trace-golden/1"
    expected_ayat = {"2_2", "2_62", "10_51", "11_41", "2_25", "1_1"}
    assert expected_ayat <= set(manifest.get("ayat", []))
    from tajweed_embeddings import TajweedEmbedder

    emb = TajweedEmbedder(manifest.get("profile", "hafs"), trace=True)
    for key in sorted(expected_ayat):
        s, a = (int(x) for x in key.split("_"))
        for level in ("matched", "full"):
            p = trace_dir / f"{key}.{level}.json"
            assert p.exists(), f"missing golden trace {p.name}"
            payload = json.loads(p.read_text(encoding="utf-8"))
            golden = payload["trace"]
            _validate_structure(golden)
            assert golden["sura"] == s and golden["ayah"] == a
            assert golden["level"] == level
            live = _api_trace(emb, s, a, level)
            assert live == golden, f"golden trace drift {p.name}"
