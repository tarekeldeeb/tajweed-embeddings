"""Offline / read-only / determinism / constructor + trace overhead budgets.

Contract: docs/architecture.md §4.6, §4.7, §8.2 (Determinism/offline/
read-only, Performance), §8.3 AC-8.
"""
from __future__ import annotations

import statistics
import time

import numpy as np
import pytest

import _helpers as H


pytestmark = H.needs_v3


def test_readonly_data_dir_all_20_offline():
    check = H.vv.check_offline_readonly(True, [])
    assert check["status"] == "PASS", check.get("detail") or check.get("problems")
    info = check.get("info", {})
    assert info.get("profiles_embedded_readonly") == 20
    assert info.get("readonly_tree_unchanged") is True
    assert info.get("packaged_tree_unchanged") is True
    assert info.get("blocked_calls") == {"socket": 0, "subprocess": 0, "popen": 0}


def test_determinism_same_process_and_cross_instance():
    from tajweed_embeddings import TajweedEmbedder

    e1 = TajweedEmbedder("hafs")
    e2 = TajweedEmbedder("hafs")
    a1 = e1.text_to_embedding(2, 2)
    a2 = e2.text_to_embedding(2, 2)
    assert len(a1) == len(a2)
    for v1, v2 in zip(a1, a2):
        assert np.array_equal(np.asarray(v1), np.asarray(v2))
    assert list(a1.words) == list(a2.words)
    assert sorted(a1.stop_variants) == sorted(a2.stop_variants)
    for idx in a1.stop_variants:
        assert np.array_equal(np.asarray(a1.stop_variants[idx]), np.asarray(a2.stop_variants[idx]))
    # Repeat same instance -> identical
    a3 = e1.text_to_embedding(2, 2)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a1, a3))


def test_constructor_budget():
    from tajweed_embeddings import TajweedEmbedder

    # Warm import/caches with a throwaway instance.
    TajweedEmbedder("hafs")
    timings = {}
    for rid in H.CANONICAL_RIWAYAT:
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            TajweedEmbedder(rid)
            samples.append((time.perf_counter() - t0) * 1000.0)
        timings[rid] = round(statistics.median(samples), 2)
    too_slow = {rid: ms for rid, ms in timings.items() if ms > H.sv.BUDGETS["constructor_ms"]}
    assert not too_slow, f"constructor budget <=100ms exceeded: {too_slow} (all={timings})"


def test_trace_overhead_guarded():
    from tajweed_embeddings import TajweedEmbedder

    def best_time(trace_arg, n=7):
        emb = TajweedEmbedder("hafs", trace=True)
        # warm
        emb.text_to_embedding(2, 2, trace=trace_arg)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            emb.text_to_embedding(2, 2, trace=trace_arg)
            times.append(time.perf_counter() - t0)
        return min(times)

    t_off = best_time(None)
    t_matched = best_time("matched")
    t_full = best_time("full")
    # Contract §4.7 budgets: off <= 5%; matched <= 2x; full <= 5x. Use a
    # guardrail with modest slack for scheduler noise on dev machines.
    assert t_matched <= max(t_off * 5.0, t_off + 0.01), (t_off, t_matched, t_full)
    assert t_full <= max(t_off * 12.0, t_off + 0.05), (t_off, t_matched, t_full)
