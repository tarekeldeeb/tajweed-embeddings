"""Pure harness tests for the v2-vs-v3 diff + allowlist machinery.

These do not require the v3 implementation and run on the captured v2.3.1
snapshot today.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import _helpers as H


pytestmark = pytest.mark.skipif(
    not H.SNAPSHOT_DIR.exists(),
    reason="v2.3.1 extended snapshot missing",
)


def _load_warsh():
    doc, arrays = H.dv.load_v2_profile(H.SNAPSHOT_DIR, "warsh")
    letters = list("ءأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهـوىئٰٱۥۦ")
    return doc, arrays, letters


def test_self_diff_is_empty():
    doc, arrays, letters = _load_warsh()
    events = H.dv._compare_canaries(
        "warsh", doc, arrays, doc, arrays, doc["layout"], doc["layout"], letters
    )
    assert events == []
    for sura in ("1", "2", "110"):
        assert H.dv._sura_events("warsh", int(sura), doc["suras"][sura], doc["suras"][sura],
                                 doc["layout"]["rule_names"]) == []


def _flip_rule(arr: np.ndarray, layout: dict, token: int, rule: str) -> np.ndarray:
    out = arr.copy()
    rs = layout["idx_rule_start"]
    j = layout["rule_names"].index(rule)
    out[token, rs + j] = 0 if out[token, rs + j] else 1
    return out


def test_vector_diff_events_localise_each_slice():
    doc, arrays, letters = _load_warsh()
    layout = doc["layout"]
    v2 = arrays["primary_2_2"]
    v3 = _flip_rule(v2, layout, 0, "madd_2")
    # also flip a haraka bit on token 0 and a letter on token 1
    hs = layout["idx_haraka_start"]
    v3 = v3.copy()
    v3[0, hs : hs + layout["n_harakat"]] = 0
    v3[0, hs] = 1
    v3[1, : layout["n_letters"]] = 0
    v3[1, 0] = 1
    events = H.dv.compare_arrays_to_events(
        "warsh", 2, 2, v2, v3, layout, letters, words_v3=doc["canaries"]["2_2"]["words"]
    )
    by_slice = {(e["slice"], e.get("rule"), e["token"]) for e in events}
    assert ("rules", "madd_2", 0) in by_slice
    assert ("haraka", None, 0) in by_slice
    assert ("letters", None, 1) in by_slice
    rule_ev = next(e for e in events if e["slice"] == "rules")
    assert rule_ev["kind"] == "vector_diff"
    assert rule_ev["before"] in (True, False) and rule_ev["after"] != rule_ev["before"]
    assert rule_ev["sura"] == 2 and rule_ev["ayah"] == 2
    assert rule_ev["word"] is not None


def test_sura_events_attribute_rule_count_deltas():
    doc, _, _ = _load_warsh()
    v2 = doc["suras"]["1"]
    v3 = json.loads(json.dumps(v2))
    v3["primary_sha256"] = "0" * 64
    v3["slice_sha256"]["rules"] = "1" * 64
    v3["rule_counts_primary"]["madd_2"] = v3["rule_counts_primary"].get("madd_2", 0) + 3
    events = H.dv._sura_events("warsh", 1, v2, v3, doc["layout"]["rule_names"])
    assert len(events) == 1
    ev = events[0]
    assert ev["kind"] == "sura_hash" and ev["slice"] == "rules" and ev["rule"] == "madd_2"
    assert ev["delta"] == 3


def _norm(raw, *, default=H.dv.EXTENDED_RIWAYAT, source="test.json", index=0):
    return H.dv.normalize_allowlist_entry(
        raw, default_profiles=default, source=source, index=index
    )


def test_allowlist_matching_semantics():
    # rule_id prefix maps to vector rule family
    e = _norm({"profile": "warsh", "rule_id": "madd_2.allah_lam", "defect_id": "E-01"})
    ev_rule = {"kind": "vector_diff", "profile": "warsh", "sura": 1, "ayah": 1,
               "token": 5, "slice": "rules", "rule": "madd_2"}
    assert H.dv.entry_matches_event(e, ev_rule) == (True, False)
    ev_other = dict(ev_rule, rule="ikhfa")
    assert H.dv.entry_matches_event(e, ev_other) == (False, False)
    # sura/slice hash event with rule attribution
    ev_sura = {"kind": "sura_hash", "profile": "warsh", "sura": 1,
               "stream": "primary", "slice": "rules", "rule": "madd_2", "delta": 3}
    assert H.dv.entry_matches_event(e, ev_sura)[0] is True
    # wrong sura rejected when locator-scoped
    e_loc = _norm({"profile": "warsh", "fixture": "11_41", "defect_id": "E-01"})
    assert H.dv.entry_matches_event(e_loc, ev_rule)[0] is False
    ev_11 = dict(ev_rule, sura=11, ayah=41)
    assert H.dv.entry_matches_event(e_loc, ev_11)[0] is True
    # sura-level event in fixture sura matches coarsely
    ok, coarse = H.dv.entry_matches_event(
        e_loc, {"kind": "sura_hash", "profile": "warsh", "sura": 11, "slice": "haraka"}
    )
    assert ok is True and coarse is True
    # kind filter
    e_face = _norm({"profile": "all", "kind": "face_diff", "sura": 2})
    assert H.dv.entry_matches_event(
        e_face, {"kind": "face_diff", "profile": "hafs", "sura": 2, "ayah": 6}
    )[0] is True
    assert H.dv.entry_matches_event(
        e_face, {"kind": "vector_diff", "profile": "hafs", "sura": 2, "ayah": 6}
    )[0] is False
    # stream & token constraints
    e_stop = _norm({"profile": "hafs", "stream": "stop", "token": 3})
    assert H.dv.entry_matches_event(
        e_stop, {"kind": "vector_diff", "profile": "hafs", "sura": 1, "ayah": 1,
                 "stream": "stop", "token": 3}
    )[0] is True
    assert H.dv.entry_matches_event(
        e_stop, {"kind": "vector_diff", "profile": "hafs", "sura": 1, "ayah": 1,
                 "stream": "primary", "token": 3}
    )[0] is False
    # letter constraint uses v2/v3 letters
    e_let = _norm({"profile": "all", "letter": "ر"})
    assert H.dv.entry_matches_event(
        e_let, {"kind": "vector_diff", "profile": "hafs", "letter_v2": "ر", "letter_v3": "ل"}
    )[0] is True


def test_allowlist_accounting_unlisted_and_stale():
    entries = [
        _norm({"profile": "warsh", "rule": "madd_2"}, index=0),
        _norm({"profile": "warsh", "rule": "madd_6"}, index=1),  # stale
        _norm({"profile": "warsh", "rule": "sakt", "allow_empty": True}, index=2),
        _norm({"profile": "ishaq", "rule": "taqlil"}, index=3),  # other profile
    ]
    acc = H.dv.ProfileAccumulator("warsh", "extended", entries)
    acc.add_events(
        [
            {"kind": "vector_diff", "profile": "warsh", "sura": 1, "ayah": 1,
             "token": 0, "slice": "rules", "rule": "madd_2"},
            {"kind": "vector_diff", "profile": "warsh", "sura": 1, "ayah": 1,
             "token": 1, "slice": "rules", "rule": "ikhfa"},
        ]
    )
    summary = acc.finish()
    assert summary["events_total"] == 2
    assert summary["matched"] == 1
    assert summary["unlisted"] == 1
    stale = summary["stale_entries"]
    assert len(stale) == 1
    assert stale[0]["index"] == 1
    # allow_empty entry is never stale; other-profile entry is not evaluated here
    assert all(e["index"] != 2 for e in stale)
    assert all(e["source"] == "test.json" for e in stale)
    # unlisted group carries the event signature
    assert summary["unlisted_group_count"] == 1
    assert summary["unlisted_groups"][0]["count"] == 1
    # stale check can be skipped (bounded CI mode)
    acc2 = H.dv.ProfileAccumulator("warsh", "extended", entries)
    acc2.add_events(
        [{"kind": "vector_diff", "profile": "warsh", "sura": 1, "ayah": 1,
          "token": 0, "slice": "rules", "rule": "madd_2"}]
    )
    s2 = acc2.finish(check_stale=False)
    assert s2["stale_entries"] == [] and s2["stale_check_skipped"] is True


def test_allowlist_loader_formats(tmp_path):
    p1 = tmp_path / "allowlist_hafs_v3_vs_v2.json"
    p1.write_text(json.dumps({"schema": "x", "entries": [
        {"rule_id": "sakt.four_hafs", "defect_id": "H-10", "description": "sakt"},
        {"profile": "warsh", "rule": "madd_2"},
    ]}), encoding="utf-8")
    p2 = tmp_path / "allowlist_custom.json"
    p2.write_text(json.dumps([
        {"sura": 11, "ayah": 41, "defect": "H-06"},
    ]), encoding="utf-8")
    entries, files = H.dv.load_allowlists([p1, p2])
    assert [f["exists"] for f in files] == [True, True]
    assert len(entries) == 3
    # filename containing "hafs" defaults missing profile to hafs only
    assert entries[0]["profiles"] == {"hafs"}
    assert entries[0]["defect_id"] == "H-10"
    assert entries[0]["rule_families"] == {"sakt", "sakt.four_hafs"}
    assert entries[1]["profiles"] == {"warsh"}
    # unknown filename defaults to all profiles; locator parsed to sura set
    assert 11 in entries[2]["suras"]
    assert (11, 41) in entries[2]["locators"]
    assert entries[2]["defect_id"] == "H-06"


def test_extract_manifest_file_hashes_shapes():
    h = "a" * 64
    m1 = {"files": {"rulepack.json.gz": h}}
    assert H.vv._extract_manifest_file_hashes(m1)["rulepack.json.gz"] == h
    m2 = {"files": {"rulepack.json.gz": {"sha256": h}}}
    assert H.vv._extract_manifest_file_hashes(m2)["rulepack.json.gz"] == h
    m3 = {"files": [{"path": "text/hafs.json.gz", "sha256": h}]}
    assert H.vv._extract_manifest_file_hashes(m3)["text/hafs.json.gz"] == h
    m4 = {"rulepack_sha256": h}  # scalar, not a file entry
    assert H.vv._extract_manifest_file_hashes(m4) == {}


@pytest.mark.skipif(H.v3_available(), reason="v3 is now available; unavailable-path check is obsolete")
def test_scripts_report_unavailable_cleanly(tmp_path):
    report = tmp_path / "sweep.json"
    p = H.run_script("sweep_v3.py", "--allow-unavailable", "--json", str(report))
    assert p.returncode == 0, p.stderr
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["status"] == "UNAVAILABLE" and data["unavailable"]
    assert "UNAVAILABLE" in p.stdout

    rc, diff_rep = H.dv.run_diff(allow_unavailable=True)
    assert rc == 0 and diff_rep["status"] == "UNAVAILABLE"
    rc2, diff_rep2 = H.dv.run_diff(allow_unavailable=False)
    assert rc2 == 3 and diff_rep2["status"] == "UNAVAILABLE"

    rc_v, ver_rep = H.vv.run_verify(allow_unavailable=True, skip_build_checks=True, skip_offline=True)
    assert rc_v == 0 and ver_rep["status"] == "UNAVAILABLE"
    assert all(c["status"] == "UNAVAILABLE" for c in ver_rep["checks"])


def test_capture_snapshot_refuses_overwrite():
    p = H.run_script("capture_v23_snapshot.py")
    assert p.returncode == 1
    assert "already exists" in (p.stdout + p.stderr)


@pytest.mark.skipif(not H.v3_available(), reason="only meaningful on a v3 checkout")
def test_capture_v23_refuses_v3_baseline(tmp_path):
    out = tmp_path / "snap"
    p = H.run_script(
        "capture_v23_snapshot.py", "--update", "--out", str(out), timeout=60
    )
    assert p.returncode == 1
    assert "must run on the v2.3.1 baseline" in p.stderr
    assert not out.exists(), "guard must not write anything on a v3 checkout"
