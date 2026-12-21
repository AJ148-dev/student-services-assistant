from app.precedence import Scope, resolve, applicability, chunk_status


def doc(doc_id, level, eff, to=None, supersedes=None, prog=None, batch=None):
    return {"doc_id": doc_id, "title": doc_id, "authority_level": level, "effective_from": eff,
            "effective_to": to, "supersedes": supersedes or [],
            "programme_scope": prog or ["ALL"], "batch_scope": batch or ["ALL"]}


def rule(doc_id, value, section=None):
    return {"rule_key": "min_attendance_pct", "value": value, "doc_id": doc_id,
            "section": section, "quote": "", "page": None}


def test_annex_a_worked_example():
    docs = {
        "AR": doc("AR", 1, "2024-07-01"),
        "ACAD-2026-08": doc("ACAD-2026-08", 2, "2026-08-01", supersedes=["AR#7.1"]),
        "FAQ": doc("FAQ", 4, "2026-09-15"),
    }
    cands = [rule("AR", 75, "7.1"), rule("ACAD-2026-08", 80, "2"), rule("FAQ", 65, "Q3")]
    r = resolve(cands, docs, "2026-10-06")
    assert r.status == "resolved" and r.winner["value"] == 80
    reasons = {c["doc_id"]: c["reason"] for c in r.conflicts}
    assert reasons["AR"].startswith("superseded")
    assert reasons["FAQ"] == "lower authority"


def test_before_circular_is_effective_it_is_upcoming():
    docs = {"AR": doc("AR", 1, "2024-07-01"),
            "C": doc("C", 2, "2026-08-01", supersedes=["AR#7.1"])}
    r = resolve([rule("AR", 75, "7.1"), rule("C", 80)], docs, "2026-07-15")
    assert r.winner["value"] == 75
    assert [u["doc_id"] for u in r.upcoming] == ["C"]


def test_supersession_only_from_level_1_or_2():
    docs = {"AR": doc("AR", 1, "2024-07-01"),
            "DEPT": doc("DEPT", 3, "2026-09-01", supersedes=["AR"])}
    r = resolve([rule("AR", 75, "7.1"), rule("DEPT", 60)], docs, "2026-10-01")
    assert r.winner["doc_id"] == "AR"


def test_supersession_is_clause_specific():
    docs = {"AR": doc("AR", 1, "2024-07-01"),
            "C": doc("C", 2, "2026-08-01", supersedes=["AR#7.1"])}
    # clause 8.2 of AR is not superseded, and AR outranks C on authority
    r = resolve([rule("AR", 40, "8.2"), rule("C", 35)], docs, "2026-10-01")
    assert r.winner["doc_id"] == "AR"


def test_authority_beats_recency():
    docs = {"AR": doc("AR", 1, "2020-01-01"), "FAQ": doc("FAQ", 4, "2026-12-01")}
    r = resolve([rule("AR", 75), rule("FAQ", 65)], docs, "2026-12-10")
    assert r.winner["doc_id"] == "AR"


def test_recency_within_same_level():
    docs = {"C1": doc("C1", 2, "2025-01-01"), "C2": doc("C2", 2, "2026-01-01")}
    r = resolve([rule("C1", 1000), rule("C2", 1200)], docs, "2026-06-01")
    assert r.winner["doc_id"] == "C2"


def test_unresolved_conflict_flagged():
    docs = {"C1": doc("C1", 2, "2026-07-01"), "C2": doc("C2", 2, "2026-07-01")}
    r = resolve([rule("C1", 500), rule("C2", 750)], docs, "2026-08-01")
    assert r.status == "conflict_flagged" and len(r.tied) == 2


def test_level5_never_overrides():
    docs = {"POST": doc("POST", 5, "2026-12-01")}
    r = resolve([rule("POST", 50)], docs, "2026-12-10")
    assert r.status == "not_found" and r.informational


def test_scope_programme_and_batch():
    docs = {"AR": doc("AR", 1, "2024-07-01"),
            "MTECH": doc("MTECH", 2, "2025-01-01", prog=["M.Tech CSE"], supersedes=["AR"])}
    btech = Scope("B.Tech CSE", 2024)
    r = resolve([rule("AR", 75), rule("MTECH", 85)], docs, "2026-01-01", btech)
    assert r.winner["doc_id"] == "AR"
    r = resolve([rule("AR", 75), rule("MTECH", 85)], docs, "2026-01-01", Scope("M.Tech CSE", 2025))
    assert r.winner["doc_id"] == "MTECH"


def test_expired_document():
    d = doc("OLD", 2, "2023-01-01", to="2024-01-01")
    assert applicability(d, "2025-01-01", None) == "expired"


def test_chunk_status_superseded_clause():
    docs = {"AR": doc("AR", 1, "2024-07-01"),
            "C": doc("C", 2, "2026-08-01", supersedes=[{"doc_id": "AR", "section": "7"}])}
    assert chunk_status({"doc_id": "AR", "section": "7.1"}, docs, "2026-10-01", None)[0] == "superseded"
    assert chunk_status({"doc_id": "AR", "section": "8.1"}, docs, "2026-10-01", None)[0] == "applicable"


def test_naive_mode_picks_latest():
    docs = {"AR": doc("AR", 1, "2024-07-01"), "FAQ": doc("FAQ", 4, "2026-09-15")}
    r = resolve([rule("AR", 75), rule("FAQ", 65)], docs, "2026-10-06", mode="naive")
    assert r.winner["doc_id"] == "FAQ"


def test_rule_evidence_rejects_mislabelled_llm_rules():
    from app.rules import _plausible
    assert _plausible("min_attendance_pct", 80, "a minimum attendance of 80% of the classes held")
    assert not _plausible("min_attendance_pct", 40, "a minimum of 40 marks out of 100 in total")
    assert not _plausible("revaluation_fee_per_course", 10, "revaluation must be made within 10 days")
    assert _plausible("revaluation_fee_per_course", 750, "The revaluation fee is Rs 750 per course.")
    assert _plausible("supplementary_fee_per_course", 1000, "The supplementary examination fee is Rs 1,000 per course.")
    assert _plausible("placement_min_cgpa", 6.5, "minimum CGPA of 6.5 at the time of registration for placement drives")


def test_not_yet_effective_doc_is_not_reported_as_conflict():
    docs = {"AR": doc("AR", 1, "2024-07-01"), "POST": doc("POST", 5, "2026-11-01"), "C": doc("C", 2, "2027-01-01")}
    r = resolve([rule("AR", 75), rule("POST", 50), rule("C", 85)], docs, "2026-10-06")
    assert r.winner["doc_id"] == "AR" and r.conflicts == []
    assert [u["doc_id"] for u in r.upcoming] == ["C"]
