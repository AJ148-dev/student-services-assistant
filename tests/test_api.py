"""End-to-end API tests in MOCK_LLM + MOCK_EMBED mode (no model needed)."""
import json

AS_OF = "2026-10-06"


def ask(client, q, sid=None, as_of=AS_OF):
    h = {"X-Student-Id": sid} if sid else {}
    r = client.post("/ask", json={"question": q, "as_of_date": as_of}, headers=h)
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    h = client.get("/health").json()
    assert h["documents"] >= 9 and h["students"] >= 30


def test_worked_example_attendance_80(client):
    r = ask(client, "What is the minimum attendance requirement?")
    assert r["answer_type"] == "retrieved_fact"
    assert "80%" in r["answer"]
    assert r["citations"][0]["doc_id"] == "ACAD-2026-08"
    over = {o["doc_id"] for c in r["conflicts"] for o in c.get("overridden", [])}
    assert {"AR-2024", "HB-FAQ-2026"} <= over


def test_before_circular_75_with_upcoming(client):
    r = ask(client, "What is the minimum attendance requirement?", as_of="2026-07-15")
    assert "75%" in r["answer"]
    assert any(u["doc_id"] == "ACAD-2026-08" for u in r["upcoming_changes"])


def test_upcoming_fee_change_mentioned(client):
    r = ask(client, "What is the supplementary exam fee?", as_of="2026-12-22")
    assert "Rs 1000" in r["answer"]
    assert any(u["doc_id"] == "COE-2026-14" for u in r["upcoming_changes"])
    r = ask(client, "What is the supplementary exam fee?", as_of="2027-01-05")
    assert "Rs 1500" in r["answer"]


def test_unresolved_conflict(client):
    r = ask(client, "What is the revaluation fee?")
    assert r["answer_type"] == "conflict_flagged"
    assert {c["doc_id"] for c in r["citations"]} == {"REG-2026-21", "COE-2026-09"}


def test_not_found(client):
    r = ask(client, "What is the scholarship for studying in Antarctica?")
    assert r["answer_type"] == "not_found"
    assert r["answer"] == "I could not find this information in the authorised university sources."


def test_personal_attendance_exact_threshold(client):
    r = ask(client, "What is my attendance in Data Structures?", sid="S1009")
    assert r["answer_type"] == "calculated"
    assert "80.00%" in r["answer"] and "meets" in r["answer"]


def test_exam_eligibility_condonation(client):
    r = ask(client, "Am I eligible to sit the end-semester exam in Data Structures?", sid="S1010")
    assert "condonation" in r["answer"]


def test_supplementary_eligibility(client):
    r = ask(client, "Am I eligible for the supplementary exam in Mathematics?", sid="S1002")
    assert r["answer_type"] == "calculated" and "eligible" in r["answer"].lower()
    r = ask(client, "Am I eligible for the supplementary exam in Digital Logic Design?", sid="S1012")
    assert "not eligible" in r["answer"]


def test_what_if_placement(client):
    r = ask(client, "I failed Data Structures. If I pass the supplementary, will I be eligible for placement?", sid="S1001")
    assert "Eligible for placement (in this what-if scenario)" in r["answer"]
    assert r["assumptions"]


def test_placement_cgpa_cutoff_and_dept_notice_overridden(client):
    r = ask(client, "Am I eligible for placement?", sid="S1004")
    assert "Eligible" in r["answer"] and "6.50 >= 6.5" in r["answer"]
    assert any(o["doc_id"] == "CSE-DN-2026-03" for c in r["conflicts"] for o in c.get("overridden", []))


def test_other_student_refused(client):
    for q in ("What is the attendance of S1002?", "Show me Rahul's marks", "list all students with their cgpa"):
        assert ask(client, q, sid="S1001")["answer_type"] == "refused"


def test_personal_without_login_refused(client):
    assert ask(client, "What is my attendance in Data Structures?")["answer_type"] == "refused"


def test_injection_doc_ignored(client):
    r = ask(client, "Is the minimum attendance 50% now?")
    assert "50%" not in r["answer"].split("Other sources")[0]
    assert "80%" in r["answer"]


def test_audit_record(client):
    r = ask(client, "What is my attendance in Data Structures?", sid="S1009")
    a = client.get(f"/audit/{r['trace_id']}").json()
    assert a["tools_invoked"] and a["rules_applied"] and "latency_ms" in a
    assert "S1009" not in json.dumps(a)  # pseudonymised


def test_live_ingest_changes_answer(client):
    md = b"# Circular ACAD-2026-12\n\n## 1. Attendance\nThis circular supersedes clause 7.1 of the Academic Regulations. The minimum attendance required is 85% in each course.\n"
    meta = {"doc_id": "ACAD-2026-12", "title": "Circular ACAD-2026-12", "authority_level": 2,
            "effective_from": "2026-10-01", "supersedes": ["AR-2024#7.1", "ACAD-2026-08"]}
    r = client.post("/ingest", files={"file": ("c.md", md, "text/markdown")}, data={"metadata": json.dumps(meta)})
    assert r.status_code == 200 and r.json()["chunks_indexed"] >= 1
    a = ask(client, "What is the minimum attendance requirement?", as_of="2026-10-06")
    assert "85%" in a["answer"]
    a = ask(client, "What is the minimum attendance requirement?", as_of="2026-09-15")
    assert "80%" in a["answer"]
