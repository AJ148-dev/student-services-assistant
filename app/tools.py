"""Deterministic tools over SQLite + the rule registry. No LLM arithmetic or
judgement happens here. The student_id is always injected by the server from
the X-Student-Id header; the LLM can never choose it.

Each tool returns {"tool", "input", "output", "summary", "rules", "upcoming", "conflicts"}
where `summary` is a deterministic plain-language sentence (answer part type
"calculation") and `rules` are the cited clauses behind every threshold."""
from __future__ import annotations

import difflib
import math
import re
from typing import Optional

from app import db, rules
from app.precedence import Scope

# Non-numeric eligibility logic and the clause it implements (shown as a citation).
LOGIC_CLAUSES = {
    "supplementary_eligibility": ("AR-2024", "9.1"),
    "detention": ("AR-2024", "7.2"),
    "cleared_backlog": ("TPO-2025", "3.3"),
}


class ToolError(Exception):
    pass


# ---------------------------------------------------------------- helpers
def _student(sid: str) -> dict:
    with db.session() as c:
        r = c.execute("SELECT * FROM students WHERE student_id = ?", (sid,)).fetchone()
    if not r:
        raise ToolError(f"student {sid} not found")
    return dict(r)


def scope_for(sid: Optional[str]) -> Optional[Scope]:
    if not sid:
        return None
    s = _student(sid)
    return Scope(s["programme"], s["batch_year"])


def citation_for_rule(rule: dict, docs: Optional[dict] = None) -> dict:
    docs = docs or db.all_documents()
    d = docs.get(rule["doc_id"], {})
    return {"doc_id": rule["doc_id"], "title": d.get("title"), "section": rule.get("section"),
            "page": rule.get("page"), "version": d.get("version"), "effective_from": d.get("effective_from"),
            "authority_level": d.get("authority_level"), "quote": rule.get("quote")}


def citation_for_clause(doc_id: str, section: str) -> Optional[dict]:
    docs = db.all_documents()
    if doc_id not in docs:
        return None
    from app import vectorstore
    got = vectorstore.collection().get(where={"$and": [{"doc_id": doc_id}, {"section": section}]})
    quote = (got["documents"][0][:300] if got and got["documents"] else None)
    page = (got["metadatas"][0].get("page") or None) if got and got["metadatas"] else None
    return citation_for_rule({"doc_id": doc_id, "section": section, "page": page, "quote": quote}, docs)


def rule_value(key: str, as_of: str, scope: Optional[Scope], ctx: dict) -> Optional[float]:
    """Resolve a threshold through the precedence policy and record its provenance in ctx."""
    res = rules.get_rule(key, as_of, scope)
    docs = db.all_documents()
    ctx.setdefault("resolutions", {})[key] = res
    if res.status == "conflict_flagged":
        ctx.setdefault("unresolved", []).append({"rule_key": key, "candidates": [citation_for_rule(c, docs) | {"value": c["value"]} for c in res.tied]})
        return None
    if not res.winner:
        ctx.setdefault("missing", []).append(key)
        return None
    ctx.setdefault("rules", []).append({"rule_key": key, "value": res.winner["value"],
                                        **citation_for_rule(res.winner, docs)})
    for u in res.upcoming:
        ctx.setdefault("upcoming", []).append({"rule_key": key, "value": u["value"], **citation_for_rule(u, docs)})
    for c in res.conflicts:
        ctx.setdefault("conflicts", []).append({"rule_key": key, **c, "title": docs[c["doc_id"]]["title"]})
    return float(res.winner["value"])


def _pack(tool, inp, out, summary, ctx):
    return {"tool": tool, "input": inp, "output": out, "summary": summary,
            "rules": ctx.get("rules", []), "upcoming": ctx.get("upcoming", []),
            "conflicts": ctx.get("conflicts", []), "unresolved": ctx.get("unresolved", []),
            "missing_rules": ctx.get("missing", []), "logic_citations": ctx.get("logic", [])}


def _logic(ctx, name):
    c = citation_for_clause(*LOGIC_CLAUSES[name])
    if c:
        ctx.setdefault("logic", []).append(c)


def _pct(a: int, h: int) -> float:
    return round(100.0 * a / h, 2)


def _fmt(x: float) -> str:
    return f"{x:g}"


def resolve_course(sid: Optional[str], text: str) -> Optional[str]:
    """Match a course code or name mentioned in the question against the student's programme."""
    with db.session() as c:
        if sid:
            prog = _student(sid)["programme"]
            rows = [dict(r) for r in c.execute("SELECT * FROM courses WHERE programme = ?", (prog,))]
        else:
            rows = [dict(r) for r in c.execute("SELECT * FROM courses")]
    if not text:
        return None
    low = text.lower()
    for r in rows:
        if re.search(rf"\b{re.escape(r['course_code'].lower())}\b", low):
            return r["course_code"]
    for r in sorted(rows, key=lambda r: -len(r["course_name"])):
        if r["course_name"].lower() in low:
            return r["course_code"]
    names = {r["course_name"].lower(): r["course_code"] for r in rows}
    # fuzzy: compare each n-gram window of the question to course names
    words = re.findall(r"[a-z0-9]+", low)
    best, code = 0.0, None
    for name, cc in names.items():
        n = len(name.split())
        for i in range(max(1, len(words) - n + 1)):
            s = difflib.SequenceMatcher(None, " ".join(words[i:i + n]), name).ratio()
            if s > best:
                best, code = s, cc
    if best >= 0.8:
        return code
    # short forms: "maths"/"math" -> the programme's mathematics course; "ds" -> data structures
    alias = {"math": "mathematics", "maths": "mathematics", "ds": "data structures", "dsa": "data structures"}
    for w in words:
        if w in alias:
            for name, cc in names.items():
                if alias[w] in name:
                    return cc
    return None


# ---------------------------------------------------------------- tools
def get_profile(sid: str, **_) -> dict:
    s = _student(sid)
    out = {k: s[k] for k in ("student_id", "programme", "batch_year", "current_semester", "cgpa", "active_backlogs")}
    summary = (f"Programme {s['programme']}, batch {s['batch_year']}, semester {s['current_semester']}, "
               f"CGPA {s['cgpa']:.2f}, active backlogs {s['active_backlogs']}.")
    return _pack("get_profile", {"student_id": sid}, out, summary, {})


def get_attendance(sid: str, as_of: str, course_code: Optional[str] = None, **_) -> dict:
    s = _student(sid)
    ctx: dict = {}
    min_att = rule_value("min_attendance_pct", as_of, Scope(s["programme"], s["batch_year"]), ctx)
    with db.session() as c:
        q = ("SELECT a.*, c.course_name FROM attendance a JOIN courses c USING(course_code) "
             "WHERE a.student_id = ?" + (" AND a.course_code = ?" if course_code else ""))
        rows = [dict(r) for r in c.execute(q, (sid, course_code) if course_code else (sid,))]
    if not rows:
        return _pack("get_attendance", {"student_id": sid, "course_code": course_code},
                     {"records": []}, "No attendance record found for that course.", ctx)
    out, lines = [], []
    for r in rows:
        pct = _pct(r["classes_attended"], r["classes_held"])
        rec = {"course_code": r["course_code"], "course_name": r["course_name"], "classes_held": r["classes_held"],
               "classes_attended": r["classes_attended"], "attendance_pct": pct}
        line = f"{r['course_name']} ({r['course_code']}): {r['classes_attended']}/{r['classes_held']} classes = {pct:.2f}%"
        if min_att is not None:
            rec["meets_minimum"] = pct >= min_att
            line += f" ({'meets' if pct >= min_att else 'below'} the {_fmt(min_att)}% minimum)"
        out.append(rec)
        lines.append(line)
    return _pack("get_attendance", {"student_id": sid, "course_code": course_code, "as_of_date": as_of},
                 {"records": out, "min_attendance_pct": min_att}, "; ".join(lines) + ".", ctx)


def get_results(sid: str, course_code: Optional[str] = None, **_) -> dict:
    with db.session() as c:
        q = ("SELECT r.*, c.course_name, c.credits FROM results r JOIN courses c USING(course_code) "
             "WHERE r.student_id = ?" + (" AND r.course_code = ?" if course_code else ""))
        rows = [dict(r) for r in c.execute(q, (sid, course_code) if course_code else (sid,))]
    lines = [f"{r['course_name']} ({r['course_code']}): internal {r['internal_marks']} + external "
             f"{r['external_marks']} = {r['total_marks']}/100, result {r['result']}" for r in rows]
    return _pack("get_results", {"student_id": sid, "course_code": course_code},
                 {"records": rows}, ("; ".join(lines) + ".") if rows else "No result found for that course.", {})


def check_exam_eligibility(sid: str, as_of: str, course_code: Optional[str] = None, **_) -> dict:
    """End-semester exam eligibility from attendance (AR-2024 §7.1 as amended, §7.3 condonation)."""
    s = _student(sid)
    scope = Scope(s["programme"], s["batch_year"])
    ctx: dict = {}
    min_att = rule_value("min_attendance_pct", as_of, scope, ctx)
    margin = rule_value("attendance_condonation_margin_pct", as_of, scope, ctx)
    if min_att is None:
        return _pack("check_exam_eligibility", {"student_id": sid, "course_code": course_code}, {"decision": "unknown"},
                     "The minimum-attendance rule could not be determined from the authorised sources.", ctx)
    att = get_attendance(sid, as_of, course_code)["output"]["records"]
    decisions, lines = [], []
    for r in att:
        pct = r["attendance_pct"]
        if pct >= min_att:
            d = "eligible"
            why = f"{pct:.2f}% >= {_fmt(min_att)}%"
        elif margin is not None and pct >= min_att - margin:
            d = "eligible_only_with_condonation"
            why = (f"{pct:.2f}% is below {_fmt(min_att)}% but within the {_fmt(margin)}-point condonation margin "
                   f"(floor {_fmt(min_att - margin)}%); needs medical condonation by the Dean (Academics)")
        else:
            d = "not_eligible"
            floor = min_att - margin if margin is not None else min_att
            why = f"{pct:.2f}% is below {_fmt(floor)}%, so the student is detained in this course"
            _logic(ctx, "detention")
        # classes needed (if future classes are all attended) to reach the minimum
        need = 0
        if pct < min_att:
            need = math.ceil((min_att * r["classes_held"] - 100 * r["classes_attended"]) / (100 - min_att)) if min_att < 100 else None
        decisions.append({**r, "decision": d, "consecutive_classes_needed_to_reach_minimum": need})
        lines.append(f"{r['course_name']}: {d.replace('_', ' ')} ({why})" +
                     (f"; attending the next {need} classes in a row would bring it to {_fmt(min_att)}%" if need else ""))
    return _pack("check_exam_eligibility", {"student_id": sid, "course_code": course_code, "as_of_date": as_of},
                 {"decisions": decisions, "min_attendance_pct": min_att, "condonation_margin": margin},
                 "; ".join(lines) + "." if lines else "No attendance record found.", ctx)


def check_supplementary_eligibility(sid: str, as_of: str, course_code: Optional[str] = None, **_) -> dict:
    s = _student(sid)
    scope = Scope(s["programme"], s["batch_year"])
    ctx: dict = {}
    _logic(ctx, "supplementary_eligibility")
    fee = rule_value("supplementary_fee_per_course", as_of, scope, ctx)
    res = get_results(sid, course_code)["output"]["records"]
    if not res:
        return _pack("check_supplementary_eligibility", {"student_id": sid, "course_code": course_code},
                     {"decisions": []}, "No result found for that course.", ctx)
    out, lines = [], []
    for r in res:
        if r["result"] in ("FAIL", "ABSENT"):
            d, why = "eligible", f"result is {r['result']} (grade {'F' if r['result'] == 'FAIL' else 'Ab'})"
        elif r["result"] == "DETAINED":
            d, why = "not_eligible", "detained students cannot take the supplementary exam; re-register for the course"
            _logic(ctx, "detention")
        else:
            d, why = "not_applicable", f"already passed ({r['total_marks']}/100)"
        out.append({"course_code": r["course_code"], "course_name": r["course_name"], "result": r["result"], "decision": d})
        lines.append(f"{r['course_name']}: {d.replace('_', ' ')} - {why}")
    summary = "; ".join(lines) + "."
    if fee is not None and any(o["decision"] == "eligible" for o in out):
        summary += f" Fee: Rs {_fmt(fee)} per course."
    return _pack("check_supplementary_eligibility", {"student_id": sid, "course_code": course_code, "as_of_date": as_of},
                 {"decisions": out, "fee_per_course": fee}, summary, ctx)


def check_placement_eligibility(sid: str, as_of: str, assume_pass: Optional[list[str]] = None, **_) -> dict:
    """Placement eligibility; `assume_pass` lists courses assumed cleared in the supplementary (what-if)."""
    s = _student(sid)
    scope = Scope(s["programme"], s["batch_year"])
    ctx: dict = {}
    min_cgpa = rule_value("placement_min_cgpa", as_of, scope, ctx)
    max_bl = rule_value("placement_max_active_backlogs", as_of, scope, ctx)
    assumptions = []
    backlogs = s["active_backlogs"]
    if assume_pass:
        res = {r["course_code"]: r for r in get_results(sid)["output"]["records"]}
        _logic(ctx, "cleared_backlog")
        for code in assume_pass:
            r = res.get(code)
            if r and r["result"] in ("FAIL", "ABSENT"):
                backlogs -= 1
                assumptions.append(f"You pass the supplementary exam in {r['course_name']} and the result is declared "
                                   "before placement registration, so that backlog is cleared.")
            elif r and r["result"] == "DETAINED":
                assumptions.append(f"{r['course_name']}: you were detained, so you cannot clear it through the "
                                   "supplementary exam; it stays an active backlog.")
            elif r:
                assumptions.append(f"{r['course_name']} is already passed; no change.")
        assumptions.append(f"Your CGPA is assumed to stay {s['cgpa']:.2f}; the supplementary grade may change it slightly.")
    if min_cgpa is None or max_bl is None:
        return _pack("check_placement_eligibility", {"student_id": sid, "assume_pass": assume_pass},
                     {"decision": "unknown", "assumptions": assumptions},
                     "The placement eligibility rules could not be determined from the authorised sources"
                     " (they may be in conflict or may not apply to your programme).", ctx)
    cg_ok, bl_ok = s["cgpa"] >= min_cgpa, backlogs <= max_bl
    decision = "eligible" if cg_ok and bl_ok else "not_eligible"
    summary = (f"{'Eligible' if decision == 'eligible' else 'Not eligible'} for placement"
               f"{' (in this what-if scenario)' if assume_pass else ''}: CGPA {s['cgpa']:.2f} "
               f"{'>=' if cg_ok else '<'} {_fmt(min_cgpa)} required; active backlogs {backlogs} "
               f"{'<=' if bl_ok else '>'} {_fmt(max_bl)} allowed.")
    return _pack("check_placement_eligibility", {"student_id": sid, "assume_pass": assume_pass, "as_of_date": as_of},
                 {"decision": decision, "cgpa": s["cgpa"], "active_backlogs_used": backlogs,
                  "min_cgpa": min_cgpa, "max_backlogs": max_bl, "assumptions": assumptions}, summary, ctx)


TOOLS = {
    "get_profile": get_profile,
    "get_attendance": get_attendance,
    "get_results": get_results,
    "check_exam_eligibility": check_exam_eligibility,
    "check_supplementary_eligibility": check_supplementary_eligibility,
    "check_placement_eligibility": check_placement_eligibility,
}
TOOL_DESCRIPTIONS = {
    "get_profile": "the student's programme, batch, semester, CGPA, number of active backlogs",
    "get_attendance": "the student's attendance percentage per course",
    "get_results": "the student's marks and result per course",
    "check_exam_eligibility": "whether attendance allows sitting the end-semester exam",
    "check_supplementary_eligibility": "whether the student can take the supplementary exam in a course",
    "check_placement_eligibility": "whether the student meets placement CGPA/backlog rules; supports what-if (assume courses passed)",
}
