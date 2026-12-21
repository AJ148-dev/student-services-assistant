"""Generate synthetic student data with a local LLM (Ollama), in the Annex C schema.

Pipeline (each step is deliberate, see DATA_CARD.md):
 1. Course catalogue is fixed by us (domain design, not random).
 2. The LLM generates students + per-course attendance/marks, 4 at a time, as JSON.
 3. Every LLM response is validated with Pydantic (types, ranges, exact course set);
    on failure we send the validation error back and retry (max 3 attempts).
 4. Derived fields are computed by code, never by the LLM: student_id, total_marks,
    result, active_backlogs. This makes logical consistency hold by construction.
 5. Edge cases are injected deterministically (the LLM is unreliable at hitting exact
    boundaries) and listed in edge_cases.json.
 6. The full validator runs; the run fails if any violation remains.
Every prompt sent and raw response received is logged verbatim to generation_log.jsonl.

Usage: python scripts/generate_students.py [--out data/students] [--model qwen2.5:7b]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402
from pydantic import BaseModel, Field, ValidationError, model_validator  # noqa: E402

from app import config, student_data  # noqa: E402

PROMPTS = config.ROOT / "prompts"
COURSES = [
    {"course_code": "CS201", "course_name": "Data Structures", "programme": "B.Tech CSE", "semester": 3, "credits": 4},
    {"course_code": "CS202", "course_name": "Digital Logic Design", "programme": "B.Tech CSE", "semester": 3, "credits": 3},
    {"course_code": "MA201", "course_name": "Mathematics III", "programme": "B.Tech CSE", "semester": 3, "credits": 4},
    {"course_code": "EC201", "course_name": "Signals and Systems", "programme": "B.Tech ECE", "semester": 3, "credits": 4},
    {"course_code": "EC202", "course_name": "Electronic Devices", "programme": "B.Tech ECE", "semester": 3, "credits": 3},
    {"course_code": "MA211", "course_name": "Engineering Mathematics III", "programme": "B.Tech ECE", "semester": 3, "credits": 4},
]
GROUPS = [  # (programme, batch_year, current_semester as of Dec 2026, how many)
    ("B.Tech CSE", 2024, 5, 8), ("B.Tech CSE", 2025, 3, 8),
    ("B.Tech ECE", 2024, 5, 8), ("B.Tech ECE", 2025, 3, 8),
]
PER_CALL = 4


class Record(BaseModel):
    course_code: str
    classes_held: int = Field(ge=35, le=60)
    classes_attended: int = Field(ge=0)
    internal_marks: int = Field(ge=0, le=40)
    external_marks: int = Field(ge=0, le=60)
    absent: bool = False

    @model_validator(mode="after")
    def _check(self):
        if self.classes_attended > self.classes_held:
            raise ValueError(f"{self.course_code}: classes_attended > classes_held")
        if self.absent and self.external_marks != 0:
            raise ValueError(f"{self.course_code}: absent but external_marks != 0")
        return self


class GenStudent(BaseModel):
    full_name: str = Field(min_length=3)
    cgpa: float = Field(ge=0, le=10)
    records: list[Record]


class GenBatch(BaseModel):
    students: list[GenStudent]


def call_llm(model: str, system: str, user: str, codes: set[str], n: int, log) -> list[GenStudent]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(1, 4):
        t0 = time.time()
        r = httpx.post(f"{config.OLLAMA_URL}/api/chat", timeout=300, json={
            "model": model, "messages": messages, "format": "json", "stream": False,
            "options": {"temperature": 0.8, "seed": 42 + attempt}})
        r.raise_for_status()
        raw = r.json()["message"]["content"]
        err = None
        try:
            batch = GenBatch.model_validate(json.loads(raw))
            if len(batch.students) != n:
                err = f"expected exactly {n} students, got {len(batch.students)}"
            for s in batch.students:
                got = [x.course_code for x in s.records]
                if sorted(got) != sorted(codes):
                    err = f"{s.full_name}: records must be exactly one per course {sorted(codes)}, got {got}"
        except (json.JSONDecodeError, ValidationError) as e:
            err = str(e)[:600]
        log.write(json.dumps({"attempt": attempt, "model": model, "messages": messages, "raw_response": raw,
                              "validation_error": err, "seconds": round(time.time() - t0, 1)}) + "\n")
        if err is None:
            return batch.students
        print(f"  attempt {attempt} rejected: {err[:120]}")
        messages = messages[:2] + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": f"That output is invalid: {err}. "
                                    "Fix it and reply with the complete JSON object only."}]
    raise SystemExit("LLM failed to produce valid output after 3 attempts")


def derive(students_raw, pass_mark):
    """Compute derived columns in code."""
    data = {"students": [], "courses": COURSES, "attendance": [], "results": []}
    for i, (prog, batch, sem, s) in enumerate(students_raw):
        sid = f"S{1001 + i}"
        data["students"].append({"student_id": sid, "full_name": s.full_name.strip(), "programme": prog,
                                 "batch_year": batch, "current_semester": sem, "cgpa": round(s.cgpa, 2),
                                 "active_backlogs": 0})
        for rec in s.records:
            data["attendance"].append({"student_id": sid, "course_code": rec.course_code,
                                       "classes_held": rec.classes_held, "classes_attended": rec.classes_attended})
            data["results"].append(make_result(sid, rec.course_code, rec.internal_marks,
                                               0 if rec.absent else rec.external_marks,
                                               "ABSENT" if rec.absent else None, pass_mark))
    return data


def make_result(sid, code, internal, external, forced, pass_mark):
    total = internal + external
    result = forced or ("PASS" if total >= pass_mark else "FAIL")
    return {"student_id": sid, "course_code": code, "internal_marks": internal,
            "external_marks": external, "total_marks": total, "result": result}


def inject_edge_cases(data, pass_mark, min_att, old_min_att, cgpa_cut):
    S = {s["student_id"]: s for s in data["students"]}
    A = {(a["student_id"], a["course_code"]): a for a in data["attendance"]}
    R = {(r["student_id"], r["course_code"]): r for r in data["results"]}
    manifest = []

    def att(sid, code, attended, held, why):
        A[(sid, code)].update(classes_attended=attended, classes_held=held)
        manifest.append({"student_id": sid, "course_code": code, "case": why,
                         "attendance_pct": round(100 * attended / held, 2)})

    def res(sid, code, internal, external, why, forced=None):
        R[(sid, code)].update(make_result(sid, code, internal, external, forced, pass_mark))
        manifest.append({"student_id": sid, "course_code": code, "case": why,
                         "total": internal + external, "result": R[(sid, code)]["result"]})

    def ensure_pass(sid):  # keep "clean" edge-case students free of accidental backlogs
        for (s, c), r in R.items():
            if s == sid and r["result"] != "PASS":
                res(sid, c, 30, 35, "normalised to PASS so the edge case is isolated")

    hm = 50
    att("S1009", "CS201", int(hm * min_att / 100), hm, f"attendance exactly at threshold {min_att:g}%")
    att("S1010", "CS201", int(hm * min_att / 100) - 1, hm, "attendance one class below threshold")
    att("S1011", "CS202", int(40 * old_min_att / 100), 40,
        f"attendance exactly {old_min_att:g}% (the pre-August-2026 threshold; test with as_of_date)")
    res("S1001", "CS201", 21, int(pass_mark) - 22, f"failed with total = pass mark - 1 ({pass_mark - 1:g})")
    S["S1001"]["cgpa"] = 6.80
    for c in ("CS202", "MA201"):
        if R[("S1001", c)]["result"] != "PASS":
            res("S1001", c, 30, 35, "normalised to PASS (what-if placement scenario needs exactly one backlog)")
    res("S1002", "MA201", 28, 0, "absent in end-semester exam", forced="ABSENT")
    att("S1012", "CS202", 22, 48, "detained: attendance far below threshold")
    res("S1012", "CS202", 15, 0, "detained in course", forced="DETAINED")
    res("S1003", "CS201", 20, 15, "multiple backlogs (1/3)")
    res("S1003", "CS202", 18, 12, "multiple backlogs (2/3)")
    res("S1003", "MA201", 22, 0, "multiple backlogs (3/3)", forced="ABSENT")
    S["S1003"]["cgpa"] = 5.40
    for sid, cg, why in (("S1004", cgpa_cut, "CGPA exactly at placement cut-off"),
                         ("S1005", round(cgpa_cut - 0.01, 2), "CGPA 0.01 below placement cut-off")):
        ensure_pass(sid)
        S[sid]["cgpa"] = cg
        manifest.append({"student_id": sid, "case": why, "cgpa": cg})
    res("S1017", "EC201", 19, int(pass_mark) - 20, f"ECE: failed with total = pass mark - 1")
    att("S1025", "EC202", 0, 45, "zero classes attended (attended = 0 boundary)")
    res("S1025", "EC202", 0, 0, "detained (zero attendance)", forced="DETAINED")
    for c in ("EC201", "EC202", "MA211"):
        att("S1026", c, 45, 45, "100% attendance (attended = held boundary)")
    res("S1027", "MA211", 16, int(pass_mark) - 16, f"total exactly at pass mark ({pass_mark:g}) -> PASS")
    res("S1018", "EC201", 40, 60, "maximum marks 40 + 60 = 100")

    # Derived: active_backlogs from results
    for s in data["students"]:
        s["active_backlogs"] = sum(1 for (sid, _), r in R.items()
                                   if sid == s["student_id"] and r["result"] in student_data.BACKLOG_RESULTS)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.SEED_STUDENTS_DIR))
    ap.add_argument("--model", default="qwen2.5:7b")  # the committed data was generated with the 7B model
    # Thresholds come from the rule registry documents; defaults match the seed corpus.
    ap.add_argument("--pass-mark", type=float, default=40)        # AR-2024 §6.2
    ap.add_argument("--min-attendance", type=float, default=80)   # ACAD-2026-08 §2 (supersedes AR-2024 §7.1)
    ap.add_argument("--old-min-attendance", type=float, default=75)  # AR-2024 §7.1
    ap.add_argument("--placement-cgpa", type=float, default=6.5)  # TPO-2025 §3.1
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    system = (PROMPTS / "student_generation_system.txt").read_text()
    user_tpl = (PROMPTS / "student_generation_user.txt").read_text()

    students_raw, used_names = [], []
    with (out / "generation_log.jsonl").open("w") as log:
        for prog, batch, sem, total in GROUPS:
            courses = [c for c in COURSES if c["programme"] == prog]
            course_str = ", ".join(f"{c['course_code']} ({c['course_name']})" for c in courses)
            for start in range(0, total, PER_CALL):
                n = min(PER_CALL, total - start)
                avoid = f" and not any of: {', '.join(used_names)}" if used_names else ""
                user = user_tpl.format(n=n, programme=prog, batch_year=batch, current_semester=sem,
                                       courses=course_str, avoid=avoid)
                print(f"{prog} {batch}: generating {n} ...")
                got = call_llm(args.model, system, user, {c["course_code"] for c in courses}, n, log)
                used_names += [s.full_name for s in got]
                students_raw += [(prog, batch, sem, s) for s in got]

    names = [s.full_name.lower() for *_, s in students_raw]
    if len(set(names)) != len(names):
        print("warning: duplicate names generated:", [n for n in set(names) if names.count(n) > 1])

    data = derive(students_raw, args.pass_mark)
    manifest = inject_edge_cases(data, args.pass_mark, args.min_attendance, args.old_min_attendance,
                                 args.placement_cgpa)
    student_data.write_dir(out, data)
    (out / "edge_cases.json").write_text(json.dumps(manifest, indent=2))
    (out / "generation_meta.json").write_text(json.dumps({
        "model": f"ollama:{args.model}", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "per_call": PER_CALL, "temperature": 0.8, "groups": GROUPS,
        "thresholds": vars(args)}, indent=2))
    errors, warns = student_data.validate(student_data.read_dir(out), args.pass_mark, args.min_attendance)
    print(f"wrote {len(data['students'])} students to {out}; violations={len(errors)} warnings={len(warns)}")
    for e in errors:
        print("  VIOLATION", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
