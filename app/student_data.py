"""Annex C student data: CSV read, validation (schema + logical constraints),
and loading into SQLite. Shared by the generator, validator and loader scripts."""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

TABLES = {
    "students": ["student_id", "full_name", "programme", "batch_year", "current_semester", "cgpa", "active_backlogs"],
    "courses": ["course_code", "course_name", "programme", "semester", "credits"],
    "attendance": ["student_id", "course_code", "classes_held", "classes_attended"],
    "results": ["student_id", "course_code", "internal_marks", "external_marks", "total_marks", "result"],
}
INT_COLS = {"batch_year", "current_semester", "active_backlogs", "semester", "credits", "classes_held",
            "classes_attended", "internal_marks", "external_marks", "total_marks"}
REAL_COLS = {"cgpa"}
RESULTS = {"PASS", "FAIL", "ABSENT", "DETAINED"}
BACKLOG_RESULTS = {"FAIL", "ABSENT", "DETAINED"}
INTERNAL_MAX, EXTERNAL_MAX = 40, 60  # AR-2024 §6.1


def read_dir(d: Path) -> dict[str, list[dict]]:
    data = {}
    for table in TABLES:
        p = Path(d) / f"{table}.csv"
        data[table] = list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []
    return data


def write_dir(d: Path, data: dict[str, list[dict]]) -> None:
    Path(d).mkdir(parents=True, exist_ok=True)
    for table, cols in TABLES.items():
        with (Path(d) / f"{table}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(data.get(table, []))


def coerce(data: dict[str, list[dict]]) -> tuple[dict, list[str]]:
    """Type-cast rows; returns (typed data, schema violations)."""
    errors, typed = [], {}
    for table, cols in TABLES.items():
        rows = []
        for i, row in enumerate(data.get(table, []), start=2):
            missing = [c for c in cols if c not in row]
            if missing:
                errors.append(f"{table}.csv line {i}: missing columns {missing}")
                continue
            r = dict(row)
            ok = True
            for c in cols:
                v = (r[c] or "").strip() if isinstance(r[c], str) else r[c]
                try:
                    r[c] = int(v) if c in INT_COLS else float(v) if c in REAL_COLS else v
                except (TypeError, ValueError):
                    errors.append(f"{table}.csv line {i}: {c}={v!r} is not a valid "
                                  f"{'integer' if c in INT_COLS else 'number'}")
                    ok = False
            if ok:
                rows.append(r)
        typed[table] = rows
    return typed, errors


def validate(data: dict[str, list[dict]], pass_mark: float, min_attendance: float,
             require_minimums: bool = True) -> tuple[list[str], list[str]]:
    """Returns (violations, warnings)."""
    d, errors = coerce(data)
    warns: list[str] = []
    S = {s["student_id"]: s for s in d["students"]}
    C = {c["course_code"]: c for c in d["courses"]}

    for t, key in (("students", ("student_id",)), ("courses", ("course_code",)),
                   ("attendance", ("student_id", "course_code")), ("results", ("student_id", "course_code"))):
        dup = [k for k, n in Counter(tuple(r[x] for x in key) for r in d[t]).items() if n > 1]
        errors += [f"{t}: duplicate primary key {k}" for k in dup]

    for s in d["students"]:
        sid = s["student_id"]
        if not re.fullmatch(r"S\d{4}", sid):
            errors.append(f"students {sid}: student_id must be 'S' + 4 digits")
        if not s["full_name"].strip():
            errors.append(f"students {sid}: empty full_name")
        if not 1 <= s["current_semester"] <= 10:
            errors.append(f"students {sid}: current_semester {s['current_semester']} not in 1-10")
        if not 0 <= s["cgpa"] <= 10:
            errors.append(f"students {sid}: cgpa {s['cgpa']} not in 0.00-10.00")
        if round(s["cgpa"], 2) != s["cgpa"]:
            errors.append(f"students {sid}: cgpa {s['cgpa']} has more than 2 decimals")
        if s["active_backlogs"] < 0:
            errors.append(f"students {sid}: active_backlogs < 0")
        if not 2000 <= s["batch_year"] <= 2100:
            errors.append(f"students {sid}: implausible batch_year {s['batch_year']}")

    programmes = {s["programme"] for s in d["students"]}
    for c in d["courses"]:
        if c["programme"] not in programmes:
            errors.append(f"courses {c['course_code']}: programme {c['programme']!r} matches no student programme")
        if c["credits"] <= 0:
            errors.append(f"courses {c['course_code']}: credits must be > 0")
        if not 1 <= c["semester"] <= 10:
            errors.append(f"courses {c['course_code']}: semester not in 1-10")

    def _ref(table, r):
        ok = True
        if r["student_id"] not in S:
            errors.append(f"{table} {r['student_id']}/{r['course_code']}: unknown student_id")
            ok = False
        if r["course_code"] not in C:
            errors.append(f"{table} {r['student_id']}/{r['course_code']}: unknown course_code")
            ok = False
        if ok and S[r["student_id"]]["programme"] != C[r["course_code"]]["programme"]:
            errors.append(f"{table} {r['student_id']}/{r['course_code']}: course belongs to another programme")
        return ok

    att = {}
    for a in d["attendance"]:
        _ref("attendance", a)
        if a["classes_held"] <= 0:
            errors.append(f"attendance {a['student_id']}/{a['course_code']}: classes_held must be > 0")
        if not 0 <= a["classes_attended"] <= a["classes_held"]:
            errors.append(f"attendance {a['student_id']}/{a['course_code']}: need 0 <= attended "
                          f"({a['classes_attended']}) <= held ({a['classes_held']})")
        att[(a["student_id"], a["course_code"])] = a

    backlogs = defaultdict(int)
    for r in d["results"]:
        key = f"results {r['student_id']}/{r['course_code']}"
        _ref("results", r)
        if not 0 <= r["internal_marks"] <= INTERNAL_MAX:
            errors.append(f"{key}: internal_marks {r['internal_marks']} not in 0-{INTERNAL_MAX}")
        if not 0 <= r["external_marks"] <= EXTERNAL_MAX:
            errors.append(f"{key}: external_marks {r['external_marks']} not in 0-{EXTERNAL_MAX}")
        if r["total_marks"] != r["internal_marks"] + r["external_marks"]:
            errors.append(f"{key}: total {r['total_marks']} != internal {r['internal_marks']} + "
                          f"external {r['external_marks']}")
        res = r["result"]
        if res not in RESULTS:
            errors.append(f"{key}: result {res!r} not in {sorted(RESULTS)}")
        elif res == "PASS" and r["total_marks"] < pass_mark:
            errors.append(f"{key}: PASS but total {r['total_marks']} < pass mark {pass_mark:g}")
        elif res == "FAIL" and r["total_marks"] >= pass_mark:
            errors.append(f"{key}: FAIL but total {r['total_marks']} >= pass mark {pass_mark:g}")
        elif res in ("ABSENT", "DETAINED") and r["external_marks"] != 0:
            errors.append(f"{key}: {res} but external_marks is {r['external_marks']} (expected 0)")
        if res == "DETAINED":
            a = att.get((r["student_id"], r["course_code"]))
            if a is None:
                warns.append(f"{key}: DETAINED with no attendance record")
            elif 100 * a["classes_attended"] / a["classes_held"] >= min_attendance:
                errors.append(f"{key}: DETAINED but attendance "
                              f"{100 * a['classes_attended'] / a['classes_held']:.2f}% >= {min_attendance:g}%")
        if res in BACKLOG_RESULTS:
            backlogs[r["student_id"]] += 1

    for sid, s in S.items():
        if s["active_backlogs"] != backlogs.get(sid, 0):
            errors.append(f"students {sid}: active_backlogs={s['active_backlogs']} but results show "
                          f"{backlogs.get(sid, 0)} FAIL/ABSENT/DETAINED courses")

    if require_minimums:
        if len(S) < 30:
            errors.append(f"coverage: {len(S)} students (< 30)")
        if len(programmes) < 2:
            errors.append(f"coverage: {len(programmes)} programmes (< 2)")
        if len({s['batch_year'] for s in S.values()}) < 2:
            errors.append("coverage: fewer than 2 batches")
        if len(C) < 6:
            errors.append(f"coverage: {len(C)} courses (< 6)")
    return errors, warns


def edge_case_report(data, pass_mark: float, min_attendance: float, placement_cgpa: float | None) -> dict:
    d, _ = coerce(data)
    held_att = [(a["student_id"], a["course_code"], a["classes_attended"], a["classes_held"]) for a in d["attendance"]]
    rep = {
        f"attendance exactly {min_attendance:g}%": [f"{s}/{c}" for s, c, a, h in held_att if 100 * a / h == min_attendance],
        "attendance one class below threshold": [f"{s}/{c}" for s, c, a, h in held_att
                                                 if 100 * a / h < min_attendance <= 100 * (a + 1) / h],
        f"failed with total = pass mark - 1 ({pass_mark - 1:g})": [f"{r['student_id']}/{r['course_code']}" for r in d["results"]
                                                                if r["result"] == "FAIL" and r["total_marks"] == pass_mark - 1],
        "absent result": [f"{r['student_id']}/{r['course_code']}" for r in d["results"] if r["result"] == "ABSENT"],
        "detained": [f"{r['student_id']}/{r['course_code']}" for r in d["results"] if r["result"] == "DETAINED"],
        "multiple backlogs (>=2)": [s["student_id"] for s in d["students"] if s["active_backlogs"] >= 2],
    }
    if placement_cgpa is not None:
        rep[f"CGPA exactly at placement cut-off {placement_cgpa:g}"] = [
            s["student_id"] for s in d["students"] if s["cgpa"] == placement_cgpa]
    return rep


def load(conn, data: dict[str, list[dict]]) -> dict[str, int]:
    """Upsert typed rows into SQLite (idempotent)."""
    d, _ = coerce(data)
    counts = {}
    for table, cols in TABLES.items():
        pk = ["student_id", "course_code"] if table in ("attendance", "results") else [cols[0]]
        upd = ",".join(f"{c}=excluded.{c}" for c in cols if c not in pk)
        q = (f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
             f"ON CONFLICT({','.join(pk)}) DO UPDATE SET {upd}")
        conn.executemany(q, [tuple(r[c] for c in cols) for r in d[table]])
        counts[table] = len(d[table])
    return counts
