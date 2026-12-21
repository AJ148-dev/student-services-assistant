"""Load students from a directory of Annex C CSVs into SQLite.

Usage: python scripts/load_students.py --dir test_students/ [--skip-validation]
The directory holds students.csv, courses.csv, attendance.csv, results.csv (any may be
absent, e.g. if courses already exist). Rows are upserted; nothing is deleted.
Data is validated first; rows are loaded only if there are no violations.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import db, student_data  # noqa: E402
from _thresholds import from_registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--skip-validation", action="store_true")
    a = ap.parse_args()
    db.init_db()
    new = student_data.read_dir(Path(a.dir))
    if not any(new.values()):
        sys.exit(f"no Annex C CSVs found in {a.dir}")

    if not a.skip_validation:
        # Validate the new rows together with what is already in the DB (for foreign keys)
        with db.session() as c:
            existing = {t: [dict(r) for r in c.execute(f"SELECT * FROM {t}")] for t in student_data.TABLES}
        merged = {}
        for t, cols in student_data.TABLES.items():
            pk = (lambda r: (r["student_id"], r["course_code"])) if t in ("attendance", "results") else (lambda r, c=cols[0]: r[c])
            rows = {pk(r): r for r in existing[t]}
            rows.update({pk(r): r for r in new[t]})
            merged[t] = [{k: str(v) for k, v in r.items()} for r in rows.values()]
        reg = from_registry()
        errors, warns = student_data.validate(merged, reg.get("pass_mark_total", (40.0,))[0],
                                              reg.get("min_attendance_pct", (80.0,))[0], require_minimums=False)
        for w in warns:
            print("warning:", w)
        if errors:
            print(f"{len(errors)} violation(s); nothing loaded:")
            for e in errors:
                print("  -", e)
            sys.exit(1)
    with db.session() as c:
        counts = student_data.load(c, new)
    print("loaded:", counts)


if __name__ == "__main__":
    main()
