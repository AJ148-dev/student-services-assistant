"""Validate a student-data directory (Annex C CSVs) against the schema and logical constraints.

Usage: python scripts/validate_data.py --dir data/students [--report data/students/validation_report.txt]
Exit code 1 if any violation is found.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import student_data  # noqa: E402
from _thresholds import from_registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/students")
    ap.add_argument("--pass-mark", type=float)
    ap.add_argument("--min-attendance", type=float)
    ap.add_argument("--placement-cgpa", type=float)
    ap.add_argument("--no-minimums", action="store_true", help="skip the >=30 students / 2 programmes checks")
    ap.add_argument("--report", help="also write the report to this file")
    a = ap.parse_args()

    reg = from_registry()
    def pick(flag, key, default):
        if flag is not None:
            return flag, "command line"
        if key in reg:
            return reg[key]
        return default, "default (registry not built)"
    pass_mark, pm_src = pick(a.pass_mark, "pass_mark_total", 40.0)
    min_att, ma_src = pick(a.min_attendance, "min_attendance_pct", 80.0)
    cut, cut_src = pick(a.placement_cgpa, "placement_min_cgpa", 6.5)

    data = student_data.read_dir(Path(a.dir))
    errors, warns = student_data.validate(data, pass_mark, min_att, require_minimums=not a.no_minimums)
    lines = [f"Validation of {a.dir}",
             f"pass mark = {pass_mark:g} [{pm_src}]; min attendance = {min_att:g}% [{ma_src}]; "
             f"placement CGPA = {cut:g} [{cut_src}]",
             "rows: " + ", ".join(f"{t}={len(r)}" for t, r in data.items()), ""]
    lines.append(f"VIOLATIONS: {len(errors)}")
    lines += [f"  - {e}" for e in errors]
    lines.append(f"WARNINGS: {len(warns)}")
    lines += [f"  - {w}" for w in warns]
    lines += ["", "EDGE-CASE COVERAGE:"]
    for case, hits in student_data.edge_case_report(data, pass_mark, min_att, cut).items():
        lines.append(f"  [{'x' if hits else ' '}] {case}: {', '.join(map(str, hits)) or 'MISSING'}")
    text = "\n".join(lines)
    print(text)
    if a.report:
        Path(a.report).write_text(text + "\n")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
