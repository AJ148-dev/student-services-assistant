"""Thresholds for validation come from the rule registry (resolved by the Annex A
policy) when the corpus is ingested; CLI flags are only a fallback."""
from datetime import date


def from_registry(as_of: str | None = None) -> dict:
    out = {}
    try:
        from app import rules, db
        db.init_db()
        as_of = as_of or date.today().isoformat()
        for key in ("pass_mark_total", "min_attendance_pct", "placement_min_cgpa"):
            r = rules.get_rule(key, as_of, None)
            if r.winner:
                out[key] = (float(r.winner["value"]), f"{r.winner['doc_id']} §{r.winner.get('section') or '-'}")
    except Exception as e:  # registry not built yet
        out["_error"] = str(e)
    return out
