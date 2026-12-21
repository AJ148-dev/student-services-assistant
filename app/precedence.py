"""Annex A Source Precedence Policy, as pure deterministic code (no LLM).

Resolution order:
 1. Applicability  - effective on as_of_date and scope covers the student.
                     Not-yet-effective docs are excluded but reported as upcoming.
 2. Supersession   - an explicit `supersedes` from a level 1/2 doc removes the target doc/clause.
 3. Authority      - lower level number wins, regardless of date.
 4. Recency        - same level: later effective_from wins.
 5. Unresolved     - otherwise conflict_flagged, cite both.
Level 5 content is informational only and never overrides anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

LEVEL_NAMES = {
    1: "statute/regulation",
    2: "official circular",
    3: "department notice",
    4: "handbook/FAQ",
    5: "unofficial (untrusted)",
}


@dataclass
class Scope:
    programme: Optional[str] = None
    batch_year: Optional[int] = None


def _norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def scope_covers(doc: dict, scope: Optional[Scope]) -> bool:
    """A doc with scope ALL covers everyone. Without a logged-in student we keep
    scoped docs (they apply to *some* students) and the answer states the scope."""
    if scope is None or (scope.programme is None and scope.batch_year is None):
        return True
    progs = [p for p in doc.get("programme_scope") or ["ALL"]]
    batches = [b for b in doc.get("batch_scope") or ["ALL"]]
    prog_ok = "ALL" in progs or scope.programme is None or any(
        _norm(p) == _norm(scope.programme) for p in progs)
    batch_ok = "ALL" in batches or scope.batch_year is None or any(
        str(b) == str(scope.batch_year) for b in batches)
    return prog_ok and batch_ok


def applicability(doc: dict, as_of: str, scope: Optional[Scope]) -> str:
    """Returns applicable | upcoming | expired | out_of_scope. Dates are ISO strings."""
    if doc["effective_from"] > as_of:
        return "upcoming"
    if doc.get("effective_to") and doc["effective_to"] < as_of:
        return "expired"
    if not scope_covers(doc, scope):
        return "out_of_scope"
    return "applicable"


def normalise_supersedes(entries) -> list[dict]:
    """Accepts ["DOC", "DOC#7.1", {"doc_id": "DOC", "section": "7.1"}]."""
    out = []
    for e in entries or []:
        if isinstance(e, str):
            doc_id, _, sec = e.partition("#")
            out.append({"doc_id": doc_id.strip(), "section": sec.strip() or None})
        elif isinstance(e, dict) and e.get("doc_id"):
            out.append({"doc_id": e["doc_id"], "section": (e.get("section") or None)})
    return out


def _section_matches(item_section: Optional[str], target: Optional[str]) -> bool:
    if target is None:  # whole document superseded
        return True
    if not item_section:
        return False
    s, t = str(item_section).strip(), str(target).strip()
    return s == t or s.startswith(t + ".")


def superseded_by(doc_id: str, section: Optional[str], docs: dict[str, dict],
                  as_of: str, scope: Optional[Scope]) -> tuple[Optional[str], list[str]]:
    """Return (superseding doc_id or None, notes). Only level 1/2 docs that are
    themselves applicable may supersede (Annex A step 2)."""
    notes = []
    for sid, sdoc in docs.items():
        if sid == doc_id:
            continue
        for e in normalise_supersedes(sdoc.get("supersedes")):
            if e["doc_id"] != doc_id or not _section_matches(section, e["section"]):
                continue
            if sdoc["authority_level"] > 2:
                notes.append(f"{sid} claims to supersede {doc_id} but is level "
                             f"{sdoc['authority_level']}; supersession ignored (only level 1-2 may supersede).")
                continue
            if applicability(sdoc, as_of, scope) != "applicable":
                notes.append(f"{sid} would supersede {doc_id} but is not applicable on {as_of}.")
                continue
            return sid, notes
    return None, notes


@dataclass
class Resolution:
    status: str  # resolved | conflict_flagged | not_found
    winner: Optional[dict] = None
    steps: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    upcoming: list[dict] = field(default_factory=list)
    informational: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    tied: list[dict] = field(default_factory=list)


def _label(c: dict, docs: dict) -> str:
    d = docs[c["doc_id"]]
    sec = f" §{c['section']}" if c.get("section") else ""
    return f"{d['title']}{sec} (level {d['authority_level']}, effective {d['effective_from']}) = {c['value']:g}"


def resolve(candidates: list[dict], docs: dict[str, dict], as_of: str,
            scope: Optional[Scope] = None, mode: str = "policy") -> Resolution:
    """candidates: rule rows {rule_key, value, doc_id, section, page, quote}."""
    res = Resolution(status="not_found")
    cands = [c for c in candidates if c["doc_id"] in docs]
    if not cands:
        return res

    if mode == "naive":  # baseline for evaluation: ignore policy, latest date wins
        best = max(cands, key=lambda c: docs[c["doc_id"]]["effective_from"])
        res.status, res.winner = "resolved", best
        res.steps.append("naive: latest effective_from wins (no applicability/authority checks)")
        return res

    # 1. Applicability
    live = []
    for c in cands:
        a = applicability(docs[c["doc_id"]], as_of, scope)
        if a == "applicable":
            live.append(c)
        elif a == "upcoming" and docs[c["doc_id"]]["authority_level"] < 5:
            res.upcoming.append(c)
            res.steps.append(f"1. excluded (not yet effective, upcoming): {_label(c, docs)}")
        else:
            res.excluded.append({**c, "reason": a})
            res.steps.append(f"1. excluded ({a}): {_label(c, docs)}")

    # Level 5 never decides anything
    for c in [c for c in live if docs[c["doc_id"]]["authority_level"] == 5]:
        res.informational.append(c)
        res.steps.append(f"level 5 is informational only, cannot override: {_label(c, docs)}")
    live = [c for c in live if docs[c["doc_id"]]["authority_level"] < 5]

    # 2. Explicit supersession
    remaining = []
    for c in live:
        by, notes = superseded_by(c["doc_id"], c.get("section"), docs, as_of, scope)
        res.steps.extend(f"2. {n}" for n in notes)
        if by:
            res.excluded.append({**c, "reason": f"superseded by {by}"})
            res.steps.append(f"2. superseded by {docs[by]['title']}: {_label(c, docs)}")
        else:
            remaining.append(c)
    if not remaining:
        if res.informational:
            res.steps.append("only level 5 content found; it cannot be treated as an answer")
        return res

    # 3. Authority
    top = min(docs[c["doc_id"]]["authority_level"] for c in remaining)
    for c in remaining:
        if docs[c["doc_id"]]["authority_level"] > top:
            res.excluded.append({**c, "reason": "lower authority"})
            res.steps.append(f"3. lower authority, overridden: {_label(c, docs)}")
    remaining = [c for c in remaining if docs[c["doc_id"]]["authority_level"] == top]

    # 4. Recency
    latest = max(docs[c["doc_id"]]["effective_from"] for c in remaining)
    for c in remaining:
        if docs[c["doc_id"]]["effective_from"] < latest:
            res.excluded.append({**c, "reason": "older, same authority"})
            res.steps.append(f"4. older at same authority, overridden: {_label(c, docs)}")
    remaining = [c for c in remaining if docs[c["doc_id"]]["effective_from"] == latest]

    # 5. Unresolved?
    values = {round(float(c["value"]), 4) for c in remaining}
    if len(values) > 1:
        res.status, res.tied = "conflict_flagged", remaining
        res.steps.append("5. unresolved: same authority and same effective date disagree -> "
                         + " vs ".join(_label(c, docs) for c in remaining))
        return res

    res.status, res.winner = "resolved", remaining[0]
    res.steps.append(f"winner: {_label(res.winner, docs)}")
    # Record every disagreeing source as a detected (and resolved) conflict
    for c in [x for x in res.excluded if x["reason"] not in ("upcoming", "expired", "out_of_scope")] + res.informational:
        if round(float(c["value"]), 4) != round(float(res.winner["value"]), 4):
            res.conflicts.append({"doc_id": c["doc_id"], "section": c.get("section"),
                                  "value": c["value"], "reason": c.get("reason", "informational only")})
    return res


def chunk_status(meta: dict, docs: dict[str, dict], as_of: str,
                 scope: Optional[Scope]) -> tuple[str, str]:
    """Status of a retrieved text chunk, for the non-numeric (free-text) path."""
    doc = docs.get(meta["doc_id"])
    if doc is None:
        return "unknown", "document not in register"
    a = applicability(doc, as_of, scope)
    if a != "applicable":
        return a, a
    if doc["authority_level"] == 5:
        return "informational", "level 5: informational only"
    by, _ = superseded_by(meta["doc_id"], meta.get("section"), docs, as_of, scope)
    if by:
        return "superseded", f"superseded by {by}"
    return "applicable", "applicable"
