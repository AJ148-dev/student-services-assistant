"""Runs one question through the graph and writes the audit record."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from app import config, llm
from app.graph import GRAPH

_lock = threading.Lock()


def pseudonym(sid: Optional[str]) -> Optional[str]:
    """Audit logs never store the raw student id (R7: no unnecessary personal data)."""
    return None if not sid else "stu_" + hashlib.sha256(f"ssa:{sid}".encode()).hexdigest()[:12]


def _redact(obj, sid):
    if not sid:
        return obj
    return json.loads(json.dumps(obj, default=str).replace(sid, pseudonym(sid)))


def ask(question: str, student_id: Optional[str], as_of: str) -> dict:
    trace_id = uuid.uuid4().hex
    usage = llm.start_usage()
    t0 = time.perf_counter()
    state = GRAPH.invoke({"question": question, "student_id": student_id, "as_of": as_of})
    latency_ms = round((time.perf_counter() - t0) * 1000)
    resp = state["response"]

    audit = {
        "trace_id": trace_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": as_of,
        "student": pseudonym(student_id),
        "question": question,
        "intent": state.get("intent"),
        "answer_type": resp["answer_type"],
        "sources_retrieved": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "section": c.get("section"),
                               "score": c["score"], "status": c["status"], "lexical_overlap": c["lexical_overlap"]}
                              for c in state.get("chunks", [])],
        "tools_invoked": [{"tool": t["tool"], "input": t.get("input"), "output": t.get("output"),
                           "error": t.get("error")} for t in state.get("tool_results", [])],
        "rules_applied": [{"rule_key": f["rule_key"], "status": f["status"], "value": f.get("value"),
                           "source": (f.get("citation") or {}).get("doc_id"), "resolution_steps": f["steps"]}
                          for f in state.get("facts", [])]
                         + [{"rule_key": r["rule_key"], "value": r["value"], "source": r["doc_id"],
                             "section": r.get("section"), "via_tool": t["tool"]}
                            for t in state.get("tool_results", []) for r in t.get("rules", [])],
        "conflicts_detected": resp.get("conflicts", []),
        "citations_returned": [c["doc_id"] + (f"#{c['section']}" if c.get("section") else "") for c in resp["citations"]],
        "llm_fallback_used": bool((state.get("llm_answer") or {}).get("fallback")),
        "model": llm.active_model(),
        "models_called": usage["models"],
        "llm_calls": usage["calls"],
        "tokens": {"prompt": usage["prompt_tokens"], "completion": usage["completion_tokens"]},
        "llm_errors": usage["errors"],
        "latency_ms": latency_ms,
    }
    audit = _redact(audit, student_id)
    with _lock, config.AUDIT_LOG.open("a") as f:
        f.write(json.dumps(audit, default=str) + "\n")

    return {"trace_id": trace_id, "as_of_date": as_of, **resp,
            "audit": {"model": audit["model"], "latency_ms": latency_ms, "tokens": audit["tokens"],
                      "tools_invoked": [t["tool"] for t in audit["tools_invoked"]],
                      "rules_applied": [f"{r['rule_key']}={r.get('value')} ({r.get('source')})" for r in audit["rules_applied"]],
                      "sources_retrieved": len(audit["sources_retrieved"])}}


def get_audit(trace_id: str) -> Optional[dict]:
    if not config.AUDIT_LOG.exists():
        return None
    with config.AUDIT_LOG.open() as f:
        for line in f:
            if f'"{trace_id}"' in line:
                rec = json.loads(line)
                if rec["trace_id"] == trace_id:
                    return rec
    return None
