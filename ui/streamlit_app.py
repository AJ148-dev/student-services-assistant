"""Minimal Streamlit UI over the API (the UI is scored only for usability)."""
import json
import os
from datetime import date

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
TYPE_BADGE = {"retrieved_fact": "📄 Retrieved fact", "calculated": "🧮 Calculated by tool",
              "explanation": "💬 AI explanation", "conflict_flagged": "⚠️ Conflict flagged",
              "not_found": "🚫 Not found", "refused": "🔒 Refused"}
PART_LABEL = {"fact": "Retrieved fact", "calculation": "Calculated (deterministic tool)",
              "explanation": "AI-generated explanation"}

st.set_page_config(page_title="Student Services Assistant", page_icon="🎓", layout="wide")
st.title("🎓 University Student Services Assistant")

with st.sidebar:
    st.subheader("Session")
    sid = st.text_input("Logged-in student (X-Student-Id)", value="S1001",
                        help="Leave empty for general questions").strip()
    as_of = st.date_input("As-of date", value=date.today())
    st.caption("Examples")
    examples = [
        "What is the minimum attendance required to appear for end-semester exams?",
        "How do I apply for the supplementary exam?",
        "What is my attendance in Data Structures?",
        "Am I eligible for the supplementary exam in Mathematics?",
        "I failed Data Structures. If I pass the supplementary, will I be eligible for placement?",
        "What is the revaluation fee?",
        "What is the scholarship for studying in Antarctica?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex

    with st.expander("Ingest a document (POST /ingest)"):
        up = st.file_uploader("File", type=["pdf", "md", "txt"])
        meta = st.text_area("Metadata JSON", height=180, value=json.dumps({
            "doc_id": "NEW-001", "title": "New circular", "authority_level": 2, "effective_from": str(date.today()),
            "issuing_authority": "Dean (Academics)", "version": "1", "supersedes": []}, indent=1))
        if st.button("Ingest") and up:
            r = httpx.post(f"{API}/ingest", files={"file": (up.name, up.getvalue())}, data={"metadata": meta}, timeout=600)
            st.write(r.json())

q = st.text_input("Ask a question", key="q")
if st.button("Ask", type="primary") and q:
    with st.spinner("Thinking…"):
        try:
            r = httpx.post(f"{API}/ask", json={"question": q, "as_of_date": str(as_of)},
                           headers={"X-Student-Id": sid} if sid else {}, timeout=300)
        except httpx.HTTPError as e:
            st.error(f"API not reachable at {API}: {e}")
            st.stop()
    if r.status_code != 200:
        st.error(r.text)
        st.stop()
    a = r.json()
    st.markdown(f"**{TYPE_BADGE.get(a['answer_type'], a['answer_type'])}** · trace `{a['trace_id']}`")
    for p in a["parts"]:
        cites = " ".join(f"[{i}]" for i in p["citations"])
        with st.container(border=True):
            st.caption(PART_LABEL.get(p["type"], p["type"]) + (f" · {p['tool']}" if p.get("tool") else ""))
            st.write(p["text"] + (f"  {cites}" if cites else ""))
    if a["upcoming_changes"]:
        st.info("Upcoming (not yet in force): " + "; ".join(
            f"{u['title']} from {u['effective_from']}" for u in a["upcoming_changes"]))
    if a["assumptions"]:
        st.warning("Assumptions: " + " ".join(a["assumptions"]))
    for n in a.get("notes", []):
        st.caption(n)
    if a["citations"]:
        st.subheader("Sources")
        for i, c in enumerate(a["citations"], 1):
            loc = " ".join(x for x in [f"§{c['section']}" if c.get("section") else "",
                                       f"p.{c['page']}" if c.get("page") else ""] if x)
            with st.expander(f"[{i}] {c['title']} {loc} · v{c.get('version')} · effective {c['effective_from']} "
                             f"· level {c['authority_level']}"):
                st.write(c.get("quote") or "")
    with st.expander("Audit summary"):
        st.json(a["audit"])
        st.json(httpx.get(f"{API}/audit/{a['trace_id']}").json())
