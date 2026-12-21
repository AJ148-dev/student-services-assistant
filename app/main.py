"""FastAPI app implementing the Section 6 API contract."""
from __future__ import annotations

import json
import re
import shutil
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError, field_validator

from app import config, db, ingest, llm, service
from app.tools import ToolError, _student


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    ingest.seed_corpus()  # idempotent: only documents not yet indexed
    _seed_students()
    yield


def _seed_students():
    """Load the committed synthetic students once, if the DB has none."""
    from app import student_data
    with db.session() as c:
        if c.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0 and \
                (config.SEED_STUDENTS_DIR / "students.csv").exists():
            student_data.load(c, student_data.read_dir(config.SEED_STUDENTS_DIR))


app = FastAPI(title="University Student Services Assistant", version="1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    as_of_date: Optional[str] = Field(default=None, description="YYYY-MM-DD, defaults to today")

    @field_validator("as_of_date")
    @classmethod
    def _date(cls, v):
        if v in (None, ""):
            return None
        return date.fromisoformat(v).isoformat()


class Citation(BaseModel):
    doc_id: str
    title: Optional[str] = None
    section: Optional[str] = None
    page: Optional[int] = None
    version: Optional[str] = None
    effective_from: Optional[str] = None
    authority_level: Optional[int] = None
    quote: Optional[str] = None


class AnswerPart(BaseModel):
    type: str = Field(description="fact (retrieved) | calculation (tool) | explanation (AI-generated)")
    text: str
    citations: list[int] = Field(default=[], description="1-based indexes into `citations`")
    tool: Optional[str] = None


class AskResponse(BaseModel):
    trace_id: str
    answer_type: str = Field(description="retrieved_fact | calculated | explanation | conflict_flagged | not_found | refused")
    answer: str
    parts: list[AnswerPart]
    citations: list[Citation]
    conflicts: list[dict[str, Any]] = []
    upcoming_changes: list[dict[str, Any]] = []
    assumptions: list[str] = []
    notes: list[str] = []
    as_of_date: str
    audit: dict[str, Any]


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    status: str
    rules_extracted: int = 0


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, x_student_id: Optional[str] = Header(default=None)):
    sid = (x_student_id or "").strip().upper() or None
    if sid:
        if not re.fullmatch(r"S\d{4}", sid):
            raise HTTPException(400, "X-Student-Id must look like S1001")
        try:
            _student(sid)
        except ToolError:
            raise HTTPException(404, "Unknown student in X-Student-Id")
    return service.ask(req.question, sid, req.as_of_date or date.today().isoformat())


@app.post("/ingest", response_model=IngestResponse)
def ingest_doc(file: UploadFile = File(...), metadata: str = Form(..., description="JSON with Source Register fields")):
    try:
        meta = ingest.DocMetadata(**json.loads(metadata))
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        raise HTTPException(422, f"invalid metadata: {e}")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "upload")
    suffix = "." + safe.rsplit(".", 1)[-1].lower() if "." in safe else ""
    if suffix not in (".pdf", ".md", ".txt", ".markdown"):
        raise HTTPException(415, "supported file types: .pdf, .md, .txt")
    dest = config.UPLOAD_DIR / f"{re.sub(r'[^A-Za-z0-9_-]', '_', meta.doc_id)}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        out = ingest.ingest_file(dest, meta)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return out


@app.get("/audit/{trace_id}")
def audit(trace_id: str):
    rec = service.get_audit(trace_id)
    if not rec:
        raise HTTPException(404, "trace not found")
    return rec


@app.get("/documents")
def documents():
    return sorted(db.all_documents().values(), key=lambda d: (d["authority_level"], d["effective_from"]))


@app.get("/health")
def health():
    from app import vectorstore
    with db.session() as c:
        n_students = c.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    return {"status": "ok", "model": llm.active_model(), "embedding_model": "hash(mock)" if config.MOCK_EMBED else config.EMBED_MODEL,
            "documents": len(db.all_documents()), "chunks": vectorstore.collection().count(), "students": n_students,
            "precedence_mode": config.PRECEDENCE_MODE}
