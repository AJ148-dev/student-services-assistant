"""Document ingestion: parse (Markdown/TXT/PDF with OCR fallback) -> section-aware
chunks -> ChromaDB, rule extraction -> rule registry, metadata -> source register.
Used both by the seed script and by POST /ingest (live, no restart)."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app import config, db, rules, vectorstore

MAX_CHARS = 1400
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
SECTION_NO = re.compile(r"^(Q?\d+(?:\.\d+)*)[.)]?\s")
PAGE_MARK = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")
PDF_CLAUSE = re.compile(r"^\s*(\d+(?:\.\d+){0,3})[.)]?\s+[A-Z]")


class DocMetadata(BaseModel):
    """Source Register (Annex B) fields. Extra fields are kept in the register."""
    doc_id: str = Field(min_length=1)
    title: str
    authority_level: int = Field(ge=1, le=5)
    effective_from: str
    effective_to: Optional[str] = None
    doc_type: Optional[str] = None
    issuing_authority: Optional[str] = None
    version: Optional[str] = None
    programme_scope: list[str] = ["ALL"]
    batch_scope: list[str] = ["ALL"]
    supersedes: list = []
    source_url: Optional[str] = None
    synthetic: str = "N"

    @field_validator("effective_from", "effective_to")
    @classmethod
    def _iso(cls, v):
        if v in (None, ""):
            return None
        return datetime.strptime(str(v)[:10], "%Y-%m-%d").date().isoformat()

    @field_validator("programme_scope", "batch_scope", mode="before")
    @classmethod
    def _listify(cls, v):
        if v in (None, "", []):
            return ["ALL"]
        if isinstance(v, (str, int)):
            v = [x.strip() for x in str(v).split(",")]
        return [("ALL" if str(x).strip().lower() in {"all", "general", "*"} else str(x).strip()) for x in v]

    @field_validator("supersedes", mode="before")
    @classmethod
    def _sup(cls, v):
        if v in (None, ""):
            return []
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS or "|" in text:  # keep tables whole
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) > MAX_CHARS:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    return parts + ([cur] if cur else [])


def chunk_markdown(text: str) -> list[dict]:
    chunks, buf, page = [], [], None
    heading, section, title = "", None, ""

    def flush():
        body = "\n".join(buf).strip()
        if body:
            for part in _split_long(body):
                chunks.append({"text": part, "heading": heading, "section": section, "page": page})
        buf.clear()

    for line in text.splitlines():
        if m := PAGE_MARK.search(line):
            flush()
            page = int(m.group(1))
            continue
        if m := HEADING.match(line):
            flush()
            level, htext = len(m.group(1)), m.group(2).strip()
            if level == 1 and not title:
                title = htext
            heading = htext
            sm = SECTION_NO.match(htext)
            if sm:
                section = sm.group(1)
            elif level <= 2:
                section = None
            continue
        buf.append(line)
    flush()
    return chunks


def chunk_pdf(path: Path) -> list[dict]:
    import pdfplumber
    chunks, section = [], None
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < 30:  # scanned page -> OCR
                text = _ocr(page) or text
            for t in page.extract_tables() or []:
                rows = [" | ".join((c or "").replace("\n", " ") for c in row) for row in t if row]
                if rows:
                    text += "\n\n[TABLE]\n" + "\n".join(rows)
            buf = []
            for line in text.splitlines():
                m = PDF_CLAUSE.match(line)
                if m and buf:
                    chunks.extend({"text": p, "heading": "", "section": section, "page": pno}
                                  for p in _split_long("\n".join(buf)))
                    buf = []
                if m:
                    section = m.group(1)
                buf.append(line)
            if buf:
                chunks.extend({"text": p, "heading": "", "section": section, "page": pno}
                              for p in _split_long("\n".join(buf)))
    return chunks


def _ocr(page) -> str:
    try:
        import pytesseract
        return pytesseract.image_to_string(page.to_image(resolution=300).original)
    except Exception:  # tesseract not installed -> page skipped, reported via chunk count
        return ""


def parse(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return chunk_pdf(path)
    if suffix in {".md", ".txt", ".markdown"}:
        return chunk_markdown(path.read_text(encoding="utf-8", errors="replace"))
    raise ValueError(f"unsupported file type: {suffix} (use .pdf, .md or .txt)")


def ingest_file(path: Path, meta: DocMetadata, use_llm_rules: Optional[bool] = None) -> dict:
    use_llm = (not config.MOCK_LLM) if use_llm_rules is None else use_llm_rules
    chunks = parse(path)
    loc = lambda c: (f"§{c['section']}" if c.get("section") else "") + (f" p.{c['page']}" if c.get("page") else "")
    for c in chunks:
        # Contextual header improves retrieval of short clauses; the text shown to the LLM stays verbatim.
        c["embed_text"] = f"{meta.title} {loc(c)} {c['heading']}\n{c['text']}"
    extracted = []
    for c in chunks:
        for r in rules.extract_rules(c["text"], use_llm):
            extracted.append({**r, "section": c.get("section"), "page": c.get("page")})

    n = vectorstore.upsert_chunks(meta.doc_id, chunks)  # vectors first: a doc is registered only once searchable
    with db.session() as conn:
        conn.execute("""INSERT OR REPLACE INTO documents (doc_id, title, doc_type, issuing_authority,
            authority_level, version, effective_from, effective_to, programme_scope, batch_scope, supersedes,
            source_url, synthetic, file_path, chunks_indexed, ingested_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            meta.doc_id, meta.title, meta.doc_type, meta.issuing_authority, meta.authority_level, meta.version,
            meta.effective_from, meta.effective_to, json.dumps(meta.programme_scope), json.dumps(meta.batch_scope),
            json.dumps(meta.supersedes), meta.source_url, meta.synthetic, str(path), len(chunks),
            datetime.now(timezone.utc).isoformat(timespec="seconds")))
        rules.save_rules(conn, meta.doc_id, extracted)
    return {"doc_id": meta.doc_id, "chunks_indexed": n, "rules_extracted": len(extracted),
            "status": "indexed" if n else "empty"}


def seed_corpus(force: bool = False) -> list[dict]:
    """Ingest the source register. Skips documents already indexed (no re-ingest on restart)."""
    db.init_db()
    existing = db.all_documents()
    out = []
    for entry in json.loads(config.SOURCE_REGISTER.read_text()):
        if entry["doc_id"] in existing and not force:
            continue
        meta = DocMetadata(**{k: v for k, v in entry.items() if k != "file"})
        out.append(ingest_file(config.SEED_DOCS_DIR / entry["file"], meta))
    return out
