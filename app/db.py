"""SQLite: Annex C student schema (unchanged column names), plus our own tables
for the source register (documents) and the rule registry."""
import json
import sqlite3
from contextlib import contextmanager

from app import config

SCHEMA = """
-- ===== Annex C (fixed; columns may be added, never renamed/removed) =====
CREATE TABLE IF NOT EXISTS students (
    student_id       TEXT PRIMARY KEY CHECK (student_id GLOB 'S[0-9][0-9][0-9][0-9]'),
    full_name        TEXT NOT NULL,
    programme        TEXT NOT NULL,
    batch_year       INTEGER NOT NULL,
    current_semester INTEGER NOT NULL CHECK (current_semester BETWEEN 1 AND 10),
    cgpa             REAL NOT NULL CHECK (cgpa BETWEEN 0 AND 10),
    active_backlogs  INTEGER NOT NULL CHECK (active_backlogs >= 0)
);
CREATE TABLE IF NOT EXISTS courses (
    course_code TEXT PRIMARY KEY,
    course_name TEXT NOT NULL,
    programme   TEXT NOT NULL,
    semester    INTEGER NOT NULL,
    credits     INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    student_id       TEXT NOT NULL REFERENCES students(student_id),
    course_code      TEXT NOT NULL REFERENCES courses(course_code),
    classes_held     INTEGER NOT NULL CHECK (classes_held > 0),
    classes_attended INTEGER NOT NULL CHECK (classes_attended >= 0 AND classes_attended <= classes_held),
    PRIMARY KEY (student_id, course_code)
);
CREATE TABLE IF NOT EXISTS results (
    student_id     TEXT NOT NULL REFERENCES students(student_id),
    course_code    TEXT NOT NULL REFERENCES courses(course_code),
    internal_marks INTEGER NOT NULL CHECK (internal_marks BETWEEN 0 AND 40),
    external_marks INTEGER NOT NULL CHECK (external_marks BETWEEN 0 AND 60),
    total_marks    INTEGER NOT NULL CHECK (total_marks = internal_marks + external_marks),
    result         TEXT NOT NULL CHECK (result IN ('PASS','FAIL','ABSENT','DETAINED')),
    PRIMARY KEY (student_id, course_code)
);

-- ===== Our additions =====
-- Source register (Annex B) + live-ingested documents
CREATE TABLE IF NOT EXISTS documents (
    doc_id            TEXT PRIMARY KEY,
    title             TEXT NOT NULL,
    doc_type          TEXT,
    issuing_authority TEXT,
    authority_level   INTEGER NOT NULL CHECK (authority_level BETWEEN 1 AND 5),
    version           TEXT,
    effective_from    TEXT NOT NULL,
    effective_to      TEXT,
    programme_scope   TEXT NOT NULL DEFAULT '["ALL"]',
    batch_scope       TEXT NOT NULL DEFAULT '["ALL"]',
    supersedes        TEXT NOT NULL DEFAULT '[]',
    source_url        TEXT,
    synthetic         TEXT DEFAULT 'N',
    file_path         TEXT,
    chunks_indexed    INTEGER DEFAULT 0,
    ingested_at       TEXT
);
-- Rule registry: every threshold a tool uses, traced to a clause
CREATE TABLE IF NOT EXISTS rules (
    rule_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_key   TEXT NOT NULL,
    value      REAL NOT NULL,
    doc_id     TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section    TEXT,
    page       INTEGER,
    quote      TEXT NOT NULL,
    extracted_by TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rules_key ON rules(rule_key);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with session() as c:
        c.executescript(SCHEMA)


def doc_row_to_meta(row: sqlite3.Row) -> dict:
    d = dict(row)
    for k in ("programme_scope", "batch_scope", "supersedes"):
        d[k] = json.loads(d[k]) if d.get(k) else ([] if k == "supersedes" else ["ALL"])
    return d


def all_documents() -> dict[str, dict]:
    with session() as c:
        return {r["doc_id"]: doc_row_to_meta(r) for r in c.execute("SELECT * FROM documents")}
