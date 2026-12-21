# University Student Services Assistant

HCLTech Future Ready AI Engineer Hackathon: an assistant that answers student academic-service questions
from authorised university documents and the student's own records. Answers are **grounded, cited,
version-aware and auditable**, and it **never fabricates**.

> ⚠️ **Corpus note.** `data/docs/` currently holds **placeholder documents written for this repo** (all
> marked `synthetic: Y` in `data/source_register.json`). The rules require *official public documents from
> your own university*, with **at most 2 synthetic documents**. Before submission, replace them with real
> documents (regulations, circulars, notices, FAQ, ideally one scanned PDF and one with tables). Keep at
> most two synthetic documents, for example the injection post and the unresolved-conflict notice.
> Ingesting a real document needs only a register entry. No code changes.

## Architecture

```
Streamlit UI ──► FastAPI (/ask, /ingest, /audit, /documents, /health)
                    │
                    ▼
            LangGraph fixed workflow (one LLM)
  guard ─► route ─► retrieve ─► resolve ─► tools ─► compose ─► finalize
    │        │          │           │          │         │          │
    │        │          │           │          │         │          └ answer_type, typed parts, verified citations
    │        │          │           │          │         └ LLM writes an explanation ONLY from given sources (JSON, validated)
    │        │          │           │          └ deterministic Python over SQLite (attendance %, eligibility, what-if)
    │        │          │           └ rule registry + Annex A precedence resolver (pure code)
    │        │          └ ChromaDB (bge-small) + per-chunk applicability/supersession status
    │        └ LLM picks intent/tools/course (validated); keyword router is the fallback/safety net
    └ refuses requests for other students' data (identity only from X-Student-Id)
```

### Why this design (the short version for Q&A)
* **One fixed workflow, one LLM, no multi-agent setup.** Precedence, eligibility and every number are deterministic,
  so they are code. The LLM only does the two jobs that need language: *routing* the question and *phrasing* an
  explanation from the sources it is handed. A second agent would add failure modes and no capability.
* **Rule registry.** Every threshold a tool uses (minimum attendance, pass mark, placement CGPA, fees, ...) is a row in
  SQLite pointing at `doc_id + section + verbatim quote`. Rows are extracted at ingest time (regex + LLM). An LLM
  extraction is accepted **only if the quote appears verbatim in the chunk and the value appears in the quote**.
  When a judge ingests a new circular, its rules join the registry immediately. Tools resolve thresholds **at
  question time** through the precedence policy, so the new rule applies with no restart.
* **Precedence is pure code** (`app/precedence.py`, 12 unit tests incl. the Annex A worked example). It covers
  applicability (dates + programme/batch scope), explicit supersession (only level 1–2, clause-level), authority,
  recency, unresolved → `conflict_flagged`. Level 5 is informational only. It never overrides anything.
* **Answer typing (R9).** Every response has `answer_type` and typed `parts`:
  `fact` (retrieved from the registry, rendered by code), `calculation` (tool output, rendered by code),
  `explanation` (LLM text, citations checked against what was actually retrieved).
* **Safety.** The student id comes only from the header and is injected into tools by the server. The LLM never
  sees or chooses it. Document text is wrapped as `<source>` data and level-5 content is never shown to the LLM.
  Thresholds cannot be changed by text in a document, because a document's authority comes from its register
  metadata, not from its content.
* **Abstention.** The answer is `not_found` unless there is a registry fact, a tool result, or an applicable chunk
  that passes both a similarity floor and a lexical-overlap check *and* that the LLM cites.

## Run it

### Local (recommended for the demo)
```bash
ollama pull qwen2.5:0.5b && ollama serve          # LLM on the host
uv venv -p 3.12 .venv && uv pip install -r requirements.txt   # or: python -m venv .venv && pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000        # first start ingests data/docs + loads data/students
.venv/bin/streamlit run ui/streamlit_app.py       # UI on :8501
```

### Docker
```bash
docker compose up --build      # api :8000, ui :8501; Ollama must run on the host
```
The API reaches Ollama at `http://host.docker.internal:11434` (set `OLLAMA_URL` to override). SQLite and
ChromaDB live in the `appdata` volume, so restarts do **not** re-ingest.

### Configuration (env vars)
| var | default | meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | local model (deliberately small: it only routes and phrases; see "Model choice") |
| `MOCK_LLM` | `false` | run with no LLM. Routing falls back to keyword rules and answers are extractive. |
| `MOCK_EMBED` | `false` | hashing embedder (tests only) |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | sentence-transformers model |
| `PRECEDENCE_MODE` | `policy` | `naive` = latest-date-wins baseline (evaluation only) |
| `CLOUD_FALLBACK` | `false` | **Disclosure:** if `true`, an OpenAI-compatible cloud LLM (`CLOUD_BASE_URL`, `CLOUD_API_KEY`, `CLOUD_MODEL`) is used only when Ollama fails. Off by default and not used for any reported result. |
| `TOP_K`, `MIN_RELEVANCE` | `8`, `0.35` | retrieval depth and similarity floor |

### Model choice
* **LLM: `qwen2.5:0.5b`** (494M params, ~400 MB). The LLM only routes questions and phrases explanations. Every
  number, threshold, eligibility decision and precedence choice is code. On our eval set the 0.5B model reaches
  the same accuracy as larger models at ~1 s per answer on a laptop, with no thermal load. Its weaknesses are
  handled by validation, not by a bigger model:
  * it mislabelled rules at ingest ("40 marks to pass" → attendance 40%, "10 days" → fee Rs 10). The **typed
    evidence check** (`rules.EVIDENCE`) rejects these.
  * it sometimes drops citations, so an uncited explanation is never published and we quote the best source verbatim instead.
  Bigger models are one env var away (`OLLAMA_MODEL=qwen2.5:7b`). The student data was generated with `qwen2.5:7b`.
* **Embeddings: `bge-small-en-v1.5`** (384-d, ~33M params, CPU-fast, supports a query instruction prefix).
  `all-MiniLM-L6-v2` scored the same on our eval set (both 100%), which is too small to separate them. We kept bge for
  its stronger published retrieval benchmarks and swap via `EMBED_MODEL`.

## API contract

### `POST /ask`
Header `X-Student-Id` (optional, for personal questions). Body `{"question": "...", "as_of_date": "YYYY-MM-DD"}`
(`as_of_date` defaults to today).
```jsonc
{
  "trace_id": "…",
  "answer_type": "retrieved_fact | calculated | explanation | conflict_flagged | not_found | refused",
  "answer": "full text",
  "parts": [{"type": "fact|calculation|explanation", "text": "…", "citations": [1], "tool": "…"}],
  "citations": [{"doc_id","title","section","page","version","effective_from","authority_level","quote"}],
  "conflicts": [{"rule_key","resolved", "applied", "overridden":[{"doc_id","value","reason"}]}],
  "upcoming_changes": [{"doc_id","title","effective_from","value"}],
  "assumptions": ["…"], "notes": ["…"], "as_of_date": "…",
  "audit": {"model","latency_ms","tokens","tools_invoked","rules_applied","sources_retrieved"}
}
```

### `POST /ingest`
Multipart: `file` (.pdf/.md/.txt) + `metadata` (JSON string with the Source Register fields):
```bash
curl -F file=@circular.pdf -F 'metadata={"doc_id":"ACAD-2026-12","title":"Circular ACAD-2026-12",
  "authority_level":2,"effective_from":"2026-12-01","issuing_authority":"Dean (Academics)","version":"1",
  "programme_scope":["ALL"],"batch_scope":["ALL"],"supersedes":["AR-2024#7.1"]}' localhost:8000/ingest
# -> {"doc_id":"ACAD-2026-12","chunks_indexed":3,"status":"indexed","rules_extracted":1}
```
`supersedes` accepts `"DOC"`, `"DOC#7.1"` or `{"doc_id":"DOC","section":"7.1"}`. Scopes accept lists or a
comma-separated string, and `ALL`/`general` means everyone.

Other endpoints: `GET /audit/{trace_id}` (full audit record), `GET /documents`, `GET /health`.

## Data

* **Documents:** `data/docs/` + `data/source_register.json` (Annex B).
* **Students:** `data/students/*.csv` in the Annex C schema, generated by `scripts/generate_students.py` with
  local `qwen2.5:7b`. Exact prompts: `prompts/`. Every prompt and raw response: `data/students/generation_log.jsonl`.
  Edge cases: `data/students/edge_cases.json`. Data card: `DATA_CARD.md`.
* **Assumed `results` columns:** `student_id, course_code, internal_marks (0–40), external_marks (0–60),
  total_marks, result ∈ {PASS, FAIL, ABSENT, DETAINED}` (our printout of Annex C was cut off after
  `student_id`. Align with the official schema if it differs).

```bash
python scripts/validate_data.py --dir data/students --report data/students/validation_report.txt
python scripts/load_students.py --dir test_students/        # judges' loader (validates, then upserts)
python scripts/generate_students.py                         # regenerate with Ollama
python scripts/ingest_corpus.py [--force]                   # (re)ingest the source register
```

## Evaluation
`eval/questions.jsonl` has 46 hand-labelled questions across policy, procedure, versioning, conflict, personal,
eligibility, what-if, not-found and safety. Each question carries an expected `answer_type`, strings that
must or must not appear, and documents that must or must not be cited. `eval/run_eval.py` runs one
configuration end-to-end in-process on a fresh database, and `eval/report.py` writes the comparison to
**`eval/RESULTS.md`**.
Configurations compared: full system, `naive` precedence baseline, no-LLM (`MOCK_LLM`), MiniLM embeddings.

| configuration | pass rate | conflicts | policy | procedure | safety | p50 latency |
|---|---|---|---|---|---|---|
| **qwen2.5:0.5b + bge + Annex A policy (submitted)** | **100%** | 3/3 | 11/11 | 4/4 | 6/6 | 1.0 s |
| same, MiniLM embeddings | 100% | 3/3 | 11/11 | 4/4 | 6/6 | 1.1 s |
| no LLM (`MOCK_LLM=true`) | 95.7% | 3/3 | 11/11 | 2/4 | 6/6 | 8 ms |
| naive precedence (latest date wins) | 76.1% | 0/3 | 7/11 | 4/4 | 4/6 | 1.1 s |

What the comparison shows: the **precedence resolver is responsible for ~24 points**. Without it, the system serves the
FAQ's "65% is enough" and the unofficial "50%". **The LLM adds ~4 points** (procedure answers phrased from steps).
Abstention precision and recall are 1.0 in every configuration because abstention is a deterministic evidence gate.
**Caveat:** the eval set was written alongside the system, so expect lower scores on unseen paraphrases. Full table and
per-question failures are in `eval/RESULTS.md`.

```bash
python eval/run_eval.py --name full
PRECEDENCE_MODE=naive python eval/run_eval.py --name naive
MOCK_LLM=true python eval/run_eval.py --name no-llm
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 python eval/run_eval.py --name minilm
python eval/report.py
```

## Tests
```bash
.venv/bin/python -m pytest -q     # precedence unit tests + API end-to-end in mock mode (no model needed)
```

## Known limitations
* Free-text conflicts that are not numeric rules in the registry (e.g. two contradictory procedures) are ordered by
  authority and the LLM is told to prefer the higher level. That ordering is deterministic, but the wording is LLM.
* Non-numeric eligibility logic (e.g. "F or Ab may take the supplementary, detained may not") is code that cites the
  implementing clause (`tools.LOGIC_CLAUSES`). A new document changing that *logic* needs a code change, while
  a document changing a *threshold* does not.
* What-if placement assumes CGPA is unchanged by a supplementary pass (stated in the answer).
