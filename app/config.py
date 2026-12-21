"""Runtime configuration. Everything is an environment variable so judges can
switch modes without code changes."""
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
import logging  # noqa: E402

for _name in ("chromadb.telemetry", "chromadb.telemetry.product.posthog", "chromadb.segment.impl.vector.local_persistent_hnsw"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "var"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "university.db"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", DATA_DIR / "chroma"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", DATA_DIR / "uploads"))
AUDIT_LOG = Path(os.getenv("AUDIT_LOG", DATA_DIR / "audit.jsonl"))
SEED_DOCS_DIR = ROOT / "data" / "docs"
SOURCE_REGISTER = ROOT / "data" / "source_register.json"
SEED_STUDENTS_DIR = ROOT / "data" / "students"

# LLM
MOCK_LLM = _bool("MOCK_LLM")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")  # small on purpose: the LLM only routes and phrases
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "2m")  # unload soon after use
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
# Optional cloud fallback (OpenAI-compatible). Off unless CLOUD_FALLBACK=true. Disclosed in README.
CLOUD_FALLBACK = _bool("CLOUD_FALLBACK")
CLOUD_BASE_URL = os.getenv("CLOUD_BASE_URL", "")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "")

# Embeddings
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
MOCK_EMBED = _bool("MOCK_EMBED")  # hashing embedder for fast tests, no model download

# Retrieval
TOP_K = int(os.getenv("TOP_K", "8"))
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.35"))  # cosine similarity floor
# Share of the question's content words that must appear in a chunk for it to count as evidence
MIN_COVERAGE = float(os.getenv("MIN_COVERAGE", "0.5"))

# "policy" = Annex A resolver; "naive" = no precedence (baseline used only in evaluation)
PRECEDENCE_MODE = os.getenv("PRECEDENCE_MODE", "policy")

NOT_FOUND_MSG = "I could not find this information in the authorised university sources."

for d in (DATA_DIR, CHROMA_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)
