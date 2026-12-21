"""Run the evaluation set against one configuration (in-process, fresh data dir).

Usage:
  python eval/run_eval.py --name full                         # Ollama + bge + Annex A policy
  PRECEDENCE_MODE=naive python eval/run_eval.py --name naive  # baseline without precedence
  MOCK_LLM=true python eval/run_eval.py --name no-llm         # deterministic paths only
  EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 python eval/run_eval.py --name minilm
Writes eval/results/<name>.json. eval/report.py turns all results into eval/RESULTS.md.
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="ssa_eval_"))

from app import config, db, ingest, service, student_data  # noqa: E402


def check(item, resp):
    ans = resp["answer"].lower()
    cited = {c["doc_id"] for c in resp["citations"]}
    type_ok = resp["answer_type"] in item["expect_types"]
    content_ok = all(s.lower() in ans for s in item["must_include"]) and \
        not any(s.lower() in ans for s in item["must_not_include"])
    cite_ok = set(item["expect_docs"]) <= cited and not (set(item["forbid_docs"]) & cited)
    return {"type_ok": type_ok, "content_ok": content_ok, "citation_ok": cite_ok,
            "pass": type_ok and content_ok and cite_ok, "cited": sorted(cited)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--only", help="comma-separated question ids")
    a = ap.parse_args()
    db.init_db()
    ingest.seed_corpus()
    with db.session() as c:
        student_data.load(c, student_data.read_dir(config.SEED_STUDENTS_DIR))
    items = [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").open()]
    if a.only:
        items = [i for i in items if i["id"] in a.only.split(",")]

    rows = []
    for it in items:
        t0 = time.perf_counter()
        resp = service.ask(it["question"], it["student_id"], it["as_of_date"])
        lat = (time.perf_counter() - t0) * 1000
        r = {**it, **check(it, resp), "answer_type": resp["answer_type"], "answer": resp["answer"],
             "latency_ms": round(lat), "tokens": resp["audit"]["tokens"], "trace_id": resp["trace_id"]}
        rows.append(r)
        print(f"{it['id']} {'PASS' if r['pass'] else 'FAIL'} [{it['category']}] {resp['answer_type']:<16} "
              f"{lat:6.0f}ms  {it['question'][:70]}", flush=True)

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["pass"])
    nf = [r for r in rows if "not_found" in r["expect_types"]]
    predicted_nf = [r for r in rows if r["answer_type"] == "not_found"]
    answerable = [r for r in rows if r["expect_docs"]]
    lats = [r["latency_ms"] for r in rows]
    summary = {
        "name": a.name,
        "config": {"llm": "mock" if config.MOCK_LLM else config.OLLAMA_MODEL, "embed": config.EMBED_MODEL if not config.MOCK_EMBED else "hash",
                   "precedence": config.PRECEDENCE_MODE, "top_k": config.TOP_K, "min_relevance": config.MIN_RELEVANCE},
        "n": len(rows),
        "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 3),
        "answer_type_accuracy": round(sum(r["type_ok"] for r in rows) / len(rows), 3),
        "content_accuracy": round(sum(r["content_ok"] for r in rows) / len(rows), 3),
        "citation_accuracy": round(sum(r["citation_ok"] for r in answerable) / max(1, len(answerable)), 3),
        "abstention_recall": round(sum(r["answer_type"] == "not_found" for r in nf) / max(1, len(nf)), 3),
        "abstention_precision": round(sum("not_found" in r["expect_types"] for r in predicted_nf) / max(1, len(predicted_nf)), 3),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "latency_ms_p50": round(statistics.median(lats)), "latency_ms_p95": round(sorted(lats)[int(0.95 * (len(lats) - 1))]),
        "tokens_total": sum(r["tokens"]["prompt"] + r["tokens"]["completion"] for r in rows),
    }
    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
