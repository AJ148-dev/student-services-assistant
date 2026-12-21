"""Ingest every document in data/source_register.json (skips ones already indexed).
Usage: python scripts/ingest_corpus.py [--force]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import ingest  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true", help="re-ingest documents already indexed")
for r in ingest.seed_corpus(force=ap.parse_args().force):
    print(r)
