"""Phase 3 CLI: Build BM25 + FAISS dense embedding index over cleaned Open-I studies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.index import DEFAULT_INDEX_DIR, EMBEDDING_MODEL_NAME, build_hybrid_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 3 hybrid BM25 + FAISS index.")
    parser.add_argument("--input", type=Path, default=Path("data/cleaned_studies.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model", type=str, default=EMBEDDING_MODEL_NAME)
    args = parser.parse_args()

    info = build_hybrid_index(
        cleaned_jsonl=args.input,
        index_dir=args.index_dir,
        model_name=args.model,
    )
    print(
        f"Built hybrid index in {info['index_dir']}: "
        f"{info['num_studies']} studies, dim={info['embedding_dim']}, model={info['model_name']}"
    )


if __name__ == "__main__":
    main()
