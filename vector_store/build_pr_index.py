from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INCIDENTS_PATH = PROJECT_ROOT / "incidents" / "risky_prs.json"
INDEX_PATH = PROJECT_ROOT / "vector_store" / "pr_faiss_index.bin"
MAP_PATH = PROJECT_ROOT / "vector_store" / "pr_map.json"
MODEL_CACHE_DIR = PROJECT_ROOT / ".model_cache"
MODEL_NAME = "all-MiniLM-L6-v2"

for cache_env in ("HF_HOME", "HF_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME"):
    os.environ.setdefault(cache_env, str(MODEL_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def main() -> None:
    if not INCIDENTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {INCIDENTS_PATH}. Run `python data/filter_risky_prs.py` first."
        )

    with INCIDENTS_PATH.open("r", encoding="utf-8") as file:
        risky_prs = json.load(file)

    if not isinstance(risky_prs, list) or len(risky_prs) < 2:
        raise ValueError("incidents/risky_prs.json must contain at least 2 PR objects.")

    print(f"Loading risky_prs.json... {len(risky_prs)} PRs loaded")
    descriptions = [str(pr.get("description", "")).strip() for pr in risky_prs]
    if any(not description for description in descriptions):
        raise ValueError("Every PR object must include a non-empty description field.")

    print("Embedding descriptions using all-MiniLM-L6-v2...")
    model = SentenceTransformer(MODEL_NAME, cache_folder=str(MODEL_CACHE_DIR))
    embeddings = model.encode(descriptions, convert_to_numpy=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    print(f"Embedding complete. Shape: {embeddings.shape}")

    print("Building FAISS flat L2 index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"Index built. Total vectors: {index.ntotal}")

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Saving pr_faiss_index.bin...")
    faiss.write_index(index, str(INDEX_PATH))

    pr_map = {str(position): pr for position, pr in enumerate(risky_prs)}
    print("Saving pr_map.json...")
    with MAP_PATH.open("w", encoding="utf-8") as file:
        json.dump(pr_map, file, indent=2, ensure_ascii=False)
    print("Done. Index is ready.")


if __name__ == "__main__":
    main()
