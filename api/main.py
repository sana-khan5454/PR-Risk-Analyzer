from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = PROJECT_ROOT / "vector_store" / "pr_faiss_index.bin"
MAP_PATH = PROJECT_ROOT / "vector_store" / "pr_map.json"
MODEL_CACHE_DIR = PROJECT_ROOT / ".model_cache"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 2

for cache_env in ("HF_HOME", "HF_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME"):
    os.environ.setdefault(cache_env, str(MODEL_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


app = FastAPI(title="PR Risk Analyzer", version="1.0.0")


class SimilarPrsRequest(BaseModel):
    pr_description: str = Field(..., min_length=1)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME, cache_folder=str(MODEL_CACHE_DIR))


@lru_cache(maxsize=1)
def get_index_and_map() -> tuple[Any, dict[int, dict[str, Any]]]:
    if not INDEX_PATH.exists() or not MAP_PATH.exists():
        raise FileNotFoundError(
            "FAISS artifacts are missing. Run `python vector_store/build_pr_index.py` first."
        )

    index = faiss.read_index(str(INDEX_PATH))
    with MAP_PATH.open("r", encoding="utf-8") as file:
        raw_map = json.load(file)

    pr_map = {int(position): pr for position, pr in raw_map.items()}
    if index.ntotal < TOP_K or len(pr_map) < TOP_K:
        raise ValueError("At least 2 indexed risky PRs are required.")

    return index, pr_map


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "message": "PR Risk Analyzer running"}


@app.post("/similar-prs")
def similar_prs(request: SimilarPrsRequest) -> dict[str, list[dict[str, Any]]]:
    try:
        index, pr_map = get_index_and_map()
        model = get_model()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    query_embedding = model.encode([request.pr_description], convert_to_numpy=True)
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    _, indices = index.search(query_embedding, TOP_K)
    matches = []
    for position in indices[0]:
        if int(position) in pr_map:
            match = pr_map[int(position)].copy()
            match.pop("id", None)
            matches.append(match)

    if len(matches) != TOP_K:
        raise HTTPException(status_code=500, detail="Unable to retrieve exactly 2 similar PRs.")

    return {"similar_prs": matches}
