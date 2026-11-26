"""FastAPI backend for Ask-a-Care-Resource React UI.

Run:
    uvicorn src.api:app --reload --port 8000
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import CONFIG
from src.pipeline import AskCarePipeline

app = FastAPI(title="Ask-a-Care-Resource API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

HISTORY_PATH = CONFIG.data_dir / "query_history.json"
_pipeline: AskCarePipeline | None = None


def get_pipeline() -> AskCarePipeline:
    """Lazily initialize the AskCarePipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = AskCarePipeline()
    return _pipeline


def _load_history() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_history(items: list[dict[str, Any]]) -> None:
    HISTORY_PATH.write_text(json.dumps(items[:100], indent=2, ensure_ascii=False), encoding="utf-8")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    mode: Literal["dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=CONFIG.top_k, ge=1, le=10)
    max_per_doc: int = Field(default=CONFIG.max_chunks_per_doc, ge=1, le=6)
    use_confidence_gate: bool = True
    save_history: bool = True


@app.get("/api/health")
def health() -> dict[str, Any]:
    pipe = get_pipeline()
    return {
        "status": "ok",
        "qdrant_target": pipe.retriever.qdrant_target,
        "collection": CONFIG.qdrant_collection,
        "chunks_loaded": len(pipe.retriever.chunks),
        "llm_model": pipe.generator.model,
        "default_top_k": CONFIG.top_k,
        "default_max_per_doc": CONFIG.max_chunks_per_doc,
        "confidence_threshold": CONFIG.confidence_threshold,
    }


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    result = pipe.ask(
        query=req.query.strip(),
        mode=req.mode,
        top_k=req.top_k,
        max_per_doc=req.max_per_doc,
        use_confidence_gate=req.use_confidence_gate,
    )
    entry = {
        "id": f"hist_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **result,
    }
    if req.save_history:
        items = _load_history()
        items.insert(0, entry)
        _save_history(items)
    return entry


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    return {"items": _load_history()}


@app.delete("/api/history/{item_id}")
def delete_history_item(item_id: str) -> dict[str, Any]:
    items = _load_history()
    filtered = [x for x in items if x.get("id") != item_id]
    _save_history(filtered)
    return {"deleted": len(items) - len(filtered), "items": filtered}


@app.delete("/api/history")
def clear_history() -> dict[str, Any]:
    _save_history([])
    return {"cleared": True, "items": []}


@app.get("/api/sources")
def list_sources() -> dict[str, Any]:
    manifest = json.loads(CONFIG.manifest_path.read_text(encoding="utf-8"))
    return manifest


@app.get("/api/eval")
def get_eval_results() -> dict[str, Any]:
    results_path = CONFIG.eval_output_dir / "experiment_results.json"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation results not found. Run python -m eval.evaluate first.")
    return json.loads(results_path.read_text(encoding="utf-8"))
