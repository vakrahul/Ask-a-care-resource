"""Dual-mode retriever: Qdrant Dense-only vs. Hybrid (Dense + BM25 via RRF).

Design notes:
- Dense retrieval uses `intfloat/multilingual-e5-small` (with `query: ` prefix)
  against Qdrant Cloud (or local ./qdrant_db fallback).
- Sparse retrieval uses BM25Okapi over normalized domain tokens so exact Indian
  scheme codes (80TTB, 194P, 14567, IGNOAPS, SCSS, RVY) are never missed.
- Hybrid fusion uses scale-invariant Reciprocal Rank Fusion (RRF, k=60).
- A per-document cap (`max_per_doc=2`) prevents table-heavy documents (e.g.
  district beneficiary tables) from crowding out concise policy documents.
- The ML confidence gate always inspects the raw Dense cosine similarity
  (not RRF rank score), because RRF scores are rank-only and uncalibrated.
"""

from __future__ import annotations

import atexit
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import CONFIG
from src.ingest import get_qdrant_client

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving statutory codes like 80ttb, 14567."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    pillar: str
    title: str
    agency: str
    source_url: str
    section: str
    text: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rank: int


class CareRetriever:
    """Lazy-cached hybrid retriever backed by Qdrant and local BM25."""

    def __init__(self) -> None:
        self.embed_model = SentenceTransformer(CONFIG.embedding_model_name)
        self.qdrant_client, self.qdrant_target = get_qdrant_client()
        atexit.register(self._safe_close)

        # Load processed chunks for BM25 sparse search + exact lookup
        self.chunks: list[dict[str, Any]] = []
        with CONFIG.processed_chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        self.chunk_by_id: dict[str, dict[str, Any]] = {
            ch["chunk_id"]: ch for ch in self.chunks
        }
        tokenized_corpus = [
            tokenize_for_bm25(f"{ch['title']} {ch['section']} {ch['text']}")
            for ch in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _safe_close(self) -> None:
        try:
            self.qdrant_client.close()
        except Exception:
            pass

    def _dense_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        q_vec = self.embed_model.encode(
            f"query: {query}", normalize_embeddings=True
        ).tolist()
        points = self.qdrant_client.query_points(
            collection_name=CONFIG.qdrant_collection,
            query=q_vec,
            limit=limit,
        ).points
        return [(p.payload["chunk_id"], float(p.score)) for p in points]

    def _bm25_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:limit]
        return [
            (self.chunks[i]["chunk_id"], float(scores[i]))
            for i in ranked_indices
            if scores[i] > 0.0
        ]

    def retrieve(
        self,
        query: str,
        mode: Literal["dense", "hybrid"] = "hybrid",
        top_k: int | None = None,
        max_per_doc: int | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Retrieve top-k chunks and return diagnostic metadata + timing."""
        t0 = time.perf_counter()
        k = top_k or CONFIG.top_k
        pool_k = CONFIG.candidate_pool_k
        cap = CONFIG.max_chunks_per_doc if max_per_doc is None else max_per_doc

        dense_hits = self._dense_search(query, limit=pool_k)
        dense_score_map = {cid: score for cid, score in dense_hits}
        dense_rank_map = {cid: rank for rank, (cid, _) in enumerate(dense_hits, start=1)}

        bm25_score_map: dict[str, float] = {}
        bm25_rank_map: dict[str, int] = {}

        if mode == "hybrid":
            bm25_hits = self._bm25_search(query, limit=pool_k)
            bm25_score_map = {cid: score for cid, score in bm25_hits}
            bm25_rank_map = {cid: rank for rank, (cid, _) in enumerate(bm25_hits, start=1)}

            candidate_ids = list(dict.fromkeys([cid for cid, _ in dense_hits] + [cid for cid, _ in bm25_hits]))
            scored_ids: list[tuple[str, float]] = []
            for cid in candidate_ids:
                rrf = 0.0
                if cid in dense_rank_map:
                    rrf += 1.0 / (CONFIG.rrf_k + dense_rank_map[cid])
                if cid in bm25_rank_map:
                    rrf += 1.0 / (CONFIG.rrf_k + bm25_rank_map[cid])
                scored_ids.append((cid, rrf))
            scored_ids.sort(key=lambda x: x[1], reverse=True)
        else:
            scored_ids = [(cid, score) for cid, score in dense_hits]

        # Apply per-document diversity cap while filling up to top_k
        selected: list[RetrievedChunk] = []
        doc_counts: Counter[str] = Counter()
        overflow: list[tuple[str, float]] = []

        for cid, primary_score in scored_ids:
            ch = self.chunk_by_id[cid]
            if cap and doc_counts[ch["doc_id"]] >= cap:
                overflow.append((cid, primary_score))
                continue
            doc_counts[ch["doc_id"]] += 1
            selected.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=ch["doc_id"],
                    pillar=ch["pillar"],
                    title=ch["title"],
                    agency=ch["agency"],
                    source_url=ch["source_url"],
                    section=ch["section"],
                    text=ch["text"],
                    dense_score=dense_score_map.get(cid, 0.0),
                    bm25_score=bm25_score_map.get(cid, 0.0),
                    rrf_score=primary_score if mode == "hybrid" else 0.0,
                    rank=len(selected) + 1,
                )
            )
            if len(selected) == k:
                break

        # If corpus/cap left fewer than k results, backfill from overflow
        for cid, primary_score in overflow:
            if len(selected) >= k:
                break
            ch = self.chunk_by_id[cid]
            selected.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=ch["doc_id"],
                    pillar=ch["pillar"],
                    title=ch["title"],
                    agency=ch["agency"],
                    source_url=ch["source_url"],
                    section=ch["section"],
                    text=ch["text"],
                    dense_score=dense_score_map.get(cid, 0.0),
                    bm25_score=bm25_score_map.get(cid, 0.0),
                    rrf_score=primary_score if mode == "hybrid" else 0.0,
                    rank=len(selected) + 1,
                )
            )

        t_retrieve_ms = (time.perf_counter() - t0) * 1000.0
        top_dense = max((c.dense_score for c in selected), default=0.0)
        top_dense_global = dense_hits[0][1] if dense_hits else 0.0

        meta = {
            "mode": mode,
            "t_retrieve_ms": round(t_retrieve_ms, 1),
            "top_dense_score": round(max(top_dense, top_dense_global), 4),
            "qdrant_target": self.qdrant_target,
        }
        return selected, meta
