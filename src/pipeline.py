"""End-to-end RAG pipeline combining Hybrid/Dense retrieval, ML gate, and cited LLM.

CLI usage:
    python -m src.pipeline "What is the maximum deposit in SCSS?"
    python -m src.pipeline --mode dense "Nanna 68, Telangana pension entha?"
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any, Literal

from src.config import CONFIG
from src.generator import GroundedGenerator
from src.retriever import CareRetriever

GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hii+|namaste|namaskaram|good\s+(morning|afternoon|evening)|help)\s*[!?.]*\s*$",
    re.IGNORECASE,
)


class AskCarePipeline:
    """Reusable pipeline class for CLI, evaluation harness, and FastAPI/UI."""

    def __init__(self) -> None:
        self.retriever = CareRetriever()
        self.generator = GroundedGenerator()

    def ask(
        self,
        query: str,
        mode: Literal["dense", "hybrid"] = "hybrid",
        top_k: int | None = None,
        confidence_threshold: float | None = None,
        use_confidence_gate: bool = True,
        max_per_doc: int | None = None,
    ) -> dict[str, Any]:
        """Run retrieval -> ML confidence gate -> grounded generation."""
        t_start = time.perf_counter()
        tau = CONFIG.confidence_threshold if confidence_threshold is None else confidence_threshold

        if GREETING_RE.match(query):
            t_total_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "query": query,
                "answer": (
                    "- Hello! I can help you look up verified Indian senior-citizen entitlements from 32 official government sources.\n"
                    "- Ask about **Healthcare** (Ayushman Vay Vandana 70+, NPHCE, RVY assistive devices).\n"
                    "- Ask about **Pensions & Legal Rights** (IGNOAPS, Telangana Aasara, MWPSC Act 2007 maintenance & property rights).\n"
                    "- Ask about **Tax & Savings** (SCSS limits/rates, POMIS, Sections 80TTB, 80D, 194P) or **Elderline 14567** — in English, Hinglish, or Telugu-English."
                ),
                "is_refusal": False,
                "is_greeting": True,
                "gate_triggered": False,
                "mode": mode,
                "confidence_threshold": tau,
                "top_dense_score": 1.0,
                "cited_sources": [],
                "cited_indices": [],
                "invalid_indices": [],
                "has_valid_citation": False,
                "retrieved_chunks": [],
                "t_retrieve_ms": 0.0,
                "t_llm_ms": 0.0,
                "t_total_ms": round(t_total_ms, 1),
            }

        chunks, ret_meta = self.retriever.retrieve(
            query=query,
            mode=mode,
            top_k=top_k,
            max_per_doc=max_per_doc,
        )

        # Layer 1: Pre-LLM ML Cosine Similarity Abstention Gate
        if use_confidence_gate and ret_meta["top_dense_score"] < tau:
            t_total_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "query": query,
                "answer": CONFIG.REFUSAL_TEXT,
                "is_refusal": True,
                "gate_triggered": True,
                "mode": mode,
                "confidence_threshold": tau,
                "top_dense_score": ret_meta["top_dense_score"],
                "cited_sources": [],
                "cited_indices": [],
                "invalid_indices": [],
                "has_valid_citation": False,
                "retrieved_chunks": [ch.__dict__ for ch in chunks],
                "t_retrieve_ms": ret_meta["t_retrieve_ms"],
                "t_llm_ms": 0.0,
                "t_total_ms": round(t_total_ms, 1),
            }

        # Layer 2: Grounded Groq Generation + Citation Verification
        gen_out = self.generator.generate(query=query, chunks=chunks)
        t_total_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "query": query,
            "answer": gen_out["answer"],
            "is_refusal": gen_out["is_refusal"],
            "gate_triggered": False,
            "mode": mode,
            "confidence_threshold": tau,
            "top_dense_score": ret_meta["top_dense_score"],
            "model": gen_out["model"],
            "cited_sources": gen_out["cited_sources"],
            "cited_indices": gen_out["cited_indices"],
            "invalid_indices": gen_out["invalid_indices"],
            "has_valid_citation": gen_out["has_valid_citation"],
            "retrieved_chunks": [ch.__dict__ for ch in chunks],
            "t_retrieve_ms": ret_meta["t_retrieve_ms"],
            "t_llm_ms": gen_out["t_llm_ms"],
            "t_total_ms": round(t_total_ms, 1),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask-a-Care-Resource CLI")
    parser.add_argument("query", type=str, help="Question about Indian senior-citizen care/schemes")
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=CONFIG.top_k)
    parser.add_argument("--no-gate", action="store_true", help="Disable pre-LLM confidence gate")
    parser.add_argument("--json", action="store_true", help="Print full JSON output")
    args = parser.parse_args()

    pipeline = AskCarePipeline()
    res = pipeline.ask(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        use_confidence_gate=not args.no_gate,
    )

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    print(f"\n[Mode: {res['mode']} | Top Dense: {res['top_dense_score']:.4f} | "
          f"Gate Triggered: {res['gate_triggered']} | Latency: {res['t_total_ms']} ms]")
    print("\nAnswer:\n" + res["answer"])
    if res["cited_sources"]:
        print("\nCitations:")
        for src in res["cited_sources"]:
            print(f"  [{src['cite_id']}] {src['title']} — {src['section']} ({src['source_url']})")


if __name__ == "__main__":
    main()
