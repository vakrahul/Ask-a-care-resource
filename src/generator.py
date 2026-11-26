"""Grounded answer generator with strict inline citation checks via Groq/Cerebras."""

from __future__ import annotations

import re
import time
from typing import Any

from openai import OpenAI

from src.config import CONFIG
from src.retriever import RetrievedChunk

CITATION_RE = re.compile(r"[\[\【]\s*C(\d+)\s*[\]\】]")

SYSTEM_PROMPT = """You are Ask-a-Care-Resource, a factual assistant helping families find verified senior citizen entitlements and care schemes in India.

STRICT RULES:
1. Answer ONLY using facts explicitly stated in the provided Context Chunks [C1]..[Ck].
2. Every factual claim MUST include an inline citation like [C1] or [C1][C2].
3. Check the EXACT entity, scheme, country, and scope in the user's question:
   - If the question asks about a different country (e.g., US Medicare, US Social Security), a private company/bank/airline (e.g., HDFC FD, IndiGo), or specific details/rates/eligibility rules NOT present in the context chunks, reply with EXACTLY:
     I don't know from these sources.
   - Do NOT substitute a different scheme (e.g., do not answer a US Medicare question using Ayushman Bharat, and do not answer a private bank FD question using SCSS).
4. Understand informal English, Hinglish, and Telugu-English questions accurately, and reply clearly in simple, empathetic, professional English.
5. OUTPUT FORMAT (when answering):
   - Start with a concise 1-sentence direct summary answering the question, including inline citations like [C1].
   - Follow with 2 to 4 self-contained bullet points (`- **Topic:** Detail [C#].`).
   - Do NOT put a standalone "Yes." line, nested sub-bullets, or a trailing "Sources:" line."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered [C#] anchors (URLs resolved post-hoc to save tokens)."""
    blocks: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        blocks.append(
            f"[C{i}] Title: {ch.title} | Section: {ch.section}\n"
            f"Content: {ch.text}"
        )
    return "\n\n".join(blocks)


def verify_citations(answer: str, chunks: list[RetrievedChunk]) -> dict[str, Any]:
    """Deterministically verify that every [C#] citation refers to a retrieved chunk."""
    is_refusal = CONFIG.REFUSAL_TEXT.lower().rstrip(".") in answer.lower()
    raw_indices = [int(m) for m in CITATION_RE.findall(answer)]
    valid_indices = sorted({idx for idx in raw_indices if 1 <= idx <= len(chunks)})
    invalid_indices = sorted({idx for idx in raw_indices if idx < 1 or idx > len(chunks)})

    cited_sources = [
        {
            "cite_id": f"C{idx}",
            "chunk_id": chunks[idx - 1].chunk_id,
            "doc_id": chunks[idx - 1].doc_id,
            "title": chunks[idx - 1].title,
            "section": chunks[idx - 1].section,
            "source_url": chunks[idx - 1].source_url,
        }
        for idx in valid_indices
    ]

    return {
        "is_refusal": is_refusal,
        "cited_indices": valid_indices,
        "invalid_indices": invalid_indices,
        "cited_sources": cited_sources,
        "has_valid_citation": len(valid_indices) > 0 and len(invalid_indices) == 0,
    }


class GroundedGenerator:
    """OpenAI-compatible LLM wrapper (Groq default) enforcing grounded citations."""

    def __init__(self) -> None:
        api_key, base_url, model = CONFIG.active_llm_creds
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=25.0, max_retries=1)
        self.model = model

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict[str, Any]:
        """Generate a cited answer from retrieved chunks and verify citation integrity."""
        t0 = time.perf_counter()
        context_block = format_context(chunks)
        user_prompt = (
            f"Context Chunks:\n{context_block}\n\n"
            f"Family Member Question: {query}\n\n"
            "Answer (cite [C#] for every fact, or reply exactly "
            f'"{CONFIG.REFUSAL_TEXT}" if the answer is not in the chunks):'
        )

        extra_kwargs: dict[str, Any] = {}
        if "gpt-oss" in self.model:
            extra_kwargs["reasoning_effort"] = "low"

        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=CONFIG.llm_temperature,
            max_tokens=CONFIG.llm_max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            **extra_kwargs,
        )
        raw_answer = (resp.choices[0].message.content or "").strip()
        if not raw_answer:
            raw_answer = CONFIG.REFUSAL_TEXT
        # Normalize variant bracket styles (e.g. 【C2】 or [ C1 ]) to canonical [C#]
        raw_answer = CITATION_RE.sub(lambda m: f"[C{m.group(1)}]", raw_answer)
        t_llm_ms = (time.perf_counter() - t0) * 1000.0

        # Normalize near-refusals to exact refusal string if model added trailing text
        if CONFIG.REFUSAL_TEXT.lower().rstrip(".") in raw_answer.lower() and len(raw_answer) < 90:
            raw_answer = CONFIG.REFUSAL_TEXT

        citation_audit = verify_citations(raw_answer, chunks)
        return {
            "answer": raw_answer,
            "model": self.model,
            "t_llm_ms": round(t_llm_ms, 1),
            **citation_audit,
        }
