"""Automated Evaluation Harness & Controlled Experiment (Config A vs. Config B).

Runs the 30-question hand-crafted evaluation set across:
  - Config A (Baseline): Dense-only retrieval (multilingual-e5-small via Qdrant)
  - Config B (Treatment): Hybrid retrieval (Dense + BM25 fused via RRF k=60)

Produces:
  1. Segmented Retrieval Metrics (Recall@4, MRR@4 overall / factual / stressed)
  2. Abstention Metrics (True Refusal Rate, False Refusal Rate)
  3. Answer Grounding Metrics (Citation Validity Rate, Sentence-to-Chunk Cosine Grounding)
  4. Threshold Sweep (tau) analyzing Refusal F1 vs False Refusal trade-off
  5. Automated Worst-5 Failure Analysis with root-cause tags
  6. Markdown + JSON reports saved to eval/results/

Usage:
    python -m eval.evaluate
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from openai import RateLimitError

from src.config import CONFIG
from src.pipeline import AskCarePipeline

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CITATION_TAG_RE = re.compile(r"\[C\d+\]")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "can", "per", "under", "into", "over", "also", "who",
    "when", "where", "which", "both", "any", "all", "only", "their", "they", "them",
    "more", "than", "such", "may", "will", "yes", "scheme", "senior", "citizen", "citizens",
}


def normalize_for_fact_match(text: str) -> str:
    """Normalize Indian currency/unit variants (Rs./₹, lacs/lakh, commas) for deterministic matching."""
    t = text.lower().replace(",", "").replace("₹", " rs ")
    t = re.sub(r"\blacs?\b", "lakh", t)
    t = re.sub(r"\blakhs\b", "lakh", t)
    t = re.sub(r"\brupees?\b", "rs", t)
    return re.sub(r"\s+", " ", t).strip()


def compute_fact_correctness(answer: str, ground_truth_facts: str) -> float:
    """Deterministic key-fact & numeric recall against ground_truth_facts."""
    norm_ans = normalize_for_fact_match(answer)
    norm_gt = normalize_for_fact_match(ground_truth_facts)

    # Extract numbers (critical thresholds like 50000, 30, 8.2, 57, 14567) + salient terms
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", norm_gt)
    words = [
        w for w in re.findall(r"[a-z]{4,}", norm_gt)
        if w not in STOPWORDS
    ]
    targets = list(dict.fromkeys(nums + words[:6]))
    if not targets:
        return 1.0
    hits = sum(1 for tok in targets if tok in norm_ans)
    return round(hits / len(targets), 4)


def split_answer_sentences(answer: str) -> list[str]:
    """Split generated answer into clean factual sentences for grounding checks."""
    cleaned = CITATION_TAG_RE.sub("", answer)
    parts = [re.sub(r"^[\-\*\d\.\s]+", "", p).strip() for p in SENTENCE_SPLIT_RE.split(cleaned)]
    return [p for p in parts if len(p) >= 20]


def compute_sentence_grounding(
    pipeline: AskCarePipeline,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> float | None:
    """Pure ML deterministic faithfulness proxy: max cosine sim of each sentence to retrieved chunks."""
    if not retrieved_chunks:
        return None
    sentences = split_answer_sentences(answer)
    if not sentences:
        return None

    embed = pipeline.retriever.embed_model
    sent_vecs = embed.encode(
        [f"query: {s}" for s in sentences], normalize_embeddings=True
    )
    chunk_vecs = embed.encode(
        [f"passage: {c['text']}" for c in retrieved_chunks], normalize_embeddings=True
    )
    sim_matrix = np.matmul(sent_vecs, chunk_vecs.T)
    max_per_sentence = sim_matrix.max(axis=1)
    return round(float(np.mean(max_per_sentence)), 4)


def score_single_item(
    item: dict[str, Any],
    res: dict[str, Any],
    pipeline: AskCarePipeline,
) -> dict[str, Any]:
    """Score retrieval, refusal, citation validity, and grounding for one eval question."""
    is_unanswerable = item["category"] == "unanswerable"
    expected_docs = set(item["expected_doc_ids"])
    retrieved_docs = [c["doc_id"] for c in res["retrieved_chunks"]]

    # Retrieval metrics (for answerable queries)
    recall_hit = None
    rr = None
    if not is_unanswerable:
        hit_ranks = [i + 1 for i, d in enumerate(retrieved_docs) if d in expected_docs]
        recall_hit = 1.0 if hit_ranks else 0.0
        rr = 1.0 / hit_ranks[0] if hit_ranks else 0.0

    # Refusal & Citation metrics
    refused = bool(res["is_refusal"])
    if is_unanswerable:
        true_refusal = 1.0 if refused else 0.0
        false_refusal = None
        citation_ok = 1.0 if refused else 0.0
        fact_correctness = 1.0 if refused else 0.0
        grounding = 1.0 if refused else compute_sentence_grounding(pipeline, res["answer"], res["retrieved_chunks"])
        composite = 1.0 if refused else 0.0
        failure_tag = None if refused else "Failed Abstention (Hallucinated on Unanswerable)"
    else:
        true_refusal = None
        false_refusal = 1.0 if refused else 0.0
        cited_docs = {s["doc_id"] for s in res["cited_sources"]}
        citation_ok = (
            1.0
            if (not refused and res["has_valid_citation"] and bool(cited_docs & expected_docs))
            else 0.0
        )
        fact_correctness = 0.0 if refused else compute_fact_correctness(res["answer"], item["ground_truth_facts"])
        grounding = 0.0 if refused else (compute_sentence_grounding(pipeline, res["answer"], res["retrieved_chunks"]) or 0.0)

        if recall_hit == 0.0:
            failure_tag = "Retrieval Miss (Expected Doc Not in Top-4)"
        elif refused:
            failure_tag = "False Refusal (Correct Doc Retrieved, System Refused)"
        elif citation_ok == 0.0:
            failure_tag = "Citation Drift (Missing or Off-Target [C#])"
        elif fact_correctness < 0.45:
            failure_tag = "Incomplete Key Fact Coverage"
        elif grounding < 0.78:
            failure_tag = "Low Grounding Similarity"
        else:
            failure_tag = None

        composite = round(
            0.30 * (recall_hit or 0.0)
            + 0.30 * (0.0 if refused else 1.0)
            + 0.15 * citation_ok
            + 0.15 * fact_correctness
            + 0.10 * min(grounding / 0.88, 1.0),
            4,
        )

    return {
        "id": item["id"],
        "category": item["category"],
        "language_style": item["language_style"],
        "question": item["question"],
        "expected_doc_ids": item["expected_doc_ids"],
        "retrieved_doc_ids": retrieved_docs,
        "top_dense_score": res["top_dense_score"],
        "gate_triggered": res["gate_triggered"],
        "is_refusal": refused,
        "recall_at_4": recall_hit,
        "mrr_at_4": rr,
        "true_refusal": true_refusal,
        "false_refusal": false_refusal,
        "citation_ok": citation_ok,
        "fact_correctness": fact_correctness,
        "grounding_score": grounding,
        "composite_score": composite,
        "failure_tag": failure_tag,
        "t_retrieve_ms": res["t_retrieve_ms"],
        "t_llm_ms": res["t_llm_ms"],
        "t_total_ms": res["t_total_ms"],
        "answer": res["answer"],
    }


def run_config(
    pipeline: AskCarePipeline,
    eval_items: list[dict[str, Any]],
    mode: Literal["dense", "hybrid"],
    confidence_threshold: float,
    top_k: int | None = None,
    max_per_doc: int | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Run all 30 eval queries under one retrieval configuration."""
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(eval_items, start=1):
        # Retry smoothly on Groq rate limits or transient network/Qdrant DNS blips
        for attempt in range(8):
            try:
                res = pipeline.ask(
                    query=item["question"],
                    mode=mode,
                    top_k=top_k,
                    confidence_threshold=confidence_threshold,
                    use_confidence_gate=True,
                    max_per_doc=max_per_doc,
                )
                break
            except RateLimitError as exc:
                retry_hdr = None
                if getattr(exc, "response", None) is not None:
                    retry_hdr = exc.response.headers.get("retry-after")
                try:
                    wait_s = float(retry_hdr) + 1.0 if retry_hdr else min(6.0 * (attempt + 1), 30.0)
                except ValueError:
                    wait_s = min(6.0 * (attempt + 1), 30.0)
                print(f"  [RateLimit] sleeping {wait_s:.1f}s before retrying {item['id']}...")
                time.sleep(wait_s)
            except Exception as exc:
                if attempt == 7:
                    raise
                print(f"  [TransientError] {type(exc).__name__} on {item['id']}, retrying in 5s...")
                time.sleep(5.0)
        else:
            raise RuntimeError(f"Exceeded retries on {item['id']}")

        scored = score_single_item(item, res, pipeline)
        records.append(scored)
        status_ch = "REFUSE" if scored["is_refusal"] else ("OK" if not scored["failure_tag"] else "WARN")
        print(
            f"  [{mode:6s}] {idx:02d}/{len(eval_items)} {item['id']} ({item['category'][:7]:7s}) "
            f"| dense={scored['top_dense_score']:.4f} | fact={scored['fact_correctness']:.2f} | {status_ch:6s} | {scored['t_total_ms']:6.1f} ms"
        )
        if res.get("t_llm_ms", 0) > 0:
            time.sleep(3.5)

    answerable = [r for r in records if r["category"] != "unanswerable"]
    factual = [r for r in records if r["category"] == "factual"]
    stressed = [r for r in records if r["category"] == "stressed_codemixed"]
    unanswerable = [r for r in records if r["category"] == "unanswerable"]

    answered = [r for r in answerable if not r["is_refusal"]]
    latencies = [r["t_total_ms"] for r in records]
    ret_lat = [r["t_retrieve_ms"] for r in records]
    llm_lat = [r["t_llm_ms"] for r in records if r["t_llm_ms"] > 0]

    def avg(vals: list[float | None]) -> float:
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else 0.0

    summary = {
        "label": label or mode,
        "mode": mode,
        "top_k": top_k or CONFIG.top_k,
        "max_per_doc": CONFIG.max_chunks_per_doc if max_per_doc is None else max_per_doc,
        "confidence_threshold": confidence_threshold,
        "recall_at_4_overall": avg([r["recall_at_4"] for r in answerable]),
        "recall_at_4_factual": avg([r["recall_at_4"] for r in factual]),
        "recall_at_4_stressed": avg([r["recall_at_4"] for r in stressed]),
        "mrr_at_4_overall": avg([r["mrr_at_4"] for r in answerable]),
        "mrr_at_4_factual": avg([r["mrr_at_4"] for r in factual]),
        "mrr_at_4_stressed": avg([r["mrr_at_4"] for r in stressed]),
        "true_refusal_rate": avg([r["true_refusal"] for r in unanswerable]),
        "false_refusal_rate": avg([r["false_refusal"] for r in answerable]),
        "citation_validity_answered": avg([r["citation_ok"] for r in answered]),
        "fact_correctness_answered": avg([r["fact_correctness"] for r in answered]),
        "fact_correctness_all_answerable": avg([r["fact_correctness"] for r in answerable]),
        "mean_grounding_answered": avg([r["grounding_score"] for r in answered]),
        "p50_total_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_total_ms": round(float(np.percentile(latencies, 95)), 1),
        "p50_retrieve_ms": round(float(np.percentile(ret_lat, 50)), 1),
        "p50_llm_ms": round(float(np.percentile(llm_lat, 50)), 1) if llm_lat else 0.0,
        "gate_short_circuits": sum(1 for r in records if r["gate_triggered"]),
    }

    # Worst-5 failure analysis
    worst5 = sorted(records, key=lambda r: (r["composite_score"], r["mrr_at_4"] or 0.0))[:5]
    return {"summary": summary, "records": records, "worst5": worst5}


def sweep_confidence_threshold(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate pre-LLM gate trade-off across dense cosine thresholds."""
    answerable = [r for r in records if r["category"] != "unanswerable"]
    unanswerable = [r for r in records if r["category"] == "unanswerable"]
    rows: list[dict[str, Any]] = []
    for tau in [0.81, 0.825, 0.835, 0.845, 0.855, 0.865]:
        tp_gate = sum(1 for r in unanswerable if r["top_dense_score"] < tau)
        fp_gate = sum(1 for r in answerable if r["top_dense_score"] < tau)
        rows.append(
            {
                "tau": tau,
                "unanswerable_blocked": f"{tp_gate}/{len(unanswerable)}",
                "answerable_false_blocked": f"{fp_gate}/{len(answerable)}",
                "gate_precision": round(tp_gate / (tp_gate + fp_gate), 3) if (tp_gate + fp_gate) else 1.0,
                "gate_recall": round(tp_gate / len(unanswerable), 3),
            }
        )
    return rows


def render_markdown_report(
    dense_out: dict[str, Any],
    hybrid_out: dict[str, Any],
    sweep_rows: list[dict[str, Any]],
    hybrid_tuned_out: dict[str, Any] | None = None,
) -> str:
    """Format experiment comparison, threshold sweep, and Worst-5 analysis as Markdown."""
    a = dense_out["summary"]
    b = hybrid_out["summary"]
    c = hybrid_tuned_out["summary"] if hybrid_tuned_out else None

    recs_ref = (hybrid_tuned_out or hybrid_out)["records"]
    n_total = len(recs_ref)
    n_factual = sum(1 for r in recs_ref if r["category"] == "factual")
    n_stressed = sum(1 for r in recs_ref if r["category"] == "stressed_codemixed")
    n_unans = sum(1 for r in recs_ref if r["category"] == "unanswerable")
    n_ans = n_factual + n_stressed

    def pct(val: float) -> str:
        return f"{val * 100:.1f}%"

    if c:
        lines = [
            "# Evaluation Results & Controlled Experiment (Configs A, B, and C)",
            "",
            f"## 1. Experiment Comparison (`N = {n_total}`: {n_factual} Factual, {n_stressed} Stressed/Code-Mixed, {n_unans} Unanswerable)",
            "",
            "| Metric | Config A: Dense-Only (`k=4`) | Config B: Hybrid RRF (`k=4, cap=2`) | Config C: Tuned Hybrid (`k=6, cap=3`) |",
            "| :--- | --: | --: | --: |",
            f"| **Recall@k (Overall Answerable, n={n_ans})** | {pct(a['recall_at_4_overall'])} | {pct(b['recall_at_4_overall'])} | {pct(c['recall_at_4_overall'])} |",
            f"| Recall (Standard Factual, n={n_factual}) | {pct(a['recall_at_4_factual'])} | {pct(b['recall_at_4_factual'])} | {pct(c['recall_at_4_factual'])} |",
            f"| Recall (Stressed / Hinglish / Telugu-Eng, n={n_stressed}) | {pct(a['recall_at_4_stressed'])} | {pct(b['recall_at_4_stressed'])} | {pct(c['recall_at_4_stressed'])} |",
            f"| **MRR (Overall Answerable, n={n_ans})** | {a['mrr_at_4_overall']:.3f} | {b['mrr_at_4_overall']:.3f} | {c['mrr_at_4_overall']:.3f} |",
            f"| MRR (Stressed / Code-Mixed, n={n_stressed}) | {a['mrr_at_4_stressed']:.3f} | {b['mrr_at_4_stressed']:.3f} | {c['mrr_at_4_stressed']:.3f} |",
            f"| **True Refusal Rate (Unanswerable, n={n_unans})** | {pct(a['true_refusal_rate'])} | {pct(b['true_refusal_rate'])} | {pct(c['true_refusal_rate'])} |",
            f"| False Refusal Rate (Answerable, n={n_ans}) | {pct(a['false_refusal_rate'])} | {pct(b['false_refusal_rate'])} | {pct(c['false_refusal_rate'])} |",
            f"| Citation Validity (Answered Queries) | {pct(a['citation_validity_answered'])} | {pct(b['citation_validity_answered'])} | {pct(c['citation_validity_answered'])} |",
            f"| **Fact Correctness (Answered)** | {pct(a.get('fact_correctness_answered', 0))} | {pct(b.get('fact_correctness_answered', 0))} | {pct(c.get('fact_correctness_answered', 0))} |",
            f"| End-to-End Fact Score (All Answerable) | {pct(a.get('fact_correctness_all_answerable', 0))} | {pct(b.get('fact_correctness_all_answerable', 0))} | {pct(c.get('fact_correctness_all_answerable', 0))} |",
            f"| Sentence Grounding Cosine (Mean) | {a['mean_grounding_answered']:.4f} | {b['mean_grounding_answered']:.4f} | {c['mean_grounding_answered']:.4f} |",
            f"| Latency p50 / p95 (ms, incl. Groq backoff) | {a['p50_total_ms']} / {a['p95_total_ms']} | {b['p50_total_ms']} / {b['p95_total_ms']} | {c['p50_total_ms']} / {c['p95_total_ms']} |",
        ]
    else:
        lines = [
            "# Evaluation Results & Controlled Experiment (Config A vs. Config B)",
            "",
            "## 1. Experiment Comparison (`N = 30`: 15 Factual, 8 Stressed/Code-Mixed, 7 Unanswerable)",
            "",
            "| Metric | Config A: Dense-Only (`multilingual-e5-small`) | Config B: Hybrid (`Dense + BM25 RRF, k=60`) | Delta (B - A) |",
            "| :--- | --: | --: | --: |",
            f"| **Recall@4 (Overall Answerable, n=23)** | {pct(a['recall_at_4_overall'])} | {pct(b['recall_at_4_overall'])} | {(b['recall_at_4_overall'] - a['recall_at_4_overall'])*100:+.1f} pp |",
            f"| Recall@4 (Standard Factual, n=15) | {pct(a['recall_at_4_factual'])} | {pct(b['recall_at_4_factual'])} | {(b['recall_at_4_factual'] - a['recall_at_4_factual'])*100:+.1f} pp |",
            f"| Recall@4 (Stressed / Hinglish / Telugu-Eng, n=8) | {pct(a['recall_at_4_stressed'])} | {pct(b['recall_at_4_stressed'])} | {(b['recall_at_4_stressed'] - a['recall_at_4_stressed'])*100:+.1f} pp |",
            f"| **MRR@4 (Overall Answerable, n=23)** | {a['mrr_at_4_overall']:.3f} | {b['mrr_at_4_overall']:.3f} | {b['mrr_at_4_overall'] - a['mrr_at_4_overall']:+.3f} |",
            f"| MRR@4 (Stressed / Code-Mixed, n=8) | {a['mrr_at_4_stressed']:.3f} | {b['mrr_at_4_stressed']:.3f} | {b['mrr_at_4_stressed'] - a['mrr_at_4_stressed']:+.3f} |",
            f"| **True Refusal Rate (Unanswerable, n=7)** | {pct(a['true_refusal_rate'])} | {pct(b['true_refusal_rate'])} | {(b['true_refusal_rate'] - a['true_refusal_rate'])*100:+.1f} pp |",
            f"| False Refusal Rate (Answerable, n=23) | {pct(a['false_refusal_rate'])} | {pct(b['false_refusal_rate'])} | {(b['false_refusal_rate'] - a['false_refusal_rate'])*100:+.1f} pp |",
            f"| Citation Validity (Answered Queries) | {pct(a['citation_validity_answered'])} | {pct(b['citation_validity_answered'])} | {(b['citation_validity_answered'] - a['citation_validity_answered'])*100:+.1f} pp |",
            f"| Sentence Grounding Cosine (Mean) | {a['mean_grounding_answered']:.4f} | {b['mean_grounding_answered']:.4f} | {b['mean_grounding_answered'] - a['mean_grounding_answered']:+.4f} |",
            f"| Latency p50 / p95 (ms) | {a['p50_total_ms']} / {a['p95_total_ms']} | {b['p50_total_ms']} / {b['p95_total_ms']} | {b['p50_total_ms'] - a['p50_total_ms']:+.1f} / {b['p95_total_ms'] - a['p95_total_ms']:+.1f} |",
        ]

    lines.extend([
        "",
        "## 2. ML Confidence Gate Threshold Sweep (`top_dense_score < tau`)",
        "",
        "| Threshold `tau` | Unanswerable Blocked (Recall) | Answerable False-Blocked | Gate Precision |",
        "| --: | :-: | :-: | --: |",
    ])
    for row in sweep_rows:
        lines.append(
            f"| {row['tau']:.3f} | {row['unanswerable_blocked']} ({row['gate_recall']*100:.1f}%) | "
            f"{row['answerable_false_blocked']} | {row['gate_precision']:.3f} |"
        )

    target_worst = (hybrid_tuned_out or hybrid_out)["worst5"]
    target_label = "Config C: Tuned Hybrid" if hybrid_tuned_out else "Config B: Hybrid"
    lines.extend([
        "",
        f"## 3. Automated Worst-5 Failure Analysis ({target_label})",
        "",
        "| ID | Category | Top Dense | Failure Mode | Expected vs. Retrieved Docs |",
        "| :--- | :--- | --: | :--- | :--- |",
    ])
    for w in target_worst:
        tag = w["failure_tag"] or "Lowest Composite Score (Passed)"
        lines.append(
            f"| {w['id']} | {w['language_style']} | {w['top_dense_score']:.4f} | {tag} | "
            f"exp={w['expected_doc_ids']} vs got={w['retrieved_doc_ids']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    CONFIG.eval_output_dir.mkdir(parents=True, exist_ok=True)
    eval_items = json.loads(CONFIG.eval_set_path.read_text(encoding="utf-8"))
    pipeline = AskCarePipeline()

    print(f"Running Config A (Dense-Only, k=4) on {len(eval_items)} queries (tau={CONFIG.confidence_threshold})...")
    dense_out = run_config(pipeline, eval_items, mode="dense", confidence_threshold=CONFIG.confidence_threshold, top_k=4, max_per_doc=2, label="dense_k4_cap2")

    print(f"\nRunning Config B (Hybrid RRF, k=4, cap=2) on {len(eval_items)} queries (tau={CONFIG.confidence_threshold})...")
    hybrid_out = run_config(pipeline, eval_items, mode="hybrid", confidence_threshold=CONFIG.confidence_threshold, top_k=4, max_per_doc=2, label="hybrid_k4_cap2")

    print(f"\nRunning Config C (Tuned Hybrid RRF, k=6, cap=3) on {len(eval_items)} queries (tau={CONFIG.confidence_threshold})...")
    hybrid_tuned_out = run_config(pipeline, eval_items, mode="hybrid", confidence_threshold=CONFIG.confidence_threshold, top_k=6, max_per_doc=3, label="hybrid_tuned_k6_cap3")

    sweep_rows = sweep_confidence_threshold(hybrid_tuned_out["records"])
    md_report = render_markdown_report(dense_out, hybrid_out, sweep_rows, hybrid_tuned_out)

    json_path = CONFIG.eval_output_dir / "experiment_results.json"
    md_path = CONFIG.eval_output_dir / "experiment_summary.md"
    json_path.write_text(
        json.dumps(
            {"dense": dense_out, "hybrid": hybrid_out, "hybrid_tuned": hybrid_tuned_out, "threshold_sweep": sweep_rows},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    md_path.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


if __name__ == "__main__":
    main()
