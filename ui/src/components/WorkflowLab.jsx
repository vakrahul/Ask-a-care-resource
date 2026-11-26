import React, { useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  Filter,
  Play,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

const PIPELINE_STAGES = [
  {
    id: 1,
    step: "01",
    title: "Query & E5 Encoding",
    module: "src/pipeline.py · src/retriever.py",
    icon: Sparkles,
    summary:
      "Detects conversational greetings fast; otherwise prepends 'query: ' and encodes English, Hinglish, or Telugu-English text into a 384-dim normalized vector using intfloat/multilingual-e5-small.",
    why: "Multilingual E5 handles cross-script family queries (e.g. 'Nanna 58, Telangana pension') without needing a separate translation API call.",
  },
  {
    id: 2,
    step: "02",
    title: "Dual Search: Qdrant + BM25",
    module: "src/retriever.py (Qdrant Cloud + rank_bm25)",
    icon: Database,
    summary:
      "Runs two parallel searches over all 934 chunks: (a) Dense Cosine vector search in Qdrant Cloud (top-20), and (b) Sparse BM25Okapi lexical scoring (top-20).",
    why: "Dense embeddings capture semantic meaning, while BM25 locks onto exact Indian statutory codes like 80TTB, 14567, IGNOAPS, RVY, and KSRTC.",
  },
  {
    id: 3,
    step: "03",
    title: "RRF Fusion & Diversity Cap",
    module: "src/retriever.py (RRF k=60, max_per_doc=3)",
    icon: Filter,
    summary:
      "Merges Dense and BM25 rankings using scale-invariant Reciprocal Rank Fusion: 1/(60+rank_dense) + 1/(60+rank_bm25), capping at 3 chunks per document up to top-6.",
    why: "Prevents tabular NGO/district pages from crowding out concise state policies while preserving multi-clause statutory rules.",
  },
  {
    id: 4,
    step: "04",
    title: "ML Confidence Gate (τ = 0.835)",
    module: "src/pipeline.py (Layer 1 Abstention)",
    icon: ShieldCheck,
    summary:
      "Inspects the raw Dense cosine score (never the rank-only RRF score). If top_dense_score < 0.835, short-circuits immediately with 'I don't know from these sources.' at 0 LLM tokens.",
    why: "RRF rank scores are positive even on off-topic queries; gating on raw cosine gives a fast deterministic floor before hitting the LLM.",
  },
  {
    id: 5,
    step: "05",
    title: "Grounded Groq LLM + Citation Check",
    module: "src/generator.py (qwen/qwen3.8-27b)",
    icon: Cpu,
    summary:
      "Sends numbered [C1]..[C6] anchors at temperature=0.0. Enforces strict entity/country checking and regex-verifies every [C#] citation maps to a real retrieved chunk.",
    why: "Catches adversarial near-misses (like HDFC FD vs SCSS, or US Medicare vs Ayushman Bharat) that pass the cosine threshold due to shared keywords.",
  },
];

const TRACE_PRESETS = [
  {
    label: "Hinglish · Ayushman 70+",
    q: "Papa ko hospital admit karna hai, age 72 hai, kya Ayushman Vay Vandana card banega aur kitna cover milega?",
  },
  {
    label: "Tamil Nadu · Maintenance Tribunal",
    q: "In Tamil Nadu, who presides over the Senior Citizens Maintenance Tribunal and within how many days is an application decided?",
  },
  {
    label: "Adversarial Refusal · HDFC FD",
    q: "What is the current interest rate offered by HDFC Bank on a 5-year senior citizen fixed deposit?",
  },
];

export default function WorkflowLab({ lastResult, onRunTrace, onGoAsk }) {
  const [selectedStage, setSelectedStage] = useState(1);
  const [tracing, setTracing] = useState(false);

  const stage = PIPELINE_STAGES.find((s) => s.id === selectedStage) || PIPELINE_STAGES[0];
  const StageIcon = stage.icon;

  const triggerPresetTrace = async (q) => {
    setTracing(true);
    try {
      await onRunTrace(q);
    } finally {
      setTracing(false);
    }
  };

  const renderLiveStageTelemetry = () => {
    if (!lastResult) {
      return (
        <p style={{ margin: 0, fontSize: 13, color: "var(--muted)" }}>
          No live query traced yet. Click one of the 3 preset buttons above to run a real trace
          through Qdrant Cloud and Groq right here.
        </p>
      );
    }

    const chunks = lastResult.retrieved_chunks || [];
    if (selectedStage === 1) {
      return (
        <div className="trace-box mono">
          <div><strong>Query:</strong> {lastResult.query}</div>
          <div><strong>Greeting Shortcut:</strong> {String(Boolean(lastResult.is_greeting))}</div>
          <div><strong>Embedding Prefix:</strong> &quot;query: ...&quot; (384-dim normalized)</div>
        </div>
      );
    }
    if (selectedStage === 2 || selectedStage === 3) {
      return (
        <div className="trace-box">
          <div className="mono" style={{ fontSize: 12, marginBottom: 8 }}>
            Mode: <strong>{lastResult.mode}</strong> · Retrieved{" "}
            <strong>{chunks.length}</strong> chunks in <strong>{lastResult.t_retrieve_ms} ms</strong>
          </div>
          {chunks.slice(0, 4).map((c, idx) => (
            <div key={c.chunk_id} className="trace-row mono">
              <span>[C{idx + 1}] {c.doc_id}</span>
              <span>
                dense={Number(c.dense_score || 0).toFixed(3)} · bm25={Number(c.bm25_score || 0).toFixed(1)} · rrf={Number(c.rrf_score || 0).toFixed(4)}
              </span>
            </div>
          ))}
        </div>
      );
    }
    if (selectedStage === 4) {
      return (
        <div className="trace-box mono">
          <div><strong>Top Dense Cosine:</strong> {Number(lastResult.top_dense_score || 0).toFixed(4)}</div>
          <div><strong>Threshold (&tau;):</strong> {lastResult.confidence_threshold}</div>
          <div>
            <strong>Gate Decision:</strong>{" "}
            {lastResult.gate_triggered ? "BLOCKED (0 LLM tokens)" : "PASSED to Layer 2 LLM"}
          </div>
        </div>
      );
    }
    return (
      <div className="trace-box">
        <div className="mono" style={{ fontSize: 12, marginBottom: 8 }}>
          Model: <strong>{lastResult.model || "qwen/qwen3.8-27b"}</strong> · LLM Time:{" "}
          <strong>{lastResult.t_llm_ms} ms</strong> · Total: <strong>{lastResult.t_total_ms} ms</strong>
        </div>
        <div className="mono" style={{ fontSize: 12, marginBottom: 6 }}>
          Outcome:{" "}
          <strong>
            {lastResult.is_refusal
              ? "REFUSED (Verified Abstention)"
              : `ANSWERED with citations [${(lastResult.cited_indices || []).map((i) => `C${i}`).join(", ")}]`}
          </strong>
        </div>
        <div style={{ fontSize: 13, color: "var(--ink)" }}>{lastResult.answer}</div>
      </div>
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Header + 1-Click Live Trace Presets */}
      <div className="card">
        <div className="ask-header" style={{ marginBottom: 12 }}>
          <div>
            <h2 className="serif">How It Answers — Interactive RAG Pipeline</h2>
            <p>
              Click any stage below to inspect the architecture, or run a live query trace to see
              exact dense, BM25, RRF, and abstention-gate telemetry in real time.
            </p>
          </div>
          {lastResult && (
            <button type="button" className="chip-btn" onClick={onGoAsk}>
              View Full Answer Card &rarr;
            </button>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)" }}>
            RUN LIVE TRACE:
          </span>
          {TRACE_PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              className="chip-btn"
              disabled={tracing}
              onClick={() => triggerPresetTrace(p.q)}
            >
              <Play size={11} style={{ verticalAlign: "middle", marginRight: 5 }} />
              {tracing ? "Tracing..." : p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Horizontal 5-Step Interactive Pipeline Diagram */}
      <div className="workflow-track">
        {PIPELINE_STAGES.map((st, idx) => {
          const Icon = st.icon;
          const active = st.id === selectedStage;
          return (
            <React.Fragment key={st.id}>
              <button
                type="button"
                className={`workflow-node ${active ? "active" : ""}`}
                onClick={() => setSelectedStage(st.id)}
              >
                <div className="workflow-node-top">
                  <span className="mono">{st.step}</span>
                  <Icon size={16} />
                </div>
                <strong>{st.title}</strong>
                <span className="workflow-module mono">{st.module.split(" ")[0]}</span>
              </button>
              {idx < PIPELINE_STAGES.length - 1 && (
                <ArrowRight size={18} className="workflow-arrow" />
              )}
            </React.Fragment>
          );
        })}
      </div>

      {/* Stage Deep-Dive + Live Trace Output */}
      <div className="answer-grid">
        <div className="card">
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
            <span className="pill teal">
              <StageIcon size={14} /> Stage {stage.step}
            </span>
            <span className="mono" style={{ fontSize: 12, color: "var(--muted)" }}>
              {stage.module}
            </span>
          </div>
          <h3 style={{ margin: "0 0 10px", fontSize: 20 }}>{stage.title}</h3>
          <p style={{ margin: "0 0 14px", fontSize: 14.5 }}>{stage.summary}</p>
          <div
            style={{
              background: "var(--teal-soft)",
              borderLeft: "4px solid var(--teal)",
              padding: "12px 14px",
              borderRadius: 10,
              fontSize: 13.5,
            }}
          >
            <strong>Engineering Why:</strong> {stage.why}
          </div>
        </div>

        <div className="card">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 10 }}>
            <strong style={{ fontSize: 15, display: "flex", alignItems: "center", gap: 6 }}>
              <FileText size={15} color="#0f5c52" />
              Live Trace Inspector (Stage {stage.step})
            </strong>
            {lastResult && (
              <span className="pill teal">
                <CheckCircle2 size={12} /> {lastResult.t_total_ms} ms
              </span>
            )}
          </div>
          {renderLiveStageTelemetry()}
        </div>
      </div>

      {/* Ingestion Pipeline Strip (Offline Prep Recap) */}
      <div className="card">
        <strong style={{ fontSize: 14, display: "block", marginBottom: 6 }}>
          Offline Ingestion Foundation (<code>src/fetch_corpus.py</code> &rarr;{" "}
          <code>src/ingest.py</code>)
        </strong>
        <p style={{ margin: 0, fontSize: 13.5, color: "var(--muted)" }}>
          32 official Indian government URLs/PDFs snapshotted with SHA-256 verification &rarr;
          boilerplate/mojibake cleaned &rarr; split by headings into 650-char chunks (120-char
          overlap, protecting <code>Rs.</code> abbreviations) &rarr; enriched with{" "}
          <code>[Scheme | Section]</code> breadcrumbs &rarr; <strong>934 vectors</strong> indexed
          in Qdrant Cloud + exported to <code>data/processed_chunks.jsonl</code> for BM25.
        </p>
      </div>
    </div>
  );
}
