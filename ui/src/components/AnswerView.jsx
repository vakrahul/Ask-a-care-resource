import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  ExternalLink,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

/**
 * Separate the LLM answer into a crisp lead summary + structured bullet items,
 * stripping redundant trailing "Sources: ..." lines.
 */
function parseStructuredAnswer(answer) {
  const rawLines = answer
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l && !/^sources?\s*:/i.test(l));

  if (rawLines.length === 0) {
    return { summary: "", bullets: [] };
  }

  const isBullet = (l) => /^([-*•]|\d+\.)\s+/.test(l);
  const stripBullet = (l) => l.replace(/^([-*•]|\d+\.)\s+/, "").trim();

  // If line 1 is plain prose (not a bullet), use it as the direct summary lead
  let summary = "";
  let rest = rawLines;
  if (!isBullet(rawLines[0])) {
    summary = rawLines[0];
    rest = rawLines.slice(1);
  }

  const bullets = rest.map(stripBullet).filter(Boolean);
  return { summary, bullets };
}

function renderWithCitations(text, onCiteClick) {
  const parts = text.split(/(\[C\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[C(\d+)\]$/);
    if (match) {
      const citeNum = Number(match[1]);
      return (
        <button
          key={idx}
          type="button"
          className="cite-chip"
          onClick={() => onCiteClick(citeNum)}
          title={`Highlight Source [C${citeNum}]`}
        >
          C{citeNum}
        </button>
      );
    }
    // Render bold **text** cleanly without unsafe HTML injection
    const boldParts = part.split(/(\*\*[^*]+\*\*)/g);
    return boldParts.map((bp, bIdx) => {
      if (bp.startsWith("**") && bp.endsWith("**")) {
        return <strong key={`${idx}-${bIdx}`}>{bp.slice(2, -2)}</strong>;
      }
      return <React.Fragment key={`${idx}-${bIdx}`}>{bp}</React.Fragment>;
    });
  });
}

export default function AnswerView({ result, activeCite, onCiteClick, onOpenWorkflow }) {
  const [showRefusedChunks, setShowRefusedChunks] = React.useState(false);

  React.useEffect(() => {
    setShowRefusedChunks(false);
  }, [result?.id, result?.query]);

  if (!result) {
    return null;
  }

  const { summary, bullets } = parseStructuredAnswer(result.answer || "");
  const citedSet = new Set(result.cited_indices || []);
  const chunks = result.retrieved_chunks || [];
  const hideEvidenceByDefault = (result.is_refusal || (!result.is_greeting && citedSet.size === 0)) && !showRefusedChunks;

  return (
    <div className="answer-grid">
      {/* Left: List-wise Caregiver Answer */}
      <div className="card">
        <div className="ask-header" style={{ marginBottom: 10 }}>
          <div>
            <div className="status-pills" style={{ marginBottom: 8 }}>
              {result.is_refusal ? (
                <span className="pill amber">
                  <ShieldCheck size={14} />
                  {result.gate_triggered
                    ? "Blocked by ML Gate (0 LLM Tokens)"
                    : "Verified Abstention (Out of Corpus)"}
                </span>
              ) : result.is_greeting ? (
                <span className="pill teal">
                  <Sparkles size={14} />
                  Caregiver Assistant Guide
                </span>
              ) : (
                <span className="pill teal">
                  <CheckCircle2 size={14} />
                  Verified &amp; Cited ({result.cited_indices?.length || 0} sources)
                </span>
              )}
              <span className="pill mono">
                Cosine {Number(result.top_dense_score || 0).toFixed(4)}
              </span>
              <span className="pill mono">
                <Clock size={12} /> {result.t_total_ms} ms
              </span>
              {onOpenWorkflow && (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ padding: "4px 10px", fontSize: 12 }}
                  onClick={onOpenWorkflow}
                >
                  How It Answered &rarr;
                </button>
              )}
            </div>
            <h3 style={{ margin: 0, fontSize: 18 }}>{result.query}</h3>
          </div>
        </div>

        {result.is_refusal ? (
          <div className="refusal-banner">
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, color: "#92400e" }}>
              <AlertTriangle size={18} />
              <span>{result.answer}</span>
            </div>
            <p style={{ margin: "8px 0 0", fontSize: 13.5, color: "#78350f" }}>
              Our assistant never guesses when an exact rule, rupee figure, or scheme is absent from
              the 32 verified Indian government documents. Need urgent personal guidance? Call{" "}
              <strong>Elderline 14567</strong> (toll-free, 8 AM – 8 PM daily).
            </p>
          </div>
        ) : (
          <div className="chatgpt-answer">
            {summary && (
              <p className="answer-lead">
                {renderWithCitations(summary, onCiteClick)}
              </p>
            )}
            {bullets.length > 0 && (
              <ul className="answer-bullets">
                {bullets.map((item, idx) => (
                  <li key={idx}>{renderWithCitations(item, onCiteClick)}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {/* Quick cited official links summary */}
        {result.cited_sources && result.cited_sources.length > 0 && (
          <div style={{ marginTop: 16, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)", marginBottom: 8 }}>
              CITED OFFICIAL PORTALS (CLICK TO OPEN)
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              {result.cited_sources.map((src) => (
                <a
                  key={src.cite_id}
                  href={src.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="pill teal"
                  style={{ textDecoration: "none" }}
                >
                  <span className="mono">[{src.cite_id}]</span>
                  <span>{src.title}</span>
                  <ExternalLink size={12} />
                </a>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Right: Retrieved Chunks Evidence Drawer */}
      {chunks.length > 0 && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <div>
              <strong style={{ fontSize: 15, display: "flex", alignItems: "center", gap: 6 }}>
                <Sparkles size={15} color="#0f5c52" />
                {result.is_refusal || citedSet.size === 0
                  ? "Checked Chunks (Not Cited)"
                  : "Retrieved Evidence (Cited in Answer)"}
              </strong>
              <span style={{ fontSize: 12, color: "var(--muted)" }}>
                Mode: <span className="mono">{result.mode}</span> · Ret {result.t_retrieve_ms}ms · LLM{" "}
                {result.t_llm_ms}ms
              </span>
            </div>
            {(result.is_refusal || citedSet.size === 0) && (
              <button
                type="button"
                className="chip-btn"
                onClick={() => setShowRefusedChunks((v) => !v)}
              >
                {showRefusedChunks ? "Hide" : `Inspect ${chunks.length} checked`}
              </button>
            )}
          </div>

          {hideEvidenceByDefault ? (
            <p style={{ margin: 0, fontSize: 13, color: "var(--muted)" }}>
              No chunks met the relevance &amp; entity criteria to support an answer. Click{" "}
              <strong>Inspect {chunks.length} checked</strong> above if you want to audit the raw
              scores.
            </p>
          ) : (
            chunks.map((chunk, idx) => {
              const num = idx + 1;
              const isHighlighted = activeCite === num;
              const isCited = citedSet.has(num);
              return (
                <div
                  key={chunk.chunk_id}
                  id={`source-chunk-${num}`}
                  className={`source-card ${isHighlighted ? "highlighted" : ""}`}
                >
                  <div className="source-card-top">
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <span className="cite-chip">C{num}</span>
                      {isCited && (
                        <span className="pill teal" style={{ padding: "1px 7px", fontSize: 11 }}>
                          Used in answer
                        </span>
                      )}
                    </div>
                    <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                      dense {Number(chunk.dense_score || 0).toFixed(3)}
                      {chunk.bm25_score > 0 ? ` · bm25 ${Number(chunk.bm25_score).toFixed(1)}` : ""}
                    </span>
                  </div>
                  <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 2 }}>{chunk.title}</div>
                  <div style={{ fontSize: 11.5, color: "var(--teal-dark)", marginBottom: 6 }}>
                    Section: {chunk.section}
                  </div>
                  <p style={{ margin: 0, fontSize: 12.5, color: "#33423e" }}>{chunk.text}</p>
                  <div style={{ marginTop: 8 }}>
                    <a
                      href={chunk.source_url}
                      target="_blank"
                      rel="noreferrer"
                      style={{ fontSize: 11.5, color: "var(--teal)", fontWeight: 600 }}
                    >
                      Verify Official Source ↗
                    </a>
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
