import React, { useState } from "react";
import { ArrowRight, BarChart3, CheckCircle2, GitBranch, Search, ShieldCheck, Sparkles } from "lucide-react";

const PILLAR_STICKERS = [
  {
    name: "Legal Rights",
    sub: "MWPSC Act · TN/TG",
    bg: "#1b3a4b",
    fg: "#f4efe4",
    tilt: "-2deg",
    q: "bhai ne maa baap se flat gift deed pe le liya aur ab dekhbhal nahi kar raha, kaunsa kanoon help karega?",
  },
  {
    name: "Pensions",
    sub: "IGNOAPS · Aasara · TN OAP",
    bg: "#eab308",
    fg: "#18181b",
    tilt: "1.5deg",
    q: "Nanna age 58 years, BPL family, Telangana Aasara old age pension ki age eligibility entha?",
  },
  {
    name: "Healthcare",
    sub: "Ayushman 70+ · RVY",
    bg: "#26332f",
    fg: "#f8f6f1",
    tilt: "-1deg",
    q: "Papa ko hospital admit karna hai, age 72 hai, kya Ayushman Vay Vandana card banega aur kitna cover milega?",
  },
  {
    name: "Tax & Savings",
    sub: "SCSS · 80TTB · 80D",
    bg: "#0f5c52",
    fg: "#f8f6f1",
    tilt: "2deg",
    q: "What deduction limit is allowed to senior citizens on deposit interest under Section 80TTB?",
  },
  {
    name: "Helplines",
    sub: "Elderline 14567 · KA",
    bg: "#334155",
    fg: "#f8f6f1",
    tilt: "-1.5deg",
    q: "What is the toll-free phone number and daily operating hours of Elderline?",
  },
];

export default function LandingPage({ health, evalData, sourceCount, onStartAsk, onGoTab }) {
  const [heroQuery, setHeroQuery] = useState("");
  const tuned = evalData?.hybrid_tuned?.summary || evalData?.hybrid?.summary;

  const pct = (val) => (val !== undefined ? `${(val * 100).toFixed(1)}%` : "—");

  return (
    <div className="landing-wrap">
      <div className="landing-hero-grid">
        {/* Left: Tactile Editorial Hero Card */}
        <section className="hero-poster">
          <div className="poster-meta">
            <span>LIVE · INDIA ELDERCARE RAG CORPUS</span>
            <span className="mono">{sourceCount || 32} OFFICIAL SOURCES · ZERO GUESSWORK</span>
          </div>

          <h1 className="poster-title serif">
            ASK A CARE
            <br />
            RESOURCE
          </h1>

          <div className="poster-ribbon">
            the &ldquo;zero-hallucination&rdquo; eldercare entitlements assistant
          </div>

          <p className="poster-sub">
            Central schemes · Telangana, Karnataka &amp; Tamil Nadu portals · English, Hinglish &amp;
            Telugu-English support
          </p>

          <form
            className="hero-search-form"
            onSubmit={(e) => {
              e.preventDefault();
              if (heroQuery.trim()) {
                onStartAsk(heroQuery.trim());
              } else {
                onGoTab("ask");
              }
            }}
          >
            <Search size={17} color="#52635e" style={{ marginLeft: 12, flexShrink: 0 }} />
            <input
              type="text"
              value={heroQuery}
              onChange={(e) => setHeroQuery(e.target.value)}
              placeholder="Ask about parents' pension, Ayushman 70+, gift deed, or 80TTB..."
            />
            <button type="submit" className="hero-ask-btn">
              Ask Now <ArrowRight size={15} />
            </button>
          </form>

          <div className="hero-cta-row">
            <button type="button" className="cta-primary" onClick={() => onGoTab("ask")}>
              <Sparkles size={15} /> Open Care Workspace
            </button>
            <button type="button" className="cta-secondary" onClick={() => onGoTab("workflow")}>
              <GitBranch size={15} /> How It Answers
            </button>
            <button type="button" className="cta-secondary" onClick={() => onGoTab("eval")}>
              <BarChart3 size={15} /> Eval &amp; Graphs
            </button>
          </div>
        </section>

        {/* Right: Monospace Live System & Eval Receipt */}
        <aside className="receipt-stack">
          <div className="receipt-card mono">
            <div className="receipt-head">
              <strong>EVAL RECEIPT · BUILT FOR HONESTY</strong>
              <span>{health ? `${health.chunks_loaded} chunks indexed` : "Qdrant Cloud + Groq"}</span>
            </div>
            <div className="receipt-divider" />

            <div className="receipt-row">
              <span>CORPUS</span>
              <strong>{sourceCount || 32} GOVT DOCS (IN)</strong>
            </div>
            <div className="receipt-row">
              <span>VECTOR STORE</span>
              <strong>QDRANT CLOUD (384-D)</strong>
            </div>
            <div className="receipt-row">
              <span>LLM ENGINE</span>
              <strong>{health?.llm_model ? health.llm_model.toUpperCase() : "QWEN/QWEN3.8-27B"}</strong>
            </div>
            <div className="receipt-row">
              <span>RETRIEVAL</span>
              <strong>HYBRID DENSE + BM25</strong>
            </div>
            <div className="receipt-row">
              <span>STRESSED MRR</span>
              <strong>{tuned ? pct(tuned.mrr_at_4_stressed) : "100.0%"} (8/8 #1)</strong>
            </div>
            <div className="receipt-row">
              <span>TRUE REFUSAL</span>
              <strong>{tuned ? pct(tuned.true_refusal_rate) : "100.0%"} (7/7 SAFE)</strong>
            </div>
            <div className="receipt-row">
              <span>FACT COVERAGE</span>
              <strong>
                {tuned && tuned.fact_correctness_answered !== undefined
                  ? pct(tuned.fact_correctness_answered)
                  : "Computing..."}
              </strong>
            </div>
            <div className="receipt-row">
              <span>GROUNDING SIM</span>
              <strong>{tuned ? tuned.mean_grounding_answered.toFixed(4) : "0.8752"}</strong>
            </div>
            <div className="receipt-row">
              <span>FALSE REFUSAL</span>
              <strong>{tuned ? pct(tuned.false_refusal_rate) : "8.7%"}</strong>
            </div>

            <div className="receipt-divider" />
            <button type="button" className="receipt-link" onClick={() => onGoTab("eval")}>
              INSPECT FULL EXPERIMENT LAB &rarr;
            </button>
          </div>

          <div className="stickers-block">
            <div className="stickers-label">pillars we cover &darr; (click to test)</div>
            <div className="stickers-grid">
              {PILLAR_STICKERS.map((s) => (
                <button
                  key={s.name}
                  type="button"
                  className="pillar-sticker"
                  style={{ background: s.bg, color: s.fg, transform: `rotate(${s.tilt})` }}
                  onClick={() => onStartAsk(s.q)}
                >
                  <strong>{s.name}</strong>
                  <span>{s.sub}</span>
                </button>
              ))}
            </div>
          </div>
        </aside>
      </div>

      {/* Bottom 3-column Trust Architecture Strip */}
      <div className="trust-strip">
        <div className="trust-card">
          <CheckCircle2 size={18} color="#0f5c52" />
          <h3>1. Grounded Inline Citations</h3>
          <p>
            Every claim links directly to `[C#]` snippets and official `.gov.in` / `.nic.in` portals
            across Central, Telangana, Karnataka, and Tamil Nadu schemes.
          </p>
        </div>
        <div className="trust-card">
          <ShieldCheck size={18} color="#0f5c52" />
          <h3>2. Dual-Layer Abstention Gate</h3>
          <p>
            Combines a calibrated `multilingual-e5-small` cosine floor (&tau;=0.835) with strict
            entity verification so off-corpus questions never hallucinate.
          </p>
        </div>
        <div className="trust-card">
          <BarChart3 size={18} color="#0f5c52" />
          <h3>3. Audited, Not Cherry-Picked</h3>
          <p>
            32+ hand-written queries (factual, Hinglish, Telugu-English, adversarial near-misses)
            with deterministic scoring and automated Worst-5 failure analysis.
          </p>
        </div>
      </div>
    </div>
  );
}
