import React, { useEffect, useMemo, useState } from "react";
import {
  BarChart3,
  BookOpen,
  GitBranch,
  HeartHandshake,
  History,
  Home,
  MessageSquareHeart,
  PhoneCall,
  Search,
  Send,
  Trash2,
} from "lucide-react";
import AnswerView from "./components/AnswerView";
import EvalLab from "./components/EvalLab";
import LandingPage from "./components/LandingPage";
import WorkflowLab from "./components/WorkflowLab";

const LOCAL_HISTORY_KEY = "care_resource_history_v1";

const SAMPLE_QUESTIONS = [
  {
    label: "Hinglish · Ayushman 70+",
    q: "Papa ko hospital admit karna hai, age 72 hai, kya Ayushman Vay Vandana card banega aur kitna cover milega?",
  },
  {
    label: "Telugu-Eng · Telangana Pension",
    q: "Nanna age 58 years, BPL family, Telangana Aasara old age pension ki age eligibility entha?",
  },
  {
    label: "Legal · Gift Deed Dispute",
    q: "bhai ne maa baap se flat gift deed pe le liya aur ab dekhbhal nahi kar raha, kaunsa kanoon help karega?",
  },
  {
    label: "Tax · Section 80TTB",
    q: "What deduction limit is allowed to senior citizens on deposit interest under Section 80TTB?",
  },
  {
    label: "Savings · SCSS Rules",
    q: "What is the minimum and maximum deposit limit in Senior Citizens' Savings Scheme (SCSS)?",
  },
  {
    label: "Refusal Test · HDFC FD",
    q: "What is the current interest rate offered by HDFC Bank on a 5-year senior citizen fixed deposit?",
  },
];

export default function App() {
  const [tab, setTab] = useState("home");
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [topK, setTopK] = useState(6);
  const [useGate, setUseGate] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [currentResult, setCurrentResult] = useState(null);
  const [activeCite, setActiveCite] = useState(null);

  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(LOCAL_HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  });
  const [health, setHealth] = useState(null);
  const [sources, setSources] = useState([]);
  const [evalData, setEvalData] = useState(null);
  const [sourceSearch, setSourceSearch] = useState("");
  const [pillarFilter, setPillarFilter] = useState("All");

  useEffect(() => {
    let active = true;
    const pollHealth = () => {
      fetch("/api/health")
        .then((r) => (r.ok ? r.json() : Promise.reject()))
        .then((d) => {
          if (active) setHealth(d);
        })
        .catch(() => {
          if (active) setTimeout(pollHealth, 2500);
        });
    };
    pollHealth();
    fetch("/api/sources").then((r) => r.json()).then((d) => setSources(d.sources || [])).catch(() => {});
    fetch("/api/eval").then((r) => r.json()).then(setEvalData).catch(() => {});
    fetch("/api/history")
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.items) && d.items.length > 0) {
          setHistory(d.items);
          localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(d.items));
        }
      })
      .catch(() => {});
  }, []);

  const persistHistory = (items) => {
    setHistory(items);
    try {
      localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(items.slice(0, 60)));
    } catch {
      // ignore quota errors
    }
  };

  const handleAsk = async (questionText) => {
    const q = (questionText ?? query).trim();
    if (!q) return;
    setQuery(q);
    setLoading(true);
    setError("");
    setActiveCite(null);

    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          mode,
          top_k: Number(topK),
          max_per_doc: mode === "hybrid" && Number(topK) >= 6 ? 3 : 2,
          use_confidence_gate: useGate,
          save_history: true,
        }),
      });
      if (!resp.ok) {
        const errBody = await resp.text();
        throw new Error(errBody || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      setCurrentResult(data);
      persistHistory([data, ...history.filter((h) => h.id !== data.id)]);
    } catch (err) {
      setError(`Could not reach RAG backend: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleCiteClick = (citeNum) => {
    setActiveCite(citeNum);
    const el = document.getElementById(`source-chunk-${citeNum}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const deleteHistory = async (id, e) => {
    e.stopPropagation();
    const updated = history.filter((item) => item.id !== id);
    persistHistory(updated);
    fetch(`/api/history/${id}`, { method: "DELETE" }).catch(() => {});
  };

  const clearAllHistory = async () => {
    persistHistory([]);
    fetch("/api/history", { method: "DELETE" }).catch(() => {});
  };

  const pillars = useMemo(
    () => ["All", ...Array.from(new Set(sources.map((s) => s.pillar)))],
    [sources]
  );

  const filteredSources = useMemo(() => {
    return sources.filter((s) => {
      const matchesPillar = pillarFilter === "All" || s.pillar === pillarFilter;
      const q = sourceSearch.toLowerCase();
      const matchesText =
        !q ||
        s.title.toLowerCase().includes(q) ||
        s.agency.toLowerCase().includes(q) ||
        s.pillar.toLowerCase().includes(q);
      return matchesPillar && matchesText;
    });
  }, [sources, pillarFilter, sourceSearch]);

  return (
    <div className="app-shell">
      {/* Left Sidebar Navigation Menu */}
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-tag">
            <HeartHandshake size={14} /> Caregiver Resource Hub
          </span>
          <h1 className="serif">Ask-a-Care-Resource</h1>
          <p>Verified Indian schemes, pensions, healthcare &amp; senior legal rights.</p>
        </div>

        <nav className="nav-menu">
          <button
            type="button"
            className={`nav-item ${tab === "home" ? "active" : ""}`}
            onClick={() => setTab("home")}
          >
            <span className="nav-item-left">
              <Home size={17} />
              <span>Overview</span>
            </span>
          </button>

          <button
            type="button"
            className={`nav-item ${tab === "ask" ? "active" : ""}`}
            onClick={() => setTab("ask")}
          >
            <span className="nav-item-left">
              <MessageSquareHeart size={17} />
              <span>Ask Assistant</span>
            </span>
          </button>

          <button
            type="button"
            className={`nav-item ${tab === "history" ? "active" : ""}`}
            onClick={() => setTab("history")}
          >
            <span className="nav-item-left">
              <History size={17} />
              <span>Saved History</span>
            </span>
            <span className="nav-badge">{history.length}</span>
          </button>

          <button
            type="button"
            className={`nav-item ${tab === "eval" ? "active" : ""}`}
            onClick={() => setTab("eval")}
          >
            <span className="nav-item-left">
              <BarChart3 size={17} />
              <span>Eval &amp; Graphs</span>
            </span>
            <span className="nav-badge">{evalData?.hybrid_tuned?.records?.length || 32}</span>
          </button>

          <button
            type="button"
            className={`nav-item ${tab === "workflow" ? "active" : ""}`}
            onClick={() => setTab("workflow")}
          >
            <span className="nav-item-left">
              <GitBranch size={17} />
              <span>How It Answers</span>
            </span>
            <span className="nav-badge">5 steps</span>
          </button>

          <button
            type="button"
            className={`nav-item ${tab === "sources" ? "active" : ""}`}
            onClick={() => setTab("sources")}
          >
            <span className="nav-item-left">
              <BookOpen size={17} />
              <span>Official Sources</span>
            </span>
            <span className="nav-badge">{sources.length || 32}</span>
          </button>
        </nav>

        <div className="helpline-card">
          <strong>
            <PhoneCall size={13} style={{ verticalAlign: "middle", marginRight: 5 }} />
            Elderline National Helpline: 14567
          </strong>
          Toll-free across India, 8:00 AM – 8:00 PM (all 7 days) for abuse intervention, legal
          guidance &amp; emotional support.
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-content">
        <div className="top-bar">
          <div className="status-pills">
            <span className="pill teal">
              {health ? `Qdrant Cloud · ${health.chunks_loaded} chunks` : "Connecting to Qdrant..."}
            </span>
            <span className="pill">{health ? `LLM: ${health.llm_model}` : "Groq Grounded RAG"}</span>
            <span className="pill">English · Hinglish · Telugu-English</span>
          </div>
        </div>

        {tab === "home" && (
          <LandingPage
            health={health}
            evalData={evalData}
            sourceCount={sources.length || 32}
            onStartAsk={(qText) => {
              setTab("ask");
              handleAsk(qText);
            }}
            onGoTab={(t) => setTab(t)}
          />
        )}

        {tab === "ask" && (
          <>
            <section className="card ask-box">
              <div className="ask-header">
                <div>
                  <h2 className="serif">Ask anything for your ageing parents</h2>
                  <p>
                    Answers are returned list-wise with clickable official government citations—or an
                    honest refusal when a rule isn&apos;t in our {sources.length || 32} sources.
                  </p>
                </div>

                <div className="controls-row">
                  <select
                    className="select-clean"
                    value={mode}
                    onChange={(e) => setMode(e.target.value)}
                    title="Retrieval Configuration"
                  >
                    <option value="hybrid">Hybrid RRF (Dense + BM25)</option>
                    <option value="dense">Dense-Only (Baseline)</option>
                  </select>
                  <select
                    className="select-clean"
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    title="Chunks retrieved"
                  >
                    <option value={6}>Top-6 Chunks (Tuned)</option>
                    <option value={4}>Top-4 Chunks (Baseline)</option>
                  </select>
                  <label className="pill" style={{ cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={useGate}
                      onChange={(e) => setUseGate(e.target.checked)}
                    />
                    ML Gate (&tau;=0.835)
                  </label>
                </div>
              </div>

              <form
                className="query-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  handleAsk();
                }}
              >
                <input
                  type="text"
                  className="query-input"
                  placeholder="e.g., Papa 72 ke hain, kya Ayushman Vay Vandana card banega? or Section 80TTB limit?"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                <button type="submit" className="ask-btn" disabled={loading}>
                  <Send size={16} />
                  {loading ? "Checking sources..." : "Ask"}
                </button>
              </form>

              <div className="sample-chips">
                {SAMPLE_QUESTIONS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    className="chip-btn"
                    onClick={() => handleAsk(item.q)}
                  >
                    <strong>{item.label}:</strong> {item.q.slice(0, 52)}...
                  </button>
                ))}
              </div>

              {error && (
                <div className="refusal-banner" style={{ borderColor: "var(--rose)", background: "var(--rose-soft)" }}>
                  {error}
                </div>
              )}
            </section>

            <AnswerView
              result={currentResult}
              activeCite={activeCite}
              onCiteClick={handleCiteClick}
              onOpenWorkflow={() => setTab("workflow")}
            />
          </>
        )}

        {tab === "history" && (
          <div className="card">
            <div className="ask-header" style={{ marginBottom: 16 }}>
              <div>
                <h2 className="serif">Saved Caregiver Question History</h2>
                <p>Click any saved question to inspect its full list-wise answer and official citations.</p>
              </div>
              {history.length > 0 && (
                <button type="button" className="chip-btn" onClick={clearAllHistory}>
                  Clear All History
                </button>
              )}
            </div>

            {history.length === 0 ? (
              <p style={{ color: "var(--muted)" }}>
                No questions saved yet. Ask a question in the Ask Assistant tab to store it here.
              </p>
            ) : (
              history.map((item) => (
                <div
                  key={item.id}
                  className="history-item"
                  onClick={() => {
                    setCurrentResult(item);
                    setQuery(item.query);
                    setActiveCite(null);
                    setTab("ask");
                  }}
                >
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 14.5, marginBottom: 4 }}>{item.query}</div>
                    <div className="status-pills">
                      <span className={`pill ${item.is_refusal ? "amber" : "teal"}`}>
                        {item.is_refusal ? "Refused" : `${item.cited_indices?.length || 0} citations`}
                      </span>
                      <span className="pill mono">{item.mode}</span>
                      <span className="pill mono">cosine {Number(item.top_dense_score || 0).toFixed(3)}</span>
                      {item.timestamp && <span className="pill mono">{item.timestamp}</span>}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="chip-btn"
                    title="Delete entry"
                    onClick={(e) => deleteHistory(item.id, e)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        {tab === "eval" && <EvalLab evalData={evalData} />}

        {tab === "workflow" && (
          <WorkflowLab
            lastResult={currentResult}
            onRunTrace={(qText) => handleAsk(qText)}
            onGoAsk={() => setTab("ask")}
          />
        )}

        {tab === "sources" && (
          <div className="card">
            <div className="ask-header" style={{ marginBottom: 16 }}>
              <div>
                <h2 className="serif">{sources.length || 32} Verified Indian Official Sources</h2>
                <p>Every chunk in Qdrant traces back to one of these snapshotted public documents.</p>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <div style={{ position: "relative" }}>
                  <Search size={14} style={{ position: "absolute", left: 10, top: 10, color: "var(--muted)" }} />
                  <input
                    type="text"
                    className="select-clean"
                    style={{ paddingLeft: 30, minWidth: 220 }}
                    placeholder="Filter schemes or agencies..."
                    value={sourceSearch}
                    onChange={(e) => setSourceSearch(e.target.value)}
                  />
                </div>
                <select
                  className="select-clean"
                  value={pillarFilter}
                  onChange={(e) => setPillarFilter(e.target.value)}
                >
                  {pillars.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Pillar</th>
                    <th>Official Document</th>
                    <th>Agency</th>
                    <th>Words</th>
                    <th>Source</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSources.map((s) => (
                    <tr key={s.doc_id}>
                      <td><span className="pill">{s.pillar}</span></td>
                      <td style={{ fontWeight: 600 }}>{s.title}</td>
                      <td style={{ color: "var(--muted)" }}>{s.agency}</td>
                      <td className="mono">{s.word_count?.toLocaleString()}</td>
                      <td>
                        <a href={s.url} target="_blank" rel="noreferrer" style={{ color: "var(--teal)", fontWeight: 600 }}>
                          Open ↗
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
