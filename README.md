# Ask-a-Care-Resource — Multilingual Hybrid RAG for Indian Eldercare

A low-hallucination, citation-grounded **Retrieval-Augmented Generation (RAG)** system covering **32 official Indian Central and State senior-citizen entitlements** (pensions, legal maintenance rights, geriatric healthcare, tax deductions, savings schemes, and national helplines). Built with **Qdrant Cloud**, **Multilingual-E5**, **BM25 + Reciprocal Rank Fusion**, a **calibrated ML confidence gate**, **Groq inference (`qwen/qwen3.8-27b`)**, **FastAPI**, and **React 18 + Recharts**.

> Supports **English**, **Hinglish**, and **Telugu-English** queries with inline `[C#]` statutory citations and deterministic verbatim abstention (`"I don't know from these sources."`) whenever information is absent from the indexed corpus.

---

## Technology Stack

| Layer | Technology & Models | Role in Architecture |
| :--- | :--- | :--- |
| **Vector Database** | `Qdrant Cloud` (`qdrant-client`, HNSW Cosine) | Stores `934` L2-normalized `384`-dim embeddings with automatic local disk fallback (`./qdrant_db`) |
| **Dense Embeddings** | `intfloat/multilingual-e5-small` (`sentence-transformers`) | Asymmetric `"passage: "` / `"query: "` encoding supporting cross-script English, Hinglish, and Telugu-English semantics |
| **Sparse Retrieval** | `rank_bm25` (`BM25Okapi`) | Exact lexical matching on Indian statutory tokens (`80TTB`, `194P`, `14567`, `IGNOAPS`, `MWPSC`, `RVY`, `KSRTC`) |
| **Rank Fusion** | Reciprocal Rank Fusion (`RRF, k=60`) | Scale-invariant fusion of top-20 dense and top-20 sparse candidates with per-document diversity capping (`cap=3`, `top_k=6`) |
| **Abstention Gate** | Calibrated Raw-Cosine Threshold ($\tau = 0.835$) | Short-circuits out-of-domain queries before LLM inference at zero token cost |
| **LLM Inference** | Groq OpenAI-Compatible API (`qwen/qwen3.8-27b`) | Deterministic `temperature=0.0` grounded synthesis with regex `[C#]` citation verification & Cerebras fallback support |
| **Document ETL** | `PyMuPDF` (`fitz`), `BeautifulSoup4`, `lxml`, `SHA-256` | Structure-aware HTML/PDF sectioning, Gazette mojibake removal, abbreviation protection (`Rs.`, `No.`, `w.e.f.`) |
| **Backend API** | `FastAPI`, `Uvicorn`, `Pydantic v2` | REST endpoints (`/api/health`, `/api/ask`, `/api/sources`, `/api/history`, `/api/eval`) |
| **Frontend UI** | `React 18`, `Vite`, `Recharts`, `Lucide Icons` | Interactive Caregiver Hub, Live Pipeline Workflow Tracer, System Telemetry Receipt, and Experiment Graphs |

---

## System Architecture

```mermaid
flowchart TB
    subgraph OFFLINE["Offline Ingestion & Indexing Pipeline"]
        SRC["32 Verified Official Sources\n(HTML Portals & Statutory PDFs)"] --> FETCH["src/fetch_corpus.py\nSHA-256 Snapshot + Word Count Audit"]
        FETCH --> PARSE["src/ingest.py\nPyMuPDF + BeautifulSoup4 Section Parser"]
        PARSE --> CLEAN["Cleaning & Boundary Protection\nMojibake Filter + Abbreviation Guard (Rs., No.)"]
        CLEAN --> CHUNK["Contextual Chunking\n650-char window · 120-char overlap · [Scheme | Section]"]
        CHUNK --> JSONL["data/processed_chunks.jsonl\n934 Normalized Chunks"]
        CHUNK --> EMB_P["multilingual-e5-small\n'passage: ' Prefix (384-dim)"]
        EMB_P --> QDRANT[("Qdrant Cloud\nHNSW Cosine Collection")]
        JSONL --> BM25_IDX["BM25Okapi In-Memory Index\nSparse Token Scoring"]
    end

    subgraph ONLINE["Online Query & Verification Pipeline"]
        USER["User Query\n(English / Hinglish / Telugu-Eng)"] --> API["FastAPI Backend\nPOST /api/ask"]
        API --> GREET{"Greeting\nRegex Match?"}
        GREET -- Yes --> FAST_GUIDE["Instant Caregiver Guide\n(0 Retrieval · 0 LLM Tokens)"]
        GREET -- No --> EMB_Q["multilingual-e5-small\n'query: ' Prefix (384-dim)"]
        EMB_Q --> DENSE["Qdrant Dense Search\nTop-20 Cosine"]
        USER --> SPARSE["BM25Okapi Sparse Search\nTop-20 Lexical"]
        DENSE --> RRF["Reciprocal Rank Fusion (k=60)\n+ Per-Doc Diversity Cap (max=3, top=6)"]
        SPARSE --> RRF
        RRF --> GATE{"Layer 1 ML Gate\ntop_dense_score < 0.835?"}
        GATE -- "Yes (Blocked)" --> REFUSE1["'I don't know from these sources.'\n(0 LLM Tokens)"]
        GATE -- "No (Passed)" --> LLM["Layer 2 Grounded Groq LLM\nqwen/qwen3.8-27b · temp=0.0 · [C1..C6]"]
        LLM --> VERIFY["Regex Citation & Span Verifier\nMap [C#] -> Official Portal URLs"]
        VERIFY --> UI["React 18 Caregiver UI\nAnswerCard + Evidence Drawer + Workflow Tracer"]
    end
```

---

## Dual-Layer Abstention & Citation Flow

A core failure mode in Hybrid RRF systems is gating on fused rank scores: RRF assigns positive scores (`1 / (60 + rank)`) even when every chunk is irrelevant. To guarantee calibrated abstention, Layer 1 always inspects the **raw Dense cosine similarity** (`top_dense_score`), while Layer 2 enforces strict entity and jurisdiction matching at decoding time:

```mermaid
flowchart TD
    Q["Incoming Query"] --> R["Retrieve Top-K Chunks via Hybrid RRF"]
    R --> S{"Layer 1 ML Gate:\ntop_dense_score < 0.835?"}
    S -- Yes --> R1["Return Verbatim Refusal\n0 LLM Tokens · Fast Short-Circuit"]
    S -- No --> P["Construct Numbered Evidence Prompt [C1]..[C6]"]
    P --> G["Decode qwen/qwen3.8-27b (temperature = 0.0)"]
    G --> E{"Layer 2 Verification:\nExact Entity, State & Numeric Match?"}
    E -- "Mismatch / Absent\n(e.g. HDFC FD vs SCSS)" --> R2["Return Verbatim Refusal\nZero Hallucinated Figures"]
    E -- "Verified Match" --> C["Normalize & Validate [C#] Citations\nBind Official Government URLs"]
```

---

## Key Engineering Highlights

1. **Section-Aware Chunking with Indian Statutory Safeguards (`src/ingest.py`)**
   * Parses HTML headings/tables and PDF section headers before splitting inside sections (`650`-char max size, `120`-char overlap, `60`-char minimum).
   * Protects Indian numeric and statutory abbreviations (`Rs.`, `No.`, `w.e.f.`, `Sec.`, `Art.`) from premature sentence breaks so thresholds like `Rs. 50,000` remain intact inside a single chunk.
   * Strips legacy non-Unicode Gazette mojibake lines and prepends `[Scheme: {title} | Section: {section}]` breadcrumbs so isolated statutory subsections retain global context.
2. **Scale-Invariant Hybrid RRF + Diversity Capping (`src/retriever.py`)**
   * Merges semantic Dense vectors (`multilingual-e5-small`) with sparse exact-keyword ranks (`BM25Okapi`) via `score = 1 / (60 + rank_dense) + 1 / (60 + rank_bm25)`.
   * Applies `max_chunks_per_doc = 3` within `top_k = 6` to stop dense district/NGO tables from crowding out concise state guidelines.
3. **Deterministic Zero-Judge Evaluation Suite (`eval/evaluate.py`)**
   * Eliminates LLM-as-a-judge circularity with deterministic metrics computed directly against curated `expected_doc_ids` and `ground_truth_facts`: `Recall@k`, `MRR`, `True/False Refusal Rate`, `Citation Validity`, `Fact Correctness`, `Sentence-to-Chunk Cosine Grounding`, and automated $\tau$-threshold sweeping (`0.810` to `0.865`).

---

## Experimental Results (`N = 32` Queries)

Controlled benchmark across **Config A (`Dense-Only, k=4`)**, **Config B (`Hybrid RRF, k=4, cap=2`)**, and **Config C (`Tuned Hybrid RRF, k=6, cap=3`)** over `17` Factual (Central + TN + KA + TG), `8` Stressed code-mixed (Hinglish & Telugu-English), and `7` Unanswerable adversarial queries:

```mermaid
flowchart LR
    A["Config A: Dense-Only (k=4)\nStressed MRR: 0.635\nFact Coverage: 81.3%\nFalse Refusal: 8.0%"] -->|"Add BM25 + RRF (k=60)"| B["Config B: Hybrid RRF (k=4, cap=2)\nStressed MRR: 1.000 (+36.5 pp)\nFact Coverage: 81.5%\nFalse Refusal: 4.0%"]
    B -->|"Expand Window (k=6, cap=3)"| C["Config C: Tuned Hybrid (k=6, cap=3)\nStressed MRR: 1.000\nFact Coverage: 84.4% · Cite: 100%\nEnd-to-End Fact Score: 81.1%"]
```

| Metric | Config A: Dense-Only (`k=4`) | Config B: Hybrid RRF (`k=4, cap=2`) | Config C: Tuned Hybrid (`k=6, cap=3`) |
| :--- | --: | --: | --: |
| **Recall@k (All Answerable, n=25)** | `96.0%` | **`100.0%`** | **`100.0%`** |
| Recall (Standard Factual, n=17) | `100.0%` | `100.0%` | `100.0%` |
| Recall (Stressed Hinglish/Telugu-Eng, n=8) | `87.5%` | **`100.0%`** | **`100.0%`** |
| **MRR (All Answerable, n=25)** | `0.883` | **`0.973`** | `0.970` |
| **MRR (Stressed / Code-Mixed, n=8)** | `0.635` | **`1.000`** | **`1.000`** |
| **True Refusal Rate (Unanswerable, n=7)** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| False Refusal Rate (Answerable, n=25) | `8.0%` | **`4.0%`** | **`4.0%`** |
| Citation Validity (Answered Queries) | **`100.0%`** | `95.8%` | **`100.0%`** |
| **Fact Correctness (Answered)** | `81.3%` | `81.5%` | **`84.4%`** |
| End-to-End Fact Score (All 25 Answerable) | `74.8%` | `78.2%` | **`81.1%`** |
| Sentence Grounding Cosine (Mean) | `0.8692` | `0.8706` | **`0.8734`** |

---

## Project Structure

```text
Ask-a-care-resource/
├── src/
│   ├── config.py          # Immutable AppConfig (Qdrant, E5, RRF, Gate tau, LLM)
│   ├── fetch_corpus.py    # SHA-256 snapshot downloader & readability validator
│   ├── ingest.py          # HTML/PDF section parser, cleaner, & Qdrant indexer
│   ├── retriever.py       # Dual Dense (Qdrant E5) + Sparse (BM25Okapi) RRF engine
│   ├── generator.py       # Groq/Cerebras OpenAI-compatible grounded generator
│   ├── pipeline.py        # End-to-end orchestration, greeting router & CLI
│   └── api.py             # FastAPI REST backend with persistent history
├── eval/
│   ├── eval_set.json      # 32 curated English, Hinglish, Telugu-Eng & adversarial queries
│   ├── evaluate.py        # Retrieval, abstention, fact recall, grounding & tau sweep
│   └── results/           # Full per-query telemetry JSON & summary tables
├── ui/
│   └── src/
│       ├── App.jsx                   # Workspace shell, controls, history & sources
│       └── components/
│           ├── LandingPage.jsx       # Overview poster & live telemetry receipt
│           ├── AnswerView.jsx        # Structured response card & inline [C#] drawer
│           ├── WorkflowLab.jsx       # Interactive 5-stage live pipeline tracer
│           └── EvalLab.jsx           # Recharts comparison charts & failure inspector
├── data/
│   ├── sources_manifest.json         # Metadata & SHA-256 registry for all 32 documents
│   ├── processed_chunks.jsonl        # 934 cleaned, breadcrumb-tagged chunks
│   └── raw/                          # Offline-reproducible HTML/PDF corpus snapshots
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Environment & Python Setup
```bash
pip install -r requirements.txt
cp .env.example .env
```
Configure `GROQ_API_KEY` (default model: `qwen/qwen3.8-27b`) and optionally `QDRANT_URL` + `QDRANT_API_KEY` in `.env` (leave Qdrant keys empty to use persistent local storage at `./qdrant_db`).

### 2. Ingest Corpus & Run Evaluation
```bash
python -m src.ingest
python -m eval.evaluate
```

### 3. CLI Inference
```bash
python -m src.pipeline "Papa ko hospital admit karna hai, age 72 hai, kya Ayushman Vay Vandana card banega?"
```

### 4. Full-Stack Web UI (FastAPI + React/Vite)
```bash
# Terminal 1: FastAPI backend (port 8000)
uvicorn src.api:app --reload --port 8000

# Terminal 2: React Vite frontend (http://localhost:5173)
cd ui && npm install && npm run dev
```

---

## Corpus Sources (32 Verified Indian Government Documents)

| # | Pillar | Document Title | Official Source URL |
| :-: | :--- | :--- | :--- |
| 1 | Legal Rights | MWPSC Act, 2007 (Full Act PDF) | https://sclsc.gov.in/theme/front/pdf/ACTS%20FINAL/THE-MAINTENANCE-AND-WELFARE-OF-PARENTS-AND-SENIOR-CITIZENS-ACT-2007.pdf |
| 2 | Legal Rights | MWPSC (Amendment) Bill, 2019 — Summary | https://prsindia.org/billtrack/the-maintenance-and-welfare-of-parents-and-senior-citizens-amendment-bill-2019 |
| 3 | Legal Rights | MWPSC (Amendment) Bill, 2019 — Bill PDF | https://prsindia.org/files/bills_acts/bills_parliament/2019/Maintenance%20and%20Welfare%20of%20Parents%20and%20Senior%20Citizens%20(Amendment)%20Bill,%202019.pdf |
| 4 | Legal Rights | State Action Plan for Senior Citizens (SAPSrC) | https://www.dosje.gov.in/schemes-and-services/state-action-plan-for-senior-citizens-sapsrc/ |
| 5 | Legal Rights | Tamil Nadu Senior Citizens Welfare & Maintenance Act | https://www.tnsocialwelfare.tn.gov.in/en/social-legislations/the-maintenance-and-welfare-of-parents-and-senior-citizens-act |
| 6 | Pensions | NSAP & IGNOAPS Overview (PIB PDF) | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc2025117686801.pdf |
| 7 | Pensions | Cabinet Approval: NSAP Continuation | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2323264&reg=39&lang=1 |
| 8 | Pensions | NSAP Guidelines & Circulars Portal | https://nsap.dord.gov.in/circular.do?method=showguidlines |
| 9 | Pensions | Telangana Aasara Pension Scheme Guidelines | https://rajannasircilla.telangana.gov.in/scheme/aasara-pension/ |
| 10 | Pensions | Telangana DRDA-SERP Social Security Pensions | https://khammam.telangana.gov.in/drda-serp/ |
| 11 | Pensions | Tamil Nadu Old Age Pension (OAP) Eligibility | https://chennai.nic.in/oap-eligibility/ |
| 12 | Pensions | Elderly Schemes & State-Wise Beneficiaries (PIB) | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2226202&reg=3&lang=1 |
| 13 | Healthcare | AB PM-JAY 70+ Coverage Cabinet Approval | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2053883&reg=48&lang=2 |
| 14 | Healthcare | Ayushman Vay Vandana (70+) Two-Year Update | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2330009 |
| 15 | Healthcare | National Programme for Health Care of the Elderly (NPHCE) | https://nhm.gov.in/index1.php?lang=1&level=2&sublinkid=1046&lid=605 |
| 16 | Healthcare | Rashtriya Vayoshri Yojana (RVY) | https://www.dosje.gov.in/schemes-and-services/rashtriya-vayoshri-yojana-rvy/ |
| 17 | Healthcare | Integrated Programme for Senior Citizens (IPSrC) | https://www.dosje.gov.in/schemes-and-services/integrated-programme-for-senior-citizens-ipsrc/ |
| 18 | Healthcare | Atal Vayo Abhyuday Yojana (AVYAY) | https://www.dosje.gov.in/schemes-and-services/atal-vayo-abhyuday-yojana-avyay/ |
| 19 | Finance & Tax | Senior Citizens' Savings Scheme (SCSS) Rules | https://www.nsiindia.gov.in/InternalPage.aspx?Id_Pk=62 |
| 20 | Finance & Tax | National Savings Schemes Interest Rates | https://www.nsiindia.gov.in/InternalPage.aspx?Id_Pk=132 |
| 21 | Finance & Tax | All National Small Savings Schemes at a Glance | https://www.nsiindia.gov.in/InternalPage.aspx?Id_Pk=188 |
| 22 | Finance & Tax | National Savings Monthly Income Account (MIS) | https://www.nsiindia.gov.in/InternalPage.aspx?Id_Pk=57 |
| 23 | Finance & Tax | Senior & Super Senior Citizen Tax Benefits | https://wm.incometaxindia.gov.in/w/senior-citizen/-super-senior-citizen-benefits-allowable |
| 24 | Finance & Tax | Income Tax Act Section 80TTB | https://wm.incometaxindia.gov.in/w/section-80ttb-10 |
| 25 | Finance & Tax | Income Tax Act Section 80D | https://wm.incometaxindia.gov.in/w/section-80d-63 |
| 26 | Helplines & Care | Elderline (14567) National Helpline | https://www.dosje.gov.in/schemes-and-services/elderline/ |
| 27 | Helplines & Care | PM-SPECIAL: Geriatric Caregivers Training | https://www.dosje.gov.in/schemes-and-services/geriatric-caregivers-training/ |
| 28 | Helplines & Care | Seniorcare Ageing Growth Engine (SAGE) | https://www.dosje.gov.in/schemes-and-services/seniorcare-ageing-growth-engine-sage/ |
| 29 | Helplines & Care | RVY, Elderline & Caregivers Update (PIB) | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2313057&reg=48&lang=2 |
| 30 | Helplines & Care | Indian Railways Senior Citizen Concession Status | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2238430&reg=3&lang=2 |
| 31 | Helplines & Care | Indian Railways Lower Berth Quota for Seniors | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2112957&reg=48&lang=2 |
| 32 | Helplines & Care | Karnataka Programmes for Welfare of Senior Citizens (PDF) | https://dwdsc.karnataka.gov.in/storage/pdf-files/SCENIOR%20CITIZEN%20SCHEME.pdf |

---

## What I Would Do Next With More Time

1. **Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`):** Retrieve `top_k=15` candidates via Hybrid RRF without an early per-doc cutoff, then cross-encode to `top_k=4` so statutory definition sections (`Section 2(h)` / `Section 23` in MWPSC 2007) consistently outrank general preamble clauses.
2. **Parent-Section Window Expansion:** Expand retrieved statutory PDF matches to return their full enclosing section instead of isolated `650`-character chunks.
3. **Typed Table Extraction:** Parse recurring rate/pension schedules (NSI interest tables and state pension slabs) into structured JSON schemas for deterministic numeric lookup.

---

## AI Tools Used

* **UI Design Only:** AI assistance was used solely for drafting and styling the React + CSS frontend layout (`ui/`). All corpus curation, Python ingestion, Hybrid RRF retrieval logic, ML abstention calibration, and evaluation tooling were engineered and verified directly against raw documents.
