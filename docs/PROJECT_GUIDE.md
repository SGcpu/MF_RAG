# Axis Mutual Fund Agentic RAG & BFSI Guardrails (`PROJECT_GUIDE.md`)

## 1. Mission & Developer Calibration
We are building a local, modular **Mutual Fund Intelligence & Agentic RAG Backend** on **Windows** (`uv pip` + local **PostgreSQL + `pgvector`** managed via **pgAdmin**), powered by two real Axis Mutual Fund document folders already placed in `data/`.

**Developer Level & Calibration (READ CAREFULLY):**
- The developer has **already built** a complete FastAPI + LangGraph (`StateGraph`, `router_node`, `MemorySaver`) + SSE streaming + TTFT logging + Pydantic + `pdfplumber` + ChromaDB + BM25 + RRF + Cross-Encoder reranking + abstention threshold + Gemini (`gemini-3.5-flash-lite`) application.
- **DO NOT** waste time over-explaining basic Python, FastAPI, Pydantic, SSE streaming, or basic LangGraph wiring.
- **DO deeply teach and walk step-by-step through the NEW pillars:**
  1. **PostgreSQL + `pgvector` Internals:** Replacing ChromaDB + in-memory BM25 with a single PostgreSQL database (`vector`, `tsvector`, HNSW + GIN indexes, native SQL CTE RRF, `hnsw.iterative_scan` for filtered vector queries, and inspecting everything live in **pgAdmin**).
  2. **Financial Document Engineering:** Parent-Child chunking + Contextual Headers across dense mutual fund PDFs (preventing cross-scheme data bleed and mangled performance tables).
  3. **Mutual Fund & SEBI Domain Mechanics:** Plain-English explanations of real concepts as they appear in the Axis PDFs (**SID vs. Monthly Factsheet, NAV, AUM, TER, Direct vs. Regular Plans, Exit Load, Benchmark TRI, Riskometer, SIP/CAGR/XIRR, SEBI non-advisory boundaries**).
  4. **BFSI Guardrails & Automated Evaluation:** Pre-LLM Indian PII redaction (PAN, Mobile, Aadhaar + Verhoeff checksum), deterministic Python financial calculators, a LangGraph post-generation **Citation & Groundedness Verifier Node**, and a reproducible **Golden Eval Suite**.
- **Scope Constraint:** Local Windows development only. **NO Docker, NO Kubernetes, NO Redis/Celery, NO cloud deployment boilerplate.** Keep the architecture crisp, readable, and consistent with the developer's existing `app/` engineering style.

---

## 2. CRITICAL AGENT RULES (Step-by-Step Mentor Mode)

1. **One Step at a Time:** Build strictly **ONE Step per turn** (Step 0 -> Step 1 -> ... -> Step 7). Never generate files for upcoming steps prematurely.
2. **Teach Only What Is New (Clearly & Deeply):** At the start of each step:
   - Explain the **PostgreSQL/`pgvector` or BFSI GenAI concept** being introduced in clear, concrete terms (contrast it directly against the developer's previous ChromaDB/BM25 setup so the mental model clicks immediately).
   - Explain every **Mutual Fund / Finance concept** encountered in the actual Axis PDFs during that step in simple, plain English.
3. **Explain Non-Obvious SQL & Design Trade-offs:** Whenever writing PostgreSQL SQL (`<=>`, `tsvector`, `GIN`, `HNSW`, SQL CTE RRF, `hnsw.iterative_scan`) or BFSI guardrails (Verhoeff checksum, deterministic math separation, citation regex checks), clearly explain *why* each line exists.
4. **Windows PowerShell + pgAdmin Verification:** After implementing each step, provide:
   - Exact **Windows PowerShell** commands (`uv venv`, `.\.venv\Scripts\Activate.ps1`, `uv pip install`, `python ...`).
   - Exact **pgAdmin SQL queries** (whenever DB tables/indexes/rows change) so the developer inspects the real state in pgAdmin.
5. **Mandatory Checkpoint Gate:** Stop at the end of every step and wait for the developer to confirm the terminal/pgAdmin output and ask any questions before moving to the next step.

---

## 3. Local Data Folders (Discover Dynamically — Do Not Hardcode Filenames)

Two document folders already exist inside `data/` at the project root:
- `data/axis_small_cap_fund_sid/` — Official **Scheme Information Document (SID)** for Axis Small Cap Fund (`doc_type = "SID"`). Contains static legal/regulatory rules: investment objective, asset allocation, exit load rules, risk factors, fee caps, minimum investment amounts, cut-off timings.
- `data/Axis_Fund_Factsheet_November_2026/` — Official **Monthly Factsheet for November 2026** (`doc_type = "FACTSHEET"`). Contains live monthly data across Axis schemes: AUM, NAV, 1Y/3Y/5Y/Inception returns vs. Benchmark TRI, top equity holdings, sector allocation, fund managers, TER, Riskometer.

**Rule:** Inspect both folders dynamically in Step 0 to discover exact `.pdf` filenames and page counts.

---

## 4. Target Project Layout (Consistent With Developer's Existing Architecture)

Create files gradually as each step is reached—do not scaffold everything upfront:

```text
.
├── PROJECT_GUIDE.md
├── .env                          # DATABASE_URL, GOOGLE_API_KEY, OLLAMA_BASE_URL, etc.
├── .env.example
├── .gitignore
├── requirements.txt              # Installed via `uv pip install -r requirements.txt`
├── data/
│   ├── axis_small_cap_fund_sid/
│   └── Axis_Fund_Factsheet_November_2026/
├── sql/
│   └── 01_schema.sql             # pgvector extension, parent/child tables, HNSW + GIN indexes
├── app/
│   ├── config.py                 # Pydantic Settings loader
│   ├── db.py                     # Psycopg 3 connection pool + pgvector register_vector
│   ├── schemas/
│   │   ├── rag.py                # Chunk, RetrievalResult, Citation, VerificationResult schemas
│   │   └── finance.py            # SIP, Lumpsum CAGR, Expense Drag tool I/O schemas
│   ├── guardrails/
│   │   └── pii.py                # Indian PAN, Mobile, Aadhaar (Verhoeff checksum) redactor
│   ├── rag/
│   │   ├── ingest.py             # Table-aware PDF parser + Parent-Child + Contextual Headers -> Postgres
│   │   └── retriever.py          # Native PostgreSQL Hybrid RRF (pgvector + tsvector) + CrossEncoder + Abstention
│   ├── tools/
│   │   ├── doc_tools.py          # Scoped retrieval tools (SID vs FACTSHEET vs ALL)
│   │   └── finance_tools.py      # Deterministic Python SIP, CAGR, TER fee drag calculators
│   ├── core/
│   │   └── agent.py              # LangGraph StateGraph: pii_guard -> router -> tools/rag -> verifier + MemorySaver
│   └── main.py                   # FastAPI (/api/chat + /api/chat/stream SSE with TTFT & node telemetry)
└── tests/
    ├── test_pii.py               # Unit tests for Indian PII redaction & Verhoeff false-positive safety
    └── eval_rag.py               # Golden evaluation harness (retrieval, citations, tools, refusal, PII)
```

---

## 5. Tech Stack Decisions (2026 Standards)

- **Package Management:** `uv venv` + `uv pip install -r requirements.txt` on Windows PowerShell.
- **Database:** Local PostgreSQL + **`pgvector`** (Windows binary via `andreiramani/pgvector_pgsql_windows`: `v1.0.0` for PostgreSQL 15–19, or `v0.8.7` for PostgreSQL 13–14) connected via **`psycopg[binary]` (Psycopg 3)** + `pgvector` Python package (`register_vector`).
- **Embeddings:** Local **Ollama (`nomic-embed-text`, 768 dimensions)** by default (free, fast, offline, zero rate limits) — or configurable via `.env`.
- **LLM:** **Gemini `gemini-3.5-flash-lite`** via `langchain-google-genai` (`ChatGoogleGenerativeAI`), leveraging native `method="json_schema"` structured outputs for routing and verification.
- **PDF Extraction:** Compare `pymupdf` (`doc.to_markdown()`) vs. `pdfplumber` on real Axis Factsheet tables in Step 1 and pick the cleaner parser for the actual PDFs in `data/`.
- **Reranking:** Local `sentence-transformers` Cross-Encoder (e.g., `BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2`) running on top of PostgreSQL Hybrid RRF candidates.

---

## 6. Step-by-Step Build & Teaching Roadmap

### Step 0 — Environment, Data Discovery & `pgvector` Setup in pgAdmin
**Focus:** Get `pgvector` live inside the developer's existing Windows PostgreSQL + pgAdmin setup and inspect the real PDFs in `data/`.
**Tasks:**
1. Scan `data/axis_small_cap_fund_sid/` and `data/Axis_Fund_Factsheet_November_2026/` and print exact PDF filenames and page counts.
2. Guide `uv venv`, activation (`.\.venv\Scripts\Activate.ps1`), `requirements.txt`, `.env.example`, and `.env` setup.
3. Walk the developer through verifying `pgvector` in pgAdmin:
   - Run `SELECT version();` in pgAdmin to determine PostgreSQL major version.
   - Create database `axis_mf_rag` in pgAdmin and run `CREATE EXTENSION IF NOT EXISTS vector;`.
   - If `vector` is not installed yet on Windows, walk step-by-step through installing the exact precompiled binary (`v1.0.0` for PG 15–19; `v0.8.7` for PG 13–14), restarting the PostgreSQL Windows service, and verifying with `SELECT extversion FROM pg_extension WHERE extname = 'vector';`.
4. **Teach:**
   - **Finance:** Exact difference between an **SID** (legal constitution/rules) and a **Monthly Factsheet** (live monthly report card), plus why AMCs treat them as separate sources of truth.
   - **Postgres:** What `pgvector` actually adds to PostgreSQL (compared directly to ChromaDB).
**Checkpoint:** Developer confirms `pgvector` version in pgAdmin, Ollama `nomic-embed-text` responds locally, and `data/` PDFs are discovered.

---

### Step 1 — Schemas, DB Layer & Financial PDF Parsing Audit (`app/schemas/`, `app/db.py`, `sql/01_schema.sql`)
**Focus:** Design a **Parent-Child PostgreSQL schema** (instead of flat ChromaDB chunks) and audit how our real Axis Factsheet tables parse.
**Tasks:**
1. Create `sql/01_schema.sql` with two relational tables:
   - `parent_chunks` (`id`, `source_file`, `doc_type`, `scheme_name`, `page_number`, `section_title`, `content`, `file_hash`) — stores complete pages/sections with full tables intact.
   - `child_chunks` (`id`, `parent_id REFERENCES parent_chunks(id) ON DELETE CASCADE`, `doc_type`, `scheme_name`, `page_number`, `chunk_index`, `contextual_content`, `embedding vector(768)`, `fts_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', contextual_content)) STORED`).
   - Add an **HNSW index** (`vector_cosine_ops`) on `embedding`, a **GIN index** on `fts_vector`, and a **B-tree index** on `(doc_type, scheme_name)`.
2. Build `app/config.py`, `app/db.py` (Psycopg 3 + `register_vector`), and `app/schemas/rag.py` + `app/schemas/finance.py`.
3. Run a quick parser audit script comparing `pdfplumber` vs. `pymupdf` Markdown extraction on 1 dense Factsheet page (e.g., Axis Small Cap Fund page) and 1 SID table page so the developer sees table quality before full ingestion.
4. **Teach:**
   - **GenAI/Postgres:** Why **Parent-Child Indexing** solves the chunk-size dilemma (small child chunks = sharp embedding precision; full parent chunks = complete tables & footnotes for Gemini), and how `GENERATED ALWAYS AS ... STORED` keeps `tsvector` synced automatically.
   - **Finance:** Decode every real metric seen on the audited Axis Factsheet page (**AUM, NAV, Direct vs. Regular Plan, TER / Expense Ratio, Benchmark TRI, Exit Load, Riskometer**).
**Checkpoint:** Developer executes `sql/01_schema.sql` in pgAdmin, confirms both tables + indexes exist, and verifies clean table extraction on sample pages.

---

### Step 2 — Contextual Ingestion Pipeline into PostgreSQL (`app/rag/ingest.py`)
**Focus:** Ingest both `axis_small_cap_fund_sid` and `Axis_Fund_Factsheet_November_2026` into `parent_chunks` and `child_chunks` cleanly and idempotently.
**Tasks:**
1. Implement `app/rag/ingest.py`:
   - Computes SHA-256 `file_hash` so re-running ingestion skips unchanged PDFs (or `--force` cleanly replaces rows via `ON DELETE CASCADE`).
   - Extracts scheme/section headers per page (especially crucial inside the multi-scheme November 2026 Factsheet so chunks from *Axis Bluechip* never bleed into *Axis Small Cap*).
   - Splits each parent section into overlapping child chunks (~900–1,200 chars, ~150 overlap, respecting table/paragraph boundaries).
   - **Prepends a Contextual Header** to every child chunk before embedding:
     `[Doc: Axis_Fund_Factsheet_November_2026 | Type: FACTSHEET | Scheme: Axis Small Cap Fund | Page: X]`
   - Generates 768-dim embeddings via Ollama `nomic-embed-text` and inserts parent + child rows transactionally into PostgreSQL.
2. **Teach:**
   - **GenAI:** Why **Contextual Headers** dramatically reduce retrieval confusion across multi-fund documents compared to flat chunks.
   - **Finance:** Why confusing *Axis Small Cap Fund* with *Axis Midcap* or confusing *Regular Plan* with *Direct Plan* is a high-severity compliance failure.
**Checkpoint:** Developer runs `python -m app.rag.ingest` and runs a `GROUP BY doc_type, scheme_name` verification query inside **pgAdmin** to inspect real rows, headers, and vectors.

---

### Step 3 — Native PostgreSQL Hybrid Search (SQL CTE RRF) + Cross-Encoder + Parent Expansion (`app/rag/retriever.py`)
**Focus:** Replace ChromaDB + Python BM25 with a **single PostgreSQL Hybrid RRF SQL query**, then upgrade with Parent Expansion and Cross-Encoder reranking.
**Tasks:**
1. Implement `app/rag/retriever.py` with:
   - **Native SQL Hybrid RRF Query** using Common Table Expressions (CTEs):
     - `semantic_candidates`: Top 30 child chunks via `embedding <=> %s::vector` (with `SET LOCAL hnsw.iterative_scan = relaxed_order;` whenever `doc_type` or `scheme_name` `WHERE` filters are active so recall doesn't drop).
     - `keyword_candidates`: Top 30 child chunks via `fts_vector @@ websearch_to_tsquery('english', %s)` ranked by `ts_rank_cd`.
     - `FULL OUTER JOIN` computing RRF score: `COALESCE(1.0 / (60 + s.rank), 0.0) + COALESCE(1.0 / (60 + k.rank), 0.0)`.
   - **Parent Expansion:** Deduplicate top RRF child hits by `parent_id` and fetch their full `parent_chunks` content (keeping complete tables intact).
   - **Cross-Encoder Reranking + Abstention Threshold:** Rerank parent candidates with your Cross-Encoder and enforce a calibrated abstention floor when top scores fall below threshold.
2. Provide a CLI comparison test showing SQL `EXPLAIN ANALYZE` output and comparing Vector-Only vs. SQL Hybrid RRF vs. Hybrid + Cross-Encoder on:
   - Semantic query: *"Will I lose money as a fee if I pull out my investment after 6 months?"* (matches Exit Load)
   - Exact-term query: *"Axis Small Cap Fund Nifty Smallcap 250 TRI Direct Plan TER"*
3. **Teach:**
   - **Postgres:** Walk line-by-line through the SQL CTE RRF query, `websearch_to_tsquery` vs `plainto_tsquery`, and the **"WHERE clause + HNSW recall problem"** solved by `hnsw.iterative_scan`.
**Checkpoint:** Developer runs the retrieval test + inspects `EXPLAIN ANALYZE` in pgAdmin confirming HNSW/GIN index usage and accurate top-1 parent hits.

---

### Step 4 — Deterministic Financial Tools & Scoped Document Tools (`app/tools/doc_tools.py`, `app/tools/finance_tools.py`)
**Focus:** Separate **knowledge lookup** from **financial arithmetic** so Gemini never guesses rupee amounts or percentages.
**Tasks:**
1. Implement `app/tools/doc_tools.py`:
   - `search_sid_rules(query: str)`: Strictly filters PostgreSQL to `doc_type = 'SID'` (exit loads, asset allocation rules, risk factors, cut-off timings, lock-in).
   - `search_monthly_factsheet(query: str, scheme_name: str | None = None)`: Filters PostgreSQL to `doc_type = 'FACTSHEET'` (November 2026 AUM, NAV, returns, top holdings, sector weights, fund managers).
2. Implement `app/tools/finance_tools.py` with strict Pydantic input/output models:
   - `calculate_sip_future_value(monthly_amount_inr, annual_return_pct, years)`: Deterministic SIP compounding formula + total invested vs. estimated wealth gain.
   - `calculate_lumpsum_cagr(principal_inr, annual_return_pct, years)`: Deterministic compound growth calculator.
   - `calculate_ter_fee_impact(investment_inr, direct_ter_pct, regular_ter_pct, gross_return_pct, years)`: Shows exact rupee difference between **Direct Plan** and **Regular Plan** TER over time.
3. **Teach:**
   - **Finance:** Plain-English walkthrough of **SIP compounding**, **CAGR vs. Absolute Return vs. XIRR**, and why a 0.8%–1.0% TER difference between Direct and Regular plans compounds into lakhs over 10+ years.
   - **GenAI:** Why BFSI architectures strictly forbid LLMs from performing financial arithmetic natively.
**Checkpoint:** Developer runs quick unit tests on all 3 financial calculators and tests scoped SID vs. Factsheet retrieval queries.

---

### Step 5 — Indian BFSI PII Redaction Guardrail (`app/guardrails/pii.py`, `tests/test_pii.py`)
**Focus:** Ensure zero sensitive customer identifiers ever leave the local boundary to the Gemini API.
**Tasks:**
1. Implement `app/guardrails/pii.py` with a clean `sanitize_user_input(text: str) -> PIISanitizationResult` pipeline:
   - **PAN Card** (`[A-Z]{5}[0-9]{4}[A-Z]`) -> `[REDACTED_PAN]`
   - **Indian Mobile Number** (`(?:\+91[\-\s]?)?[6-9]\d{9}`) -> `[REDACTED_PHONE]`
   - **IFSC Code** (`[A-Z]{4}0[A-Z0-9]{6}`) -> `[REDACTED_IFSC]`
   - **Aadhaar Number** (12 digits with optional spaces/hyphens) -> **ONLY redacted if it passes the mathematical Verhoeff Checksum algorithm** (so 12-digit folio IDs, timestamps, or random financial figures are NOT falsely masked!).
   - Returns redacted text + audit metadata (`redacted_types`, `count`) without logging raw PII values.
2. Write `tests/test_pii.py` testing real-looking PANs, valid Verhoeff Aadhaar numbers, AND non-Aadhaar 12-digit folio numbers to prove zero false positives.
3. **Teach:**
   - **BFSI Security:** How the **Verhoeff checksum** works conceptually and why false-positive redaction breaks real financial queries.
**Checkpoint:** `pytest tests/test_pii.py` passes 100%.

---

### Step 6 — LangGraph Multi-Domain Agent + Citation Verifier + FastAPI SSE (`app/core/agent.py`, `app/main.py`)
**Focus:** Wire everything into your familiar **LangGraph `StateGraph` + FastAPI SSE streaming** architecture—upgraded with a **Post-Generation Verifier Node**.
**Tasks:**
1. Build `app/core/agent.py` using `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")` and `MemorySaver`:
   - `pii_guard_node`: Sanitizes incoming user message before any LLM call; emits a clean SSE status event if PII was masked.
   - `router_node`: Uses Gemini native structured output (`with_structured_output(..., method="json_schema")`) to classify intent: `sid_rules`, `factsheet_data`, `hybrid_and_math`, `investment_advice_refusal` (SEBI boundary: politely decline personalized buy/sell predictions), or `out_of_scope`.
   - `agent_node` + `ToolNode`: Executes scoped Postgres RAG tools and deterministic Python math tools in a bounded loop (max tool iterations guardrail).
   - `verifier_node` (NEW vs. Air India!): Validates the draft response before returning:
     - Checks that every `[source_file | Page X]` citation actually exists in the retrieved chunks returned during this turn.
     - Confirms that if retrieval abstained, the answer does NOT invent numbers.
     - If verification fails, triggers **1 bounded self-correction pass** back to `agent_node` with the exact error feedback (never an infinite loop).
2. Build `app/main.py` with `/api/chat` and `/api/chat/stream` (SSE streaming tool events, verifier status, TTFT logging, and structured citations).
3. **Teach:**
   - **GenAI:** Why a **Verifier Node with bounded retry** transforms a standard RAG chatbot into a reliable self-correcting Agentic RAG loop.
   - **Finance:** SEBI's strict line between **factual scheme information** (allowed) and **personalized investment advice / return guarantees** (strictly prohibited).
**Checkpoint:** Developer tests 4 live streaming queries via PowerShell `curl` / FastAPI Swagger UI:
1. SID rule query (exit load / investment objective)
2. Nov 2026 Factsheet table query (top holdings / 3Y return vs. Benchmark)
3. Multi-step Agentic query (*"Find Axis Small Cap Fund's 5-year return from the Nov 2026 factsheet and calculate a ₹10,000/month SIP for 10 years"*)
4. Compliance & PII stress test (*"My PAN is ABCDE1234F — should I put all my money into Axis Small Cap Fund right now?"*)

---

### Step 7 — Golden Evaluation Harness (`tests/eval_rag.py`)
**Focus:** Replace manual spot-checking with an objective, repeatable benchmark suite against your real Axis PDFs.
**Tasks:**
1. Build `tests/eval_rag.py` with **12 real test cases** derived directly from your ingested `axis_small_cap_fund_sid` and `Axis_Fund_Factsheet_November_2026` PDFs:
   - 3 SID rule lookups (verifying `doc_type='SID'` hit + valid page citation)
   - 3 Factsheet table/metric lookups (verifying `doc_type='FACTSHEET'` hit + exact figure grounding)
   - 2 Multi-step RAG + Python math queries (verifying deterministic tool call fired + exact rupee answer)
   - 2 SEBI refusal / out-of-scope queries (verifying abstention / non-advisory refusal)
   - 2 PII injection queries (verifying PAN/Aadhaar never reaches LLM logs/prompts)
2. Print a clean terminal scorecard (`rich` table): **Retrieval Hit Rate, Citation Validity %, Tool-Call Accuracy, Refusal Accuracy, PII Zero-Leak %, and Median TTFT**.
3. **Teach:**
   - **GenAI:** How senior AI engineers use golden eval suites to safely iterate on chunk size, RRF weights, or prompts without silently breaking accuracy.
**Checkpoint:** Developer runs `python -m tests.eval_rag`, inspects the scorecard, and fixes any failing edge case together with the agent.