# Mutual Fund Intelligence & Agentic RAG Copilot

A local-first, SEBI-compliant **Mutual Fund Agentic RAG & BFSI Guardrails** platform built with **FastAPI**, **LangGraph**, **PostgreSQL + `pgvector`**, **Ollama**, **Gemini**, and a **Next.js** streaming UI.

It separates **regulatory rules** (Scheme Information Documents / SID) from **live monthly metrics** (Monthly Factsheets), prevents cross-scheme data bleed via **Parent-Child Contextual Chunking**, executes **deterministic financial arithmetic** in Python, redacts **Indian BFSI PII** before any LLM call, and verifies every citation before responding.

---

## Architecture Overview

```text
Next.js UI (SSE Client)
  │  POST /api/chat/stream
  ▼
FastAPI (app/main.py)
  │
  ▼
LangGraph StateGraph (app/core/agent.py)
  ├─ 1. pii_guard_node      ──► Redacts PAN, Aadhaar (Verhoeff), Mobile, IFSC pre-LLM
  ├─ 2. router_node         ──► Structured JSON-schema intent & scheme classification
  │     ├─ investment_advice_refusal / out_of_scope ──► refusal_node ──► END
  │     └─ sid_rules / factsheet_data / hybrid_and_math
  ├─ 3. agent_node ◄──────┐
  │     │                 │ (bounded tool loop)
  │     ▼                 │
  │  tools_node ──────────┘
  │     ├─ search_sid_rules / search_monthly_factsheet ──► PostgreSQL Hybrid RRF + Cross-Encoder
  │     └─ calculate_sip_future_value / lumpsum_cagr / ter_fee_impact ──► Deterministic Python
  └─ 4. verifier_node       ──► Validates [source_file | Page X] citations + groundedness
        ├─ Pass (or 1 retry used) ──► END
        └─ Fail                   ──► 1 bounded self-correction pass to agent_node
```

---

## Key Engineering Features

- **PostgreSQL + `pgvector` Hybrid Search (Single ACID Store):**
  - Replaces separate vector + BM25 stores with `parent_chunks` and `child_chunks` tables (`sql/01_schema.sql`).
  - **HNSW (`vector_cosine_ops`)** + **GIN (`tsvector GENERATED ALWAYS AS ... STORED`)** + **B-tree (`doc_type, scheme_name`)**.
  - Native SQL CTE **Reciprocal Rank Fusion (RRF)** using `SET LOCAL hnsw.iterative_scan = relaxed_order` for high-recall filtered vector queries.
- **Financial Document Engineering:**
  - Table-aware Markdown extraction (`pymupdf4llm`) keeping multi-column return tables intact.
  - **Parent-Child Indexing:** Child chunks (~1,000 chars) are scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` (512-token safe), then expanded to full parent pages for LLM synthesis.
  - **Contextual Headers** (`[Doc: ... | Type: ... | Scheme: ... | Page: X]`) embedded into every child chunk to prevent cross-scheme bleed.
- **Indian BFSI PII Redaction (`app/guardrails/pii.py`):**
  - Masks **PAN**, **IFSC**, **Indian Mobile (`+91`)**, and **Aadhaar** (validated with the **UIDAI Verhoeff $D_5$ checksum** so 12-digit folio IDs and rupee figures are never falsely redacted).
  - Runs strictly pre-LLM and overwrites raw messages in `MemorySaver` state.
- **Deterministic Financial Calculators (`app/tools/finance_tools.py`):**
  - Pydantic-validated Python tools for **SIP Future Value**, **Lumpsum CAGR**, and **Direct vs. Regular Plan TER Fee Drag**.
- **Self-Correcting Verifier & SEBI Boundary:**
  - Enforces non-advisory boundaries (`investment_advice_refusal`) and validates every `[source_file | Page X]` citation against retrieved tool outputs with at most 1 bounded retry.
- **Golden Evaluation Suite (`tests/eval_rag.py`):**
  - Automated benchmark measuring **Retrieval Hit Rate**, **Citation Validity %**, **Tool-Call Accuracy**, **Refusal Accuracy**, **PII Zero-Leak %**, and **Median Latency**.

---

## Project Structure

```text
.
├── sql/
│   └── 01_schema.sql           # pgvector extension, parent/child tables, HNSW + GIN indexes
├── app/
│   ├── config.py               # Pydantic Settings (.env loader)
│   ├── db.py                   # Psycopg 3 ConnectionPool + pgvector register_vector
│   ├── schemas/                # RAG & financial tool Pydantic schemas
│   ├── guardrails/pii.py       # Pre-LLM Indian PII redactor (Verhoeff Aadhaar, PAN, Phone, IFSC)
│   ├── rag/
│   │   ├── ingest.py           # Idempotent SHA-256 PDF parser + contextual chunker -> Postgres
│   │   └── retriever.py        # Native SQL Hybrid RRF + Cross-Encoder + Parent Expansion
│   ├── tools/
│   │   ├── doc_tools.py        # Scoped SID vs. Monthly Factsheet retrieval tools
│   │   └── finance_tools.py    # Deterministic SIP, Lumpsum CAGR, and TER drag calculators
│   ├── core/agent.py           # LangGraph StateGraph + Verifier node + MemorySaver
│   └── main.py                 # FastAPI (/health, /api/chat, /api/chat/stream SSE)
├── frontend/                   # Next.js (App Router, Tailwind CSS) streaming UI + telemetry
├── tests/
│   ├── test_pii.py             # Unit tests for PII masking & Verhoeff false-positive safety
│   └── eval_rag.py             # 12-case Golden Evaluation Harness
├── .env.example
└── requirements.txt
```

---

## Prerequisites

- **Python 3.12+** & [`uv`](https://github.com/astral-sh/uv)
- **Node.js 20+** (for the Next.js frontend)
- **PostgreSQL 15+** with the **`pgvector`** extension enabled
- **Ollama** running locally with `nomic-embed-text` pulled (`ollama pull nomic-embed-text`)
- **Gemini API Key** (`GOOGLE_API_KEY`)

---

## Setup & Quick Start

### 1. Database Setup (PostgreSQL + `pgvector`)
Create a PostgreSQL database (e.g., `mf_rag`), enable `vector`, and execute `sql/01_schema.sql`:

```sql
CREATE DATABASE mf_rag;
-- Connect to mf_rag, then run sql/01_schema.sql
```

### 2. Backend Environment & Ingestion
```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt

Copy-Item .env.example .env
# Update DATABASE_URL and GOOGLE_API_KEY in .env
```

Place your Scheme Information Document (`*sid*.pdf`) and Monthly Factsheet (`*factsheet*.pdf`) PDFs inside `data/`, then run ingestion:

```powershell
python -m app.rag.ingest
```

### 3. Start Backend & Frontend
Terminal 1 (FastAPI on port `8000`):
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

Terminal 2 (Next.js on port `3000`):
```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser.

---

## Testing & Evaluation

Run PII guardrail unit tests:
```powershell
pytest tests/test_pii.py -v
```

Run the retrieval benchmark & `EXPLAIN ANALYZE` check:
```powershell
python -m app.rag.retriever
```

Run the Golden Evaluation Harness:
```powershell
python -m tests.eval_rag
```
