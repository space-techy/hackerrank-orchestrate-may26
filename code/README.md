# Support Ticket Triage Agent

A terminal-based support triage agent that processes tickets across three ecosystems — **HackerRank**, **Claude (Anthropic)**, and **Visa** — using RAG with hybrid search and LLM reasoning.

## Architecture

```
Ticket (CSV row or interactive input)
  -> Hybrid Search (ChromaDB vector + BM25 keyword -> RRF fusion)
  -> Sibling expansion (pull related chunks from same doc)
  -> LLM (Claude Sonnet 4.6 via OpenRouter)
  -> Structured JSON output
  -> output.csv or terminal display
```

### Components

| File | Purpose |
|------|---------|
| `ingest.py` | Parses 774 `.md` files from `data/` into 4644 heading-based chunks with metadata |
| `vector_store.py` | ChromaDB storage + OpenRouter embeddings (`text-embedding-3-large`) |
| `hybrid_search.py` | BM25 keyword search + RRF fusion + sibling document expansion |
| `agent.py` | LLM prompt engineering + JSON parsing + output validation |
| `main.py` | CSV batch pipeline (reads tickets CSV → runs agent → writes output CSV) |
| `terminal.py` | Interactive terminal mode (paste a ticket, see result live) |
| `test_retrieval.py` | Test harness for retrieval quality |

## Setup

### Prerequisites
- Python 3.10+
- OpenRouter API key

### Installation

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r code/requirements.txt

# 3. Set up environment variables
cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY

# 4. Build the vector store (one-time, requires API key)
python code/vector_store.py --build
```

## Usage

### Interactive Terminal Mode (Primary)

```bash
python code/terminal.py
```

This launches an interactive session where you can:
1. Enter a company name (HackerRank, Claude, Visa, or None)
2. Optionally provide a subject line
3. Paste the ticket issue text
4. Get instant triage: status, product area, response, justification, request type

Commands: `help`, `stats`, `clear`, `quit`

### Batch CSV Mode

```bash
# Process all 29 support tickets
python code/main.py

# Process sample tickets (for testing/validation)
python code/main.py --sample

# Process a custom CSV
python code/main.py --input path/to/tickets.csv
```

Output is written to `support_tickets/output.csv`.

### Test Retrieval Quality

```bash
python code/test_retrieval.py
```

## Design Decisions

1. **ChromaDB over pgvector** — 774 docs is tiny; ChromaDB = pip install + 10 lines. No server needed.
2. **Hybrid search (BM25 + vector + RRF)** — Vector catches semantic matches ("mock interview" → "AI Interviewer"), BM25 catches exact terms (order IDs, product names). RRF fuses by rank position.
3. **Heading-based chunking** — Docs have clean `##` structure. Each section = one self-contained answer, plus a summary chunk per doc for broad queries.
4. **Metadata filtering** — Filter by company before search for a huge accuracy boost.
5. **Few-shot examples in prompt** — Teach reasoning patterns, not rules. The LLM generalizes from examples better than from long rule lists.
6. **No hardcoded classification** — All classification logic lives in the LLM prompt. Easier to tune, more flexible.

## Output Schema

| Field | Values | Description |
|-------|--------|-------------|
| `status` | `replied`, `escalated` | Whether the agent answers directly or escalates |
| `product_area` | varies by company | The most relevant support category |
| `response` | free text | User-facing answer grounded in the support corpus |
| `justification` | free text | Concise explanation of the decision |
| `request_type` | `product_issue`, `feature_request`, `bug`, `invalid` | Best-fit request classification |

## Performance

On the sample tickets:
- **Status accuracy**: 100%
- **Request type accuracy**: 100%
- **Product area accuracy**: ~90%
