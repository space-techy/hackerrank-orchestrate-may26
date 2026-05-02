# HackerRank Orchestrate — Build Plan

## What We're Building
A support ticket triage agent that processes tickets for 3 companies (HackerRank, Claude, Visa) using RAG with hybrid search. The agent reads `support_tickets/support_tickets.csv` (29 tickets) and produces `support_tickets/output.csv` with: status, product_area, response, justification, request_type.

## Context for Any AI Tool Picking This Up
- **Onboarding is DONE** — user agreed to hackathon rules, logged in `%USERPROFILE%\hackerrank_orchestrate\log.txt`
- **API Provider**: OpenRouter (OpenAI-compatible API). Base URL: `https://openrouter.ai/api/v1`. Set `OPENROUTER_API_KEY` in `.env`
- **Language**: Python
- **Vector DB**: ChromaDB (local, persistent at `chroma_db/`)
- **Embedding model**: `openai/text-embedding-3-large` via OpenRouter (already built, 4644 chunks)
- **LLM**: `anthropic/claude-sonnet-4-6` via OpenRouter
- **Deadline**: May 2, 2026, 11:00 AM IST

## Current Status
- Phase 1 (Retrieval): DONE — 7/7 correct docs in top-5
- Phase 2 (LLM Agent): DONE — 100% status, 100% request_type, 90% product_area on sample
- Phase 3 (Pipeline): DONE — output.csv generated for all 29 tickets
- Phase 4 (Polish): IN PROGRESS

## Architecture
```
Ticket (CSV row)
  -> Hybrid Search (ChromaDB vector + BM25 keyword -> RRF fusion)
  -> Sibling expansion (pull related chunks from same doc)
  -> LLM (Claude Sonnet 4.6 via OpenRouter)
  -> Structured JSON output
  -> output.csv
```

## Key Design Decisions (and WHY)
1. **ChromaDB over pgvector** — 774 docs is tiny, ChromaDB = pip install + 10 lines. No server needed.
2. **Hybrid search (BM25 + vector + RRF)** — Vector catches semantic matches ("mock interview" = "AI Interviewer"), BM25 catches exact terms (order IDs, product names). RRF fuses by rank position.
3. **Heading-based chunking** — Docs have clean ## structure. Each section = one self-contained answer. Summary chunk per doc for broad queries.
4. **Metadata filtering** — Filter by company before search. Huge accuracy boost.
5. **Few-shot examples in prompt** — Teach reasoning pattern, not rules. LLM generalizes from examples better than from rule-soup.
6. **Product area from docs + user input** — LLM reasons from doc file paths and user's own words. No hardcoded mappings.
7. **No hardcoded classification rules** — All classification logic lives in the LLM prompt. Easier to tune, more flexible.

## Critical Prompt Design Decisions (learned from testing)

### Tone & Style
- **Direct and factual.** Not a friendly customer service rep. A triage system.
- **No filler language.** No "Thank you for reaching out", no "I understand this can be frustrating."
- **No markdown** in responses. Plain text only.
- **Respond in the user's language.** French ticket -> French response.

### Escalation Policy (strict — only when truly needed)
ESCALATE only for:
- Live system outages / critical bugs affecting all users
- Actions that literally require human authority (process refund, access billing system)
- Fraud / security incidents
- Identity theft

DO NOT ESCALATE for:
- User is upset or demanding — still reply with facts from docs
- User asks for something impossible (change score, contact recruiter) — reply saying it's not possible
- User asks for info that IS in the docs — reply with the info, even if the topic is sensitive
- Vague tickets — ask for more info, don't escalate

### Product Area Rules
- Derived from docs metadata + user's explicit mentions in ticket text
- Empty ("") only when: escalated with no relevant docs, OR truly invalid/off-topic
- The doc's file path is the strongest signal (e.g., `visa/support/consumer/travelers-cheques.md` -> travel_support)

### Response Rules
- Only cite info from the provided docs. Never fabricate.
- If the user asks for something HackerRank/Claude/Visa cannot do: say so directly. Don't escalate out of sympathy.
- If the ticket is too vague: say you need more information. Don't guess.
- Keep responses concise (2-5 sentences). No padding.

## Commands
```bash
# Install deps
pip install -r code/requirements.txt

# Build vector store (one-time, needs OPENROUTER_API_KEY in .env)
python code/vector_store.py --build

# Run on full tickets
python code/main.py

# Run on sample tickets (for testing)
python code/main.py --sample

# Test retrieval only (no LLM)
python code/test_retrieval.py

# Interactive terminal mode (TODO)
python code/terminal.py
```

## File Structure
```
code/
  ingest.py          # Parse 774 .md files -> 4644 chunks with metadata
  vector_store.py    # ChromaDB storage + OpenRouter embeddings
  hybrid_search.py   # BM25 + RRF fusion + sibling expansion
  agent.py           # LLM prompt + JSON parsing
  main.py            # CSV pipeline (reads tickets, runs agent, writes output)
  test_retrieval.py  # Test harness for retrieval quality
  terminal.py        # Interactive terminal mode (TODO)
  requirements.txt   # Python dependencies
  README.md          # How to run (TODO)
```

## Remaining Work
- [x] Fix prompt: reduce over-escalation, direct tone, no markdown, same-language responses
- [x] Interactive terminal mode (paste a ticket, see result live)
- [x] README.md in code/
- [ ] Final test run on full tickets
- [ ] Review output.csv quality
