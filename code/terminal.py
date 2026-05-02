"""
Interactive terminal-based support triage agent.

Paste a support ticket, get a structured triage response with:
status, product_area, response, justification, request_type.

Usage:
    python code/terminal.py
"""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from ingest import ingest_all
from vector_store import get_chroma_collection, get_openrouter_client
from hybrid_search import BM25Index, hybrid_search
from agent import process_ticket, format_docs_for_prompt


# ── Config ───────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

VALID_COMPANIES = {"hackerrank", "claude", "visa", "none", ""}

BANNER = r"""
╔═══════════════════════════════════════════════════════════╗
║   Support Ticket Triage Agent — Interactive Terminal      ║
║                                                           ║
║   Companies: HackerRank | Claude | Visa                   ║
║   Type 'quit' or 'exit' to leave                          ║
║   Type 'help' for usage instructions                      ║
╚═══════════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
COMMANDS:
  help     — Show this help text
  quit     — Exit the terminal
  exit     — Exit the terminal
  clear    — Clear screen
  stats    — Show session statistics

HOW TO USE:
  1. Enter the company name (HackerRank, Claude, Visa, or None)
  2. Enter an optional subject line
  3. Paste or type the ticket issue text
  4. The agent will retrieve relevant docs and produce a triage response

EXAMPLE:
  Company: HackerRank
  Subject: Test access
  Issue: How long do tests stay active in the system?
"""


# ── Color helpers (ANSI) ────────────────────────────────────────────

def c_bold(s):    return f"\033[1m{s}\033[0m"
def c_green(s):   return f"\033[32m{s}\033[0m"
def c_red(s):     return f"\033[31m{s}\033[0m"
def c_yellow(s):  return f"\033[33m{s}\033[0m"
def c_cyan(s):    return f"\033[36m{s}\033[0m"
def c_dim(s):     return f"\033[90m{s}\033[0m"


# ── Normalize company ───────────────────────────────────────────────

def normalize_company(company: str) -> str:
    """Normalize company field for search filtering."""
    if not company or company.strip().lower() in ("none", ""):
        return None
    mapping = {
        "hackerrank": "hackerrank",
        "claude": "claude",
        "visa": "visa",
    }
    return mapping.get(company.strip().lower(), None)


# ── Display result ──────────────────────────────────────────────────

def display_result(result: dict, elapsed: float):
    """Pretty-print the agent's triage result."""
    status = result.get("status", "unknown")
    product_area = result.get("product_area", "")
    request_type = result.get("request_type", "")
    response = result.get("response", "")
    justification = result.get("justification", "")

    status_color = c_green if status == "replied" else c_red
    
    print()
    print("─" * 60)
    print(c_bold("  TRIAGE RESULT"))
    print("─" * 60)
    print(f"  {c_bold('Status:')}       {status_color(status.upper())}")
    print(f"  {c_bold('Request Type:')} {c_cyan(request_type)}")
    print(f"  {c_bold('Product Area:')} {c_yellow(product_area or '(none)')}")
    print()
    print(f"  {c_bold('Response:')}")
    # Wrap response text
    for line in response.split("\n"):
        print(f"    {line}")
    print()
    print(f"  {c_bold('Justification:')}")
    print(f"    {c_dim(justification)}")
    print("─" * 60)
    print(f"  {c_dim(f'Processed in {elapsed:.1f}s')}")
    print()


# ── Display retrieved docs ──────────────────────────────────────────

def display_docs(docs: list[dict]):
    """Show a brief summary of retrieved documents."""
    if not docs:
        print(f"  {c_dim('No relevant documents found.')}")
        return
    
    print(f"  {c_bold(f'Retrieved {len(docs)} document chunks:')}")
    for i, doc in enumerate(docs[:7]):  # Show top 7
        meta = doc.get("metadata", {})
        company = meta.get("company", "?").capitalize()
        area = meta.get("product_area", "?")
        title = meta.get("title", "untitled")
        score = doc.get("rrf_score", 0.0)
        print(f"    {c_dim(f'[{i+1}]')} {company}/{area} — {title[:50]} {c_dim(f'(rrf={score:.4f})')}")
    print()


# ── Main interactive loop ───────────────────────────────────────────

def main():
    print(BANNER)

    # Load everything
    print(c_cyan("Loading knowledge base..."))
    start = time.time()
    
    chunks = ingest_all(DATA_DIR)
    print(f"  Ingested {len(chunks)} document chunks")
    
    bm25_index = BM25Index(chunks)
    print(f"  BM25 index built")
    
    collection = get_chroma_collection()
    if collection.count() == 0:
        print(c_red("ERROR: Vector store is empty. Run 'python code/vector_store.py --build' first."))
        sys.exit(1)
    print(f"  Vector store loaded: {collection.count()} chunks")
    
    client = get_openrouter_client()
    print(f"  OpenRouter client ready")

    load_time = time.time() - start
    print(c_green(f"\nReady! ({load_time:.1f}s load time)\n"))

    # Session stats
    session_stats = {"total": 0, "replied": 0, "escalated": 0}

    while True:
        try:
            # Get company
            print(c_bold("═" * 60))
            company_input = input(f"{c_bold('Company')} (HackerRank/Claude/Visa/None): ").strip()
            
            if company_input.lower() in ("quit", "exit"):
                break
            if company_input.lower() == "help":
                print(HELP_TEXT)
                continue
            if company_input.lower() == "clear":
                os.system("cls" if os.name == "nt" else "clear")
                print(BANNER)
                continue
            if company_input.lower() == "stats":
                print(f"\n  Session: {session_stats['total']} tickets processed")
                print(f"  Replied: {session_stats['replied']} | Escalated: {session_stats['escalated']}\n")
                continue

            # Get subject (optional)
            subject = input(f"{c_bold('Subject')} (optional, press Enter to skip): ").strip()

            # Get issue (multi-line)
            print(f"{c_bold('Issue')} (paste ticket text, then press Enter twice to submit):")
            lines = []
            empty_count = 0
            while True:
                line = input()
                if line == "":
                    empty_count += 1
                    if empty_count >= 2:
                        break
                    lines.append("")
                else:
                    empty_count = 0
                    lines.append(line)
            
            issue = "\n".join(lines).strip()
            if not issue:
                print(c_yellow("No issue text provided. Skipping.\n"))
                continue

            company_filter = normalize_company(company_input)

            # Phase 1: Retrieve docs
            print(f"\n{c_cyan('Searching knowledge base...')}")
            t0 = time.time()
            
            try:
                docs = hybrid_search(
                    query=issue,
                    bm25_index=bm25_index,
                    chroma_collection=collection,
                    all_chunks=chunks,
                    openrouter_client=client,
                    company_filter=company_filter,
                    vector_top_k=20,
                    bm25_top_k=20,
                    final_top_k=5,
                    expand_siblings=True,
                )
            except Exception as e:
                print(c_red(f"Retrieval error: {e}"))
                docs = []

            display_docs(docs)

            # Phase 2: LLM triage
            print(c_cyan("Running triage agent..."))
            
            try:
                result = process_ticket(
                    issue=issue,
                    subject=subject,
                    company=company_input if company_input.lower() != "none" else "",
                    retrieved_docs=docs,
                    client=client,
                )
            except Exception as e:
                print(c_red(f"LLM error: {e}"))
                result = {
                    "status": "escalated",
                    "product_area": "",
                    "response": f"Unable to process automatically. Error: {str(e)[:100]}",
                    "justification": "LLM processing error.",
                    "request_type": "product_issue",
                }

            elapsed = time.time() - t0
            display_result(result, elapsed)

            # Update stats
            session_stats["total"] += 1
            session_stats[result.get("status", "escalated")] = \
                session_stats.get(result.get("status", "escalated"), 0) + 1

            # Show JSON option
            show_json = input(f"  {c_dim('Show raw JSON? (y/N): ')}").strip().lower()
            if show_json == "y":
                print(json.dumps(result, indent=2))
                print()

        except KeyboardInterrupt:
            print(f"\n\n{c_yellow('Interrupted.')}")
            break
        except EOFError:
            break

    # Exit summary
    print(f"\n{c_bold('Session Summary:')}")
    print(f"  Tickets processed: {session_stats['total']}")
    print(f"  Replied: {session_stats['replied']} | Escalated: {session_stats['escalated']}")
    print(c_green("\nGoodbye!\n"))


if __name__ == "__main__":
    main()
