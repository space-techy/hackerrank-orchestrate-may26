"""
Main pipeline — reads support tickets CSV, runs each through
retrieval + LLM agent, writes output CSV.

Usage:
    python code/main.py                          # Process support_tickets.csv
    python code/main.py --sample                 # Process sample_support_tickets.csv (for testing)
    python code/main.py --input path/to/file.csv # Process custom CSV
"""

import os
import sys
import csv
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from ingest import ingest_all
from vector_store import get_chroma_collection, get_openrouter_client
from hybrid_search import BM25Index, hybrid_search
from agent import process_ticket


# ── Config ───────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TICKETS_DIR = os.path.join(os.path.dirname(__file__), "..", "support_tickets")
DEFAULT_INPUT = os.path.join(TICKETS_DIR, "support_tickets.csv")
SAMPLE_INPUT = os.path.join(TICKETS_DIR, "sample_support_tickets.csv")
OUTPUT_FILE = os.path.join(TICKETS_DIR, "output.csv")


# ── Normalize company name for filtering ─────────────────────────────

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


# ── Main pipeline ────────────────────────────────────────────────────

def run_pipeline(input_csv: str, output_csv: str):
    """Run the full pipeline: read CSV -> retrieve -> LLM -> write CSV."""

    # Step 1: Load data and build indices
    print("=" * 60)
    print("LOADING DATA AND BUILDING INDICES")
    print("=" * 60)

    print("\nIngesting documents...")
    chunks = ingest_all(DATA_DIR)

    print("Building BM25 index...")
    bm25_index = BM25Index(chunks)

    print("Loading vector store...")
    collection = get_chroma_collection()
    if collection.count() == 0:
        print("ERROR: Vector store is empty. Run 'python code/vector_store.py --build' first.")
        sys.exit(1)
    print(f"Vector store loaded: {collection.count()} chunks")

    client = get_openrouter_client()

    # Step 2: Read input CSV
    print(f"\nReading tickets from: {input_csv}")
    tickets = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append(row)
    print(f"Loaded {len(tickets)} tickets")

    # Step 3: Process each ticket
    print("\n" + "=" * 60)
    print("PROCESSING TICKETS")
    print("=" * 60)

    results = []
    for i, ticket in enumerate(tickets):
        issue = ticket.get("Issue", "").strip()
        subject = ticket.get("Subject", "").strip()
        company_raw = ticket.get("Company", "").strip()
        company_filter = normalize_company(company_raw)

        print(f"\n[{i+1}/{len(tickets)}] {issue[:80]}...")
        print(f"  Company: {company_raw} (filter: {company_filter})")

        # Phase 1: Retrieve relevant docs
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
            print(f"  Retrieval error: {e}")
            docs = []

        print(f"  Retrieved {len(docs)} doc chunks")

        # Phase 2: LLM classification + response
        try:
            result = process_ticket(
                issue=issue,
                subject=subject,
                company=company_raw,
                retrieved_docs=docs,
                client=client,
            )
        except Exception as e:
            print(f"  LLM error: {e}")
            result = {
                "status": "escalated",
                "product_area": "general",
                "response": "Unable to process automatically. Escalating to human support.",
                "justification": f"LLM processing error: {str(e)[:100]}",
                "request_type": "product_issue",
            }

        print(f"  -> {result['status']} | {result['request_type']} | {result['product_area']}")

        results.append({
            "Issue": issue,
            "Subject": subject,
            "Company": company_raw,
            "Response": result["response"],
            "Product Area": result["product_area"],
            "Status": result["status"].capitalize(),
            "Request Type": result["request_type"],
        })

        # Small delay to avoid rate limiting
        time.sleep(0.5)

    # Step 4: Write output CSV
    print(f"\n{'=' * 60}")
    print(f"WRITING OUTPUT: {output_csv}")
    print(f"{'=' * 60}")

    fieldnames = ["Issue", "Subject", "Company", "Response", "Product Area", "Status", "Request Type"]
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nDone! {len(results)} tickets processed -> {output_csv}")

    # Print summary
    statuses = {}
    types = {}
    for r in results:
        statuses[r["Status"]] = statuses.get(r["Status"], 0) + 1
        types[r["Request Type"]] = types.get(r["Request Type"], 0) + 1

    print(f"\nStatus breakdown: {dict(statuses)}")
    print(f"Request type breakdown: {dict(types)}")

    return results


# ── Compare with expected output (for sample testing) ────────────────

def compare_with_sample(output_csv: str, sample_csv: str):
    """Compare our output with the expected sample output."""
    print(f"\n{'=' * 60}")
    print("COMPARING WITH EXPECTED OUTPUT")
    print(f"{'=' * 60}")

    with open(output_csv, "r", encoding="utf-8") as f:
        our_results = list(csv.DictReader(f))

    with open(sample_csv, "r", encoding="utf-8") as f:
        expected = list(csv.DictReader(f))

    if len(our_results) != len(expected):
        print(f"WARNING: Row count mismatch ({len(our_results)} vs {len(expected)})")

    matches = {"Status": 0, "Request Type": 0, "Product Area": 0}
    total = min(len(our_results), len(expected))

    for i in range(total):
        ours = our_results[i]
        exp = expected[i]

        for field in matches:
            our_val = ours.get(field, "").strip().lower()
            exp_val = exp.get(field, "").strip().lower()
            if our_val == exp_val:
                matches[field] += 1
            else:
                print(f"\n  Row {i+1} [{field}] MISMATCH:")
                print(f"    Expected: {exp_val}")
                print(f"    Got:      {our_val}")
                print(f"    Issue: {ours.get('Issue', '')[:60]}...")

    print(f"\nAccuracy:")
    for field, count in matches.items():
        pct = count / total * 100 if total > 0 else 0
        print(f"  {field}: {count}/{total} ({pct:.0f}%)")


# ── CLI ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if "--sample" in sys.argv:
        input_csv = SAMPLE_INPUT
        output_csv = os.path.join(TICKETS_DIR, "sample_output.csv")
        print("Running on SAMPLE tickets (for testing)")
    elif "--input" in sys.argv:
        idx = sys.argv.index("--input")
        input_csv = sys.argv[idx + 1]
        output_csv = OUTPUT_FILE
    else:
        input_csv = DEFAULT_INPUT
        output_csv = OUTPUT_FILE
        print("Running on FULL support tickets")

    results = run_pipeline(input_csv, output_csv)

    if "--sample" in sys.argv:
        compare_with_sample(output_csv, SAMPLE_INPUT)
