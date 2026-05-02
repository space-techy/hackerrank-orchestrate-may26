"""
Quick test script for retrieval — tests BM25 independently (no API needed),
and hybrid search if vector store is built.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from ingest import ingest_all
from hybrid_search import BM25Index

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Sample queries from sample_support_tickets.csv with expected product areas
TEST_CASES = [
    {
        "query": "I notice that people I assigned the test in October of 2025 have not received new tests. How long do the tests stay active in the system.",
        "company": "hackerrank",
        "expected_area": "screen",
        "expected_keywords": ["test", "active", "expir"],
    },
    {
        "query": "Many default versions of roles, front end developer for react, angular, vue.js. When to create a new test versus create a variant?",
        "company": "hackerrank",
        "expected_area": "screen",
        "expected_keywords": ["variant"],
    },
    {
        "query": "candidate requires extra time, assessment is 105 minutes, need extra 50% time, how to reinvite",
        "company": "hackerrank",
        "expected_area": "screen",
        "expected_keywords": ["time", "accommodation", "reinvit"],
    },
    {
        "query": "signed up using google login on hackerrank community, no separate password, please delete my account",
        "company": "hackerrank",
        "expected_area": "community",
        "expected_keywords": ["delete", "account"],
    },
    {
        "query": "One of my claude conversations has some private info, forgot to make temporary chat, can I delete it?",
        "company": "claude",
        "expected_area": "conversation_management",
        "expected_keywords": ["delete", "conversation"],
    },
    {
        "query": "I bought Visa Traveller's Cheques from Citicorp and they were stolen in Lisbon",
        "company": "visa",
        "expected_area": "support",
        "expected_keywords": ["cheque", "stolen", "travel"],
    },
    {
        "query": "Where can I report a lost or stolen Visa card from India?",
        "company": "visa",
        "expected_area": "support",
        "expected_keywords": ["lost", "stolen", "card"],
    },
]


def test_bm25():
    print("=" * 60)
    print("BM25 RETRIEVAL TEST (no API key needed)")
    print("=" * 60)

    print("\nLoading and chunking data...")
    chunks = ingest_all(DATA_DIR)

    print("Building BM25 index...")
    bm25 = BM25Index(chunks)
    print(f"Index built with {len(chunks)} chunks\n")

    passed = 0
    total = len(TEST_CASES)

    for tc in TEST_CASES:
        results = bm25.search(tc["query"], top_k=5, company_filter=tc["company"])

        print(f"Query: {tc['query'][:80]}...")
        print(f"  Company: {tc['company']}, Expected area: {tc['expected_area']}")

        if not results:
            print("  NO RESULTS!")
            continue

        top = results[0]
        area_match = tc["expected_area"] in top["metadata"]["product_area"]

        # Check if any expected keyword appears in top result
        top_text_lower = top["text"].lower()
        keyword_match = any(kw in top_text_lower for kw in tc["expected_keywords"])

        status = "PASS" if (area_match or keyword_match) else "FAIL"
        if status == "PASS":
            passed += 1

        print(f"  [{status}] Top result: {top['metadata']['company']}/{top['metadata']['product_area']}")
        print(f"    Title: {top['metadata']['title'][:80]}")
        print(f"    Score: {top['score']:.2f}")
        print()

    print(f"\nBM25 Results: {passed}/{total} passed")
    return chunks, bm25


def test_hybrid(chunks, bm25):
    """Test hybrid search — requires vector store to be built."""
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

        from vector_store import get_chroma_collection, get_openrouter_client
        from hybrid_search import hybrid_search

        collection = get_chroma_collection()
        if collection.count() == 0:
            print("\nVector store is empty. Run 'python vector_store.py --build' first.")
            print("Skipping hybrid search test.")
            return

        client = get_openrouter_client()

        print("\n" + "=" * 60)
        print("HYBRID SEARCH TEST (vector + BM25 + RRF)")
        print("=" * 60 + "\n")

        passed = 0
        for tc in TEST_CASES:
            results = hybrid_search(
                query=tc["query"],
                bm25_index=bm25,
                chroma_collection=collection,
                all_chunks=chunks,
                openrouter_client=client,
                company_filter=tc["company"],
                final_top_k=5,
            )

            print(f"Query: {tc['query'][:80]}...")

            if not results:
                print("  NO RESULTS!\n")
                continue

            top = results[0]
            area_match = tc["expected_area"] in top["metadata"]["product_area"]
            top_text_lower = top["text"].lower()
            keyword_match = any(kw in top_text_lower for kw in tc["expected_keywords"])

            status = "PASS" if (area_match or keyword_match) else "FAIL"
            if status == "PASS":
                passed += 1

            print(f"  [{status}] Top: {top['metadata']['company']}/{top['metadata']['product_area']}")
            print(f"    Title: {top['metadata']['title'][:80]}")
            print(f"    RRF Score: {top['rrf_score']:.4f}")
            print()

        print(f"Hybrid Results: {passed}/{len(TEST_CASES)} passed")

    except Exception as e:
        print(f"\nSkipping hybrid test: {e}")


if __name__ == "__main__":
    chunks, bm25 = test_bm25()
    test_hybrid(chunks, bm25)
