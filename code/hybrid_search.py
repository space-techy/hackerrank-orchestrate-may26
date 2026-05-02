"""
Hybrid search module — combines vector search (ChromaDB) with BM25 keyword
search using Reciprocal Rank Fusion (RRF).
"""

import re
from rank_bm25 import BM25Okapi


# ── BM25 Index ───────────────────────────────────────────────────────

class BM25Index:
    """BM25 keyword search over chunks."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        # Tokenize: lowercase, split on non-alphanumeric, remove short tokens
        self.tokenized = [self._tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)

        # Build company index for filtering
        self._company_indices = {}
        for i, c in enumerate(chunks):
            company = c["company"].lower()
            if company not in self._company_indices:
                self._company_indices[company] = []
            self._company_indices[company].append(i)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple tokenization: lowercase, split on non-alphanumeric."""
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if len(t) > 1]

    def search(self, query: str, top_k: int = 20, company_filter: str = None) -> list[dict]:
        """
        Search using BM25. Returns list of {id, text, metadata, score, rank}.
        """
        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Apply company filter
        if company_filter:
            company = company_filter.lower()
            valid_indices = set(self._company_indices.get(company, []))
            for i in range(len(scores)):
                if i not in valid_indices:
                    scores[i] = 0.0

        # Get top-k by score
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for rank, idx in enumerate(ranked_indices):
            if scores[idx] <= 0:
                break
            chunk = self.chunks[idx]
            results.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": {
                    "company": chunk["company"],
                    "product_area": chunk["product_area"],
                    "title": chunk["title"],
                    "heading": chunk["heading"],
                    "source_file": chunk["source_file"],
                    "source_url": chunk.get("source_url", ""),
                },
                "score": float(scores[idx]),
                "rank": rank + 1,
            })

        return results


# ── Reciprocal Rank Fusion ───────────────────────────────────────────

def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = 60,
    top_k: int = 10,
) -> list[dict]:
    """
    Fuse multiple ranked result lists using RRF.
    Each result must have an "id" field.

    RRF score = sum over lists of: 1 / (k + rank)
    where k=60 is the standard constant.

    Returns top_k results sorted by fused score.
    """
    fused_scores = {}
    doc_data = {}

    for result_list in result_lists:
        for rank_idx, result in enumerate(result_list):
            doc_id = result["id"]
            rrf_score = 1.0 / (k + rank_idx + 1)
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + rrf_score

            # Keep the richest version of the doc data
            if doc_id not in doc_data:
                doc_data[doc_id] = result

    # Sort by fused score
    ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    results = []
    for doc_id, score in ranked:
        entry = doc_data[doc_id].copy()
        entry["rrf_score"] = score
        results.append(entry)

    return results


# ── Hybrid Search ────────────────────────────────────────────────────

def expand_with_siblings(results: list[dict], all_chunks: list[dict], max_siblings: int = 2) -> list[dict]:
    """
    Parent-document expansion: for each result, include sibling chunks
    from the same source file. This gives the LLM fuller context.

    Only adds siblings that aren't already in the results.
    """
    # Build a lookup: source_file -> list of chunks
    file_chunks = {}
    for chunk in all_chunks:
        sf = chunk["source_file"]
        if sf not in file_chunks:
            file_chunks[sf] = []
        file_chunks[sf].append(chunk)

    existing_ids = {r["id"] for r in results}
    expanded = list(results)  # start with original results

    for result in results:
        source_file = result.get("metadata", {}).get("source_file", "")
        if not source_file:
            continue

        siblings = file_chunks.get(source_file, [])
        added = 0
        for sib in siblings:
            if sib["id"] not in existing_ids and added < max_siblings:
                expanded.append({
                    "id": sib["id"],
                    "text": sib["text"],
                    "metadata": {
                        "company": sib["company"],
                        "product_area": sib["product_area"],
                        "title": sib["title"],
                        "heading": sib["heading"],
                        "source_file": sib["source_file"],
                        "source_url": sib.get("source_url", ""),
                    },
                    "rrf_score": 0.0,  # sibling, not directly matched
                })
                existing_ids.add(sib["id"])
                added += 1

    return expanded


def hybrid_search(
    query: str,
    bm25_index: BM25Index,
    chroma_collection,
    all_chunks: list[dict] = None,
    openrouter_client=None,
    company_filter: str = None,
    vector_top_k: int = 20,
    bm25_top_k: int = 20,
    final_top_k: int = 10,
    expand_siblings: bool = True,
) -> list[dict]:
    """
    Run hybrid search: vector (ChromaDB) + BM25, fused with RRF.
    Optionally expands results with sibling chunks from the same document.

    Returns top final_top_k results with rrf_score.
    """
    from vector_store import vector_search

    vector_results = vector_search(
        query=query,
        collection=chroma_collection,
        company_filter=company_filter,
        top_k=vector_top_k,
        client=openrouter_client,
    )

    bm25_results = bm25_index.search(
        query=query,
        top_k=bm25_top_k,
        company_filter=company_filter,
    )

    # Fuse with RRF
    fused = reciprocal_rank_fusion(
        [vector_results, bm25_results],
        top_k=final_top_k,
    )

    # Expand with sibling chunks for fuller context
    if expand_siblings and all_chunks:
        fused = expand_with_siblings(fused, all_chunks, max_siblings=2)

    return fused


# ── CLI test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import sys
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

    from ingest import ingest_all
    from vector_store import get_chroma_collection, get_openrouter_client

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    if "--test" in sys.argv:
        # Load chunks for BM25
        print("Loading chunks for BM25 index...")
        chunks = ingest_all(data_dir)

        print("Building BM25 index...")
        bm25_idx = BM25Index(chunks)

        # Load ChromaDB
        collection = get_chroma_collection()
        if collection.count() == 0:
            print("ERROR: Vector store is empty. Run 'python vector_store.py --build' first.")
            sys.exit(1)

        client = get_openrouter_client()

        # Test queries from sample tickets
        test_queries = [
            ("How long do tests stay active in HackerRank?", "hackerrank"),
            ("delete my conversation with private info in Claude", "claude"),
            ("lost or stolen Visa card India", "visa"),
            ("What is the name of the actor in Iron Man?", None),
            ("reinvite candidate and add extra time", "hackerrank"),
        ]

        for query, company in test_queries:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            print(f"Company filter: {company}")
            results = hybrid_search(
                query=query,
                bm25_index=bm25_idx,
                chroma_collection=collection,
                openrouter_client=client,
                company_filter=company,
                final_top_k=5,
            )
            print(f"\nTop {len(results)} results:")
            for r in results:
                print(f"  [{r['rrf_score']:.4f}] {r['metadata']['company']} / {r['metadata']['product_area']}")
                print(f"    Title: {r['metadata']['title'][:80]}")
    else:
        print("Usage: python hybrid_search.py --test")
