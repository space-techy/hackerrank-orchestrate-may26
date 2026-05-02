"""
Vector store module — embeds chunks via OpenRouter and stores them in ChromaDB.
Supports metadata filtering (by company) and similarity search.
"""

import os
import json
import hashlib
from pathlib import Path
from openai import OpenAI
import chromadb
from chromadb.config import Settings

# ── Config ───────────────────────────────────────────────────────────

EMBED_MODEL = "openai/text-embedding-3-large"
EMBED_BATCH_SIZE = 100  # OpenRouter/OpenAI limit per request
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
COLLECTION_NAME = "support_docs"


def get_openrouter_client() -> OpenAI:
    """Create OpenAI-compatible client pointing to OpenRouter."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set. Add it to .env file.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


# ── Embedding ────────────────────────────────────────────────────────

MAX_CHARS_PER_CHUNK = 6000  # ~1500 tokens, well within 8192 token limit
EMBED_DIMENSION = 3072 if "large" in EMBED_MODEL else 1536


def truncate_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> str:
    """Truncate text to fit within embedding model's token limit."""
    return text[:max_chars] if len(text) > max_chars else text


def embed_texts(texts: list[str], client: OpenAI = None) -> list[list[float]]:
    """Generate embeddings for a list of texts via OpenRouter, with retry."""
    if client is None:
        client = get_openrouter_client()

    texts = [truncate_text(t) for t in texts]

    all_embeddings = []
    total_batches = (len(texts) - 1) // EMBED_BATCH_SIZE + 1
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        try:
            response = client.embeddings.create(
                model=EMBED_MODEL,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"  Batch {i // EMBED_BATCH_SIZE + 1} failed ({e}), retrying individually...")
            for j, text in enumerate(batch):
                try:
                    resp = client.embeddings.create(model=EMBED_MODEL, input=[text[:3000]])
                    all_embeddings.append(resp.data[0].embedding)
                except Exception:
                    print(f"    Chunk {i+j} failed, using zero vector")
                    all_embeddings.append([0.0] * EMBED_DIMENSION)
        print(f"  Embedded batch {i // EMBED_BATCH_SIZE + 1}/{total_batches}")

    return all_embeddings


# ── ChromaDB setup ───────────────────────────────────────────────────

def get_chroma_collection(reset: bool = False) -> chromadb.Collection:
    """Get or create the ChromaDB collection."""
    chroma_path = os.path.abspath(CHROMA_DIR)
    os.makedirs(chroma_path, exist_ok=True)

    client = chromadb.PersistentClient(path=chroma_path)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"Deleted existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ── Build the vector store ───────────────────────────────────────────

def build_vector_store(chunks: list[dict], reset: bool = True) -> chromadb.Collection:
    """
    Embed all chunks and store them in ChromaDB.

    Each chunk has: id, text, heading, company, product_area, title, source_file, source_url
    """
    collection = get_chroma_collection(reset=reset)

    if collection.count() > 0 and not reset:
        print(f"Collection already has {collection.count()} items. Skipping build.")
        return collection

    print(f"Building vector store with {len(chunks)} chunks...")

    client = get_openrouter_client()
    texts = [c["text"] for c in chunks]

    print("Generating embeddings...")
    embeddings = embed_texts(texts, client)

    # Prepare ChromaDB data
    ids = [c["id"] for c in chunks]
    metadatas = [
        {
            "company": c["company"],
            "product_area": c["product_area"],
            "title": c["title"][:500],  # ChromaDB metadata size limit
            "heading": c["heading"][:200],
            "source_file": c["source_file"],
            "source_url": c["source_url"][:500],
        }
        for c in chunks
    ]
    documents = texts

    # ChromaDB has a batch limit, add in chunks of 5000
    CHROMA_BATCH = 5000
    for i in range(0, len(ids), CHROMA_BATCH):
        end = min(i + CHROMA_BATCH, len(ids))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
            documents=documents[i:end],
        )
        print(f"  Added {end}/{len(ids)} to ChromaDB")

    print(f"Vector store built: {collection.count()} chunks stored")
    return collection


# ── Search ───────────────────────────────────────────────────────────

def vector_search(
    query: str,
    collection: chromadb.Collection,
    company_filter: str = None,
    top_k: int = 20,
    client: OpenAI = None,
) -> list[dict]:
    """
    Search the vector store for chunks similar to the query.
    Optionally filter by company.

    Returns list of {id, text, metadata, distance}
    """
    if client is None:
        client = get_openrouter_client()

    # Embed the query
    response = client.embeddings.create(model=EMBED_MODEL, input=[query])
    query_embedding = response.data[0].embedding

    # Build where filter
    where_filter = None
    if company_filter:
        where_filter = {"company": company_filter.lower()}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    # Flatten results
    output = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            output.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
    return output


# ── CLI test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

    from ingest import ingest_all
    import sys

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    if "--build" in sys.argv:
        chunks = ingest_all(data_dir)
        build_vector_store(chunks, reset=True)
    elif "--search" in sys.argv:
        query = " ".join(sys.argv[sys.argv.index("--search") + 1 :])
        collection = get_chroma_collection()
        print(f"\nSearching for: '{query}'")
        print(f"Collection size: {collection.count()}")

        results = vector_search(query, collection)
        print(f"\nTop {len(results)} results:")
        for r in results[:5]:
            print(f"\n  [{r['distance']:.4f}] {r['metadata']['company']} / {r['metadata']['product_area']}")
            print(f"  Title: {r['metadata']['title'][:80]}")
            print(f"  Text: {r['text'][:150]}...")
    else:
        print("Usage:")
        print("  python vector_store.py --build          # Build the vector store")
        print('  python vector_store.py --search "query"  # Search the store')
