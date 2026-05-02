"""
Data ingestion module — parses all markdown files from data/ directory,
extracts YAML frontmatter and content, chunks by heading sections,
and returns structured chunks with metadata.
"""

import os
import re
import yaml
from pathlib import Path
from typing import Optional


# ── Frontmatter parsing ──────────────────────────────────────────────

def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and body from a markdown file."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", text, re.DOTALL)
    if match:
        try:
            meta = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError:
            meta = {}
        body = match.group(2)
    else:
        meta = {}
        body = text
    return meta, body


# ── Company detection from file path ─────────────────────────────────

def detect_company(filepath: str) -> str:
    """Detect company from the file path (data/hackerrank/... → hackerrank)."""
    parts = Path(filepath).parts
    for i, part in enumerate(parts):
        if part == "data" and i + 1 < len(parts):
            return parts[i + 1].lower()
    return "unknown"


def detect_product_area(filepath: str, meta: dict) -> str:
    """
    Extract product area from breadcrumbs (HackerRank/Claude) or
    folder structure (Visa).
    """
    breadcrumbs = meta.get("breadcrumbs", [])
    if breadcrumbs:
        return breadcrumbs[0].lower().replace(" ", "_")

    # Fall back to folder structure
    parts = Path(filepath).parts
    data_idx = None
    for i, part in enumerate(parts):
        if part == "data":
            data_idx = i
            break
    if data_idx is not None and data_idx + 2 < len(parts):
        return parts[data_idx + 2].lower().replace(" ", "_")
    return "general"


# ── Heading-based chunking ───────────────────────────────────────────

def chunk_by_headings(body: str, min_chunk_length: int = 100) -> list[dict]:
    """
    Split markdown body into chunks at ## (h2) boundaries.
    ### (h3) sections stay within their parent ## chunk.
    Small chunks get merged into the previous one.
    """
    # Split on ## headings (h2) — keep h3 within the parent h2
    heading_pattern = re.compile(r"^(#{1,2})\s+(.+)$", re.MULTILINE)

    chunks = []
    last_pos = 0
    last_heading = ""
    last_level = 0

    for match in heading_pattern.finditer(body):
        level = len(match.group(1))
        heading_text = match.group(2).strip()

        if last_pos > 0 or match.start() > 0:
            content = body[last_pos : match.start()].strip()
            if content:
                chunks.append({
                    "heading": last_heading,
                    "content": content,
                    "level": last_level,
                })
        last_pos = match.start()
        last_heading = heading_text
        last_level = level

    remaining = body[last_pos:].strip()
    if remaining:
        chunks.append({
            "heading": last_heading,
            "content": remaining,
            "level": last_level,
        })

    # Merge tiny chunks into previous
    merged = []
    for chunk in chunks:
        content_len = len(chunk["content"])
        if merged and content_len < min_chunk_length:
            merged[-1]["content"] += "\n\n" + chunk["content"]
        else:
            merged.append(chunk)

    # Remove the level key before returning
    for chunk in merged:
        chunk.pop("level", None)

    return merged if merged else [{"heading": "", "content": body.strip()}]


# ── Clean content ────────────────────────────────────────────────────

def clean_content(text: str) -> str:
    """Remove image markdown links and excessive whitespace."""
    # Remove image links ![...](...) — they're just asset URLs
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove the "Last updated" line that appears at top of most docs
    text = re.sub(r"_Last updated:.*?_\n*", "", text)
    text = re.sub(r"_Last modified:.*?_\n*", "", text)
    return text.strip()


# ── Skip index files ─────────────────────────────────────────────────

def is_index_file(filepath: str, content: str) -> bool:
    """Index files are just tables of contents — skip them."""
    filename = os.path.basename(filepath)
    if filename == "index.md":
        return True
    # Also skip if it's basically just a list of links
    lines = content.strip().split("\n")
    link_lines = sum(1 for l in lines if l.strip().startswith("- ["))
    if len(lines) > 3 and link_lines / len(lines) > 0.7:
        return True
    return False


# ── Main ingestion function ──────────────────────────────────────────

def ingest_all(data_dir: str) -> list[dict]:
    """
    Parse all .md files in data_dir, chunk them, return list of:
    {
        "id": str,           # unique chunk id
        "text": str,         # chunk content (for embedding)
        "heading": str,      # section heading
        "company": str,      # hackerrank | claude | visa
        "product_area": str, # from breadcrumbs or folder
        "title": str,        # article title from frontmatter
        "source_file": str,  # relative file path
        "source_url": str,   # original support article URL
    }
    """
    data_path = Path(data_dir)
    all_chunks = []
    skipped = 0
    files_processed = 0

    for md_file in sorted(data_path.rglob("*.md")):
        filepath = str(md_file)
        rel_path = str(md_file.relative_to(data_path))

        try:
            raw = md_file.read_text(encoding="utf-8")
        except Exception:
            continue

        if is_index_file(filepath, raw):
            skipped += 1
            continue

        meta, body = parse_frontmatter(raw)
        body = clean_content(body)

        if len(body.strip()) < 30:
            skipped += 1
            continue

        company = detect_company(filepath)
        product_area = detect_product_area(filepath, meta)
        title = meta.get("title", "")
        source_url = meta.get("source_url", "")

        chunks = chunk_by_headings(body)
        files_processed += 1

        description = meta.get("description", "")
        breadcrumbs = meta.get("breadcrumbs", [])
        breadcrumb_str = " > ".join(breadcrumbs) if breadcrumbs else ""

        # --- Document summary chunk (helps broad queries match the right doc) ---
        summary_parts = []
        if title:
            summary_parts.append(f"Title: {title}")
        if description:
            summary_parts.append(f"Description: {description}")
        if breadcrumb_str:
            summary_parts.append(f"Category: {breadcrumb_str}")
        summary_parts.append(f"Company: {company.capitalize()}")

        # Grab the first ~500 chars of body as overview
        body_preview = body[:500].strip()
        summary_parts.append(f"\n{body_preview}")

        summary_text = "\n".join(summary_parts)
        all_chunks.append(
            {
                "id": f"{rel_path}::summary",
                "text": summary_text,
                "heading": "DOCUMENT_SUMMARY",
                "company": company,
                "product_area": product_area,
                "title": title,
                "source_file": rel_path,
                "source_url": source_url,
            }
        )

        # --- Section chunks ---
        for i, chunk in enumerate(chunks):
            context_prefix = ""
            if title:
                context_prefix += f"Title: {title}\n"
            if chunk["heading"] and chunk["heading"] != title:
                context_prefix += f"Section: {chunk['heading']}\n"
            if breadcrumb_str:
                context_prefix += f"Category: {breadcrumb_str}\n"
            context_prefix += f"Company: {company.capitalize()}\n\n"

            chunk_text = context_prefix + chunk["content"]

            chunk_id = f"{rel_path}::chunk_{i}"
            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "heading": chunk["heading"],
                    "company": company,
                    "product_area": product_area,
                    "title": title,
                    "source_file": rel_path,
                    "source_url": source_url,
                }
            )

    print(f"Ingested {files_processed} files -> {len(all_chunks)} chunks (skipped {skipped} index/empty files)")
    return all_chunks


# ── CLI test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
    chunks = ingest_all(data_dir)

    # Print some stats
    companies = {}
    for c in chunks:
        companies[c["company"]] = companies.get(c["company"], 0) + 1

    print(f"\nChunks per company:")
    for company, count in sorted(companies.items()):
        print(f"  {company}: {count}")

    # Show a sample chunk
    if chunks:
        print(f"\n--- Sample chunk ---")
        sample = chunks[0]
        print(f"ID: {sample['id']}")
        print(f"Company: {sample['company']}")
        print(f"Product Area: {sample['product_area']}")
        print(f"Title: {sample['title'][:80]}")
        print(f"Text (first 300 chars): {sample['text'][:300]}")
