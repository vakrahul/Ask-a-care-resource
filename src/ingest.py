"""Ingestion pipeline: clean HTML/PDF extraction, section-aware chunking, and Qdrant indexing.

Usage:
    python -m src.ingest
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from bs4 import BeautifulSoup, Tag
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.config import CONFIG

# Ordered from most specific portal container to generic semantic fallback.
CONTENT_SELECTORS = [
    "table#ctl00_ContentPlaceHolder1_DataGrid1",          # nsiindia.gov.in
    "div.innner-page-main-about-us-content-right-part",  # pib.gov.in
    "#main-content",                                      # wm.incometaxindia.gov.in
    "#cmscontent",                                        # nhm.gov.in
    "article",                                            # prsindia.org
    "main",                                               # dosje.gov.in, nsap, telangana.gov.in
]

NOISE_SELECTORS = [
    "script", "style", "noscript", "nav", "footer", "header", "aside",
    ".breadcrumb", ".breadcrumbs", ".skip-to-content", ".social-share",
    ".elementor-toc__body", "#lang-switcher", ".wpml-ls", ".cmplz-blocked-content-container",
]

BOILERPLATE_SUBSTRINGS = (
    "this map is from google maps",
    "once you allow social cookies",
    "cookie settings",
    "accept or decline optional cookies",
    "skip to main content",
)

NON_ELDERCARE_DRDA_MARKERS = (
    "farmer producer groups",
    "custom hiring centre",
    "kharif 20",
    "rabi 20",
    "human development : dwitiya",
    "english work readiness",
    "skill development training",
    "institution building (ib)",
    "vo will conduct its ec meeting",
    "self help groups (shgs)",
    "paddy",
)

HEADING_LINE_RE = re.compile(
    r"^(CHAPTER\s+[IVXLC]+|Section\s+\d+[A-Z]?|PART\s+[IVXLC]+|\d+\.\s+[A-Z][A-Za-z\s,()-]{3,60})$"
)


def is_mojibake_line(line: str) -> bool:
    """Detect legacy non-Unicode ASCII-encoded regional font lines (e.g. Nudi/Baraha cover text)."""
    latin1_noise = sum(1 for ch in line if 0x00C0 <= ord(ch) <= 0x00FF or ch in "¸ªº±¢£¤¥¦§¨©«¬®¯°²³´µ¶·¹»¼½¾¿")
    return len(line) >= 12 and (latin1_noise / len(line)) >= 0.12


def clean_whitespace(text: str) -> str:
    """Collapse excessive whitespace and drop known cookie/map/mojibake UI lines."""
    text = text.replace("\xa0", " ")
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            continue
        low = line.lower()
        if any(marker in low for marker in BOILERPLATE_SUBSTRINGS):
            continue
        if is_mojibake_line(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def table_to_lines(table: Tag) -> list[str]:
    """Convert an HTML table into pipe-delimited rows so tabular rules stay intact."""
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [clean_whitespace(c.get_text(" ", strip=True)).replace("\n", " ")
                 for c in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return rows


def extract_html_sections(html_path: Path, default_title: str) -> list[dict[str, str]]:
    """Extract clean (section, text) blocks from an HTML snapshot."""
    soup = BeautifulSoup(html_path.read_bytes(), "html.parser")

    container = None
    for sel in CONTENT_SELECTORS:
        found = soup.select_one(sel)
        if found and len(found.get_text(" ", strip=True).split()) >= 40:
            container = found
            break
    if container is None:
        container = soup.body or soup

    for noise_sel in NOISE_SELECTORS:
        for el in container.select(noise_sel):
            el.decompose()

    sections: list[dict[str, str]] = []
    current_section = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = clean_whitespace("\n".join(buffer))
            if len(joined) >= CONFIG.min_chunk_chars:
                sections.append({"section": current_section, "text": joined})
            buffer.clear()

    # Special handling if container itself is a single data table (NSI pages)
    if container.name == "table":
        raw_text = clean_whitespace(container.get_text("\n", strip=True))
        return [{"section": default_title, "text": raw_text}] if raw_text else []

    for node in container.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "blockquote"]):
        # Avoid double-counting nested elements inside tables or list items already processed
        if node.find_parent("table") is not None and node.name != "table":
            continue
        if node.name in ("p", "li") and node.find_parent("li") is not None:
            continue

        if node.name in ("h1", "h2", "h3", "h4"):
            heading = clean_whitespace(node.get_text(" ", strip=True)).replace("\n", " ")
            if heading and len(heading) <= 140:
                flush()
                current_section = heading
        elif node.name == "table":
            rows = table_to_lines(node)
            if rows:
                buffer.extend(rows)
        else:
            txt = clean_whitespace(node.get_text(" ", strip=True))
            if txt:
                buffer.append(txt)

    flush()
    if not sections:
        fallback = clean_whitespace(container.get_text("\n", strip=True))
        if fallback:
            sections.append({"section": "Overview", "text": fallback})
    return sections


def extract_pdf_sections(pdf_path: Path) -> list[dict[str, str]]:
    """Extract (section, text) blocks from a PDF using PyMuPDF with heading detection."""
    sections: list[dict[str, str]] = []
    current_section = "Introduction"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = clean_whitespace("\n".join(buffer))
            if len(joined) >= CONFIG.min_chunk_chars:
                sections.append({"section": current_section, "text": joined})
            buffer.clear()

    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text")
            for raw_line in page_text.splitlines():
                line = re.sub(r"[ \t]+", " ", raw_line).strip()
                if not line:
                    continue
                if HEADING_LINE_RE.match(line) or (line.isupper() and 5 <= len(line) <= 75):
                    flush()
                    current_section = f"{line} (p.{page_num})"
                else:
                    buffer.append(line)
        flush()
    return sections


ABBREV_RE = re.compile(
    r"\b(?:Rs|No|Sl|Sr|Dr|Mr|Mrs|Ms|Sec|Cl|Art|Vol|Dept|Govt|w\.e\.f|i\.e|e\.g|etc|approx)\.",
    re.IGNORECASE,
)


def split_sentences_preserving_abbrev(text: str) -> list[str]:
    """Split text into sentence/line units without breaking on 'Rs.', 'No.', 'w.e.f.', etc."""
    protected = ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), text)
    raw_units = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [u.replace("<DOT>", ".").strip() for u in raw_units if u.strip()]


def split_section_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a section into bounded chunks at sentence/newline boundaries with overlap."""
    if len(text) <= max_chars:
        return [text]

    units = split_sentences_preserving_abbrev(text)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        # Handle unusually long single lines/table rows
        if len(unit) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            start = 0
            while start < len(unit):
                end = start + max_chars
                chunks.append(unit[start:end].strip())
                start = max(end - overlap_chars, start + 1)
            continue

        added = len(unit) + (1 if current else 0)
        if current_len + added > max_chars and current:
            chunk_text = " ".join(current)
            chunks.append(chunk_text)
            # Carry trailing sentences for overlap
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) + 1 <= overlap_chars:
                    overlap_buf.insert(0, prev)
                    overlap_len += len(prev) + 1
                else:
                    break
            current = overlap_buf + [unit]
            current_len = sum(len(x) for x in current) + len(current) - 1
        else:
            current.append(unit)
            current_len += added

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c) >= CONFIG.min_chunk_chars]


def build_chunks() -> list[dict[str, Any]]:
    """Parse all manifest documents into structured, breadcrumb-enriched chunks."""
    manifest = json.loads(CONFIG.manifest_path.read_text(encoding="utf-8"))
    all_chunks: list[dict[str, Any]] = []

    for src in manifest["sources"]:
        local_path = CONFIG.data_dir.parent / src["local_path"]
        if src["doc_type"] == "pdf":
            sections = extract_pdf_sections(local_path)
        else:
            sections = extract_html_sections(local_path, src["title"])

        doc_chunk_idx = 0
        for sec in sections:
            sub_chunks = split_section_text(
                sec["text"],
                max_chars=CONFIG.chunk_size_chars,
                overlap_chars=CONFIG.chunk_overlap_chars,
            )
            for chunk_text in sub_chunks:
                if src["doc_id"] == "tg_drda_serp_khammam":
                    low_chunk = chunk_text.lower()
                    if any(m in low_chunk for m in NON_ELDERCARE_DRDA_MARKERS) and "aasara" not in low_chunk and "old age" not in low_chunk:
                        continue
                chunk_id = f"{src['doc_id']}__c{doc_chunk_idx:04d}"
                doc_chunk_idx += 1
                embed_text = f"[Scheme: {src['title']} | Section: {sec['section']}]\n{chunk_text}"
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": src["doc_id"],
                        "pillar": src["pillar"],
                        "title": src["title"],
                        "agency": src["agency"],
                        "source_url": src["url"],
                        "section": sec["section"],
                        "text": chunk_text,
                        "embed_text": embed_text,
                    }
                )

    return all_chunks


def get_qdrant_client() -> tuple[QdrantClient, str]:
    """Connect to Qdrant Cloud if configured, otherwise fallback to local disk Qdrant."""
    if CONFIG.qdrant_url and CONFIG.qdrant_api_key:
        client = QdrantClient(url=CONFIG.qdrant_url, api_key=CONFIG.qdrant_api_key, timeout=30)
        return client, f"Qdrant Cloud ({CONFIG.qdrant_url})"
    CONFIG.qdrant_local_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(CONFIG.qdrant_local_path))
    return client, f"Qdrant Local ({CONFIG.qdrant_local_path})"


def ingest_to_qdrant() -> dict[str, Any]:
    """Build chunks, compute multilingual E5 embeddings, and upsert to Qdrant."""
    chunks = build_chunks()

    # Export JSONL for deterministic BM25 indexing and auditability
    with CONFIG.processed_chunks_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    print(f"Built {len(chunks)} chunks across {len({c['doc_id'] for c in chunks})} documents.")
    print(f"Loading embedding model: {CONFIG.embedding_model_name} ...")
    model = SentenceTransformer(CONFIG.embedding_model_name)

    # E5 models require 'passage: ' prefix for documents
    passages = [f"passage: {ch['embed_text']}" for ch in chunks]
    vectors = model.encode(
        passages,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    client, target_desc = get_qdrant_client()
    print(f"Connecting to {target_desc} ...")

    if client.collection_exists(CONFIG.qdrant_collection):
        client.delete_collection(CONFIG.qdrant_collection)

    client.create_collection(
        collection_name=CONFIG.qdrant_collection,
        vectors_config=VectorParams(size=CONFIG.embedding_dim, distance=Distance.COSINE),
    )
    client.create_payload_index(
        collection_name=CONFIG.qdrant_collection,
        field_name="doc_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=CONFIG.qdrant_collection,
        field_name="pillar",
        field_schema=PayloadSchemaType.KEYWORD,
    )

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_vecs = vectors[start : start + batch_size]
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, ch["chunk_id"])),
                vector=vec.tolist(),
                payload={
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "pillar": ch["pillar"],
                    "title": ch["title"],
                    "agency": ch["agency"],
                    "source_url": ch["source_url"],
                    "section": ch["section"],
                    "text": ch["text"],
                },
            )
            for ch, vec in zip(batch_chunks, batch_vecs)
        ]
        client.upsert(collection_name=CONFIG.qdrant_collection, points=points)

    info = client.get_collection(CONFIG.qdrant_collection)
    per_doc = Counter(c["doc_id"] for c in chunks)
    lengths = [len(c["text"]) for c in chunks]
    stats = {
        "target": target_desc,
        "collection": CONFIG.qdrant_collection,
        "points_indexed": info.points_count,
        "docs_covered": len(per_doc),
        "min_chars": min(lengths),
        "avg_chars": round(sum(lengths) / len(lengths), 1),
        "max_chars": max(lengths),
        "per_doc_counts": dict(sorted(per_doc.items())),
    }
    print(json.dumps({k: v for k, v in stats.items() if k != "per_doc_counts"}, indent=2))
    return stats


if __name__ == "__main__":
    ingest_to_qdrant()
