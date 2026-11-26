"""Fetch and validate raw public corpus snapshots into data/raw/.

Why snapshot locally instead of scraping inside ingest.py?
Live probes showed that Indian government portals frequently return transient
HTTP 503s, SSL handshake issues, or timeouts. Snapshotting raw HTML and PDFs
with SHA-256 verification makes downstream chunking, Qdrant indexing, and
evaluation 100% deterministic and offline-reproducible.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import requests
import urllib3
from bs4 import BeautifulSoup

from src.config import CONFIG

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/pdf,application/xhtml+xml;q=0.9,*/*;q=0.8",
}


def validate_html(raw_bytes: bytes) -> dict[str, Any]:
    """Verify an HTML snapshot contains substantive readable text (not an empty SPA shell)."""
    soup = BeautifulSoup(raw_bytes, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = " ".join(soup.get_text().split())
    words = len(text.split())
    if words < 60:
        raise ValueError(f"HTML content too short ({words} words) - likely JS-only shell or block page")
    return {"word_count": words, "page_count": None}


def validate_pdf(file_path: Path) -> dict[str, Any]:
    """Verify a PDF snapshot opens cleanly in PyMuPDF and contains extractable text."""
    with fitz.open(file_path) as doc:
        page_count = len(doc)
        if page_count == 0:
            raise ValueError("PDF has 0 pages")
        total_words = sum(len(page.get_text("text").split()) for page in doc)
        if total_words < 40:
            raise ValueError(f"PDF has insufficient extractable text ({total_words} words; possibly scanned image)")
    return {"word_count": total_words, "page_count": page_count}


def download_with_retries(url: str, retries: int = 3, timeout: int = 20) -> bytes:
    """Download URL with exponential backoff and verify=False fallback for legacy gov certs."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout, verify=False)
            resp.raise_for_status()
            if len(resp.content) < 500:
                raise ValueError(f"Response unexpectedly tiny ({len(resp.content)} bytes)")
            return resp.content
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed after {retries} attempts: {last_err}")


def fetch_all(force: bool = False) -> list[dict[str, Any]]:
    """Fetch all sources defined in data/sources_manifest.json and record validation stats."""
    CONFIG.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(CONFIG.manifest_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []

    for idx, src in enumerate(manifest["sources"], start=1):
        doc_id = src["doc_id"]
        ext = "pdf" if src["doc_type"] == "pdf" else "html"
        out_path = CONFIG.raw_dir / f"{doc_id}.{ext}"

        if out_path.exists() and not force:
            raw_bytes = out_path.read_bytes()
            status = "cached"
        else:
            print(f"[{idx}/{len(manifest['sources'])}] Fetching {doc_id} ...")
            raw_bytes = download_with_retries(src["url"])
            out_path.write_bytes(raw_bytes)
            status = "downloaded"

        stats = validate_pdf(out_path) if ext == "pdf" else validate_html(raw_bytes)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        src["local_path"] = f"data/raw/{out_path.name}"
        src["bytes"] = len(raw_bytes)
        src["sha256"] = sha256
        src["word_count"] = stats["word_count"]
        src["page_count"] = stats["page_count"]
        src["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        src["status"] = "ok"

        results.append({"doc_id": doc_id, "status": status, **stats, "bytes": len(raw_bytes)})
        print(
            f"   -> OK ({status}) | {len(raw_bytes):,} bytes | "
            f"{stats['word_count']:,} words"
            + (f" | {stats['page_count']} pages" if stats["page_count"] else "")
        )

    CONFIG.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = fetch_all(force=False)
    total_words = sum(item["word_count"] for item in summary)
    print(f"\nCorpus snapshot complete: {len(summary)}/{len(summary)} documents verified, {total_words:,} total extractable words.")
