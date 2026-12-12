from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import httpx
import pymupdf
import pymupdf4llm
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

from app.config import get_settings
from app.db import close_pool, get_db_conn
from app.schemas.rag import DocType

console = Console()

SCHEME_PATTERN = re.compile(
    r"^(Axis\s+[A-Za-z0-9&\-\s/()]+?(?:Fund|FOF|ETF|Plan|Savers|Yojana))$",
    re.IGNORECASE,
)
SKIP_HEADER_LINES = {
    "monthly factsheet",
    "factsheet",
    "axis mutual fund",
    "past performance is not an indicator or guarantee of future results",
}


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a PDF file for idempotent ingestion."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def discover_pdfs(data_dir: Path) -> list[tuple[Path, DocType]]:
    """Discover all PDFs under data_dir and classify as SID or FACTSHEET."""
    discovered: list[tuple[Path, DocType]] = []
    for pdf_path in sorted(data_dir.rglob("*.pdf")):
        name_lower = pdf_path.name.lower()
        doc_type: DocType = "SID" if "sid" in name_lower else "FACTSHEET"
        discovered.append((pdf_path, doc_type))
    return discovered


def detect_scheme_name(
    raw_page_text: str,
    doc_type: DocType,
    previous_scheme: str | None,
) -> str:
    """Detect the mutual fund scheme name for a page to prevent cross-scheme bleed."""
    if doc_type == "SID":
        return "Axis Small Cap Fund"

    lines = [line.strip() for line in raw_page_text.splitlines() if line.strip()]
    # Factsheet TOC / index pages list many schemes with page numbers; keep them general.
    if any("……" in line or "....." in line for line in lines[:12]):
        return "Axis Mutual Fund - Index / Overview"

    for line in lines[:10]:
        normalized = line.lower().strip(":")
        if normalized in SKIP_HEADER_LINES or normalized.startswith("axis mutual fund :"):
            continue
        match = SCHEME_PATTERN.match(line)
        if match and "mutual fund" not in normalized:
            return re.sub(r"\s+", " ", match.group(1)).strip()

    return previous_scheme or "Axis Mutual Fund - General / Overview"


def detect_section_title(markdown_text: str) -> str | None:
    """Extract the first Markdown heading or meaningful label from a page."""
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("|") or stripped == "---":
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip("* ").strip()[:160]
        cleaned = stripped.strip("* ").strip()
        if len(cleaned) >= 4:
            return cleaned[:160]
    return None


def _split_oversized_block(block: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an oversized block (such as a long table) along line boundaries."""
    lines = block.splitlines()
    pieces: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current_lines and current_len + line_len > max_chars:
            pieces.append("\n".join(current_lines))
            # Retain trailing lines up to overlap_chars for continuity
            overlap_lines: list[str] = []
            overlap_len = 0
            for prev_line in reversed(current_lines):
                if overlap_len + len(prev_line) + 1 > overlap_chars:
                    break
                overlap_lines.insert(0, prev_line)
                overlap_len += len(prev_line) + 1
            current_lines = overlap_lines
            current_len = overlap_len
        current_lines.append(line)
        current_len += line_len

    if current_lines:
        pieces.append("\n".join(current_lines))
    return pieces


def chunk_markdown_text(
    text: str,
    target_chars: int = 1000,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[str]:
    """Split Markdown content into overlapping chunks while respecting table/paragraph boundaries."""
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", text.strip()) if b.strip()]
    if not raw_blocks:
        return []

    blocks: list[str] = []
    for block in raw_blocks:
        if len(block) > max_chars:
            blocks.extend(_split_oversized_block(block, max_chars=max_chars, overlap_chars=overlap_chars))
        else:
            blocks.append(block)

    chunks: list[str] = []
    current_blocks: list[str] = []
    current_len = 0

    for block in blocks:
        block_len = len(block) + 2
        if current_blocks and current_len + block_len > target_chars:
            chunk_text = "\n\n".join(current_blocks)
            chunks.append(chunk_text)

            # Build overlap tail from the end of the previous chunk
            tail = chunk_text[-overlap_chars:].strip()
            current_blocks = [tail] if tail else []
            current_len = len(tail)

        current_blocks.append(block)
        current_len += block_len

    if current_blocks:
        chunks.append("\n\n".join(current_blocks))

    return chunks


def build_contextual_header(
    doc_stem: str,
    doc_type: DocType,
    scheme_name: str,
    page_number: int,
) -> str:
    """Build the standardized contextual header prepended to every child chunk."""
    return f"[Doc: {doc_stem} | Type: {doc_type} | Scheme: {scheme_name} | Page: {page_number}]"


def embed_batch(texts: list[str], client: httpx.Client) -> list[list[float]]:
    """Generate 768-dim embeddings in batch using local Ollama."""
    if not texts:
        return []
    settings = get_settings()
    resp = client.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/embed",
        json={"model": settings.embedding_model, "input": texts},
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["embeddings"]


def _is_already_ingested(source_file: str, file_hash: str) -> tuple[bool, bool]:
    """Return (exact_match_exists, any_version_exists) for source_file."""
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT file_hash FROM parent_chunks WHERE source_file = %s;",
                (source_file,),
            )
            hashes = [row["file_hash"] for row in cur.fetchall()]
    return (file_hash in hashes), bool(hashes)


def ingest_pdf(pdf_path: Path, doc_type: DocType, force: bool = False) -> None:
    """Parse a PDF page-by-page, chunk with contextual headers, embed, and store in Postgres."""
    source_file = pdf_path.name
    doc_stem = pdf_path.stem
    file_hash = compute_sha256(pdf_path)

    exact_match, any_exists = _is_already_ingested(source_file, file_hash)
    if exact_match and not force:
        console.print(f"[yellow]Skipping unchanged PDF:[/yellow] {source_file} (hash={file_hash[:12]}...)")
        return

    console.print(f"[cyan]Parsing {doc_type}:[/cyan] {source_file}")
    raw_doc = pymupdf.open(str(pdf_path))
    total_pages = len(raw_doc)
    md_pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)

    last_scheme: str | None = None
    parent_records: list[dict] = []

    for idx, page_chunk in enumerate(md_pages):
        page_number = idx + 1
        raw_text = raw_doc[idx].get_text()
        md_text = (page_chunk.get("text") or "").strip()
        if not md_text:
            md_text = raw_text.strip()
        if not md_text:
            continue

        scheme_name = detect_scheme_name(raw_text, doc_type=doc_type, previous_scheme=last_scheme)
        if doc_type == "FACTSHEET" and "Overview" not in scheme_name:
            last_scheme = scheme_name

        section_title = detect_section_title(md_text)
        child_texts = chunk_markdown_text(md_text)
        if not child_texts:
            continue

        contextual_children = [
            f"{build_contextual_header(doc_stem, doc_type, scheme_name, page_number)}\n{chunk}"
            for chunk in child_texts
        ]
        parent_records.append(
            {
                "source_file": source_file,
                "doc_type": doc_type,
                "scheme_name": scheme_name,
                "page_number": page_number,
                "section_title": section_title,
                "content": md_text,
                "file_hash": file_hash,
                "children": contextual_children,
            }
        )
    raw_doc.close()

    total_children = sum(len(p["children"]) for p in parent_records)
    console.print(
        f"  Extracted [bold]{len(parent_records)}[/bold] parent pages ({total_pages} PDF pages) "
        f"-> [bold]{total_children}[/bold] child chunks. Generating embeddings..."
    )

    # Embed child chunks in batches of 32
    all_child_texts = [c for p in parent_records for c in p["children"]]
    all_embeddings: list[list[float]] = []
    batch_size = 32

    with httpx.Client() as http_client:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Embedding {source_file}", total=len(all_child_texts))
            for start in range(0, len(all_child_texts), batch_size):
                batch = all_child_texts[start : start + batch_size]
                all_embeddings.extend(embed_batch(batch, http_client))
                progress.update(task, advance=len(batch))

    # Transactionally replace old rows (if any) and insert parent + child rows
    with get_db_conn() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                if any_exists or force:
                    cur.execute("DELETE FROM parent_chunks WHERE source_file = %s;", (source_file,))

                emb_cursor = 0
                for p in parent_records:
                    cur.execute(
                        """
                        INSERT INTO parent_chunks
                            (source_file, doc_type, scheme_name, page_number, section_title, content, file_hash)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        RETURNING id;
                        """,
                        (
                            p["source_file"],
                            p["doc_type"],
                            p["scheme_name"],
                            p["page_number"],
                            p["section_title"],
                            p["content"],
                            p["file_hash"],
                        ),
                    )
                    parent_id = cur.fetchone()["id"]

                    num_children = len(p["children"])
                    child_rows = [
                        (
                            parent_id,
                            p["doc_type"],
                            p["scheme_name"],
                            p["page_number"],
                            chunk_idx,
                            child_text,
                            all_embeddings[emb_cursor + chunk_idx],
                        )
                        for chunk_idx, child_text in enumerate(p["children"])
                    ]
                    emb_cursor += num_children

                    cur.executemany(
                        """
                        INSERT INTO child_chunks
                            (parent_id, doc_type, scheme_name, page_number, chunk_index, contextual_content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s);
                        """,
                        child_rows,
                    )

    console.print(f"[green]Ingested {source_file} successfully![/green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Axis Mutual Fund PDFs into PostgreSQL + pgvector.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing PDFs")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if file_hash matches")
    args = parser.parse_args()

    pdfs = discover_pdfs(args.data_dir)
    if not pdfs:
        console.print(f"[red]No PDFs found in {args.data_dir}[/red]")
        return

    try:
        for pdf_path, doc_type in pdfs:
            ingest_pdf(pdf_path, doc_type=doc_type, force=args.force)
    finally:
        close_pool()


if __name__ == "__main__":
    main()
