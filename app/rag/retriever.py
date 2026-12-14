from __future__ import annotations

import math
import re
import time
from functools import lru_cache
from typing import Literal

import httpx
from rich.console import Console
from rich.table import Table
from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.core.observability import get_logger, get_tracer
from app.db import close_pool, get_db_conn
from app.schemas.rag import DocType, RetrievalResult

console = Console()
logger = get_logger(__name__)
tracer = get_tracer(__name__)


@lru_cache
def _get_cross_encoder() -> CrossEncoder:
    """Load and cache the local Cross-Encoder reranker model."""
    settings = get_settings()
    return CrossEncoder(settings.cross_encoder_model)


def embed_query(query: str) -> list[float]:
    """Embed a single user query via local Ollama."""
    settings = get_settings()
    with httpx.Client() as client:
        resp = client.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/embed",
            json={"model": settings.embedding_model, "input": [query]},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"][0]


def _build_fts_or_query(query: str) -> str:
    """Convert a natural-language query into an OR-joined websearch query for FTS recall."""
    tokens = re.findall(r"[A-Za-z0-9]+", query)
    if not tokens:
        return query
    if len(tokens) == 1:
        return tokens[0]
    return " OR ".join(tokens)


def _build_filter_clause(
    doc_type: DocType | None,
    scheme_name: str | None,
    table_alias: str = "c",
) -> tuple[str, list]:
    """Build SQL WHERE clause and parameter list for optional doc_type/scheme filters."""
    clauses: list[str] = []
    params: list = []
    if doc_type is not None:
        clauses.append(f"{table_alias}.doc_type = %s")
        params.append(doc_type)
    if scheme_name is not None:
        clauses.append(f"{table_alias}.scheme_name ILIKE %s")
        params.append(f"%{scheme_name}%")
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def search_vector_only(
    query: str,
    doc_type: DocType | None = None,
    scheme_name: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """Baseline vector-only search on child_chunks joined to parent_chunks."""
    query_vec = embed_query(query)
    where_sql, filter_params = _build_filter_clause(doc_type, scheme_name, table_alias="c")
    has_filters = bool(filter_params)

    sql = f"""
        SELECT
            c.parent_id,
            p.source_file,
            p.doc_type,
            p.scheme_name,
            p.page_number,
            p.section_title,
            p.content,
            1.0 - (c.embedding <=> %s::vector) AS cosine_sim
        FROM child_chunks c
        JOIN parent_chunks p ON p.id = c.parent_id
        {where_sql}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s;
    """
    params = [query_vec, *filter_params, query_vec, limit]

    with tracer.start_as_current_span("postgres_hybrid_rrf") as span:
        span.set_attribute("doc_type", doc_type or "ALL")
        span.set_attribute("scheme_name", scheme_name or "ALL")
        t0 = time.perf_counter()
        with get_db_conn() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    if has_filters:
                        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
                    cur.execute(sql, params)
                    rows = list(cur.fetchall())
        rrf_ms = round((time.perf_counter() - t0) * 1000, 2)
        span.set_attribute("rrf_ms", rrf_ms)
        span.set_attribute("candidate_count", len(rows))
        logger.info("postgres_hybrid_rrf", doc_type=doc_type, scheme_name=scheme_name, candidate_count=len(rows), duration_ms=rrf_ms)
        return rows


def search_hybrid_rrf(
    query: str,
    doc_type: DocType | None = None,
    scheme_name: str | None = None,
    candidate_k: int = 30,
    top_parents: int = 8,
    rrf_k: int = 60,
) -> list[dict]:
    """Native PostgreSQL CTE Hybrid RRF search with Parent Expansion."""
    query_vec = embed_query(query)
    fts_query = _build_fts_or_query(query)
    where_sql, filter_params = _build_filter_clause(doc_type, scheme_name, table_alias="c")
    has_filters = bool(filter_params)

    # Combine filtered vector search + filtered GIN full-text search via FULL OUTER JOIN RRF,
    # keeping the top-scoring child snippet for Cross-Encoder scoring and expanding to parent_chunks.
    sql = f"""
        WITH semantic_candidates AS (
            SELECT
                c.id,
                c.parent_id,
                c.contextual_content,
                ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rank
            FROM child_chunks c
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        ),
        keyword_candidates AS (
            SELECT
                c.id,
                c.parent_id,
                c.contextual_content,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(c.fts_vector, websearch_to_tsquery('english', %s)) DESC
                ) AS rank
            FROM child_chunks c
            {where_sql + ' AND ' if where_sql else 'WHERE '}
                c.fts_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY ts_rank_cd(c.fts_vector, websearch_to_tsquery('english', %s)) DESC
            LIMIT %s
        ),
        combined_children AS (
            SELECT
                COALESCE(s.parent_id, k.parent_id) AS parent_id,
                COALESCE(s.contextual_content, k.contextual_content) AS child_content,
                COALESCE(1.0 / (%s + s.rank), 0.0) + COALESCE(1.0 / (%s + k.rank), 0.0) AS rrf_score
            FROM semantic_candidates s
            FULL OUTER JOIN keyword_candidates k ON s.id = k.id
            ORDER BY rrf_score DESC
            LIMIT %s
        )
        SELECT
            p.id AS parent_id,
            p.source_file,
            p.doc_type,
            p.scheme_name,
            p.page_number,
            p.section_title,
            p.content,
            c.child_content,
            c.rrf_score
        FROM combined_children c
        JOIN parent_chunks p ON p.id = c.parent_id
        ORDER BY c.rrf_score DESC;
    """

    params = [
        query_vec,
        *filter_params,
        query_vec,
        candidate_k,
        fts_query,
        *filter_params,
        fts_query,
        fts_query,
        candidate_k,
        rrf_k,
        rrf_k,
        top_parents,
    ]

    with tracer.start_as_current_span("postgres_hybrid_rrf") as span:
        span.set_attribute("doc_type", doc_type or "ALL")
        span.set_attribute("scheme_name", scheme_name or "ALL")
        t0 = time.perf_counter()
        with get_db_conn() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    if has_filters:
                        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
                    cur.execute(sql, params)
                    rows = list(cur.fetchall())
        rrf_ms = round((time.perf_counter() - t0) * 1000, 2)
        span.set_attribute("rrf_ms", rrf_ms)
        span.set_attribute("candidate_count", len(rows))
        logger.info("postgres_hybrid_rrf", doc_type=doc_type, scheme_name=scheme_name, candidate_count=len(rows), duration_ms=rrf_ms)
        return rows


def _sigmoid(logit: float) -> float:
    """Convert raw Cross-Encoder logit into a [0, 1] probability score."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def retrieve_documents(
    query: str,
    doc_type: DocType | None = None,
    scheme_name: str | None = None,
    top_k: int = 4,
    abstention_threshold: float | None = None,
) -> tuple[list[RetrievalResult], bool]:
    """Run Hybrid RRF -> Parent Expansion -> Cross-Encoder Reranking with abstention floor.

    Returns (results, abstained). If all candidates fall below the abstention threshold,
    returns ([], True) so downstream generation never hallucinates from weak hits.
    """
    settings = get_settings()
    threshold = (
        settings.rerank_abstention_threshold
        if abstention_threshold is None
        else abstention_threshold
    )

    candidates = search_hybrid_rrf(
        query=query,
        doc_type=doc_type,
        scheme_name=scheme_name,
        candidate_k=30,
        top_parents=16,
    )
    if not candidates:
        return [], True

    with tracer.start_as_current_span("cross_encoder_rerank") as span:
        t0 = time.perf_counter()
        reranker = _get_cross_encoder()
        pairs = [(query, row.get("child_content") or row["content"][:2000]) for row in candidates]
        raw_scores = reranker.predict(pairs)
        rerank_ms = round((time.perf_counter() - t0) * 1000, 2)
        span.set_attribute("rerank_ms", rerank_ms)
        logger.info("cross_encoder_rerank", candidates=len(pairs), duration_ms=rerank_ms)

    # Deduplicate by parent_id, keeping the highest Cross-Encoder score per parent page
    best_by_parent: dict[int, RetrievalResult] = {}
    for row, raw_score in zip(candidates, raw_scores):
        prob_score = round(_sigmoid(float(raw_score)), 4)
        pid = row["parent_id"]
        if pid not in best_by_parent or prob_score > best_by_parent[pid].rerank_score:
            best_by_parent[pid] = RetrievalResult(
                parent_id=pid,
                source_file=row["source_file"],
                doc_type=row["doc_type"],
                scheme_name=row["scheme_name"],
                page_number=row["page_number"],
                section_title=row["section_title"],
                content=row["content"],
                rrf_score=float(row["rrf_score"]),
                rerank_score=prob_score,
            )

    scored = sorted(best_by_parent.values(), key=lambda r: r.rerank_score, reverse=True)
    if not scored or scored[0].rerank_score < threshold:
        return [], True

    filtered = [r for r in scored if r.rerank_score >= threshold]
    return filtered[:top_k], False


def explain_hybrid_query(
    query: str,
    doc_type: DocType | None = None,
    scheme_name: str | None = None,
) -> list[str]:
    """Run EXPLAIN ANALYZE on the Hybrid RRF query to verify HNSW and GIN index usage."""
    query_vec = embed_query(query)
    fts_query = _build_fts_or_query(query)
    where_sql, filter_params = _build_filter_clause(doc_type, scheme_name, table_alias="c")
    has_filters = bool(filter_params)

    sql = f"""
        EXPLAIN ANALYZE
        WITH semantic_candidates AS (
            SELECT c.id, c.parent_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rank
            FROM child_chunks c
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT 30
        ),
        keyword_candidates AS (
            SELECT c.id, c.parent_id,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.fts_vector, websearch_to_tsquery('english', %s)) DESC) AS rank
            FROM child_chunks c
            {where_sql + ' AND ' if where_sql else 'WHERE '}
                c.fts_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY ts_rank_cd(c.fts_vector, websearch_to_tsquery('english', %s)) DESC
            LIMIT 30
        ),
        rrf_scores AS (
            SELECT COALESCE(s.parent_id, k.parent_id) AS parent_id,
                   MAX(COALESCE(1.0 / (60 + s.rank), 0.0) + COALESCE(1.0 / (60 + k.rank), 0.0)) AS rrf_score
            FROM semantic_candidates s
            FULL OUTER JOIN keyword_candidates k ON s.id = k.id
            GROUP BY COALESCE(s.parent_id, k.parent_id)
        )
        SELECT p.id, p.doc_type, p.scheme_name, p.page_number, r.rrf_score
        FROM rrf_scores r
        JOIN parent_chunks p ON p.id = r.parent_id
        ORDER BY r.rrf_score DESC
        LIMIT 8;
    """
    params = [query_vec, *filter_params, query_vec, fts_query, *filter_params, fts_query, fts_query]

    with get_db_conn() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                if has_filters:
                    cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
                cur.execute(sql, params)
                return [row["QUERY PLAN"] for row in cur.fetchall()]


def _run_cli_benchmark() -> None:
    """Compare Vector-Only vs. SQL Hybrid RRF vs. Hybrid + Cross-Encoder on real queries."""
    benchmarks: list[tuple[str, DocType | None, str | None]] = [
        (
            "Will I lose money as a fee if I pull out my investment after 6 months?",
            "SID",
            "Axis Small Cap Fund",
        ),
        (
            "Axis Small Cap Fund Nifty Smallcap 250 TRI Direct Plan TER",
            "FACTSHEET",
            "Axis Small Cap Fund",
        ),
    ]

    try:
        for query, doc_type, scheme in benchmarks:
            console.rule(f"[bold cyan]Query ({doc_type}): {query}")
            vec_hits = search_vector_only(query, doc_type=doc_type, scheme_name=scheme, limit=3)
            rrf_hits = search_hybrid_rrf(query, doc_type=doc_type, scheme_name=scheme, top_parents=3)
            reranked, abstained = retrieve_documents(query, doc_type=doc_type, scheme_name=scheme, top_k=3)

            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Method")
            table.add_column("Top-1 Hit (Doc | Page | Scheme)")
            table.add_column("Score")
            table.add_column("Snippet")

            if vec_hits:
                v = vec_hits[0]
                table.add_row(
                    "Vector Only",
                    f"{v['doc_type']} | p.{v['page_number']} | {v['scheme_name']}",
                    f"cos={v['cosine_sim']:.4f}",
                    v["content"][:90].replace("\n", " "),
                )
            if rrf_hits:
                r = rrf_hits[0]
                table.add_row(
                    "SQL Hybrid RRF",
                    f"{r['doc_type']} | p.{r['page_number']} | {r['scheme_name']}",
                    f"rrf={r['rrf_score']:.5f}",
                    r["content"][:90].replace("\n", " "),
                )
            if abstained or not reranked:
                table.add_row("Hybrid + CrossEncoder", "ABSTAINED", "0.0", "-")
            else:
                ce = reranked[0]
                table.add_row(
                    "Hybrid + CrossEncoder",
                    f"{ce.doc_type} | p.{ce.page_number} | {ce.scheme_name}",
                    f"ce={ce.rerank_score:.4f}",
                    ce.content[:90].replace("\n", " "),
                )

            console.print(table)

        console.rule("[bold green]EXPLAIN ANALYZE (Filtered Hybrid RRF)")
        plan_lines = explain_hybrid_query(benchmarks[0][0], doc_type="SID", scheme_name="Axis Small Cap Fund")
        for line in plan_lines:
            if any(k in line for k in ("Index", "Scan", "Execution Time", "Planning Time", "Hash Full Join")):
                console.print(f"  {line}")
    finally:
        close_pool()


if __name__ == "__main__":
    _run_cli_benchmark()
