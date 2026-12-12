from __future__ import annotations

import json
from langchain_core.tools import tool

from app.rag.retriever import retrieve_documents


def _format_retrieval_payload(results, abstained: bool, scope_label: str) -> str:
    """Serialize retrieval hits and verifiable citations for LLM consumption."""
    if abstained or not results:
        return json.dumps(
            {
                "abstained": True,
                "scope": scope_label,
                "message": (
                    "No high-confidence chunks passed the groundedness threshold. "
                    "Do NOT invent figures or rules; inform the user that the requested "
                    "information was not found in the retrieved documents."
                ),
                "hits": [],
            },
            ensure_ascii=False,
        )

    hits = [
        {
            "citation": f"[{r.source_file} | Page {r.page_number}]",
            "source_file": r.source_file,
            "doc_type": r.doc_type,
            "scheme_name": r.scheme_name,
            "page_number": r.page_number,
            "section_title": r.section_title,
            "rerank_score": r.rerank_score,
            "content": r.content,
        }
        for r in results
    ]
    return json.dumps(
        {
            "abstained": False,
            "scope": scope_label,
            "hits": hits,
        },
        ensure_ascii=False,
    )


@tool
def search_sid_rules(query: str) -> str:
    """Search the Axis Small Cap Fund Scheme Information Document (SID) for static legal/regulatory rules.

    Use this tool for exit load rules, entry load, asset allocation mandates, risk factors,
    minimum investment amounts, cut-off timings, lock-in, and TER regulatory caps.
    """
    results, abstained = retrieve_documents(
        query=query,
        doc_type="SID",
        scheme_name="Axis Small Cap Fund",
        top_k=4,
    )
    return _format_retrieval_payload(results, abstained, scope_label="SID")


@tool
def search_monthly_factsheet(query: str, scheme_name: str | None = None) -> str:
    """Search the November 2026 Axis Mutual Fund Monthly Factsheet for live monthly metrics.

    Use this tool for AUM, AAUM, NAV, 1Y/3Y/5Y/Inception returns, Benchmark TRI,
    top equity holdings, sector allocation, fund managers, TER, and Riskometer.
    Pass `scheme_name` (e.g., 'Axis Small Cap Fund') whenever the user asks about a specific scheme.
    """
    results, abstained = retrieve_documents(
        query=query,
        doc_type="FACTSHEET",
        scheme_name=scheme_name,
        top_k=4,
    )
    return _format_retrieval_payload(results, abstained, scope_label="FACTSHEET")
