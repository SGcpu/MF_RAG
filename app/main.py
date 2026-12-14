from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from app.cache.idempotency import (
    check_or_acquire_idempotency,
    compute_payload_hash,
    release_idempotency_lock,
    save_idempotency_result,
)
from app.cache.redis_client import check_redis_health, close_redis
from app.cache.semantic_cache import (
    ensure_semantic_index,
    lookup_semantic_cache,
    store_semantic_cache,
)
from app.core.agent import extract_ai_text, get_agent
from app.core.observability import configure_observability, get_logger, get_tracer
from app.db import check_db_health, close_pool, get_pool
from app.guardrails.pii import sanitize_user_input

configure_observability()
logger = get_logger(__name__)
tracer = get_tracer(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize PostgreSQL pool and Redis semantic index on startup."""
    get_pool()
    get_agent()
    try:
        ensure_semantic_index()
    except Exception as exc:
        logger.warning("redis_startup_index_skipped", error=str(exc))
    yield
    close_pool()
    close_redis()


app = FastAPI(
    title="Axis Mutual Fund Agentic RAG & BFSI Guardrails",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Correlation-ID", "X-Idempotency-Status", "X-Cache-Status"],
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """Bind X-Correlation-ID into structlog contextvars and OpenTelemetry root span."""
    correlation_id = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        correlation_id=correlation_id,
        method=request.method,
        path=request.url.path,
    )

    t0 = time.perf_counter()
    with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
        span.set_attribute("correlation_id", correlation_id)
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        span.set_attribute("http.status_code", response.status_code)
        logger.info("http_request_completed", status_code=response.status_code, duration_ms=duration_ms)

    response.headers["X-Correlation-ID"] = correlation_id
    return response


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, description="User query")
    thread_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ChatResponse(BaseModel):
    thread_id: str
    intent: str
    answer: str
    citations: list[dict]
    pii_redacted: bool
    pii_types: list[str]
    verification_passed: bool
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/health")
def health() -> dict:
    pg = check_db_health()
    rd = check_redis_health()
    return {
        "status": "ok" if pg.get("status") == "ok" else "degraded",
        "pgvector_version": pg.get("pgvector_version", "missing"),
        "postgres": pg,
        "redis": rd,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> ChatResponse:
    payload_hash = compute_payload_hash(req.thread_id, req.message)
    if idempotency_key:
        cached = check_or_acquire_idempotency(idempotency_key, payload_hash)
        if cached is not None:
            response.headers["X-Idempotency-Status"] = "HIT"
            return ChatResponse(**cached)

    t0 = time.perf_counter()
    try:
        # Step 1: Sanitize PII BEFORE semantic cache lookup so raw PII never touches Redis
        pii_res = sanitize_user_input(req.message)
        cached_sem, query_vec, _sim = lookup_semantic_cache(pii_res.sanitized_text)
        if cached_sem is not None:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            cached_resp = ChatResponse(
                **{
                    **cached_sem,
                    "thread_id": req.thread_id,
                    "pii_redacted": pii_res.had_pii,
                    "pii_types": pii_res.redacted_types,
                    "token_usage": {"input_tokens": 0, "output_tokens": 0},
                    "latency_ms": elapsed_ms,
                }
            )
            if idempotency_key:
                save_idempotency_result(idempotency_key, payload_hash, cached_resp.model_dump())
                response.headers["X-Idempotency-Status"] = "MISS"
            else:
                response.headers["X-Idempotency-Status"] = "BYPASS"
            response.headers["X-Cache-Status"] = "HIT"
            return cached_resp

        agent = get_agent()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = agent.invoke({"messages": [HumanMessage(content=req.message)]}, config=config)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        last_msg = result["messages"][-1]
        answer = extract_ai_text(last_msg.content) if isinstance(last_msg, AIMessage) else ""

        chat_resp = ChatResponse(
            thread_id=req.thread_id,
            intent=result.get("intent", "unknown"),
            answer=answer,
            citations=result.get("verified_citations", []),
            pii_redacted=result.get("pii_had_pii", False),
            pii_types=result.get("pii_redacted_types", []),
            verification_passed=result.get("verification_passed", False),
            token_usage=result.get("token_usage", {"input_tokens": 0, "output_tokens": 0}),
            latency_ms=elapsed_ms,
        )

        store_semantic_cache(
            sanitized_query=pii_res.sanitized_text,
            query_vec=query_vec,
            intent=chat_resp.intent,
            verification_passed=chat_resp.verification_passed,
            response_data=chat_resp.model_dump(),
        )

        if idempotency_key:
            save_idempotency_result(idempotency_key, payload_hash, chat_resp.model_dump())
            response.headers["X-Idempotency-Status"] = "MISS"
        else:
            response.headers["X-Idempotency-Status"] = "BYPASS"
        response.headers["X-Cache-Status"] = "MISS"

        return chat_resp
    except Exception:
        if idempotency_key:
            release_idempotency_lock(idempotency_key)
        raise


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Stream node progress, semantic cache hits, PII notices, tool events, TTFT, and citations via SSE."""
    agent = get_agent()
    config = {"configurable": {"thread_id": req.thread_id}}

    def event_generator():
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        final_state: dict = {}

        pii_res = sanitize_user_input(req.message)
        cached_sem, query_vec, _sim = lookup_semantic_cache(pii_res.sanitized_text)
        if cached_sem is not None:
            now_ms = round((time.perf_counter() - t0) * 1000, 2)
            yield _sse_event(
                "pii_guard",
                {
                    "had_pii": pii_res.had_pii,
                    "redacted_types": pii_res.redacted_types,
                    "elapsed_ms": now_ms,
                },
            )
            yield _sse_event(
                "router",
                {
                    "intent": cached_sem.get("intent"),
                    "scheme_name_hint": None,
                    "elapsed_ms": now_ms,
                },
            )
            yield _sse_event(
                "verifier",
                {
                    "verification_passed": cached_sem.get("verification_passed", True),
                    "retries": 0,
                    "elapsed_ms": now_ms,
                },
            )
            yield _sse_event(
                "final",
                {
                    "thread_id": req.thread_id,
                    "answer": cached_sem.get("answer", ""),
                    "citations": cached_sem.get("citations", []),
                    "verification_passed": cached_sem.get("verification_passed", True),
                    "cache_hit": True,
                    "ttft_ms": now_ms,
                    "total_ms": now_ms,
                },
            )
            yield _sse_event("done", {"status": "complete"})
            return

        for update in agent.stream(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, node_output in update.items():
                now_ms = round((time.perf_counter() - t0) * 1000, 2)
                if node_name == "pii_guard_node":
                    yield _sse_event(
                        "pii_guard",
                        {
                            "had_pii": node_output.get("pii_had_pii", False),
                            "redacted_types": node_output.get("pii_redacted_types", []),
                            "elapsed_ms": now_ms,
                        },
                    )
                elif node_name == "router_node":
                    final_state["intent"] = node_output.get("intent", "unknown")
                    yield _sse_event(
                        "router",
                        {
                            "intent": final_state["intent"],
                            "scheme_name_hint": node_output.get("scheme_name_hint"),
                            "elapsed_ms": now_ms,
                        },
                    )
                elif node_name == "tools_node":
                    yield _sse_event(
                        "tools",
                        {
                            "tool_iterations": node_output.get("tool_iterations"),
                            "elapsed_ms": now_ms,
                        },
                    )
                elif node_name in ("agent_node", "refusal_node"):
                    msgs = node_output.get("messages", [])
                    if msgs and isinstance(msgs[-1], AIMessage):
                        ai_msg = msgs[-1]
                        if getattr(ai_msg, "tool_calls", None):
                            yield _sse_event(
                                "tool_call",
                                {
                                    "tools": [tc["name"] for tc in ai_msg.tool_calls],
                                    "elapsed_ms": now_ms,
                                },
                            )
                        else:
                            if ttft_ms is None:
                                ttft_ms = now_ms
                            final_state["answer"] = extract_ai_text(ai_msg.content)
                elif node_name == "verifier_node":
                    final_state["verification_passed"] = node_output.get("verification_passed", False)
                    final_state["citations"] = node_output.get("verified_citations", [])
                    yield _sse_event(
                        "verifier",
                        {
                            "verification_passed": final_state["verification_passed"],
                            "retries": node_output.get("verifier_retries", 0),
                            "elapsed_ms": now_ms,
                        },
                    )

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        store_semantic_cache(
            sanitized_query=pii_res.sanitized_text,
            query_vec=query_vec,
            intent=final_state.get("intent", "unknown"),
            verification_passed=final_state.get("verification_passed", False),
            response_data={
                "thread_id": req.thread_id,
                "intent": final_state.get("intent", "unknown"),
                "answer": final_state.get("answer", ""),
                "citations": final_state.get("citations", []),
                "pii_redacted": pii_res.had_pii,
                "pii_types": pii_res.redacted_types,
                "verification_passed": final_state.get("verification_passed", False),
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": total_ms,
            },
        )
        yield _sse_event(
            "final",
            {
                "thread_id": req.thread_id,
                "answer": final_state.get("answer", ""),
                "citations": final_state.get("citations", []),
                "verification_passed": final_state.get("verification_passed", False),
                "cache_hit": False,
                "ttft_ms": ttft_ms or total_ms,
                "total_ms": total_ms,
            },
        )
        yield _sse_event("done", {"status": "complete"})

    return StreamingResponse(event_generator(), media_type="text/event-stream")
