from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from app.core.agent import extract_ai_text, get_agent
from app.db import check_db_health, close_pool, get_pool


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize PostgreSQL pool on startup and close cleanly on shutdown."""
    get_pool()
    get_agent()
    yield
    close_pool()


app = FastAPI(
    title="Axis Mutual Fund Agentic RAG & BFSI Guardrails",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    latency_ms: float


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/health")
def health() -> dict[str, str]:
    return check_db_health()


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    t0 = time.perf_counter()
    agent = get_agent()
    config = {"configurable": {"thread_id": req.thread_id}}
    result = agent.invoke({"messages": [HumanMessage(content=req.message)]}, config=config)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    last_msg = result["messages"][-1]
    answer = extract_ai_text(last_msg.content) if isinstance(last_msg, AIMessage) else ""

    return ChatResponse(
        thread_id=req.thread_id,
        intent=result.get("intent", "unknown"),
        answer=answer,
        citations=result.get("verified_citations", []),
        pii_redacted=result.get("pii_had_pii", False),
        pii_types=result.get("pii_redacted_types", []),
        verification_passed=result.get("verification_passed", False),
        latency_ms=elapsed_ms,
    )


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Stream node progress, PII notices, tool events, TTFT, and final verified answer via SSE."""
    agent = get_agent()
    config = {"configurable": {"thread_id": req.thread_id}}

    def event_generator():
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        final_state: dict = {}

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
                    yield _sse_event(
                        "router",
                        {
                            "intent": node_output.get("intent"),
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
        yield _sse_event(
            "final",
            {
                "thread_id": req.thread_id,
                "answer": final_state.get("answer", ""),
                "citations": final_state.get("citations", []),
                "verification_passed": final_state.get("verification_passed", False),
                "ttft_ms": ttft_ms or total_ms,
                "total_ms": total_ms,
            },
        )
        yield _sse_event("done", {"status": "complete"})

    return StreamingResponse(event_generator(), media_type="text/event-stream")
