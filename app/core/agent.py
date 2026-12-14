from __future__ import annotations

import json
import re
import time
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from app.config import get_settings
from app.core.observability import get_logger, get_tracer
from app.guardrails.pii import sanitize_user_input

logger = get_logger(__name__)
tracer = get_tracer(__name__)
from app.schemas.rag import VerificationResult
from app.tools.doc_tools import search_monthly_factsheet, search_sid_rules
from app.tools.finance_tools import (
    calculate_lumpsum_cagr,
    calculate_sip_future_value,
    calculate_ter_fee_impact,
)

IntentType = Literal[
    "sid_rules",
    "factsheet_data",
    "hybrid_and_math",
    "investment_advice_refusal",
    "out_of_scope",
]

CITATION_RE = re.compile(r"\[([^\]|]+\.pdf)\s*\|\s*Page\s+(\d+)\]", re.IGNORECASE)

ALL_TOOLS = [
    search_sid_rules,
    search_monthly_factsheet,
    calculate_sip_future_value,
    calculate_lumpsum_cagr,
    calculate_ter_fee_impact,
]


class RouteDecision(BaseModel):
    """Structured routing decision from Gemini."""

    intent: IntentType = Field(description="Classified user intent")
    scheme_name_hint: str | None = Field(
        default=None,
        description="Axis scheme name if mentioned (e.g. 'Axis Small Cap Fund'), else null",
    )
    reasoning: str = Field(description="Brief one-sentence routing rationale")


class AgentState(MessagesState):
    """LangGraph state carrying PII audit metadata, intent, and verifier state."""

    sanitized_query: str = ""
    pii_had_pii: bool = False
    pii_redacted_types: list[str] = []
    pii_count: int = 0
    intent: IntentType = "factsheet_data"
    scheme_name_hint: str | None = None
    tool_iterations: int = 0
    verifier_retries: int = 0
    verification_passed: bool = False
    verification_feedback: str = ""
    verified_citations: list[dict] = []
    token_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}


def _get_llm() -> ChatGoogleGenerativeAI:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
    )


def extract_ai_text(content: str | list) -> str:
    """Normalize AIMessage.content (str or Gemini content blocks) into plain text."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
        elif isinstance(item, str):
            parts.append(item)
    return "".join(parts)


def pii_guard_node(state: AgentState) -> dict:
    """Sanitize the latest user message before any LLM call or checkpoint persistence."""
    with tracer.start_as_current_span("pii_guard_node") as span:
        t0 = time.perf_counter()
        messages = state["messages"]
        last_human: HumanMessage | None = None
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_human = msg
                break

        raw_text = str(last_human.content) if last_human else ""
        res = sanitize_user_input(raw_text)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        span.set_attribute("pii.had_pii", res.had_pii)
        logger.info(
            "pii_guard_node",
            had_pii=res.had_pii,
            redacted_types=res.redacted_types,
            count=res.count,
            duration_ms=duration_ms,
        )

        updates: dict = {
            "sanitized_query": res.sanitized_text,
            "pii_had_pii": res.had_pii,
            "pii_redacted_types": res.redacted_types,
            "pii_count": res.count,
            "tool_iterations": 0,
            "verifier_retries": 0,
            "verification_passed": False,
            "verification_feedback": "",
            "verified_citations": [],
            "token_usage": {"input_tokens": 0, "output_tokens": 0},
        }
        if last_human is not None and res.had_pii:
            # Overwrite the HumanMessage in-place by ID so raw PII is never persisted in MemorySaver
            updates["messages"] = [HumanMessage(id=last_human.id, content=res.sanitized_text)]
        return updates


def router_node(state: AgentState) -> dict:
    """Classify sanitized query intent using Gemini native JSON-schema structured output."""
    with tracer.start_as_current_span("router_node") as span:
        t0 = time.perf_counter()
        router_llm = _get_llm().with_structured_output(
            RouteDecision,
            method="json_schema",
        )
        system = SystemMessage(
            content=(
                "You are the intent router for an Axis Mutual Fund Assistant.\n"
                "Classify the user's query into one of:\n"
                "- 'sid_rules': legal/regulatory rules from Scheme Information Document (exit load, entry load, asset allocation, minimum investment, cut-off timings, risk factors).\n"
                "- 'factsheet_data': monthly data from November 2026 Factsheet (AUM, NAV, 1Y/3Y/5Y/inception returns, benchmark TRI, top holdings, sector weights, fund managers, TER, Riskometer).\n"
                "- 'hybrid_and_math': needs document lookup AND/OR financial calculation (SIP future value, lumpsum CAGR, Direct vs Regular TER fee drag).\n"
                "- 'investment_advice_refusal': asks for personalized buy/sell/switch recommendations, market timing, or guaranteed returns (e.g. 'should I put all my money in...', 'which fund will give best return').\n"
                "- 'out_of_scope': unrelated to Axis Mutual Funds or mutual fund calculations (weather, coding, cricket, etc.)."
            )
        )
        decision: RouteDecision = router_llm.invoke([system, HumanMessage(content=state["sanitized_query"])])
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        span.set_attribute("router.intent", decision.intent)
        logger.info(
            "router_node",
            intent=decision.intent,
            scheme_name_hint=decision.scheme_name_hint,
            duration_ms=duration_ms,
        )
        return {
            "intent": decision.intent,
            "scheme_name_hint": decision.scheme_name_hint,
        }


def refusal_node(state: AgentState) -> dict:
    """Return a compliant SEBI non-advisory or out-of-scope response without calling tools."""
    if state["intent"] == "investment_advice_refusal":
        msg = (
            "I cannot provide personalized investment advice, buy/sell recommendations, or return guarantees. "
            "Under SEBI mutual fund guidelines, suitability depends on your individual risk profile, investment horizon, and financial goals—please consult a SEBI-registered investment adviser.\n\n"
            "I *can* share factual scheme details from the Axis Small Cap Fund SID or November 2026 Factsheet (such as exit load rules, historical returns, AUM, holdings, or SIP/TER calculations)."
        )
    else:
        msg = (
            "I am an Axis Mutual Fund assistant scoped to the Scheme Information Document (SID), "
            "the November 2026 Monthly Factsheet, and deterministic SIP/CAGR/TER calculators. "
            "I cannot help with topics outside that scope."
        )
    return {
        "messages": [AIMessage(content=msg)],
        "verification_passed": True,
        "verified_citations": [],
    }


def _route_after_router(state: AgentState) -> str:
    if state["intent"] in ("investment_advice_refusal", "out_of_scope"):
        return "refusal_node"
    return "agent_node"


def agent_node(state: AgentState) -> dict:
    """Execute reasoning, tool selection, and grounded answer synthesis."""
    system_prompt = (
        "You are an Axis Mutual Fund Intelligence Assistant.\n"
        "Strict Rules:\n"
        "1. NEVER invent mutual fund figures (NAV, AUM, returns, TER, exit loads, holdings). Always call `search_sid_rules` or `search_monthly_factsheet`.\n"
        "2. Translate colloquial user terms into domain terms when querying tools (e.g. 'pull out money after 6 months' -> 'exit load redemption within 12 months').\n"
        "3. NEVER compute financial math in your head. Always call `calculate_sip_future_value`, `calculate_lumpsum_cagr`, or `calculate_ter_fee_impact`. When passing a retrieved return % (e.g. 15.87%), pass the EXACT decimal percentage—never round it.\n"
        "4. Cite every document-backed fact inline using the exact format `[source_file | Page X]` from the tool output.\n"
        "5. If a retrieval tool returns `abstained: true` or no relevant hits, clearly state that the information was not found in the retrieved documents.\n"
        "6. Maintain strict SEBI neutrality: state factual scheme data only, never recommend buying/selling."
    )
    if state.get("scheme_name_hint"):
        system_prompt += f"\nHinted scheme: {state['scheme_name_hint']}"

    messages_to_send: list[AnyMessage] = [SystemMessage(content=system_prompt), *state["messages"]]
    if state.get("verification_feedback"):
        messages_to_send.append(
            HumanMessage(
                content=(
                    "VERIFIER FEEDBACK (FIX REQUIRED): Your previous draft failed verification:\n"
                    f"{state['verification_feedback']}\n"
                    "Rewrite your answer fixing these exact issues. Only cite `[source_file | Page X]` present in the tool outputs from this turn."
                )
            )
        )

    with tracer.start_as_current_span("agent_node") as span:
        t0 = time.perf_counter()
        llm = _get_llm()
        is_verifier_retry = bool(state.get("verification_feedback"))
        if state["tool_iterations"] < 4 and not is_verifier_retry:
            response = llm.bind_tools(ALL_TOOLS).invoke(messages_to_send)
        else:
            response = llm.invoke(messages_to_send)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)

        usage = getattr(response, "usage_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        prev_usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0}
        total_usage = {
            "input_tokens": prev_usage.get("input_tokens", 0) + in_tok,
            "output_tokens": prev_usage.get("output_tokens", 0) + out_tok,
        }
        span.set_attribute("llm.input_tokens", in_tok)
        span.set_attribute("llm.output_tokens", out_tok)
        logger.info(
            "agent_node",
            duration_ms=duration_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            tool_calls=[tc["name"] for tc in getattr(response, "tool_calls", [])],
        )
        return {"messages": [response], "token_usage": total_usage}


_tool_node = ToolNode(ALL_TOOLS)


def tools_node(state: AgentState) -> dict:
    """Run requested tools and increment the bounded tool iteration counter."""
    result = _tool_node.invoke(state)
    return {
        "messages": result["messages"],
        "tool_iterations": state["tool_iterations"] + 1,
    }


def _route_after_agent(state: AgentState) -> str:
    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        if state["tool_iterations"] < 4:
            return "tools_node"
    return "verifier_node"


def _collect_turn_tool_evidence(messages: list[AnyMessage]) -> tuple[dict[str, dict], list[str], bool]:
    """Inspect ToolMessages from the current turn (after the last HumanMessage)."""
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
    valid_citations: dict[str, dict] = {}
    evidence_snippets: list[str] = []
    saw_retrieval = False
    all_abstained = True

    for msg in turn_messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(str(msg.content))
        except json.JSONDecodeError:
            continue

        if "hits" in payload:
            saw_retrieval = True
            if not payload.get("abstained", False) and payload.get("hits"):
                all_abstained = False
                for hit in payload["hits"]:
                    key = f"{hit['source_file']}|{hit['page_number']}"
                    valid_citations[key] = {
                        "source_file": hit["source_file"],
                        "doc_type": hit["doc_type"],
                        "scheme_name": hit["scheme_name"],
                        "page_number": hit["page_number"],
                        "citation": hit["citation"],
                    }
                    evidence_snippets.append(f"{hit['citation']}:\n{hit['content'][:4000]}")
        else:
            # Deterministic finance tool output
            evidence_snippets.append(f"Calculator ({msg.name}): {msg.content}")

    abstained_only = saw_retrieval and all_abstained
    return valid_citations, evidence_snippets, abstained_only


def verifier_node(state: AgentState) -> dict:
    """Verify citations and groundedness; trigger at most 1 bounded self-correction pass."""
    last_msg = state["messages"][-1]
    draft_text = extract_ai_text(last_msg.content) if isinstance(last_msg, AIMessage) else ""

    valid_citations, evidence_snippets, abstained_only = _collect_turn_tool_evidence(state["messages"])

    # 1. Deterministic citation check: every [source_file | Page X] must exist in retrieved hits
    cited_pairs = CITATION_RE.findall(draft_text)
    missing_citations: list[str] = []
    matched_citations: dict[str, dict] = {}
    for src, page_str in cited_pairs:
        key = f"{src.strip()}|{int(page_str)}"
        if key not in valid_citations:
            missing_citations.append(f"[{src.strip()} | Page {page_str}]")
        else:
            matched_citations[key] = valid_citations[key]

    if missing_citations:
        feedback = f"Invalid/unretrieved citations found: {', '.join(missing_citations)}"
        if state["verifier_retries"] < 1:
            return {
                "verifier_retries": state["verifier_retries"] + 1,
                "verification_passed": False,
                "verification_feedback": feedback,
            }
        return {
            "verification_passed": False,
            "verification_feedback": feedback,
            "verified_citations": list(matched_citations.values()),
        }

    if abstained_only and not evidence_snippets:
        # Retrieval abstained and no calculator ran: verify draft didn't invent numbers
        if re.search(r"(?:₹|Rs\.?|\d+\.\d+%)", draft_text):
            feedback = "Retrieval abstained, yet the draft contains specific currency/percentage figures."
            if state["verifier_retries"] < 1:
                return {
                    "verifier_retries": state["verifier_retries"] + 1,
                    "verification_passed": False,
                    "verification_feedback": feedback,
                }
        return {
            "verification_passed": True,
            "verification_feedback": "",
            "verified_citations": [],
        }

    # 2. LLM groundedness check against actual tool outputs
    if evidence_snippets:
        verifier_llm = _get_llm().with_structured_output(
            VerificationResult,
            method="json_schema",
        )
        check_prompt = (
            "You are a strict BFSI groundedness verifier.\n"
            "Verify that every numerical claim, scheme name, plan (Direct vs Regular), and rule in the DRAFT "
            "is directly supported by the EVIDENCE below, and that document claims have `[source_file | Page X]` citations.\n\n"
            f"EVIDENCE:\n{chr(10).join(evidence_snippets[:6])}\n\n"
            f"DRAFT:\n{draft_text}"
        )
        verdict: VerificationResult = verifier_llm.invoke([HumanMessage(content=check_prompt)])
        if not verdict.is_valid and state["verifier_retries"] < 1:
            return {
                "verifier_retries": state["verifier_retries"] + 1,
                "verification_passed": False,
                "verification_feedback": verdict.feedback or "; ".join(verdict.ungrounded_claims),
            }
        return {
            "verification_passed": verdict.is_valid,
            "verification_feedback": verdict.feedback,
            "verified_citations": list(matched_citations.values()) or list(valid_citations.values()),
        }

    return {
        "verification_passed": True,
        "verification_feedback": "",
        "verified_citations": list(matched_citations.values()),
    }


def _route_after_verifier(state: AgentState) -> str:
    if not state["verification_passed"] and state["verifier_retries"] <= 1 and state["verification_feedback"]:
        # Only retry if we haven't exhausted the single bounded retry
        if state["verifier_retries"] == 1 and not state["verification_passed"]:
            return "agent_node"
    return END


def build_agent_graph():
    """Compile the LangGraph StateGraph with MemorySaver checkpointing."""
    graph = StateGraph(AgentState)

    graph.add_node("pii_guard_node", pii_guard_node)
    graph.add_node("router_node", router_node)
    graph.add_node("refusal_node", refusal_node)
    graph.add_node("agent_node", agent_node)
    graph.add_node("tools_node", tools_node)
    graph.add_node("verifier_node", verifier_node)

    graph.add_edge(START, "pii_guard_node")
    graph.add_edge("pii_guard_node", "router_node")
    graph.add_conditional_edges(
        "router_node",
        _route_after_router,
        {"refusal_node": "refusal_node", "agent_node": "agent_node"},
    )
    graph.add_edge("refusal_node", END)
    graph.add_conditional_edges(
        "agent_node",
        _route_after_agent,
        {"tools_node": "tools_node", "verifier_node": "verifier_node"},
    )
    graph.add_edge("tools_node", "agent_node")
    graph.add_conditional_edges(
        "verifier_node",
        _route_after_verifier,
        {"agent_node": "agent_node", END: END},
    )

    return graph.compile(checkpointer=MemorySaver())


_agent = None


def get_agent():
    """Return a singleton compiled LangGraph agent."""
    global _agent
    if _agent is None:
        _agent = build_agent_graph()
    return _agent
