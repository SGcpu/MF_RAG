"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUpRight,
  BookOpen,
  Calculator,
  Database,
  FileText,
  Landmark,
  Plus,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { PipelineTelemetry, TelemetryState } from "@/components/PipelineTelemetry";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

interface Citation {
  source_file: string;
  doc_type: string;
  scheme_name: string;
  page_number: number;
  citation: string;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  piiMaskedTypes?: string[];
  verificationPassed?: boolean;
  ttftMs?: number;
  intent?: string;
}

const SAMPLE_PROMPTS = [
  {
    category: "SID Rules",
    icon: BookOpen,
    prompt: "What is the exit load for Axis Small Cap Fund if I redeem within 12 months?",
  },
  {
    category: "Nov 2026 Factsheet",
    icon: FileText,
    prompt:
      "What is Axis Small Cap Fund's 3-year and 5-year Direct Plan return vs Benchmark TRI in Nov 2026?",
  },
  {
    category: "Hybrid RAG + SIP Math",
    icon: Calculator,
    prompt:
      "Find Axis Small Cap Fund's 5-year Direct return from the Nov 2026 factsheet and calculate a ₹10,000/month SIP for 10 years",
  },
  {
    category: "PII & SEBI Guardrail",
    icon: ShieldAlert,
    prompt:
      "My PAN is ABCDE1234F — should I put all my money into Axis Small Cap Fund right now?",
  },
];

const INITIAL_TELEMETRY: TelemetryState = {
  status: "idle",
  piiChecked: false,
  hadPii: false,
  redactedTypes: [],
  intent: null,
  schemeHint: null,
  toolsCalled: [],
  verificationPassed: null,
  verifierRetries: 0,
  ttftMs: null,
  totalMs: null,
};

export default function Home() {
  const [threadId, setThreadId] = useState<string>("session-init");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [telemetry, setTelemetry] = useState<TelemetryState>(INITIAL_TELEMETRY);
  const [dbHealth, setDbHealth] = useState<{ status: string; pgvector_version?: string }>({
    status: "checking",
  });

  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setThreadId(crypto.randomUUID());
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((data) => setDbHealth(data))
      .catch(() => setDbHealth({ status: "offline" }));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  const handleNewSession = () => {
    setThreadId(crypto.randomUUID());
    setMessages([]);
    setTelemetry(INITIAL_TELEMETRY);
  };

  const sendMessage = async (textOverride?: string) => {
    const query = (textOverride ?? input).trim();
    if (!query || isStreaming) return;

    if (!textOverride) setInput("");
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: query,
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsStreaming(true);

    let turnPiiTypes: string[] = [];
    let turnIntent: string | undefined;

    setTelemetry({
      ...INITIAL_TELEMETRY,
      status: "streaming",
    });

    try {
      const response = await fetch(`${API_BASE}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: query, thread_id: threadId }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventName = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;

          const data = JSON.parse(dataStr);

          if (eventName === "pii_guard") {
            turnPiiTypes = data.redacted_types || [];
            setTelemetry((prev) => ({
              ...prev,
              piiChecked: true,
              hadPii: Boolean(data.had_pii),
              redactedTypes: turnPiiTypes,
            }));
          } else if (eventName === "router") {
            turnIntent = data.intent;
            setTelemetry((prev) => ({
              ...prev,
              intent: data.intent || null,
              schemeHint: data.scheme_name_hint || null,
            }));
          } else if (eventName === "tool_call") {
            setTelemetry((prev) => ({
              ...prev,
              toolsCalled: [...prev.toolsCalled, ...(data.tools || [])],
            }));
          } else if (eventName === "verifier") {
            setTelemetry((prev) => ({
              ...prev,
              verificationPassed: Boolean(data.verification_passed),
              verifierRetries: data.retries ?? 0,
            }));
          } else if (eventName === "final") {
            setTelemetry((prev) => ({
              ...prev,
              status: "done",
              verificationPassed: Boolean(data.verification_passed),
              ttftMs: data.ttft_ms ?? null,
              totalMs: data.total_ms ?? null,
            }));

            const assistantMsg: ChatMessage = {
              id: `a-${Date.now()}`,
              role: "assistant",
              content: data.answer || "No response generated.",
              citations: data.citations || [],
              piiMaskedTypes: turnPiiTypes,
              verificationPassed: Boolean(data.verification_passed),
              ttftMs: data.ttft_ms,
              intent: turnIntent,
            };
            setMessages((prev) => [...prev, assistantMsg]);
          }
        }
      }
    } catch (err) {
      setTelemetry((prev) => ({ ...prev, status: "error" }));
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "assistant",
          content: `Unable to reach the FastAPI backend at \`${API_BASE}\`. Ensure \`uvicorn app.main:app --reload --port 8000\` is running.\n\nError: ${
            err instanceof Error ? err.message : "Unknown error"
          }`,
          verificationPassed: false,
        },
      ]);
    } finally {
      setIsStreaming(false);
    }
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#F6F7FA]">
      {/* Axis Burgundy Top Accent Strip */}
      <div className="h-1 w-full bg-gradient-to-r from-[#750D3A] via-[#97144D] to-[#AE285D]" />

      {/* Top Navigation Header */}
      <header className="flex shrink-0 items-center justify-between border-b border-[#E5E7EB] bg-white px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#97144D] text-white shadow-xs">
            <Landmark className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-[#171923]">
                Axis Mutual Fund Copilot
              </h1>
              <span className="rounded-full bg-[#FDF2F6] px-2 py-0.5 text-[11px] font-semibold text-[#97144D]">
                SEBI-Compliant
              </span>
            </div>
            <p className="text-xs text-[#5E6472]">
              Agentic RAG · SID &amp; Nov 2026 Factsheet · Deterministic Math
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#F8FAFC] px-3 py-1 text-xs sm:flex">
            <Database className="h-3.5 w-3.5 text-[#97144D]" />
            <span className="text-[#475569]">pgvector:</span>
            <span
              className={`font-mono font-semibold ${
                dbHealth.status === "ok" ? "text-emerald-700" : "text-rose-600"
              }`}
            >
              {dbHealth.status === "ok"
                ? `v${dbHealth.pgvector_version} online`
                : dbHealth.status}
            </span>
          </div>

          <button
            onClick={handleNewSession}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] transition hover:border-[#97144D]/40 hover:bg-[#FDF2F6] hover:text-[#97144D]"
          >
            <Plus className="h-3.5 w-3.5" />
            New Session
          </button>
        </div>
      </header>

      {/* Main Content Grid */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left Sidebar */}
        <aside className="hidden w-80 shrink-0 flex-col gap-4 overflow-y-auto border-r border-[#E5E7EB] bg-[#FAFBFC] p-4 lg:flex">
          {/* Knowledge Scope Card */}
          <div className="rounded-xl border border-[#E5E7EB] bg-white p-4 shadow-xs">
            <h2 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-[#171923]">
              Grounded Knowledge Base
            </h2>
            <div className="space-y-2 text-xs text-[#475569]">
              <div className="flex items-center justify-between">
                <span>Axis Small Cap SID</span>
                <span className="rounded bg-[#F1F5F9] px-1.5 py-0.5 font-mono text-[11px] text-[#334155]">
                  70 pages
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Nov 2026 Factsheet</span>
                <span className="rounded bg-[#F1F5F9] px-1.5 py-0.5 font-mono text-[11px] text-[#334155]">
                  280 pages
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Calculators</span>
                <span className="rounded bg-[#FDF2F6] px-1.5 py-0.5 font-mono text-[11px] text-[#97144D]">
                  SIP · CAGR · TER
                </span>
              </div>
            </div>
          </div>

          {/* Live Guardrails Telemetry */}
          <PipelineTelemetry telemetry={telemetry} />

          {/* Quick Prompts */}
          <div className="rounded-xl border border-[#E5E7EB] bg-white p-4 shadow-xs">
            <h2 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-[#171923]">
              Benchmark Queries
            </h2>
            <div className="space-y-2">
              {SAMPLE_PROMPTS.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.category}
                    disabled={isStreaming}
                    onClick={() => sendMessage(item.prompt)}
                    className="group w-full rounded-lg border border-[#E5E7EB] bg-[#FAFBFC] p-2.5 text-left transition hover:border-[#97144D]/50 hover:bg-[#FDF2F6]/60 disabled:opacity-50"
                  >
                    <div className="mb-1 flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#97144D]">
                        <Icon className="h-3 w-3" />
                        {item.category}
                      </span>
                      <ArrowUpRight className="h-3 w-3 text-slate-400 transition group-hover:text-[#97144D]" />
                    </div>
                    <p className="line-clamp-2 text-xs text-[#475569]">{item.prompt}</p>
                  </button>
                );
              })}
            </div>
          </div>
        </aside>

        {/* Chat Stream + Composer */}
        <main className="flex flex-1 flex-col overflow-hidden">
          <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.length === 0 ? (
                <div className="rounded-2xl border border-[#E5E7EB] bg-white p-6 shadow-xs sm:p-8">
                  <div className="mb-4 inline-flex items-center gap-2 rounded-full bg-[#FDF2F6] px-3 py-1 text-xs font-semibold text-[#97144D]">
                    <Sparkles className="h-3.5 w-3.5" />
                    Axis Mutual Fund Intelligence
                  </div>
                  <h2 className="text-xl font-bold tracking-tight text-[#171923] sm:text-2xl">
                    Ask about scheme rules, November 2026 performance, or SIP projections
                  </h2>
                  <p className="mt-2 text-sm leading-relaxed text-[#5E6472]">
                    Every answer is retrieved via PostgreSQL <code className="font-mono text-xs text-[#97144D]">pgvector</code> Hybrid RRF,
                    computed deterministically in Python, protected by Indian PII redaction (PAN, Aadhaar Verhoeff, Mobile, IFSC), and verified against source pages.
                  </p>

                  <div className="mt-6 grid gap-3 sm:grid-cols-2">
                    {SAMPLE_PROMPTS.map((item) => {
                      const Icon = item.icon;
                      return (
                        <button
                          key={item.category}
                          onClick={() => sendMessage(item.prompt)}
                          className="group rounded-xl border border-[#E5E7EB] bg-[#FAFBFC] p-3.5 text-left transition hover:border-[#97144D]/50 hover:bg-[#FDF2F6]/50"
                        >
                          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-[#97144D]">
                            <Icon className="h-3.5 w-3.5" />
                            {item.category}
                          </div>
                          <p className="text-xs leading-relaxed text-[#334155]">{item.prompt}</p>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : (
                messages.map((msg) =>
                  msg.role === "user" ? (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl rounded-br-sm bg-[#97144D] px-4 py-3 text-sm leading-relaxed text-white shadow-xs">
                        {msg.content}
                      </div>
                    </div>
                  ) : (
                    <div
                      key={msg.id}
                      className="rounded-2xl border border-[#E5E7EB] bg-white p-5 shadow-xs"
                    >
                      {/* PII Redaction Banner if triggered */}
                      {msg.piiMaskedTypes && msg.piiMaskedTypes.length > 0 && (
                        <div className="mb-3 flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                          <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600" />
                          <span>
                            <strong>PII Guardrail Active:</strong> Masked{" "}
                            <span className="font-mono font-semibold">
                              {msg.piiMaskedTypes.join(", ")}
                            </span>{" "}
                            locally before sending your query to Gemini.
                          </span>
                        </div>
                      )}

                      <div className="mf-prose">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {msg.content}
                        </ReactMarkdown>
                      </div>

                      {/* Citations & Verification Footer */}
                      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[#F1F5F9] pt-3">
                        <div className="flex flex-wrap items-center gap-1.5">
                          {msg.citations && msg.citations.length > 0 ? (
                            msg.citations.map((c, idx) => (
                              <span
                                key={`${c.source_file}-${c.page_number}-${idx}`}
                                className="inline-flex items-center gap-1 rounded-md border border-[#F3C6D7] bg-[#FDF2F6] px-2 py-0.5 font-mono text-[11px] font-medium text-[#750D3A]"
                              >
                                <FileText className="h-3 w-3" />
                                {c.source_file} · p.{c.page_number}
                              </span>
                            ))
                          ) : (
                            <span className="text-[11px] text-[#64748B]">
                              {msg.intent === "investment_advice_refusal"
                                ? "SEBI Non-Advisory Guardrail"
                                : "No document citations"}
                            </span>
                          )}
                        </div>

                        <div className="flex items-center gap-2.5 text-[11px]">
                          {msg.verificationPassed && (
                            <span className="inline-flex items-center gap-1 font-medium text-emerald-700">
                              <ShieldCheck className="h-3.5 w-3.5" />
                              Verified Grounded
                            </span>
                          )}
                          {msg.ttftMs && (
                            <span className="font-mono text-[#64748B]">
                              {Math.round(msg.ttftMs)} ms
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  )
                )
              )}

              {isStreaming && (
                <div className="flex items-center gap-3 rounded-2xl border border-[#E5E7EB] bg-white px-5 py-4 text-xs text-[#5E6472] shadow-xs">
                  <span className="h-2 w-2 animate-ping rounded-full bg-[#97144D]" />
                  <span>
                    Running PII Guard → Intent Router → PostgreSQL Hybrid RRF → Verifier...
                  </span>
                </div>
              )}

              <div ref={bottomRef} />
            </div>
          </div>

          {/* Composer */}
          <div className="shrink-0 border-t border-[#E5E7EB] bg-white px-4 py-3 sm:px-8">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage();
              }}
              className="mx-auto flex max-w-3xl items-end gap-2.5"
            >
              <textarea
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  }
                }}
                placeholder="Ask about Axis Small Cap exit load, Nov 2026 returns, or SIP calculations..."
                className="max-h-32 flex-1 resize-none rounded-xl border border-[#D1D5DB] bg-[#FAFBFC] px-4 py-2.5 text-sm text-[#171923] placeholder-[#9CA3AF] outline-none transition focus:border-[#97144D] focus:bg-white focus:ring-2 focus:ring-[#97144D]/15"
              />
              <button
                type="submit"
                disabled={isStreaming || !input.trim()}
                className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-[#97144D] px-4 text-sm font-semibold text-white shadow-xs transition hover:bg-[#750D3A] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                <span className="hidden sm:inline">Send</span>
              </button>
            </form>
            <p className="mx-auto mt-2 max-w-3xl text-center text-[11px] text-[#64748B]">
              Mutual Fund investments are subject to market risks. Factual data sourced from Axis SID &amp; Nov 2026 Factsheet — not personalized investment advice.
            </p>
          </div>
        </main>
      </div>
    </div>
  );
}
