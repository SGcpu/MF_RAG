"use client";

import {
  CheckCircle2,
  Clock,
  Cpu,
  Route,
  ShieldAlert,
  ShieldCheck,
  Wrench,
} from "lucide-react";

export interface TelemetryState {
  status: "idle" | "streaming" | "done" | "error";
  piiChecked: boolean;
  hadPii: boolean;
  redactedTypes: string[];
  intent: string | null;
  schemeHint: string | null;
  toolsCalled: string[];
  verificationPassed: boolean | null;
  verifierRetries: number;
  ttftMs: number | null;
  totalMs: number | null;
}

interface Props {
  telemetry: TelemetryState;
}

export function PipelineTelemetry({ telemetry }: Props) {
  const isIdle = telemetry.status === "idle";

  return (
    <div className="rounded-xl border border-[#E5E7EB] bg-white p-4 shadow-xs">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-[#97144D]" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#171923]">
            Live Guardrails & Pipeline
          </h3>
        </div>
        {telemetry.status === "streaming" && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#FDF2F6] px-2 py-0.5 text-[11px] font-medium text-[#97144D]">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#97144D]" />
            Running
          </span>
        )}
      </div>

      <div className="space-y-2.5 text-xs">
        {/* 1. PII Guard */}
        <div className="flex items-start justify-between gap-2 rounded-lg bg-[#F8FAFC] px-2.5 py-2">
          <div className="flex items-center gap-2 text-[#475569]">
            {telemetry.hadPii ? (
              <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-600" />
            ) : (
              <ShieldCheck
                className={`h-3.5 w-3.5 shrink-0 ${
                  telemetry.piiChecked ? "text-emerald-600" : "text-slate-400"
                }`}
              />
            )}
            <span className="font-medium text-[#1E293B]">1. PII Guard</span>
          </div>
          <span
            className={`font-mono text-[11px] ${
              telemetry.hadPii
                ? "font-semibold text-amber-700"
                : telemetry.piiChecked
                ? "text-emerald-700"
                : "text-slate-400"
            }`}
          >
            {isIdle && !telemetry.piiChecked
              ? "Waiting"
              : telemetry.hadPii
              ? `Masked: ${telemetry.redactedTypes.join(", ")}`
              : "Clean"}
          </span>
        </div>

        {/* 2. Intent Router */}
        <div className="flex items-start justify-between gap-2 rounded-lg bg-[#F8FAFC] px-2.5 py-2">
          <div className="flex items-center gap-2 text-[#475569]">
            <Route
              className={`h-3.5 w-3.5 shrink-0 ${
                telemetry.intent ? "text-[#97144D]" : "text-slate-400"
              }`}
            />
            <span className="font-medium text-[#1E293B]">2. Intent Router</span>
          </div>
          <span className="max-w-[130px] truncate font-mono text-[11px] text-[#334155]">
            {telemetry.intent || "Waiting"}
          </span>
        </div>

        {/* 3. Tools */}
        <div className="rounded-lg bg-[#F8FAFC] px-2.5 py-2">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-[#475569]">
              <Wrench
                className={`h-3.5 w-3.5 shrink-0 ${
                  telemetry.toolsCalled.length > 0 ? "text-[#97144D]" : "text-slate-400"
                }`}
              />
              <span className="font-medium text-[#1E293B]">3. RAG & Math Tools</span>
            </div>
            <span className="font-mono text-[11px] text-slate-500">
              {telemetry.toolsCalled.length > 0 ? `${telemetry.toolsCalled.length} called` : "—"}
            </span>
          </div>
          {telemetry.toolsCalled.length > 0 && (
            <div className="mt-1.5 flex flex-wrap gap-1">
              {telemetry.toolsCalled.map((toolName, i) => (
                <span
                  key={`${toolName}-${i}`}
                  className="rounded bg-[#FDF2F6] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#97144D]"
                >
                  {toolName}
                </span>
              ))}
            </div>
          )}
        </div>

        {/* 4. Verifier */}
        <div className="flex items-start justify-between gap-2 rounded-lg bg-[#F8FAFC] px-2.5 py-2">
          <div className="flex items-center gap-2 text-[#475569]">
            <CheckCircle2
              className={`h-3.5 w-3.5 shrink-0 ${
                telemetry.verificationPassed === true
                  ? "text-emerald-600"
                  : telemetry.verificationPassed === false
                  ? "text-amber-600"
                  : "text-slate-400"
              }`}
            />
            <span className="font-medium text-[#1E293B]">4. Verifier Node</span>
          </div>
          <span
            className={`font-mono text-[11px] ${
              telemetry.verificationPassed === true
                ? "font-semibold text-emerald-700"
                : telemetry.verificationPassed === false
                ? "text-amber-700"
                : "text-slate-400"
            }`}
          >
            {telemetry.verificationPassed === null
              ? "Waiting"
              : telemetry.verificationPassed
              ? `Verified (${telemetry.verifierRetries} retry)`
              : "Flagged"}
          </span>
        </div>
      </div>

      {/* Latency Footer */}
      {(telemetry.ttftMs !== null || telemetry.totalMs !== null) && (
        <div className="mt-3 flex items-center justify-between border-t border-[#F1F5F9] pt-2.5 text-[11px] text-[#64748B]">
          <span className="inline-flex items-center gap-1 font-mono">
            <Clock className="h-3 w-3 text-[#97144D]" />
            TTFT: {telemetry.ttftMs ? `${Math.round(telemetry.ttftMs)} ms` : "—"}
          </span>
          <span className="font-mono">
            Total: {telemetry.totalMs ? `${(telemetry.totalMs / 1000).toFixed(2)}s` : "—"}
          </span>
        </div>
      )}
    </div>
  );
}
