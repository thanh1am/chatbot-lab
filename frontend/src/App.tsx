import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getProvider, getTechniques, runEval, streamChat } from "./api";
import type {
  Conversation,
  EvalReport,
  Message,
  ProviderInfo,
  Technique,
  TraceItem,
} from "./types";
import { emptyConversation } from "./types";
import Sidebar from "./components/Sidebar";
import ChatPanel from "./components/ChatPanel";
import TracePanel from "./components/TracePanel";
import EvalPanel from "./components/EvalPanel";

let counter = 0;
const nextId = (prefix: string) => `${prefix}-${++counter}`;

export default function App() {
  const [techniques, setTechniques] = useState<Technique[]>([]);
  const [groups, setGroups] = useState<string[]>([]);
  const [provider, setProvider] = useState<ProviderInfo | null>(null);
  const [selected, setSelected] = useState("chat");
  const [convs, setConvs] = useState<Record<string, Conversation>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showTrace, setShowTrace] = useState(true);
  const [evalOpen, setEvalOpen] = useState(false);
  const [evalBusy, setEvalBusy] = useState(false);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const [catalogue, info] = await Promise.all([getTechniques(), getProvider()]);
        if (!alive) return;
        setTechniques(catalogue.techniques);
        setGroups(catalogue.groups);
        setProvider(info);
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      alive = false;
      abortRef.current?.abort();
    };
  }, []);

  const technique = useMemo(
    () => techniques.find((item) => item.id === selected),
    [techniques, selected],
  );
  const conv = convs[selected] ?? emptyConversation();

  const patch = useCallback((id: string, updater: (current: Conversation) => Conversation) => {
    setConvs((prev) => ({ ...prev, [id]: updater(prev[id] ?? emptyConversation()) }));
  }, []);

  const addTrace = useCallback(
    (id: string, item: Omit<TraceItem, "id" | "at">) => {
      patch(id, (current) => ({
        ...current,
        trace: [...current.trace, { ...item, id: nextId("t"), at: Date.now() }],
      }));
    },
    [patch],
  );

  const runStream = useCallback(
    async (techniqueId: string, assistantId: string, path: string, payload: unknown) => {
      setBusy(true);
      setError(null);
      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await streamChat(
          path,
          payload,
          (event, data) => {
            switch (event) {
              case "start":
                patch(techniqueId, (current) => ({
                  ...current,
                  threadId: data.thread_id ?? current.threadId,
                }));
                break;
              case "step":
                addTrace(techniqueId, {
                  kind: "step",
                  label: data.node ?? "node",
                  detail: data.detail,
                  status: data.status,
                });
                break;
              case "token":
                patch(techniqueId, (current) => ({
                  ...current,
                  messages: current.messages.map((message) =>
                    message.id === assistantId
                      ? { ...message, text: message.text + (data.text ?? "") }
                      : message,
                  ),
                }));
                break;
              case "tool":
                addTrace(techniqueId, {
                  kind: "tool",
                  label: `tool · ${data.name}`,
                  detail:
                    data.status === "running"
                      ? JSON.stringify(data.args ?? {})
                      : String(data.result ?? ""),
                  status: data.status,
                });
                break;
              case "sources":
                patch(techniqueId, (current) => ({
                  ...current,
                  sources: data.sources ?? [],
                  messages: current.messages.map((message) =>
                    message.id === assistantId
                      ? { ...message, sources: data.sources ?? [] }
                      : message,
                  ),
                }));
                break;
              case "guardrail":
                addTrace(techniqueId, {
                  kind: "guard",
                  label: `guard · ${data.stage}`,
                  detail: `${data.action}: ${data.detail ?? ""}`,
                  severity: data.severity,
                  status: data.action,
                });
                break;
              case "structured":
                patch(techniqueId, (current) => ({
                  ...current,
                  structured: data.value,
                  messages: current.messages.map((message) =>
                    message.id === assistantId
                      ? { ...message, structured: data.value }
                      : message,
                  ),
                }));
                break;
              case "profile":
                patch(techniqueId, (current) => ({ ...current, profile: data.facts ?? {} }));
                break;
              case "approval_required":
                patch(techniqueId, (current) => ({
                  ...current,
                  approval: { tool: data.tool, args: data.args, prompt: data.prompt },
                }));
                addTrace(techniqueId, {
                  kind: "approval",
                  label: `approval · ${data.tool}`,
                  detail: "graph đang dừng chờ quyết định",
                  status: "waiting",
                });
                break;
              case "final":
                patch(techniqueId, (current) => ({
                  ...current,
                  meta: data.meta ?? {},
                  messages: current.messages.map((message) =>
                    message.id === assistantId
                      ? { ...message, meta: data.meta ?? {} }
                      : message,
                  ),
                }));
                break;
              case "error":
                setError(String(data.message ?? "Lỗi không rõ"));
                addTrace(techniqueId, {
                  kind: "info",
                  label: "error",
                  detail: String(data.message ?? ""),
                  status: "error",
                });
                break;
              default:
                break;
            }
          },
          controller.signal,
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        abortRef.current = null;
        setBusy(false);
      }
    },
    [addTrace, patch],
  );

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || busy) return;
      const techniqueId = selected;
      const userMessage: Message = { id: nextId("u"), role: "user", text: trimmed };
      const assistantId = nextId("a");
      const threadId = convs[techniqueId]?.threadId;

      patch(techniqueId, (current) => ({
        ...current,
        approval: undefined,
        messages: [...current.messages, userMessage, { id: assistantId, role: "assistant", text: "" }],
      }));

      await runStream(techniqueId, assistantId, "/api/chat", {
        technique: techniqueId,
        message: trimmed,
        thread_id: threadId,
        user_id: "demo-user",
      });
    },
    [busy, convs, patch, runStream, selected],
  );

  const decide = useCallback(
    async (approved: boolean) => {
      if (busy) return;
      const techniqueId = selected;
      const threadId = convs[techniqueId]?.threadId;
      if (!threadId) return;
      const assistantId = nextId("a");
      patch(techniqueId, (current) => ({
        ...current,
        approval: undefined,
        messages: [...current.messages, { id: assistantId, role: "assistant", text: "" }],
      }));
      await runStream(techniqueId, assistantId, "/api/chat/resume", {
        thread_id: threadId,
        approved,
        technique: "hitl",
        user_id: "demo-user",
      });
    },
    [busy, convs, patch, runStream, selected],
  );

  const doEval = useCallback(async (techniqueId?: string) => {
    setEvalOpen(true);
    setEvalBusy(true);
    setEvalError(null);
    setEvalReport(null);
    try {
      setEvalReport(await runEval(techniqueId));
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : String(err));
    } finally {
      setEvalBusy(false);
    }
  }, []);

  const resetConversation = useCallback(() => {
    setConvs((prev) => ({ ...prev, [selected]: emptyConversation() }));
  }, [selected]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CL</div>
          <div>
            <h1>Chatbot Lab</h1>
            <p>Mỗi kỹ thuật là một graph LangGraph, cùng một giao thức SSE.</p>
          </div>
        </div>
        <div className="topbar-actions">
          {provider && (
            <span className={`chip ${provider.mock ? "chip-warn" : "chip-ok"}`} title={provider.base_url}>
              {provider.mock ? "mock (offline)" : `${provider.provider} · ${provider.model}`}
            </span>
          )}
          <button className="ghost" onClick={resetConversation} disabled={busy || !conv.messages.length}>
            Xoá hội thoại
          </button>
          <button className="ghost" onClick={() => setShowTrace((value) => !value)}>
            {showTrace ? "Ẩn trace" : "Hiện trace"}
          </button>
        </div>
      </header>

      <div className={`layout ${showTrace ? "" : "no-trace"}`}>
        <Sidebar
          groups={groups}
          techniques={techniques}
          selected={selected}
          disabled={busy}
          onSelect={setSelected}
          onEval={doEval}
        />

        <ChatPanel
          technique={technique}
          conversation={conv}
          busy={busy}
          error={error}
          onSend={send}
          onApprove={() => decide(true)}
          onReject={() => decide(false)}
        />

        {showTrace && <TracePanel conversation={conv} />}
      </div>

      {evalOpen && (
        <EvalPanel
          report={evalReport}
          busy={evalBusy}
          error={evalError}
          onClose={() => setEvalOpen(false)}
        />
      )}
    </div>
  );
}
