import { useEffect, useRef, useState } from "react";
import type { Conversation, Technique } from "../types";
import MarkdownLite from "./MarkdownLite";

interface Props {
  technique?: Technique;
  conversation: Conversation;
  busy: boolean;
  error: string | null;
  onSend: (text: string) => void;
  onApprove: () => void;
  onReject: () => void;
}

const META_LABELS: Record<string, string> = {
  route: "route",
  tools_used: "tools",
  retrieved: "retrieved",
  citations: "citations",
  writer_passes: "writer passes",
  decision: "decision",
  turns: "turns",
  blocked: "blocked",
  valid: "valid",
  attempts: "attempts",
  subtasks: "subtasks",
  branches: "branches",
};

function metaChips(meta?: Record<string, unknown>) {
  if (!meta) return [];
  const chips: string[] = [];
  for (const [key, label] of Object.entries(META_LABELS)) {
    const value = meta[key];
    if (value === undefined || value === null || value === "" || value === false) continue;
    if (Array.isArray(value)) {
      if (!value.length) continue;
      chips.push(`${label}: ${value.slice(0, 3).join(", ")}`);
    } else {
      chips.push(`${label}: ${String(value)}`);
    }
  }
  return chips;
}

export default function ChatPanel({
  technique,
  conversation,
  busy,
  error,
  onSend,
  onApprove,
  onReject,
}: Props) {
  const [draft, setDraft] = useState("");
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setDraft(technique?.sample ?? "");
  }, [technique?.id]);

  const lastText = conversation.messages[conversation.messages.length - 1]?.text ?? "";
  useEffect(() => {
    const node = listRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [conversation.messages.length, lastText, busy]);

  const send = () => {
    if (!draft.trim() || busy) return;
    onSend(draft);
    setDraft("");
  };

  return (
    <section className="chat">
      <header className="chat-header">
        <div>
          <h2>{technique?.title ?? "Chọn một kỹ thuật"}</h2>
          <p>{technique?.summary}</p>
        </div>
        <div className="tags">
          {technique?.tags.map((tag) => (
            <span key={tag} className="tag">
              {tag}
            </span>
          ))}
        </div>
      </header>

      <div className="messages" ref={listRef}>
        {!conversation.messages.length && (
          <div className="empty">
            <p className="empty-title">Thử ngay bằng câu mẫu</p>
            <button className="sample" onClick={() => setDraft(technique?.sample ?? "")}>
              {technique?.sample}
            </button>
            <p className="hint">
              Mọi kỹ thuật dùng chung một giao thức SSE: <code>step</code>, <code>token</code>,{" "}
              <code>tool</code>, <code>sources</code>, <code>guardrail</code>, <code>final</code>.
            </p>
          </div>
        )}

        {conversation.messages.map((message) => (
          <article key={message.id} className={`bubble ${message.role}`}>
            <div className="bubble-role">{message.role === "user" ? "Bạn" : "Assistant"}</div>
            {message.role === "assistant" ? (
              <>
                {message.text ? <MarkdownLite text={message.text} /> : <span className="typing">…</span>}
                {!!metaChips(message.meta).length && (
                  <div className="meta-chips">
                    {metaChips(message.meta).map((chip) => (
                      <span key={chip} className="meta-chip">
                        {chip}
                      </span>
                    ))}
                  </div>
                )}
                {!!message.sources?.length && (
                  <div className="sources">
                    {message.sources.map((source, index) => (
                      <details key={source.id} className="source">
                        <summary>
                          <span className="source-index">[{index + 1}]</span> {source.title}
                          <span className="source-score">{source.score.toFixed(2)}</span>
                        </summary>
                        <p>{source.snippet}</p>
                      </details>
                    ))}
                  </div>
                )}
                {message.structured && (
                  <div className="structured">
                    {Object.entries(message.structured).map(([key, value]) => (
                      <div key={key} className="structured-row">
                        <span>{key}</span>
                        <code>
                          {value === null || value === undefined
                            ? "—"
                            : Array.isArray(value)
                              ? value.join(", ") || "—"
                              : String(value)}
                        </code>
                      </div>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <MarkdownLite text={message.text} />
            )}
          </article>
        ))}
      </div>

      {conversation.approval && (
        <div className="approval">
          <div className="approval-head">
            <span className="approval-badge">Cần phê duyệt</span>
            <strong>{conversation.approval.tool}</strong>
          </div>
          <p>{conversation.approval.prompt}</p>
          <pre>{JSON.stringify(conversation.approval.args ?? {}, null, 2)}</pre>
          <div className="approval-actions">
            <button className="primary" onClick={onApprove} disabled={busy}>
              Duyệt &amp; chạy
            </button>
            <button className="danger" onClick={onReject} disabled={busy}>
              Từ chối
            </button>
          </div>
        </div>
      )}

      {error && <div className="error">{error}</div>}

      <div className="composer">
        <textarea
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              send();
            }
          }}
          placeholder="Nhập câu hỏi… (Enter để gửi, Shift+Enter xuống dòng)"
          rows={3}
          disabled={busy}
        />
        <button className="primary send" onClick={send} disabled={busy || !draft.trim()}>
          {busy ? "Đang chạy…" : "Gửi"}
        </button>
      </div>
    </section>
  );
}
