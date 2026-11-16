import type { Conversation } from "../types";

interface Props {
  conversation: Conversation;
}

const KIND_ICON: Record<string, string> = {
  step: "→",
  tool: "⚙",
  guard: "⛨",
  approval: "✋",
  info: "i",
};

export default function TracePanel({ conversation }: Props) {
  const { trace, meta, profile, structured } = conversation;

  return (
    <aside className="trace">
      <header className="trace-header">
        <h2>Trace</h2>
        <span className="hint">{trace.length} sự kiện</span>
      </header>

      <div className="trace-list">
        {!trace.length && <p className="hint">Chạy một kỹ thuật để xem từng bước của graph.</p>}
        {trace.map((item) => (
          <div key={item.id} className={`trace-item kind-${item.kind}`}>
            <div className="trace-line">
              <span className="trace-icon">{KIND_ICON[item.kind] ?? "•"}</span>
              <span className="trace-label">{item.label}</span>
              {item.status && <span className={`trace-status ${item.status}`}>{item.status}</span>}
            </div>
            {item.detail && <p className="trace-detail">{item.detail}</p>}
          </div>
        ))}
      </div>

      {!!profile && !!Object.keys(profile).length && (
        <section className="trace-section">
          <h3>Long-term memory</h3>
          <div className="kv">
            {Object.entries(profile).map(([key, value]) => (
              <div key={key} className="kv-row">
                <span>{key}</span>
                <code>{String(value)}</code>
              </div>
            ))}
          </div>
        </section>
      )}

      {!!structured && (
        <section className="trace-section">
          <h3>Structured output</h3>
          <pre>{JSON.stringify(structured, null, 2)}</pre>
        </section>
      )}

      {!!meta && !!Object.keys(meta).length && (
        <section className="trace-section">
          <h3>Final meta</h3>
          <pre>{JSON.stringify(meta, null, 2)}</pre>
        </section>
      )}
    </aside>
  );
}
