import type { EvalReport } from "../types";

interface Props {
  report: EvalReport | null;
  busy: boolean;
  error: string | null;
  onClose: () => void;
}

export default function EvalPanel({ report, busy, error, onClose }: Props) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(event) => event.stopPropagation()}>
        <header className="modal-header">
          <div>
            <h2>Evaluation</h2>
            <p className="hint">
              Golden set kiểm tra tính chất: có trích dẫn, tool đã chạy, guard chặn injection…
            </p>
          </div>
          <button className="ghost" onClick={onClose}>
            Đóng
          </button>
        </header>

        {busy && <p className="hint">Đang chạy… với model thật, mỗi case có thể mất vài giây.</p>}
        {error && <div className="error">{error}</div>}

        {report && (
          <>
            <div className="eval-summary">
              <span className="eval-score">{Math.round(report.summary.score * 100)}%</span>
              <span>
                {report.summary.passed}/{report.summary.total} pass ·{" "}
                {(report.summary.duration_ms / 1000).toFixed(1)}s
              </span>
            </div>
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Case</th>
                  <th>Kết quả</th>
                  <th>Ghi chú</th>
                  <th>Thời gian</th>
                </tr>
              </thead>
              <tbody>
                {report.cases.map((item) => (
                  <tr key={item.id} className={item.passed ? "pass" : "fail"}>
                    <td>
                      <strong>{item.id}</strong>
                      <div className="hint">{item.title}</div>
                    </td>
                    <td>{item.passed ? "PASS" : "FAIL"}</td>
                    <td className="note">{item.error || item.note}</td>
                    <td>{(item.latency_ms / 1000).toFixed(1)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  );
}
