import type { EvalReport, ProviderInfo, Technique } from "./types";

export async function getTechniques(): Promise<{ groups: string[]; techniques: Technique[] }> {
  const response = await fetch("/api/techniques");
  if (!response.ok) throw new Error(`Không tải được danh sách kỹ thuật (${response.status})`);
  return response.json();
}

export async function getProvider(): Promise<ProviderInfo> {
  const response = await fetch("/api/provider");
  if (!response.ok) throw new Error(`Không đọc được provider (${response.status})`);
  return response.json();
}

export async function runEval(technique?: string): Promise<EvalReport> {
  const url = technique ? `/api/eval/run?technique=${encodeURIComponent(technique)}` : "/api/eval/run";
  const response = await fetch(url, { method: "POST" });
  if (!response.ok) throw new Error(`Eval lỗi (${response.status})`);
  return response.json();
}

export type StreamHandlers = (event: string, data: any) => void;

/** POST + read an SSE body. EventSource cannot POST, so we parse the stream. */
export async function streamChat(
  path: string,
  payload: unknown,
  onEvent: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok || !response.body) {
    const detail = await response.text().catch(() => "");
    throw new Error(detail || `HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");

      let event = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) continue;
      const raw = dataLines.join("\n");
      try {
        onEvent(event, JSON.parse(raw));
      } catch {
        onEvent(event, raw);
      }
    }
  }
}
