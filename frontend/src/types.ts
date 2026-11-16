export interface Technique {
  id: string;
  title: string;
  group: string;
  summary: string;
  tags: string[];
  sample: string;
  supports_resume: boolean;
}

export interface ProviderInfo {
  provider: string;
  model: string;
  base_url: string;
  mock: boolean;
  has_api_key: boolean;
}

export interface Source {
  id: string;
  title: string;
  source: string;
  score: number;
  snippet: string;
}

export type TraceKind = "step" | "tool" | "guard" | "approval" | "info";

export interface TraceItem {
  id: string;
  kind: TraceKind;
  label: string;
  detail?: string;
  status?: string;
  severity?: string;
  at: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  text: string;
  sources?: Source[];
  meta?: Record<string, unknown>;
  structured?: Record<string, unknown>;
  error?: string;
}

export interface Approval {
  tool: string;
  args?: Record<string, unknown>;
  prompt: string;
}

export interface Conversation {
  threadId?: string;
  messages: Message[];
  trace: TraceItem[];
  sources: Source[];
  structured?: Record<string, unknown>;
  profile?: Record<string, unknown>;
  approval?: Approval;
  meta?: Record<string, unknown>;
}

export interface EvalCase {
  id: string;
  technique: string;
  title: string;
  passed: boolean;
  note: string;
  error: string;
  latency_ms: number;
}

export interface EvalReport {
  summary: { passed: number; total: number; score: number; duration_ms: number };
  cases: EvalCase[];
}

export const emptyConversation = (): Conversation => ({
  messages: [],
  trace: [],
  sources: [],
});
