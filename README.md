# Chatbot Lab — 12 kỹ thuật chatbot/agent trong một repo

Một lab nhỏ để **học, demo và so sánh** các kỹ thuật LLM application. Mỗi kỹ thuật là một
LangGraph graph riêng, dùng chung một giao thức streaming, một model layer và một bộ test.

Điểm quan trọng: cùng một graph chạy được ở **mock mode** (offline, không cần API key) và với
**model thật** (bất kỳ endpoint OpenAI-compatible). Không có nhánh `if demo:` nào trong code.

```
┌──────────────┐   POST /api/chat    ┌──────────────────────────────────────┐
│  React UI    │ ──────────────────► │  FastAPI                             │
│  (Vite, TS)  │ ◄────────────────── │   ├── graphs/*  (LangGraph)          │
└──────────────┘   text/event-stream │   ├── llm/      (mock / openai / …)  │
                                    │   ├── tools/    (calc, search, SQL)  │
                                    │   ├── rag/      (TF-IDF + citations) │
                                    │   └── eval/     (golden set)         │
                                    └──────────────────────────────────────┘
```

## Kỹ thuật được demo

| # | Kỹ thuật | Graph | Điều đáng xem |
|---|----------|-------|----------------|
| 1 | Streaming chat | `graphs/chat.py` | Baseline: 1 node + checkpointer giữ hội thoại theo `thread_id` |
| 2 | Prompt chaining | `graphs/workflow.py` | `outline → draft → polish`, mỗi bước là một node observable |
| 3 | Routing | `graphs/workflow.py` | Node phân loại + conditional edge sang nhánh chuyên biệt |
| 4 | Parallelisation | `graphs/workflow.py` | 3 nhánh `asyncio.gather` rồi hợp nhất |
| 5 | Orchestrator-worker | `graphs/workflow.py` | Planner chia việc → worker song song → synthesiser |
| 6 | Tool calling | `graphs/tools_graph.py` | Vòng ReAct giới hạn 4 bước, mỗi call emit `tool` event |
| 7 | RAG + citations | `graphs/rag_graph.py` | Retrieve top‑4, trả `[1]…[n]`, UI hiện nguồn + score |
| 8 | Memory hai lớp | `graphs/memory_graph.py` | Checkpointer (short-term) + fact store (long-term) |
| 9 | Multi-agent supervisor | `graphs/supervisor.py` | Supervisor chọn researcher/writer/critic, có guard chống lặp |
| 10 | Human-in-the-loop | `graphs/hitl.py` | `interrupt()` dừng graph, `Command(resume)` chạy tiếp đúng chỗ |
| 11 | Guardrails | `graphs/guardrails.py` | Chặn prompt injection, che PII, quét secret **trước khi** stream |
| 12 | Structured output | `graphs/structured.py` | Pydantic schema + validate + retry 1 lần kèm lỗi |

## Quickstart

### 1. Backend (dùng uv)

```powershell
cd backend
uv sync                  # cài dependencies, tạo .venv
uv run uvicorn app.main:app --reload --port 8000
```

`uv sync` đọc `pyproject.toml` + `uv.lock`, nên mọi máy đều đúng phiên bản. Muốn thêm Langfuse:
`uv sync --extra tracing`.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Mở http://localhost:5173. Vite proxy `/api` sang cổng 8000.

### 3. Hoặc chạy một process duy nhất

```powershell
cd frontend ; npm run build
cd ..\backend ; uv run uvicorn app.main:app --port 8000
```

Backend tự mount `frontend/dist` tại `/` nếu thư mục tồn tại.

## Cấu hình model

Copy `.env.example` → `.env` ở thư mục gốc. Không có `.env` thì app chạy **mock mode**.

```dotenv
# Bất kỳ gateway OpenAI-compatible nào (vLLM, llama.cpp, Envoy...)
LLM_PROVIDER=openai
LLM_URL=http://127.0.0.1:8000/v1/
LLM_API_KEY=dummy
LLM_MODEL=Qwen3.5-122B-A10B
```

Các provider khác:

| Provider | Cần gì | Ghi chú |
|---|---|---|
| `mock` | không | Quyết định trước, cùng output mỗi lần — dùng cho demo & CI |
| `openai` | `LLM_API_KEY` | OpenAI thật, hoặc gateway qua `LLM_URL` |
| `groq` | `GROQ_API_KEY` | Tự set `base_url` của Groq |
| `ollama` | Ollama đang chạy | Cần `pip install -r requirements-providers.txt` |

Mock model không phải chuỗi if/else rải rác: nó subclass `BaseChatModel`, nên tool binding,
checkpointer và structured output hoạt động y hệt model thật.

## Giao thức streaming

`POST /api/chat` trả `text/event-stream`. Mọi kỹ thuật emit cùng bộ event:

| Event | Payload | UI dùng để |
|---|---|---|
| `start` | `technique, thread_id, provider, model` | biết thread hiện tại |
| `step` | `node, status, detail` | timeline của graph |
| `token` | `text, node` | gõ dần câu trả lời |
| `tool` | `name, args, result, status` | hiện tool đã gọi gì, trả gì |
| `sources` | `sources[]` | danh sách tài liệu + score |
| `guardrail` | `stage, action, detail` | cảnh báo bảo mật |
| `structured` | `schema, value` | render bảng dữ liệu đã validate |
| `profile` | `user_id, facts` | long-term memory hiện có |
| `approval_required` | `tool, args, prompt` | bật thẻ phê duyệt (HITL) |
| `final` | `text, meta, paused` | chốt câu trả lời + số liệu |
| `error` / `end` | `message` | kết thúc stream |

Vì `EventSource` không POST được, frontend đọc `ReadableStream` và tự parse khung `event:`/`data:`.

## Observability — Langfuse

Tracing là **opt-in**: không có key thì không import SDK, không gắn callback, không gọi mạng —
graph chạy y như trước. Bật bằng hai biến môi trường:

```powershell
cd backend
uv sync --extra tracing

# trong .env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
# LANGFUSE_BASE_URL=https://cloud.langfuse.com   # hoặc instance self-host
```

Mỗi request thành một trace, và vì hook nằm ở `make_config` (hàm mà cả 12 graph đều gọi),
không graph nào phải biết tới Langfuse:

```
chatbot-lab/<technique>               trace name, tag = chatbot-lab + technique:<id>
└── LangGraph                         root span của graph
    ├── <node>                        một span cho mỗi node (assistant, critic, retrieve…)
    │   └── ChatModel                 generation: prompt, completion, token usage
    └── _route                        span của conditional edge
```

| Thuộc tính | Lấy từ |
|---|---|
| trace name | `chatbot-lab/{technique}` |
| session | `thread_id` (mọi lượt của cùng hội thoại gom vào một session) |
| user | `user_id` của request (memory/eval truyền riêng) |
| tags | `chatbot-lab`, `technique:{id}` |

Eval cũng được trace: mỗi case chạy với tag `technique:<id>` và user riêng, nên so sánh
"case nào tốn bao nhiêu token" làm được ngay trong Langfuse. `GET /api/health` trả
`tracing: {enabled, installed, host}` để biết cấu hình có ăn hay không, và span được flush
trong `lifespan` shutdown để tiến trình ngắn không mất dữ liệu.

Không muốn phụ thuộc dịch vụ ngoài? Cứ để trống key — UI đã có trace panel riêng cho từng bước.

## API

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/health` | trạng thái provider + RAG index + tracing |
| GET | `/api/techniques` | catalogue cho sidebar |
| POST | `/api/chat` | chat streaming (`technique`, `message`, `thread_id`) |
| POST | `/api/chat/resume` | duyệt/từ chối một `interrupt` (HITL) |
| GET | `/api/rag/stats` | số document / chunk / term |
| POST | `/api/rag/query` | truy xuất thuần (không gọi model) |
| POST | `/api/rag/ingest` | thêm tài liệu vào index |
| GET/DELETE | `/api/memory/{user_id}` | xem / xoá long-term memory |
| POST | `/api/eval/run` | chạy golden set (`?technique=` để chạy 1 case) |

## Evaluation

Golden set nằm ở `backend/app/eval/runner.py`: 12 case, mỗi case kiểm tra **tính chất** chứ
không so khớp chuỗi cứng.

```powershell
# Toàn bộ (chậm với model thật)
curl -X POST http://localhost:8000/api/eval/run

# Một case
curl -X POST "http://localhost:8000/api/eval/run?technique=guardrails"
```

Ví dụ tính chất được kiểm tra: calculator trả đúng `84`, RAG có ít nhất một nguồn, guard chặn
được prompt injection, HITL dừng ở `send_email`, memory nhớ tên qua lượt thứ hai.

## Test

```powershell
cd backend
uv run pytest            # 39 test, chạy trên mock, ~10s
```

Test phủ: safe math evaluator, SQL guard, retriever, cả 12 graph, tracing opt-in, và các
endpoint chính qua ASGI transport.

## Cấu trúc

```
backend/
  pyproject.toml   # dependencies + extras (tracing, ollama) + dev group
  uv.lock          # pinned resolution
  app/
    api/          # chat (SSE), rag, eval, system
    core/         # events, text utils, long-term memory, tracing
    graphs/       # 12 kỹ thuật + registry
    llm/          # BaseChatModel mock, provider factory, stream helpers
    tools/        # calculator, search, sqlite, email, weather
    rag/          # retriever TF-IDF + corpus markdown
    eval/         # golden cases
  tests/
frontend/
  src/
    components/   # Sidebar, ChatPanel, TracePanel, EvalPanel
    api.ts        # SSE parser
```

## Giới hạn có chủ ý

- **RAG dùng TF-IDF**, không embedding: 0 dependency, deterministic, đủ để demo retrieval +
  citations. Đổi sang Chroma/pgvector chỉ cần thay lớp `Retriever`.
- **Token stream được đọc từ một lần `ainvoke`** rồi phát dần. Cách này giữ tool_calls nguyên
  vẹn cho mọi provider; muốn token thật thì đổi `stream_text` sang `astream`.
- **Checkpointer in-memory**: restart là mất thread. Production dùng `SqliteSaver`/Postgres.
- **Guardrails là regex/heuristic** để minh hoạ kiến trúc, không phải classifier đã train.
- **Search tool offline**: thay `INDEX` bằng Tavily/SerpAPI là xong.
- **Langfuse là tuỳ chọn**: chỉ bật khi có key, và chỉ bật thì SDK mới được import. Trace
  trong UI (event `step`/`tool`/`guardrail`) vẫn hoạt động độc lập, không cần dịch vụ ngoài.

## Docker

```powershell
docker compose up --build
# http://localhost:8000

# kèm SDK Langfuse trong image
$env:WITH_TRACING="1"; docker compose build; docker compose up
```

Ảnh multi-stage: build frontend bằng Node, copy `dist` sang image Python. Python stage
dùng base image `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` và cài dependencies từ
`uv.lock`, nên build reproducible và không cần `pip`. SDK tracing mặc định không được
cài (`WITH_TRACING=0`), đúng với triết lý opt-in ở trên.
