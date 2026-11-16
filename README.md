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

### 1. Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m uvicorn app.main:app --reload --port 8000
```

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
cd ..\backend ; python -m uvicorn app.main:app --port 8000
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

## API

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/health` | trạng thái provider + RAG index |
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
python -m pytest            # 33 test, chạy trên mock, ~5s
```

Test phủ: safe math evaluator, SQL guard, retriever, cả 12 graph, và các endpoint chính qua
ASGI transport.

## Cấu trúc

```
backend/
  app/
    api/          # chat (SSE), rag, eval, system
    core/         # events, text utils, long-term memory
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

## Docker

```powershell
docker compose up --build
# http://localhost:8000
```

Ảnh multi-stage: build frontend bằng Node, copy `dist` sang image Python.
