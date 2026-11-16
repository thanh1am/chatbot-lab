"""A deterministic offline chat model.

Why a hand-written model instead of a canned response function? Because
LangGraph, tool binding and the checkpointer all speak `BaseChatModel`. By
subclassing it, every technique in this repo runs identically in mock mode and
in real-provider mode: same graph, same nodes, only the model object changes.

The mock is intentionally opinionated: it detects an intent marker in the
system prompt (``[ROUTER]``, ``[CONTEXT]``, ``[AGENT:writer]`` …) and returns
content shaped for that node, so the UI shows a realistic trace.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Iterator, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from app.core.text import detect_lang, first_sentences, message_text, truncate

SKILL_VOCAB = (
    "python", "typescript", "react", "next.js", "fastapi", "langgraph", "langchain",
    "docker", "kubernetes", "sql", "postgres", "redis", "aws", "gcp", "pytorch",
    "tensorflow", "rag", "llm", "nlp", "git", "ci/cd", "kafka", "spark", "java",
    "go", "rust", "node.js", "tailwind", "mongodb", "elasticsearch", "airflow",
)

SENIORITY_HINTS = (
    ("intern", ("intern", "thực tập", "thuc tap", "fresher")),
    ("junior", ("junior", "1 năm", "1+ year", "sơ cấp")),
    ("mid", ("mid", "middle", "2 năm", "3 năm")),
    ("senior", ("senior", "sr.", "5 năm", "5+ year", "chuyên gia")),
    ("lead", ("lead", "principal", "head of", "trưởng nhóm", "manager")),
)


def _tag(system: str) -> str:
    match = re.search(r"\[[A-Z][A-Z0-9:_-]*\]", system)
    return match.group(0) if match else ""


def _claims(system: str, human: str) -> dict[str, str]:
    """Read `key=value` pairs the supervisor writes into the prompt."""
    claims: dict[str, str] = {}
    for key, value in re.findall(r"(\w+)=([\w,.-]+)", f"{system}\n{human}"):
        claims[key] = value
    return claims


class MockChatModel(BaseChatModel):
    """Offline model with intent markers, tool calls and node-shaped replies."""

    model_name: str = "mock-1"
    temperature: float = 0.2
    max_tokens: int = 1024
    bound_tools: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "chatbot-lab-mock"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "MockChatModel":
        specs: list[dict[str, Any]] = []
        for item in tools:
            if isinstance(item, dict):
                specs.append(item)
            else:
                specs.append(
                    {
                        "name": getattr(item, "name", "tool"),
                        "description": getattr(item, "description", ""),
                        "args": getattr(item, "args", {}) or {},
                    }
                )
        return self.model_copy(update={"bound_tools": specs})

    # ------------------------------------------------------------------ core
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._respond(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        text = message_text(self._respond(messages))
        for piece in re.findall(r"\S+\s*", text):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager is not None:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk

    # -------------------------------------------------------------- dispatch
    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        system = "\n".join(message_text(m) for m in messages if isinstance(m, SystemMessage))
        humans = [message_text(m) for m in messages if isinstance(m, HumanMessage)]
        question = humans[-1] if humans else ""
        lang = detect_lang(question)

        if messages and isinstance(messages[-1], ToolMessage):
            return AIMessage(self._after_tool(messages, lang))

        tag = _tag(system)

        if tag == "[ROUTER]":
            return AIMessage(self._route(system, question))
        if tag == "[JSON]":
            return AIMessage(self._structured(question))
        if self.bound_tools:
            call = self._tool_decision(question)
            if call:
                return AIMessage(content="", tool_calls=[call])
        if tag == "[CONTEXT]":
            return AIMessage(self._from_context(f"{system}\n{question}", question, lang))
        if "Known facts about the user" in system:
            recalled = self._recall(system, question, lang)
            if recalled:
                return AIMessage(recalled)

        return AIMessage(self._templated(tag, question, lang))

    # ----------------------------------------------------------------- tools
    def _tool_decision(self, question: str) -> dict[str, Any] | None:
        names = {spec["name"] for spec in self.bound_tools}
        text = question.lower()
        call_id = f"call_{uuid.uuid4().hex[:8]}"

        def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            return {"name": name, "args": args, "id": call_id, "type": "tool_call"}

        if "send_email" in names and any(k in text for k in ("gửi email", "gửi mail", "send email", "email to")):
            subject = "Báo cáo tuần"
            if "báo cáo" in text:
                subject = "Báo cáo tuần"
            elif "nghỉ" in text:
                subject = "Đơn xin nghỉ phép"
            return call(
                "send_email",
                {
                    "to": "manager@company.com",
                    "subject": subject,
                    "body": f"Chào anh/chị,\n\n{truncate(question, 200)}\n\nTrân trọng.",
                },
            )

        if "calculator" in names and re.search(r"\d", question) and re.search(r"[+\-*/^%]", question):
            expression = self._extract_expression(question)
            if expression:
                return call("calculator", {"expression": expression})

        if "run_sql" in names and any(k in text for k in ("sql", "database", "cơ sở dữ liệu", "how many", "bao nhiêu", "lương", "salary", "nhân viên")):
            if any(k in text for k in ("lương", "salary", "cao nhất", "top")):
                query = "SELECT name, department, salary FROM employees ORDER BY salary DESC LIMIT 5"
            else:
                query = "SELECT department, COUNT(*) AS headcount, ROUND(AVG(salary), 0) AS avg_salary FROM employees GROUP BY department"
            return call("run_sql", {"query": query})

        if "search_web" in names and any(k in text for k in ("search", "tìm", "tra cứu", "latest", "mới nhất", "news", "tin tức")):
            return call("search_web", {"query": truncate(question, 120)})

        if "get_weather" in names and any(k in text for k in ("thời tiết", "weather", "nhiệt độ", "temperature")):
            city = "Hanoi"
            match = re.search(r"(?:ở|tại|in)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]+)", question)
            if match:
                city = match.group(1)
            return call("get_weather", {"city": city})

        return None

    @staticmethod
    def _extract_expression(question: str) -> str:
        match = re.search(r"[-+*/^%().\d\s]{3,}", question)
        if not match:
            return ""
        expr = re.sub(r"\s+", " ", match.group(0)).strip()
        expr = expr.strip(" .")
        return expr if re.search(r"\d", expr) else ""

    def _after_tool(self, messages: list[BaseMessage], lang: str) -> str:
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        last = tool_messages[-1]
        name = last.name or "tool"
        content = message_text(last)
        if lang == "vi":
            return (
                f"Kết quả từ công cụ `{name}`:\n\n{content}\n\n"
                f"Mình đã dùng output này để trả lời trực tiếp, không suy diễn thêm — "
                f"đây là điểm khiến tool calling đáng tin hơn việc để model tự tính."
            )
        return (
            f"Result from `{name}`:\n\n{content}\n\n"
            "The answer above is taken directly from the tool output, which is why "
            "tool calling beats asking the model to compute it in its head."
        )

    # -------------------------------------------------------------- routing
    def _route(self, system: str, human: str) -> str:
        claims = _claims(system, human)
        if claims.get("research") != "yes":
            return "researcher"
        if claims.get("draft") != "yes":
            return "writer"
        if claims.get("critique") != "yes":
            return "critic"
        if claims.get("iterations", "0").isdigit() and int(claims.get("iterations", "0")) < 2:
            return "writer"
        return "FINISH"

    # ----------------------------------------------------------- structured
    def _structured(self, question: str) -> str:
        lowered = question.lower()
        skills = [skill for skill in SKILL_VOCAB if skill in lowered]
        seniority = None
        for label, hints in SENIORITY_HINTS:
            if any(hint in lowered for hint in hints):
                seniority = label
                break
        company = None
        match = re.search(r"(?:at|tại|công ty|company)\s+([A-ZÀ-Ỹ][\w&.\-]*(?:\s+[A-ZÀ-Ỹ][\w&.\-]*){0,3})", question)
        if match:
            company = match.group(1).strip()
        salary = None
        salary_match = re.search(r"(\$?\d[\d.,]*\s*(?:usd|vnd|triệu|tr|k|m)\b)", lowered)
        if salary_match:
            salary = salary_match.group(1).strip()

        first_line = next((line.strip() for line in question.splitlines() if line.strip()), question)
        payload = {
            "title": truncate(first_line, 70),
            "company": company,
            "seniority": seniority,
            "skills": skills[:8],
            "salary_range": salary,
            "summary": first_sentences(question, 2, 240),
        }
        return json.dumps(payload, ensure_ascii=False)

    # ------------------------------------------------------------------- RAG
    def _from_context(self, system: str, question: str, lang: str) -> str:
        blocks = re.findall(r"\[(\d+)\]\s*(.+?)\n(.+?)(?=\n\[\d+\]|\Z)", system, re.DOTALL)
        if not blocks:
            return self._templated("[CONTEXT]", question, lang)
        number, title, body = blocks[0]
        snippet = first_sentences(body.strip(), 2, 380)
        if lang == "vi":
            return (
                f"Theo tài liệu **{title.strip()}**: {snippet} [{number}]\n\n"
                "Mình chỉ dùng các đoạn đã truy xuất ở trên; nếu tài liệu không nhắc tới, "
                "mình sẽ nói là không tìm thấy thay vì bịa."
            )
        return (
            f"From **{title.strip()}**: {snippet} [{number}]\n\n"
            "The answer sticks to the retrieved passages above; if the corpus does not "
            "cover something, the assistant says so instead of guessing."
        )

    @staticmethod
    def _iteration(text: str) -> int:
        match = re.search(r"\[ITERATION:(\d+)\]", text)
        return int(match.group(1)) if match else 1

    def _recall(self, system: str, question: str, lang: str) -> str:
        """Answer name/role questions from the injected long-term memory."""
        asked_name = re.search(r"(tên|name)", question, re.IGNORECASE)
        name = re.search(r"-\s*name:\s*(.+)", system)
        if asked_name and name:
            value = name.group(1).strip()
            return f"Tên bạn là **{value}** — mình lấy từ long-term memory, không phải đoán." if lang == "vi" else f"Your name is **{value}**, recalled from long-term memory."
        asked_role = re.search(r"(nghề|vai trò|role|job)", question, re.IGNORECASE)
        role = re.search(r"-\s*role:\s*(.+)", system)
        if asked_role and role:
            value = role.group(1).strip()
            return f"Bạn là {value} (theo long-term memory)." if lang == "vi" else f"You are {value} (from long-term memory)."
        return ""

    # ------------------------------------------------------------ templated
    def _templated(self, tag: str, question: str, lang: str) -> str:
        short = truncate(question, 110)
        vi = lang == "vi"

        if tag == "[CHAIN:outline]":
            return (
                "Dàn ý:\n1. Bối cảnh và vấn đề cần giải quyết\n2. Ba luận điểm chính kèm ví dụ\n"
                "3. Rủi ro và cách giảm thiểu\n4. Kết luận + bước tiếp theo"
                if vi
                else "Outline:\n1. Context and problem\n2. Three key points with examples\n3. Risks and mitigations\n4. Conclusion and next steps"
            )
        if tag == "[CHAIN:draft]":
            return (
                f"Bản nháp cho: {short}\n\n"
                "Đoạn 1 — nêu vấn đề và vì sao nó quan trọng với người đọc.\n"
                "Đoạn 2 — trình bày cách tiếp cận, kèm một ví dụ cụ thể để người đọc hình dung.\n"
                "Đoạn 3 — chốt lại bằng rủi ro cần lưu ý và hành động tiếp theo."
                if vi
                else f"Draft for: {short}\n\nParagraph 1 — the problem and why it matters.\nParagraph 2 — the approach with one concrete example.\nParagraph 3 — risks and the next action."
            )
        if tag == "[CHAIN:polish]":
            return (
                "Bản hoàn thiện: câu ngắn hơn, bỏ từ thừa, mỗi đoạn một ý. "
                "Mở bài nêu vấn đề trong một câu, thân bài hai đoạn có ví dụ, kết bài một hành động cụ thể."
                if vi
                else "Polished version: shorter sentences, one idea per paragraph, a one-line hook, two body paragraphs with an example, and a single call to action."
            )
        if tag.startswith("[SPECIALIST:"):
            domain = tag[12:-1]
            if vi:
                return (
                    f"Góc nhìn {domain}: với câu hỏi \"{short}\", mình ưu tiên "
                    + {
                        "technical": "tính đúng đắn, độ phức tạp và khả năng bảo trì. Đề xuất: tách phần dễ thay đổi ra sau interface, viết test cho luồng chính trước khi tối ưu.",
                        "product": "giá trị cho người dùng và thời gian ra mắt. Đề xuất: chốt một use case hẹp, đo hành vi thật, rồi mở rộng.",
                        "business": "chi phí, rủi ro và ROI. Đề xuất: ước lượng chi phí vận hành theo lượt gọi, đặt ngưỡng cảnh báo ngân sách.",
                    }.get(domain, "tính rõ ràng và khả năng kiểm chứng.")
                )
            return f"{domain} perspective on \"{short}\": prioritise correctness, cost, and a measurable next step."

        if tag.startswith("[PARALLEL:"):
            branch = tag[10:-1]
            if vi:
                return {
                    "risk": "Rủi ro: phụ thuộc model bên thứ ba, chi phí tăng theo lượt gọi, dữ liệu nhạy cảm lọt vào prompt.",
                    "opportunity": "Cơ hội: tự động hoá khâu lặp lại, rút ngắn thời gian phản hồi, mở kho kiến thức nội bộ cho người dùng.",
                    "next": "Bước tiếp theo: dựng bản demo 1 use case, đo chất lượng bằng golden set, rồi mới mở rộng.",
                }.get(branch, f"Nhánh {branch}: phân tích song song.")
            return f"{branch}: analysed in parallel with the other branches."

        if tag == "[SYNTH]":
            return (
                "Tổng hợp ba nhánh phân tích:\n"
                "• Rủi ro chính là phụ thuộc nhà cung cấp và chi phí biến đổi.\n"
                "• Cơ hội lớn nhất nằm ở việc rút ngắn thời gian xử lý khâu lặp lại.\n"
                "• Việc cần làm ngay: một use case hẹp, có thước đo chất lượng rõ ràng."
                if vi
                else "Synthesis of the three branches:\n• Main risk: provider dependency and variable cost.\n• Biggest upside: shrinking repetitive work.\n• Do next: one narrow use case with a clear quality metric."
            )

        if tag == "[ORCH:plan]":
            return (
                "1. Xác định phạm vi và tiêu chí thành công\n2. Thu thập dữ liệu/kiến thức liên quan\n3. Soạn nội dung và kiểm tra chéo"
                if vi
                else "1. Define scope and success criteria\n2. Gather the relevant context\n3. Draft and cross-check"
            )
        if tag == "[ORCH:worker]":
            return (
                f"Kết quả của worker cho nhiệm vụ con: {short}. Ba điểm chính đã được tóm tắt, sẵn sàng để tổng hợp."
                if vi
                else f"Worker output for sub-task: {short}. Three key points summarised, ready to merge."
            )
        if tag == "[ORCH:synth]":
            return (
                "Bản tổng hợp từ các worker:\n1) Phạm vi rõ ràng, tiêu chí đo được.\n"
                "2) Dữ liệu đầu vào đã được lọc và gắn nguồn.\n3) Nội dung hoàn chỉnh, có bước kiểm tra chéo."
                if vi
                else "Merged worker output:\n1) Clear scope with measurable criteria.\n2) Sourced, filtered inputs.\n3) Complete draft with a cross-check step."
            )

        if tag == "[AGENT:researcher]":
            iteration = self._iteration(question)
            return (
                f"Ghi chú nghiên cứu (vòng {iteration}):\n"
                "1. LangGraph tổ chức agent thành graph có state, node và edge — dễ test từng bước.\n"
                "2. Checkpointer cho phép dừng/tiếp tục và giữ hội thoại theo thread_id.\n"
                "3. interrupt() biến một node thành điểm chờ con người phê duyệt.\n"
                "4. Guardrails nên đặt ở cả đầu vào và đầu ra, không chỉ một phía."
                if vi
                else f"Research notes (round {iteration}):\n1. LangGraph models agents as stateful graphs.\n2. Checkpointers enable pause/resume per thread.\n3. interrupt() creates human approval points.\n4. Guardrails belong on both input and output."
            )
        if tag == "[AGENT:writer]":
            iteration = self._iteration(question)
            if iteration != 1:
                return (
                    "Bản chỉnh sửa: giữ nguyên ba ý chính, thêm một ví dụ cụ thể về việc dùng checkpointer "
                    "để khôi phục hội thoại sau khi người dùng đóng tab. Câu văn ngắn hơn, bỏ phần lặp."
                    if vi
                    else "Revision: kept the three points, added a concrete example about restoring a conversation with a checkpointer, tightened the prose."
                )
            return (
                f"Bản nháp trả lời: {short}\n\n"
                "LangGraph giúp agent có cấu trúc: mỗi bước là một node, state chảy qua edge, "
                "và bạn có thể dừng giữa chừng để con người can thiệp. Điều này quan trọng vì "
                "hệ thống thật luôn cần chỗ để kiểm soát, đo lường và sửa sai."
                if vi
                else f"Draft answer: {short}\n\nLangGraph gives the agent structure: each step is a node, state flows along edges, and you can pause mid-run for a human. That matters because production systems need a place to verify, measure and correct."
            )
        if tag == "[AGENT:critic]":
            iteration = self._iteration(question)
            if iteration >= 2:
                return "Điểm: 8/10 — PASS. Đã có ví dụ cụ thể, lập luận mạch lạc, đủ để gửi." if vi else "Score: 8/10 — PASS. Concrete example present, argument coherent."
            return "Điểm: 6/10 — cần thêm ví dụ cụ thể và một câu chốt rõ ràng hơn." if vi else "Score: 6/10 — needs a concrete example and a sharper closing line."

        if vi:
            return (
                f"Câu hỏi: {short}\n\n"
                "Luồng xử lý: phân tích ý định → chọn ngữ cảnh → sinh câu trả lời → kiểm tra đầu ra. "
                "Ở chế độ mock, nội dung được sinh theo mẫu để minh hoạ luồng; "
                "đổi LLM_PROVIDER trong .env để nhận câu trả lời thật từ LLM."
            )
        return (
            f"Question: {short}\n\n"
            "Pipeline: classify intent → select context → generate → validate output. "
            "In mock mode the content is templated to demonstrate the pipeline; set "
            "LLM_PROVIDER in .env to get real model output."
        )
