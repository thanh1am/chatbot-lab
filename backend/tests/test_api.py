"""API-level tests through the ASGI transport (no server needed)."""

from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from app.main import app


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_health_reports_mock_provider() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mock"] is True
    assert body["tracing"]["enabled"] is False


async def test_techniques_catalogue_is_complete() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/techniques")
    body = response.json()
    ids = {item["id"] for item in body["techniques"]}
    assert {"chat", "chain", "routing", "parallel", "orchestrator", "tools", "rag", "memory",
            "supervisor", "hitl", "guardrails", "structured"} <= ids
    assert body["groups"][0] == "Core"


async def test_chat_streams_sse_events() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/chat",
            json={"technique": "guardrails", "message": "LangGraph là gì?"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert "event: start" in body
    assert "event: token" in body
    assert "event: final" in body
    assert "event: end" in body


async def test_unknown_technique_returns_404() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/chat", json={"technique": "nope", "message": "hi"})
    assert response.status_code == 404


async def test_rag_query_endpoint() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/rag/query", json={"query": "checkpointer", "k": 2})
    assert response.status_code == 200
    assert response.json()["results"]


async def test_single_eval_case_passes() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/eval/run?technique=guardrails")
    body = response.json()
    assert body["summary"]["total"] == 1
    assert body["summary"]["passed"] == 1
