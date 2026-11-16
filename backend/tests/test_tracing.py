"""Tracing is opt-in: without keys the graphs are byte-for-byte unchanged."""

from __future__ import annotations

from app.core import tracing
from app.core.events import NullEmitter
from app.graphs.common import make_config


def test_tracing_is_off_with_no_keys() -> None:
    assert tracing.enabled() is False
    status = tracing.status()
    assert status["enabled"] is False
    assert status["provider"] == "langfuse"


def test_make_config_has_no_callbacks_when_tracing_is_off() -> None:
    config = make_config("thread-x", NullEmitter())
    assert "callbacks" not in config
    assert config["configurable"]["thread_id"] == "thread-x"
    assert config["recursion_limit"] == 30


def test_request_context_round_trip() -> None:
    tokens = tracing.set_context(technique="rag", user_id="u-1", thread_id="th-1")
    try:
        assert tracing.current_technique() == "rag"
        assert tracing.current_user() == "u-1"
    finally:
        tracing.reset_context(tokens)
    assert tracing.current_technique() == ""
    assert tracing.current_user() == ""


def test_both_keys_are_required(monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    assert tracing.enabled() is False, "thiếu secret key thì vẫn phải tắt"
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    assert tracing.enabled() is True


def test_tracing_config_carries_session_tags_and_run_name(monkeypatch) -> None:
    sentinel = object()
    # Replace the handler factory so the test never talks to Langfuse.
    monkeypatch.setattr(tracing, "_handler", lambda: sentinel)
    tokens = tracing.set_context(technique="supervisor", user_id="", thread_id="th-9")
    try:
        config = tracing.tracing_config("th-9", "")
    finally:
        tracing.reset_context(tokens)

    assert config["callbacks"] == [sentinel]
    assert config["metadata"]["langfuse_session_id"] == "th-9"
    assert "technique:supervisor" in config["metadata"]["langfuse_tags"]
    assert config["run_name"] == "chatbot-lab/supervisor"
    assert "langfuse_user_id" not in config["metadata"]


def test_explicit_user_id_wins_over_context(monkeypatch) -> None:
    monkeypatch.setattr(tracing, "_handler", lambda: object())
    config = tracing.tracing_config("th-2", "user-42")
    assert config["metadata"]["langfuse_user_id"] == "user-42"
