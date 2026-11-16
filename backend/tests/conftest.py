"""Test bootstrap: force the offline mock model and an isolated data dir."""

from __future__ import annotations

import os
import tempfile

_TMP_DATA = tempfile.mkdtemp(prefix="chatbot-lab-test-")

os.environ["LLM_PROVIDER"] = "mock"
os.environ["LAB_DATA_DIR"] = _TMP_DATA
for key in (
    "LLM_URL",
    "LLM_BASE_URL",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
    "LLM_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
):
    os.environ.pop(key, None)
