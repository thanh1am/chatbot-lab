"""Tool-level tests: safety and correctness without touching the model."""

from __future__ import annotations

import pytest

from app.tools.calculator import SafeMathError, safe_eval
from app.tools.database import UnsafeQuery, ensure_db, run_readonly, validate_query
from app.tools.email import send_email
from app.tools.search import search_web


def test_calculator_evaluates_arithmetic() -> None:
    assert safe_eval("12*(3+4)") == 84
    assert safe_eval("2 ** 3") == 8
    assert safe_eval("-5 + 10 / 2") == 0


@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('echo hi')",
        "open('secret.txt').read()",
        "2 ** 99",
        "x + 1",
    ],
)
def test_calculator_rejects_unsafe_input(payload: str) -> None:
    with pytest.raises((SafeMathError, SyntaxError)):
        safe_eval(payload)


def test_sql_guard_rejects_writes() -> None:
    for query in ("DROP TABLE employees", "SELECT 1; DELETE FROM employees", "PRAGMA table_info(employees)"):
        with pytest.raises(UnsafeQuery):
            validate_query(query)


def test_sql_reads_seeded_rows() -> None:
    ensure_db()
    columns, rows = run_readonly("SELECT department, COUNT(*) FROM employees GROUP BY department")
    assert columns
    assert rows
    assert sum(int(row[1]) for row in rows) == 12


def test_search_ranks_relevant_document_first() -> None:
    result = search_web.invoke({"query": "checkpointer resume thread"})
    assert "LangGraph" in result


def test_send_email_records_payload() -> None:
    result = send_email.invoke({"to": "a@b.com", "subject": "Hi", "body": "Body"})
    assert '"status": "sent"' in result
