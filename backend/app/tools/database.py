"""Read-only SQL tool over a seeded SQLite database.

Two defences worth pointing at in a review: the query must be a single SELECT
statement, and the connection is opened with `mode=ro` so even a clever query
cannot mutate data.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool

from app.config import settings

SEED_ROWS = [
    ("Nguyễn Lê Thanh Lâm", "Engineering", "Backend Engineer", 32_000_000, "2022-03-01"),
    ("Trần Minh Anh", "Engineering", "ML Engineer", 36_000_000, "2021-07-15"),
    ("Phạm Thu Hà", "Engineering", "Frontend Engineer", 28_000_000, "2023-01-09"),
    ("Vũ Quốc Bảo", "Engineering", "DevOps Engineer", 34_000_000, "2020-11-23"),
    ("Đỗ Khánh Linh", "Data", "Data Analyst", 25_000_000, "2023-05-02"),
    ("Hoàng Nhật Minh", "Data", "Data Engineer", 30_000_000, "2022-08-19"),
    ("Bùi Gia Hân", "Product", "Product Manager", 38_000_000, "2019-09-30"),
    ("Ngô Thanh Tùng", "Product", "Product Designer", 27_000_000, "2021-02-14"),
    ("Lý Mai Phương", "Marketing", "Content Lead", 24_000_000, "2022-12-05"),
    ("Trịnh Văn Nam", "Marketing", "Growth Marketer", 22_000_000, "2023-03-27"),
    ("Cao Thị Ngọc", "HR", "HR Business Partner", 23_000_000, "2020-06-08"),
    ("Đinh Hữu Phước", "HR", "Recruiter", 19_000_000, "2024-01-15"),
]

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)


class UnsafeQuery(ValueError):
    pass


def db_path() -> Path:
    return settings.data_dir / "sample.db"


def ensure_db() -> Path:
    path = db_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE employees (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                role TEXT NOT NULL,
                salary INTEGER NOT NULL,
                hired_at TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO employees (name, department, role, salary, hired_at) VALUES (?, ?, ?, ?, ?)",
            SEED_ROWS,
        )
        conn.commit()
    finally:
        conn.close()
    return path


def validate_query(query: str) -> str:
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeQuery("Câu truy vấn rỗng.")
    if ";" in cleaned:
        raise UnsafeQuery("Chỉ cho phép một câu lệnh duy nhất.")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise UnsafeQuery("Chỉ cho phép SELECT.")
    if FORBIDDEN.search(cleaned):
        raise UnsafeQuery("Truy vấn chứa từ khoá bị chặn.")
    return cleaned


def run_readonly(query: str, limit: int = 50) -> tuple[list[str], list[tuple]]:
    cleaned = validate_query(query)
    conn = sqlite3.connect(f"file:{db_path().as_posix()}?mode=ro", uri=True)
    try:
        cursor = conn.execute(cleaned)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(limit)
    finally:
        conn.close()
    return columns, rows


@tool
def run_sql(query: str) -> str:
    """Run a read-only SELECT query against the sample HR database.

    Table `employees(id, name, department, role, salary, hired_at)`.
    Only a single SELECT statement is accepted.
    """
    ensure_db()
    try:
        columns, rows = run_readonly(query)
    except UnsafeQuery as exc:
        return f"run_sql bị chặn: {exc}"
    except sqlite3.Error as exc:
        return f"run_sql lỗi SQL: {exc}"
    if not rows:
        return f"{' | '.join(columns)}\n(không có dòng nào)"
    header = " | ".join(columns)
    body = "\n".join(" | ".join(str(value) for value in row) for row in rows)
    return f"{header}\n{body}\n({len(rows)} dòng)"
