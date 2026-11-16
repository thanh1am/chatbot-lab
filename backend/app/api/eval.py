"""Evaluation endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.core.tracing import enabled as tracing_enabled
from app.eval.runner import CASES, run_all, run_case

router = APIRouter(prefix="/api/eval", tags=["eval"])


@router.get("/cases")
async def cases() -> dict[str, Any]:
    return {
        "cases": [
            {"id": case["id"], "technique": case["technique"], "turns": len(case["turns"])}
            for case in CASES
        ]
    }


@router.post("/run")
async def run(technique: str | None = None) -> dict[str, Any]:
    if technique:
        case = next((item for item in CASES if item["technique"] == technique or item["id"] == technique), None)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Không có case cho: {technique}")
        result = await run_case(case)
        return {
            "summary": {
                "passed": int(result["passed"]),
                "total": 1,
                "score": 1.0 if result["passed"] else 0.0,
                "duration_ms": result["latency_ms"],
                "traced": tracing_enabled(),
            },
            "cases": [result],
        }
    return await run_all()
