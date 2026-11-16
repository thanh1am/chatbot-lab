"""Sensitive side-effecting tool used by the human-in-the-loop demo.

The tool is deliberately harmless (it logs instead of sending), but it is
marked as requiring approval, which is the part worth demonstrating.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from langchain_core.tools import tool

EMAIL_LOG: list[dict[str, str]] = []


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a recipient.

    This action leaves the system and is irreversible, so a human must approve
    it before execution.
    """
    entry = {
        "to": to,
        "subject": subject,
        "body": body,
        "sent_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    EMAIL_LOG.append(entry)
    return json.dumps({"status": "sent", **entry}, ensure_ascii=False)
