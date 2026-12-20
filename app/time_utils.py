"""Shared time-based business checks."""

from datetime import datetime, timezone
from typing import Optional


def registered_within_24h(last_registered_at: Optional[str]) -> bool:
    if not last_registered_at:
        return False
    try:
        dt = datetime.fromisoformat(last_registered_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        hours = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
        return 0.0 <= hours < 24.0
    except ValueError:
        return False
