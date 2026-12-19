"""Explicit IST (Asia/Kolkata, UTC+05:30) timezone utilities for Render UTC hosts."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Optional

try:
    from zoneinfo import ZoneInfo

    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:  # pragma: no cover - fallback when tzdata is unavailable
    IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")

UTC_TZ = timezone.utc


def now_ist() -> datetime:
    """Return current timezone-aware datetime in IST."""
    return datetime.now(IST_TZ)


def today_ist() -> date:
    """Return current calendar date in IST."""
    return now_ist().date()


def to_ist(dt: Optional[datetime]) -> datetime:
    """Convert a naive (assumed IST) or aware datetime to IST."""
    if dt is None:
        return now_ist()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST_TZ)
    return dt.astimezone(IST_TZ)


def format_ist_iso(dt: Optional[datetime] = None) -> str:
    """Format datetime as ISO-8601 string in IST."""
    return to_ist(dt).isoformat(timespec="seconds")
