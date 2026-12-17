"""Server day boundary for the shared harvest ledger."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
SERVER_TIMEZONE = timezone(timedelta(hours=8))
DAILY_RESET_HOUR = 6


def server_now(now: datetime | None = None) -> datetime:
    """Normalize an instant to the server clock. Naive input is server wall time."""
    if now is None:
        return datetime.now(SERVER_TIMEZONE)
    if now.tzinfo is None:
        return now.replace(tzinfo=SERVER_TIMEZONE)
    return now.astimezone(SERVER_TIMEZONE)


def server_day_start(now: datetime | None = None) -> datetime:
    current = server_now(now)
    anchor = current.replace(hour=DAILY_RESET_HOUR, minute=0, second=0, microsecond=0)
    if current < anchor:
        anchor -= timedelta(days=1)
    return anchor


def server_day_key(now: datetime | None = None) -> str:
    """Return YYYY-MM-DD anchored to the 06:00 daily reset."""
    return server_day_start(now).strftime("%Y-%m-%d")
