"""Exchange sessions and calendars for each market sleeve."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd


def _parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


# The calendar package knows India only until 31 Dec 2026. NSE circular CMTR78111 (22 Dec 2026): weekdays closed in 2027.
NSE_CLOSED = {date.fromisoformat(f"2027-{d}") for d in (
    "01-26", "03-10", "03-22", "03-26", "04-14", "04-15", "04-19", "05-17", "06-16", "10-29")}


@lru_cache(maxsize=8)
def _exchange_calendar(code: str):
    """Use the optional `exchange_calendars` package for holidays if installed."""
    try:
        import exchange_calendars as xcals  # type: ignore

        return xcals.get_calendar(code)
    except Exception:
        return None


@dataclass
class Market:
    name: str
    tz: ZoneInfo
    open: time
    close: time
    rebalance_time: time
    currency: str
    calendar_code: str | None = None

    @classmethod
    def from_config(cls, name: str, mc: dict) -> "Market":
        return cls(
            name=name,
            tz=ZoneInfo(mc.get("timezone", "UTC")),
            open=_parse_hhmm(mc.get("open", "09:30")),
            close=_parse_hhmm(mc.get("close", "16:00")),
            rebalance_time=_parse_hhmm(mc.get("rebalance_time", mc.get("open", "09:30"))),
            currency=mc.get("currency", "USD"),
            calendar_code=mc.get("calendar"),
        )

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def is_trading_day(self, d: date) -> bool:
        if d.weekday() >= 5 or (self.calendar_code == "XBOM" and d in NSE_CLOSED):
            return False
        cal = _exchange_calendar(self.calendar_code) if self.calendar_code else None
        if cal is not None:
            try:
                return bool(cal.is_session(pd.Timestamp(d)))
            except Exception:
                return True
        return True

    @property
    def final_after(self) -> int:
        """Minutes after the close until the final price can be read. Hong Kong ends with an auction and its free prices come late."""
        return 50 if str(self.tz) == "Asia/Hong_Kong" else 20

    def close_on(self, d: date) -> time:
        """Closing time on that day: earlier than usual on half days (US 24 Dec: 1 pm, Hong Kong 24 and 31 Dec: noon)."""
        cal = _exchange_calendar(self.calendar_code) if self.calendar_code else None
        try:
            t = cal.session_close(pd.Timestamp(d)).tz_convert(self.tz).time()
            return t if self.open < t < self.close else self.close
        except Exception:
            return self.close

    def is_open(self, now: datetime | None = None) -> bool:
        now = (now or self.now()).astimezone(self.tz)
        return self.is_trading_day(now.date()) and self.open <= now.time() < self.close_on(now.date())

    def local_dt(self, d: date, t: time) -> datetime:
        return datetime.combine(d, t, tzinfo=self.tz)

    def last_completed_session(self, now: datetime | None = None) -> date:
        """Most recent trading date whose close has passed."""
        now = (now or self.now()).astimezone(self.tz)
        d = now.date()
        if not (self.is_trading_day(d) and now.time() >= self.close_on(d)):
            d -= timedelta(days=1)
        while not self.is_trading_day(d):
            d -= timedelta(days=1)
        return d
