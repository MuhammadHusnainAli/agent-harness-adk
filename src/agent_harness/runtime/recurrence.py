"""When something happens again: cron expressions and RFC 5545 RRULEs.

    Cron("0 9 * * 1-5", "Europe/London").next_after(now)      # weekdays at nine
    RRule("FREQ=MONTHLY;BYDAY=-1FR;BYHOUR=17;BYMINUTE=0",
          start=datetime(2026, 1, 1, tzinfo=UTC)).next_after(now)   # last Friday, 5pm

Both are worked out in the schedule's own time zone, on the wall clock, so
"nine in the morning" stays nine in the morning across a change of clocks. A
time the clocks skip (02:30 on the night they go forward) does not happen that
day; a time that happens twice (01:30 on the night they go back) happens once.

Times in and out are timezone-aware `datetime`s. Nothing here needs more than
the standard library.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..errors import ConfigurationError

__all__ = ["Cron", "RRule", "Recurrence", "recurrence", "zone"]

UTC = timezone.utc


def zone(name: str | None) -> ZoneInfo | timezone:
    """A time zone by IANA name ("Europe/London"). "UTC" or nothing is UTC."""
    if not name or name.upper() in ("UTC", "Z", "GMT"):
        return UTC
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ConfigurationError(f"unknown time zone {name!r}") from None


def _real(local: datetime) -> bool:
    """Does this wall-clock time exist — or did the clocks jump over it?"""
    back = local.astimezone(UTC).astimezone(local.tzinfo)
    return back.replace(tzinfo=None) == local.replace(tzinfo=None)


class Recurrence:
    """Something that happens again. `next_after(t)` is the first time after
    `t` that it does, or None once it never will."""

    def next_after(self, moment: datetime) -> datetime | None:
        raise NotImplementedError

    def upcoming(self, moment: datetime, count: int = 5) -> list[datetime]:
        out: list[datetime] = []
        while len(out) < count:
            nxt = self.next_after(moment)
            if nxt is None:
                break
            out.append(nxt)
            moment = nxt
        return out

    def between(self, start: datetime, end: datetime, *, limit: int = 1000) -> list[datetime]:
        """Every time from `start` (inclusive) to `end` (inclusive)."""
        out: list[datetime] = []
        moment = start - timedelta(microseconds=1)
        while len(out) < limit:
            nxt = self.next_after(moment)
            if nxt is None or nxt > end:
                break
            out.append(nxt)
            moment = nxt
        return out


# ----------------------------------------------------------------------
# cron
# ----------------------------------------------------------------------
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_DAYS = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
_MACROS = {"@yearly": "0 0 1 1 *", "@annually": "0 0 1 1 *", "@monthly": "0 0 1 * *",
           "@weekly": "0 0 * * 0", "@daily": "0 0 * * *", "@midnight": "0 0 * * *",
           "@hourly": "0 * * * *"}


def _field(text: str, low: int, high: int, names: dict[str, int], what: str) -> set[int]:
    values: set[int] = set()
    for part in text.split(","):
        part = part.strip().lower()
        if not part:
            raise ConfigurationError(f"cron {what}: an empty item in {text!r}")
        step = 1
        if "/" in part:
            part, raw = part.split("/", 1)
            if not raw.isdigit() or int(raw) < 1:
                raise ConfigurationError(f"cron {what}: bad step {raw!r}")
            step = int(raw)
        if part in ("*", "?"):
            start, end = low, high
        elif "-" in part:
            a, b = part.split("-", 1)
            start, end = _value(a, names, what), _value(b, names, what)
        else:
            start = _value(part, names, what)
            end = high if step > 1 else start
        if not (low <= start <= high and low <= end <= high) or start > end:
            raise ConfigurationError(f"cron {what}: {part!r} is outside {low}–{high}")
        values.update(range(start, end + 1, step))
    return values


def _value(text: str, names: dict[str, int], what: str) -> int:
    if text in names:
        return names[text]
    if not text.isdigit():
        raise ConfigurationError(f"cron {what}: {text!r} is not a number")
    return int(text)


@dataclass(frozen=True)
class Cron(Recurrence):
    """A five-field cron expression: minute, hour, day of month, month, day of
    week. `*`, lists, ranges, steps (`*/15`, `1-5/2`), month and day names, and
    `@daily`-style shorthands. As in standard cron, when both day of month and
    day of week are restricted, a day that matches either one runs."""

    expression: str
    timezone: str = "UTC"
    minutes: frozenset[int] = field(init=False, repr=False)
    hours: frozenset[int] = field(init=False, repr=False)
    days: frozenset[int] = field(init=False, repr=False)
    months: frozenset[int] = field(init=False, repr=False)
    weekdays: frozenset[int] = field(init=False, repr=False)
    any_day: bool = field(init=False, repr=False)
    any_weekday: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        text = _MACROS.get(self.expression.strip().lower(), self.expression)
        parts = text.split()
        if len(parts) != 5:
            raise ConfigurationError(
                f"a cron expression has five fields (minute hour day month weekday) "
                f"— got {self.expression!r}")
        minute, hour, day, month, weekday = parts
        weekdays = {d % 7 for d in _field(weekday, 0, 7, _DAYS, "weekday")}
        for name, value in (
                ("minutes", _field(minute, 0, 59, {}, "minute")),
                ("hours", _field(hour, 0, 23, {}, "hour")),
                ("days", _field(day, 1, 31, {}, "day of month")),
                ("months", _field(month, 1, 12, _MONTHS, "month")),
                ("weekdays", weekdays),
                ("any_day", day.strip() in ("*", "?")),
                ("any_weekday", weekday.strip() in ("*", "?"))):
            object.__setattr__(self, name, frozenset(value) if isinstance(value, set)
                               else value)
        zone(self.timezone)                      # an unknown zone fails now

    def _runs_on(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom = day.day in self.days
        dow = (day.weekday() + 1) % 7 in self.weekdays   # cron: Sunday is 0
        if self.any_day and self.any_weekday:
            return True
        if self.any_day:
            return dow
        if self.any_weekday:
            return dom
        return dom or dow

    def next_after(self, moment: datetime) -> datetime | None:
        tz = zone(self.timezone)
        local = moment.astimezone(tz)
        day = local.date()
        minutes, hours = sorted(self.minutes), sorted(self.hours)
        for _ in range(366 * 5):                 # five years, then it never will
            if self._runs_on(day):
                for hour in hours:
                    for minute in minutes:
                        when = datetime(day.year, day.month, day.day, hour, minute,
                                        tzinfo=tz)
                        if when > local and _real(when):
                            return when
            day += timedelta(days=1)
        return None

    def __str__(self) -> str:
        return f"cron {self.expression} ({self.timezone})"


# ----------------------------------------------------------------------
# RRULE
# ----------------------------------------------------------------------
_FREQS = ("YEARLY", "MONTHLY", "WEEKLY", "DAILY", "HOURLY", "MINUTELY", "SECONDLY")
_WEEKDAY = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}
_BYDAY = re.compile(r"^([+-]?\d{1,2})?(MO|TU|WE|TH|FR|SA|SU)$")


def _ints(text: str, low: int, high: int, what: str, *, signed: bool = False) -> list[int]:
    out = []
    for part in text.split(","):
        try:
            value = int(part)
        except ValueError:
            raise ConfigurationError(f"RRULE {what}: {part!r} is not a number") from None
        if not (low <= abs(value) <= high if signed else low <= value <= high) or (
                signed and value == 0):
            raise ConfigurationError(f"RRULE {what}: {value} is out of range")
        out.append(value)
    return out


def _stamp(text: str, tz: ZoneInfo | timezone) -> datetime:
    """An iCalendar date-time: 20260105T090000Z (UTC), or local without the Z."""
    text = text.strip()
    for form in ("%Y%m%dT%H%M%SZ", "%Y%m%dT%H%M%S", "%Y%m%d"):
        try:
            found = datetime.strptime(text, form)
        except ValueError:
            continue
        return (found.replace(tzinfo=UTC) if text.endswith("Z")
                else found.replace(tzinfo=tz))
    raise ConfigurationError(f"not an iCalendar date-time: {text!r}")


@dataclass(frozen=True)
class RRule(Recurrence):
    """An RFC 5545 recurrence rule: FREQ, INTERVAL, COUNT, UNTIL, BYMONTH,
    BYMONTHDAY, BYYEARDAY is not supported; BYDAY (with `-1FR`-style ordinals
    for monthly and yearly rules), BYHOUR, BYMINUTE, BYSECOND, BYSETPOS and
    WKST are. A `DTSTART` line may come first; otherwise `start` is the first
    occurrence's anchor."""

    rule: str
    start: datetime | None = None
    timezone: str = "UTC"

    def __post_init__(self) -> None:
        tz = zone(self.timezone)
        start = self.start
        text = self.rule.strip()
        lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
        body = ""
        for line in lines:
            upper = line.upper()
            if upper.startswith("DTSTART"):
                head, _, value = line.partition(":")
                found = re.search(r"TZID=([^;:]+)", head)
                start = _stamp(value, zone(found.group(1)) if found else tz)
            elif upper.startswith("RRULE:"):
                body = line[6:]
            elif "FREQ=" in upper:
                body = line
        if not body:
            raise ConfigurationError(f"no RRULE in {self.rule!r}")
        parts: dict[str, str] = {}
        for item in body.split(";"):
            if not item.strip():
                continue
            key, sep, value = item.partition("=")
            if not sep:
                raise ConfigurationError(f"RRULE: {item!r} is not NAME=VALUE")
            parts[key.strip().upper()] = value.strip().upper()
        freq = parts.pop("FREQ", "")
        if freq not in _FREQS:
            raise ConfigurationError(f"RRULE needs FREQ, one of {', '.join(_FREQS)}")
        if start is None:
            raise ConfigurationError("an RRULE needs a start: a DTSTART line, or start=")
        if start.tzinfo is None:
            start = start.replace(tzinfo=tz)
        rules: dict[str, object] = {"freq": freq, "start": start.astimezone(tz)}
        rules["interval"] = int(parts.pop("INTERVAL", "1") or 1)
        if rules["interval"] < 1:  # type: ignore[operator]
            raise ConfigurationError("RRULE INTERVAL must be at least 1")
        rules["count"] = int(parts.pop("COUNT")) if "COUNT" in parts else None
        rules["until"] = _stamp(parts.pop("UNTIL"), tz) if "UNTIL" in parts else None
        if rules["count"] is not None and rules["until"] is not None:
            raise ConfigurationError("RRULE may have COUNT or UNTIL, not both")
        rules["months"] = _ints(parts.pop("BYMONTH"), 1, 12, "BYMONTH") \
            if "BYMONTH" in parts else []
        rules["monthdays"] = _ints(parts.pop("BYMONTHDAY"), 1, 31, "BYMONTHDAY",
                                   signed=True) if "BYMONTHDAY" in parts else []
        rules["hours"] = _ints(parts.pop("BYHOUR"), 0, 23, "BYHOUR") \
            if "BYHOUR" in parts else []
        rules["minutes"] = _ints(parts.pop("BYMINUTE"), 0, 59, "BYMINUTE") \
            if "BYMINUTE" in parts else []
        rules["seconds"] = _ints(parts.pop("BYSECOND"), 0, 59, "BYSECOND") \
            if "BYSECOND" in parts else []
        rules["setpos"] = _ints(parts.pop("BYSETPOS"), 1, 366, "BYSETPOS",
                                signed=True) if "BYSETPOS" in parts else []
        days: list[tuple[int | None, int]] = []
        for item in (parts.pop("BYDAY").split(",") if "BYDAY" in parts else []):
            found = _BYDAY.match(item.strip())
            if not found:
                raise ConfigurationError(f"RRULE BYDAY: {item!r} is not like MO or -1FR")
            ordinal = int(found.group(1)) if found.group(1) else None
            if ordinal is not None and (ordinal == 0 or freq not in ("MONTHLY", "YEARLY")):
                raise ConfigurationError(
                    f"RRULE BYDAY: {item!r} — an ordinal is for MONTHLY or YEARLY rules")
            days.append((ordinal, _WEEKDAY[found.group(2)]))
        rules["days"] = days
        rules["wkst"] = _WEEKDAY.get(parts.pop("WKST", "MO"), 0)
        if parts:
            raise ConfigurationError(f"RRULE: not supported here: {', '.join(parts)}")
        object.__setattr__(self, "_r", rules)

    # ---- one period's occurrences -------------------------------------------
    def _period_start(self, n: int) -> datetime:
        """The wall-clock start of the n-th period (n counts in INTERVALs)."""
        r = self._r  # type: ignore[attr-defined]
        start: datetime = r["start"]
        step = n * r["interval"]
        naive = start.replace(tzinfo=None)
        if r["freq"] == "YEARLY":
            return naive.replace(year=start.year + step, month=1, day=1)
        if r["freq"] == "MONTHLY":
            months = start.month - 1 + step
            return naive.replace(year=start.year + months // 12, month=months % 12 + 1,
                                 day=1)
        if r["freq"] == "WEEKLY":
            monday = naive - timedelta(days=(naive.weekday() - r["wkst"]) % 7)
            return monday + timedelta(weeks=step)
        unit = {"DAILY": timedelta(days=1), "HOURLY": timedelta(hours=1),
                "MINUTELY": timedelta(minutes=1), "SECONDLY": timedelta(seconds=1)}
        return naive + unit[r["freq"]] * step

    def _days(self, first: datetime) -> list[date]:
        r = self._r  # type: ignore[attr-defined]
        start: datetime = r["start"]
        freq = r["freq"]
        if freq == "YEARLY":
            year = first.year
            months = r["months"] or ([] if (r["days"] or r["monthdays"])
                                     else [start.month])
            if r["monthdays"] or (r["days"] and r["months"]):
                pool = [date(year, m, d) for m in (months or range(1, 13))
                        for d in range(1, calendar.monthrange(year, m)[1] + 1)]
                if r["days"] and r["months"]:
                    return self._by_day(pool, per_month=True)
                return self._by_monthday(pool, per_month=True)
            if r["days"]:
                pool = [date(year, 1, 1) + timedelta(days=i)
                        for i in range(366 if calendar.isleap(year) else 365)]
                return self._by_day(pool, per_month=False)
            return [date(year, m, start.day) for m in months
                    if start.day <= calendar.monthrange(year, m)[1]]
        if freq == "MONTHLY":
            year, month = first.year, first.month
            if r["months"] and month not in r["months"]:
                return []
            pool = [date(year, month, d)
                    for d in range(1, calendar.monthrange(year, month)[1] + 1)]
            if r["days"] and r["monthdays"]:
                return [d for d in self._by_monthday(pool, per_month=True)
                        if d in self._by_day(pool, per_month=True)]
            if r["days"]:
                return self._by_day(pool, per_month=True)
            if r["monthdays"]:
                return self._by_monthday(pool, per_month=True)
            return [d for d in pool if d.day == start.day]
        if freq == "WEEKLY":
            week = [first.date() + timedelta(days=i) for i in range(7)]
            wanted = {w for _, w in r["days"]} or {start.weekday()}
            return [d for d in week if d.weekday() in wanted
                    and (not r["months"] or d.month in r["months"])]
        day = first.date()
        if r["months"] and day.month not in r["months"]:
            return []
        if r["monthdays"] and not self._by_monthday([day], per_month=True):
            return []
        if r["days"] and day.weekday() not in {w for _, w in r["days"]}:
            return []
        return [day]

    def _by_monthday(self, pool: list[date], *, per_month: bool) -> list[date]:
        wanted = self._r["monthdays"]  # type: ignore[attr-defined]
        out = []
        for d in pool:
            last = calendar.monthrange(d.year, d.month)[1]
            if any(d.day == (m if m > 0 else last + 1 + m) for m in wanted):
                out.append(d)
        return out

    def _by_day(self, pool: list[date], *, per_month: bool) -> list[date]:
        out: set[date] = set()
        groups: dict[tuple[int, int], list[date]] = {}
        for d in pool:
            groups.setdefault((d.year, d.month if per_month else 0), []).append(d)
        for ordinal, weekday in self._r["days"]:  # type: ignore[attr-defined]
            for days in groups.values():
                matching = [d for d in days if d.weekday() == weekday]
                if ordinal is None:
                    out.update(matching)
                elif -len(matching) <= ordinal <= len(matching) and ordinal != 0:
                    out.add(matching[ordinal - 1 if ordinal > 0 else ordinal])
        return sorted(out)

    def _occurrences(self, n: int) -> list[datetime]:
        """Every occurrence in the n-th period, in order, before COUNT/UNTIL."""
        r = self._r  # type: ignore[attr-defined]
        tz = zone(self.timezone) if r["start"].tzinfo is None else r["start"].tzinfo
        start: datetime = r["start"]
        first = self._period_start(n)
        fine = r["freq"] in ("HOURLY", "MINUTELY", "SECONDLY")
        hours = r["hours"] or ([first.hour] if fine else [start.hour])
        minutes = r["minutes"] or (
            [first.minute] if r["freq"] in ("MINUTELY", "SECONDLY") else [start.minute])
        seconds = r["seconds"] or ([first.second] if r["freq"] == "SECONDLY"
                                   else [start.second])
        if fine:
            if r["hours"] and first.hour not in r["hours"]:
                return []
            if r["minutes"] and r["freq"] != "HOURLY" and first.minute not in r["minutes"]:
                return []
            if r["freq"] == "HOURLY":
                hours = [first.hour]
            elif r["freq"] == "MINUTELY":
                hours, minutes = [first.hour], [first.minute]
            else:
                hours, minutes, seconds = [first.hour], [first.minute], [first.second]
        found = []
        for day in self._days(first):
            for hour in sorted(hours):
                for minute in sorted(minutes):
                    for second in sorted(seconds):
                        when = datetime(day.year, day.month, day.day, hour, minute,
                                        second, tzinfo=tz)
                        if _real(when):
                            found.append(when)
        found.sort()
        if r["setpos"]:
            picked = []
            for pos in r["setpos"]:
                if -len(found) <= pos <= len(found):
                    picked.append(found[pos - 1 if pos > 0 else pos])
            found = sorted(set(picked))
        return [w for w in found if w >= start]

    def next_after(self, moment: datetime) -> datetime | None:
        r = self._r  # type: ignore[attr-defined]
        start: datetime = r["start"]
        count, until = r["count"], r["until"]
        n, seen = 0, 0
        if count is None and moment > start and r["freq"] in (
                "WEEKLY", "DAILY", "HOURLY", "MINUTELY", "SECONDLY"):
            # No count to keep: jump to the period `moment` falls in.
            span = {"WEEKLY": 7 * 86400, "DAILY": 86400, "HOURLY": 3600,
                    "MINUTELY": 60, "SECONDLY": 1}[r["freq"]] * r["interval"]
            n = max(0, int((moment - start).total_seconds() // span) - 1)
        for _ in range(100_000):
            occurrences = self._occurrences(n)
            for when in occurrences:
                seen += 1
                if count is not None and seen > count:
                    return None
                if until is not None and when > until:
                    return None
                if when > moment:
                    return when
            if until is not None and self._period_start(n).replace(
                    tzinfo=start.tzinfo) > until:
                return None
            n += 1
        return None

    def __str__(self) -> str:
        return f"rrule {self.rule} ({self.timezone})"


def recurrence(*, cron: str | None = None, rrule: str | None = None,
               timezone: str = "UTC", start: datetime | None = None) -> Recurrence:
    """One of the two, from what a schedule was given."""
    if bool(cron) == bool(rrule):
        raise ConfigurationError("give a schedule cron= or rrule=, not both or neither")
    if cron:
        return Cron(cron, timezone)
    return RRule(rrule or "", start=start, timezone=timezone)
