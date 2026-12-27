# SPDX-FileCopyrightText: 2026 Karthik P
# SPDX-License-Identifier: MIT

"""Working-time arithmetic on datetime columns, as Polars expressions."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from polars.plugins import register_plugin_function
from workclock import Break, Holidays, Schedule, SpecialDay, WorkDay

from polars_workclock import _plugin

if TYPE_CHECKING:
    import polars as pl
    from polars._typing import IntoExpr

__all__ = ["add", "between", "is_working"]

_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _document(schedule: Schedule) -> str:
    """Write ``schedule`` as a version 1 document (spec/schedule-v1.md)."""
    if not isinstance(schedule, Schedule):
        raise TypeError(f"expected a workclock.Schedule, got {schedule!r}")
    rules: dict[str, list[dict[str, Any]]] = {
        "workdays": [],
        "breaks": [],
        "holidays": [],
        "specialdays": [],
    }
    for rule in schedule.rules:
        entry: dict[str, Any] = {"zone": rule.time_zone}
        if isinstance(rule, Holidays | SpecialDay):
            entry["dates"] = [day.isoformat() for day in sorted(rule.dates)]
        if isinstance(rule, WorkDay | Break):
            entry["days"] = [_DAYS[day] for day in sorted(rule.days)]
        if not isinstance(rule, Holidays):
            entry["start"] = rule.start.isoformat()
            entry["end"] = rule.end.isoformat()
        if isinstance(rule, WorkDay):
            rules["workdays"].append(entry)
        elif isinstance(rule, Break):
            rules["breaks"].append(entry)
        elif isinstance(rule, Holidays):
            rules["holidays"].append(entry)
        else:
            rules["specialdays"].append(entry)
    zone = schedule.time_zone or "UTC"
    return json.dumps(
        {"spec": 1, "schedule": {"type": "rules", "zone": zone, **rules}},
        separators=(",", ":"),
    )


def _expression(name: str, schedule: Schedule, *args: IntoExpr) -> pl.Expr:
    document = _document(schedule)
    _plugin.check_schedule(document)
    return register_plugin_function(
        plugin_path=_plugin.__file__,
        function_name=name,
        args=args,
        kwargs={"schedule": document},
        is_elementwise=True,
    )


def between(schedule: Schedule, start: IntoExpr, end: IntoExpr) -> pl.Expr:
    """Return the working time from ``start`` to ``end`` in each row.

    ``start`` and ``end`` are time-zone-aware datetime expressions or column
    names, or a single datetime for every row. The result is a duration in the
    finer time unit of the two, negative where ``end`` is before ``start`` and
    null where either is null.

    Raises `TypeError` if ``schedule`` is not a `workclock.Schedule`, which
    includes a combined schedule, and `ValueError` if it is over a limit of the
    schedule format. The query raises Polars' `ComputeError` for a column that
    is not a time-zone-aware datetime, and for a datetime or result that is out
    of range.

    >>> from datetime import datetime, time, timezone
    >>> import polars as pl
    >>> from workclock import Schedule, WorkDay
    >>> import polars_workclock as wc
    >>> office = Schedule([WorkDay(time(9), time(17))])
    >>> opened = datetime(2026, 1, 9, 16, tzinfo=timezone.utc)
    >>> closed = datetime(2026, 1, 12, 10, tzinfo=timezone.utc)
    >>> tickets = pl.DataFrame({"opened": [opened], "closed": [closed]})
    >>> tickets.select(wc.between(office, "opened", "closed")).item()
    datetime.timedelta(seconds=7200)
    """
    return _expression("between", schedule, start, end)


def add(schedule: Schedule, start: IntoExpr, duration: IntoExpr) -> pl.Expr:
    """Return the earliest datetime ``duration`` of working time after ``start``.

    ``start`` is a time-zone-aware datetime expression or column name, or a
    single datetime for every row. ``duration`` is the same for durations, so
    it may be a `datetime.timedelta`. Zero returns ``start`` unchanged, and a
    negative duration subtracts, as in `workclock.Schedule.add`. The result is
    a datetime in the time zone of ``start`` and the finer time unit of the
    two, and null where either is null. Polars reads a timedelta in
    microseconds.

    Raises the errors of `between`. The query also raises Polars' `ComputeError`
    if ``duration`` is not a duration, and for a row where the search crosses
    366 days, plus seven per holiday date and per special date, without finding
    working time. Polars may run the expression on rows that a filter in the
    same query removes, so such a row can fail the query even then.

    >>> from datetime import datetime, time, timedelta, timezone
    >>> import polars as pl
    >>> from workclock import Schedule, WorkDay
    >>> import polars_workclock as wc
    >>> office = Schedule([WorkDay(time(9), time(17))])
    >>> opened = datetime(2026, 1, 9, 16, tzinfo=timezone.utc)
    >>> tickets = pl.DataFrame({"opened": [opened]})
    >>> str(tickets.select(wc.add(office, "opened", timedelta(hours=2))).item())
    '2026-01-12 10:00:00+00:00'
    """
    return _expression("add", schedule, start, duration)


def is_working(schedule: Schedule, at: IntoExpr) -> pl.Expr:
    """Return whether ``at`` is working time in each row.

    ``at`` is a time-zone-aware datetime expression or column name, or a single
    datetime. The start of a working period is working time and its end is not.
    The result is null where ``at`` is null. Raises the errors of `between`.

    >>> from datetime import datetime, time, timezone
    >>> import polars as pl
    >>> from workclock import Schedule, WorkDay
    >>> import polars_workclock as wc
    >>> office = Schedule([WorkDay(time(9), time(17))])
    >>> hours = [datetime(2026, 1, 5, hour, tzinfo=timezone.utc) for hour in (9, 17)]
    >>> calls = pl.DataFrame({"at": hours})
    >>> calls.select(wc.is_working(office, "at")).to_series().to_list()
    [True, False]
    """
    return _expression("is_working", schedule, at)
