# SPDX-FileCopyrightText: 2026 Karthik P
# SPDX-License-Identifier: MIT

"""Working time between two datetime columns, as a Polars expression."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from polars.plugins import register_plugin_function
from workclock import Break, Holidays, Schedule, SpecialDay, WorkDay

from polars_workclock import _plugin

if TYPE_CHECKING:
    import polars as pl
    from polars._typing import IntoExpr

__all__ = ["between"]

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
    document = _document(schedule)
    _plugin.check_schedule(document)
    return register_plugin_function(
        plugin_path=_plugin.__file__,
        function_name="between",
        args=[start, end],
        kwargs={"schedule": document},
        is_elementwise=True,
    )
