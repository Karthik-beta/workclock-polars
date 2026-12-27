# SPDX-FileCopyrightText: 2026 Karthik P
# SPDX-License-Identifier: MIT

import doctest
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal

import polars as pl
import polars_workclock
import pytest
from polars.exceptions import ComputeError
from polars_workclock import between
from support.fixture import Between, Case, load
from support.typed import build
from workclock import Holidays, Schedule, WorkDay

Unit = Literal["ms", "us", "ns"]

FIXTURE = load()
CASES = [case for case in FIXTURE.cases if isinstance(case.op, Between)]
OFFICE = Schedule([WorkDay(time(9), time(17))])
MONDAY = datetime(2026, 1, 5, tzinfo=UTC)


def column(values: Sequence[datetime | None], unit: Unit = "us") -> pl.Series:
    utc = [None if value is None else value.astimezone(UTC) for value in values]
    return pl.Series(utc, dtype=pl.Datetime(unit, "UTC"))


def collect(frame: pl.DataFrame, expr: pl.Expr, engine: str) -> pl.Series:
    if engine == "eager":
        return frame.select(expr).to_series()
    lazy = frame.lazy().select(expr)
    if engine == "streaming":
        return lazy.collect(engine="streaming").to_series()
    return lazy.collect().to_series()


@pytest.mark.parametrize("engine", ["eager", "lazy", "streaming"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_between_matches_design_example(case: Case, unit: Unit, engine: str) -> None:
    assert isinstance(case.op, Between)
    a, b = case.op.a, case.op.b
    if unit == "ns" and not (1678 <= a.year <= 2261 and 1678 <= b.year <= 2261):
        pytest.skip("nanoseconds cannot hold these instants")
    frame = pl.DataFrame(
        {"a": column([a, None, a], unit), "b": column([b, b, b], unit)}
    )
    schedule = build(FIXTURE.schedules[case.schedule])
    result = collect(frame, between(schedule, "a", "b"), engine)
    assert result.name == "a"
    assert result.dtype == pl.Duration(unit)
    assert result.to_list() == [case.expect, None, case.expect]


@pytest.mark.parametrize("engine", ["eager", "lazy", "streaming"])
def test_many_rows_match_between_many(engine: str) -> None:
    starts = [MONDAY + timedelta(minutes=7 * i) for i in range(200_000)]
    end = MONDAY + timedelta(days=400)
    frame = pl.DataFrame({"start": column(starts)})
    result = collect(frame, between(OFFICE, "start", end), engine)
    assert result.to_list() == OFFICE.between_many(starts, [end] * len(starts))


def test_single_start_and_empty_column() -> None:
    frame = pl.DataFrame({"end": column([MONDAY + timedelta(hours=10), None])})
    expr = between(OFFICE, pl.lit(MONDAY), "end")
    assert frame.select(expr).to_series().to_list() == [timedelta(hours=1), None]
    assert frame.clear().select(expr).height == 0


def test_result_has_the_finer_unit() -> None:
    frame = pl.DataFrame(
        {
            "ms": column([MONDAY + timedelta(hours=9)], "ms"),
            "ns": column([MONDAY + timedelta(hours=10)], "ns"),
        }
    )
    result = frame.lazy().select(
        there=between(OFFICE, "ms", "ns"), back=between(OFFICE, "ns", "ms")
    )
    assert result.collect_schema() == {
        "there": pl.Duration("ns"),
        "back": pl.Duration("ns"),
    }
    assert result.collect().row(0) == (timedelta(hours=1), timedelta(hours=-1))


def test_columns_in_different_zones_compare_as_instants() -> None:
    start = column([MONDAY + timedelta(hours=9)]).dt.convert_time_zone("Asia/Kolkata")
    frame = pl.DataFrame({"a": start, "b": column([MONDAY + timedelta(hours=10)])})
    assert frame.select(between(OFFICE, "a", "b")).item() == timedelta(hours=1)


def test_naive_column_names_the_fix() -> None:
    frame = pl.DataFrame({"a": [datetime(2026, 1, 5)]})
    with pytest.raises(ComputeError, match=r"dt\.replace_time_zone"):
        frame.select(between(OFFICE, "a", "a"))


def test_other_dtypes_are_not_cast() -> None:
    frame = pl.DataFrame({"a": [date(2026, 1, 5)]})
    with pytest.raises(ComputeError, match="got date"):
        frame.select(between(OFFICE, "a", "a"))


def test_instant_out_of_range_gives_the_value() -> None:
    values = pl.Series("a", [2**60]).cast(pl.Datetime("ms", "UTC"))
    with pytest.raises(ComputeError, match=f"{2**60} ms .* outside the supported"):
        values.to_frame().select(between(OFFICE, "a", "a"))


def test_result_that_does_not_fit_is_an_error() -> None:
    schedule = Schedule([WorkDay(time(9, 0, 0, 500), time(17))])
    hours = [MONDAY, MONDAY + timedelta(hours=10)]
    fine = pl.DataFrame({"a": column(hours[:1]), "b": column(hours[1:])})
    expected = timedelta(hours=1) - timedelta(microseconds=500)
    assert fine.select(between(schedule, "a", "b")).item() == expected
    coarse = fine.cast(pl.Datetime("ms", "UTC"))
    with pytest.raises(ComputeError, match=r"does not fit duration\[ms\]"):
        coarse.select(between(schedule, "a", "b"))


def test_combined_schedule_is_a_type_error() -> None:
    with pytest.raises(TypeError, match=r"expected a workclock\.Schedule"):
        between(OFFICE & OFFICE, "a", "b")  # type: ignore[arg-type]


def test_schedule_over_a_format_limit_raises_before_the_query() -> None:
    days = Holidays(MONDAY.date() + timedelta(days=i) for i in range(8193))
    with pytest.raises(ValueError, match="exceeds"):
        between(Schedule([*OFFICE.rules, days]), "a", "b")


def test_docstring_example() -> None:
    results = doctest.testmod(polars_workclock)
    assert results.attempted > 0
    assert results.failed == 0
