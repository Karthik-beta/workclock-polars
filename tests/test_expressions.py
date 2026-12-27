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
from polars_workclock import add, between, is_working
from support.fixture import Add, Between, Case, IsWorking, Sub, load
from support.typed import build
from workclock import Holidays, Schedule, WorkDay

Unit = Literal["ms", "us", "ns"]

FIXTURE = load()
BETWEEN = [case for case in FIXTURE.cases if isinstance(case.op, Between)]
ADD = [case for case in FIXTURE.cases if isinstance(case.op, Add | Sub)]
IS_WORKING = [case for case in FIXTURE.cases if isinstance(case.op, IsWorking)]
OFFICE = Schedule([WorkDay(time(9), time(17))])
MONDAY = datetime(2026, 1, 5, tzinfo=UTC)


def column(values: Sequence[datetime | None], unit: Unit = "us") -> pl.Series:
    utc = [None if value is None else value.astimezone(UTC) for value in values]
    return pl.Series(utc, dtype=pl.Datetime(unit, "UTC"))


def fits(unit: Unit, *values: datetime) -> bool:
    return unit != "ns" or all(1678 <= value.year <= 2261 for value in values)


def collect(frame: pl.DataFrame, expr: pl.Expr, engine: str) -> pl.Series:
    if engine == "eager":
        return frame.select(expr).to_series()
    lazy = frame.lazy().select(expr)
    if engine == "streaming":
        return lazy.collect(engine="streaming").to_series()
    return lazy.collect().to_series()


@pytest.mark.parametrize("engine", ["eager", "lazy", "streaming"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("case", BETWEEN, ids=[case.id for case in BETWEEN])
def test_between_matches_design_example(case: Case, unit: Unit, engine: str) -> None:
    assert isinstance(case.op, Between)
    a, b = case.op.a, case.op.b
    if not fits(unit, a, b):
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
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("case", ADD, ids=[case.id for case in ADD])
def test_add_matches_design_example(case: Case, unit: Unit, engine: str) -> None:
    assert isinstance(case.op, Add | Sub)
    t, d = case.op.t, case.op.d
    if isinstance(case.op, Sub):
        d = -d
    if not fits(unit, t):
        pytest.skip("nanoseconds cannot hold these instants")
    durations = pl.Series([d, d, None], dtype=pl.Duration(unit))
    frame = pl.DataFrame({"t": column([t, None, t], unit), "d": durations})
    expr = add(build(FIXTURE.schedules[case.schedule]), "t", "d")
    if case.expect == "out_of_range":
        with pytest.raises(ComputeError, match="result is outside the supported range"):
            collect(frame, expr, engine)
        return
    result = collect(frame, expr, engine)
    assert result.name == "t"
    assert result.dtype == pl.Datetime(unit, "UTC")
    assert result.to_list() == [case.expect, None, None]


@pytest.mark.parametrize("engine", ["eager", "lazy", "streaming"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("case", IS_WORKING, ids=[case.id for case in IS_WORKING])
def test_is_working_matches_design_example(case: Case, unit: Unit, engine: str) -> None:
    assert isinstance(case.op, IsWorking)
    t = case.op.t
    if not fits(unit, t):
        pytest.skip("nanoseconds cannot hold these instants")
    frame = pl.DataFrame({"t": column([t, None, t], unit)})
    schedule = build(FIXTURE.schedules[case.schedule])
    result = collect(frame, is_working(schedule, "t"), engine)
    assert result.name == "t"
    assert result.dtype == pl.Boolean
    assert result.to_list() == [case.expect, None, case.expect]


@pytest.mark.parametrize("engine", ["eager", "lazy", "streaming"])
def test_many_rows_match_between_many(engine: str) -> None:
    starts = [MONDAY + timedelta(minutes=7 * i) for i in range(200_000)]
    end = MONDAY + timedelta(days=400)
    frame = pl.DataFrame({"start": column(starts)})
    result = collect(frame, between(OFFICE, "start", end), engine)
    assert result.to_list() == OFFICE.between_many(starts, [end] * len(starts))


@pytest.mark.parametrize("engine", ["eager", "lazy", "streaming"])
def test_many_rows_match_add_many_and_is_working(engine: str) -> None:
    starts = [MONDAY + timedelta(minutes=7 * i) for i in range(200_000)]
    frame = pl.DataFrame({"start": column(starts)})
    result = collect(frame, add(OFFICE, "start", timedelta(hours=20)), engine)
    assert result.to_list() == OFFICE.add_many(starts, timedelta(hours=20))
    result = collect(frame, is_working(OFFICE, "start"), engine)
    assert result.to_list() == [OFFICE.is_working(start) for start in starts]


def test_single_start_and_empty_column() -> None:
    frame = pl.DataFrame({"end": column([MONDAY + timedelta(hours=10), None])})
    expr = between(OFFICE, pl.lit(MONDAY), "end")
    assert frame.select(expr).to_series().to_list() == [timedelta(hours=1), None]
    assert frame.clear().select(expr).height == 0


def test_add_single_values_and_empty_column() -> None:
    hours = pl.Series([timedelta(hours=1), None, timedelta(hours=-1)])
    frame = pl.DataFrame({"d": hours})
    expr = add(OFFICE, MONDAY, pl.col("d"))
    assert frame.select(expr).to_series().to_list() == [
        MONDAY + timedelta(hours=10),
        None,
        MONDAY - timedelta(days=3) + timedelta(hours=16),
    ]
    assert frame.clear().select(expr).height == 0
    both = pl.select(add(OFFICE, MONDAY, timedelta(hours=1)))
    assert both.item() == MONDAY + timedelta(hours=10)


def test_is_working_single_value_and_empty_column() -> None:
    assert pl.select(is_working(OFFICE, MONDAY + timedelta(hours=9))).item() is True
    empty = pl.DataFrame({"t": column([])})
    assert empty.select(is_working(OFFICE, "t")).schema == {"t": pl.Boolean}


def test_add_keeps_the_zone_of_the_column() -> None:
    start = column([MONDAY], "ms").dt.convert_time_zone("Asia/Kolkata")
    lazy = start.to_frame("t").lazy().select(add(OFFICE, "t", timedelta(hours=1)))
    dtype = pl.Datetime("us", "Asia/Kolkata")
    assert lazy.collect_schema() == {"t": dtype}
    result = lazy.collect().to_series()
    assert result.dtype == dtype
    assert result.to_list() == [MONDAY + timedelta(hours=10)]


def test_add_has_the_finer_unit() -> None:
    hour = [timedelta(hours=1)]
    frame = pl.DataFrame(
        {
            "t_ms": column([MONDAY], "ms"),
            "t_ns": column([MONDAY], "ns"),
            "d_ms": pl.Series(hour, dtype=pl.Duration("ms")),
            "d_ns": pl.Series(hour, dtype=pl.Duration("ns")),
        }
    )
    result = frame.lazy().select(
        add(OFFICE, "t_ms", "d_ns"), add(OFFICE, "t_ns", "d_ms")
    )
    ns = pl.Datetime("ns", "UTC")
    assert result.collect_schema() == {"t_ms": ns, "t_ns": ns}
    assert result.collect().row(0) == (MONDAY + timedelta(hours=10),) * 2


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


EXPRESSIONS = pytest.mark.parametrize(
    "expr",
    [
        between(OFFICE, "a", "a"),
        add(OFFICE, "a", timedelta(hours=1)),
        is_working(OFFICE, "a"),
    ],
    ids=["between", "add", "is_working"],
)


@EXPRESSIONS
def test_naive_column_names_the_fix(expr: pl.Expr) -> None:
    frame = pl.DataFrame({"a": [datetime(2026, 1, 5)]})
    with pytest.raises(ComputeError, match=r"dt\.replace_time_zone"):
        frame.select(expr)


@EXPRESSIONS
def test_other_dtypes_are_not_cast(expr: pl.Expr) -> None:
    frame = pl.DataFrame({"a": [date(2026, 1, 5)]})
    with pytest.raises(ComputeError, match="got date"):
        frame.select(expr)


def test_add_takes_only_a_duration() -> None:
    frame = pl.DataFrame({"a": column([MONDAY]), "hours": [1]})
    with pytest.raises(ComputeError, match="can only add a duration, got i64"):
        frame.select(add(OFFICE, "a", "hours"))


@EXPRESSIONS
def test_instant_out_of_range_gives_the_value(expr: pl.Expr) -> None:
    values = pl.Series("a", [2**60]).cast(pl.Datetime("ms", "UTC"))
    with pytest.raises(ComputeError, match=f"{2**60} ms .* outside the supported"):
        values.to_frame().select(expr)


def test_add_without_working_time_gives_the_row() -> None:
    schedule = build(FIXTURE.schedules["sao_paulo_break"])
    frame = pl.DataFrame({"a": column([datetime(2021, 1, 1, tzinfo=UTC)])})
    message = "no working time found, adding PT1H to 2021-01-01T00:00:00Z"
    with pytest.raises(ComputeError, match=message):
        frame.select(add(schedule, "a", timedelta(hours=1)))


def test_add_result_that_does_not_fit_is_an_error() -> None:
    schedule = Schedule([WorkDay(time(9, 0, 0, 500), time(17))])
    fine = pl.DataFrame({"a": column([MONDAY]), "d": [timedelta(hours=1)]})
    expected = MONDAY + timedelta(hours=10, microseconds=500)
    assert fine.select(add(schedule, "a", "d")).item() == expected
    coarse = fine.cast({"a": pl.Datetime("ms", "UTC"), "d": pl.Duration("ms")})
    with pytest.raises(ComputeError, match=r"does not fit datetime\[ms\]"):
        coarse.select(add(schedule, "a", "d"))
    # Nanoseconds end on 2262-04-11.
    late = pl.DataFrame({"a": column([datetime(2262, 4, 10, tzinfo=UTC)], "ns")})
    with pytest.raises(ComputeError, match=r"does not fit datetime\[ns\]"):
        late.select(add(OFFICE, "a", timedelta(hours=40)))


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
    with pytest.raises(TypeError, match=r"expected a workclock\.Schedule"):
        add(OFFICE & OFFICE, "a", "b")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"expected a workclock\.Schedule"):
        is_working(OFFICE & OFFICE, "a")  # type: ignore[arg-type]


def test_schedule_over_a_format_limit_raises_before_the_query() -> None:
    days = Holidays(MONDAY.date() + timedelta(days=i) for i in range(8193))
    with pytest.raises(ValueError, match="exceeds"):
        between(Schedule([*OFFICE.rules, days]), "a", "b")


def test_docstring_example() -> None:
    results = doctest.testmod(polars_workclock)
    assert results.attempted > 0
    assert results.failed == 0
