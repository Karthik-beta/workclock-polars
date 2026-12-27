# SPDX-FileCopyrightText: 2026 Karthik P
# SPDX-License-Identifier: MIT

"""Time `between` against `Schedule.between_many` on 200,000 rows.

    uv run --no-sync python benchmarks/between.py

Both start from the same Polars columns and end with a Polars column, so the
`between_many` time includes converting to lists of datetimes and back. Its
NumPy path is not timed, because NumPy is not a dependency of this repository.
"""

import os
import platform
import timeit
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from importlib.metadata import version
from statistics import median

import polars as pl
from polars_workclock import between
from workclock import Break, Holidays, Schedule, WorkDay

ROWS = 200_000
ROUNDS = 7
OFFICE = Schedule(
    [
        WorkDay(time(9), time(17)),
        Break(time(12), time(13)),
        Holidays([date(2026, 1, 1), date(2026, 4, 3), date(2026, 12, 25)]),
    ],
    time_zone="Europe/London",
)


def rows() -> pl.DataFrame:
    """Return starts spread over a year, with ends up to a week later."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    starts = [base + timedelta(minutes=i * 7919 % 525_600) for i in range(ROWS)]
    ends = [s + timedelta(minutes=i * 104_729 % 10_080) for i, s in enumerate(starts)]
    return pl.DataFrame({"start": starts, "end": ends})


def main() -> None:
    """Check that every way gives the same column, then time each."""
    frame = rows()
    expr = between(OFFICE, "start", "end")

    def many() -> pl.Series:
        starts, ends = frame["start"].to_list(), frame["end"].to_list()
        return pl.Series("start", OFFICE.between_many(starts, ends))

    ways: dict[str, Callable[[], pl.Series]] = {
        "between, eager": lambda: frame.select(expr).to_series(),
        "between, streaming": lambda: (
            frame.lazy().select(expr).collect(engine="streaming").to_series()
        ),
        "between_many, lists": many,
    }
    expected = many()
    for name, way in ways.items():
        if not way().equals(expected, check_dtypes=True):
            raise SystemExit(f"{name} gives a different column")

    packages = ("polars", "polars-workclock", "workclock")
    print(f"{ROWS:,} rows, {ROUNDS} rounds of one call each, milliseconds\n")
    print(f"Python {platform.python_version()} on {platform.platform()}")
    print(", ".join(f"{name} {version(name)}" for name in packages))
    print(f"{os.cpu_count()} CPUs, {pl.thread_pool_size()} Polars threads\n")
    print("| Method | Median | Fastest |\n| --- | ---: | ---: |")
    for name, way in ways.items():
        times = [1000 * t for t in timeit.repeat(way, number=1, repeat=ROUNDS)]
        print(f"| {name} | {median(times):.1f} | {min(times):.1f} |", flush=True)


if __name__ == "__main__":
    main()
