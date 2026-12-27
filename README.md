# polars-workclock

Working time between two datetime columns, as a
[Polars](https://pola.rs) expression. It runs the
[workclock](https://github.com/Karthik-beta/workclock) engine inside the query,
so it works in lazy and streaming queries without calling back into Python.

**Not released yet.** The package is not on PyPI, and its interface may change.

## Example

```python
from datetime import datetime, time, timezone

import polars as pl
from workclock import Schedule, WorkDay

import polars_workclock as wc

office = Schedule([WorkDay(time(9), time(17))])
tickets = pl.DataFrame(
    {
        "opened": [datetime(2026, 1, 9, 16, tzinfo=timezone.utc)],
        "closed": [datetime(2026, 1, 12, 10, tzinfo=timezone.utc)],
    }
)
tickets.select(wc.between(office, "opened", "closed"))  # 2 hours
```

- Columns must be time-zone-aware. For a naive column, name its zone with
  `dt.replace_time_zone` first.
- The result is a duration in the finer time unit of the two columns. Nothing
  is rounded: a result that does not fit the unit is an error.
- A null in either column gives a null.
- Combined schedules (`office & other`) are not supported yet.

It needs Python 3.11 or later and Polars 1.44.1 or later.

## Dependencies

The plugin contains Polars' own Rust code and the packages that needs. Security
notices about them are checked in CI, and the ones that wait for a Polars
update are listed with a reason in [deny.toml](deny.toml). Today those are three
unmaintained crates. `Cargo.lock` also names `humantime` and `quick-xml`, which
have open notices but are not compiled into the plugin. This is why the
plugin has its own repository: none of that code is part of the `workclock`
package.

## Development

Building needs a stable Rust toolchain and compiles Polars, which takes a
while. The tests replay the shared examples of the workclock repository from a
checkout in `.workclock`:

```sh
git clone --depth 1 --branch v0.5.0 https://github.com/Karthik-beta/workclock .workclock
uvx --from 'maturin>=1.15,<2' maturin build --release --locked --out dist
uv sync --locked --no-install-project
uv pip install --no-deps dist/*.whl
uv run --no-sync mypy
uv run --no-sync pytest
```

The design is in workclock's
[ADR 0026](https://github.com/Karthik-beta/workclock/blob/main/docs/adr/0026-pandas-and-polars.md).
Report problems in this repository, and security problems as
[workclock's policy](https://github.com/Karthik-beta/workclock/blob/main/SECURITY.md)
describes.

## Licence

[MIT](LICENSE).
