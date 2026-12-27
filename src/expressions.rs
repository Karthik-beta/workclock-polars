// SPDX-FileCopyrightText: 2026 Karthik P
// SPDX-License-Identifier: MIT

use jiff::{SignedDuration, Timestamp};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;
use workclock_ffi::{parse_schedule, ParsedSchedule};

#[derive(Deserialize)]
struct ScheduleKwargs {
    schedule: String,
}

const COMBINED: &str = "combined schedules are not supported";

fn parse(kwargs: &ScheduleKwargs) -> PolarsResult<ParsedSchedule> {
    parse_schedule(kwargs.schedule.as_bytes())
        .map_err(|error| polars_err!(InvalidOperation: "{error}"))
}

fn zoned(dtype: &DataType) -> PolarsResult<(TimeUnit, &TimeZone)> {
    match dtype {
        DataType::Datetime(unit, Some(zone)) => Ok((*unit, zone)),
        DataType::Datetime(_, None) => polars_bail!(
            InvalidOperation: "workclock needs time-zone-aware datetimes, got {dtype}; \
             name the zone with dt.replace_time_zone"
        ),
        _ => polars_bail!(
            InvalidOperation: "workclock needs time-zone-aware datetimes, got {dtype}"
        ),
    }
}

/// The finer of two units, which holds the values of both exactly.
fn finer(a: TimeUnit, b: TimeUnit) -> TimeUnit {
    if nanoseconds(a) < nanoseconds(b) {
        a
    } else {
        b
    }
}

fn nanoseconds(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Nanoseconds => 1,
        TimeUnit::Microseconds => 1_000,
        TimeUnit::Milliseconds => 1_000_000,
    }
}

/// `nanos` in `unit`, or `None` if it is not a whole number that fits.
fn exact(nanos: i128, unit: TimeUnit) -> Option<i64> {
    if nanos % nanoseconds(unit) != 0 {
        return None;
    }
    i64::try_from(nanos / nanoseconds(unit)).ok()
}

fn instant(value: i64, unit: TimeUnit) -> PolarsResult<Timestamp> {
    Timestamp::from_nanosecond(i128::from(value) * nanoseconds(unit)).map_err(|_| {
        polars_err!(
            ComputeError: "{value} {unit} since 1970-01-01 is outside the supported range \
             -009999-01-02T01:59:59Z to 9999-12-30T22:00:00Z"
        )
    })
}

fn between_output(fields: &[Field]) -> PolarsResult<Field> {
    let unit = finer(zoned(fields[0].dtype())?.0, zoned(fields[1].dtype())?.0);
    Ok(Field::new(
        fields[0].name().clone(),
        DataType::Duration(unit),
    ))
}

// `polars_expr` passes the arguments by value.
#[allow(clippy::needless_pass_by_value)]
#[polars_expr(output_type_func=between_output)]
fn between(inputs: &[Series], kwargs: ScheduleKwargs) -> PolarsResult<Series> {
    let ParsedSchedule::Schedule(schedule) = parse(&kwargs)? else {
        polars_bail!(InvalidOperation: COMBINED)
    };
    let (start_unit, _) = zoned(inputs[0].dtype())?;
    let (end_unit, _) = zoned(inputs[1].dtype())?;
    let unit = finer(start_unit, end_unit);

    let durations: Int64Chunked = arity::broadcast_try_binary_elementwise(
        inputs[0].datetime()?.physical(),
        inputs[1].datetime()?.physical(),
        |start: Option<i64>, end: Option<i64>| -> PolarsResult<Option<i64>> {
            let (Some(start), Some(end)) = (start, end) else {
                return Ok(None);
            };
            let start = instant(start, start_unit)?;
            let end = instant(end, end_unit)?;
            // A shift can start or end between two ticks of a coarse unit.
            let worked = exact(schedule.between(start, end).as_nanos(), unit);
            worked.map(Some).ok_or_else(|| {
                polars_err!(
                    ComputeError: "the working time from {start} to {end} does not fit \
                     duration[{unit}]"
                )
            })
        },
    )?;
    Ok(durations.into_duration(unit).into_series())
}

fn amount_unit(dtype: &DataType) -> PolarsResult<TimeUnit> {
    match dtype {
        DataType::Duration(unit) => Ok(*unit),
        _ => polars_bail!(InvalidOperation: "workclock can only add a duration, got {dtype}"),
    }
}

fn add_output(fields: &[Field]) -> PolarsResult<Field> {
    let (unit, zone) = zoned(fields[0].dtype())?;
    let unit = finer(unit, amount_unit(fields[1].dtype())?);
    Ok(Field::new(
        fields[0].name().clone(),
        DataType::Datetime(unit, Some(zone.clone())),
    ))
}

#[allow(clippy::needless_pass_by_value)]
#[polars_expr(output_type_func=add_output)]
fn add(inputs: &[Series], kwargs: ScheduleKwargs) -> PolarsResult<Series> {
    let ParsedSchedule::Schedule(schedule) = parse(&kwargs)? else {
        polars_bail!(InvalidOperation: COMBINED)
    };
    let (start_unit, zone) = zoned(inputs[0].dtype())?;
    let amount_unit = amount_unit(inputs[1].dtype())?;
    let unit = finer(start_unit, amount_unit);

    let results: Int64Chunked = arity::broadcast_try_binary_elementwise(
        inputs[0].datetime()?.physical(),
        inputs[1].duration()?.physical(),
        |start: Option<i64>, amount: Option<i64>| -> PolarsResult<Option<i64>> {
            let (Some(start), Some(amount)) = (start, amount) else {
                return Ok(None);
            };
            let start = instant(start, start_unit)?;
            let amount =
                SignedDuration::from_nanos_i128(i128::from(amount) * nanoseconds(amount_unit));
            let result = schedule.add(start, amount).map_err(
                |error| polars_err!(ComputeError: "{error}, adding {amount} to {start}"),
            )?;
            let value = exact(result.as_nanosecond(), unit);
            value.map(Some).ok_or_else(|| {
                polars_err!(
                    ComputeError: "the result {result} of adding {amount} to {start} does not \
                     fit datetime[{unit}]"
                )
            })
        },
    )?;
    Ok(results
        .into_datetime(unit, Some(zone.clone()))
        .into_series())
}

fn is_working_output(fields: &[Field]) -> PolarsResult<Field> {
    zoned(fields[0].dtype())?;
    Ok(Field::new(fields[0].name().clone(), DataType::Boolean))
}

#[allow(clippy::needless_pass_by_value)]
#[polars_expr(output_type_func=is_working_output)]
fn is_working(inputs: &[Series], kwargs: ScheduleKwargs) -> PolarsResult<Series> {
    let ParsedSchedule::Schedule(schedule) = parse(&kwargs)? else {
        polars_bail!(InvalidOperation: COMBINED)
    };
    let (unit, _) = zoned(inputs[0].dtype())?;

    let working: BooleanChunked = arity::try_unary_elementwise(
        inputs[0].datetime()?.physical(),
        |at: Option<i64>| -> PolarsResult<Option<bool>> {
            at.map(|at| instant(at, unit).map(|at| schedule.is_working(at)))
                .transpose()
        },
    )?;
    Ok(working.into_series())
}
