// SPDX-FileCopyrightText: 2026 Karthik P
// SPDX-License-Identifier: MIT

use jiff::Timestamp;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;
use workclock_ffi::{parse_schedule, ParsedSchedule};

#[derive(Deserialize)]
struct ScheduleKwargs {
    schedule: String,
}

fn zoned_unit(dtype: &DataType) -> PolarsResult<TimeUnit> {
    match dtype {
        DataType::Datetime(unit, Some(_)) => Ok(*unit),
        DataType::Datetime(_, None) => polars_bail!(
            InvalidOperation: "workclock needs time-zone-aware datetimes, got {dtype}; \
             name the zone with dt.replace_time_zone"
        ),
        _ => polars_bail!(
            InvalidOperation: "workclock needs time-zone-aware datetimes, got {dtype}"
        ),
    }
}

/// The finer unit of two columns, which holds the instants of both exactly.
fn finer_unit(a: &DataType, b: &DataType) -> PolarsResult<TimeUnit> {
    let (a, b) = (zoned_unit(a)?, zoned_unit(b)?);
    Ok(if nanoseconds(a) < nanoseconds(b) {
        a
    } else {
        b
    })
}

fn nanoseconds(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Nanoseconds => 1,
        TimeUnit::Microseconds => 1_000,
        TimeUnit::Milliseconds => 1_000_000,
    }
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
    let unit = finer_unit(fields[0].dtype(), fields[1].dtype())?;
    Ok(Field::new(
        fields[0].name().clone(),
        DataType::Duration(unit),
    ))
}

// `polars_expr` passes the arguments by value.
#[allow(clippy::needless_pass_by_value)]
#[polars_expr(output_type_func=between_output)]
fn between(inputs: &[Series], kwargs: ScheduleKwargs) -> PolarsResult<Series> {
    let schedule = match parse_schedule(kwargs.schedule.as_bytes()) {
        Ok(ParsedSchedule::Schedule(schedule)) => schedule,
        Ok(ParsedSchedule::Combined(_)) => {
            polars_bail!(InvalidOperation: "combined schedules are not supported")
        }
        Err(error) => polars_bail!(InvalidOperation: "{error}"),
    };
    let unit = finer_unit(inputs[0].dtype(), inputs[1].dtype())?;
    let (starts, ends) = (inputs[0].datetime()?, inputs[1].datetime()?);
    let (start_unit, end_unit) = (starts.time_unit(), ends.time_unit());

    let durations: Int64Chunked = arity::broadcast_try_binary_elementwise(
        starts.physical(),
        ends.physical(),
        |start: Option<i64>, end: Option<i64>| -> PolarsResult<Option<i64>> {
            let (Some(start), Some(end)) = (start, end) else {
                return Ok(None);
            };
            let start = instant(start, start_unit)?;
            let end = instant(end, end_unit)?;
            let worked = schedule.between(start, end).as_nanos();
            // A shift can start or end between two ticks of a coarse unit.
            if worked % nanoseconds(unit) == 0 {
                if let Ok(value) = i64::try_from(worked / nanoseconds(unit)) {
                    return Ok(Some(value));
                }
            }
            polars_bail!(
                ComputeError: "the working time from {start} to {end} does not fit duration[{unit}]"
            )
        },
    )?;
    Ok(durations.into_duration(unit).into_series())
}
