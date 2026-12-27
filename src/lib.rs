// SPDX-FileCopyrightText: 2026 Karthik P
// SPDX-License-Identifier: MIT

//! The compiled half of `polars_workclock`: Polars finds the expressions by
//! symbol name, and Python imports the module to check a schedule.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod expressions;

/// Raises `ValueError` if `document` is not a valid schedule.
#[pyfunction]
fn check_schedule(document: &str) -> PyResult<()> {
    match workclock_ffi::parse_schedule(document.as_bytes()) {
        Ok(_) => Ok(()),
        Err(error) => Err(PyValueError::new_err(error.to_string())),
    }
}

#[pymodule]
#[pyo3(name = "_plugin")]
fn plugin(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(check_schedule, module)?)
}
