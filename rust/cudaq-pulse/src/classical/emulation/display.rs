// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Display};

use super::CallTrace;
use crate::{
    ClassicalFunction, Error,
    formatting::{PythonFloat, PythonString},
    wire::display::CallValues,
};

impl CallTrace {
    /// Display this call with the argument and result shapes of its declaration.
    ///
    /// The function signature distinguishes scalars, one-element lists and IQ
    /// points, which share representations in the decoded wire values.
    ///
    /// # Errors
    /// Returns an error if the recorded values do not match the function signature.
    pub fn display_with_signature<'a>(
        &'a self,
        function: &ClassicalFunction,
    ) -> Result<impl Display + 'a, Error> {
        Ok(TraceDisplay {
            trace: self,
            values: CallValues::new(&self.inputs, &self.answer, function)?,
        })
    }
}

struct TraceDisplay<'a> {
    trace: &'a CallTrace,
    values: CallValues<'a>,
}

impl Display for TraceDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let trace = self.trace;
        write!(
            f,
            "CallTrace(function={}, submit_ns={}, latency_ns={}, budget_ns={}, in_time={}, inputs={}, answer={})",
            PythonString(&trace.function),
            PythonFloat(trace.submit_ns),
            PythonFloat(trace.latency_ns),
            PythonFloat(trace.budget_ns),
            if trace.in_time { "True" } else { "False" },
            self.values.arguments(),
            self.values.answer(),
        )
    }
}
