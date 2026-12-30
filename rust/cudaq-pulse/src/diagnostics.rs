// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{fmt, path::PathBuf};

use crate::{
    ErrorCode, ErrorKind,
    system::{Problem, write_problem_lines},
};

/// Source coordinates supplied with a diagnostic problem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProblemLocation {
    /// File that supplied the problem.
    pub file: PathBuf,
    /// One-based line, when supplied.
    pub line: Option<usize>,
    /// One-based column, when supplied.
    pub column: Option<usize>,
    /// Source text of the line, when supplied.
    pub source: String,
}

/// A diagnostic problem and its optional source coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiagnosticProblem {
    /// The underlying validation problem.
    pub problem: Problem,
    /// File and source coordinates, when supplied.
    pub location: Option<ProblemLocation>,
}

impl From<Problem> for DiagnosticProblem {
    fn from(problem: Problem) -> Self {
        Self {
            problem,
            location: None,
        }
    }
}

impl fmt::Display for DiagnosticProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(location) = &self.location {
            write!(f, "{}", location.file.display())?;
            if let Some(line) = location.line {
                write!(f, ":{line}")?;
                if let Some(column) = location.column {
                    write!(f, ":{column}")?;
                }
            }
            f.write_str(": ")?;
        }
        self.problem.fmt(f)
    }
}

/// A caller-supplied frontend message with optional diagnostic details.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct FrontendDiagnostic {
    /// Summary of the failure, before the suggested correction.
    pub message: String,
    /// Explicit diagnostic code. Compilation and timing errors have defaults.
    pub code: Option<ErrorCode>,
    /// Suggested correction to append to the summary.
    pub fix: String,
    /// Replacement name suggested by the diagnostic, when available.
    pub did_you_mean: Option<String>,
    /// Name that was misspelled, when available.
    pub misspelled: Option<String>,
    /// Problems in reporting order.
    pub problems: Vec<DiagnosticProblem>,
}

impl FrontendDiagnostic {
    /// Create a summary without additional diagnostic details.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            fix: String::new(),
            did_you_mean: None,
            misspelled: None,
            problems: Vec::new(),
        }
    }

    /// The first problem that names a source file, if any.
    pub fn located_problem(&self) -> Option<&DiagnosticProblem> {
        self.problems
            .iter()
            .find(|problem| problem.location.is_some())
    }

    pub(crate) fn error_code(&self, kind: ErrorKind) -> Option<ErrorCode> {
        self.code
            .filter(|code| *code != ErrorCode::None)
            .or(match kind {
                ErrorKind::Compilation => Some(ErrorCode::Other),
                ErrorKind::Timing => Some(ErrorCode::Timing),
                _ => None,
            })
    }
}

impl fmt::Display for FrontendDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        if !self.fix.is_empty() {
            write!(f, "; {}", self.fix)?;
        }
        write_problem_lines(f, self.problems.len(), self.problems.iter())
    }
}
