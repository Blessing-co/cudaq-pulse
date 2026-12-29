// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{fmt, path::PathBuf};

use super::BackendError;
use crate::system::Problem;

/// A problem supplied by a backend, optionally located in its input file.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct BackendProblem {
    /// The message, input path, offending value, and suggested correction.
    pub problem: Problem,
    /// Input file the backend identified.
    pub file: Option<PathBuf>,
    /// One-based line in the file, when known.
    pub line: Option<usize>,
    /// One-based column in the line, when known.
    pub column: Option<usize>,
    /// Text of the source line, when supplied by the backend.
    pub source: Option<String>,
}

impl From<Problem> for BackendProblem {
    fn from(problem: Problem) -> Self {
        Self {
            problem,
            file: None,
            line: None,
            column: None,
            source: None,
        }
    }
}

impl fmt::Display for BackendProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(file) = &self.file {
            write!(f, "{}", file.display())?;
            if let Some(line) = self.line {
                write!(f, ":{line}")?;
                if let Some(column) = self.column {
                    write!(f, ":{column}")?;
                }
            }
            f.write_str(": ")?;
        }
        self.problem.fmt(f)
    }
}

impl BackendError {
    /// Attach backend-supplied problems, replacing any previously attached problems.
    pub fn with_problems(self, problems: Vec<BackendProblem>) -> Self {
        let original = match self {
            Self::WithProblems { error, .. } => *error,
            error => error,
        };
        if problems.is_empty() {
            original
        } else {
            Self::WithProblems {
                error: Box::new(original),
                problems,
            }
        }
    }

    /// Problems reported by the backend, in their supplied order.
    #[doc = include_str!("../python_links/backends/BackendError/problems.md")]
    pub fn problems(&self) -> &[BackendProblem] {
        match self {
            Self::WithProblems { problems, .. } => problems,
            _ => &[],
        }
    }

    /// The first reported problem that names an input file.
    #[doc = include_str!("../python_links/backends/BackendError/location.md")]
    pub fn location(&self) -> Option<&BackendProblem> {
        self.problems()
            .iter()
            .find(|problem| problem.file.is_some())
    }

    /// Whether the backend explicitly refused an incompatible input.
    pub fn is_incompatible(&self) -> bool {
        match self {
            Self::Incompatible(_) => true,
            Self::WithProblems { error, .. } => error.is_incompatible(),
            _ => false,
        }
    }
}
