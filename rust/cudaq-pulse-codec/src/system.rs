// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validation problems shared by system and backend readers.

use std::fmt::{self, Display};

use serde_json::Value;

/// The reason a quantum system entry was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProblemKind {
    /// The entry fails system validation.
    Invalid,
    /// The entry uses a feature outside the Rust reader's supported set.
    Unsupported,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("python_links/system/Problem.md")]
pub struct Problem {
    /// Location of the entry in the system document.
    #[doc = include_str!("python_links/system/Problem/path.md")]
    pub path: String,
    /// Category of the validation failure.
    pub kind: ProblemKind,
    /// Explanation of the problem at this path.
    #[doc = include_str!("python_links/system/Problem/message.md")]
    pub message: String,
    /// The rejected JSON value, when available. An explicit JSON `null`
    /// is distinct from a diagnostic with no value.
    #[doc = include_str!("python_links/system/Problem/value.md")]
    pub value: Option<Value>,
    /// A suggested correction, when one is available.
    #[doc = include_str!("python_links/system/Problem/fix.md")]
    pub fix: Option<String>,
}

impl Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.path.is_empty() {
            write!(f, "{}: ", self.path)?;
        }
        f.write_str(&self.message)?;
        if let Some(fix) = self.fix.as_deref().filter(|fix| !fix.is_empty()) {
            write!(f, "; {fix}")?;
        }
        Ok(())
    }
}
