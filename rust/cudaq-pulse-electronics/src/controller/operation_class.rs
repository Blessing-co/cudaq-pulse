// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

/// One class of operation used by controller-side classical functions.
#[doc = include_str!("../python_links/controller/OpClass.md")]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(usize)]
pub enum OpClass {
    /// Addition or subtraction.
    Add,
    /// Multiplication.
    Mul,
    /// Division or remainder.
    Div,
    /// Comparison.
    Compare,
    /// Conditional branch.
    Branch,
    /// Data load.
    Load,
    /// Type conversion.
    Convert,
    /// Population count.
    Popcount,
    /// Square root.
    Sqrt,
    /// Exponential function.
    Exp,
    /// Logarithm.
    Log,
    /// Trigonometric function.
    Trig,
    /// A recorded loop's counter and jump per iteration.
    Loop,
}

impl OpClass {
    /// The operation classes in controller report order.
    pub const ALL: [Self; 13] = [
        Self::Add,
        Self::Mul,
        Self::Div,
        Self::Compare,
        Self::Branch,
        Self::Load,
        Self::Convert,
        Self::Popcount,
        Self::Sqrt,
        Self::Exp,
        Self::Log,
        Self::Trig,
        Self::Loop,
    ];

    /// The name used in a control system dictionary.
    pub const fn name(self) -> &'static str {
        [
            "add", "mul", "div", "compare", "branch", "load", "convert", "popcount", "sqrt", "exp",
            "log", "trig", "loop",
        ][self as usize]
    }

    /// Find an operation class by its control system name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.name() == name)
    }
}

impl fmt::Display for OpClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
