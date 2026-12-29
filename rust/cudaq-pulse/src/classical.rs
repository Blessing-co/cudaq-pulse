// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host libraries for classical pulse workflows.

#[doc = include_str!("python_links/classical/calibration.md")]
pub mod calibration;
#[doc = include_str!("python_links/classical/calibration_loop.md")]
pub mod calibration_loop;
#[doc = include_str!("python_links/classical/emulation.md")]
pub mod emulation;
pub mod qec;

mod host;
mod link;

pub use host::{
    Bits, FixedBitHostFunction, FixedHostFields, FixedHostFunction, HostAnswer, HostFunction,
    Length,
};
pub use link::{Link, LinkError, LinkOptions};

use crate::{BuildError, BuildResult, ClassicalFunction, ClassicalType};

pub(crate) fn base_name(name: &str) -> &str {
    name.rsplit_once("__")
        .filter(|(_, suffix)| {
            suffix.split('_').all(|width| {
                let width = width.strip_prefix('i').unwrap_or(width);
                !width.is_empty() && width.bytes().all(|digit| digit.is_ascii_digit())
            })
        })
        .map_or(name, |(base, _)| base)
}

/// Declare a controller source that returns a uniform index from `0..count`.
///
/// The source takes no arguments and defaults to link zero and zero latency.
/// Change its name, link, or timing through the returned declaration before using it
/// with the bare kernel operations `submit_classical` and `wait_classical`.
/// To match Python's `max_latency_ns` keyword, set both `nominal_ns` and `maximum_ns`.
/// The upper bound keeps every possible reply exact at the native call boundary.
#[doc = include_str!("python_links/classical/random_index.md")]
pub fn random_index(count: i64) -> BuildResult<ClassicalFunction> {
    if !(2..=(1_i64 << 53)).contains(&count) {
        return Err(BuildError::InvalidInput(
            "random_index needs at least 2 values and at most 2^53",
        ));
    }
    let mut function = ClassicalFunction::new("random_index", 0.0);
    function.results.push(ClassicalType::I64);
    function.random_count = Some(count);
    Ok(function)
}
