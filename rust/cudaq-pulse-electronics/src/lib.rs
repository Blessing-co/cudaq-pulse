// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control electronics implementation and shared frontend helpers.

#[doc(hidden)]
pub mod calibration_search;
#[doc(hidden)]
pub mod controller;
#[doc(hidden)]
pub mod drift;
pub mod electronics;

#[doc(hidden)]
pub mod units;

#[doc(hidden)]
pub use cudaq_pulse_common::{formatting, timing};
