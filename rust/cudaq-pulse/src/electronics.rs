// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compose control electronics from shared parts and derive controller timing.
//!
//! Reuse an [`Rc`](std::rc::Rc) to share an instrument part between lines. The wiring keeps
//! each physical converter, sequencer, tone bank and memory distinct by identity.
//! [`Rack::derive`] returns a [`System`] with a control-system description and
//! the derivation of its delays and resource limits.

#[doc(inline)]
pub use cudaq_pulse_electronics::electronics::*;

#[cfg(feature = "macros")]
pub use cudaq_pulse_macros::Component;
