// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Deserializer, Serialize, de::Error};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;

use super::WaveformMemoryScope;

/// An operation or runtime feature a controller can execute.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[doc = include_str!("../python_links/controller/Capability.md")]
pub enum Capability {
    /// Play a drive on an output line.
    Play,
    /// Read out a qudit.
    Readout,
    /// Wait for a fixed or dynamically determined length.
    Wait,
    /// Synchronize control lines.
    Sync,
    /// Submit a classical function request.
    Call,
    /// Receive a classical answer.
    Answer,
    /// Branch on a measurement or classical answer.
    Branch,
    /// Set a tone's frequency using a runtime value.
    RuntimeFrequency,
    /// Set a tone's phase using a runtime value.
    RuntimePhase,
    /// Forward a readout result to another controller.
    ForwardOutcome,
    /// Execute a retained loop with one stored body.
    Loop,
}

impl Capability {
    /// Name used by the system-file representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Play => "play",
            Self::Readout => "readout",
            Self::Wait => "wait",
            Self::Sync => "sync",
            Self::Call => "call",
            Self::Answer => "answer",
            Self::Branch => "branch",
            Self::RuntimeFrequency => "runtime_frequency",
            Self::RuntimePhase => "runtime_phase",
            Self::ForwardOutcome => "forward_outcome",
            Self::Loop => "loop",
        }
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Outcome forwarding delay from a controller, in its own clock cycles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PeerLatency {
    /// One delay shared by all destinations.
    Uniform(u64),
    /// Delays by destination index. An unlisted destination has zero delay.
    ByController(BTreeMap<usize, u64>),
}

impl<'de> Deserialize<'de> for PeerLatency {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        if let Some(cycles) = value.as_u64() {
            return Ok(Self::Uniform(cycles));
        }
        BTreeMap::deserialize(value)
            .map(Self::ByController)
            .map_err(D::Error::custom)
    }
}

/// The scalar clock, control, and resource settings of a configured controller.
///
/// Cycle counts use the controller's own clock. Optional hardware limits are
/// absent when the controller does not set a limit.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ControllerSettings {
    /// Configured controller clock in GHz. An omitted clock uses the program clock.
    #[doc = include_str!("../python_links/controller/ControllerSettings/clock_ghz.md")]
    #[serde(default)]
    pub clock_ghz: Option<f64>,
    /// Controller cycles in one scheduling step.
    #[doc = include_str!("../python_links/controller/ControllerSettings/cycles_per_timestep.md")]
    #[serde(default = "unit_cycles")]
    pub cycles_per_timestep: u64,
    /// Controller cycles needed to issue one instruction.
    #[doc = include_str!("../python_links/controller/ControllerSettings/instruction_cycles.md")]
    #[serde(default = "unit_cycles")]
    pub instruction_cycles: u64,
    /// Minimum idle cycles between separately issued instructions.
    #[doc = include_str!("../python_links/controller/ControllerSettings/min_idle_cycles.md")]
    #[serde(default)]
    pub min_idle_cycles: u64,
    /// Minimum drive or readout duration in controller cycles, or zero.
    #[doc = include_str!("../python_links/controller/ControllerSettings/min_pulse_cycles.md")]
    #[serde(default)]
    pub min_pulse_cycles: u64,
    /// Maximum drive or readout duration in controller cycles.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_pulse_cycles.md")]
    #[serde(default)]
    pub max_pulse_cycles: Option<u64>,
    /// Configured waveform sample rate in GHz.
    #[doc = include_str!("../python_links/controller/ControllerSettings/sample_rate_ghz.md")]
    #[serde(default)]
    pub sample_rate_ghz: Option<f64>,
    /// Maximum waveform samples in one memory bank.
    #[serde(default)]
    pub waveform_memory_samples: Option<u64>,
    /// Maximum distinct tone frequencies on one line.
    #[serde(default)]
    pub max_frequencies_per_line: Option<u64>,
    /// Maximum drive or readout envelope magnitude.
    #[serde(default)]
    pub max_amplitude: Option<f64>,
    /// Recovery delay after a detector read, in controller cycles.
    #[doc = include_str!("../python_links/controller/ControllerSettings/detector_recovery_cycles.md")]
    #[serde(default)]
    pub detector_recovery_cycles: u64,
    /// Latency from a readout to dependent operations, in controller cycles.
    #[doc = include_str!("../python_links/controller/ControllerSettings/feedback_latency_cycles.md")]
    #[serde(default)]
    pub feedback_latency_cycles: u64,
    /// Busy time after an acquisition window, in controller cycles.
    #[serde(default, deserialize_with = "cycle_count")]
    pub acquisition_stop_dead_cycles: u64,
    /// Maximum drive and readout count per controller program.
    #[serde(default)]
    pub max_pulses: Option<u64>,
    /// Maximum fine delay a line can apply, in nanoseconds.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_fine_delay_ns.md")]
    #[serde(default)]
    pub max_fine_delay_ns: f64,
    /// Allowed alignment error in controller cycles.
    #[doc = include_str!("../python_links/controller/ControllerSettings/alignment_tolerance_cycles.md")]
    #[serde(default)]
    pub alignment_tolerance_cycles: f64,
    /// Whether the controller can stop waiting for an answer after a timeout.
    #[doc = include_str!("../python_links/controller/ControllerSettings/supports_timeouts.md")]
    #[serde(default = "timeouts_supported")]
    pub supports_timeouts: bool,
    /// Maximum instructions the controller can hold per program.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_instructions.md")]
    #[serde(default)]
    pub max_instructions: Option<u64>,
    /// Maximum program duration in nanoseconds.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_program_duration.md")]
    #[serde(default)]
    pub max_program_duration: Option<f64>,
    /// Whether each line has its own waveform memory.
    #[serde(default)]
    pub waveform_memory: WaveformMemoryScope,
    /// Whether oscillator frames persist across shots.
    #[doc = include_str!("../python_links/controller/ControllerSettings/persistent_frames.md")]
    #[serde(default)]
    pub persistent_frames: bool,
    /// Whether any outstanding classical call holds every line.
    #[doc = include_str!("../python_links/controller/ControllerSettings/blocks_on_calls.md")]
    #[serde(default)]
    pub blocks_on_calls: bool,
    /// Whether the scheduler spaces updates on shared update buses.
    #[doc = include_str!("../python_links/controller/ControllerSettings/space_updates.md")]
    #[serde(default)]
    pub space_updates: bool,
    /// Bound on clock skew from the system clock, in controller cycles.
    #[doc = include_str!("../python_links/controller/ControllerSettings/clock_skew_cycles.md")]
    #[serde(default)]
    pub clock_skew_cycles: u64,
    /// Feedback propagation to other controllers, in this controller's cycles.
    #[serde(default)]
    #[doc = include_str!("../python_links/controller/ControllerSettings/peer_latency_cycles.md")]
    pub peer_latency_cycles: Option<PeerLatency>,
    /// Model of the configured controller.
    #[doc = include_str!("../python_links/controller/ControllerSettings/model.md")]
    #[serde(default)]
    pub model: Option<String>,
    /// Version of the controller description.
    #[doc = include_str!("../python_links/controller/ControllerSettings/version.md")]
    #[serde(default)]
    pub version: Option<String>,
    /// Maximum envelope change per nanosecond, in units of full scale.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_slew_per_ns.md")]
    #[serde(default, deserialize_with = "analog_limit")]
    pub max_slew_per_ns: Option<f64>,
    /// Maximum absolute drive frequency offset, in hertz.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_frequency_offset_hz.md")]
    #[serde(default, deserialize_with = "analog_limit")]
    pub max_frequency_offset_hz: Option<f64>,
    /// Maximum distinct readouts in a branch condition.
    #[doc = include_str!("../python_links/controller/ControllerSettings/max_condition_readouts.md")]
    #[serde(default)]
    pub max_condition_readouts: Option<u64>,
    /// Fine-delay step in nanoseconds, or zero for a continuous fine delay.
    #[doc = include_str!("../python_links/controller/ControllerSettings/fine_delay_step_ns.md")]
    #[serde(default)]
    pub fine_delay_step_ns: f64,
}

fn unit_cycles() -> u64 {
    1
}

fn timeouts_supported() -> bool {
    true
}

fn cycle_count<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
    let value = Value::deserialize(deserializer)?;
    super::nonnegative_count(&value).ok_or_else(|| {
        D::Error::custom("acquisition_stop_dead_cycles requires a nonnegative whole number")
    })
}

fn analog_limit<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f64>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    if value.as_str() == Some("inf") {
        Ok(Some(f64::INFINITY))
    } else {
        Option::<f64>::deserialize(value).map_err(D::Error::custom)
    }
}
