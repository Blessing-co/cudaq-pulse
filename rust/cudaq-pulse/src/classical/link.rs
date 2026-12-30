// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde::Deserialize;
use serde_json::{Number, Value, json};

use crate::{
    formatting::{PythonArguments, PythonFloat, PythonTuple, write_python_tuple},
    system::ControllerConfiguration,
};

const TIMING_FIELDS: [&str; 3] = ["fixed_ns", "bytes_per_ns", "feedback_ns"];

/// Configuration for a link to a classical service.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LinkOptions {
    /// Fixed time to send a request, in nanoseconds.
    pub fixed_ns: f64,
    /// Link bandwidth in bytes per nanosecond. Zero indicates unlimited bandwidth.
    pub bytes_per_ns: f64,
    /// Delay from an answer's arrival until a pulse can use it, in nanoseconds.
    pub feedback_ns: f64,
    /// Number of requests that may be outstanding.
    pub slots: i64,
    /// Maximum request or answer size in bytes, including the header.
    pub slot_bytes: i64,
    /// Reached controller indices. An omitted list reaches the entire control system.
    pub controllers: Option<Vec<usize>>,
    /// Whether each reached controller owns an independent link instance.
    pub per_controller: bool,
}

impl Default for LinkOptions {
    fn default() -> Self {
        Self {
            fixed_ns: 0.0,
            bytes_per_ns: 0.0,
            feedback_ns: 0.0,
            slots: 64,
            slot_bytes: 1024,
            controllers: None,
            per_controller: false,
        }
    }
}

/// A link configuration that failed validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinkError(String);

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LinkError {}

/// The validated timing, capacity, and reach of a classical service link.
///
/// Links read from a [`ControlSystem`](crate::system::ControlSystem) display
/// their reached controller configurations. Links created with options alone
/// display the supplied controller indices.
#[derive(Clone)]
#[doc = include_str!("../python_links/classical/Link.md")]
pub struct Link {
    options: LinkOptions,
    display: Option<Box<LinkDisplay>>,
}

#[derive(Clone, Default)]
struct LinkDisplay {
    integer_timings: [Option<Number>; 3],
    controllers: Option<Vec<Value>>,
}

impl PartialEq for Link {
    fn eq(&self, other: &Self) -> bool {
        self.options == other.options
    }
}

impl fmt::Debug for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Link").field(&self.options).finish()
    }
}

impl fmt::Display for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Link(")?;
        let mut args = PythonArguments::default();
        let timings = [self.fixed_ns(), self.bytes_per_ns(), self.feedback_ns()];
        for (index, (name, value)) in TIMING_FIELDS.into_iter().zip(timings).enumerate() {
            if value != 0.0 {
                match self
                    .display
                    .as_ref()
                    .and_then(|data| data.integer_timings[index].as_ref())
                {
                    Some(number) => args.write(f, name, number)?,
                    _ => args.write(f, name, PythonFloat(value))?,
                }
            }
        }
        let defaults = LinkOptions::default();
        if self.slots() != defaults.slots {
            args.write(f, "slots", self.slots())?;
        }
        if self.slot_bytes() != defaults.slot_bytes {
            args.write(f, "slot_bytes", self.slot_bytes())?;
        }
        if let Some(indices) = self.controllers() {
            args.write_with(f, "controllers", |f| {
                if let Some(records) = self
                    .display
                    .as_ref()
                    .and_then(|data| data.controllers.as_ref())
                {
                    write_python_tuple(f, records.iter().map(ControllerConfiguration::from_record))
                } else {
                    fmt::Display::fmt(&PythonTuple(indices), f)
                }
            })?;
        }
        if self.per_controller() {
            args.write(f, "per_controller", "True")?;
        }
        f.write_str(")")
    }
}

impl Link {
    /// Validate timing, bandwidth, and request storage bounds.
    pub fn new(options: LinkOptions) -> Result<Self, LinkError> {
        for (name, value) in [
            ("fixed_ns", options.fixed_ns),
            ("bytes_per_ns", options.bytes_per_ns),
            ("feedback_ns", options.feedback_ns),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(LinkError(format!(
                    "Link.{name} must be a finite number >= 0, got {}",
                    PythonFloat(value)
                )));
            }
        }
        if options.slots < 1 {
            return Err(LinkError(format!(
                "Link.slots is how many requests the link holds at once, an int of 1 or more; got {}",
                options.slots
            )));
        }
        if options.slot_bytes <= 24 {
            return Err(LinkError(format!(
                "Link.slot_bytes must exceed the 24-byte header, got {}",
                options.slot_bytes
            )));
        }
        Ok(Self {
            options,
            display: None,
        })
    }

    /// Decode a link record in the system-file format.
    pub fn from_dict(value: &Value) -> Result<Self, LinkError> {
        let options =
            LinkOptions::deserialize(value).map_err(|error| LinkError(error.to_string()))?;
        let mut link = Self::new(options)?;
        let integer_timings = TIMING_FIELDS.map(|name| {
            value[name]
                .as_number()
                .filter(|number| !number.is_f64() && number.as_f64() != Some(0.0))
                .cloned()
        });
        if integer_timings.iter().any(Option::is_some) {
            link.display = Some(Box::new(LinkDisplay {
                integer_timings,
                controllers: None,
            }));
        }
        Ok(link)
    }

    pub(crate) fn set_display_controllers(&mut self, controllers: Vec<Value>) {
        self.display.get_or_insert_with(Box::default).controllers = Some(controllers);
    }

    /// Fixed send cost in nanoseconds.
    #[doc = include_str!("../python_links/classical/Link/fixed_ns.md")]
    pub fn fixed_ns(&self) -> f64 {
        self.options.fixed_ns
    }

    /// Transfer bandwidth in bytes per nanosecond.
    #[doc = include_str!("../python_links/classical/Link/bytes_per_ns.md")]
    pub fn bytes_per_ns(&self) -> f64 {
        self.options.bytes_per_ns
    }

    /// Delay added after each answer, in nanoseconds.
    #[doc = include_str!("../python_links/classical/Link/feedback_ns.md")]
    pub fn feedback_ns(&self) -> f64 {
        self.options.feedback_ns
    }

    /// The number of concurrently issued requests the link can hold.
    #[doc = include_str!("../python_links/classical/Link/slots.md")]
    pub fn slots(&self) -> i64 {
        self.options.slots
    }

    /// The maximum number of message bytes, including the header.
    #[doc = include_str!("../python_links/classical/Link/slot_bytes.md")]
    pub fn slot_bytes(&self) -> i64 {
        self.options.slot_bytes
    }

    /// The reached controller indices, or all controllers if unspecified.
    #[doc = include_str!("../python_links/classical/Link/controllers.md")]
    pub fn controllers(&self) -> Option<&[usize]> {
        self.options.controllers.as_deref()
    }

    /// Whether each reached controller has its own link instance and storage.
    #[doc = include_str!("../python_links/classical/Link/per_controller.md")]
    pub fn per_controller(&self) -> bool {
        self.options.per_controller
    }

    /// The transfer and storage costs in the format used by the system reader.
    #[doc = include_str!("../python_links/classical/Link/cost.md")]
    pub fn cost(&self) -> Value {
        let mut data = json!({
            "fixed_ns": self.options.fixed_ns,
            "bytes_per_ns": self.options.bytes_per_ns,
            "feedback_ns": self.options.feedback_ns,
            "slots": self.options.slots,
            "slot_bytes": self.options.slot_bytes,
        });
        if self.options.per_controller {
            data["per_controller"] = Value::Bool(true);
        }
        data
    }

    /// Format a classical link entry for an MLIR module's `classical.links` attribute.
    #[doc = include_str!("../python_links/classical/Link/attribute.md")]
    pub fn attribute(&self, uncertainty_ns: f64, name: Option<&str>) -> String {
        let uncertainty = if uncertainty_ns == 0.0 {
            String::new()
        } else {
            format!(
                "start_uncertainty_ns = {} : f64, ",
                PythonFloat(uncertainty_ns)
            )
        };
        let instance = if self.options.per_controller {
            format!(", per_controller, name = \"{}\"", name.unwrap_or_default())
        } else {
            String::new()
        };
        format!(
            "{{fixed_ns = {} : f64, bytes_per_ns = {} : f64, feedback_ns = {} : f64, \
              {uncertainty}slots = {} : i64, slot_bytes = {} : i64{instance}}}",
            PythonFloat(self.options.fixed_ns),
            PythonFloat(self.options.bytes_per_ns),
            PythonFloat(self.options.feedback_ns),
            self.options.slots,
            self.options.slot_bytes,
        )
    }
}
