// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interfaces for explicit Rust controller backends consuming flat exports.

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock, RwLock},
};

use serde_json::Value;

use crate::formatting::PythonString;
use crate::system::QuantumSystem;

#[cfg(feature = "macros")]
mod corpus;
mod validation;

#[cfg(feature = "macros")]
pub use corpus::{ValidationOptions, validate, validate_flat, validate_with_options};
#[doc(inline)]
pub use cudaq_pulse_codec::backends::{
    BackendError, BackendProblem, FORMAT, FlatCondition, FlatEvent, FlatGain, FlatLimits, FlatLine,
    FlatLink, FlatProgram, GROUP, MissingBackend, PeerLatency, STRUCTURED_FORMAT, TimedInstruction,
};
pub use validation::{
    BackendValidator, ValidationEvent, ValidationReport, ValidationResult, ValidationStatus,
};

/// Result-ready cycle by (readout event index, branch line index).
pub type ResultReadyCycles = BTreeMap<(i64, i64), i64>;

/// A caller-supplied backend with explicit artifact and run-result types.
#[doc = include_str!("python_links/backends/Backend.md")]
pub trait Backend {
    /// Controller instructions or other data produced by [`Backend::emit`].
    type Artifact;
    /// Backend-specific result of running a requested number of shots.
    type Output;

    /// Human-readable name of the backend.
    fn name(&self) -> &str;

    /// The stable identity recorded when a system file binds this backend.
    fn backend_id(&self) -> Option<&str> {
        None
    }

    /// The control-system object accepted by the Rust quantum-system reader.
    fn control_system(&self) -> Value;

    /// Encode the scheduled instructions in a flat controller export.
    ///
    /// Return [`BackendError::Incompatible`] if the backend cannot represent
    /// an instruction or other feature used by the program.
    fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError>;

    /// Controller export formats consumed by this backend.
    fn formats(&self) -> &[&str] {
        &[FORMAT]
    }

    /// Encode a structured controller document.
    ///
    /// A backend advertising the structured format implements this method.
    /// The document retains unknown event kinds so the backend can explicitly
    /// refuse them during validation.
    fn emit_structured(&self, _program: &Value) -> Result<Self::Artifact, BackendError> {
        Err(BackendError::Incompatible(
            "the backend does not read structured controller exports".into(),
        ))
    }

    /// Return the cycle when each readout result becomes usable on a branch line.
    ///
    /// Keys are (readout event index, branch line index) in the supplied
    /// controller document. Cycles use that document's clock. Omitted pairs
    /// retain the controller's normal feedback timing.
    fn result_ready_cycles(
        &self,
        _program: &Value,
    ) -> Result<Option<ResultReadyCycles>, BackendError> {
        Ok(None)
    }

    /// Count native instructions by flat export line ID when the backend
    /// provides its own instruction accounting.
    fn count_instructions(
        &self,
        _program: &FlatProgram,
    ) -> Result<Option<BTreeMap<i64, u64>>, BackendError> {
        Ok(None)
    }

    /// Execute an emitted artifact for `shots_count` shots.
    fn run(
        &self,
        artifact: &Self::Artifact,
        shots_count: usize,
    ) -> Result<Self::Output, BackendError>;

    /// Read measurement outcomes from an optional offline emulator.
    ///
    /// Each row is one shot, with outcomes in measurement end-time order.
    fn emulate(
        &self,
        _artifact: &Self::Artifact,
        _shots_count: usize,
    ) -> Result<Option<Vec<Vec<i64>>>, BackendError> {
        Ok(None)
    }

    /// Timed instructions read back from the artifact, grouped by program.
    fn events(&self, _artifact: &Self::Artifact) -> Option<Vec<Vec<TimedInstruction>>> {
        None
    }

    /// Timing readback for validation, including formats that omit durations.
    /// The default uses the backend's ordinary event reader.
    fn validation_events(
        &self,
        artifact: &Self::Artifact,
    ) -> Result<Option<Vec<Vec<ValidationEvent>>>, BackendError> {
        Ok(self.events(artifact).map(|programs| {
            programs
                .into_iter()
                .map(|events| events.into_iter().map(Into::into).collect())
                .collect()
        }))
    }
}

struct RegisteredBackend<B> {
    factory: Box<dyn Fn() -> Result<B, BackendError> + Send + Sync>,
    cached: OnceLock<Arc<B>>,
}

impl<B> RegisteredBackend<B> {
    fn new(factory: impl Fn() -> Result<B, BackendError> + Send + Sync + 'static) -> Self {
        Self {
            factory: Box::new(factory),
            cached: OnceLock::new(),
        }
    }
}

/// A backend factory declared by a Rust crate linked into an application.
///
/// The application can collect declarations from several crates in a single
/// registry. A declaration exposes the name without constructing a backend.
#[cfg(feature = "linked-backends")]
pub struct LinkedBackend<B> {
    name: &'static str,
    factory: fn() -> Result<B, BackendError>,
}

#[cfg(feature = "linked-backends")]
impl<B> LinkedBackend<B> {
    /// Declare a name and a factory in a constant or static declaration.
    pub const fn new(name: &'static str, factory: fn() -> Result<B, BackendError>) -> Self {
        Self { name, factory }
    }
}

/// A typed registry of backend factories, with instances loaded on first use.
#[doc = include_str!("python_links/backends/BackendRegistry.md")]
pub struct BackendRegistry<B> {
    entries: RwLock<BTreeMap<String, Arc<RegisteredBackend<B>>>>,
    #[cfg(feature = "linked-backends")]
    linked: BTreeMap<&'static str, Arc<RegisteredBackend<B>>>,
}

impl<B> Default for BackendRegistry<B> {
    fn default() -> Self {
        Self {
            entries: RwLock::new(BTreeMap::new()),
            #[cfg(feature = "linked-backends")]
            linked: BTreeMap::new(),
        }
    }
}

impl<B: Backend> BackendRegistry<B> {
    /// Create a registry from factories declared in crates linked into the application.
    ///
    /// The last declaration under a name takes precedence. Registering a
    /// factory at runtime shadows the linked declaration until it is unregistered.
    #[cfg(feature = "linked-backends")]
    pub fn from_linked(declarations: &[LinkedBackend<B>]) -> Self
    where
        B: 'static,
    {
        let linked = declarations
            .iter()
            .map(|backend| {
                (
                    backend.name,
                    Arc::new(RegisteredBackend::new(backend.factory)),
                )
            })
            .collect();
        Self {
            entries: RwLock::new(BTreeMap::new()),
            linked,
        }
    }

    /// Add or replace the factory for a backend name.
    pub fn register(
        &self,
        name: impl Into<String>,
        factory: impl Fn() -> Result<B, BackendError> + Send + Sync + 'static,
    ) -> Result<(), BackendError> {
        let name = name.into();
        let mut characters = name.chars();
        let identifier = characters
            .next()
            .is_some_and(|first| first == '_' || unicode_ident::is_xid_start(first))
            && characters.all(unicode_ident::is_xid_continue);
        if !identifier {
            return Err(BackendError::Incompatible(format!(
                "a backend name is an identifier, got {}",
                PythonString(&name),
            )));
        }
        let old = self
            .entries
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name, Arc::new(RegisteredBackend::new(factory)));
        drop(old);
        Ok(())
    }

    /// Return a shared backend instance. Concurrent first lookups can invoke
    /// the factory more than once and share the first successful instance.
    /// A factory can access the registry while it runs.
    pub fn get(&self, name: &str) -> Result<Arc<B>, BackendError> {
        let entries = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = entries.get(name).cloned();
        #[cfg(feature = "linked-backends")]
        let entry = entry.or_else(|| self.linked.get(name).cloned());
        let entry = entry.ok_or_else(|| {
            BackendError::NotFound(MissingBackend {
                name: name.to_owned(),
                available: self.names(&entries),
            })
        })?;
        drop(entries);
        if let Some(cached) = entry.cached.get() {
            return Ok(Arc::clone(cached));
        }
        let backend = Arc::new((entry.factory)()?);
        let formats = backend.formats();
        if !formats
            .iter()
            .any(|&format| matches!(format, FORMAT | STRUCTURED_FORMAT))
        {
            let advertised = if formats.is_empty() {
                "no format".into()
            } else {
                formats.join(", ")
            };
            return Err(BackendError::Incompatible(format!(
                "backend {} reads {advertised}; this cudaq-pulse exports {FORMAT} and {STRUCTURED_FORMAT}",
                PythonString(name),
            )));
        }
        Ok(Arc::clone(entry.cached.get_or_init(|| backend)))
    }

    /// Resolve the backend named by a controller in a quantum system.
    ///
    /// A system file that binds a backend instance records its stable ID.
    /// The registered instance must have that ID before it can be used.
    pub fn of(
        &self,
        system: &QuantumSystem,
        controller: usize,
    ) -> Result<Option<Arc<B>>, BackendError> {
        let Some(record) = system
            .control_system()
            .and_then(|control| control["controllers"].get(controller))
        else {
            return Ok(None);
        };
        let binding = &record["backend"];
        if let Some(name) = binding.as_str() {
            return self.get(name).map(Some);
        }
        let (Some(name), Some(id)) = (binding["name"].as_str(), binding["id"].as_str()) else {
            return Ok(None);
        };
        let backend = self.get(name)?;
        if backend.name() != name || backend.backend_id() != Some(id) {
            return Err(BackendError::Incompatible(format!(
                "controller {controller} needs backend {name:?} with ID {id:?}"
            )));
        }
        Ok(Some(backend))
    }

    /// Return registered names in sorted order without invoking any factory.
    pub fn available(&self) -> Vec<String> {
        let registered = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.names(&registered)
    }

    fn names(&self, registered: &BTreeMap<String, Arc<RegisteredBackend<B>>>) -> Vec<String> {
        #[cfg(feature = "linked-backends")]
        {
            let names = registered
                .keys()
                .map(String::as_str)
                .chain(self.linked.keys().copied())
                .collect::<std::collections::BTreeSet<_>>();
            names.into_iter().map(str::to_owned).collect()
        }
        #[cfg(not(feature = "linked-backends"))]
        {
            registered.keys().cloned().collect()
        }
    }

    /// Resolve a named backend and validate it with the supplied options.
    #[cfg(feature = "macros")]
    pub fn validate(
        &self,
        name: &str,
        controller: Option<&Value>,
        options: &ValidationOptions,
    ) -> Result<ValidationReport, BackendError> {
        let backend = self.get(name)?;
        validate_with_options(backend.as_ref(), controller, options)
    }

    /// Remove a factory. Any instances already held by callers stay usable.
    /// A linked backend of the same name becomes visible again.
    pub fn unregister(&self, name: &str) {
        let old = self
            .entries
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(name);
        drop(old);
    }
}
