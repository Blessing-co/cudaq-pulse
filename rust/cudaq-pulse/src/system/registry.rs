// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, LazyLock, Mutex, PoisonError, RwLock},
};

use super::{Problem, ProblemKind, QuantumSystem, SystemError, target};
use crate::formatting::PythonString;

type Factory = dyn Fn(Option<&str>) -> Result<QuantumSystem, SystemError> + Send + Sync;

struct RegisteredSystem {
    factory: Box<Factory>,
    process_systems: Mutex<BTreeMap<String, Arc<QuantumSystem>>>,
}

static REGISTERED: LazyLock<RwLock<BTreeMap<String, Arc<RegisteredSystem>>>> =
    LazyLock::new(RwLock::default);

thread_local! {
    static ACTIVE: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Add or replace a named quantum-system factory for this process.
/// The factory receives the argument after `:` or `None` for a bare name.
/// The registered name can be used in [`QuantumSystem::from_spec`] and the environment.
#[doc = include_str!("../python_links/system/register_quantum_system.md")]
pub fn register_quantum_system(
    name: impl Into<String>,
    factory: impl Fn(Option<&str>) -> Result<QuantumSystem, SystemError> + Send + Sync + 'static,
) -> Result<(), SystemError> {
    let name = name.into();
    if name.is_empty() || name.contains(':') || name.trim() != name {
        return Err(invalid_name(format!(
            "invalid quantum system name {}",
            PythonString(&name)
        )));
    }
    let entry = Arc::new(RegisteredSystem {
        factory: Box::new(factory),
        process_systems: Mutex::default(),
    });
    let previous = REGISTERED
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(name, entry);
    drop(previous);
    Ok(())
}

/// List the embedded presets and runtime factory names in ascending order.
#[doc = include_str!("../python_links/system/available_quantum_systems.md")]
pub fn available_quantum_systems() -> Vec<String> {
    let mut names: BTreeSet<_> = target::registered_names()
        .into_iter()
        .map(str::to_owned)
        .collect();
    names.extend(
        REGISTERED
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .cloned(),
    );
    names.into_iter().collect()
}

pub(super) fn resolve(spec: &str, process: bool) -> Option<Result<QuantumSystem, SystemError>> {
    let (name, argument) = spec
        .split_once(':')
        .map_or((spec, None), |(name, argument)| (name, Some(argument)));
    let entry = REGISTERED
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(name)
        .cloned()?;
    Some(entry.resolve(spec, argument, process))
}

impl RegisteredSystem {
    fn resolve(
        &self,
        spec: &str,
        argument: Option<&str>,
        process: bool,
    ) -> Result<QuantumSystem, SystemError> {
        if process {
            let cached = self
                .process_systems
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(spec)
                .cloned();
            if let Some(cached) = cached {
                return Ok(cached.as_ref().clone());
            }
        }
        let active = ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            if active.iter().any(|current| current == spec) {
                return Err(invalid_name(format!(
                    "recursive quantum system factory for {}",
                    PythonString(spec)
                )));
            }
            active.push(spec.to_owned());
            Ok(Resolving)
        })?;
        let mut system = (self.factory)(argument)?.with_registered_source(spec);
        drop(active);
        system.name = spec.to_owned();
        system.factory_reference = true;
        if process {
            let system = Arc::new(system);
            let cached = self
                .process_systems
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(spec.to_owned())
                .or_insert_with(|| Arc::clone(&system))
                .clone();
            return Ok(cached.as_ref().clone());
        }
        Ok(system)
    }
}

struct Resolving;

impl Drop for Resolving {
    fn drop(&mut self) {
        ACTIVE.with(|active| {
            active.borrow_mut().pop();
        });
    }
}

fn invalid_name(message: String) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: "name".into(),
        kind: ProblemKind::Invalid,
        message,
        value: None,
        fix: None,
    }])
}
