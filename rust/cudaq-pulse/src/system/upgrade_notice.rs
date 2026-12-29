// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeSet,
    fmt,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex, PoisonError},
};

use serde_json::Value;

use crate::{
    controller::{ControllerDescription, installed_descriptions},
    formatting::PythonString,
};

/// A saved controller uses a different version of an installed description.
#[doc = include_str!("../python_links/UpgradeNotice.md")]
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct UpgradeNotice {
    /// System file supplied to the reader, when the system was loaded from a file.
    pub file: Option<PathBuf>,
    /// Controller's path in the system definition.
    pub path: String,
    /// Name of the installed controller description.
    pub model: String,
    /// Description version recorded by the system definition.
    pub saved_version: String,
    /// Current version of the installed description, if it specifies one.
    pub installed_version: Option<String>,
}

impl fmt::Display for UpgradeNotice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(file) = &self.file {
            write!(f, "file {}: ", file.display())?;
        }
        write!(
            f,
            concat!(
                "{}: made from {} version {}; the installed description is version {}. ",
                "The file's values are used; to use the installed ones, make the controller ",
                "with pulse.controller({}, ...)"
            ),
            self.path,
            self.model,
            self.saved_version,
            self.installed_version.as_deref().unwrap_or("None"),
            PythonString(&self.model),
        )
    }
}

pub(super) fn collect(notices: &mut Vec<UpgradeNotice>, input: &Value, file: Option<&Path>) {
    for (index, controller) in input["control_system"]["controllers"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        if let Some(notice) = notice(controller, index, file) {
            notices.push(notice);
        }
    }
}

fn notice(controller: &Value, index: usize, file: Option<&Path>) -> Option<UpgradeNotice> {
    type VersionKey = (String, String, String);
    static NOTICED: LazyLock<Mutex<BTreeSet<VersionKey>>> = LazyLock::new(Mutex::default);

    let model = controller["model"].as_str()?;
    let saved_version = controller["version"].as_str()?;
    if !installed_descriptions().contains(&model) {
        return None;
    }
    let installed = ControllerDescription::from_name(model).ok()?;
    let installed_version = installed.configuration().settings().ok()?.version;
    if installed_version.as_deref() == Some(saved_version) {
        return None;
    }
    let key = (
        model.to_owned(),
        saved_version.to_owned(),
        installed_version.clone().unwrap_or_default(),
    );
    let first = NOTICED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key);
    first.then(|| UpgradeNotice {
        file: file.map(Path::to_path_buf),
        path: format!("control_system.controllers[{index}]"),
        model: model.to_owned(),
        saved_version: saved_version.to_owned(),
        installed_version,
    })
}
