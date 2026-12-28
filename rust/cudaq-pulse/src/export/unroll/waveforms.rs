// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{UnrollError, array};
use crate::export::{Waveform, waveform::export_gain};

pub(super) struct FlatWaveform<'a> {
    tree: Value,
    pub(super) gain: Option<Value>,
    pub(super) samples: Option<&'a Value>,
    runtime: bool,
}

impl<'a> FlatWaveform<'a> {
    pub(super) fn new(raw: &Value, samples: Option<&'a Value>) -> Result<Self, UnrollError> {
        if raw.is_null() {
            return Ok(Self {
                tree: Value::Null,
                gain: None,
                samples,
                runtime: false,
            });
        }
        let mut tree = raw
            .as_object()
            .ok_or(UnrollError::Invalid("expected a waveform node"))?
            .clone();
        tree.remove("id");
        tree.remove("shape_id");
        let tree = Value::Object(tree);
        let runtime = has_runtime(&tree);
        let static_tree;
        let gain_tree = if runtime {
            static_tree = project_runtime(&tree, &|_| Ok(None))?;
            &static_tree
        } else {
            &tree
        };
        let gain_shape = Waveform::deserialize(gain_tree).map_err(UnrollError::Decode)?;
        let gain = export_gain(&gain_shape).map(|[real, imag]| json!({"re": real, "im": imag}));
        Ok(Self {
            tree,
            gain,
            samples,
            runtime,
        })
    }

    pub(super) fn for_event(
        &self,
        resolve: impl Fn(&Value) -> Result<Value, UnrollError>,
    ) -> Result<Value, UnrollError> {
        if self.runtime {
            project_runtime(&self.tree, &|expression| resolve(expression).map(Some))
        } else {
            Ok(self.tree.clone())
        }
    }
}

fn has_runtime(raw: &Value) -> bool {
    raw["runtime"]
        .as_object()
        .is_some_and(|args| !args.is_empty())
        || raw["params"]
            .as_object()
            .is_some_and(|args| args.values().any(Value::is_object))
        || raw["of"]
            .as_array()
            .is_some_and(|children| children.iter().any(has_runtime))
}

fn project_runtime(
    raw: &Value,
    resolve: &impl Fn(&Value) -> Result<Option<Value>, UnrollError>,
) -> Result<Value, UnrollError> {
    let fields = raw
        .as_object()
        .ok_or(UnrollError::Invalid("expected a waveform node"))?;
    let mut projected: Map<String, Value> = fields
        .iter()
        .filter(|(key, _)| *key != "of")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let mut operands = projected
        .get("params")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|params| params.iter())
        .filter(|(_, argument)| argument.is_object())
        .map(|(name, argument)| (name.clone(), argument.clone()))
        .collect::<Map<_, _>>();
    if let Some(runtime) = projected.get("runtime").and_then(Value::as_object) {
        operands.extend(
            runtime
                .iter()
                .map(|(name, value)| (name.clone(), value.clone())),
        );
    }
    if !operands.is_empty() {
        projected.remove("runtime");
        if let Some(params) = projected.get_mut("params").and_then(Value::as_object_mut) {
            for name in operands.keys() {
                if let Some(value) = params.get_mut(name) {
                    *value = Value::Null;
                }
            }
        }
        let mut mapped = Map::new();
        for (name, expression) in operands {
            if let Some(value) = resolve(&expression)? {
                mapped.insert(name, value);
            }
        }
        if !mapped.is_empty() {
            projected.insert("runtime".into(), Value::Object(mapped));
        }
    }
    if let Some(children) = raw.get("of") {
        let children = array(children)?
            .iter()
            .map(|child| project_runtime(child, resolve))
            .collect::<Result<Vec<_>, _>>()?;
        projected.insert("of".into(), Value::Array(children));
    }
    Ok(Value::Object(projected))
}
