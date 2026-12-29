// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde::Deserialize;

use super::Expression;

/// A decoded format /2 waveform tree.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Waveform {
    /// Shape or composition operator in the controller format.
    pub shape: String,
    /// Optional waveform name.
    pub name: Option<String>,
    /// Named shape parameters, each with an optional expression value.
    pub params: Option<BTreeMap<String, Option<Expression>>>,
    /// Child waveforms in operand order.
    #[serde(default)]
    pub of: Vec<Self>,
    /// Literal samples for a custom sampled shape.
    #[serde(default)]
    pub samples: Vec<f64>,
    /// Extra positional expression values for the composition operator.
    #[serde(default)]
    pub values: Vec<Option<Expression>>,
    /// Optional waveform identifier.
    pub id: Option<String>,
    /// Optional identifier for the shape shared by waveforms.
    pub shape_id: Option<String>,
}

/// The sampled real and imaginary envelopes of a waveform.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct WaveformSamples {
    /// Real envelope samples in time order.
    pub re: Vec<f64>,
    /// Imaginary envelope samples in time order.
    pub im: Vec<f64>,
}

/// An equality key for a waveform's shape, independent of its overall amplitude.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeKey {
    shape: String,
    name: Option<String>,
    params: BTreeMap<String, f64>,
    values: Vec<f64>,
    samples: Vec<f64>,
    children: Vec<Self>,
}

/// Calculate a shape key when the waveform's shape is known before execution.
#[doc = include_str!("../python_links/export/shape_key.md")]
pub fn shape_key(node: Option<&Waveform>) -> Option<ShapeKey> {
    key(node?, false)
}

/// Whether the waveform has a shape known before execution.
#[doc = include_str!("../python_links/export/shape_known.md")]
pub fn shape_known(node: Option<&Waveform>) -> bool {
    shape_key(node).is_some()
}

#[inline]
pub fn literal(value: Option<&Expression>) -> Option<f64> {
    if let Expression::Scalar(value) = value? {
        Some(value.real())
    } else {
        None
    }
}

/// Overall real and imaginary gain in a controller export.
pub(super) fn export_gain(node: &Waveform) -> Option<[f64; 2]> {
    match node.shape.as_str() {
        "scale" => {
            let gain = export_gain(node.of.first()?)?;
            let factor = literal(node.params.as_ref()?.get("factor")?.as_ref())?;
            Some(gain.map(|part| part * factor))
        }
        "neg" => Some(export_gain(node.of.first()?)?.map(|part| -part)),
        "custom_samples" => {
            let peak = node.samples.iter().copied().reduce(|first, next| {
                if next.abs() > first.abs() {
                    next
                } else {
                    first
                }
            })?;
            Some([peak, 0.0])
        }
        shape if is_amplitude(shape, "amplitude") => {
            let params = node.params.as_ref()?;
            let real = literal(params.get("amplitude")?.as_ref())?;
            let imag = params
                .get("amplitude_imag")
                .map_or(Some(0.0), |value| literal(value.as_ref()))?;
            Some([real, imag])
        }
        _ => None,
    }
}

fn key(node: &Waveform, exact: bool) -> Option<ShapeKey> {
    let shape = node.shape.as_str();
    if !exact && matches!(shape, "scale" | "neg") {
        return key(node.of.first()?, false);
    }
    if shape == "derivative" && node.of.len() != 1 {
        return None;
    }
    let params = if let Some(params) = &node.params {
        params
            .iter()
            .filter(|(name, _)| exact || !is_amplitude(shape, name))
            .map(|(name, value)| Some((name.clone(), literal(value.as_ref())?)))
            .collect::<Option<_>>()?
    } else {
        BTreeMap::new()
    };
    let children = node
        .of
        .iter()
        .map(|child| key(child, exact || shape != "mul"))
        .collect::<Option<_>>()?;
    let values = node
        .values
        .iter()
        .map(|value| literal(value.as_ref()))
        .collect::<Option<_>>()?;
    let samples = if !exact && shape == "custom_samples" {
        let peak = node
            .samples
            .iter()
            .fold(0.0_f64, |peak, x| peak.max(x.abs()));
        let peak = if peak == 0.0 { 1.0 } else { peak };
        node.samples
            .iter()
            .map(|x| {
                // Python's round(x, 12) rounds the binary value to decimal places.
                format!("{:.12}", x / peak)
                    .parse()
                    .expect("formatted finite sample")
            })
            .collect()
    } else {
        node.samples.clone()
    };
    Some(ShapeKey {
        shape: node.shape.clone(),
        name: node.name.clone(),
        params,
        values,
        samples,
        children,
    })
}

fn is_amplitude(shape: &str, name: &str) -> bool {
    matches!(
        (shape, name),
        ("square", "amplitude" | "amplitude_imag")
            | (
                "gaussian" | "drag" | "cosine" | "tanh_ramp" | "gaussian_square",
                "amplitude"
            )
    )
}
