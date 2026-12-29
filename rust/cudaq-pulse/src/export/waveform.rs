// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{ffi::CString, fmt, ptr};

use cudaq_pulse_codec::export::literal;
use cudaq_pulse_sys as sys;

use super::{Waveform, WaveformSamples};
use crate::module::{Buffer, c_string, check_status};

/// Failure to prepare or sample an exported waveform.
#[derive(Debug)]
pub enum WaveformError {
    /// The native sampler or ABI check returned an error.
    Native(crate::Error),
    /// A required parameter or operand is only known at runtime.
    RuntimeValue,
}

impl fmt::Display for WaveformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => error.fmt(f),
            Self::RuntimeValue => f.write_str("the waveform has a value known only at runtime"),
        }
    }
}

impl std::error::Error for WaveformError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(error) => Some(error),
            Self::RuntimeValue => None,
        }
    }
}

impl From<crate::Error> for WaveformError {
    fn from(error: crate::Error) -> Self {
        Self::Native(error)
    }
}

struct NativeNode<'a> {
    shape: CString,
    name: Option<CString>,
    parameters: Vec<(CString, f64)>,
    values: Vec<f64>,
    samples: &'a [f64],
    children: Vec<i64>,
}

fn flatten<'a>(
    waveform: &'a Waveform,
    nodes: &mut Vec<NativeNode<'a>>,
) -> Result<i64, WaveformError> {
    let children = waveform
        .of
        .iter()
        .map(|child| flatten(child, nodes))
        .collect::<Result<_, _>>()?;
    let parameters = waveform
        .params
        .iter()
        .flatten()
        .map(|(name, value)| {
            let value = literal(value.as_ref()).ok_or(WaveformError::RuntimeValue)?;
            Ok::<_, WaveformError>((c_string(name, "waveform parameter")?, value))
        })
        .collect::<Result<_, _>>()?;
    let values = waveform
        .values
        .iter()
        .map(|value| literal(value.as_ref()).ok_or(WaveformError::RuntimeValue))
        .collect::<Result<_, _>>()?;
    let index = nodes.len() as i64;
    nodes.push(NativeNode {
        shape: c_string(&waveform.shape, "waveform shape")?,
        name: waveform
            .name
            .as_deref()
            .map(|name| c_string(name, "waveform name"))
            .transpose()?,
        parameters,
        values,
        samples: &waveform.samples,
        children,
    });
    Ok(index)
}

fn f64_span(values: &[f64]) -> sys::cqp_span_f64 {
    sys::cqp_span_f64 {
        size: std::mem::size_of::<sys::cqp_span_f64>(),
        data: values.as_ptr(),
        count: values.len(),
    }
}

/// Sample the specified duration at `rate_num` samples every `rate_den` cycles.
#[doc = include_str!("../python_links/export/sample_waveform.md")]
pub fn sample_waveform(
    waveform: &Waveform,
    duration_cycles: i64,
    rate_num: i64,
    rate_den: i64,
) -> Result<WaveformSamples, WaveformError> {
    sample_waveform_at(waveform, duration_cycles, rate_num, rate_den, 0.0)
}

/// Sample a concrete waveform at a fraction of each sample period.
/// Sample `k` is taken `(k + at) * rate_den / rate_num` cycles from the start.
/// The offset `at` must be at least zero and strictly less than one.
pub fn sample_waveform_at(
    waveform: &Waveform,
    duration_cycles: i64,
    rate_num: i64,
    rate_den: i64,
    at: f64,
) -> Result<WaveformSamples, WaveformError> {
    crate::check_abi()?;
    let mut nodes = Vec::new();
    flatten(waveform, &mut nodes)?;
    let params: Vec<Vec<_>> = nodes
        .iter()
        .map(|node| {
            node.parameters
                .iter()
                .map(|(name, value)| sys::cqp_waveform_parameter {
                    size: std::mem::size_of::<sys::cqp_waveform_parameter>(),
                    name: name.as_ptr(),
                    value: *value,
                })
                .collect()
        })
        .collect();
    let views: Vec<_> = nodes
        .iter()
        .zip(&params)
        .map(|(node, params)| sys::cqp_waveform_input_node {
            size: std::mem::size_of::<sys::cqp_waveform_input_node>(),
            shape: node.shape.as_ptr(),
            name: node.name.as_ref().map_or(ptr::null(), |name| name.as_ptr()),
            parameters: params.as_ptr(),
            parameter_count: params.len(),
            values: f64_span(&node.values),
            samples: f64_span(node.samples),
            children: sys::cqp_span_i64 {
                size: std::mem::size_of::<sys::cqp_span_i64>(),
                data: node.children.as_ptr(),
                count: node.children.len(),
            },
        })
        .collect();
    let mut out = Buffer(sys::cqp_buffer {
        data: ptr::null(),
        size: 0,
    });
    // SAFETY: The views, all borrowed arrays and C strings outlive the call.
    // `out` is a writable buffer descriptor freed by its guard.
    check_status(unsafe {
        sys::cqp_sample_waveform_at(
            views.as_ptr(),
            views.len(),
            duration_cycles,
            rate_num,
            rate_den,
            at,
            &mut out.0,
        )
    })?;
    let bytes = out.bytes()?;
    if bytes.len() % 16 != 0 {
        return Err(crate::Error::InvalidNativeOutput {
            operation: "sample_waveform",
            reason: "unequal quadrature sample counts",
        }
        .into());
    }
    let (re, im) = bytes.split_at(bytes.len() / 2);
    fn unpack(channel: &[u8]) -> Vec<f64> {
        let (samples, _) = channel.as_chunks::<8>();
        samples.iter().copied().map(f64::from_ne_bytes).collect()
    }
    Ok(WaveformSamples {
        re: unpack(re),
        im: unpack(im),
    })
}
