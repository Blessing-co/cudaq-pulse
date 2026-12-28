// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{ReadoutAssignment, ReadoutMode, SimOptions, SystemReceiver};
use crate::{Error, Target, system::PhysicalQudit};

#[derive(Clone, Debug)]
pub(crate) struct SystemReadout {
    assignment: Option<Vec<Vec<f64>>>,
    receiver: Option<SystemReceiver>,
}

impl SystemReadout {
    pub(crate) fn from_qudit(qudit: &PhysicalQudit) -> Option<Self> {
        let assignment = qudit
            .readout
            .as_ref()
            .and_then(|readout| readout.confusion())
            .or_else(|| {
                qudit.fluorescence_readout.map(|readout| {
                    let p01 = readout.error_0to1;
                    let p10 = readout.error_1to0;
                    vec![vec![1.0 - p01, p01], vec![p10, 1.0 - p10]]
                })
            });
        let receiver = SystemReceiver::from_qudit(qudit);
        (assignment.is_some() || receiver.is_some()).then_some(Self {
            assignment,
            receiver,
        })
    }
}

pub(super) fn with_readouts(
    target: &Target,
    options: &SimOptions<'_>,
    run: &mut dyn FnMut(&SimOptions<'_>) -> Result<(), Error>,
) -> Result<(), Error> {
    let infer_assignment = options.readout != ReadoutMode::Ideal;
    let infer_receivers = options.iq_callbacks.is_empty()
        && (options.iq
            || !options.handlers.is_empty()
            || !options.handlers_with_history.is_empty());
    if !infer_assignment && !infer_receivers {
        return run(options);
    }
    let readouts = || {
        options.program.modes.iter().filter_map(move |&carrier| {
            target
                .simulation_readout(carrier)
                .map(|model| (carrier, model))
        })
    };
    let tables: Vec<_> = if infer_assignment {
        readouts()
            .filter(|&(carrier, _)| {
                !options
                    .readout_assignments
                    .iter()
                    .any(|row| row.qudit == carrier)
            })
            .filter_map(|(carrier, model)| {
                let rows = model.assignment.as_ref()?;
                Some((carrier, rows.iter().map(Vec::as_slice).collect::<Vec<_>>()))
            })
            .collect()
    } else {
        Vec::new()
    };
    let assignments;
    let readout_assignments = if tables.is_empty() {
        options.readout_assignments
    } else {
        assignments = options
            .readout_assignments
            .iter()
            .copied()
            .chain(tables.iter().map(|(carrier, rows)| ReadoutAssignment {
                qudit: *carrier,
                probabilities: rows,
            }))
            .collect::<Vec<_>>();
        assignments.as_slice()
    };
    let receivers;
    let iq_callbacks = if infer_receivers {
        let during_window = options.readout == ReadoutMode::ModelWithDecay;
        receivers = readouts()
            .filter_map(|(_, model)| model.receiver.as_ref())
            .map(|receiver| receiver.iq_model(&options.program, during_window))
            .collect::<Vec<_>>();
        receivers.as_slice()
    } else {
        options.iq_callbacks
    };
    run(&SimOptions {
        readout_assignments,
        iq_callbacks,
        ..*options
    })
}
