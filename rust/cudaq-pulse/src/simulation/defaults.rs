// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use super::{
    CpuProgramOptions, Dephasing, DressedLayoutWarning, SimOptions, SimulationBackend,
    alternate_system, cat,
    coupling_operator::{self, OperatorTiming},
    ensemble::invalid,
    readout_model::with_readouts,
    transition_decay,
};
use crate::{
    Error, LineRole, Scheduled, Target,
    system::{
        CatModel, Coupling, ResidualZZ, dressed_second_level, project_layout_anharmonicities,
        project_layout_frequencies,
    },
    target::SimulationInteractions,
};

pub(super) fn with_simulation_options<T>(
    program: &Scheduled,
    options: &SimOptions<'_>,
    run: impl FnOnce(
        &Scheduled,
        &SimOptions<'_>,
        Option<&CatModel>,
        Option<DressedLayoutWarning>,
        OperatorTiming,
    ) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut callback = Some(run);
    let mut output = None;
    with_resolved_options(
        program,
        options,
        &mut |program, options, cat, warning, timing| {
            let run = callback
                .take()
                .expect("simulation options are resolved once");
            output = Some(run(program, options, cat, warning, timing)?);
            Ok(())
        },
    )?;
    Ok(output.expect("a successful preparation calls the simulation continuation"))
}

type SimulationContinuation<'a> = dyn FnMut(
        &Scheduled,
        &SimOptions<'_>,
        Option<&CatModel>,
        Option<DressedLayoutWarning>,
        OperatorTiming,
    ) -> Result<(), Error>
    + 'a;

// Keep the borrowed model storage live through the continuation while sharing
// the preparation code between simulation and gate analysis.
fn with_resolved_options(
    program: &Scheduled,
    options: &SimOptions<'_>,
    run: &mut SimulationContinuation<'_>,
) -> Result<(), Error> {
    let infer_modes = options.program.modes.is_empty();
    let system = options.quantum_system;
    let target_has_operators = program
        .target()
        .simulation_interactions()
        .is_some_and(|model| !model.operators.is_empty() || !model.control_callbacks.is_empty());
    if system.is_none()
        && !infer_modes
        && !options.program.level_counts.is_empty()
        && !target_has_operators
    {
        return with_readouts(program.target(), options, &mut |options| {
            run(program, options, None, None, OperatorTiming::default())
        });
    }
    let scheduled_carriers = if infer_modes || system.is_some() {
        program.simulation_carriers()?
    } else {
        Vec::new()
    };
    let alternate_target = system
        .map(|system| alternate_system::target(system, program.target(), &scheduled_carriers))
        .transpose()?;
    let modes = if infer_modes {
        scheduled_carriers.as_slice()
    } else {
        options.program.modes
    };

    let explicit = &options.program;
    let target = alternate_target
        .as_ref()
        .unwrap_or_else(|| program.target());
    let carrier_slots = target.qudit_frequencies_hz().len();
    let has_operators = target
        .simulation_interactions()
        .is_some_and(|model| !model.operators.is_empty() || !model.control_callbacks.is_empty());
    let infer_model = infer_modes || system.is_some() || has_operators;
    let infer_thermal = infer_model && explicit.thermal_populations.is_empty();
    let model = target.simulation_interactions().filter(|_| infer_model);
    let cat = model.and_then(|model| model.cat.as_ref());
    let infer_t1 = model.is_some() && explicit.t1_ns.is_empty();
    let infer_t2 = model.is_some() && explicit.t2_ns.is_empty();
    let mut levels = vec![0; carrier_slots];
    let mut thermal = if infer_thermal {
        vec![0.0; carrier_slots]
    } else {
        Vec::new()
    };
    let mut t1 = infer_t1.then(|| vec![0.0; carrier_slots]);
    let mut t2 = infer_t2.then(|| vec![0.0; carrier_slots]);
    let infer_drive_scale =
        (system.is_some() || cat.is_some()) && explicit.drive_scale_rad_per_ns.is_empty();
    let mut drive_scale = infer_drive_scale.then(|| vec![1.0; carrier_slots]);
    let mut transition_operators = Vec::new();
    for &carrier in modes {
        let defaults = target.simulation_defaults(carrier).ok_or_else(|| {
            invalid(format!(
                "physical carrier {carrier} has no simulation model"
            ))
        })?;
        let slot = carrier as usize;
        levels[slot] = match explicit.level_counts.get(slot) {
            Some(&count) if count != 0 => count,
            _ => i64::try_from(defaults.levels)
                .map_err(|_| invalid("the simulation level count exceeds the supported range"))?,
        };
        if infer_thermal {
            thermal[slot] = defaults.thermal_population;
        }
        if let Some(scales) = &mut drive_scale {
            scales[slot] = match system {
                Some(system) => system.drive_amplitude_scale(carrier)?,
                None => target
                    .linear_drive(carrier)
                    .map_or(1.0, |drive| drive.scale),
            };
        }
        let has_collapse_override = explicit
            .collapse_operators
            .iter()
            .any(|operator| operator.carrier == carrier);
        if (infer_t1 || infer_t2)
            && let Some(fields) = target.simulation_transition_decay(carrier)
            && !has_collapse_override
        {
            if defaults.thermal_population != 0.0 {
                return Err(invalid(format!(
                    "physical carrier {carrier} must state upward transitions instead of a thermal population with transition-resolved decay"
                )));
            }
            let pairs = if infer_t2 {
                Some(match options.dephasing {
                    Dephasing::Ramsey => &fields.ramsey,
                    Dephasing::HahnEcho if fields.echo.is_null() => {
                        return Err(missing_echo(carrier));
                    }
                    Dephasing::HahnEcho => &fields.echo,
                })
            } else {
                None
            };
            transition_operators.extend(transition_decay::operators(
                carrier,
                levels[slot],
                infer_t1.then_some(&fields.t1),
                pairs,
                explicit.t1_ns.get(slot).copied().unwrap_or(0.0),
                explicit
                    .thermal_populations
                    .get(slot)
                    .copied()
                    .unwrap_or(0.0),
            )?);
            continue;
        }
        if let Some(t1) = &mut t1 {
            t1[slot] = scalar_decay(defaults.t1_ns, "T1", carrier, has_collapse_override)?;
        }
        if let Some(t2) = &mut t2 {
            t2[slot] = match options.dephasing {
                Dephasing::Ramsey => {
                    scalar_decay(defaults.t2_ns, "Ramsey T2*", carrier, has_collapse_override)?
                }
                Dephasing::HahnEcho => defaults
                    .t2_echo_ns
                    .or(has_collapse_override.then_some(0.0))
                    .ok_or_else(|| missing_echo(carrier))?,
            };
        }
    }
    let mut interactions = if let Some(model) = model {
        InferredInteractions::new(target, model, modes, &levels, explicit, system.is_some())?
    } else {
        InferredInteractions::default()
    };
    if let Some(system) = system {
        alternate_system::model_terms(
            system,
            modes,
            &levels,
            explicit,
            &mut interactions.residual_zz,
        )?;
    }
    let borrowed;
    let collapse_operators = if transition_operators.is_empty() {
        explicit.collapse_operators
    } else {
        borrowed = explicit
            .collapse_operators
            .iter()
            .copied()
            .chain(
                transition_operators
                    .iter()
                    .map(|operator| operator.borrowed()),
            )
            .collect::<Vec<_>>();
        &borrowed
    };
    let alternate_program = alternate_target
        .as_ref()
        .map(|target| program.with_simulation_target(target))
        .transpose()?;
    let program = alternate_program.as_ref().unwrap_or(program);
    let (cat_program, two_photon) = cat
        .filter(|_| explicit.two_photon_couplings.is_empty())
        .map(|model| cat::model_couplings(program, model, modes))
        .transpose()?
        .unwrap_or_default();
    let program = cat_program.as_ref().unwrap_or(program);
    let frequency = inferred_or(&interactions.frequencies, explicit.qudit_frequency_hz);
    let callbacks: Vec<_> = model
        .into_iter()
        .flat_map(|model| &model.control_callbacks)
        .filter(|callback| {
            callback
                .carriers
                .iter()
                .all(|carrier| modes.contains(carrier))
        })
        .cloned()
        .collect();
    if !callbacks.is_empty() && !matches!(options.backend, SimulationBackend::Cpu) {
        return Err(invalid(
            "coupling control callbacks require the CPU backend",
        ));
    }
    let (operator_program, mut operator_timing) =
        if let Some(model) = model.filter(|model| !model.operators.is_empty()) {
            if !matches!(options.backend, SimulationBackend::Cpu) {
                return Err(invalid(
                    "custom coupling operators currently require the CPU backend",
                ));
            }
            if !explicit.two_photon_couplings.is_empty() {
                return Err(invalid(
                    "custom coupling operators cannot be combined with native two-photon couplings",
                ));
            }
            if explicit.couplings.iter().any(|coupling| {
                model.operators.iter().any(|operator| {
                    coupling.qudits == operator.qudits
                        || coupling.qudits == [operator.qudits[1], operator.qudits[0]]
                })
            }) {
                return Err(invalid(
                    "a custom coupling operator already defines this pair's interaction",
                ));
            }
            coupling_operator::prepare(
                program,
                &model.operators,
                modes,
                &levels,
                inferred_or(frequency, target.qudit_frequencies_hz()),
                model.reference,
                &callbacks,
            )?
        } else {
            (None, OperatorTiming::default())
        };
    let program = operator_program.as_ref().unwrap_or(program);
    operator_timing.native_steps |= !callbacks.is_empty();
    let prepared = (!callbacks.is_empty()).then(|| program.with_pair_controls(callbacks));
    let program = prepared.as_ref().unwrap_or(program);
    let settings = CpuProgramOptions {
        modes,
        level_counts: &levels,
        thermal_populations: if infer_thermal {
            &thermal
        } else {
            explicit.thermal_populations
        },
        t1_ns: t1.as_deref().unwrap_or(explicit.t1_ns),
        t2_ns: t2.as_deref().unwrap_or(explicit.t2_ns),
        drive_scale_rad_per_ns: drive_scale
            .as_deref()
            .unwrap_or(explicit.drive_scale_rad_per_ns),
        collapse_operators,
        couplings: inferred_or(&interactions.exchange, explicit.couplings),
        residual_zz: inferred_or(&interactions.residual_zz, explicit.residual_zz),
        qudit_frequency_hz: frequency,
        anharmonicity_hz: inferred_or(&interactions.anharmonicity, explicit.anharmonicity_hz),
        two_photon_couplings: inferred_or(&two_photon, explicit.two_photon_couplings),
        ..*explicit
    };
    let mut warning = interactions.dressed_layout_warning;
    with_readouts(
        target,
        &SimOptions {
            program: settings,
            quantum_system: None,
            ..*options
        },
        &mut |resolved| {
            run(
                program,
                resolved,
                cat.map(|cat| &cat.model),
                warning.take(),
                operator_timing,
            )
        },
    )
}

fn inferred_or<'a, T>(inferred: &'a [T], explicit: &'a [T]) -> &'a [T] {
    if inferred.is_empty() {
        explicit
    } else {
        inferred
    }
}

fn scalar_decay(
    time: Option<f64>,
    name: &str,
    carrier: i64,
    has_collapse_override: bool,
) -> Result<f64, Error> {
    if let Some(time) = time {
        return Ok(time);
    }
    if has_collapse_override {
        return Ok(0.0);
    }
    Err(invalid(format!(
        "physical carrier {carrier} has transition-resolved {name}; provide explicit decay times or collapse operators"
    )))
}

fn missing_echo(carrier: i64) -> Error {
    invalid(format!("qudit {carrier} has no Hahn-echo T2 to dephase at"))
}

#[derive(Default)]
struct InferredInteractions {
    exchange: Vec<Coupling>,
    residual_zz: Vec<ResidualZZ>,
    frequencies: Vec<f64>,
    anharmonicity: Vec<f64>,
    dressed_layout_warning: Option<DressedLayoutWarning>,
}

impl InferredInteractions {
    fn new(
        target: &Target,
        model: &SimulationInteractions,
        modes: &[i64],
        levels: &[i64],
        explicit: &CpuProgramOptions<'_>,
        replace_target: bool,
    ) -> Result<Self, Error> {
        let active = |id| modes.contains(&id);
        let ends_active = |pair: [i64; 2]| pair.iter().all(|&id| active(id));
        let mut inferred = Self::default();
        if explicit.residual_zz.is_empty() {
            inferred.residual_zz.extend(
                model
                    .residual_zz
                    .iter()
                    .filter(|term| ends_active(term.qudits))
                    .cloned(),
            );
        }
        if explicit.couplings.is_empty() {
            for coupling in model
                .exchange
                .iter()
                .filter(|pair| ends_active(pair.qudits))
            {
                if coupling.strength_hz.is_none() {
                    return Err(invalid(format!(
                        "simulating needs the measured exchange strength of carriers {:?}",
                        coupling.qudits
                    )));
                }
                inferred.exchange.push(coupling.clone());
            }
        } else if !replace_target {
            return Ok(inferred);
        }
        let infer_frequencies = explicit.qudit_frequency_hz.is_empty()
            && (replace_target || !model.exchange.is_empty());
        let infer_anharmonicity =
            explicit.anharmonicity_hz.is_empty() && modes.iter().any(|&id| levels[id as usize] > 2);
        if !infer_frequencies && !infer_anharmonicity {
            return Ok(inferred);
        }
        let defaults: Vec<_> = modes
            .iter()
            .map(|&carrier| {
                target
                    .simulation_defaults(carrier)
                    .expect("simulation modes were validated against the target")
            })
            .collect();
        let active_levels: Vec<_> = modes
            .iter()
            .map(|&id| usize::try_from(levels[id as usize]).unwrap_or(0))
            .collect();
        if active_levels.iter().any(|&levels| levels < 2) {
            return Ok(inferred); // The ensemble reports the invalid level count.
        }
        let mut frequencies: Vec<_> = modes
            .iter()
            .zip(&defaults)
            .map(|(&carrier, defaults)| {
                if infer_frequencies {
                    defaults.bare_frequency_hz
                } else {
                    explicit
                        .qudit_frequency_hz
                        .get(carrier as usize)
                        .copied()
                        .unwrap_or(target.qudit_frequencies_hz()[carrier as usize])
                }
            })
            .collect();
        let mut anharmonicity: Vec<_> = defaults
            .iter()
            .map(|defaults| defaults.anharmonicity_hz)
            .collect();
        let affected = affected_carriers(model, modes);
        if !affected.is_empty() {
            let exchange =
                indexed_exchange(inferred_or(&inferred.exchange, explicit.couplings), modes);
            if infer_frequencies {
                let dressed: Vec<_> = modes
                    .iter()
                    .map(|&id| target.qudit_frequencies_hz()[id as usize])
                    .collect();
                if let Some((mismatched, residual_hz)) =
                    project_layout_frequencies(&mut frequencies, &dressed, &exchange)
                        .map_err(|error| invalid(error.to_string()))?
                {
                    let missing = mismatched.into_iter().map(|index| modes[index]).collect();
                    inferred.dressed_layout_warning =
                        Some(layout_warning(model, modes, &missing, residual_hz));
                }
            }
            if infer_anharmonicity {
                let desired_levels = modes
                    .iter()
                    .zip(&active_levels)
                    .enumerate()
                    .filter(|&(_, (&id, &levels))| levels > 2 && affected.contains(&id))
                    .map(|(mode, (&id, _))| {
                        target_second_level(target, model, id).map(|energy| (mode, energy))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                project_layout_anharmonicities(
                    &frequencies,
                    &mut anharmonicity,
                    &active_levels,
                    &desired_levels,
                    &exchange,
                )
                .map_err(|error| invalid(error.to_string()))?;
            }
        }
        if infer_frequencies {
            inferred.frequencies = indexed_values(modes, frequencies, levels.len());
        }
        if infer_anharmonicity {
            inferred.anharmonicity = indexed_values(modes, anharmonicity, levels.len());
        }
        Ok(inferred)
    }
}

fn indexed_values(modes: &[i64], values: Vec<f64>, slots: usize) -> Vec<f64> {
    let mut indexed = vec![0.0; slots];
    for (&carrier, value) in modes.iter().zip(values) {
        indexed[carrier as usize] = value;
    }
    indexed
}

fn indexed_exchange(exchange: &[Coupling], modes: &[i64]) -> Vec<(usize, usize, f64)> {
    exchange
        .iter()
        .filter_map(|pair| {
            let [a, b] = pair.qudits;
            let strength = pair.strength_hz.filter(|&strength| strength != 0.0)?;
            Some((
                modes.iter().position(|&mode| mode == a)?,
                modes.iter().position(|&mode| mode == b)?,
                strength,
            ))
        })
        .collect()
}

fn affected_carriers(model: &SimulationInteractions, modes: &[i64]) -> BTreeSet<i64> {
    let mut affected = BTreeSet::new();
    if !model.dressed_frames {
        return affected;
    }
    let active = |id| modes.contains(&id);
    for [a, b] in nonzero_pairs(model) {
        if active(a) != active(b) {
            affected.insert(if active(a) { a } else { b });
        }
    }
    loop {
        let size = affected.len();
        for [a, b] in nonzero_pairs(model) {
            if active(a) && active(b) && (affected.contains(&a) || affected.contains(&b)) {
                affected.extend([a, b]);
            }
        }
        if affected.len() == size {
            return affected;
        }
    }
}

fn nonzero_pairs(model: &SimulationInteractions) -> impl Iterator<Item = [i64; 2]> + '_ {
    model.exchange.iter().filter_map(|pair| {
        pair.strength_hz
            .filter(|&strength| strength != 0.0)
            .map(|_| pair.qudits)
    })
}

fn layout_warning(
    model: &SimulationInteractions,
    modes: &[i64],
    missing: &BTreeSet<i64>,
    residual_hz: f64,
) -> DressedLayoutWarning {
    let active: BTreeSet<_> = modes.iter().copied().collect();
    let neighbors_of = |qudits: &BTreeSet<i64>| {
        nonzero_pairs(model)
            .filter_map(|[a, b]| match (qudits.contains(&a), qudits.contains(&b)) {
                (true, false) => Some(b),
                (false, true) => Some(a),
                _ => None,
            })
            .filter(|id| !active.contains(id))
            .collect::<BTreeSet<_>>()
    };
    let mut neighbors = neighbors_of(missing);
    if neighbors.is_empty() {
        neighbors = neighbors_of(&active);
    }
    DressedLayoutWarning::new(missing, &neighbors, residual_hz)
}

fn target_second_level(
    target: &Target,
    model: &SimulationInteractions,
    carrier: i64,
) -> Result<f64, Error> {
    if let Some(tones) = target.line_tones(carrier, LineRole::Drive)
        && let Some(&energy) = tones.frequencies_hz.get(&[0, 2])
    {
        return Ok(energy);
    }
    // The model may default to two levels even when this simulation uses
    // three. Rebuild the whole-system level from the same local neighbourhood
    // used by the target's dressed tones.
    let mut neighbours = BTreeSet::from([carrier]);
    for _ in 0..3 {
        let mut next = neighbours.clone();
        for [a, b] in nonzero_pairs(model) {
            if neighbours.contains(&a) || neighbours.contains(&b) {
                next.extend([a, b]);
            }
        }
        if next == neighbours {
            break;
        }
        neighbours = next;
    }
    let modes: Vec<_> = neighbours.into_iter().collect();
    let defaults: Vec<_> = modes
        .iter()
        .map(|&id| {
            target
                .simulation_defaults(id)
                .expect("target exchange carriers are known")
        })
        .collect();
    let frequencies: Vec<_> = defaults
        .iter()
        .map(|qudit| qudit.bare_frequency_hz)
        .collect();
    let anharmonicity: Vec<_> = defaults
        .iter()
        .map(|qudit| qudit.anharmonicity_hz)
        .collect();
    let levels: Vec<_> = defaults.iter().map(|qudit| qudit.levels).collect();
    dressed_second_level(
        modes
            .binary_search(&carrier)
            .expect("the source carrier is in its neighbourhood"),
        &frequencies,
        &anharmonicity,
        &levels,
        &indexed_exchange(&model.exchange, &modes),
    )
    .map_err(|error| invalid(error.to_string()))
}
