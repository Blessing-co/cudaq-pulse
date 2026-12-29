// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use serde_json::{Value, json};

use super::{Problem, ProblemKind, QuantumSystem, SYSTEM_FORMAT, SystemError};
use crate::formatting::{PythonString, closest};

/// The connectivity of the generated transmon lattice.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LatticeTopology {
    /// A line connecting each nearest neighbor.
    #[default]
    Linear,
    /// A line closed with an edge from its last qudit to the first.
    Ring,
    /// A square grid filled in row-major order.
    Grid,
}

/// Build a chain, ring, or grid of transmons with illustrative calibrations.
#[doc = include_str!("../python_links/system/transmon_lattice.md")]
pub fn transmon_lattice(
    qudit_count: i64,
    topology: LatticeTopology,
) -> Result<QuantumSystem, SystemError> {
    let count = positive_count(qudit_count, "qudit_count")?;
    if topology == LatticeTopology::Ring && count < 3 {
        return Err(problem(
            "qudit_count",
            format!(
                "a ring needs 3 or more qudits, got {count}; use transmon_lattice:{count} for a chain"
            ),
        ));
    }
    let suffix = match topology {
        LatticeTopology::Linear => "",
        LatticeTopology::Ring => ":ring",
        LatticeTopology::Grid => ":grid",
    };
    let side = grid_side(count);
    let mut couplings = Vec::new();
    for index in 0..count {
        if topology == LatticeTopology::Ring {
            couplings.push(json!({"qudits": [index, (index + 1) % count], "strength_hz": 3e6}));
            continue;
        }
        let has_right = topology == LatticeTopology::Linear || index % side + 1 < side;
        if has_right && count - index > 1 {
            couplings.push(json!({"qudits": [index, index + 1], "strength_hz": 3e6}));
        }
        if topology == LatticeTopology::Grid && count - index > side {
            couplings.push(json!({"qudits": [index, index + side], "strength_hz": 3e6}));
        }
    }
    let calibrations = rotation_calibrations(40.0, 10.0, 40.0, 10.0);
    let qudits: Vec<_> = (0..count)
        .map(|id| {
            json!({
                "index": id,
                "label": format!("Q{id}"),
                "frequency_hz": 5e9 + id as f64 * 100e6 / (count - 1).max(1) as f64,
                "anharmonicity_hz": -330e6,
                "t1_us": 25.0,
                "t2_star_us": 15.0,
                "calibrations": calibrations,
            })
        })
        .collect();
    QuantumSystem::from_dict(&json!({
        "format": SYSTEM_FORMAT,
        "name": format!("transmon_lattice:{count}{suffix}"),
        "clock_ghz": 2.0,
        "model": {"kind": "transmon"},
        "qudits": qudits,
        "couplings": couplings,
    }))
}

/// Build neutral atoms on a row or a square grid with 5 µm spacing.
#[doc = include_str!("../python_links/system/atom_array.md")]
pub fn atom_array(atom_count: i64, grid: bool) -> Result<QuantumSystem, SystemError> {
    let count = positive_count(atom_count, "atom_count")?;
    let side = if grid { grid_side(count) } else { count };
    let suffix = if grid { ":grid" } else { "" };
    let sites: Vec<_> = (0..count)
        .map(|id| [5.0 * (id % side) as f64, 5.0 * (id / side) as f64])
        .collect();
    let calibrations = rotation_calibrations(300.0, 150.0, 150.0, 75.0);
    let qudits: Vec<_> = (0..count)
        .map(|id| {
            json!({
                "index": id,
                "site": id,
                "label": format!("A{id}"),
                "frequency_hz": null,
                "t1_us": 150.0,
                "t2_star_us": 4.0,
                "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": TAU * 2e6 * 1e-9},
                "readout": {"kind": "fluorescence", "error_1to0": 0.02, "error_0to1": 0.01},
                "calibrations": calibrations,
            })
        })
        .collect();
    QuantumSystem::from_dict(&json!({
        "format": SYSTEM_FORMAT,
        "name": format!("atom_array:{count}{suffix}"),
        "clock_ghz": 1.0,
        "model": {"kind": "neutral_atom", "c6_hz_um6": 862.69e9},
        "attribution": "Illustrative values of the order the public literature reports for arrays of 87Rb \
                        atoms in optical tweezers: the van der Waals C6 of the 70S Rydberg level, sites 5 um \
                        apart, a 2 MHz Rabi rate at amplitude 1, a Rydberg lifetime of 150 us, a \
                        ground-Rydberg T2* of 4 us and imaging errors of 2 % and 1 %. Not a device.",
        "sites": sites,
        "qudits": qudits,
    }))
}

/// Build a chain of cat storage and buffer modes with a readout ancilla between neighbors.
#[doc = include_str!("../python_links/system/cat_chain.md")]
pub fn cat_chain(cat_count: i64) -> Result<QuantumSystem, SystemError> {
    let count = positive_count(cat_count, "cat_count")?;
    if cat_count > i64::MAX / 3 || count.checked_mul(3).is_none() {
        return Err(problem(
            "cat_count",
            "cat_count exceeds the physical carrier index range".into(),
        ));
    }
    let ancillas = count - 1;
    let mut qudits = Vec::new();
    let mut couplings = Vec::new();
    let mut controls = Vec::new();
    let mut residual_zz = Vec::new();
    let mut cats = BTreeMap::new();
    let mut levels = BTreeMap::new();
    let drive = json!({"kind": "microwave", "amplitude_scale_rad_per_ns": TAU * 20e6 * 1e-9});
    for cat in 0..count {
        let storage = 2 * cat;
        let buffer = storage + 1;
        let spacing_hz = cat as f64 * 0.2e9;
        cats.insert(storage, buffer);
        levels.extend([(storage, 20), (buffer, 4)]);
        qudits.extend([
            json!({
                "index": storage, "label": format!("C{cat}"),
                "frequency_hz": 4e9 + spacing_hz, "anharmonicity_hz": -10e3,
                "t1_us": 100.0, "t2_star_us": 150.0, "drive": drive,
            }),
            json!({
                "index": buffer, "label": format!("B{cat}"),
                "frequency_hz": 7e9 + spacing_hz,
                "t1_us": 0.016, "t2_star_us": 0.032, "drive": drive,
            }),
        ]);
        couplings.push(json!({"qudits": [storage, buffer], "strength_hz": 0.0}));
        controls.push(json!({
            "qudits": [storage, buffer], "kind": "table", "amplitudes": [-1.0, 0.0, 1.0],
            "values": [-1e6, 0.0, 1e6], "source": "g2 / 2 pi against the pump amplitude",
        }));
    }
    for neighbor in 0..ancillas {
        let id = 2 * count + neighbor;
        levels.insert(id, 2);
        qudits.push(json!({
            "index": id, "label": format!("A{neighbor}{}", neighbor + 1),
            "frequency_hz": 6e9 + neighbor as f64 * 0.1e9, "anharmonicity_hz": -200e6,
            "t1_us": 50.0, "t2_star_us": 30.0, "drive": drive,
            "readout": {"kind": "dispersive", "frequency_hz": 8e9 + neighbor as f64 * 0.05e9,
                        "confusion": [[0.99, 0.01], [0.02, 0.98]]},
        }));
        for storage in [2 * neighbor, 2 * neighbor + 2] {
            residual_zz.push(json!({"qudits": [storage, id], "rate_hz": 1e6}));
        }
    }
    QuantumSystem::from_dict(&json!({
        "format": SYSTEM_FORMAT,
        "name": format!("cat_chain:{count}"),
        "attribution": "Illustrative values of the order the public literature reports for cat qubits \
                        stabilized by a two-photon exchange: g2 of 1 MHz at pump amplitude 1, a buffer \
                        kappa_b of 10 MHz, a storage T1 of 100 us and Kerr of -10 kHz, cats of 4 photons, \
                        and transmon ancillas shifted by 1 MHz per photon of each neighbour. Not a device.",
        "model": {"kind": "cat", "cats": cats, "photons": 4.0, "levels": levels},
        "clock_ghz": 1.0,
        "qudits": qudits,
        "couplings": couplings,
        "controls": controls,
        "residual_zz": residual_zz,
    }))
}

pub(super) fn resolve(spec: &str) -> Option<Result<QuantumSystem, SystemError>> {
    let (name, arguments) = spec.split_once(':')?;
    let (count, topology) = arguments.split_once(':').unwrap_or((arguments, "linear"));
    let count = count.parse().ok()?;
    let system = match (name, topology) {
        ("transmon_lattice", "linear") => transmon_lattice(count, LatticeTopology::Linear),
        ("transmon_lattice", "ring") => transmon_lattice(count, LatticeTopology::Ring),
        ("transmon_lattice", "grid") => transmon_lattice(count, LatticeTopology::Grid),
        ("atom_array", "linear") => atom_array(count, false),
        ("atom_array", "grid") => atom_array(count, true),
        ("atom_array", _) if count > 0 => {
            let hint = closest(&topology.to_lowercase(), &["grid"])
                .map_or_else(String::new, |near| {
                    format!("; did you mean {}?", PythonString(near))
                });
            Err(problem(
                "name",
                format!(
                    "quantum system 'atom_array' is a row or a grid ('atom_array:{count}' or \
                     'atom_array:{count}:grid'); got {}{hint}",
                    PythonString(topology)
                ),
            ))
        }
        ("cat_chain", "linear") if !arguments.contains(':') => cat_chain(count),
        _ => return None,
    };
    Some(system)
}

fn rotation_calibrations(
    x_duration: f64,
    x_sigma: f64,
    x90_duration: f64,
    x90_sigma: f64,
) -> [Value; 2] {
    [
        json!({"gate": "x", "duration_ns": x_duration, "sigma_ns": x_sigma,
               "amplitude": null, "beta_ns": 0.0, "phase_rad": 0.0, "area_rad": PI}),
        json!({"gate": "x90", "duration_ns": x90_duration, "sigma_ns": x90_sigma,
               "amplitude": null, "beta_ns": 0.0, "phase_rad": 0.0, "area_rad": PI / 2.0}),
    ]
}

fn grid_side(count: usize) -> usize {
    let root = count.isqrt();
    root + usize::from(root * root < count)
}

fn positive_count(count: i64, field: &str) -> Result<usize, SystemError> {
    usize::try_from(count)
        .ok()
        .filter(|&count| count > 0)
        .ok_or_else(|| problem(field, format!("{field} must be >= 1, got {count}")))
}

fn problem(path: &str, message: String) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message,
        value: None,
        fix: None,
    }])
}
