// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{simulation::Complex64, system::two_photon_exchange};
use serde::Deserialize;

#[derive(Deserialize)]
struct Exchange {
    a: Vec<[f64; 2]>,
    b: Vec<[f64; 2]>,
    value: Vec<[f64; 2]>,
}

fn matrix(values: Vec<[f64; 2]>) -> Vec<Complex64> {
    values
        .into_iter()
        .map(|[real, imaginary]| Complex64::new(real, imaginary))
        .collect()
}

#[test]
fn two_photon_exchange_matches_python_for_complex_operators() {
    let examples: Vec<Exchange> =
        serde_json::from_str(include_str!("../../../tests/parity/cat_exchange.json")).unwrap();
    for example in examples {
        let a = matrix(example.a);
        let b = matrix(example.b);
        assert_eq!(two_photon_exchange(&a, &b).unwrap(), matrix(example.value));
    }
}

#[test]
fn two_photon_exchange_validates_the_input_dimensions() {
    let values = [Complex64::default(); 4];
    assert!(two_photon_exchange(&values[..3], &values).is_err());
    assert!(two_photon_exchange(&values, &values[..3]).is_err());
    assert_eq!(two_photon_exchange(&values, &[]).unwrap(), []);
    assert_eq!(two_photon_exchange(&[], &[]).unwrap(), []);
}
