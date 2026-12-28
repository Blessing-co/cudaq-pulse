// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --split-input-file --pulse-to-qop %s | FileCheck %s

// The same custom term is present with absent or empty exchange metadata.
// CHECK-LABEL: module
// CHECK: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 2>, targets = array<i64: 0>}
// CHECK: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 2>, targets = array<i64: 1>}
// CHECK: qop.const_scalar {imag = 0.000000e+00 : f64, real = 1.250000e-01 : f64}
module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09], level_counts = [2, 2]>,
  pulse.operator_terms = array<f64:
    0.0, 1.0, 0.0, 0.0, 0.0, 0.125, 2.0, 2.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0>
} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    return
  }
}

// -----

// CHECK-LABEL: module
// CHECK: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 2>, targets = array<i64: 0>}
// CHECK: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 2>, targets = array<i64: 1>}
// CHECK: qop.const_scalar {imag = 0.000000e+00 : f64, real = 1.250000e-01 : f64}
module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09], level_counts = [2, 2]>,
  pulse.coupling_pairs = array<i64>,
  pulse.coupling_strength_hz = array<f64>,
  pulse.operator_terms = array<f64:
    0.0, 1.0, 0.0, 0.0, 0.0, 0.125, 2.0, 2.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0>
} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    return
  }
}
