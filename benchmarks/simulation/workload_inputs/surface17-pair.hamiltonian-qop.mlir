// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module @evolve_pair attributes {pulse.collapse_operators = array<f64>, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.coupling_pairs = array<i64: 9, 1>, pulse.coupling_strength_hz = array<f64: 5918429.535635205>, pulse.crosstalk_chi_hz = array<f64>, pulse.crosstalk_pairs = array<i64>, pulse.modes = array<i64: 1, 9>, pulse.operator_terms = array<f64>, pulse.path = [], pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [0.000000e+00, 3993965140.5342841, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 6097016264.1283598], level_counts = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3], anharmonicity_hz = [0.000000e+00, -183994047.38497388, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, -169997290.15945837], t1_ns = [0.000000e+00, 3.300000e+04, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 1.240000e+04], t2_ns = [0.000000e+00, 1.350000e+04, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 5.600000e+03], drive_scale_rad_per_ns = [1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00]>, pulse.qudit_count = 10 : i64, pulse.readout_resonators = array<f64>, pulse.thermal_populations = array<f64: 0.000000e+00, 0.0069999999999999993, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 2.000000e-03>, qop.integrator = "rk4", qop.mode_extents = array<i64: 3, 3>, qop.qudit_count = 2 : i64, qop.step_count = 2001 : i64, qop.t_end = 4.002000e+01 : f64, qop.t_start = 0.000000e+00 : f64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %0 = qop.callback_scalar @coupling_0_0 {cudm.callback_kind = 1 : i32, cudm.callback_params = array<f64: 0.000000e+00, 1.7976931348623157E+308, 0.037186589499880823, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 13.213859920013817>} : !qop.scalar
    %cst = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %1 = qop.matrix_leaf(%cst) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %cst_0 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %2 = qop.matrix_leaf(%cst_0) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %3 = qop.make_product(%0, %1, %2) : !qop.product
    %4 = qop.callback_scalar @coupling_0_1 {cudm.callback_kind = 1 : i32, cudm.callback_params = array<f64: 0.000000e+00, 1.7976931348623157E+308, 0.037186589499880823, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 13.213859920013817>} : !qop.scalar
    %cst_1 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, -1.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 1.4142135623730951]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, -1.4142135623730951], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %5 = qop.matrix_leaf(%cst_1) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %cst_2 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, -1.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 1.4142135623730951]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, -1.4142135623730951], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %6 = qop.matrix_leaf(%cst_2) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %7 = qop.make_product(%4, %5, %6) : !qop.product
    %8 = qop.callback_scalar @coupling_0_2 {cudm.callback_kind = 1 : i32, cudm.callback_params = array<f64: 0.000000e+00, 1.7976931348623157E+308, 0.037186589499880823, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 1.000000e+00, 13.213859920013817>} : !qop.scalar
    %cst_3 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, -1.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 1.4142135623730951]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, -1.4142135623730951], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %9 = qop.matrix_leaf(%cst_3) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %cst_4 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %10 = qop.matrix_leaf(%cst_4) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %11 = qop.make_product(%8, %9, %10) : !qop.product
    %12 = qop.callback_scalar @coupling_0_3 {cudm.callback_kind = 1 : i32, cudm.callback_params = array<f64: 0.000000e+00, 1.7976931348623157E+308, -0.037186589499880823, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 1.000000e+00, 13.213859920013817>} : !qop.scalar
    %cst_5 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %13 = qop.matrix_leaf(%cst_5) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %cst_6 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, -1.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 1.4142135623730951]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, -1.4142135623730951], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %14 = qop.matrix_leaf(%cst_6) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %15 = qop.make_product(%12, %13, %14) : !qop.product
    %cst_7 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [2.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %16 = qop.matrix_leaf(%cst_7) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %17 = qop.const_scalar {imag = 0.000000e+00 : f64, real = -0.57803434756888628 : f64} : !qop.scalar
    %18 = qop.make_product(%17, %16) : !qop.product
    %cst_8 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [2.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %19 = qop.matrix_leaf(%cst_8) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %20 = qop.const_scalar {imag = 0.000000e+00 : f64, real = -0.53406223789512686 : f64} : !qop.scalar
    %21 = qop.make_product(%20, %19) : !qop.product
    %22 = qop.callback_scalar @drive_envelope_0_x {cudm.callback_kind = 3 : i32, cudm.callback_params = array<f64: 0.000000e+00, 4.000000e+01, 0.065652932625819643, 0.000000e+00, 1.000000e+01, 0.55684673411388486, 0.000000e+00, 0.000000e+00, 0.000000e+00, -1.0465007922754471E-4>} : !qop.scalar
    %cst_9 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %23 = qop.matrix_leaf(%cst_9) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %24 = qop.make_product(%22, %23) : !qop.product
    %25 = qop.callback_scalar @drive_envelope_0_y {cudm.callback_kind = 3 : i32, cudm.callback_params = array<f64: 0.000000e+00, 4.000000e+01, 0.065652932625819643, 0.000000e+00, 1.000000e+01, 0.55684673411388486, 0.000000e+00, 0.000000e+00, 1.000000e+00, -1.0465007922754471E-4>} : !qop.scalar
    %cst_10 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, -1.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 1.4142135623730951]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, -1.4142135623730951], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %26 = qop.matrix_leaf(%cst_10) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %27 = qop.make_product(%25, %26) : !qop.product
    %28 = qop.callback_scalar @drive_envelope_1_x {cudm.callback_kind = 3 : i32, cudm.callback_params = array<f64: 0.000000e+00, 4.000000e+01, 0.13130586525163929, 0.000000e+00, 1.000000e+01, 0.51386499453518553, 0.000000e+00, 0.000000e+00, 0.000000e+00, 1.0465007934439092E-4>} : !qop.scalar
    %cst_11 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %29 = qop.matrix_leaf(%cst_11) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %30 = qop.make_product(%28, %29) : !qop.product
    %31 = qop.callback_scalar @drive_envelope_1_y {cudm.callback_kind = 3 : i32, cudm.callback_params = array<f64: 0.000000e+00, 4.000000e+01, 0.13130586525163929, 0.000000e+00, 1.000000e+01, 0.51386499453518553, 0.000000e+00, 0.000000e+00, 1.000000e+00, 1.0465007934439092E-4>} : !qop.scalar
    %cst_12 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, -1.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 1.4142135623730951]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, -1.4142135623730951], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %32 = qop.matrix_leaf(%cst_12) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %33 = qop.make_product(%31, %32) : !qop.product
    %34 = qop.make_sum(%3, %7, %11, %15, %18, %21, %24, %27, %30, %33) : !qop.op
    %cst_13 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %35 = qop.matrix_leaf(%cst_13) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %36 = qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.0054855181241983964 : f64} : !qop.scalar
    %37 = qop.make_product(%36, %35) : !qop.product
    %38 = qop.make_sum(%37) : !qop.op
    %cst_14 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %39 = qop.matrix_leaf(%cst_14) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %40 = qop.const_scalar {imag = 0.000000e+00 : f64, real = 4.6056618647183828E-4 : f64} : !qop.scalar
    %41 = qop.make_product(%40, %39) : !qop.product
    %42 = qop.make_sum(%41) : !qop.op
    %cst_15 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %43 = qop.matrix_leaf(%cst_15) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %44 = qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.0089712803416091019 : f64} : !qop.scalar
    %45 = qop.make_product(%44, %43) : !qop.product
    %46 = qop.make_sum(%45) : !qop.op
    %cst_16 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.4142135623730951, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %47 = qop.matrix_leaf(%cst_16) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %48 = qop.const_scalar {imag = 0.000000e+00 : f64, real = 4.0160966445124943E-4 : f64} : !qop.scalar
    %49 = qop.make_product(%48, %47) : !qop.product
    %50 = qop.make_sum(%49) : !qop.op
    %cst_17 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [2.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %51 = qop.matrix_leaf(%cst_17) {dimensions = array<i64: 3>, targets = array<i64: 0>} : tensor<3x3x2xf64> -> !qop.handler
    %52 = qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.010855649121315493 : f64} : !qop.scalar
    %53 = qop.make_product(%52, %51) : !qop.product
    %54 = qop.make_sum(%53) : !qop.op
    %cst_18 = arith.constant dense<[[[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], [[0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [2.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
    %55 = qop.matrix_leaf(%cst_18) {dimensions = array<i64: 3>, targets = array<i64: 1>} : tensor<3x3x2xf64> -> !qop.handler
    %56 = qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.016628219864210796 : f64} : !qop.scalar
    %57 = qop.make_product(%56, %55) : !qop.product
    %58 = qop.make_sum(%57) : !qop.op
    %59 = qop.lindblad(%34, %38, %42, %46, %50, %54, %58) : !qop.super_op
    qop.evolve %59 : !qop.super_op
    return
  }
}
