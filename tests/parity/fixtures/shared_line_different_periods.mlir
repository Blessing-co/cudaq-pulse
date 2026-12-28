// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Timed Pulse MLIR from the Python shared-line branch across different periods.
module @different_periods attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [3884968867.2938495, 3993948484.9568615, 3951966795.8750968]>, pulse.qudit_count = 3 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c160_i64 = arith.constant 160 : i64
    %c1 = arith.constant 1 : index
    %c1000 = arith.constant 1000 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %cst_0 = arith.constant 5.000000e-02 : f64
    %c100_i64 = arith.constant 100 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_readout_line %0 {frequency_hz = 6.769000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %line_1, %tone_2 = pulse.get_readout_line %1 {frequency_hz = 6.880000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_3, %tone_4 = pulse.get_readout_line %2 {frequency_hz = 6.979000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %3 = pulse.square %c100_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_3, %3, %tone_4, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %4:2 = pulse.sync %line, %line_1 : !pulse.readout_line, !pulse.readout_line -> !pulse.readout_line, !pulse.readout_line
    %5 = pulse.is_set %result : !pulse.measurement -> i1
    %6:4 = scf.if %5 -> (!pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %7:4 = scf.for %arg0 = %c0 to %c1000 step %c1 iter_args(%arg1 = %4#0, %arg2 = %tone, %arg3 = %4#1, %arg4 = %tone_2) -> (!pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
        %8 = pulse.square %c100_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
        %updated_line_5, %updated_tone_6, %result_7 = pulse.readout %arg1, %8, %arg2, iq <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 100 : i64}> {pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %9 = pulse.square %c160_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
        %updated_line_8, %updated_tone_9, %result_10 = pulse.readout %arg3, %9, %arg4, iq <{duration_cycles = 160 : i64, period_cycles = array<i64: 160>, start_cycles = 100 : i64}> {pulse.readout_number = 2 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        scf.yield %updated_line_5, %updated_tone_6, %updated_line_8, %updated_tone_9 : !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %7#0, %7#1, %7#2, %7#3 : !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    } else {
      scf.yield %4#0, %tone, %4#1, %tone_2 : !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
