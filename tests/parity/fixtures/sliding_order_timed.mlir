// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module @k attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 0.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.param_names = ["tau0"], pulse.quantum_system = #pulse.quantum_system<>, pulse.qudit_count = 0 : i64} {
  classical.callable @next_tau {args = ["f64"], device = 0 : i64, dispatch_key = 876476505 : i64, latency_max_ns = 5.000000e+01 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 5.000000e+01 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @main(%arg0: f64, %arg1: !pulse.qudit {pulse.slot = 0 : i64}, %arg2: !pulse.qudit {pulse.slot = 1 : i64}, %arg3: !pulse.qudit {pulse.slot = 2 : i64}) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c250_i64 = arith.constant 250 : i64
    %cst = arith.constant 5.000000e-01 : f64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 1.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %c1 = arith.constant 1 : index
    %c100 = arith.constant 100 : index
    %c0 = arith.constant 0 : index
    %line, %tone = pulse.get_drive_line %arg1 {classical.timeline = 0 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_2, %tone_3 = pulse.get_drive_line %arg2 {classical.timeline = 0 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_drive_line %arg3 {classical.timeline = 1 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %0 = classical.get_link {device = 0 : i64} : !classical.link
    %1 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %1, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %2:2 = pulse.sync %updated_line, %line_2 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %updated_link, %future = classical.submit %0, @next_tau(%arg0) <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> {classical.budget_cycles = 100 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 1 : i64, classical.timeline = 0 : i64} : (f64) -> (!classical.link, !classical.future)
    %3 = classical.wait %future, @next_tau <{duration_cycles = 0 : i64, start_cycles = 101 : i64}> {classical.device = 0 : i64, classical.timeline = 0 : i64} : f64
    %4 = arith.addf %3, %cst : f64
    %5 = arith.fptosi %4 : f64 to i64
    %6 = pulse.duration_from_int %5 : (i64) -> !pulse.duration
    %7 = pulse.wait %2#0, %6 <{duration_cycles = 16 : i64, start_cycles = 101 : i64}> {classical.variable, pulse.break_line = 0 : i64, pulse.break_site = 0 : i64, pulse.max_cycles = 4000 : i64, pulse.min_cycles = 16 : i64, pulse.variable_wait} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %8:2 = pulse.sync %7, %2#1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %9 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line_6, %updated_tone_7 = pulse.drive %8#1, %9, %tone_3 <{duration_cycles = 40 : i64, start_cycles = 117 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %10:2 = pulse.sync %8#0, %updated_line_6 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %c1_8 = arith.constant 1 : index
    %11:5 = scf.for %arg4 = %c1_8 to %c100 step %c1 iter_args(%arg5 = %10#0, %arg6 = %updated_tone, %arg7 = %10#1, %arg8 = %updated_tone_7, %arg9 = %updated_link) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link) {
      %15 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line_11, %updated_tone_12 = pulse.drive %arg5, %15, %arg6 <{duration_cycles = 40 : i64, period_cycles = array<i64: 117>, start_cycles = 157 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %16:2 = pulse.sync %updated_line_11, %arg7 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %updated_link_13, %future_14 = classical.submit %arg9, @next_tau(%arg0) <{duration_cycles = 1 : i64, period_cycles = array<i64: 117>, start_cycles = 117 : i64}> {classical.budget_cycles = 100 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 1 : i64, classical.timeline = 0 : i64} : (f64) -> (!classical.link, !classical.future)
      %17 = classical.wait %future_14, @next_tau <{duration_cycles = 0 : i64, period_cycles = array<i64: 117>, start_cycles = 218 : i64}> {classical.device = 0 : i64, classical.timeline = 0 : i64} : f64
      %18 = arith.addf %17, %cst : f64
      %19 = arith.fptosi %18 : f64 to i64
      %20 = pulse.duration_from_int %19 : (i64) -> !pulse.duration
      %21 = pulse.wait %16#0, %20 <{duration_cycles = 16 : i64, period_cycles = array<i64: 117>, start_cycles = 218 : i64}> {classical.variable, pulse.break_line = 0 : i64, pulse.break_site = 0 : i64, pulse.max_cycles = 4000 : i64, pulse.min_cycles = 16 : i64, pulse.variable_wait} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %22:2 = pulse.sync %21, %16#1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %23 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line_15, %updated_tone_16 = pulse.drive %22#1, %23, %arg8 <{duration_cycles = 40 : i64, period_cycles = array<i64: 117>, start_cycles = 196 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %24:2 = pulse.sync %22#0, %updated_line_15 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      scf.yield %24#0, %updated_tone_12, %24#1, %updated_tone_16, %updated_link_13 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link
    }
    %12 = pulse.duration_from_int %c250_i64 : (i64) -> !pulse.duration
    %13 = pulse.wait %line_4, %12 <{duration_cycles = 250 : i64, start_cycles = 0 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %14 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line_9, %updated_tone_10 = pulse.drive %13, %14, %tone_5 <{duration_cycles = 40 : i64, start_cycles = 250 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
