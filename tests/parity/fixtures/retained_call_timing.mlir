// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

!d = !pulse.drive_line
!t = !pulse.tone

module {
  func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 40 : i64
    %a = arith.constant 0.25 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    return %d1, %t1 : !d, !t
  }

  func.func @main() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.call @x(%d, %t) : (!d, !t) -> (!d, !t)
    return
  }
}
