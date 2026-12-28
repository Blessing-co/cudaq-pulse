// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
mod retune_trace_probe {
    use super::{CompilationCase, PreparedCompilation};
    use cudaq_pulse::{IrLevel, export::ExportOptions};
    use sha2::{Digest, Sha256};

    #[test]
    fn kept_trace_signatures() {
        for case in [
            CompilationCase::KeptRequests,
            CompilationCase::KeptRetunes,
            CompilationCase::KeptRetuneChain,
            CompilationCase::KeptPhasesThenRetune,
            CompilationCase::KeptRetuneLoops,
            CompilationCase::KeptPhaseLoops,
        ] {
            let prepared = PreparedCompilation {
                case,
                target: case.target(),
            };
            let kernel = prepared.build();
            let scheduled = prepared.lower(&kernel);
            let mut packed = Sha256::new();
            for word in kernel.packed_words() {
                packed.update(word.to_le_bytes());
            }
            let compact = format!("{:?}", scheduled.events(-1).unwrap());
            let flat = format!("{:?}", scheduled.events(100_000).unwrap());
            let mlir = scheduled.mlir(IrLevel::Pulse).unwrap();
            let export = scheduled
                .export_v2(&ExportOptions::new("perf-gate", &prepared.target))
                .unwrap();
            println!(
                "RETUNE_TRACE {case:?} {:x} {:x} {:x} {:x} {:x}",
                packed.finalize(),
                Sha256::digest(compact.as_bytes()),
                Sha256::digest(flat.as_bytes()),
                Sha256::digest(mlir.as_bytes()),
                Sha256::digest(export),
            );
        }
    }
}
