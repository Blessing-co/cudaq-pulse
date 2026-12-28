// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measure the same fixed compile batch on one and four private contexts.

use std::{
    env, fs,
    hint::black_box,
    sync::Barrier,
    thread,
    time::{Duration, Instant},
};

use cudaq_pulse::{
    BuildResult, CompileOptions, Context, IrLevel, Kernel, LoopMode, Target, compile, kernel,
};
use serde_json::json;

const BATCH: usize = 400;
const WARMUP: usize = 16;
const SAMPLES: usize = 5;
const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");

#[kernel]
fn parallel_compile() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let q2 = qudit(2)?;
    let q3 = qudit(3)?;
    let mut d0 = drive_line(&q0)?;
    let mut d1 = drive_line(&q1)?;
    let mut d2 = drive_line(&q2)?;
    let mut d3 = drive_line(&q3)?;
    repeat(0..16, LoopMode::Expanded, {
        drive(&mut d0, gaussian(40, 0.1, 10.0)?)?;
        drive(&mut d1, gaussian(40, 0.1, 10.0)?)?;
        drive(&mut d2, gaussian(40, 0.1, 10.0)?)?;
        drive(&mut d3, gaussian(40, 0.1, 10.0)?)?;
    })?;
    Ok(())
}

fn duration(kernel: &Kernel<'_>, workers: usize) -> Duration {
    let contexts: Vec<_> = (0..workers)
        .map(|_| Context::private().expect("acquire a private context"))
        .collect();
    let options = CompileOptions::default();
    for context in &contexts {
        for _ in 0..WARMUP {
            black_box(
                context
                    .compile(kernel, &options)
                    .expect("warm the compiler"),
            );
        }
    }
    let ready = Barrier::new(workers + 1);
    thread::scope(|scope| {
        let handles: Vec<_> = contexts
            .iter()
            .map(|context| {
                let ready = &ready;
                let options = &options;
                scope.spawn(move || {
                    ready.wait();
                    for _ in 0..BATCH / workers {
                        black_box(
                            context
                                .compile(kernel, options)
                                .expect("compile the kernel"),
                        );
                    }
                })
            })
            .collect();
        let start = Instant::now();
        ready.wait();
        for handle in handles {
            handle.join().expect("finish the compile batch");
        }
        start.elapsed()
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = env::args_os().nth(1).ok_or("specify a JSON output path")?;
    let target = Target::from_json(TARGET)?;
    let kernel = parallel_compile(&target)?;

    let options = CompileOptions::default();
    let shared = compile(&kernel, &options)?
        .lower(&[])?
        .mlir(IrLevel::Pulse)?;
    let private = Context::private()?.compile(&kernel, &options)?;
    assert_eq!(private.lower(&[])?.mlir(IrLevel::Pulse)?, shared);

    let mut one = [0.0; SAMPLES];
    let mut four = [0.0; SAMPLES];
    for index in 0..SAMPLES {
        one[index] = duration(&kernel, 1).as_secs_f64();
        four[index] = duration(&kernel, 4).as_secs_f64();
    }
    one.sort_by(f64::total_cmp);
    four.sort_by(f64::total_cmp);
    let speedup = one[SAMPLES / 2] / four[SAMPLES / 2];
    let report = json!({
        "compiles_per_sample": BATCH,
        "one_worker_seconds": one,
        "four_worker_seconds": four,
        "speedup": speedup,
        "budget": 2.5,
        "within_budget": speedup >= 2.5,
    });
    fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    println!("### Private Rust compiler contexts\n");
    println!("| Workers | Median seconds for {BATCH} compiles |");
    println!("| --- | ---: |");
    println!("| 1 | {:.4} |", one[SAMPLES / 2]);
    println!("| 4 | {:.4} |", four[SAMPLES / 2]);
    println!("\nObserved speedup {speedup:.3}× against the 2.5× target.");
    Ok(())
}
